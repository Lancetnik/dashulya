from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack
from typing import Annotated

import httpx2 as httpx
from ag2 import Agent, Context, Inject
from ag2.middleware import Middleware
from aiogram import Bot
from dishka import AsyncContainer, Provider, provide
from dishka_ag2 import AG2Scope, DishkaAsyncMiddleware
from fast_depends import inject
from pydantic_monty import AsyncMonty

from dashulya.ai.addressing import GroupAddressing
from dashulya.ai.agents.factory import (
    create_continuation_agent,
    create_decision_agent,
    create_reply_agent,
)
from dashulya.ai.agents.models import AgentModels, create_models
from dashulya.ai.dialogue import Dialogue
from dashulya.ai.image_generation import (
    COMPATIBLE_IMAGE_REQUEST_PARAMETERS,
    IMAGE_GENERATION_TIMEOUT_SECONDS,
    OpenAIImageGenerator,
)
from dashulya.ai.message_format import MessageFormatter
from dashulya.ai.tools.code import CodeTurn, run_code
from dashulya.ai.tools.history import chat_history, retry_image
from dashulya.ai.tools.image_generation import generate_image
from dashulya.ai.tools.memory import search_memory
from dashulya.ai.tools.reactions import set_reaction
from dashulya.ai.tools.sources import SourceReadTurn, read_sources
from dashulya.ai.tools.web import create_web_tools
from dashulya.ai.tools.youtube import YouTubeTranscripts, youtube_transcript
from dashulya.domain.images import ImageGenerator
from dashulya.domain.memory import (
    ChatHistory,
    ChatMemoryService,
    ContextImages,
    HistoryReader,
    MemoryAccess,
    MemoryBackend,
)
from dashulya.domain.messages import ReplyBatch
from dashulya.main.config import IMAGE_MAX_BYTES, Settings


def _validate_memory_access(
    access: Annotated[MemoryAccess | None, Inject("memory_access", default=None)],
) -> MemoryAccess:
    error_message = "Memory tools require trusted conversation access."
    if type(access) is not MemoryAccess:
        raise ValueError(error_message)
    fields = vars(access)
    if (
        type(fields["chat_id"]) is not int
        or type(fields["is_private"]) is not bool
        or access.chat_id == 0
        or access.is_private != (access.chat_id > 0)
    ):
        raise ValueError(error_message)
    return access


# Dishka providers are not called by AG2, so resolve their AG2 annotations here.
_memory_access: Callable[..., MemoryAccess] = inject(_validate_memory_access, cast=False)


class AgentProvider(Provider):
    scope = AG2Scope.APP

    @provide
    def message_formatter(self, settings: Settings, bot: Bot) -> MessageFormatter:
        return MessageFormatter(
            settings.bot_timezone,
            bot.id,
            owner_id=settings.owner_user_id,
            author_users=dict.fromkeys(settings.owner_author_ids, settings.owner_user_id),
        )

    @provide
    def models(self, settings: Settings) -> AgentModels:
        if settings.model_provider == "compatible":
            return create_models(
                api_key=settings.compatible_api_key,
                reply_model=settings.openai_model,
                decision_model=settings.openai_decision_model,
                base_url=settings.compatible_base_url,
            )
        return create_models(
            api_key=settings.openai_api_key,
            reply_model=settings.openai_model,
            decision_model=settings.openai_decision_model,
        )

    @provide
    def decision_agent(
        self, models: AgentModels, container: AsyncContainer, settings: Settings
    ) -> Agent[bool]:
        return create_decision_agent(
            models.decision,
            timezone=settings.bot_timezone,
            middleware=[Middleware(DishkaAsyncMiddleware, container=container)],
        )

    @provide
    async def monty_pool(self) -> AsyncIterator[AsyncMonty]:
        stack = AsyncExitStack()
        try:
            yield await stack.enter_async_context(AsyncMonty(max_processes=2))
        finally:
            await stack.aclose()

    @provide(scope=AG2Scope.SESSION)
    def code_turn(self, pool: AsyncMonty) -> CodeTurn:
        return CodeTurn(pool)

    @provide
    def reply_agent(
        self,
        models: AgentModels,
        container: AsyncContainer,
        memory: ChatMemoryService,
        settings: Settings,
    ) -> Agent[ReplyBatch]:
        return create_reply_agent(
            models.reply,
            timezone=settings.bot_timezone,
            tools=[
                search_memory,
                chat_history,
                read_sources,
                retry_image,
                set_reaction,
                youtube_transcript,
                run_code,
                *([generate_image] if settings.image_generation_enabled else []),
                *create_web_tools(settings.keenable_api_key),
            ],
            middleware=[Middleware(DishkaAsyncMiddleware, container=container)],
        )

    @provide
    async def youtube_transcripts(self) -> AsyncIterator[YouTubeTranscripts]:
        client = httpx.AsyncClient(timeout=15)
        try:
            yield YouTubeTranscripts(client)
        finally:
            await client.aclose()

    @provide
    async def image_generator(self, settings: Settings) -> AsyncIterator[ImageGenerator]:
        client = httpx.AsyncClient(
            timeout=IMAGE_GENERATION_TIMEOUT_SECONDS,
        )
        try:
            if settings.image_provider == "compatible":
                yield OpenAIImageGenerator(
                    client,
                    api_key=settings.compatible_api_key,
                    model=settings.image_model,
                    url=f"{settings.compatible_base_url}/images/generations",
                    parameters=COMPATIBLE_IMAGE_REQUEST_PARAMETERS,
                )
            else:
                yield OpenAIImageGenerator(
                    client,
                    api_key=settings.openai_api_key,
                    model=settings.image_model,
                )
        finally:
            await client.aclose()

    @provide(scope=AG2Scope.SESSION)
    def source_read_turn(self) -> SourceReadTurn:
        return SourceReadTurn()

    @provide(scope=AG2Scope.SESSION)
    def memory_access(self, context: Context) -> MemoryAccess:
        return _memory_access(__ctx__=context)

    @provide(scope=AG2Scope.SESSION)
    def scoped_memory(
        self, service: ChatMemoryService, access: MemoryAccess
    ) -> MemoryBackend:
        return service.recall(access)

    @provide(scope=AG2Scope.SESSION)
    def scoped_history(
        self, service: ChatMemoryService, access: MemoryAccess
    ) -> HistoryReader:
        return service.history(access)

    @provide
    def dialogue(
        self,
        agent: Agent[ReplyBatch],
        history: ChatHistory,
        formatter: MessageFormatter,
        context_images: ContextImages,
    ) -> Dialogue:
        return Dialogue(
            agent,
            history=history,
            max_image_bytes=IMAGE_MAX_BYTES,
            formatter=formatter,
            context_images=context_images,
        )

    @provide
    async def addressing(
        self,
        agent: Agent[bool],
        bot: Bot,
        formatter: MessageFormatter,
        models: AgentModels,
        container: AsyncContainer,
        settings: Settings,
    ) -> GroupAddressing:
        me = await bot.me()
        return GroupAddressing(
            agent,
            continuation_agent=create_continuation_agent(
                models.decision,
                timezone=settings.bot_timezone,
                middleware=[Middleware(DishkaAsyncMiddleware, container=container)],
            ),
            bot_id=me.id,
            bot_username=me.username or "",
            owner_id=formatter.owner_id,
        )
