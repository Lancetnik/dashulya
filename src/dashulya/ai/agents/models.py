import asyncio
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Self

from ag2.config import (
    LLMClient,
    ModelConfig,
    ModelProvider,
    OpenAIDecisionsConfig,
    OpenAIResponsesConfig,
)
from ag2.context import ConversationContext
from ag2.events import BaseEvent, ModelResponse
from ag2.response import ResponseProto
from ag2.tools.schemas import ToolSchema
from fast_depends.library.serializer import SerializerProto

logger = logging.getLogger(__name__)


class RetryingModelConfig(ModelConfig):
    """Retry transient upstream rejections for an OpenAI-compatible gateway."""

    def __init__(
        self, config: ModelConfig, *, attempts: int = 3, delay: float = 1.0
    ) -> None:
        self.config = config
        self._attempts = attempts
        self._delay = delay

    @property
    def provider(self) -> ModelProvider:
        return self.config.provider

    @property
    def model(self) -> str | None:
        return self.config.model

    def copy(self) -> Self:
        return self

    def create(self) -> LLMClient:
        return _RetryingClient(
            self.config.create(), attempts=self._attempts, delay=self._delay
        )

    def create_files_client(self) -> Any:
        return self.config.create_files_client()


class _RetryingClient:
    def __init__(self, client: LLMClient, *, attempts: int, delay: float) -> None:
        self._client = client
        self._attempts = attempts
        self._delay = delay

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: ConversationContext,
        *,
        tools: Iterable[ToolSchema],
        response_schema: ResponseProto[Any] | None,
        serializer: SerializerProto,
    ) -> ModelResponse:
        attempt = 1
        while True:
            try:
                return await self._client(
                    messages,
                    context,
                    tools=tools,
                    response_schema=response_schema,
                    serializer=serializer,
                )
            except Exception as error:
                if attempt >= self._attempts or not _retryable(error):
                    raise
                logger.warning(
                    "AI model call retried after provider error",
                    extra={
                        "status_code": getattr(error, "status_code", None),
                        "error_code": getattr(error, "code", None),
                    },
                )
                await asyncio.sleep(self._delay)
                attempt += 1


def _retryable(error: BaseException) -> bool:
    if getattr(error, "code", None) != "MODEL_PROVIDER_ERROR":
        return False
    status = getattr(error, "status_code", None)
    if status is None:
        return True
    return isinstance(status, int) and (status in {400, 403, 429} or status >= 500)


@dataclass(frozen=True, repr=False)
class AgentModels:
    reply: ModelConfig
    decision: ModelConfig


def create_models(
    *,
    api_key: str,
    reply_model: str,
    decision_model: str,
    base_url: str | None = None,
) -> AgentModels:
    reply: ModelConfig = OpenAIResponsesConfig(
        model=reply_model,
        api_key=api_key,
        base_url=base_url,
        reasoning={"effort": "high"},
        timeout=120,
        max_retries=1,
    )
    decision: ModelConfig
    if base_url is None:
        decision = OpenAIDecisionsConfig(
            model=decision_model, api_key=api_key, timeout=10, max_retries=1
        )
    else:
        decision = OpenAIResponsesConfig(
            model=decision_model,
            api_key=api_key,
            base_url=base_url,
            timeout=10,
            max_retries=1,
        )
        reply = RetryingModelConfig(reply)
        decision = RetryingModelConfig(decision)
    return AgentModels(reply=reply, decision=decision)
