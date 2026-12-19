"""Generated-image provider client, tool and delivery through real AG2 and Telegram seams."""

import asyncio
import base64
import json
from contextlib import AsyncExitStack, nullcontext
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from ag2 import Agent, MemoryStream
from ag2.config import ModelConfig, OpenAIResponsesConfig
from ag2.events import TextInput, ToolCallEvent, ToolErrorEvent, ToolResultEvent
from ag2.testing import TestConfig, TrackingConfig, Turn
from ag2.tools.final.function_tool import FunctionToolSchema
from aiogram import Bot
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import (
    SendChatAction,
    SendMessage,
    SendPhoto,
    SetMessageReaction,
    TelegramMethod,
)
from aiogram.types import BufferedInputFile, Message
from dishka import Provider, provide
from dishka_ag2 import AG2Scope

from dashulya.ai.agents.models import RetryingModelConfig, create_models
from dashulya.ai.dialogue import Dialogue
from dashulya.ai.image_generation import (
    COMPATIBLE_IMAGE_REQUEST_PARAMETERS,
    IMAGE_GENERATION_URL,
    OpenAIImageGenerator,
)
from dashulya.ai.tools.image_generation import (
    ImageGenerationTurn,
    TurnImageGeneration,
)
from dashulya.bot.images import TelegramImages
from dashulya.bot.middlewares.memory import CaptureSentMessagesMiddleware
from dashulya.bot.replies import ReplyDelivery
from dashulya.bot.stickers import TelegramStickers
from dashulya.domain.images import (
    GeneratedImage,
    ImageGenerationQuota,
    ImageGenerator,
    ImageQuotaState,
    ImageQuotaWindow,
)
from dashulya.domain.memory import MessageRecorder
from dashulya.domain.messages import Reply, ReplyBatch, ReplyRequest
from dashulya.main import create_container
from dashulya.main.config import Settings
from dashulya.observability import JsonLogFormatter
from dashulya.storage.image_generations import ImageGenerationStore
from tests.support import (
    TEST_API_KEY,
    BotOverride,
    MemoryOverride,
    ModelOverrides,
    activated_group_registry,
)

PNG = b"\x89PNG\r\n\x1a\nimage-bytes"
SENT_AT = datetime(2026, 10, 27, 12, tzinfo=UTC)
UNAVAILABLE_PAYLOAD = {
    "status": "unavailable",
    "message": (
        "Image generation is unavailable in a private whisper or without chat "
        "context. Say so and suggest asking in an ordinary group or private message instead."
    ),
}
ALREADY_ATTEMPTED_PAYLOAD = {
    "status": "already_attempted",
    "message": "Only one image generation is allowed per turn. Answer without another attempt.",
}
FAILED_PAYLOAD = {
    "status": "failed",
    "message": "The image could not be generated. Say so; do not retry in this turn.",
}
INVALID_PROMPT_PAYLOAD = {
    "status": "invalid_prompt",
    "message": "Write a concrete visual description in the prompt.",
}


@pytest.mark.usefixtures("_setup")
class TestImageProviderClient:
    @pytest.fixture
    def _setup(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.response = httpx2.Response(
            200,
            json={
                "created": 1700000000,
                "data": [{"b64_json": base64.b64encode(PNG).decode()}],
                "usage": {
                    "input_tokens": 12,
                    "output_tokens": 272,
                    "total_tokens": 284,
                },
            },
        )

    async def generate(
        self,
        prompt: str = "a cat",
        *,
        respond: Any = None,
        timeout: float = 120,
    ) -> GeneratedImage:
        def answer(request: httpx2.Request) -> httpx2.Response:
            self.requests.append(request)
            return self.response

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(respond or answer)
        ) as client:
            generator = OpenAIImageGenerator(
                client,
                api_key=TEST_API_KEY,
                model="gpt-image-2.6-flare",
                timeout=timeout,
            )
            return await generator.generate(prompt)

    def last_log(self, caplog: pytest.LogCaptureFixture) -> tuple[Any, dict[str, Any]]:
        record = next(
            record
            for record in reversed(caplog.records)
            if record.name == "dashulya.ai.image_generation"
        )
        return record, json.loads(JsonLogFormatter().format(record))

    async def test_requests_the_cheapest_single_image_profile(self) -> None:
        image = await self.generate("a cat")
        assert image.data == PNG
        assert image.media_type == "image/png"
        assert image.output_tokens == 272
        assert len(self.requests) == 1
        request = self.requests[0]
        assert request.method == "POST"
        assert str(request.url) == IMAGE_GENERATION_URL
        assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
        assert json.loads(request.content) == {
            "model": "gpt-image-2.6-flare",
            "prompt": "a cat",
            "quality": "low",
            "complexity": "low",
            "size": "816x816",
            "n": 1,
        }

    async def test_provider_rejection_maps_status_and_is_not_retried_or_exposed(
        self,
        caplog: pytest.LogCaptureFixture,
        subtests: pytest.Subtests,
    ) -> None:
        cases = (
            (400, "invalid_request"),
            (422, "invalid_request"),
            (401, "authentication_error"),
            (403, "authentication_error"),
            (404, "not_found"),
            (429, "rate_limited"),
            (500, "provider_error"),
            (418, "unknown"),
        )
        for status, category in cases:
            with subtests.test(status=status):
                self.requests.clear()
                caplog.clear()
                self.response = httpx2.Response(
                    status, json={"error": {"message": "PRIVATE provider body"}}
                )
                with (
                    pytest.raises(RuntimeError) as error,
                    caplog.at_level("WARNING", logger="dashulya.ai.image_generation"),
                ):
                    await self.generate("a cat")
                assert len(self.requests) == 1
                assert (
                    str(error.value) == f"Image generation failed with status {status}."
                )
                assert "PRIVATE" not in str(error.value)
                assert "PRIVATE" not in caplog.text
                record, event = self.last_log(caplog)
                assert record.getMessage() == "Image generation rejected"
                assert event["status_code"] == status
                assert event["error_category"] == category

    async def test_transport_failure_is_sanitized_without_retry(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        calls = 0

        def respond(request: httpx2.Request) -> httpx2.Response:
            nonlocal calls
            calls += 1
            failure = httpx2.ConnectError("PRIVATE network detail", request=request)
            raise failure

        with (
            pytest.raises(RuntimeError) as error,
            caplog.at_level("WARNING", logger="dashulya.ai.image_generation"),
        ):
            await self.generate("a cat", respond=respond)
        assert calls == 1
        assert str(error.value) == "Image generation request failed."
        assert "PRIVATE" not in str(error.value)
        assert "PRIVATE" not in caplog.text
        record, event = self.last_log(caplog)
        assert record.getMessage() == "Image generation request failed"
        assert event["error_type"] == "ConnectError"

    async def test_timeout_returns_a_sanitized_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def respond(request: httpx2.Request) -> httpx2.Response:
            await asyncio.sleep(1)
            return self.response

        with (
            pytest.raises(RuntimeError) as error,
            caplog.at_level("WARNING", logger="dashulya.ai.image_generation"),
        ):
            await self.generate("a cat", respond=respond, timeout=0.01)
        assert str(error.value) == "Image generation request timed out."
        assert "PRIVATE" not in caplog.text
        record, _ = self.last_log(caplog)
        assert record.getMessage() == "Image generation request timed out"

    async def test_unreadable_responses_are_rejected(
        self, subtests: pytest.Subtests
    ) -> None:
        payloads: tuple[tuple[dict[str, Any], str], ...] = (
            ({}, "Image generation returned no image."),
            ({"data": []}, "Image generation returned no image."),
            ({"data": [{}]}, "Image generation returned no image."),
            ({"data": [5]}, "Image generation returned no image."),
            ({"data": [{"b64_json": 5}]}, "Image generation returned no image."),
            (
                {"data": [{"b64_json": "not base64!!"}]},
                "Image generation returned unreadable image data.",
            ),
            (
                {"data": [{"b64_json": "!!!"}]},
                "Image generation returned unreadable image data.",
            ),
        )
        for payload, message in payloads:
            with subtests.test(payload=payload):
                self.response = httpx2.Response(200, json=payload)
                with pytest.raises(RuntimeError) as error:
                    await self.generate("a cat")
                assert str(error.value) == message

    async def test_invalid_json_body_is_rejected(self) -> None:
        self.response = httpx2.Response(
            200,
            content=b"not json",
            headers={"content-type": "application/json"},
        )
        with pytest.raises(RuntimeError) as error:
            await self.generate("a cat")
        assert str(error.value) == "Image generation returned no image."

    async def test_usage_output_tokens_are_validated(
        self, subtests: pytest.Subtests
    ) -> None:
        encoded = base64.b64encode(PNG).decode()
        cases = (
            (None, None),
            ({"output_tokens": 0}, 0),
            ({"output_tokens": -1}, None),
            ({"output_tokens": True}, None),
            ({"output_tokens": "12"}, None),
            ({"output_tokens": 1.5}, None),
        )
        for usage, expected in cases:
            with subtests.test(usage=usage):
                payload: dict[str, Any] = {"data": [{"b64_json": encoded}]}
                if usage is not None:
                    payload["usage"] = usage
                self.response = httpx2.Response(200, json=payload)
                image = await self.generate("a cat")
                assert image.output_tokens == expected

    async def test_output_size_limit_is_inclusive(
        self, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
    ) -> None:
        for limit, accepted in ((len(PNG), True), (len(PNG) - 1, False)):
            with subtests.test(limit=limit):
                monkeypatch.setattr(
                    "dashulya.ai.image_generation.IMAGE_OUTPUT_MAX_BYTES", limit
                )
                if accepted:
                    image = await self.generate("a cat")
                    assert image.data == PNG
                else:
                    with pytest.raises(RuntimeError) as error:
                        await self.generate("a cat")
                    assert (
                        str(error.value) == "Image generation returned an unusable image."
                    )


class TestCompatibleProviderSelection:
    def test_models_use_responses_api_with_compatible_base_url(self) -> None:
        models = create_models(
            api_key=TEST_API_KEY,
            reply_model="gpt-6-luna",
            decision_model="gpt-6-luna",
            base_url="https://gateway.example.test/v1",
        )
        assert isinstance(models.reply, RetryingModelConfig)
        assert isinstance(models.decision, RetryingModelConfig)
        assert isinstance(models.reply.config, OpenAIResponsesConfig)
        assert isinstance(models.decision.config, OpenAIResponsesConfig)
        assert models.reply.config.base_url == "https://gateway.example.test/v1"
        assert models.decision.config.base_url == "https://gateway.example.test/v1"
        official = create_models(
            api_key=TEST_API_KEY,
            reply_model="gpt-6-luna",
            decision_model="gpt-6-luna",
        )
        assert isinstance(official.reply, OpenAIResponsesConfig)
        assert not isinstance(official.decision, OpenAIResponsesConfig)

    async def test_retrying_config_retries_only_transient_provider_errors(
        self,
    ) -> None:
        class ProviderError(Exception):
            status_code = 400
            code = "MODEL_PROVIDER_ERROR"

        class FakeClient:
            def __init__(self, errors: list[Exception]) -> None:
                self.errors = errors
                self.calls = 0

            async def __call__(self, *args: Any, **kwargs: Any) -> str:
                self.calls += 1
                if self.errors:
                    raise self.errors.pop(0)
                return "ok"

        class FakeConfig:
            provider = object()
            model = "test"

            def __init__(self, client: FakeClient) -> None:
                self.client = client

            def copy(self) -> FakeConfig:
                return self

            def create(self) -> FakeClient:
                return self.client

        def config(client: FakeClient) -> RetryingModelConfig:
            return RetryingModelConfig(cast("ModelConfig", FakeConfig(client)), delay=0)

        retried = FakeClient([ProviderError()])
        assert (
            await config(retried).create()(
                [],
                cast("Any", None),
                tools=(),
                response_schema=None,
                serializer=cast("Any", None),
            )
            == "ok"
        )
        assert retried.calls == 2
        rejected = FakeClient([RuntimeError("bad")])
        with pytest.raises(RuntimeError, match="bad"):
            await config(rejected).create()(
                [],
                cast("Any", None),
                tools=(),
                response_schema=None,
                serializer=cast("Any", None),
            )
        assert rejected.calls == 1
        exhausted = FakeClient([ProviderError(), ProviderError()])
        with pytest.raises(ProviderError):
            await config(exhausted).create()(
                [],
                cast("Any", None),
                tools=(),
                response_schema=None,
                serializer=cast("Any", None),
            )
        assert exhausted.calls == 2

    async def test_custom_profile_uses_given_url_parameters_and_key(self) -> None:
        requests: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            return httpx2.Response(
                200,
                json={
                    "data": [{"b64_json": base64.b64encode(PNG).decode()}],
                    "usage": {"output_tokens": 272},
                },
            )

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
            generator = OpenAIImageGenerator(
                client,
                api_key=TEST_API_KEY,
                model="gpt-image-1-mini",
                url="https://gateway.example.test/v1/images/generations",
                parameters=COMPATIBLE_IMAGE_REQUEST_PARAMETERS,
            )
            image = await generator.generate("a cat")
        assert image.data == PNG
        assert image.output_tokens == 272
        request = requests[0]
        assert str(request.url) == "https://gateway.example.test/v1/images/generations"
        assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
        assert json.loads(request.content) == {
            "model": "gpt-image-1-mini",
            "prompt": "a cat",
            "quality": "low",
            "size": "1024x1024",
            "n": 1,
        }


class TestImageQuotaPolicy:
    async def test_complete_sanitizes_usage_and_skips_missing_reservation(self) -> None:
        store = ScriptedQuotaStore()
        quota = ImageGenerationQuota(
            store,
            owner_user_id=42,
            user_limit=2,
            chat_limit=20,
            timezone="Europe/Moscow",
        )
        await quota.complete(None, output_tokens=5)
        await quota.complete(3, output_tokens=-1)
        await quota.complete(4, output_tokens=0)
        await quota.complete(5, output_tokens=7)
        await quota.complete(6, output_tokens=None)
        assert store.completed == [(3, None), (4, 0), (5, 7), (6, None)]
        await quota.release(None)
        assert store.released == []


class ScriptedGenerator:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.result = GeneratedImage(PNG, "image/png", output_tokens=272)
        self.error: Exception | None = None
        self.delay = 0.0

    async def generate(self, prompt: str) -> GeneratedImage:
        self.prompts.append(prompt)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.result


class ScriptedQuotaStore:
    def __init__(self) -> None:
        self.states = [ImageQuotaState("reserved", 1, 1, 7)]
        self.windows: list[ImageQuotaWindow] = []
        self.calls: list[tuple[int, int]] = []
        self.completed: list[tuple[int, int | None]] = []
        self.released: list[int] = []
        self.release_error: Exception | None = None
        self.complete_error: Exception | None = None

    async def reserve(
        self, *, chat_id: int, user_id: int, window: ImageQuotaWindow
    ) -> ImageQuotaState:
        self.calls.append((chat_id, user_id))
        self.windows.append(window)
        return self.states.pop(0)

    async def complete(self, reservation_id: int, *, output_tokens: int | None) -> None:
        if self.complete_error is not None:
            raise self.complete_error
        self.completed.append((reservation_id, output_tokens))

    async def release(self, reservation_id: int) -> None:
        if self.release_error is not None:
            raise self.release_error
        self.released.append(reservation_id)


class ImageGeneratorOverride(Provider):
    scope = AG2Scope.APP

    def __init__(self, generator: ImageGenerator) -> None:
        super().__init__()
        self._generator = generator

    @provide(override=True)
    def image_generator(self) -> ImageGenerator:
        return self._generator


class QuotaStoreOverride(Provider):
    scope = AG2Scope.APP

    def __init__(self, store: ScriptedQuotaStore) -> None:
        super().__init__()
        self._store = store

    @provide(override=True)
    def images(self) -> ImageGenerationStore:
        return cast("ImageGenerationStore", self._store)


def generate_call(prompt: str = "a cat") -> ToolCallEvent:
    return ToolCallEvent("generate_image", arguments=json.dumps({"prompt": prompt}))


def reaction_call(message_id: int = 1, emoji: str = "🔥") -> ToolCallEvent:
    return ToolCallEvent(
        "set_reaction",
        arguments=json.dumps({"message_id": message_id, "emoji": emoji}),
    )


def image_reply_payload(
    text: str = "", image: str | None = None, reply_to: int | None = None
) -> str:
    message: dict[str, Any] = {"text": text, "reply_to_message_id": reply_to}
    if image is not None:
        message["image"] = image
    return json.dumps({"messages": [message]})


@pytest.mark.usefixtures("_setup")
class TestGenerateImageTool:
    @pytest.fixture
    async def _setup(self, cleanup: AsyncExitStack) -> None:
        self.cleanup = cleanup
        self.bot = Bot("123:TEST")
        self.cleanup.push_async_callback(self.bot.session.close)
        self.requests = AsyncMock(return_value=True)
        request_patch = patch.object(self.bot.session, "make_request", self.requests)
        request_patch.start()
        self.cleanup.callback(request_patch.stop)
        self.generator = ScriptedGenerator()
        self.quota_store = ScriptedQuotaStore()

    async def dialogue(
        self,
        *turns: Turn,
        raise_tool_errors: bool = False,
        settings: Settings | None = None,
    ) -> tuple[Dialogue, TrackingConfig, Agent[ReplyBatch], AsyncMock]:
        config = TrackingConfig(TestConfig(*turns, raise_tool_errors=raise_tool_errors))
        container = create_container(
            settings
            or Settings(
                bot_token="123:TEST",
                openai_api_key=TEST_API_KEY,
                owner_user_id=42,
                image_model="gpt-image-2.6-flare",
            ),
            BotOverride(self.bot),
            MemoryOverride(),
            ModelOverrides(reply=config, decision=TestConfig("false")),
            ImageGeneratorOverride(self.generator),
            QuotaStoreOverride(self.quota_store),
        )
        self.cleanup.push_async_callback(container.close)
        dialogue = await container.get(Dialogue)
        agent = await container.get(Agent[ReplyBatch])
        ask = AsyncMock(wraps=agent.ask)
        ask_patch = patch.object(agent, "ask", ask)
        ask_patch.start()
        self.cleanup.callback(ask_patch.stop)
        return dialogue, config, agent, ask

    async def reply(
        self,
        dialogue: Dialogue,
        *,
        chat_id: int = -123,
        user_id: int = 100,
        image_turn: ImageGenerationTurn | None = None,
        whisper: bool = False,
    ) -> ReplyBatch:
        return await dialogue.reply(
            ReplyRequest(
                (chat_id, None),
                "Draw a cat",
                user_id=user_id,
                user_name="Anna",
                sent_at=SENT_AT,
                message_id=None if whisper else 10,
                is_whisper=whisper,
                ephemeral_message_id=5 if whisper else None,
            ),
            image_turn=image_turn if image_turn is not None else ImageGenerationTurn(),
        )

    def stream(self, ask: AsyncMock) -> MemoryStream:
        return cast("MemoryStream", ask.call_args.kwargs["stream"])

    async def tool_payloads(
        self, stream: MemoryStream, name: str = "generate_image"
    ) -> list[Any]:
        payloads: list[Any] = []
        for event in await stream.history.get_events():
            if (
                isinstance(event, ToolResultEvent)
                and not isinstance(event, ToolErrorEvent)
                and event.name == name
            ):
                part = event.result.parts[0]
                assert isinstance(part, TextInput)
                payloads.append(json.loads(part.content))
        return payloads

    def tool_log(self, caplog: pytest.LogCaptureFixture, message: str) -> dict[str, Any]:
        record = next(
            record
            for record in reversed(caplog.records)
            if record.name == "dashulya.ai.tools.image_generation"
            and record.getMessage() == message
        )
        return cast("dict[str, Any]", json.loads(JsonLogFormatter().format(record)))

    async def tool_errors(
        self, stream: MemoryStream, name: str = "generate_image"
    ) -> list[ToolErrorEvent]:
        return [
            event
            for event in await stream.history.get_events()
            if isinstance(event, ToolErrorEvent) and event.name == name
        ]

    async def test_tool_schema_exposes_only_a_bounded_prompt(self) -> None:
        dialogue, config, _, _ = await self.dialogue(
            generate_call(),
            image_reply_payload("Вот кот", "generated"),
        )
        await self.reply(dialogue)
        schema = next(
            item
            for item in config.calls[0].tools
            if isinstance(item, FunctionToolSchema)
            and item.function.name == "generate_image"
        )
        prompt = schema.function.parameters["properties"]["prompt"]
        assert set(schema.function.parameters["properties"]) == {"prompt"}
        assert prompt["maxLength"] == 1000
        assert "image_id" in (schema.function.description or "")

    async def test_successful_generation_returns_a_handle_and_records_usage(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        self.generator.delay = 0.01
        dialogue, _, _, ask = await self.dialogue(
            generate_call("a cat"),
            image_reply_payload("Вот кот", "generated"),
        )
        turn = ImageGenerationTurn()
        with caplog.at_level("INFO", logger="dashulya.ai.tools.image_generation"):
            result = await self.reply(dialogue, image_turn=turn)
        assert result == ReplyBatch((Reply("Вот кот", image="generated"),))
        assert self.generator.prompts == ["a cat"]
        assert self.quota_store.calls == [(-123, 100)]
        assert self.quota_store.completed == [(7, 272)]
        assert self.quota_store.released == []
        assert turn.image == GeneratedImage(PNG, "image/png", output_tokens=272)
        assert await self.tool_payloads(self.stream(ask)) == [
            {"status": "generated", "image_id": "generated"}
        ]
        event = self.tool_log(caplog, "Image generated")
        assert event["chat_id"] == -123
        assert event["user_id"] == 100
        assert event["output_tokens"] == 272
        assert isinstance(event["duration_ms"], int)
        assert 5 <= event["duration_ms"] < 60_000

    async def test_whitespace_prompt_is_rejected_without_generating(self) -> None:
        dialogue, _, _, ask = await self.dialogue(
            generate_call("   "),
            image_reply_payload("Не получилось"),  # ruff: ignore[ambiguous-unicode-character-string]
        )
        result = await self.reply(dialogue)
        assert result == ReplyBatch((Reply("Не получилось"),))  # ruff: ignore[ambiguous-unicode-character-string]
        assert self.generator.prompts == []
        assert self.quota_store.windows == []
        payload = (await self.tool_payloads(self.stream(ask)))[0]
        assert payload == INVALID_PROMPT_PAYLOAD
        assert self.quota_store.calls == []

    async def test_second_call_in_same_turn_is_denied_by_ag2_governance(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        dialogue, _, _, ask = await self.dialogue(
            generate_call("first"),
            generate_call("second"),
            image_reply_payload("Only one", "generated"),
        )
        with caplog.at_level("WARNING", logger="dashulya.ai.dialogue"):
            result = await self.reply(dialogue)
        assert result == ReplyBatch((Reply("Only one", image="generated"),))
        assert self.generator.prompts == ["first"]
        stream = self.stream(ask)
        assert len(await self.tool_payloads(stream)) == 1
        errors = await self.tool_errors(stream)
        assert len(errors) == 1
        assert "RATE_LIMIT_EXCEEDED" in str(errors[0].error)
        record = next(
            record
            for record in caplog.records
            if record.name == "dashulya.ai.dialogue"
            and record.message == "AI turn tool budget denied"
        )
        event = json.loads(JsonLogFormatter().format(record))
        assert event["reason_codes"] == ["RATE_LIMIT_EXCEEDED"]

    async def test_turn_attempt_guard_rejects_a_second_call_without_governance(
        self,
    ) -> None:
        _, _, agent, _ = await self.dialogue(
            generate_call("first"),
            generate_call("second"),
            image_reply_payload("Only one"),
        )
        stream = MemoryStream()
        turn = ImageGenerationTurn()
        result = await agent.ask(
            "Draw",
            stream=stream,
            variables={"chat_id": -123, "user_id": 100},
            dependencies={"image_turn": turn},
        )
        assert await result.content() == ReplyBatch((Reply("Only one"),))
        assert self.generator.prompts == ["first"]
        payloads = await self.tool_payloads(stream)
        assert payloads == [
            {"status": "generated", "image_id": "generated"},
            ALREADY_ATTEMPTED_PAYLOAD,
        ]
        assert self.quota_store.completed == [(7, 272)]
        assert self.quota_store.calls == [(-123, 100)]

    async def test_limit_exceeded_reports_exact_user_and_chat_figures(
        self, subtests: pytest.Subtests
    ) -> None:
        cases = (
            (ImageQuotaState("user_limit", 2, 5), "user", 2, 2),
            (ImageQuotaState("chat_limit", 1, 20), "chat", 20, 20),
        )
        for state, scope, limit, used in cases:
            with subtests.test(scope=scope):
                self.quota_store.states = [state]
                self.generator.prompts = []
                dialogue, _, _, ask = await self.dialogue(
                    generate_call(),
                    image_reply_payload("Лимит"),
                )
                result = await self.reply(dialogue)
                assert result == ReplyBatch((Reply("Лимит"),))
                assert self.generator.prompts == []
                assert self.quota_store.completed == []
                payload = (await self.tool_payloads(self.stream(ask)))[0]
                assert payload["status"] == "limit_exceeded"
                assert payload["scope"] == scope
                assert (payload["limit"], payload["used"]) == (limit, used)
                assert payload["resets_at"].endswith("T00:00:00+03:00")

    async def test_owner_generations_bypass_quota_storage(self) -> None:
        dialogue, _, _, ask = await self.dialogue(
            generate_call(),
            image_reply_payload("Вот", "generated"),
        )
        result = await self.reply(dialogue, user_id=42)
        assert result == ReplyBatch((Reply("Вот", image="generated"),))
        assert self.generator.prompts == ["a cat"]
        assert self.quota_store.windows == []
        assert self.quota_store.calls == []
        assert self.quota_store.completed == []
        assert (await self.tool_payloads(self.stream(ask)))[0]["status"] == "generated"

    async def test_provider_failure_is_sanitized_and_releases_reservation(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        self.generator.error = RuntimeError("PRIVATE provider body")
        self.generator.delay = 0.01
        dialogue, _, _, ask = await self.dialogue(
            generate_call(),
            image_reply_payload("Не вышло"),  # ruff: ignore[ambiguous-unicode-character-string]
        )
        with caplog.at_level("WARNING", logger="dashulya.ai.tools.image_generation"):
            result = await self.reply(dialogue)
        assert result == ReplyBatch((Reply("Не вышло"),))  # ruff: ignore[ambiguous-unicode-character-string]
        assert self.quota_store.released == [7]
        assert self.quota_store.completed == []
        payload = (await self.tool_payloads(self.stream(ask)))[0]
        assert payload == FAILED_PAYLOAD
        assert "PRIVATE" not in json.dumps(payload)
        assert "PRIVATE" not in caplog.text
        event = self.tool_log(caplog, "Image generation failed")
        assert event["chat_id"] == -123
        assert event["user_id"] == 100
        assert event["error_type"] == "RuntimeError"
        assert 5 <= event["duration_ms"] < 60_000

    async def test_release_failure_keeps_the_failed_status(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        self.generator.error = RuntimeError("provider down")
        self.quota_store.release_error = RuntimeError("database down")
        dialogue, _, _, ask = await self.dialogue(
            generate_call(),
            image_reply_payload("Не вышло"),  # ruff: ignore[ambiguous-unicode-character-string]
        )
        with caplog.at_level("WARNING", logger="dashulya.ai.tools.image_generation"):
            result = await self.reply(dialogue)
        assert result == ReplyBatch((Reply("Не вышло"),))  # ruff: ignore[ambiguous-unicode-character-string]
        payload = (await self.tool_payloads(self.stream(ask)))[0]
        assert payload == FAILED_PAYLOAD
        event = self.tool_log(caplog, "Image reservation release failed")
        assert event["error_type"] == "RuntimeError"
        assert event["chat_id"] == -123
        assert event["user_id"] == 100

    async def test_completion_failure_still_delivers_the_generated_image(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        self.quota_store.complete_error = RuntimeError("database down")
        dialogue, _, _, ask = await self.dialogue(
            generate_call(), image_reply_payload("Вот", "generated")
        )
        turn = ImageGenerationTurn()
        with caplog.at_level("WARNING", logger="dashulya.ai.tools.image_generation"):
            result = await self.reply(dialogue, image_turn=turn)
        assert result == ReplyBatch((Reply("Вот", image="generated"),))
        assert turn.image == GeneratedImage(PNG, "image/png", output_tokens=272)
        assert (await self.tool_payloads(self.stream(ask)))[0] == {
            "status": "generated",
            "image_id": "generated",
        }
        event = self.tool_log(caplog, "Image reservation completion failed")
        assert event["error_type"] == "RuntimeError"
        assert event["chat_id"] == -123
        assert event["user_id"] == 100

    async def test_whisper_returns_unavailable_without_generating(self) -> None:
        dialogue, _, _, ask = await self.dialogue(
            generate_call(),
            image_reply_payload("Не могу"),  # ruff: ignore[ambiguous-unicode-character-string]
        )
        result = await self.reply(dialogue, whisper=True)
        assert result == ReplyBatch((Reply("Не могу"),))  # ruff: ignore[ambiguous-unicode-character-string]
        assert self.generator.prompts == []
        assert self.quota_store.windows == []
        assert self.quota_store.calls == []
        payload = (await self.tool_payloads(self.stream(ask)))[0]
        assert payload == UNAVAILABLE_PAYLOAD

    async def test_missing_or_invalid_context_variables_never_generate(
        self, subtests: pytest.Subtests
    ) -> None:
        for variables in (
            {},
            {"chat_id": 0, "user_id": 100},
            {"chat_id": "-123", "user_id": 100},
            {"chat_id": -123, "user_id": 0},
            {"chat_id": -123, "user_id": True},
        ):
            with subtests.test(variables=variables):
                self.generator.prompts = []
                self.quota_store.windows = []
                _, _, agent, _ = await self.dialogue(
                    generate_call(), image_reply_payload("Unavailable")
                )
                stream = MemoryStream()
                await agent.ask(
                    "Draw",
                    stream=stream,
                    variables=variables,
                    dependencies={"image_turn": ImageGenerationTurn()},
                )
                payload = (await self.tool_payloads(stream))[0]
                assert payload == UNAVAILABLE_PAYLOAD
        assert self.generator.prompts == []
        assert self.quota_store.windows == []
        assert self.quota_store.calls == []

    async def test_incomplete_bound_context_is_unavailable(self) -> None:
        quota = ImageGenerationQuota(
            ScriptedQuotaStore(),
            owner_user_id=42,
            user_limit=2,
            chat_limit=20,
            timezone="Europe/Moscow",
        )
        for chat_id, user_id in ((None, 100), (-123, None)):
            result = await TurnImageGeneration(
                quota, self.generator, chat_id, user_id, ImageGenerationTurn()
            ).generate("a cat")
            assert result == UNAVAILABLE_PAYLOAD
        assert self.generator.prompts == []

    async def test_unknown_image_handle_is_dropped_and_text_remains(self) -> None:
        dialogue, _, _, _ = await self.dialogue(
            generate_call(), image_reply_payload("No image", "bogus")
        )
        result = await self.reply(dialogue)
        assert result == ReplyBatch((Reply("No image"),))

    async def test_image_handle_without_generation_is_dropped(self) -> None:
        dialogue, _, _, _ = await self.dialogue(image_reply_payload("", "generated"))
        result = await self.reply(dialogue)
        assert result == ReplyBatch((
            Reply("Сейчас не удалось подготовить ответ. Попробуй ещё раз."),
        ))

    async def test_turn_tool_budget_denies_calls_after_its_limit_and_resets_per_turn(
        self,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("dashulya.ai.dialogue.TURN_TOOL_BUDGET_USD", 0.004)
        monkeypatch.setattr("dashulya.ai.dialogue.TURN_TOOL_COST_USD", 0.002)
        dialogue, _, _, ask = await self.dialogue(
            reaction_call(1),
            reaction_call(1),
            reaction_call(1),
            image_reply_payload("Done"),
        )
        with caplog.at_level("WARNING", logger="dashulya.ai.dialogue"):
            first = await self.reply(dialogue)
        assert first == ReplyBatch((Reply("Done"),))
        errors = await self.tool_errors(self.stream(ask), name="set_reaction")
        assert len(errors) == 1
        assert "BUDGET_EXCEEDED" in str(errors[0].error)
        record = next(
            record
            for record in caplog.records
            if record.name == "dashulya.ai.dialogue"
            and record.message == "AI turn tool budget denied"
        )
        event = json.loads(JsonLogFormatter().format(record))
        assert event["reason_codes"] == ["BUDGET_EXCEEDED"]
        second = await self.reply(dialogue)
        assert second == ReplyBatch((Reply("Done"),))
        reactions = [
            call.args[1]
            for call in self.requests.call_args_list
            if isinstance(call.args[1], SetMessageReaction)
        ]
        # Each turn gets a fresh budget: two allowed reactions per turn, not two total.
        assert len(reactions) == 4


@pytest.mark.usefixtures("_setup")
class TestImageDelivery:
    @pytest.fixture
    async def _setup(self, cleanup: AsyncExitStack) -> None:
        self.cleanup = cleanup
        self.bot = Bot("123:TEST")
        self.cleanup.push_async_callback(self.bot.session.close)
        self.requests = AsyncMock(return_value=True)
        request_patch = patch.object(self.bot.session, "make_request", self.requests)
        request_patch.start()
        self.cleanup.callback(request_patch.stop)
        self.batch = ReplyBatch((Reply("Кот", image="generated"),))
        self.dialogue = AsyncMock(spec=Dialogue)
        self.dialogue.delivery = MagicMock(return_value=nullcontext())

        async def answer(
            request: ReplyRequest, image_turn: ImageGenerationTurn | None = None
        ) -> ReplyBatch:
            if image_turn is not None:
                image_turn.image = GeneratedImage(PNG, "image/png")
            return self.batch

        self.dialogue.reply.side_effect = answer
        self.delivery = ReplyDelivery(
            self.bot,
            self.dialogue,
            TelegramImages(self.bot, max_bytes=20_000_000),
            TelegramStickers(self.bot),
        )

    async def message(self, chat: dict[str, Any] | None = None, **fields: Any) -> None:
        incoming = Message.model_validate({
            "message_id": 1,
            "date": datetime(2026, 10, 27, tzinfo=UTC),
            "chat": chat or {"id": 42, "type": "private", "first_name": "Anna"},
            "from": {"id": 42, "is_bot": False, "first_name": "Anna"},
            "text": "Нарисуй кота",
            **fields,
        }).as_(self.bot)
        await self.delivery.reply(incoming)

    def photos(self) -> list[SendPhoto]:
        return [
            call.args[1]
            for call in self.requests.call_args_list
            if isinstance(call.args[1], SendPhoto)
        ]

    def replies(self) -> list[SendMessage]:
        return [
            call.args[1]
            for call in self.requests.call_args_list
            if isinstance(call.args[1], SendMessage)
        ]

    async def test_photo_delivery_sends_the_upload_photo_chat_action(self) -> None:
        actions: list[str] = []
        uploaded = asyncio.Event()

        async def request(bot: Bot, method: Any, **kwargs: Any) -> bool:
            if isinstance(method, SendChatAction):
                actions.append(method.action)
                if method.action == "upload_photo":
                    uploaded.set()
            elif isinstance(method, SendPhoto):
                await asyncio.wait_for(uploaded.wait(), timeout=1)
            return True

        self.requests.side_effect = request
        await self.message()
        assert "upload_photo" in actions
        assert len(self.photos()) == 1

    async def test_image_reply_is_sent_as_photo_with_caption_and_reply_target(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        self.batch = ReplyBatch((
            Reply("**Кот**", image="generated"),
            Reply("Хвост"),
        ))
        with caplog.at_level("INFO", logger="dashulya.bot.replies"):
            await self.message(
                chat={
                    "id": -123,
                    "type": "supergroup",
                    "title": "Group",
                    "is_forum": True,
                },
                is_topic_message=True,
                message_thread_id=7,
            )
        photos = self.photos()
        assert len(photos) == 1
        photo = photos[0]
        assert photo.chat_id == -123
        assert photo.message_thread_id == 7
        assert photo.caption == "Кот"
        assert [entity.type for entity in photo.caption_entities or []] == ["bold"]
        assert photo.reply_parameters is not None
        assert photo.reply_parameters.message_id == 1
        assert photo.reply_parameters.allow_sending_without_reply is True
        buffered = photo.photo
        assert getattr(buffered, "data", None) == PNG
        sent = self.replies()
        assert [item.text for item in sent] == ["Хвост"]
        assert sent[0].reply_parameters is None
        event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        assert event["chunk_count"] == 2

    async def test_image_boundary_caption_and_long_caption_split(
        self, subtests: pytest.Subtests
    ) -> None:
        for length, stays_caption in ((1024, True), (1025, False)):
            with subtests.test(length=length):
                self.requests.reset_mock()
                text = "x" * length
                self.batch = ReplyBatch((Reply(text, image="generated"),))
                await self.message()
                photo = self.photos()[0]
                sent = self.replies()
                if stays_caption:
                    assert photo.caption == text
                    assert sent == []
                else:
                    assert photo.caption is None
                    assert [item.text for item in sent] == [text]
                    assert sent[0].reply_parameters is not None
                    assert sent[0].reply_parameters.message_id == 1

    async def test_photo_and_text_keep_direct_messages_topic(self) -> None:
        self.batch = ReplyBatch((Reply("Кот", image="generated"), Reply("Хвост")))
        await self.message(direct_messages_topic={"topic_id": 77})
        assert self.photos()[0].direct_messages_topic_id == 77
        assert self.replies()[0].direct_messages_topic_id == 77

    async def test_generated_image_is_delivered_when_final_model_call_fails(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def failing(
            request: ReplyRequest, image_turn: ImageGenerationTurn | None = None
        ) -> ReplyBatch:
            assert image_turn is not None
            image_turn.image = GeneratedImage(PNG, "image/png")
            failure = RuntimeError("PRIVATE provider body")
            raise failure

        self.dialogue.reply.side_effect = failing
        with caplog.at_level("WARNING", logger="dashulya.bot.replies"):
            await self.message()
        photos = self.photos()
        assert len(photos) == 1
        assert photos[0].caption is None
        assert photos[0].reply_parameters is not None
        assert photos[0].reply_parameters.message_id == 1
        assert self.replies() == []
        assert "PRIVATE" not in caplog.text

    async def test_photo_filename_matches_media_type(
        self, subtests: pytest.Subtests
    ) -> None:
        cases = (
            ("image/png", "generated.png"),
            ("image/jpeg", "generated.jpg"),
            ("image/webp", "generated.webp"),
            ("image/gif", "generated.png"),
        )
        for media_type, filename in cases:
            with subtests.test(media_type=media_type):
                self.requests.reset_mock()

                async def answer(
                    request: ReplyRequest,
                    image_turn: ImageGenerationTurn | None = None,
                    media_type: str = media_type,
                ) -> ReplyBatch:
                    assert image_turn is not None
                    image_turn.image = GeneratedImage(PNG, media_type)
                    return ReplyBatch((Reply(image="generated"),))

                self.dialogue.reply.side_effect = answer
                await self.message()
                photo = self.photos()[0]
                assert isinstance(photo.photo, BufferedInputFile)
                assert photo.photo.filename == filename

    async def test_missing_generated_image_logs_warning_and_keeps_text(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def answer(
            request: ReplyRequest, image_turn: ImageGenerationTurn | None = None
        ) -> ReplyBatch:
            return ReplyBatch((Reply("Text", image="generated"),))

        self.dialogue.reply.side_effect = answer
        with caplog.at_level("WARNING", logger="dashulya.bot.replies"):
            await self.message()
        assert self.photos() == []
        assert [item.text for item in self.replies()] == ["Text"]
        record = next(
            record for record in caplog.records if record.name == "dashulya.bot.replies"
        )
        event = json.loads(JsonLogFormatter().format(record))
        assert event["message"] == "Generated image unavailable for delivery"
        assert event["chat_id"] == 42
        assert event["message_id"] == 1

    async def test_text_followed_by_image_counts_both_sent_messages(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        self.batch = ReplyBatch((Reply("First"), Reply(image="generated")))
        with caplog.at_level("INFO", logger="dashulya.bot.replies"):
            await self.message()
        assert [item.text for item in self.replies()] == ["First"]
        assert len(self.photos()) == 1
        record = next(
            record
            for record in caplog.records
            if record.name == "dashulya.bot.replies"
            and record.message == "AI reply delivered"
        )
        event = json.loads(JsonLogFormatter().format(record))
        assert event["chunk_count"] == 2

    async def test_image_only_reply_has_no_caption(self) -> None:
        self.batch = ReplyBatch((Reply(image="generated"),))
        await self.message()
        photo = self.photos()[0]
        assert photo.caption is None
        assert photo.caption_entities is None
        assert self.replies() == []

    async def test_photo_send_failure_is_not_retried_and_stops_the_batch(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        self.batch = ReplyBatch((
            Reply("Кот", image="generated"),
            Reply("Must not be sent"),
        ))

        async def request(bot: Bot, method: TelegramMethod[Any], **kwargs: Any) -> Any:
            if isinstance(method, SendPhoto):
                raise TelegramNetworkError(method, "PRIVATE response after sending")
            return True

        self.requests.side_effect = request
        with (
            pytest.raises(TelegramNetworkError),
            caplog.at_level("WARNING", logger="dashulya.bot.replies"),
        ):
            await self.message()
        assert len(self.photos()) == 1
        assert self.replies() == []
        event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        assert event["message"] == "AI reply delivery failed"
        assert event["delivery_stage"] == "send"
        assert event["chunk_count"] == 0
        assert "PRIVATE" not in json.dumps(event)

    async def test_sent_photo_is_captured_with_caption_and_trigger(self) -> None:
        recorded = AsyncMock(spec=MessageRecorder)
        self.bot.session.middleware(
            CaptureSentMessagesMiddleware(
                recorded, activated_group_registry(), owner_user_id=42
            )
        )
        self.batch = ReplyBatch((Reply("Кот", image="generated"),))

        async def request(bot: Bot, method: TelegramMethod[Any], **kwargs: Any) -> Any:
            if isinstance(method, SendPhoto):
                return Message.model_validate({
                    "message_id": 300,
                    "date": 1700000000,
                    "chat": {"id": -123, "type": "supergroup", "title": "Group"},
                    "from": {"id": bot.id, "is_bot": True, "first_name": "Dashulya"},
                    "caption": method.caption,
                    "photo": [
                        {
                            "file_id": "photo-id",
                            "file_unique_id": "photo-unique",
                            "width": 816,
                            "height": 816,
                            "file_size": len(PNG),
                        }
                    ],
                })
            return True

        self.requests.side_effect = request
        await self.message(chat={"id": -123, "type": "supergroup", "title": "Group"})
        rows = [call.args[0] for call in recorded.record.await_args_list]
        assert len(rows) == 1
        row = rows[0]
        assert row.text == "Кот"
        assert row.media_type == "photo"
        assert row.image_file is not None
        assert row.image_file.file_id == "photo-id"
        assert row.message_id == 300
        assert row.reply_to_id == 1
        assert row.trigger_message_id == 1


class TestReplyImageValidation:
    def test_caption_and_image_are_allowed(self) -> None:
        reply = Reply("Короткая подпись", 10, image="generated")
        assert reply.text == "Короткая подпись"
        assert reply.image == "generated"
        assert reply.reply_to_message_id == 10

    def test_sticker_cannot_combine_with_text_or_image(self) -> None:
        with pytest.raises(ValueError, match="text or a sticker"):
            Reply("Caption", sticker="joy")
        with pytest.raises(ValueError, match="sticker and an image"):
            Reply(sticker="joy", image="generated")
