"""Conversational image generation tool and its per-turn image state."""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import Annotated

from ag2 import Depends, Inject, Variable
from ag2.tools import tool
from dishka_ag2 import FromDishka, inject
from pydantic import Field

from dashulya.domain.images import (
    GeneratedImage,
    ImageGenerationQuota,
    ImageGenerator,
    ImageQuotaDecision,
)
from dashulya.observability import exception_fields

logger = logging.getLogger(__name__)

IMAGE_PROMPT_MAX_CHARS = 1000
IMAGE_HANDLE = "generated"


@dataclass
class ImageGenerationTurn:
    """One turn's generated image bytes and its single-generation allowance."""

    attempted: bool = False
    image: GeneratedImage | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _limit_payload(decision: ImageQuotaDecision) -> dict[str, object]:
    scope = "user" if decision.reason == "user_limit" else "chat"
    return {
        "status": "limit_exceeded",
        "scope": scope,
        "limit": decision.user_limit if scope == "user" else decision.chat_limit,
        "used": decision.user_used if scope == "user" else decision.chat_used,
        "resets_at": decision.resets_at.isoformat(),
    }


@dataclass(frozen=True)
class TurnImageGeneration:
    """Application-bound context for one image-generation tool call."""

    quota: ImageGenerationQuota
    generator: ImageGenerator
    chat_id: int | None
    user_id: int | None
    turn: ImageGenerationTurn | None

    def _fields(self) -> dict[str, object]:
        return {"chat_id": self.chat_id, "user_id": self.user_id}

    async def generate(self, prompt: str) -> dict[str, object]:
        if self.turn is None or self.chat_id is None or self.user_id is None:
            return {
                "status": "unavailable",
                "message": (
                    "Image generation is unavailable in a private whisper or without "
                    "chat context. Say so and suggest asking in an ordinary group or "
                    "private message instead."
                ),
            }
        async with self.turn.lock:
            if self.turn.attempted:
                return {
                    "status": "already_attempted",
                    "message": (
                        "Only one image generation is allowed per turn. Answer "
                        "without another attempt."
                    ),
                }
            self.turn.attempted = True
        decision = await self.quota.reserve(chat_id=self.chat_id, user_id=self.user_id)
        if not decision.allowed:
            return _limit_payload(decision)
        started = perf_counter()
        try:
            image = await self.generator.generate(prompt)
        except Exception as error:
            try:
                await self.quota.release(decision.reservation_id)
            except Exception as release_error:
                logger.warning(
                    "Image reservation release failed",
                    extra={**self._fields(), **exception_fields(release_error)},
                )
            logger.warning(
                "Image generation failed",
                extra={
                    **self._fields(),
                    "duration_ms": round((perf_counter() - started) * 1000),
                    **exception_fields(error),
                },
            )
            return {
                "status": "failed",
                "message": (
                    "The image could not be generated. Say so; do not retry in this turn."
                ),
            }
        try:
            await self.quota.complete(
                decision.reservation_id, output_tokens=image.output_tokens
            )
        except Exception as error:
            logger.warning(
                "Image reservation completion failed",
                extra={**self._fields(), **exception_fields(error)},
            )
        self.turn.image = image
        logger.info(
            "Image generated",
            extra={
                **self._fields(),
                "duration_ms": round((perf_counter() - started) * 1000),
                "output_tokens": image.output_tokens,
            },
        )
        return {"status": "generated", "image_id": IMAGE_HANDLE}


@inject
async def get_turn_image_generation(
    chat_id: Annotated[int | None, Variable(default=None)],
    user_id: Annotated[int | None, Variable(default=None)],
    turn: Annotated[ImageGenerationTurn | None, Inject("image_turn", default=None)],
    quota: FromDishka[ImageGenerationQuota],
    generator: FromDishka[ImageGenerator],
) -> TurnImageGeneration:
    valid_chat = type(chat_id) is int and chat_id != 0
    valid_user = type(user_id) is int and user_id > 0
    state = (
        turn
        if isinstance(turn, ImageGenerationTurn) and valid_chat and valid_user
        else None
    )
    return TurnImageGeneration(
        quota,
        generator,
        chat_id if valid_chat else None,
        user_id if valid_user else None,
        state,
    )


@tool
async def generate_image(
    prompt: Annotated[
        str,
        Field(
            strict=True,
            min_length=1,
            max_length=IMAGE_PROMPT_MAX_CHARS,
            description=(
                "Concrete visual description for the image model: subject, style and "
                "composition. Use the current request's language; include no personal "
                "data or credentials."
            ),
        ),
    ],
    *,
    images: Annotated[
        TurnImageGeneration, Depends(get_turn_image_generation, cast=False)
    ],
) -> str:
    """Generate one image for this conversation turn and return its handle.

    The image is delivered with this turn's reply: put the returned image_id in
    one Reply's image field. That Reply's text becomes the photo caption, so keep
    it short (up to 1024 characters). At most one generation is allowed per turn;
    after a successful call finish the turn promptly without other tool calls.

    Results are JSON objects:
    - generated: image_id is the handle for a Reply's image field.
    - limit_exceeded: the account or chat reached its daily limit. scope is "user"
      or "chat"; limit and used are exact counts; resets_at is when the limit
      resets. Explain these exact numbers and never suggest bypassing the limit.
    - failed: the image could not be created; say so and do not retry in this turn.
    - already_attempted: this turn already tried generation; answer without another attempt.
    - invalid_prompt: the prompt was blank; write a concrete visual description.
    - unavailable: generation is unavailable in private whispers or without chat
      context; say so and suggest asking in an ordinary group or private message.
    """
    cleaned = prompt.strip()
    if not cleaned:
        return json.dumps({
            "status": "invalid_prompt",
            "message": "Write a concrete visual description in the prompt.",
        })
    return json.dumps(await images.generate(cleaned), ensure_ascii=False)
