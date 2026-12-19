"""Generated-image contracts, daily quota policy and its persistence interface."""

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Literal, Protocol
from zoneinfo import ZoneInfo

STALE_RESERVATION_AFTER = timedelta(minutes=10)


@dataclass(frozen=True)
class GeneratedImage:
    """One generated image with the provider-reported output token count."""

    data: bytes = field(repr=False)
    media_type: str = "image/png"
    output_tokens: int | None = None


class ImageGenerator(Protocol):
    async def generate(self, prompt: str) -> GeneratedImage: ...


type ImageQuotaStatus = Literal["reserved", "user_limit", "chat_limit"]
type ImageQuotaReason = Literal["owner", "reserved", "user_limit", "chat_limit"]


@dataclass(frozen=True)
class ImageQuotaWindow:
    """Trusted calendar-day bounds and limits for one reservation attempt."""

    now: datetime
    day_start: datetime
    day_end: datetime
    stale_before: datetime
    user_limit: int
    chat_limit: int


@dataclass(frozen=True)
class ImageQuotaState:
    """Storage outcome of one atomic reservation attempt."""

    status: ImageQuotaStatus
    user_used: int
    chat_used: int
    reservation_id: int | None = None


@dataclass(frozen=True)
class ImageQuotaDecision:
    """Quota decision exposed to the tool, including exact figures for replies."""

    allowed: bool
    reason: ImageQuotaReason
    user_used: int
    chat_used: int
    user_limit: int
    chat_limit: int
    resets_at: datetime
    reservation_id: int | None = None


class ImageQuotaRepository(Protocol):
    async def reserve(
        self,
        *,
        chat_id: int,
        user_id: int,
        window: ImageQuotaWindow,
    ) -> ImageQuotaState: ...

    async def complete(
        self, reservation_id: int, *, output_tokens: int | None
    ) -> None: ...

    async def release(self, reservation_id: int) -> None: ...


class ImageGenerationQuota:
    """Owner bypass plus daily per-account and per-chat generation limits.

    The owner is never recorded or limited. Other senders share one daily
    account allowance across all chats and one daily allowance per chat.
    Calendar days follow the configured local timezone.
    """

    def __init__(
        self,
        store: ImageQuotaRepository,
        *,
        owner_user_id: int,
        user_limit: int,
        chat_limit: int,
        timezone: str,
        stale_after: timedelta = STALE_RESERVATION_AFTER,
    ) -> None:
        if owner_user_id <= 0:
            error_message = "The owner user ID must be positive."
            raise ValueError(error_message)
        if user_limit <= 0 or chat_limit <= 0:
            error_message = "Image generation limits must be positive."
            raise ValueError(error_message)
        if stale_after <= timedelta(0):
            error_message = "Stale reservation age must be positive."
            raise ValueError(error_message)
        self._store = store
        self._owner_user_id = owner_user_id
        self._user_limit = user_limit
        self._chat_limit = chat_limit
        self._timezone = ZoneInfo(timezone)
        self._stale_after = stale_after

    def _day_bounds(self, now: datetime) -> tuple[datetime, datetime]:
        local = now.astimezone(self._timezone)
        start = datetime.combine(local.date(), time.min, tzinfo=self._timezone)
        end = datetime.combine(
            local.date() + timedelta(days=1), time.min, tzinfo=self._timezone
        )
        return start, end

    async def reserve(
        self, *, chat_id: int, user_id: int, now: datetime | None = None
    ) -> ImageQuotaDecision:
        if user_id <= 0:
            error_message = "Telegram user IDs must be positive."
            raise ValueError(error_message)
        if chat_id == 0:
            error_message = "Telegram chat IDs must be nonzero."
            raise ValueError(error_message)
        moment = datetime.now(self._timezone) if now is None else now
        if moment.utcoffset() is None:
            error_message = "Reservation time must include a timezone."
            raise ValueError(error_message)
        day_start, day_end = self._day_bounds(moment)
        if user_id == self._owner_user_id:
            return ImageQuotaDecision(
                allowed=True,
                reason="owner",
                user_used=0,
                chat_used=0,
                user_limit=self._user_limit,
                chat_limit=self._chat_limit,
                resets_at=day_end,
            )
        state = await self._store.reserve(
            chat_id=chat_id,
            user_id=user_id,
            window=ImageQuotaWindow(
                now=moment,
                day_start=day_start,
                day_end=day_end,
                stale_before=moment - self._stale_after,
                user_limit=self._user_limit,
                chat_limit=self._chat_limit,
            ),
        )
        return ImageQuotaDecision(
            allowed=state.status == "reserved",
            reason=state.status,
            user_used=state.user_used,
            chat_used=state.chat_used,
            user_limit=self._user_limit,
            chat_limit=self._chat_limit,
            resets_at=day_end,
            reservation_id=state.reservation_id,
        )

    async def complete(
        self, reservation_id: int | None, *, output_tokens: int | None
    ) -> None:
        if reservation_id is None:
            return
        if output_tokens is not None and output_tokens < 0:
            output_tokens = None
        await self._store.complete(reservation_id, output_tokens=output_tokens)

    async def release(self, reservation_id: int | None) -> None:
        if reservation_id is None:
            return
        await self._store.release(reservation_id)
