"""Daily image-generation quotas on real PostgreSQL."""

import asyncio
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from dashulya.database import Database
from dashulya.domain.images import ImageGenerationQuota, ImageQuotaDecision
from dashulya.storage.image_generations import ImageGenerationStore

TOKYO = ZoneInfo("Asia/Tokyo")
NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


@pytest.mark.usefixtures("_setup")
class TestImageQuota:
    @pytest.fixture
    async def _setup(self, database: Database) -> None:
        self.store = ImageGenerationStore(database)
        self.quota = ImageGenerationQuota(
            self.store,
            owner_user_id=42,
            user_limit=2,
            chat_limit=3,
            timezone="Asia/Tokyo",
        )

    async def reserve(
        self,
        *,
        chat_id: int = -100,
        user_id: int = 100,
        now: datetime = NOW,
    ) -> ImageQuotaDecision:
        return await self.quota.reserve(chat_id=chat_id, user_id=user_id, now=now)

    async def test_owner_is_unlimited_and_records_no_reservations(self) -> None:
        for _ in range(5):
            decision = await self.reserve(user_id=42)
            assert decision.allowed
            assert decision.reason == "owner"
            assert decision.reservation_id is None
            assert decision.user_used == 0
            assert decision.chat_used == 0
            assert decision.user_limit == 2
            assert decision.chat_limit == 3
            assert decision.resets_at == datetime(2026, 12, 18, 0, 0, tzinfo=TOKYO)
        await self.quota.complete(None, output_tokens=12)
        await self.quota.release(None)

    async def test_user_gets_two_generations_per_day_across_all_chats(self) -> None:
        first = await self.reserve(chat_id=-100)
        second = await self.reserve(chat_id=-200)
        assert first.allowed
        assert first.reason == "reserved"
        assert (first.user_used, first.chat_used) == (1, 1)
        assert second.allowed
        assert (second.user_used, second.chat_used) == (2, 1)
        assert first.reservation_id is not None
        denied = await self.reserve(chat_id=-300)
        assert not denied.allowed
        assert denied.reason == "user_limit"
        assert (denied.user_used, denied.chat_used) == (2, 0)
        assert denied.user_limit == 2
        assert denied.reservation_id is None

    async def test_chat_limit_counts_other_participants_but_not_the_owner(self) -> None:
        assert (await self.reserve(chat_id=-100, user_id=43)).allowed
        assert (await self.reserve(chat_id=-100, user_id=43)).allowed
        assert (await self.reserve(chat_id=-100, user_id=44)).allowed
        denied = await self.reserve(chat_id=-100, user_id=45)
        assert not denied.allowed
        assert denied.reason == "chat_limit"
        assert (denied.chat_used, denied.chat_limit) == (3, 3)
        assert denied.user_used == 0
        assert (await self.reserve(chat_id=-100, user_id=42)).allowed
        assert (await self.reserve(chat_id=-100, user_id=42)).allowed
        assert (await self.reserve(chat_id=-200, user_id=44)).allowed

    async def test_calendar_day_resets_at_local_midnight(self) -> None:
        late = datetime(2026, 12, 17, 14, 59, tzinfo=UTC)
        next_day = datetime(2026, 12, 17, 15, 0, tzinfo=UTC)
        assert (await self.reserve(now=late)).allowed
        assert (await self.reserve(now=late)).allowed
        denied = await self.reserve(now=late)
        assert not denied.allowed
        assert denied.resets_at == datetime(2026, 12, 18, 0, 0, tzinfo=TOKYO)
        assert (await self.reserve(now=next_day)).allowed
        assert (await self.reserve(now=next_day)).allowed
        assert (await self.reserve(now=next_day)).reason == "user_limit"

    async def test_failed_generation_releases_only_its_reservation(self) -> None:
        first = await self.reserve()
        second = await self.reserve()
        await self.quota.release(second.reservation_id)
        third = await self.reserve()
        assert third.allowed
        assert (await self.reserve()).reason == "user_limit"
        await self.quota.complete(first.reservation_id, output_tokens=321)
        await self.quota.release(first.reservation_id)
        assert (await self.reserve()).reason == "user_limit"

    async def test_stale_reservations_stop_counting(self) -> None:
        await self.reserve(now=NOW)
        await self.reserve(now=NOW + timedelta(minutes=5))
        assert (await self.reserve(now=NOW + timedelta(minutes=11))).allowed
        assert (
            await self.reserve(now=NOW + timedelta(minutes=11))
        ).reason == "user_limit"

    async def test_concurrent_reservations_cannot_exceed_the_user_limit(self) -> None:
        await self.reserve(user_id=50)
        results = await asyncio.gather(self.reserve(user_id=50), self.reserve(user_id=50))
        assert sorted(item.allowed for item in results) == [False, True]
        assert [item.reason for item in results if not item.allowed] == ["user_limit"]

    async def test_concurrent_reservations_cannot_exceed_the_chat_limit(self) -> None:
        await self.reserve(user_id=51)
        await self.reserve(user_id=52)
        results = await asyncio.gather(self.reserve(user_id=53), self.reserve(user_id=54))
        assert sorted(item.allowed for item in results) == [False, True]
        assert [item.reason for item in results if not item.allowed] == ["chat_limit"]

    async def test_invalid_limits_and_identities_are_rejected(self) -> None:
        invalid_owner = (
            (0, 2, 3, timedelta(minutes=10), "The owner user ID must be positive."),
            (-1, 2, 3, timedelta(minutes=10), "The owner user ID must be positive."),
            (
                42,
                0,
                3,
                timedelta(minutes=10),
                "Image generation limits must be positive.",
            ),
            (
                42,
                2,
                0,
                timedelta(minutes=10),
                "Image generation limits must be positive.",
            ),
            (42, 2, 3, timedelta(0), "Stale reservation age must be positive."),
        )
        for owner, user_limit, chat_limit, stale_after, message in invalid_owner:
            with pytest.raises(ValueError, match="positive") as error:
                ImageGenerationQuota(
                    self.store,
                    owner_user_id=owner,
                    user_limit=user_limit,
                    chat_limit=chat_limit,
                    timezone="Asia/Tokyo",
                    stale_after=stale_after,
                )
            assert str(error.value) == message
        with pytest.raises(ValueError, match="positive") as error:
            await self.reserve(user_id=0)
        assert str(error.value) == "Telegram user IDs must be positive."
        with pytest.raises(ValueError, match="positive") as error:
            await self.reserve(user_id=-5)
        assert str(error.value) == "Telegram user IDs must be positive."
        with pytest.raises(ValueError, match="nonzero") as error:
            await self.reserve(chat_id=0)
        assert str(error.value) == "Telegram chat IDs must be nonzero."
        with pytest.raises(ValueError, match="timezone") as error:
            await self.reserve(now=datetime.fromisoformat("2026-12-17T12:00:00"))
        assert str(error.value) == "Reservation time must include a timezone."
        quota = ImageGenerationQuota(
            self.store,
            owner_user_id=1,
            user_limit=1,
            chat_limit=1,
            timezone="Asia/Tokyo",
            stale_after=timedelta(seconds=1),
        )
        assert (await quota.reserve(chat_id=-55, user_id=1, now=NOW)).allowed
