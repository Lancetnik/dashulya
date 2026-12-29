"""PostgreSQL reservation log for daily image-generation limits."""

from dashulya.database import Database
from dashulya.domain.images import ImageQuotaState, ImageQuotaWindow


class ImageGenerationStore:
    """Serialize reservations per account and chat before counting the day."""

    def __init__(self, database: Database) -> None:
        self.database = database

    async def reserve(
        self,
        *,
        chat_id: int,
        user_id: int,
        window: ImageQuotaWindow,
    ) -> ImageQuotaState:
        async with self.database.connection() as connection, connection.transaction():
            # User keys are positive and group chat keys are negative; fixed
            # account-then-chat acquisition order prevents lock cycles.
            await connection.execute("SELECT pg_advisory_xact_lock(%s)", (user_id,))
            await connection.execute("SELECT pg_advisory_xact_lock(%s)", (chat_id,))
            await connection.execute(
                "DELETE FROM image_generations WHERE created_at < %s",
                (window.day_start,),
            )
            cursor = await connection.execute(
                """SELECT
                    (SELECT count(*) FROM image_generations
                     WHERE user_id=%s AND created_at >= %s AND created_at < %s
                       AND (status='generated'
                            OR (status='reserved' AND created_at >= %s))) AS user_used,
                    (SELECT count(*) FROM image_generations
                     WHERE chat_id=%s AND created_at >= %s AND created_at < %s
                       AND (status='generated'
                            OR (status='reserved' AND created_at >= %s))) AS chat_used""",
                (
                    user_id,
                    window.day_start,
                    window.day_end,
                    window.stale_before,
                    chat_id,
                    window.day_start,
                    window.day_end,
                    window.stale_before,
                ),
            )
            row = await cursor.fetchone()
            assert row is not None
            user_used = int(row["user_used"])
            chat_used = int(row["chat_used"])
            if user_used >= window.user_limit:
                return ImageQuotaState("user_limit", user_used, chat_used)
            if chat_used >= window.chat_limit:
                return ImageQuotaState("chat_limit", user_used, chat_used)
            cursor = await connection.execute(
                """INSERT INTO image_generations (chat_id, user_id, created_at, status)
                   VALUES (%s, %s, %s, 'reserved') RETURNING id""",
                (chat_id, user_id, window.now),
            )
            inserted = await cursor.fetchone()
            assert inserted is not None
            return ImageQuotaState(
                "reserved", user_used + 1, chat_used + 1, int(inserted["id"])
            )

    async def complete(self, reservation_id: int, *, output_tokens: int | None) -> None:
        async with self.database.connection() as connection:
            await connection.execute(
                """UPDATE image_generations SET status='generated', output_tokens=%s
                   WHERE id=%s AND status='reserved'""",
                (output_tokens, reservation_id),
            )

    async def release(self, reservation_id: int) -> None:
        async with self.database.connection() as connection:
            await connection.execute(
                "UPDATE image_generations SET status='failed' WHERE id=%s AND status='reserved'",
                (reservation_id,),
            )
