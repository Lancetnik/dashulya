from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Literal

from aiogram import BaseMiddleware
from aiogram.enums import ChatType
from aiogram.types import Message, TelegramObject, User

from dashulya.bot.messages import is_whisper
from dashulya.domain.groups import Group, GroupRegistry, MemberObservation

GROUP_TYPES = {ChatType.GROUP, ChatType.SUPERGROUP}


def observation(
    user: User, date: datetime, state: Literal["present", "joined", "absent"] = "present"
) -> MemberObservation:
    return MemberObservation(
        user.id, user.full_name, user.username, user.is_bot, date, state
    )


class TrackGroupsMiddleware(BaseMiddleware):
    def __init__(self, groups: GroupRegistry) -> None:
        self._groups = groups

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        # This middleware is registered on the message observer.
        assert isinstance(event, Message)
        if event.chat.type in GROUP_TYPES:
            group = Group(
                event.chat.id,
                event.chat.title or "Группа без названия",
                event.chat.username,
            )
            if (
                event.left_chat_member is not None
                and event.left_chat_member.id == data["bot"].id
            ):
                await self._groups.membership(group, present=False)
            else:
                await self._groups.observe(
                    group,
                    migrated_to=event.migrate_to_chat_id,
                    migrated_from=event.migrate_from_chat_id,
                )
                if (
                    event.migrate_to_chat_id is None
                    and event.migrate_from_chat_id is None
                ):
                    if event.left_chat_member:
                        await self._groups.observe_member(
                            group.chat_id,
                            observation(event.left_chat_member, event.date, "absent"),
                        )
                    elif event.new_chat_members:
                        for user in event.new_chat_members:
                            await self._groups.observe_member(
                                group.chat_id, observation(user, event.date, "joined")
                            )
                    elif (
                        event.from_user
                        and not event.sender_chat
                        and not is_whisper(event)
                    ):
                        await self._groups.observe_member(
                            group.chat_id, observation(event.from_user, event.date)
                        )
        return await handler(event, data)
