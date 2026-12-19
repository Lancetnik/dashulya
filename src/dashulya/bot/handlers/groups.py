from aiogram import F, Router
from aiogram.enums import ChatMemberStatus
from aiogram.filters import Command
from aiogram.types import ChatMemberUnion, ChatMemberUpdated, Message
from dishka.integrations.aiogram import FromDishka, inject

from dashulya.bot.middlewares.group_tracking import GROUP_TYPES, observation
from dashulya.domain.groups import Group, GroupRegistry


@inject
async def list_groups(message: Message, groups: FromDishka[GroupRegistry]) -> None:
    for text in await groups.messages():
        await message.answer(text)


def _present(member: ChatMemberUnion) -> bool:
    return member.status in {
        ChatMemberStatus.CREATOR,
        ChatMemberStatus.ADMINISTRATOR,
        ChatMemberStatus.MEMBER,
    } or (member.status == ChatMemberStatus.RESTRICTED and member.is_member)


@inject
async def track_participant(
    event: ChatMemberUpdated, groups: FromDishka[GroupRegistry]
) -> None:
    member = event.new_chat_member
    state = observation(
        member.user,
        event.date,
        "absent"
        if not _present(member)
        else "present"
        if _present(event.old_chat_member)
        else "joined",
    )
    await groups.observe_member(event.chat.id, state)


@inject
async def track_membership(
    event: ChatMemberUpdated, groups: FromDishka[GroupRegistry]
) -> None:
    await groups.membership(
        Group(
            event.chat.id, event.chat.title or "Группа без названия", event.chat.username
        ),
        present=_present(event.new_chat_member),
    )


def create_router() -> Router:
    router = Router(name=__name__)
    router.message.register(list_groups, Command("groups"))
    router.chat_member.register(track_participant, F.chat.type.in_(GROUP_TYPES))
    router.my_chat_member.register(track_membership, F.chat.type.in_(GROUP_TYPES))
    return router
