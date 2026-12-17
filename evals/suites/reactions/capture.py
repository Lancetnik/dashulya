"""Run via stdin in the agent container. stdout is private JSONL, not logs."""

import asyncio
import json
import logging
import sys
from dataclasses import replace
from datetime import datetime
from typing import Any
from unittest.mock import Mock

import httpx2
from ag2.config import OpenAIResponsesConfig
from dishka import Provider, provide
from dishka_ag2 import AG2Scope

from dashulya.ai.agents.models import AgentModels
from dashulya.ai.dialogue import Dialogue
from dashulya.domain.memory import ChatHistory, ChatMemoryService, ReplyContext
from dashulya.domain.messages import ConversationKey, ReplyRequest
from dashulya.main import create_container
from dashulya.main.config import load_settings
from dashulya.memory.store import MessageStore


class ObservedHistory:
    """Exclude late arrivals before selecting the last 20, including recursive windows."""

    def __init__(self, store: MessageStore) -> None:
        self.store = store
        self.allowed: set[int] = set()
        self.windows: dict[int | None, ReplyContext] = {}

    async def context(
        self,
        key: ConversationKey,
        through_message_id: int | None,
        *,
        limit: int,
        parent_hops: int,
        before: datetime | None = None,
    ) -> ReplyContext:
        if through_message_id in self.windows:
            return self.windows[through_message_id]
        if self.allowed:
            # Count how many extra seeds are needed to span the same observed window.
            seeds = await self.store.context(
                key, through_message_id, limit=limit + 100, parent_hops=0
            )
            count = 0
            for idx, item in enumerate(reversed(seeds.messages), start=1):
                count += int(item.message_id in self.allowed)
                if count == limit:
                    limit = idx
                    break
        ctx = await self.store.context(
            key, through_message_id, limit=limit, parent_hops=parent_hops, before=before
        )
        if self.allowed:
            ctx = replace(
                ctx,
                messages=tuple(m for m in ctx.messages if m.message_id in self.allowed),
            )
        self.windows[through_message_id] = ctx
        return ctx


class CaptureOnly(Provider):
    scope = AG2Scope.APP

    def __init__(self, client: httpx2.AsyncClient) -> None:
        super().__init__()
        self.client = client
        self.disabled = Mock(spec=ChatMemoryService)

    @provide(override=True)
    def history(self, store: MessageStore) -> ChatHistory:
        self.observed = ObservedHistory(store)
        return self.observed

    @provide(override=True)
    def memory(self) -> ChatMemoryService:
        # Never start indexing workers against the source database.
        return self.disabled

    @provide(override=True)
    def models(self) -> AgentModels:
        config = OpenAIResponsesConfig(
            model=load_settings().openai_model,
            api_key="offline",  # pragma: allowlist secret -- MockTransport only.
            http_client=self.client,
            reasoning={"effort": "high"},
            max_retries=0,
        )
        return AgentModels(reply=config, decision=config)


async def capture(cases: dict[str, list[int]]) -> None:
    logging.disable(logging.CRITICAL)
    requests: list[dict[str, Any]] = []

    def intercept(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/responses"
        try:
            requests.append(json.loads(request.content))
        except ValueError as exc:
            raise AssertionError from exc
        return httpx2.Response(400, json={"error": {"message": "snapshot only"}})

    settings = load_settings()
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(intercept)) as client:
        provider = CaptureOnly(client)
        container = create_container(settings, provider)
        try:
            dialogue = await container.get(Dialogue)
            for case, ids in cases.items():
                chat, mid = map(int, case.split(":"))
                provider.observed.windows.clear()
                provider.observed.allowed = set(ids)
                key = (chat, None)
                ctx = await dialogue.select_context(key, mid)
                if ids and {m.message_id for m in ctx.messages} != set(ids):
                    msg = f"Could not reconstruct observed IDs for {case}"
                    raise ValueError(msg)
                current = ctx.messages[-1]
                assert current.message_id == mid
                assert current.author_id is not None
                assert current.thread_id is None
                assert chat < 0
                assert all(
                    m.chat_id == chat and m.message_id <= mid for m in ctx.messages
                )
                req = ReplyRequest(
                    key,
                    current.text
                    or "Please respond to this media in the context of our conversation.",
                    current.author_id,
                    current.author,
                    current.sent_at,
                    mid,
                    current.reply_to_id,
                )
                requests.clear()
                try:
                    await dialogue.reply(req)
                except Exception:
                    if not requests:
                        raise
                (body,) = requests
                record = {
                    "chat_id": chat,
                    "message_id": mid,
                    "sent_at": current.sent_at.isoformat(),
                    "ids": [m.message_id for m in ctx.messages],
                    "windows": [w.anchor_id for w in ctx.windows],
                    "later_edits": [
                        m.message_id
                        for m in ctx.messages
                        if m.edited_at and m.edited_at > current.sent_at
                    ],
                    "body": body,
                }
                line = json.dumps(record, ensure_ascii=False)
                if any(
                    value and value in line
                    for value in (
                        settings.bot_token,
                        settings.openai_api_key,
                        settings.keenable_api_key,
                        settings.database_url,
                    )
                ):
                    msg = "credential in capture"
                    raise ValueError(msg)
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
        finally:
            await container.close()


if __name__ == "__main__":
    try:
        targets = json.loads(sys.argv[1])
    except ValueError as exc:
        raise SystemExit(2) from exc
    asyncio.run(capture(targets))
