"""Paid replay of frozen Responses requests. Never connects to Telegram or storage."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx2
from ag2.config import OpenAIResponsesConfig
from ag2.tools import tool
from dotenv import load_dotenv

from dashulya.ai.agents.factory import create_reply_agent
from dashulya.ai.dialogue import _validate_replies  # ruff: ignore[import-private-name]
from dashulya.domain.messages import ReplyRequest
from dashulya.domain.reactions import ReactionResult

type Record = dict[str, Any]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def decode(data: str | bytes) -> Record:
    try:
        value = json.loads(data)
    except ValueError as exc:
        raise ValueError from exc
    if not isinstance(value, dict):
        raise TypeError
    return value


async def replay(row: Record, addition: str, api: httpx2.AsyncClient) -> Record:
    body = row["body"].copy()
    marker = "</reaction_policy>"
    if addition:
        assert body["instructions"].count(marker) == 1
        body["instructions"] = body["instructions"].replace(
            marker, addition + "\n" + marker
        )
    mid = row["message_id"]
    reactions: dict[int, str] = {}
    usage: list[Record] = []
    blocked: list[str] = []

    @tool
    async def set_reaction(message_id: int, emoji: str) -> ReactionResult:
        """Simulate a successful reaction without contacting Telegram."""
        reactions[message_id] = emoji
        return ReactionResult("sent", message_id, emoji)

    async def send(request: httpx2.Request) -> httpx2.Response:
        # Only the AG2-generated suffix (tool calls/results) follows the frozen input.
        generated = decode(request.content)["input"]
        if len(usage) >= 4 or blocked or generated[0]["content"][0]["text"] != "SNAPSHOT":
            raise RuntimeError
        payload = {**body, "input": [*body["input"], *generated[1:]]}
        response = await api.post("https://api.openai.com/v1/responses", json=payload)
        response.raise_for_status()
        data = decode(response.content)
        usage.append(data["usage"])
        blocked.extend(
            item["name"]
            for item in data["output"]
            if item["type"] == "function_call" and item["name"] != "set_reaction"
        )
        if blocked:
            raise RuntimeError
        return httpx2.Response(200, json=data)

    result: Record = {
        "chat_id": row["chat_id"],
        "message_id": mid,
        "prompt_sha256": digest(body["instructions"]),
        "calls": usage,
        "blocked": blocked,
    }

    async def generate() -> None:
        async with (
            httpx2.AsyncClient(transport=httpx2.MockTransport(send)) as client,
            asyncio.timeout(180),
        ):
            config = OpenAIResponsesConfig(
                model=body["model"], api_key="offline", http_client=client, max_retries=0
            )
            agent = create_reply_agent(config, tools=[set_reaction])
            reply = await agent.ask("SNAPSHOT")
            batch = await reply.content()
            request = ReplyRequest(
                (row["chat_id"], None),
                "",
                0,
                "",
                datetime.fromisoformat(row["sent_at"]),
                mid,
            )
            delivered = _validate_replies(
                batch,
                request=request,
                allowed_reply_ids=set(row["ids"]),
            )
            result["empty"] = batch is not None and not batch.messages
            result["messages"] = [vars(m) for m in delivered.messages]
            result["reactions"] = reactions
            if delivered.messages:
                result["action"] = (
                    "fallback"
                    if batch is None
                    else "text"
                    if any(m.text for m in delivered.messages)
                    else "sticker"
                )
            elif not reactions:
                result["action"] = "ignore"
            else:
                result["action"] = (
                    "reaction" if set(reactions) == {mid} else "other_target"
                )

    try:
        await generate()
    except Exception as exc:
        result["error"] = type(exc).__name__
    return result


async def run(rows: list[Record], addition: str, out: Path) -> None:
    sem = asyncio.Semaphore(3)
    async with httpx2.AsyncClient(
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}, timeout=120
    ) as api:

        async def one(row: Record) -> None:
            async with sem:
                result = await replay(row, addition, api)
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")

        await asyncio.gather(*(one(row) for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", type=Path)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    load_dotenv()
    inputs = args.inputs.read_text()
    rows = [decode(line) for line in inputs.splitlines()]
    addition = args.prompt.read_text() if args.prompt else ""
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "prompt.txt").write_text(addition)
    (args.out / "inputs.sha256").write_text(digest(inputs) + "\n")
    asyncio.run(run(rows, addition, args.out / "predictions.jsonl"))


if __name__ == "__main__":
    main()
