import asyncio
import json
from contextlib import AsyncExitStack

import pytest
from ag2 import Agent, MemoryStream
from ag2.events import TextInput, ToolCallEvent, ToolResultEvent
from ag2.testing import TestConfig

from dashulya.domain.messages import ReplyBatch
from dashulya.main import create_container
from dashulya.main.config import Settings
from tests.support import TEST_API_KEY, MemoryOverride, reply_json


@pytest.fixture
async def agent(cleanup: AsyncExitStack) -> Agent[ReplyBatch]:
    container = create_container(
        Settings(bot_token="123:TEST", openai_api_key=TEST_API_KEY, owner_user_id=42),
        MemoryOverride(),
    )
    cleanup.push_async_callback(container.close)
    return await container.get(Agent[ReplyBatch])


def run(code: str) -> ToolCallEvent:
    return ToolCallEvent(
        "run_code", arguments=json.dumps({"language": "python", "code": code})
    )


async def outputs(stream: MemoryStream) -> list[str]:
    return [
        part.content
        for event in await stream.history.get_events()
        if isinstance(event, ToolResultEvent)
        for part in event.result.parts
        if isinstance(part, TextInput)
    ]


async def test_python_state_lasts_one_ask_even_on_a_reused_stream(
    agent: Agent[ReplyBatch],
) -> None:
    stream = MemoryStream()
    await agent.ask(
        "Check",
        stream=stream,
        config=TestConfig(
            run("import math\nx = 40\ndef answer(): return x + int(math.sqrt(4))\nx"),
            run("answer()"),
            reply_json("Done"),
        ),
    )
    assert await outputs(stream) == ["40", "42"]
    await agent.ask(
        "Next turn", stream=stream, config=TestConfig(run("x"), reply_json("Done"))
    )
    assert "NameError" in (await outputs(stream))[-1]


async def test_parallel_calls_share_only_their_own_turn(agent: Agent[ReplyBatch]) -> None:
    async def check(start: int) -> list[str]:
        stream = MemoryStream()
        increment = f"try:\n    x += 1\nexcept NameError:\n    x = {start}\nx"
        await agent.ask(
            "Count",
            stream=stream,
            config=TestConfig(
                [run(increment), run(increment)], run("x"), reply_json("Done")
            ),
        )
        return await outputs(stream)

    first, second = await asyncio.gather(check(10), check(20))
    assert first == ["10", "11", "11"]
    assert second == ["20", "21", "21"]


async def test_failed_step_keeps_the_last_successful_state(
    agent: Agent[ReplyBatch],
) -> None:
    stream = MemoryStream()
    await agent.ask(
        "Recover",
        stream=stream,
        config=TestConfig(
            run("data = [40]\nlen(data)"),
            run("data.append(100)\n1 / 0"),
            run("sum(data) + 2"),
            reply_json("Done"),
        ),
    )
    initial, error, recovered = await outputs(stream)
    assert initial == "1"
    assert "ZeroDivisionError" in error
    assert recovered == "42"
