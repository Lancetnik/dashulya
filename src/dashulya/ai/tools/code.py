"""One Python workspace per reply, without reserving a worker between calls."""

import asyncio
from dataclasses import dataclass, field
from reprlib import Repr
from typing import Annotated, Literal

from ag2.tools import tool
from dishka_ag2 import FromDishka, inject
from pydantic import Field
from pydantic_monty import AsyncMonty, CollectString, MontyRuntimeError, MontySyntaxError

_OUTPUT_LIMIT = 100_000
_STATE_LIMIT = 4 * 1024**2
# Bound expansion of deeply nested containers and repeated references on the host.
_DISPLAY = Repr(maxlevel=3, maxlist=20, maxdict=20, maxstring=256, maxother=1024)


@dataclass
class CodeTurn:
    pool: AsyncMonty
    _state: bytes | None = field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def run(self, code: str) -> str:
        async with self._lock:
            text, state = await self._feed(code)
            if len(text) > _OUTPUT_LIMIT:
                return "Output too large. State unchanged. Print a smaller result."
            if len(state) > _STATE_LIMIT:
                return "Python state exceeds 4 MiB. State unchanged. Retain less data."
            self._state = state
            return text

    async def _feed(self, code: str) -> tuple[str, bytes]:
        async with (
            asyncio.timeout(5),
            self.pool.checkout(
                limits={
                    "max_memory": 32 * 1024**2,
                    "max_feed_duration_secs": 5,
                    "max_total_sleep_secs": 0,
                }
            ) as session,
        ):
            if self._state is not None:
                await session.load_session(self._state)
            output = CollectString(max_bytes=_OUTPUT_LIMIT)
            value = await session.feed_run(code, print_callback=output)
            text = output.output
            if value is not None:
                text += value if isinstance(value, str) else _DISPLAY.repr(value)
            return text, await session.dump()


@tool
@inject
async def run_code(
    code: Annotated[str, Field(max_length=32_000)],
    language: Literal["python"],
    *,
    turn: FromDishka[CodeTurn],
) -> str:
    """Check calculations in a Monty Python sandbox. Print or end with an expression.

    Variables, imports and functions persist across successful calls in this reply
    only. Use separate steps for dependent calls. No host files, network or third-party
    packages. Container previews are abbreviated; print for exact output.
    """
    try:
        return await turn.run(code)
    except TimeoutError:
        return f"TimeoutError: {language} execution exceeded 5 seconds. State unchanged."
    except (MontyRuntimeError, MontySyntaxError) as error:
        return f"{str(error)[:2000]}\n[exit code: 1; state unchanged]"
