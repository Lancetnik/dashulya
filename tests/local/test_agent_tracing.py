import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock, patch

import httpx2
import pytest
from ag2 import MemoryStream
from ag2.config.openai.mappers import events_to_responses_input
from ag2.context import ConversationContext
from ag2.events import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextInput,
    ToolCallEvent,
    ToolCallsEvent,
    ToolErrorEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultsEvent,
    Usage,
)
from dirty_equals import IsInt, IsPartialDict
from openai import BadRequestError

from dashulya.ai.agents.tracing import ReplyTrace
from dashulya.ai.message_format import external_input
from dashulya.domain.memory import MemoryAccess, MemoryInputError
from dashulya.memory._timing import search_trace
from dashulya.observability import JsonLogFormatter


@pytest.mark.usefixtures("_setup")
class TestAgentTracing:
    @pytest.fixture
    def _setup(self) -> None:
        self.context = ConversationContext(
            MemoryStream(),
            dependencies={
                "memory_access": MemoryAccess(
                    -123, False, before=datetime(2026, 10, 27, tzinfo=UTC), before_id=7
                )
            },
        )
        self.event = ModelRequest(parts=[TextInput("PRIVATE REQUEST")])
        self.trace = ReplyTrace(self.event, self.context)

    @pytest.mark.parametrize(
        ("calls", "entry_tools", "entry_operations"),
        [
            (
                [
                    ToolCallEvent(
                        "search_memory", arguments=json.dumps({"query": "Обзор недели"})
                    )
                ],
                ["search_memory"],
                ["hybrid_search"],
            ),
            (
                [
                    ToolCallEvent(
                        "chat_history",
                        arguments=json.dumps({"sql": ["SELECT count(*) FROM messages"]}),
                    )
                ],
                ["chat_history"],
                ["sql"],
            ),
            (
                [
                    ToolCallEvent(
                        "search_memory",
                        arguments=json.dumps({
                            "memory_id": "source:0123456789abcdef01234567:17"
                        }),
                    )
                ],
                ["search_memory"],
                ["source_lookup"],
            ),
            (
                [
                    ToolCallEvent(
                        "search_memory", arguments=json.dumps({"query": "Обзор недели"})
                    ),
                    ToolCallEvent(
                        "chat_history",
                        arguments=json.dumps({"sql": ["SELECT count(*) FROM messages"]}),
                    ),
                ],
                ["chat_history", "search_memory"],
                ["hybrid_search", "sql"],
            ),
        ],
    )
    async def test_memory_entry_is_the_first_model_batch_not_completion_order(
        self,
        caplog: pytest.LogCaptureFixture,
        calls: list[ToolCallEvent],
        entry_tools: list[str],
        entry_operations: list[str],
    ) -> None:
        async def turn(event: object, context: object) -> ModelResponse:
            # An earlier non-memory step must not become the research entry.
            await self.trace.on_llm_call(
                AsyncMock(
                    return_value=ModelResponse(
                        tool_calls=ToolCallsEvent([ToolCallEvent("web_search")])
                    )
                ),
                [self.event],
                self.context,
            )
            await self.trace.on_llm_call(
                AsyncMock(return_value=ModelResponse(tool_calls=ToolCallsEvent(calls))),
                [self.event],
                self.context,
            )
            for call in reversed(calls):
                await self.trace.on_tool_execution(
                    AsyncMock(return_value=ToolResultEvent.from_call(call, "{}")),
                    call,
                    self.context,
                )
            read = ToolCallEvent(
                "read_sources",
                arguments=json.dumps({
                    "source_ids": ["source:0123456789abcdef01234567:17"]
                }),
            )
            await self.trace.on_llm_call(
                AsyncMock(return_value=ModelResponse(tool_calls=ToolCallsEvent([read]))),
                [self.event],
                self.context,
            )
            await self.trace.on_tool_execution(
                AsyncMock(return_value=ToolResultEvent.from_call(read, "{}")),
                read,
                self.context,
            )
            return await self.trace.on_llm_call(
                AsyncMock(return_value=ModelResponse(ModelMessage("Answer"))),
                [self.event],
                self.context,
            )

        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            await self.trace.on_turn(turn, self.event, self.context)
        records = [json.loads(JsonLogFormatter().format(r)) for r in caplog.records]
        summaries = [r for r in records if r["message"] == "AI memory research completed"]
        assert len(summaries) == 1
        summary = summaries[0]
        assert summary["memory_research"] == IsPartialDict(
            entry_tools=entry_tools,
            entry_operations=entry_operations,
            entry_model_call_index=2,
            steps=2,
            model_calls=4,
        )
        tools = [r for r in records if r["message"] == "AI tool call started"]
        assert [r["memory_step_index"] for r in tools] == [1] * len(calls) + [2]
        assert [r["memory_call_index"] for r in tools] == [
            *reversed(range(1, len(calls) + 1)),
            len(calls) + 1,
        ]
        assert tools[-1]["memory_previous_step_tools"] == entry_tools
        assert all(r["memory_entry_tools"] == entry_tools for r in tools)
        assert all(r["reply_trace_id"] == summary["reply_trace_id"] for r in records)
        assert "PRIVATE REQUEST" not in json.dumps(records)

    async def test_research_logs_hit_roles_repeated_queries_and_partial_sql_results(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sources = [f"source:0123456789abcdef01234567:{i}" for i in range(1, 5)]
        payload = {
            "hits": [
                {
                    "memory_id": sources[0],
                    "score": 0.03125,
                    "sources": sources[:2],
                    "context": sources[1:3],
                }
            ],
            "message_blocks": [
                {
                    "sources": {
                        sources[0]: {
                            "message_id": 1,
                            "truncated": True,
                            "next_offset": 3000,
                        },
                        sources[1]: {"message_id": 2},
                        sources[2]: {"message_id": 3},
                    },
                    "text": "PRIVATE ORIGINAL BODY",
                }
            ],
            "coverage": {
                "source_count": 123,
                "pending_blocks": 4,
                "complete_history": False,
                "notice": "PRIVATE COVERAGE BODY",
            },
        }
        queries = [{"query": "Обзор недели", "after": "2026-11-02T00:00:00+03:00"}] * 2

        async def turn(event: object, context: object) -> ModelResponse:
            for arguments in queries:
                call = ToolCallEvent("search_memory", arguments=json.dumps(arguments))
                await self.trace.on_llm_call(
                    AsyncMock(
                        return_value=ModelResponse(tool_calls=ToolCallsEvent([call]))
                    ),
                    [self.event],
                    self.context,
                )
                result = ToolResultEvent.from_call(
                    call, external_input(json.dumps(payload), "memory")
                )
                assert (
                    await self.trace.on_tool_execution(
                        AsyncMock(return_value=result), call, self.context
                    )
                    is result
                )
            call = ToolCallEvent(
                "chat_history",
                arguments=json.dumps({
                    "sql": [
                        "SELECT source_id,text FROM messages LIMIT 50",
                        "SELECT missing FROM messages",
                    ]
                }),
            )
            result = ToolResultEvent.from_call(
                call,
                external_input(
                    json.dumps({
                        "results": [
                            {
                                "query_index": 1,
                                "outcome": "ok",
                                "columns": ["source_id", "text"],
                                "rows": [
                                    [sources[0], "PRIVATE ORIGINAL BODY"],
                                    [sources[3], sources[2]],
                                ],
                                "row_count": 2,
                                "truncated": True,
                                "truncation_reasons": ["rows"],
                            },
                            {
                                "query_index": 2,
                                "outcome": "error",
                                "error": "PRIVATE SQL ERROR",
                            },
                        ]
                    }),
                    "memory",
                ),
            )
            await self.trace.on_llm_call(
                AsyncMock(return_value=ModelResponse(tool_calls=ToolCallsEvent([call]))),
                [self.event],
                self.context,
            )
            await self.trace.on_tool_execution(
                AsyncMock(return_value=result), call, self.context
            )
            return ModelResponse()

        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            await self.trace.on_turn(turn, self.event, self.context)
        records = [json.loads(JsonLogFormatter().format(r)) for r in caplog.records]
        tools = [r for r in records if r["message"] == "AI tool call completed"]
        assert tools[0]["memory_result"] == {
            "hit_count": 1,
            "primary_source_count": 2,
            "context_source_count": 2,
            "hits": [
                {
                    "memory_id": sources[0],
                    "score": 0.03125,
                    "sources": sources[:2],
                    "context": sources[1:3],
                }
            ],
            "coverage": {
                "source_count": 123,
                "pending_blocks": 4,
                "complete_history": False,
            },
            "truncated_source_count": 1,
        }
        assert [r["source_count"] for r in tools] == [3, 3, 2]
        assert [r["new_source_count"] for r in tools] == [3, 0, 1]
        assert [r["memory_repeat_call"] for r in tools] == [False, True, False]
        assert tools[2]["memory_result"] == {
            "queries": [
                {
                    "query_index": 1,
                    "outcome": "ok",
                    "row_count": 2,
                    "truncated": True,
                    "truncation_reasons": ["rows"],
                },
                {"query_index": 2, "outcome": "error"},
            ]
        }
        assert tools[2]["source_ids"] == [sources[0], sources[3]]
        summary = records[-1]["memory_research"]
        assert summary == IsPartialDict(
            calls={"search_memory": 2, "chat_history": 1},
            outcomes={"ok": 3},
            repeated_calls=1,
            source_count=4,
            sql_error_count=1,
            truncated_calls=3,
            result_chars=sum(r["result_chars"] for r in tools),
        )
        assert "PRIVATE" not in json.dumps(records)

    @pytest.mark.parametrize(
        ("payload", "observable"),
        [
            (
                '{"results":[{"columns":["text"],"rows":[["source:0123456789abcdef01234567:1"]]}]}',
                False,
            ),
            ('{"hits":[null],"message_blocks":[null],"coverage":null}', False),
            ("not json", False),
            ('{"hits":[],"coverage":{"pending_blocks":5}}', True),
        ],
    )
    async def test_missing_source_identities_and_malformed_diagnostics_are_explicit(
        self, caplog: pytest.LogCaptureFixture, payload: str, observable: bool
    ) -> None:
        call = ToolCallEvent("search_memory", arguments='{"query":null}')
        result = ToolResultEvent.from_call(call, payload)
        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            returned = await self.trace.on_tool_execution(
                AsyncMock(return_value=result),
                call,
                self.context,
            )
        assert returned is result
        record = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        assert record["source_count"] == 0
        assert record["source_ids_observable"] is observable
        assert record["memory_operation"] == "invalid_arguments"

    @pytest.mark.parametrize(
        "error", [RuntimeError("PRIVATE FAILURE"), asyncio.CancelledError()]
    )
    async def test_interrupted_research_is_summarized_and_next_turn_starts_fresh(
        self, caplog: pytest.LogCaptureFixture, error: BaseException
    ) -> None:
        call = ToolCallEvent("search_memory", arguments='{"query":"week"}')

        async def turn(event: object, context: object) -> ModelResponse:
            await self.trace.on_tool_execution(
                AsyncMock(side_effect=error), call, self.context
            )
            raise AssertionError

        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            with pytest.raises(type(error)):
                await self.trace.on_turn(turn, self.event, self.context)
            interrupted = json.loads(JsonLogFormatter().format(caplog.records[-1]))
            self.trace = ReplyTrace(self.event, self.context)
            await self.trace.on_turn(
                AsyncMock(return_value=ModelResponse()), self.event, self.context
            )
            # A turn without memory must not inherit a research summary.
            assert (
                json.loads(JsonLogFormatter().format(caplog.records[-1])) == interrupted
            )
            await self.trace.on_tool_execution(
                AsyncMock(return_value=ToolResultEvent.from_call(call, '{"hits":[]}')),
                call,
                self.context,
            )
        next_call = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        expected = "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
        assert interrupted["outcome"] == expected
        assert interrupted["memory_research"]["outcomes"] == {expected: 1}
        assert next_call["reply_trace_id"] != interrupted["reply_trace_id"]
        assert next_call["memory_step_index"] == 1
        assert next_call["memory_repeat_call"] is False
        assert "PRIVATE FAILURE" not in json.dumps(interrupted)

    async def test_parallel_search_timings_keep_their_tool_call_identity(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        calls = [
            ToolCallEvent("search_memory", arguments=json.dumps({"query": q}))
            for q in ("one", "two")
        ]
        ready = asyncio.Event()
        timings = []

        async def backend(call: ToolCallEvent, context: object) -> ToolResultEvent:
            if call.id == calls[0].id:
                ready.set()
            await ready.wait()
            with search_trace(
                MemoryAccess(
                    -123, False, before=datetime(2026, 10, 27, tzinfo=UTC), before_id=7
                )
            ):
                await asyncio.sleep(0)
            # Production handlers format while emitting, inside the tool context.
            timings.append(json.loads(JsonLogFormatter().format(caplog.records[-1])))
            return ToolResultEvent.from_call(call, '{"hits":[]}')

        with caplog.at_level("INFO"):
            await self.trace.on_llm_call(
                AsyncMock(return_value=ModelResponse(tool_calls=ToolCallsEvent(calls))),
                [self.event],
                self.context,
            )
            await asyncio.gather(
                *(
                    self.trace.on_tool_execution(backend, call, self.context)
                    for call in calls
                )
            )
            serial = ToolCallEvent("search_memory", arguments='{"query":"three"}')
            await self.trace.on_llm_call(
                AsyncMock(
                    return_value=ModelResponse(tool_calls=ToolCallsEvent([serial]))
                ),
                [self.event],
                self.context,
            )
            await self.trace.on_tool_execution(backend, serial, self.context)
            # A background search after the tool must not retain its correlation.
            with search_trace(MemoryAccess(-123, False)):
                pass
            timings.append(json.loads(JsonLogFormatter().format(caplog.records[-1])))
        records = [json.loads(JsonLogFormatter().format(r)) for r in caplog.records]
        stages = timings
        starts = [r for r in records if r["message"] == "AI tool call started"]
        assert {r["tool_call_id"] for r in stages[:-1]} == {
            call.id for call in [*calls, serial]
        }
        for stage in stages[:-1]:
            start = next(r for r in starts if r["tool_call_id"] == stage["tool_call_id"])
            assert stage["reply_trace_id"] == start["reply_trace_id"]
            assert stage["model_call_index"] == start["model_call_index"]
            assert stage["memory_step_index"] == start["memory_step_index"]
        assert "tool_call_id" not in stages[-1]

    async def test_source_pages_log_continuations_and_reuse_without_source_bodies(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        root, reply, missing = [
            f"source:0123456789abcdef01234567:{i}" for i in range(1, 4)
        ]
        call = ToolCallEvent(
            "read_sources", arguments=json.dumps({"source_ids": [root, missing]})
        )
        payload = {
            "results": [
                {
                    "source_id": root,
                    "status": "ok",
                    "messages": [root, reply],
                    "next_offset": 2,
                },
                {
                    "source_id": missing,
                    "status": "not_found",
                    "messages": [],
                    "next_offset": None,
                },
            ],
            "already_supplied": [root],
            "message_blocks": [
                {
                    "sources": {
                        reply: {"message_id": 2, "truncated": True, "next_offset": 3000}
                    },
                    "text": "PRIVATE BODY",
                }
            ],
        }
        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            await self.trace.on_tool_execution(
                AsyncMock(
                    return_value=ToolResultEvent.from_call(
                        call, external_input(json.dumps(payload), "memory")
                    )
                ),
                call,
                self.context,
            )
        record = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        assert record["memory_result"] == {
            "pages": [
                {"source_id": root, "status": "ok", "message_count": 2, "next_offset": 2},
                {
                    "source_id": missing,
                    "status": "not_found",
                    "message_count": 0,
                    "next_offset": None,
                },
            ],
            "already_supplied_count": 1,
            "truncated_source_count": 1,
        }
        assert record["source_ids"] == [root, reply]
        assert "PRIVATE BODY" not in json.dumps(record)

    @pytest.mark.parametrize(
        ("prompt", "cached", "hit", "percentage"),
        [
            (100, 75, True, 75.0),
            (100, 0, False, 0.0),
            (100, None, None, None),
            (0, 0, False, None),
            (None, 25, True, None),
            (3, 1, True, 33.33),
        ],
    )
    async def test_model_timing_and_usage_are_logged_without_payload(
        self,
        caplog: pytest.LogCaptureFixture,
        prompt: float | None,
        cached: float | None,
        hit: bool | None,
        percentage: float | None,
    ) -> None:
        response = ModelResponse(
            usage=Usage(
                prompt_tokens=prompt,
                completion_tokens=25,
                thinking_tokens=15,
                cache_read_input_tokens=cached,
            ),
            model="test-model",
        )
        call = AsyncMock(return_value=response)
        caplog.clear()
        with (
            caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"),
            patch("dashulya.ai.agents.tracing.perf_counter", side_effect=[10, 10.125]),
        ):
            result = await self.trace.on_llm_call(call, [self.event], self.context)
        assert any(
            record.name == "dashulya.ai.agents.tracing"
            or record.name.startswith("dashulya.ai.agents.tracing.")
            for record in caplog.records
        )
        assert result is response
        event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        assert event == IsPartialDict(
            level="INFO",
            duration_ms=125,
            prompt_tokens=prompt,
            cached_input_tokens=cached,
            cache_hit=hit,
            cached_input_percent=percentage,
            thinking_tokens=15,
            message_id=7,
            outcome="ok",
        )
        assert "PRIVATE REQUEST" not in str(event)

    @pytest.mark.parametrize(
        ("output", "count"),
        [
            ('{"messages":[{"text":"First"},{"text":"Second"}]}', 2),
            ('{"messages":[]}', 0),
            ('{"messages":null}', None),
            ('{"other":"value"}', None),
            ("[]", None),
            ("broken JSON", None),
        ],
    )
    async def test_raw_output_and_count_survive_json_log_formatting(
        self,
        output: str,
        count: int | None,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            await self.trace.on_llm_call(
                AsyncMock(return_value=ModelResponse(ModelMessage(output))),
                [self.event],
                self.context,
            )
        event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        assert event["agent_output"] == output
        assert event["message_count"] == count
        assert event["tool_call_count"] == 0
        assert "PRIVATE REQUEST" not in json.dumps(event)

    async def test_tool_call_is_distinguished_from_output_without_logging_arguments(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        response = ModelResponse(
            tool_calls=ToolCallsEvent([
                ToolCallEvent("search_memory", arguments='{"query":"PRIVATE QUERY"}'),
            ])
        )
        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            await self.trace.on_llm_call(
                AsyncMock(return_value=response), [self.event], self.context
            )
        event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        assert event["agent_output"] is None
        assert event["message_count"] is None
        assert event["tool_call_count"] == 1
        assert "PRIVATE QUERY" not in json.dumps(event)

    async def test_success_and_tool_error_keep_same_call_id_without_result(
        self,
        caplog: pytest.LogCaptureFixture,
        subtests: pytest.Subtests,
    ) -> None:
        call = ToolCallEvent(
            "search_memory", id="call-1", arguments='{"query":"PUBLIC QUERY"}'
        )
        for result, outcome in (
            (ToolResultEvent.from_call(call, "PRIVATE RESULT"), "ok"),
            (
                ToolErrorEvent.from_call(call, ValueError("PRIVATE PROVIDER ERROR")),
                "error",
            ),
        ):
            caplog.clear()
            with (
                subtests.test(outcome=outcome),
                caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"),
            ):
                returned = await self.trace.on_tool_execution(
                    AsyncMock(return_value=result), call, self.context
                )
                if outcome == "ok":
                    assert returned is result
                else:
                    assert isinstance(returned, ToolErrorEvent)
                    assert isinstance(result, ToolErrorEvent)
                    assert returned.parent_id == call.id
                    assert returned.error is result.error
                    assert "ValueError" in str(returned.result)
                    assert "PRIVATE" not in str(returned.result)
            assert any(
                record.name == "dashulya.ai.agents.tracing"
                or record.name.startswith("dashulya.ai.agents.tracing.")
                for record in caplog.records
            )
            events = [
                json.loads(JsonLogFormatter().format(record)) for record in caplog.records
            ]
            assert events == [
                IsPartialDict(tool_call_id="call-1", chat_id=-123),
                IsPartialDict(
                    tool_call_id="call-1",
                    chat_id=-123,
                    outcome=outcome,
                    level="ERROR" if outcome == "error" else "INFO",
                ),
            ]
            assert events[0]["tool_arguments"] == {"query": "PUBLIC QUERY"}
            assert "PRIVATE" not in json.dumps(events)

    async def test_history_batch_sql_is_correlated_and_credentials_are_redacted(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        queries = [
            "SELECT count(*) FROM messages",
            "SELECT 'fixture-credential' AS value",
        ]
        call = ToolCallEvent(
            "chat_history", id="sql-batch", arguments=json.dumps({"sql": queries})
        )
        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            await self.trace.on_tool_execution(
                AsyncMock(return_value=ToolResultEvent.from_call(call, "PRIVATE RESULT")),
                call,
                self.context,
            )
        records = [
            json.loads(JsonLogFormatter(secrets=("fixture-credential",)).format(record))
            for record in caplog.records
        ]
        assert len(records) == 2
        for record in records:
            assert record["tool_call_id"] == "sql-batch"
            assert record["query_count"] == 2
            assert record["chat_id"] == -123
            assert record["message_id"] == 7
            assert record["sql"] == [queries[0], "SELECT '<REDACTED>' AS value"]
        assert "PRIVATE RESULT" not in json.dumps(records)

    async def test_search_diagnostics_record_arguments_new_sources_and_context_growth(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        source = "source:0123456789abcdef01234567:17"
        call = ToolCallEvent(
            "search_memory",
            arguments=json.dumps({
                "query": "Japanese 日本語 fixture-credential",
                "api_key": "HIDDEN KEY",  # pragma: allowlist secret -- Synthetic redaction fixture.
            }),
        )
        result = ToolResultEvent.from_call(
            call,
            json.dumps({
                "message_blocks": [
                    {"sources": {source: {"message_id": 17}}, "text": "PRIVATE RESULT"}
                ],
            }),
        )
        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            for _ in range(2):
                await self.trace.on_tool_execution(
                    AsyncMock(return_value=result), call, self.context
                )
            table_call = ToolCallEvent(
                "chat_history",
                arguments='{"sql":["SELECT message_id,text FROM messages"]}',
            )
            table_result = ToolResultEvent.from_call(
                table_call,
                json.dumps({
                    "results": [
                        {
                            "columns": ["message_id", "text"],
                            "rows": [[18, "PRIVATE RESULT"]],
                        }
                    ],
                }),
            )
            for _ in range(2):
                await self.trace.on_tool_execution(
                    AsyncMock(return_value=table_result), table_call, self.context
                )
            await self.trace.on_llm_call(
                AsyncMock(return_value=ModelResponse(usage=Usage(prompt_tokens=100))),
                [self.event],
                self.context,
            )
            await self.trace.on_llm_call(
                AsyncMock(return_value=ModelResponse(usage=Usage(prompt_tokens=130))),
                [self.event, result],
                self.context,
            )
        records = [
            json.loads(JsonLogFormatter(secrets=("fixture-credential",)).format(r))
            for r in caplog.records
        ]
        tools = [r for r in records if r["message"] == "AI tool call completed"]
        assert tools[0]["tool_arguments"] == {
            "query": "Japanese 日本語 <REDACTED>",
            "api_key": "<REDACTED>",
        }
        assert [r["new_source_count"] for r in tools] == [1, 0, 1, 0]
        assert [r["source_count"] for r in tools] == [1, 1, 1, 1]
        assert tools[0]["result_chars"] > 0
        models = [r for r in records if r["message"] == "AI model call completed"]
        assert [r["model_call_index"] for r in models] == [1, 2]
        assert models[1]["prompt_tokens_delta"] == 30
        part = result.result.parts[0]
        assert isinstance(part, TextInput)
        assert models[1]["input_chars_delta"] == len(part.content)
        assert "PRIVATE RESULT" not in json.dumps(records)
        assert "HIDDEN KEY" not in json.dumps(records)

    async def test_tool_exception_and_cancellation_are_traced_and_propagated(
        self,
        caplog: pytest.LogCaptureFixture,
        subtests: pytest.Subtests,
    ) -> None:
        for error, outcome in (
            (RuntimeError("PRIVATE ERROR"), "error"),
            (asyncio.CancelledError(), "cancelled"),
        ):
            caplog.clear()
            with (
                subtests.test(outcome=outcome),
                caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"),
                pytest.raises(type(error)),
            ):
                await self.trace.on_tool_execution(
                    AsyncMock(side_effect=error),
                    ToolCallEvent("other_tool"),
                    self.context,
                )
            assert any(
                record.name == "dashulya.ai.agents.tracing"
                or record.name.startswith("dashulya.ai.agents.tracing.")
                for record in caplog.records
            )
            event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
            assert event == IsPartialDict(
                outcome=outcome,
                duration_ms=IsInt(ge=0),
                level="ERROR" if outcome == "error" else "INFO",
            )
            assert "PRIVATE ERROR" not in str(event)

    async def test_model_failure_and_cancellation_are_logged_and_propagated(
        self, caplog: pytest.LogCaptureFixture, subtests: pytest.Subtests
    ) -> None:
        for error, outcome, level in (
            (RuntimeError("PRIVATE ERROR"), "error", "ERROR"),
            (asyncio.CancelledError(), "cancelled", "INFO"),
        ):
            caplog.clear()
            with (
                subtests.test(outcome=outcome),
                caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"),
                pytest.raises(type(error)) as raised,
            ):
                await self.trace.on_llm_call(
                    AsyncMock(side_effect=error), [self.event], self.context
                )
            assert raised.value is error
            event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
            assert event == IsPartialDict(
                message="AI model call completed",
                chat_id=-123,
                message_id=7,
                outcome=outcome,
                duration_ms=IsInt(ge=0),
                level=level,
            )
            if outcome == "error":
                assert event["exceptions"][0]["type"] == "RuntimeError"
                assert event["exceptions"][0]["frames"]
            assert "PRIVATE" not in str(event)

    async def test_memory_failures_log_original_trace_chain_and_return_a_plain_string(
        self, caplog: pytest.LogCaptureFixture, subtests: pytest.Subtests
    ) -> None:
        async def fail() -> None:
            try:
                private_message = "PRIVATE CAUSE"
                raise RuntimeError(private_message)
            except RuntimeError as cause:
                error_message = "History dates must include a timezone."
                raise MemoryInputError(error_message) from cause

        with pytest.raises(MemoryInputError) as raised:
            await fail()
        original = raised.value
        call = ToolCallEvent("chat_history", id="failed-call")
        for throws in (False, True):
            caplog.clear()
            downstream = (
                AsyncMock(side_effect=original)
                if throws
                else AsyncMock(return_value=ToolErrorEvent.from_call(call, original))
            )
            with (
                subtests.test(throws=throws),
                caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"),
            ):
                if throws:
                    with pytest.raises(MemoryInputError) as propagated:
                        await self.trace.on_tool_execution(downstream, call, self.context)
                    assert propagated.value is original
                else:
                    result = await self.trace.on_tool_execution(
                        downstream, call, self.context
                    )
                    assert isinstance(result, ToolErrorEvent)
                    assert result.name == "chat_history"
                    assert result.parent_id == "failed-call"
                    assert result.result == ToolResult(
                        "chat_history failed (MemoryInputError): History dates must include a "
                        "timezone. Correct the arguments within the current memory access scope."
                    )
                    assert "Traceback" not in repr(result)
                    assert "PRIVATE CAUSE" not in repr(result)
            event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
            assert event == IsPartialDict(
                level="WARNING",
                tool_call_id="failed-call",
                chat_id=-123,
                message_id=7,
                outcome="error",
                error_type="MemoryInputError",
                error_message="History dates must include a timezone.",
            )
            assert [item["type"] for item in event["exceptions"]] == [
                "MemoryInputError",
                "RuntimeError",
            ]
            assert all(item["frames"] for item in event["exceptions"])
            assert event["exceptions"][0]["frames"][-1]["function"] == "fail"
            assert "PRIVATE CAUSE" not in str(event)

    async def test_memory_cancellation_propagates_without_a_synthetic_error(self) -> None:
        with pytest.raises(asyncio.CancelledError):
            await self.trace.on_tool_execution(
                AsyncMock(side_effect=asyncio.CancelledError()),
                ToolCallEvent("search_memory"),
                self.context,
            )

    async def test_memory_provider_error_keeps_diagnostics_out_of_model_history(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fail() -> None:
            private_message = "PRIVATE PROVIDER BODY"
            raise BadRequestError(
                private_message,
                response=httpx2.Response(
                    400,
                    request=httpx2.Request("POST", "https://example.com/embeddings"),
                    headers={"x-request-id": "req-test"},
                ),
                body={"code": "invalid_value", "param": "input"},
            )

        call = ToolCallEvent("search_memory", id="provider-failure")
        with pytest.raises(BadRequestError) as raised:
            await fail()
        failure = ToolErrorEvent.from_call(call, raised.value)
        with caplog.at_level("INFO", logger="dashulya.ai.agents.tracing"):
            result = await self.trace.on_tool_execution(
                AsyncMock(return_value=failure),
                call,
                self.context,
            )
        assert isinstance(result, ToolErrorEvent)
        (part,) = result.result.parts
        assert isinstance(part, TextInput)
        assert "BadRequestError" in part.content
        assert "Do not treat this as an empty result" in part.content
        assert "Use chat_history" in part.content
        assert "Traceback" not in part.content
        wire_input = events_to_responses_input([ToolResultsEvent([result])], Mock())
        assert wire_input == [
            {
                "type": "function_call_output",
                "call_id": "provider-failure",
                "output": part.content,
            }
        ]
        assert "PRIVATE" not in str(wire_input)
        event = json.loads(JsonLogFormatter().format(caplog.records[-1]))
        assert event == IsPartialDict(
            level="ERROR",
            status_code=400,
            error_code="invalid_value",
            error_param="input",
            request_id="req-test",
        )
        assert event["exceptions"][0]["frames"][-1]["function"] == "fail"
        assert "PRIVATE" not in str(event)
