"""Observed memory-tool choices for one reply, independent of task interpretation."""

import json
import re
from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from datetime import datetime
from hashlib import sha256
from typing import Any

from ag2.events import ToolCallEvent

MEMORY_TOOLS = frozenset({"search_memory", "chat_history", "read_sources"})


def _operation(call: ToolCallEvent) -> str:
    if call.name == "search_memory":
        try:
            arguments = call.serialized_arguments
            if not isinstance(arguments, dict):
                return "invalid_arguments"
            query = arguments.get("query", "")
            if not isinstance(query, str):
                return "invalid_arguments"
        except AttributeError, ValueError, TypeError, RecursionError:
            return "invalid_arguments"
        if arguments.get("memory_id") is not None:
            return "source_lookup"
        return "hybrid_search" if query.strip() else "coverage"
    return "sql" if call.name == "chat_history" else "source_read"


class MemoryResearch:
    def __init__(self) -> None:
        self._steps = 0
        self._calls: dict[str, dict[str, Any]] = {}
        self._previous: list[str] = []
        self._entry: dict[str, Any] = {}
        self._fingerprints: set[tuple[str, str]] = set()
        self._counts: Counter[str] = Counter()
        self._outcomes: Counter[str] = Counter()
        self._result_chars = 0
        self._repeated = 0
        self._sql_errors = 0
        self._truncated = 0

    def plan(self, calls: Sequence[ToolCallEvent], model_index: int) -> None:
        memory = [call for call in calls if call.name in MEMORY_TOOLS]
        if not memory:
            return
        self._steps += 1
        names = sorted({call.name for call in memory})
        if not self._entry:
            self._entry = {
                "entry_tools": names,
                "entry_operations": sorted({_operation(call) for call in memory}),
                "entry_model_call_index": model_index,
            }
        for call in memory:
            fingerprint = (call.name, sha256(call.arguments.encode()).hexdigest())
            with suppress(AttributeError, ValueError, TypeError, RecursionError):
                fingerprint = (
                    call.name,
                    sha256(
                        json.dumps(
                            call.serialized_arguments, sort_keys=True, ensure_ascii=False
                        ).encode()
                    ).hexdigest(),
                )
            self._calls[call.id] = {
                "model_call_index": model_index,
                "memory_call_index": len(self._calls) + 1,
                "memory_step_index": self._steps,
                "memory_operation": _operation(call),
                "memory_entry_tools": self._entry["entry_tools"],
                "memory_previous_step_tools": self._previous,
                "memory_repeat_call": fingerprint in self._fingerprints,
            }
            self._fingerprints.add(fingerprint)
        self._previous = names

    def call_fields(self, call: ToolCallEvent, model_index: int) -> dict[str, Any]:
        if call.name not in MEMORY_TOOLS:
            return {"model_call_index": model_index}
        if call.id not in self._calls:
            self.plan([call], model_index)
        return self._calls[call.id]

    def complete(self, fields: dict[str, Any], outcome: str) -> None:
        if fields["tool_name"] not in MEMORY_TOOLS:
            return
        self._counts[fields["tool_name"]] += 1
        self._outcomes[outcome] += 1
        self._result_chars += fields.get("result_chars", 0)
        self._repeated += fields.get("memory_repeat_call", False)
        details = fields.get("memory_result", {})
        queries = details.get("queries", [])
        self._sql_errors += sum(q.get("outcome") == "error" for q in queries)
        self._truncated += bool(details.get("truncated_source_count")) or any(
            q.get("truncated") for q in queries
        )

    def summary(self, model_calls: int, source_count: int) -> dict[str, Any]:
        if not self._entry:
            return {}
        return {
            **self._entry,
            "steps": self._steps,
            "model_calls": model_calls,
            "calls": dict(self._counts),
            "outcomes": dict(self._outcomes),
            "result_chars": self._result_chars,
            "source_count": source_count,
            "repeated_calls": self._repeated,
            "sql_error_count": self._sql_errors,
            "truncated_calls": self._truncated,
        }


def _references(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return sorted({
        item
        for item in value
        if isinstance(item, str) and re.fullmatch(r"source:[0-9a-f]{24}:[0-9]+", item)
    })


def _coverage(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result = {
        key: value[key]
        for key in (
            "source_count",
            "embedded_blocks",
            "pending_blocks",
            "unindexed_blocks",
            "available_messages",
            "complete",
            "complete_history",
            "unknown_timestamps",
        )
        if key in value and isinstance(value[key], (int, bool))
    }
    for key in ("first_saved_at", "last_saved_at"):
        date = value.get(key)
        if date is None:
            if key in value:
                result[key] = None
        elif isinstance(date, str):
            with suppress(ValueError):
                result[key] = datetime.fromisoformat(date).isoformat()
    return result


def _truncated_sources(payload: dict[str, Any]) -> int:
    return sum(
        source.get("truncated") is True
        for block in payload.get("message_blocks", [])
        if isinstance(block, dict)
        for source in block.get("sources", {}).values()
        if isinstance(source, dict)
    )


def result_details(payload: Any, tool_name: str | None) -> dict[str, Any]:
    """Allowlist navigation and counts; never copy source text or error bodies."""
    if not isinstance(payload, dict):
        return {}
    if isinstance(payload.get("hits"), list):
        hits = []
        primary: set[str] = set()
        context: set[str] = set()
        for hit in payload["hits"][:8]:
            if not isinstance(hit, dict):
                continue
            sources = _references(hit.get("sources"))
            nearby = _references(hit.get("context"))
            primary.update(sources)
            context.update(nearby)
            item: dict[str, Any] = {"sources": sources, "context": nearby}
            reference = hit.get("memory_id")
            if isinstance(reference, str) and _references([reference]):
                item["memory_id"] = reference
            if isinstance(hit.get("score"), (float, int)):
                item["score"] = hit["score"]
            hits.append(item)
        return {
            "hit_count": len(payload["hits"]),
            "hits": hits,
            "primary_source_count": len(primary),
            "context_source_count": len(context),
            "coverage": _coverage(payload.get("coverage")),
            "truncated_source_count": _truncated_sources(payload),
        }
    if isinstance(payload.get("results"), list):
        if tool_name == "read_sources":
            return {
                "pages": [
                    {
                        "source_id": item["source_id"],
                        "status": item["status"],
                        "message_count": len(item.get("messages", [])),
                        "next_offset": item.get("next_offset"),
                    }
                    for item in payload["results"][:10]
                    if isinstance(item, dict)
                    and _references([item.get("source_id")])
                    and item.get("status") in {"ok", "not_found"}
                    and (
                        item.get("next_offset") is None
                        or type(item["next_offset"]) is int
                    )
                ],
                "already_supplied_count": len(
                    _references(payload.get("already_supplied"))
                ),
                "truncated_source_count": _truncated_sources(payload),
            }
        return {
            "queries": [
                {
                    **{
                        key: item[key]
                        for key in ("query_index", "row_count")
                        if type(item.get(key)) is int
                    },
                    **(
                        {"outcome": item["outcome"]}
                        if item.get("outcome") in {"ok", "error"}
                        else {}
                    ),
                    **(
                        {"truncated": item["truncated"]}
                        if type(item.get("truncated")) is bool
                        else {}
                    ),
                    **(
                        {
                            "truncation_reasons": [
                                reason
                                for reason in item["truncation_reasons"]
                                if reason in {"rows", "cell_chars", "result_chars"}
                            ]
                        }
                        if isinstance(item.get("truncation_reasons"), list)
                        else {}
                    ),
                }
                for item in payload["results"][:5]
                if isinstance(item, dict)
            ]
        }
    return {}
