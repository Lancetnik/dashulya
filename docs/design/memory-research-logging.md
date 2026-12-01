# Memory research logs

Use these events to review how one reply combines hybrid recall, SQL history and
selected-source reads. Task interpretation remains a review of the original
request and observed calls; logs do not assign correctness or infer reasoning.

## Reconstruct a case

Find `AI memory research completed` by `chat_id` and `message_id`, then select
model/tool events with its `reply_trace_id`. The ID belongs to one agent turn,
including private follow-ups that retain earlier conversation history.
Whispers retain `update_id` and `ephemeral_message_id` without inventing an
original message ID. Request text and source bodies are not added to these
events. Read the authorized saved original separately when reviewing a case.

| Field | Meaning |
| --- | --- |
| `model_call_index` | Model round within this reply |
| `memory_step_index` | Round containing memory tools; unrelated tools do not advance it |
| `memory_call_index` | Memory call's position in emitted batches, independent of execution order |
| `memory_entry_tools` | All memory tools in the first batch; simultaneous SQL and recall appear together |
| `memory_previous_step_tools` | Tools selected in the preceding memory round |
| `memory_operation` | `hybrid_search`, `source_lookup`, `coverage`, `sql`, `source_read`, or `invalid_arguments` |
| `memory_repeat_call` | Same tool and arguments requested earlier in this reply, ignoring JSON object-key order |

`search_memory(memory_id=...)` is an exact source lookup, not a new hybrid search.
An empty query requests coverage. Hybrid search combines lexical and dense
retrieval; its name alone does not identify which branch supplied a hit.
Repeated arguments can be intentional retries. Defaults, SQL whitespace and
overlapping predicates are not normalized as equivalent calls.

Tool events keep bounded, credential-redacted arguments; SQL keeps its separate
`sql`/`query_count` fields. `Memory search completed` carries the same trace,
tool-call and round IDs, linking backend `search_metrics` to the specific call
even when searches run concurrently. Nested retrieval timings overlap and must
not be added as independent elapsed time.

## Review evidence and cost

`memory_result` on a completed search records hit IDs and scores, each hit's
primary `sources` and supporting `context`, unique counts for both roles,
numeric coverage/index backlog and canonical coverage timestamps when present.
Primary and context sets can overlap. Scores describe ranking, not truth or
calibrated relevance. `truncated_source_count` counts truncated originals in the
formatted evidence metadata.

For SQL, `memory_result.queries` records each query's outcome, returned rows and
truncation reasons. Tool-level success can contain a rejected query. Counts and
rows do not measure how much useful evidence the model acquired.
For `read_sources`, `pages` records source status, returned message count and
next page offset; `already_supplied_count` records reused text references.

`source_ids` lists at most 100 identifiable canonical references;
`source_ids_truncated` reports a longer set. `source_count` uses the full set.
`new_source_count` counts identities not seen in earlier completed tool results
of this reply. Initial reply context and evidence inherited from an earlier
private turn are not tracked as previously seen. Parallel calls share a model
round, so completion order can determine which reports an overlapping source as
new. This does not imply a dependency between concurrent calls.

`source_ids_observable=false` means no usable source identities were recovered
(and the payload did not explicitly represent empty recall). SQL projections
without canonical IDs, or message IDs plus a known collection, commonly have
this value. Zero sources then does not mean zero evidence. Arbitrary text cells
that contain a source ID do not establish source identity.

The final `memory_research` summary includes entry tools/operations and model
round, memory rounds/model calls, completed calls by name and outcome, result
characters, distinct identifiable sources, repeated calls, individual SQL errors
and calls with truncated evidence. It is emitted on success, failure and
cancellation; a reply without memory emits no summary. Use model token counts,
context deltas and tool durations from correlated events to assess cost.
Concurrent tool durations must not be summed as elapsed time.

## Expected starting points

| Request | Expected route |
| --- | --- |
| Broad chat search, week overview, useful contributions in the last N messages | Hybrid recall, SQL to establish the exact interval/slice and counts, selected originals/replies |
| Specific author's messages or a literal word/phrase | SQL can start directly |
| Known source IDs or a narrow explicit interval | Direct history/source read |
| Pure exact-count question | SQL COUNT over all matching saved rows |

These are prompt guidelines, not enforced tool restrictions. Initial top-k
recall is not exhaustive; period/message-slice conclusions still need canonical
coverage checks. Review whether follow-ups fill a concrete gap, repeated calls
add evidence, the model advances after truncation, and final claims cite the
originals it actually obtained.
