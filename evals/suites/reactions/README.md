# Group reply action replay

Compare reply prompts **after routing** on frozen OpenAI Responses requests. This is not a continuation-classifier benchmark. An independent snapshot at each trigger preserves the actual earlier answers even when an experimental agent would have acted differently. It measures the next turn, not an alternate evolving conversation.

## Private inputs

Read the corresponding local dataset README before using Telegram data. Keep inputs, outputs, media and logs in ignored `evals/runs/`. Do not publish them. Work with public group messages only, not owner-private history or whispers. Each case is keyed by `(chat_id, message_id)`; use the **incoming trigger**, not the selected reply target or the sent answer.

1. Prepare `targets.json`: an object mapping `"<chat_id>:<trigger_id>"` to the `context_message_ids` from the original `Group reply target selected` event. Use `[]` for unknown IDs; this reconstructs from current history, not a verified historical selection. Only non-topic groups are supported. Select cases and label them before inspecting candidate outputs.
2. Prepare `labels.jsonl` with `chat_id`, `message_id`, `expected` (`reaction`, `text`, `ignore`, or `reaction_control` for an already successful reaction). Do not put labels in the snapshot or prompt.
3. For audit, `logs.json` maps the same keys to `history_events`, `input_chars`, `image_count` from the first `AI model call started` and optional `ids` from step 1. Never guess missing IDs from a later answer. Document any inferred exclusions separately.

## Capture once

Check the running agent's `/app/src` mount. Run from the repository root, using a fresh private directory and existing bot configuration. Capture reads PostgreSQL, fetches actual Telegram media and may load configured tool schemas; it never sends messages, calls a paid model or starts indexing. The command uses a new process, not the live poller.

```sh
umask 077
D=evals/runs/YOUR_PRIVATE_RUN
set -C
docker compose exec -T -e PGOPTIONS='-c default_transaction_read_only=on' agent \
  python - "$(< "$D/targets.json")" < evals/suites/reactions/capture.py > "$D/inputs.jsonl"
```

`Dialogue.reply` builds recursive windows, parents, roles, message metadata, attachment data and the current request. The provider transport records only the serialized JSON body, including instructions, model configuration, output schema and tools, never HTTP headers. Selection reuses the same observed windows during each capture. Where supplied, logged IDs exclude records that arrived later. The source retains current versions, not an immutable event history. Compare the logged counts and IDs with `score` and review `later_edits`; matching counts do not prove byte-identical historical text, images or original model configuration. A frozen payload **is** identical across replays except for the explicit prompt change. Production instructions and tool schemas are those at capture time.

## Paid replay and offline scoring

Each replay sends private inputs including images to OpenAI using `OPENAI_API_KEY` from the environment or `.env`. Use trusted snapshots only. The original provider tool definitions, storage policy and hosted tools remain enabled. The only local tool executed is simulated `set_reaction` (assumes success). AG2 serializes subsequent tool events. If the model requests local search, SQL, external web lookup or another unsupported function, the case stops as **blocked** rather than receiving fabricated evidence. No Telegram sends, live history lookups or database writes. Max four model calls and 180 seconds per case.

```sh
uv run python -m evals.suites.reactions.replay "$D/inputs.jsonl" --out "$D/baseline"
for name in quiet brief balanced; do
  uv run python -m evals.suites.reactions.replay "$D/inputs.jsonl" \
    --prompt "evals/suites/reactions/$name.txt" --out "$D/$name"
done
uv run python -m evals.suites.reactions.score "$D/inputs.jsonl" "$D/labels.jsonl" \
  "$D/baseline" "$D/quiet" "$D/brief" "$D/balanced" --logs "$D/logs.json"
```

The comparison above uses frozen inputs captured **before** the Balanced rollout. Each variant inserts text before the closing `reaction_policy` tag. Fresh captures already contain Balanced: replay without `--prompt` to measure production, and use only new additions for experiments. Do not append `balanced.txt` a second time. The scorer rejects incomplete or duplicated panels and different input hashes. `all` includes errors and blocked tools; `paired` restricts every variant to the same completed cases. Reactions count as standalone only on the current message without extra targets, text or stickers. `ignore` means a valid empty batch without reactions. `fallback` means a missing model result would trigger a service reply. Older runs classified empty batches without reactions as `fallback`; rerun on the same runtime before comparing prompts. Inspect `empty`, `messages`, `reactions` and `blocked` in predictions. A text action alone says nothing about answer correctness. Check emoji fit, response accuracy and tone manually. Do not treat development results as a production error rate.
