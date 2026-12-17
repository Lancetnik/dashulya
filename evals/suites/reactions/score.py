"""Compare action selection, not semantic answer quality, on a private panel."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .replay import Record, decode, digest

type Key = tuple[int, int]


def index(path: Path) -> dict[Key, Record]:
    rows: dict[Key, Record] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        item = decode(line)
        key = item["chat_id"], item["message_id"]
        if key in rows:
            msg = f"Duplicate case in {path.name}"
            raise ValueError(msg)
        rows[key] = item
    return rows


def check_context(row: Record, logged: Record) -> list[str]:
    parts = [
        part
        for event in row["body"]["input"]
        if event["role"] == "user"
        for part in event["content"]
    ]
    actual = {
        "ids": sorted(row["ids"]),
        "history_events": len(row["ids"]) + 1,
        "image_count": sum(part["type"] == "input_image" for part in parts),
        "input_chars": sum(
            len(part["text"]) for part in parts if part["type"] == "input_text"
        ),
    }
    return [k for k, v in actual.items() if k in logged and v != logged[k]]


def summarize(inputs: Path, labels: Path, runs: list[Path], logs: Path | None) -> Record:
    rows = index(inputs)
    gold = index(labels)
    fingerprint = digest(inputs.read_text(encoding="utf-8"))
    if not rows or rows.keys() != gold.keys():
        msg = "Cases and labels must match exactly"
        raise ValueError(msg)
    result: Record = {"count": len(rows), "runs": {}}
    if logs:
        observed = decode(logs.read_text(encoding="utf-8"))
        result["mismatches"] = {}
        result["without_id_log"] = []
        for (chat, mid), row in rows.items():
            case = f"{chat}:{mid}"
            log = observed[case]
            if "ids" not in log:
                result["without_id_log"].append(case)
            if diff := check_context(row, log):
                result["mismatches"][case] = diff
    comparable = set(rows)
    actions: dict[str, dict[Key, str]] = {}
    for run in runs:
        values = index(run / "predictions.jsonl")
        if (
            values.keys() != rows.keys()
            or (run / "inputs.sha256").read_text(encoding="utf-8").strip() != fingerprint
        ):
            msg = f"Incomplete run or mismatched inputs: {run}"
            raise ValueError(msg)
        by_case = {}
        for key, pred in values.items():
            if "error" in pred:
                comparable.discard(key)
                by_case[key] = "blocked" if pred["blocked"] else "error"
            else:
                by_case[key] = pred["action"]
        actions[str(run)] = by_case
    result["paired_cases"] = len(comparable)
    for name, predicted in actions.items():
        result["runs"][name] = {}
        for group in sorted({item["expected"] for item in gold.values()}):
            subset = {k for k, v in gold.items() if v["expected"] == group}
            result["runs"][name][group] = {
                "all": dict(Counter(predicted[k] for k in subset)),
                "paired": dict(Counter(predicted[k] for k in subset & comparable)),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    result = summarize(args.inputs, args.labels, args.runs, args.logs)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
