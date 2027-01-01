"""Compare paired v6 receipts without contacting either model or changing the inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from quad_soma.receipts import verify_receipt_dict

Report = dict[str, Any]


def _load(path: Path, mode: str) -> Report:
    report = json.loads(path.read_text(encoding="utf-8"))
    valid, detail = verify_receipt_dict(report)
    if not valid:
        raise ValueError(f"{path.name}: {detail}")
    if report["suite"] != "v6-specagent-trajectory" or report["mode"] != mode:
        raise ValueError(f"{path.name}: expected a v6 {mode} report")
    rows = report["results"]
    if not rows or len(rows) != report["total"] or len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError(f"{path.name}: empty, duplicate or missing task IDs")
    for field, total in (
        ("passed", "passed"), ("gpu_calls", "total_gpu_calls"),
        ("strong_completion_tokens", "total_strong_completion_tokens"),
        ("accepted_draft_steps", "total_accepted_draft_steps"),
    ):
        if sum(row[field] for row in rows) != report[total]:
            raise ValueError(f"{path.name}: inconsistent {total}")
    # Rows are rounded to milliseconds. The suite total is rounded to centiseconds.
    if abs(sum(row["elapsed_s"] for row in rows) - report["elapsed_s"]) > 0.0051 + len(rows) * 0.0005:
        raise ValueError(f"{path.name}: inconsistent elapsed time")
    return report


def compare(baseline: Path, candidate: Path) -> Report:
    strong = _load(baseline, "strong-gpu")
    draft = _load(candidate, "specagent")
    index = {r["task_id"]: r for r in draft["results"]}
    if strong["version"] != draft["version"] or set(index) != {r["task_id"] for r in strong["results"]}:
        raise ValueError("Version or task IDs differ")
    rows = []
    for b in strong["results"]:
        d = index[b["task_id"]]
        if d["category"] != b["category"]:
            raise ValueError(f"Category differs for {b['task_id']}")
        rows.append({
            "task": b["task_id"],
            "strong_ok": b["passed"], "draft_ok": d["passed"],
            "strong_s": b["elapsed_s"], "draft_s": d["elapsed_s"],
            "added_s": round(d["elapsed_s"] - b["elapsed_s"], 3),
            "strong_calls": b["gpu_calls"], "draft_calls": d["gpu_calls"],
            "calls_saved": b["gpu_calls"] - d["gpu_calls"],
        })
    saved = strong["total_gpu_calls"] - draft["total_gpu_calls"]
    added = draft["elapsed_s"] - strong["elapsed_s"]
    return {
        "baseline": baseline.name, "candidate": candidate.name,
        "strong_passed": strong["passed"], "draft_passed": draft["passed"],
        "total": len(rows), "faster_tasks": sum(r["added_s"] < 0 for r in rows),
        "strong_s": strong["elapsed_s"], "draft_s": draft["elapsed_s"], "added_s": round(added, 3),
        "accepted_reads": draft["total_accepted_draft_steps"],
        "strong_calls": strong["total_gpu_calls"], "draft_calls": draft["total_gpu_calls"],
        "calls_saved": saved,
        "strong_completion_tokens": strong["total_strong_completion_tokens"],
        "draft_completion_tokens": draft["total_strong_completion_tokens"],
        # Descriptive ratio only. Requests differ in length and can include internal retries.
        "added_seconds_per_net_call_saved": round(added / saved, 3) if saved > 0 else None,
        "tasks": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2))
