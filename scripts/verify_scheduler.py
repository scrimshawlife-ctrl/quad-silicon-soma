"""Verify the saved trial matrix and calculate the paired serving-policy checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from bench_scheduler import MODES, build_tasks, summarize
from quad_soma.receipts import verify_receipt_dict


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(report: dict) -> dict:
    ok, detail = verify_receipt_dict(report)
    require(ok, detail)
    require(report["suite"] == "soma-scheduler-v6/1", "wrong suite")
    evaluator = Path(__file__).with_name("eval_selfforge_v6_specagent.py")
    require(report["evaluator_sha256"] == hashlib.sha256(
        evaluator.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "evaluator changed")
    tasks = {t.task_id: t.category for t in build_tasks()}
    repeats = report["repeats"]
    require(type(repeats) is int and repeats >= 1, "empty run")
    expected = Counter((repeat, task) for repeat in range(repeats) for task in tasks)
    batches = report["batches"]
    require(len(batches) == sum(len(tasks) // width for width in (1, 2)) * repeats * len(MODES),
            "incomplete trial matrix")
    summary = {}
    results = {}
    for width in (1, 2):
        schedules = {}
        for mode in MODES:
            arm = [b for b in batches if (b["clients"], b["mode"]) == (width, mode)]
            rows = {}
            order = {}
            for b in arm:
                require(len(b["trials"]) == width and b["wall_s"] > 0, "invalid block")
                index = b["repeat"], b["block"]
                require(index not in order, "duplicate block")
                order[index] = tuple(r["task"] for r in b["trials"])
                for r in b["trials"]:
                    k = b["repeat"], r["task"]
                    require(k not in rows and tasks.get(r["task"]) == r["category"], "duplicate or unknown task")
                    require(math.isfinite(r["elapsed_s"]) and 0 < r["elapsed_s"] <= b["wall_s"] + .001,
                            "invalid elapsed time")
                    require(type(r["passed"]) is bool and (not r["passed"] or r["status"] == "complete"),
                            "invalid success")
                    if r["status"] != "error":
                        used = r["usage"]
                        for name in ("generations", "transports", "tools"):
                            require(0 <= used[name] <= report["limits"][name], f"{name} over budget")
                        require(r["draft_requests"] <= r["plan"]["rounds"], "draft rounds exceeded")
                        require(r["draft_requests"] + r["strong_calls"] <= used["generations"],
                                "missing generation charge")
                        if mode == "strong-only":
                            require(r["draft_requests"] == 0, "draft in strong-only")
                        if mode == "adaptive" and r["draft_requests"]:
                            pressure = r["plan"]["pressure"]
                            require(pressure and (pressure["active"] >= pressure["slots"] or pressure["waiting"]),
                                    "draft without pressure")
                    rows[k] = r
                require(all(isinstance(v, int) and v >= 0 for v in b["delta"].values()),
                        "invalid counter delta")
                if all(r["status"] == "complete" for r in b["trials"]):
                    require(b["delta"]["quad_turns_total"] == sum(r["strong_calls"] for r in b["trials"]),
                            "proxy turn count mismatch")
            require(Counter(rows.keys()) == expected, "unmatched tasks")
            schedules[mode] = order
            summary[f"{width}/{mode}"] = summarize(arm)
            results[width, mode] = rows
        require(all(order == schedules["strong-only"] for order in schedules.values()), "unmatched blocks")
    require(summary == report["summaries"], "summary mismatch")
    gates = {}
    for width in (1, 2):
        adaptive = summary[f"{width}/adaptive"]
        base = summary[f"{width}/strong-only"]
        a, b = results[width, "adaptive"], results[width, "strong-only"]
        lost = [k[1] for k in b if b[k]["passed"] and not a[k]["passed"]]
        healthy = all(not summary[f"{width}/{m}"]["incomplete"] for m in MODES)
        healthy &= all(r.get("draft_stop") != "error" for m in MODES for r in results[width, m].values())
        healthy &= not adaptive["reasons"].get("unknown_load")
        gates[width] = {
            "complete_and_available": healthy,
            "lost_vs_strong": lost,
            "faster_than_strong": sum(a[k]["elapsed_s"] < b[k]["elapsed_s"] for k in b),
            "p95_no_higher": adaptive["p95_s"] <= base["p95_s"],
            "more_correct_per_min": adaptive["correct_per_min"] > base["correct_per_min"],
            "drafted_turns": adaptive["drafted_turns"],
        }
    return gates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(json.loads(args.report.read_text(encoding="utf-8"))), indent=2))
