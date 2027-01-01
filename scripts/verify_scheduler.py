"""Verify the saved trial matrix and calculate the paired serving-policy checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from bench_scheduler import MODES, build_tasks, summarize
from quad_soma.receipts import verify_receipt_dict


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_sources(report: dict) -> None:
    """Optional comparison with the checkout used for a repeat run."""
    scripts = Path(__file__).resolve().parent
    source = scripts.parent / "src" / "quad_soma"
    files = [scripts / "bench_scheduler.py", *(source / f"{n}.py" for n in
             ("budget", "evidence", "read_plan", "scheduler", "specagent", "tool_schema"))]
    current = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for p in files}
    require(current == report.get("source_sha256"), "controller or benchmark sources differ")


def check_evidence(row, mode):
    used = row["usage"]
    reads = row["prefetched_reads"]
    plan = row["plan"]
    require(type(reads) is int and 0 <= reads <= min(4, used["tools"]), "invalid prefetch count")
    if plan["reason"] == "explicit_reads":
        require(mode == "adaptive" and plan["pressure"] and not plan["rounds"]
                and not row["draft_requests"], "invalid prefetch plan")
    else:
        require(not reads, "unplanned prefetch")
    require(type(row["delta_verified"]) is bool and type(row["delta_corrected"]) is bool,
            "invalid arithmetic flags")
    require(not row["delta_corrected"] or row["delta_verified"], "unverified correction")
    require(not row["delta_verified"] or used["tools"] >= 2, "missing arithmetic reads")
    require(row["status"] != "complete" or row["strong_calls"] > 0, "missing strong handoff")


def p95(rows):
    times = sorted(r["elapsed_s"] for r in rows.values())
    return times[math.ceil(.95 * len(times)) - 1]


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
    shuffled = list(tasks)
    random.Random(report["seed"]).shuffle(shuffled)
    summary = {}
    results = {}
    for width in (1, 2):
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
                        if "source_sha256" in report:
                            check_evidence(r, mode)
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
            require(order == {(rep, i // width): tuple(shuffled[i:i + width])
                              for rep in range(repeats) for i in range(0, len(shuffled), width)},
                    "schedule differs from seed")
            summary[f"{width}/{mode}"] = summarize(arm)
            results[width, mode] = rows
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
            "p95_no_higher": p95(a) <= p95(b),
            "p95_lower": p95(a) < p95(b),
            "max_s": {m: max(r["elapsed_s"] for r in results[width, m].values()) for m in MODES},
            "max_lower": max(r["elapsed_s"] for r in a.values()) < max(r["elapsed_s"] for r in b.values()),
            "all_passed": all(summary[f"{width}/{m}"]["passed"] == len(a) for m in MODES),
            "prefetched_reads": sum(r.get("prefetched_reads", 0) for r in a.values()),
            "more_correct_per_min": adaptive["correct_per_min"] > base["correct_per_min"],
            "drafted_turns": adaptive["drafted_turns"],
        }
    return gates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--check-sources", action="store_true",
                        help="Also require the measured controller and runner to match this checkout")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    gates = check(report)
    if args.check_sources:
        check_sources(report)
    print(json.dumps(gates, indent=2))
