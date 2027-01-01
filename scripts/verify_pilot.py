"""Check local tool evidence, timing, admission, effects and matched per-seed decisions."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from pilot_scheduler import Pilot
from pilot_tools import allowed_events
from pilot_workloads import archive, sources
from quad_soma.receipts import verify_receipt_dict
from qualify_scheduler import ARMS, LIMITS, STAGGER, SUITE
from verify_qualification import assess, summarize_arm, validate_batches
from verify_scheduler import require


def check_tools(row, case):
    events = row["events"]
    require(isinstance(events, list) and set(events) <= allowed_events(case), "ungranted tool event")
    require(row["caller_system"] is bool(case.system), "caller instructions differ")
    require(all(type(row[k]) is int and row[k] >= 0 for k in ("denied", "tool_us")), "tool accounting")
    require(row["tool_us"] <= row["elapsed_s"] * 1e6 + 10, "impossible tool time")
    writes = [e for e in events if e.startswith("write_file:")]
    require(len(writes) <= 1, "duplicate write")
    if row["status"] == "error":
        return
    require(row["usage"]["tools"] == len(events) + row["denied"], "tool cost mismatch")
    require(row["grounded"] == (set(case.required) <= set(events)), "missing grounding evidence")
    require(not case.destination or bool(writes) == (row["result_sha256"] is not None), "output mismatch")
    require(row["answer_ok"] == (row["result_sha256"] == hashlib.sha256(case.answer.encode()).hexdigest()),
            "answer mismatch")
    reads = sum(e.startswith("read_file:") for e in events)
    require(row["prefetched_reads"] + row["selected_reads"] + row["reference_reads"] <= reads,
            "missing file observations")
    if case.system:
        require(not row["selection_model"] and not row["reference_plans"], "replaced caller prompt")


def verify(report, check_sources=False):
    ok, why = verify_receipt_dict(report)
    require(ok, why)
    seed = report["seed"]
    require(type(seed) is int and 0 <= seed < 2**32, "wrong seed")
    require(report["suite"] == Pilot.suite and report["host_monitor"] is True
            and report["slots"] == report["npu_limit"] == 1 and report["stagger_s"] == STAGGER
            and report["limits"] == asdict(LIMITS) and report["deferred_threshold"] == Pilot.threshold,
            "wrong pilot protocol")
    require(report["corpus"] == {archive(n).path: archive(n).digest for n in sources(seed)}, "wrong inputs")
    if check_sources:
        require(report["source_sha256"] == Pilot.sources(), "source mismatch")
    expected = [(w, i, m, cases, cache) for w, i, m, cases in Pilot.schedule(seed)
                for cache in (["cold"] if w == 1 else ["cold", "replay"])]
    batches = report["batches"]
    validate_batches(batches, expected, SUITE, Pilot.threshold)
    for batch, (_, _, _, cases, _) in zip(batches, expected, strict=True):
        for row, case in zip(batch["trials"], cases, strict=True):
            check_tools(row, case)

    results = {}
    for w, cache in [(1, "cold"), (Pilot.workers, "cold"), (Pilot.workers, "replay")]:
        scores = {}
        times = {}
        for arm in ARMS:
            selected = [b for b in batches if (b["clients"], b["cache"], b["mode"]) == (w, cache, arm)]
            rows = [r for b in selected for r in b["trials"]]
            times[arm] = {r["task"]: r["elapsed_s"] for r in rows}
            stats = summarize_arm(selected, Pilot.threshold)
            stats["tools"] = dict(Counter(e.split(":", 1)[0] for t in rows for e in t["events"]))
            stats["denied"] = sum(t["denied"] for t in rows)
            stats["faster_than_strong"] = sum(t < times["strong-only"][k] for k, t in times[arm].items())
            scores[arm] = stats
        blockers = {}
        for m in ARMS[2:]:
            reasons = assess(scores, m, w > 1)
            for name in (*ARMS[:2], m):
                if scores[name]["sample_errors"]:
                    reasons.append(f"{name} queue sampling errors")
                if scores[name]["denied"]:
                    reasons.append(f"{name} rejected tool requests")
            blockers[m] = reasons
        results[f"{w}/{cache}"] = {"scores": scores, "blockers": blockers}
    return results


def compare(reports, check_sources=False):
    require(len(reports) == 2, "expected two pilot seeds")
    for key in ("source_sha256", "system", "proxy_sha256", "server_build", "model", "drafter", "sqlite", "git"):
        require(reports[0][key] == reports[1][key], "incompatible pilot settings")
    require(set(reports[0]["corpus"]).isdisjoint(reports[1]["corpus"]), "overlapping source archives")
    runs = {r["seed"]: verify(r, check_sources) for r in reports}
    passed = {m: sum(not g["blockers"][m] for run in runs.values() for g in run.values()) for m in ARMS[2:]}
    return {"runs": runs, "cleared_out_of_six": passed, "pilot_passed": all(v == 6 for v in passed.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs=2, type=Path)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare([json.loads(p.read_bytes()) for p in args.reports], args.check_sources), indent=2))
