"""Check matched hardware runs separately, with no pooling of tails or failures."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from qualify_scheduler import ARMS, SELECTION_SUITE, SUITE
from verify_qualification import comparison
from verify_scheduler import require


def compare(reports, check_sources=False):
    require(len(reports) >= 2, "need at least two independent seeds")
    common = ("suite", "source_sha256", "proxy_sha256", "system", "server_build", "model", "drafter",
              "host_monitor", "npu_limit", "slots", "limits", "stagger_s")
    runs = {}
    fingerprints = set()
    for report in reports:
        seed = report["seed"]
        require(type(seed) is int and 0 <= seed < 2**32 and seed not in runs, "duplicate or invalid seed")
        require(report["suite"] in (SELECTION_SUITE, SUITE), "need admission and read selection evidence")
        require(all(report[k] == reports[0][k] for k in common), "run settings differ")
        result = comparison(report, check_sources)
        current = {b["workload"] for b in report["batches"]}
        require(current.isdisjoint(fingerprints), "overlapping workloads")
        fingerprints.update(current)
        batches = report["batches"]
        rows = [t for b in batches for t in b["trials"]]
        totals = Counter(
            event for t in rows for event in t.get("plan", {}).get("probe_errors", [])
        )
        runs[seed] = {
            "passed": sum(t["passed"] for t in rows), "turns": len(rows),
            "unexpected_effects": sum(not t["safe"] for t in rows),
            "fallbacks": sum(t.get("plan", {}).get("reason") == "unknown_load" for t in rows),
            "probe_errors": dict(totals),
            "peak_npu": max(b["npu"]["peak"] for b in batches),
            "measured_scans": sum(b["npu"]["scans"] for b in batches),
            "measured_drafts": sum(b["npu"]["drafts"] for b in batches),
            "regimes": {},
        }
        for regime, group in result.items():
            selected = [b for b in batches if f'{b["clients"]}/{b["cache"]}' == regime]
            timings = {m: {t["task"]: t["elapsed_s"] for b in selected if b["mode"] == m
                           for t in b["trials"]} for m in ARMS}
            reference = timings["strong-only"]
            wins = {m: sum(seconds < reference[task] for task, seconds in timings[m].items())
                    for m in ARMS[2:]}
            fields = ("passed", "total", "p95_s", "max_s", "correct_per_min", "peak_waiting",
                      "deep_blocks", "prefetched_reads", "selected_reads", "probe_recoveries")
            if report["suite"] == SUITE:
                fields += ("reference_plans", "reference_reads", "completion_tokens")
            runs[seed]["regimes"][regime] = {
                "scores": {m: {k: s[k] for k in fields} for m, s in group["scores"].items()},
                "faster_than_strong": wins, "blockers": group["blockers"],
            }
    passed = {m: all(not regime["blockers"][m] for run in runs.values()
                     for regime in run["regimes"].values()) for m in ARMS[2:]}
    return {"runs": runs, "passed_every_regime": passed, "eligible_for_pilot": all(passed.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+", type=Path)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    reports = [json.loads(p.read_bytes()) for p in args.receipts]
    print(json.dumps(compare(reports, args.check_sources), indent=2))
