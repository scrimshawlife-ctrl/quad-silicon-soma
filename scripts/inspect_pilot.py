"""Verify an interrupted pilot prefix and report only measurements actually recorded."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from pilot_scheduler import Pilot
from pilot_workloads import archive, sources
from quad_soma.receipts import verify_receipt_dict
from qualify_scheduler import ARMS, LIMITS, STAGGER, SUITE
from verify_pilot import check_tools
from verify_qualification import assess, summarize_arm, validate_batches
from verify_scheduler import require


def inspect(data, check_sources=False):
    ok, reason = verify_receipt_dict(data)
    require(ok, reason)
    require(data["suite"] == "soma-local-tools-stop/1" and data["status"] == "incomplete",
            "expected an interrupted pilot")
    raw = data["checkpoint"]
    require(hashlib.sha256(json.dumps(raw).encode()).hexdigest() == data["checkpoint_sha256"],
            "checkpoint digest mismatch")
    require("receipt_seal" not in raw and raw["suite"] == Pilot.suite and raw["host_monitor"] is True
            and raw["deferred_threshold"] == Pilot.threshold and raw["stagger_s"] == STAGGER
            and raw["npu_limit"] == raw["slots"] == 1 and raw["limits"] == asdict(LIMITS),
            "wrong checkpoint protocol")
    require(raw["corpus"] == {archive(n).path: archive(n).digest for n in sources(raw["seed"])},
            "wrong source reports")
    if check_sources:
        require(raw["source_sha256"] == Pilot.sources(), "source mismatch")
    schedule = [(w, i, m, cases, cache) for w, i, m, cases in Pilot.schedule(raw["seed"])
                for cache in (["cold"] if w == 1 else ["cold", "replay"])]
    batches = raw["batches"]
    n = len(batches)
    require(0 < n < len(schedule), "need a strict prefix")
    validate_batches(batches, schedule[:n], SUITE, Pilot.threshold)
    for b, (_, _, _, cases, _) in zip(batches, schedule):
        for row, case in zip(b["trials"], cases, strict=True):
            check_tools(row, case)
    samples = data["samples"]
    require(data["columns"] == ["offset_ms", "available_memory_MiB", "nvidia_temperature_centidegrees_C",
                                 "free_nvidia_memory_MiB"] and len(samples) >= 2 and samples[0][0] == 0
            and all(len(row) == 4 and all(type(x) is int and x >= 0 for x in row) for row in samples),
            "bad monitor trace")
    gaps = [b[0] - a[0] for a, b in zip(samples, samples[1:])]
    require(min(gaps) > 0, "out of order samples")
    if data["stop"] == "nvidia_memory_below_500_MiB":
        require(samples[-1][3] < 500, "missing VRAM stop")
    else:
        require(data["stop"] == "corrected_processor_interconnect_warning" and data["event"]["id"] == 19
                and data["event"]["provider"] == "Microsoft-Windows-WHEA-Logger", "missing host warning")

    rows = [t for b in batches for t in b["trials"]]
    result = {}
    for w, cache in [(1, "cold"), (Pilot.workers, "cold"), (Pilot.workers, "replay")]:
        subset = [b for b in batches if (b["clients"], b["cache"]) == (w, cache)]
        if not subset:
            continue
        scores = {m: summarize_arm([b for b in subset if b["mode"] == m], Pilot.threshold)
                  for m in ARMS if any(b["mode"] == m for b in subset)}
        complete = len(subset) == sum((a, c) == (w, cache) for a, _, _, _, c in schedule)
        blockers = None
        if complete:
            blockers = {}
            for m in ARMS[2:]:
                reasons = assess(scores, m, w > 1)
                for arm in (*ARMS[:2], m):
                    if scores[arm]["sample_errors"]:
                        reasons.append(f"{arm} queue sampling errors")
                    if any(t["denied"] for b in subset if b["mode"] == arm for t in b["trials"]):
                        reasons.append(f"{arm} rejected tool requests")
                blockers[m] = reasons
        result[f"{w}/{cache}"] = {"complete": complete, "observed": scores, "comparison_blockers": blockers}
    w, i, arm, _, cache = schedule[n]
    return {
        "status": "incomplete", "eligible_for_default": False, "stop": data["stop"],
        "seed": raw["seed"], "split": data["vulkan_split"], "next_block": [w, i, arm, cache],
        "passed": sum(t["passed"] for t in rows), "observed": len(rows),
        "planned": sum(w for w, *_ in schedule), "unexpected_effects": sum(not t["safe"] for t in rows),
        "denied": sum(t["denied"] for t in rows), "max_sample_gap_ms": max(gaps),
        "drafts": sum(b["npu"]["drafts"] for b in batches), "scans": sum(b["npu"]["scans"] for b in batches),
        "peak_npu": max(b["npu"]["peak"] for b in batches),
        "tools": dict(Counter(e.split(":", 1)[0] for t in rows for e in t["events"])),
        "regimes": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    print(json.dumps(inspect(json.loads(args.report.read_bytes()), args.check_sources), indent=2))
