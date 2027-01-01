"""Archive an interrupted run separately from full qualification receipts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from qualify_scheduler import (BOUNDED_SUITE, LEGACY_SUITE, LIMITS, SELECTION_SUITE, STAGGER,
                               SUITE, blocks, hashes)
from quad_soma.receipts import seal_receipt_dict, verify_receipt_dict
from scheduler_workloads import workload_hash
from verify_qualification import (cold_observed, summarize_arm, validate_admission, validate_npu,
                                  validate_references, validate_row)
from verify_scheduler import require

ARCHIVE = "soma-interruption/1"


def inspect(archive, check_sources=False):
    ok, reason = verify_receipt_dict(archive)
    require(ok, reason)
    require(archive["suite"] == ARCHIVE and archive["status"] == "incomplete", "wrong archive type")
    data = archive["checkpoint"]
    raw = json.dumps(data).encode("utf-8")
    require(hashlib.sha256(raw).hexdigest() == archive["checkpoint_sha256"], "checkpoint mismatch")
    require("receipt_seal" not in data and data["suite"] in (SUITE, SELECTION_SUITE, BOUNDED_SUITE, LEGACY_SUITE),
            "expected an unsealed checkpoint")
    require(data["limits"] == asdict(LIMITS) and data["slots"] == 1 and data["stagger_s"] == STAGGER,
            "different protocol")
    if check_sources:
        require(data["source_sha256"] == hashes(), "controller or benchmark mismatch")
    schedule = [(w, i, m, cases, cache) for w, i, m, cases in blocks(data["seed"])
                for cache in (["cold"] if w == 1 else ["cold", "replay"])]
    batches = data["batches"]
    require(0 < len(batches) < len(schedule), "expected an interrupted run")
    groups = {}
    previous = None
    for b, (w, i, m, cases, cache) in zip(batches, schedule):
        require((b["clients"], b["block"], b["mode"], b["cache"]) == (w, i, m, cache),
                "not a contiguous prefix")
        require(b["workload"] == workload_hash(cases), "inputs or grader changed")
        require(len(b["trials"]) == w and math.isfinite(b["wall_s"]), "incomplete block")
        for j, (r, case) in enumerate(zip(b["trials"], cases)):
            validate_row(r, m, case, j, b["wall_s"])
            if data["suite"] in (SELECTION_SUITE, SUITE):
                validate_admission(r, m)
            if data["suite"] == SUITE:
                validate_references(r, m)
        if data["suite"] != LEGACY_SUITE:
            require(data.get("npu_limit") == 1, "missing NPU limit")
            validate_npu(b, cases)
        before, delta = b["before"], b["delta"]
        require(before.keys() == delta.keys() and all(type(v) is int and v >= 0
                for v in [*before.values(), *delta.values()]), "counter mismatch")
        require(not any(before.values()) if cache == "cold" else before == previous, "wrong proxy state")
        previous = {k: n + delta[k] for k, n in before.items()}
        if all(r["status"] == "complete" for r in b["trials"]):
            require(delta["quad_turns_total"] == sum(r["strong_calls"] for r in b["trials"]),
                    "proxy turn count mismatch")
        q = b["queue"]
        require(all(type(v) is int and v >= 0 for v in q.values())
                and q["samples_waiting_ge_3"] <= q["samples"]
                and (q["peak_waiting"] >= 3) == bool(q["samples_waiting_ge_3"]), "invalid queue evidence")
        groups.setdefault(f"{w}/{cache}/{m}", []).append(b)
    w, i, m, _, cache = schedule[len(batches)]
    return {
        "status": "incomplete", "eligible_for_default": False,
        "observed": sum(len(b["trials"]) for b in batches),
        "planned": sum(w for w, *_ in schedule),
        "next_block": [w, i, m, cache],
        "cold_confirmed": all(cold_observed(b) for b in batches if b["cache"] == "cold"),
        "observed_groups": {key: summarize_arm(group) for key, group in groups.items()},
    }


def pack(raw):
    """Seal the record of the interruption. The embedded run stays unsealed."""
    archive = seal_receipt_dict({"suite": ARCHIVE, "status": "incomplete",
                                 "checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
                                 "checkpoint": json.loads(raw)})
    inspect(archive, check_sources=True)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--archive", type=Path, help="Preserve a runner .partial file in a new archive")
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    if args.archive:
        doc = pack(args.path.read_bytes())
        with args.archive.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(doc, output, indent=2)
            output.write("\n")
    else:
        doc = json.loads(args.path.read_bytes())
    print(json.dumps(inspect(doc, args.check_sources), indent=2))
