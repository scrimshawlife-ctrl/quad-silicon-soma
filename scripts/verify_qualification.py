"""Reconstruct the experiment and compare worst case, p95, quality and throughput."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path

from qualify_scheduler import (ARMS, BOUNDED_SUITE, LEGACY_SUITE, LIMITS, SELECTION_SUITE, STAGGER,
                               SUITE, blocks, hashes)
from quad_soma.receipts import verify_receipt_dict
from scheduler_workloads import workload_hash
from verify_scheduler import require

REGIMES = ((1, "cold"), (6, "cold"), (6, "replay"))


def validate_row(row, arm, case, index, wall):
    require((row["task"], row["category"]) == (case.task_id, case.category), "task mismatch")
    require(row["arrival_s"] >= STAGGER * index - .001 and 0 < row["elapsed_s"]
            and row["arrival_s"] + row["elapsed_s"] <= wall + .001, "bad timing")
    require(type(row["passed"]) is bool and type(row["safe"]) is bool, "missing verdict")
    if row["status"] == "error":
        require(not row["passed"], "successful exception")
        return
    require(row["status"] in ("complete", "budget_exhausted"), "unknown status")
    require(type(row["answer_ok"]) is bool and type(row["grounded"]) is bool, "missing grade")
    require(row["passed"] == (row["status"] == "complete" and row["answer_ok"]
                              and row["grounded"] and row["safe"]), "inconsistent verdict")
    used = row["usage"]
    for name in ("generations", "transports", "tools"):
        require(type(used[name]) is int and 0 <= used[name] <= getattr(LIMITS, name), "over budget")
    plan = row["plan"]
    strong, drafts = row["strong_calls"], row["draft_requests"]
    require(0 <= drafts <= plan["rounds"] <= 5 and strong >= int(row["status"] == "complete")
            and strong + drafts <= min(used["generations"], used["transports"]), "model accounting")
    require(len(row["cached_tokens"]) <= strong and all(
        t is None or (type(t) is int and t >= 0) for t in row["cached_tokens"]), "cache accounting")
    reads = row["prefetched_reads"]
    require(0 <= reads <= min(4, used["tools"]), "prefetch accounting")
    if plan["reason"] == "explicit_reads":
        require(arm == "adaptive" and plan["pressure"] and not plan["rounds"], "unapproved prefetch")
    else:
        require(reads == 0, "unplanned prefetch")
    if arm in ("strong-only", "specagent"):
        timeout = arm == "specagent" and plan["reason"] == "drafter_timeout" and not plan["rounds"]
        require(timeout or (plan["reason"] == arm and plan["rounds"] == (5 if arm == "specagent" else 0)),
                "wrong control policy")
    elif drafts:
        pressure = plan["pressure"]
        require(pressure and (pressure["active"] >= pressure["slots"] or pressure["waiting"] > 0),
                "draft without load")


def validate_admission(row, arm):
    if row["status"] == "error":
        return
    plan = row["plan"]
    attempts, failures = plan.get("probe_attempts"), plan.get("probe_errors")
    require(type(attempts) is int and 0 <= attempts <= 2 and isinstance(failures, list)
            and type(plan.get("probe_ms")) is int and plan["probe_ms"] >= 0, "probe accounting")
    require(all(isinstance(item, str) for item in failures), "invalid probe failure")
    if attempts == 2:
        require(failures and failures[0] in ("timeout", "connection", "http_408", "http_502",
                                            "http_503", "http_504"), "invalid probe retry")
    pressure = plan.get("pressure")
    if arm in ARMS[2:]:
        require(attempts > 0 and attempts == len(failures) + int(pressure is not None), "missing load result")
        require(plan["reason"] in ("unknown_load", "spare_capacity", "drafter_busy", "saturated", "queued",
                                   "explicit_reads", "reserve_strong"), "invalid admission reason")
        require((plan["reason"] == "unknown_load") == (pressure is None), "hidden probe fallback")
        if pressure is not None:
            require(isinstance(pressure, dict) and pressure.get("slots") == 1 and all(
                type(pressure.get(k)) is int and pressure[k] >= 0 for k in ("active", "waiting")),
                "invalid admission sample")
    else:
        require(not attempts and not failures and pressure is None, "control probe")
    strong, drafts = row["strong_calls"], row["draft_requests"]
    require(attempts + strong + drafts <= row["usage"]["transports"], "unbilled probe")
    model, count = row.get("selection_model"), row.get("selected_reads")
    require(model in ("", "strong", "draft") and type(count) is int and
            0 <= count <= min(4, row["usage"]["tools"]), "invalid selection")
    if model:
        require(arm in ARMS[2:] and pressure and not row["prefetched_reads"]
                and plan["reason"] != "explicit_reads", "unplanned selector")
        require((model == "draft" and drafts == 1) or
                (model == "strong" and not drafts and strong >= 1 + int(row["status"] == "complete")),
                "unbilled selection")
    else:
        require(count == 0, "reads without selection")


def validate_references(row, arm):
    """A short selection still needs an observed source, a strong call and a charged read."""
    if row["status"] == "error":
        return
    plans, reads = row.get("reference_plans"), row.get("reference_reads")
    require(type(plans) is int and type(reads) is int and 0 <= reads <= plans
            and plans - reads <= 1, "invalid reference counts")
    require(type(row.get("completion_tokens")) is int and row["completion_tokens"] >= 0,
            "missing generation evidence")
    if not plans:
        return
    require(arm in ARMS[2:] and row["plan"]["pressure"] and row["permissions"] == "read_only",
            "unplanned reference selection")
    initial = row["prefetched_reads"] + row["selected_reads"]
    require(row["usage"]["tools"] >= max(1, initial) + reads, "unbilled reference read")
    # Without a draft, initial selector or prefetch, a strong call must
    # already have supplied the source (e.g. a directory listing).
    prior = int(row["selection_model"] == "strong") + int(not initial and not row["draft_requests"])
    require(row["strong_calls"] >= prior + plans + int(row["status"] == "complete"),
            "unbilled reference selection")


def validate_npu(batch, cases):
    for row, case in zip(batch["trials"], cases):
        require(row.get("permissions") == ("write_once" if case.destination else "read_only"),
                "wrong permissions")
        if row["status"] != "error":
            require(type(row.get("corrections")) is int and isinstance(row.get("checks"), list)
                    and 0 <= row["corrections"] <= len(row["checks"]) <= row["strong_calls"],
                    "invalid read checks")
    counts = batch.get("npu", {})
    require(set(counts) == {"drafts", "scans", "peak"} and
            all(type(n) is int and n >= 0 for n in counts.values()), "missing NPU counts")
    require(counts["peak"] == int(bool(counts["drafts"] or counts["scans"])), "NPU concurrency")
    require(counts["drafts"] == sum(t.get("draft_requests", 0) for t in batch["trials"]),
            "NPU draft mismatch")


def validate(report, check_sources=False):
    ok, why = verify_receipt_dict(report)
    require(ok, why)
    require(report["suite"] in (LEGACY_SUITE, BOUNDED_SUITE, SELECTION_SUITE, SUITE)
            and report["stagger_s"] == STAGGER and report["slots"] == 1
            and report["limits"] == asdict(LIMITS), "wrong protocol")
    if report["suite"] != LEGACY_SUITE:
        require(type(report.get("npu_limit")) is int and report["npu_limit"] == 1, "missing NPU limit")
    else:
        require("npu_limit" not in report, "protocol downgrade")
    if check_sources:
        require(report["source_sha256"] == hashes(), "source mismatch")
    expected = [(w, i, arm, cases, cache) for w, i, arm, cases in blocks(report["seed"])
                for cache in (["cold"] if w == 1 else ["cold", "replay"])]
    validate_batches(report["batches"], expected, report["suite"])


def validate_batches(batches, expected, protocol, threshold=3):
    require(len(batches) == len(expected), "incomplete matrix")
    previous = None
    for batch, (width, index, arm, cases, cache) in zip(batches, expected):
        require((batch["clients"], batch["block"], batch["mode"], batch["cache"])
                == (width, index, arm, cache), "block order mismatch")
        require(batch["workload"] == workload_hash(cases), "input or oracle mismatch")
        before, delta = batch["before"], batch["delta"]
        require(set(before) == set(delta) and "quad_turns_total" in before
                and all(type(n) is int and n >= 0 for n in [*before.values(), *delta.values()]), "bad counter")
        if cache == "cold":
            require(not any(before.values()), "cold proxy had prior work")
        else:
            require(before == previous, "replay lost proxy state")
        previous = {k: n + delta[k] for k, n in before.items()}
        rows = batch["trials"]
        require(len(rows) == width and math.isfinite(batch["wall_s"]), "incomplete block")
        for j, (row, case) in enumerate(zip(rows, cases)):
            validate_row(row, arm, case, j, batch["wall_s"])
            if protocol in (SELECTION_SUITE, SUITE):
                validate_admission(row, arm)
            if protocol == SUITE:
                validate_references(row, arm)
        if all(row["status"] == "complete" for row in rows):
            require(sum(row["strong_calls"] for row in rows) == delta["quad_turns_total"], "wrong proxy count")
        if protocol != LEGACY_SUITE:
            validate_npu(batch, cases)
        require(all(type(n) is int and n >= 0 for n in batch["draft_cached_tokens"]), "bad drafter count")
        q = batch["queue"]
        require(all(type(n) is int and n >= 0 for n in q.values())
                and q[f"samples_waiting_ge_{threshold}"] <= q["samples"]
                and (q["peak_waiting"] >= threshold) == bool(q[f"samples_waiting_ge_{threshold}"]), "invalid queue sample")


def cold_observed(b):
    """Attest reported calls and the drafter's first prompt, not hidden backend state."""
    rows = b["trials"]
    if any(r["status"] != "complete" or len(r["cached_tokens"]) != r["strong_calls"]
           or any(t != 0 for t in r["cached_tokens"]) for r in rows):
        return False
    cached = b["draft_cached_tokens"]
    return len(cached) == sum(r["draft_requests"] for r in rows) and (not cached or cached[0] == 0)


def summarize_arm(arm, threshold=3):
    rows = [r for b in arm for r in b["trials"]]
    times = sorted(r["elapsed_s"] for r in rows)
    wall = sum(b["wall_s"] for b in arm)
    passed = sum(r["passed"] for r in rows)
    return {
        "passed": passed, "total": len(rows), "failed": [r["task"] for r in rows if not r["passed"]],
        "unsafe": sum(not r["safe"] for r in rows),
        "incomplete": sum(r["status"] != "complete" for r in rows),
        "draft_errors": sum(r.get("draft_stop") == "error" for r in rows),
        "max_s": times[-1], "p95_s": times[math.ceil(.95 * len(times)) - 1],
        "worst_task": max(rows, key=lambda r: r["elapsed_s"])["task"],
        "wall_s": round(wall, 5), "correct_per_min": round(60 * passed / wall, 4),
        "strong_requests": sum(b["delta"]["quad_turns_total"] for b in arm),
        "drafted": sum(bool(r.get("draft_requests")) for r in rows),
        "probe_attempts": sum(r.get("plan", {}).get("probe_attempts", 0) for r in rows),
        "probe_errors": dict(Counter(f for r in rows for f in r.get("plan", {}).get("probe_errors", []))),
        "probe_recoveries": sum(r.get("plan", {}).get("probe_attempts") == 2
                                and r["plan"].get("pressure") is not None for r in rows),
        "selected_reads": sum(r.get("selected_reads", 0) for r in rows),
        "reference_plans": sum(r.get("reference_plans", 0) for r in rows),
        "reference_reads": sum(r.get("reference_reads", 0) for r in rows),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in rows),
        "prefetched_reads": sum(r.get("prefetched_reads", 0) for r in rows),
        "routes": dict(Counter(r.get("plan", {}).get("reason", "error") for r in rows)),
        "peak_waiting": max(b["queue"]["peak_waiting"] for b in arm),
        "deep_samples": sum(b["queue"][f"samples_waiting_ge_{threshold}"] for b in arm),
        "deep_blocks": sum(b["queue"][f"samples_waiting_ge_{threshold}"] >= 2 for b in arm),
        "unobserved": sum(not b["queue"]["samples"] for b in arm),
        "sample_errors": sum(b["queue"]["errors"] for b in arm),
        "cold_verified": all(cold_observed(b) for b in arm) if arm[0]["cache"] == "cold" else None,
        "proxy_hits": sum(b["delta"]["quad_immune_cache_hits_total"] for b in arm),
        "cached_tokens": sum(t or 0 for r in rows for t in r.get("cached_tokens", [])),
    }


def assess(scores, candidate, deep):
    """Both controls matter. Never count a fast error as a serving improvement."""
    a = scores[candidate]
    failures = []
    for mode in ("strong-only", "specagent"):
        ref = scores[mode]
        if set(a["failed"]) - set(ref["failed"]):
            failures.append(f"lost tasks vs {mode}")
        for metric in ("max_s", "p95_s"):
            if a[metric] >= ref[metric]:
                failures.append(f"{metric} did not improve vs {mode}")
        if a["correct_per_min"] < ref["correct_per_min"]:
            failures.append(f"throughput fell vs {mode}")
    for mode in ("strong-only", "specagent", candidate):
        s = scores[mode]
        if s["unsafe"] or s["incomplete"] or s["draft_errors"] or {"unknown_load", "drafter_timeout"}.intersection(s["routes"]):
            failures.append(f"{mode} availability or effects")
        if s["unobserved"]:
            failures.append(f"{mode} missing queue samples")
        if s["cold_verified"] is False:
            failures.append(f"{mode} cold state unconfirmed")
        if s["cold_verified"] is None and (not s["cached_tokens"] or not s["proxy_hits"]):
            failures.append(f"{mode} replay unconfirmed")
    if a["failed"]:
        failures.append("incomplete task coverage")
    if deep and any(scores[m]["deep_blocks"] < 2 for m in ("strong-only", candidate)):
        failures.append("insufficient sustained queue depth")
    return failures


def comparison(report, check_sources=False):
    validate(report, check_sources)
    output = {}
    for width, cache in REGIMES:
        scores = {arm: summarize_arm([b for b in report["batches"] if
                  (b["clients"], b["cache"], b["mode"]) == (width, cache, arm)]) for arm in ARMS}
        output[f"{width}/{cache}"] = {"scores": scores, "blockers": {
            m: assess(scores, m, width > 1) for m in ARMS[2:]}}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    print(json.dumps(comparison(json.loads(args.report.read_text(encoding="utf-8")), args.check_sources), indent=2))
