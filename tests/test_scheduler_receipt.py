"""Check measured outcomes without labeling an experimental policy a default."""
import json
from pathlib import Path

import pytest

from bench_scheduler import summarize
from quad_soma.receipts import seal_receipt_dict
from verify_scheduler import check, check_evidence, p95


def recorded(name="adaptive-scheduler-v6.json"):
    p = Path(__file__).resolve().parents[1] / "reports" / name
    return json.loads(p.read_text(encoding="utf-8"))


def test_recorded_policy_coverage():
    metrics = check(recorded())
    assert set(metrics) == {1, 2}
    assert metrics[1]["drafted_turns"] == 0
    assert any(b["mode"] == "adaptive" and any(t.get("draft_requests") for t in b["trials"])
               for b in recorded()["batches"] if b["clients"] == 2)


def test_failures_remain_in_totals_and_consume_proxy_requests():
    result = summarize([{
        "trials": [{"status": "error", "task": "any", "passed": False, "elapsed_s": 2.5}],
        "wall_s": 2.5, "delta": {"quad_turns_total": 4},
    }])
    assert result["passed"] == 0 and result["total"] == result["incomplete"] == 1
    assert result["strong_requests"] == 4
    assert result["draft_requests"] is None and result["strong_completion_tokens"] is None
    assert result["p95_s"] == 2.5 and result["correct_per_min"] == 0


def test_even_a_resealed_partial_or_unmatched_run_fails():
    report = recorded()
    report["batches"].pop()
    with pytest.raises(ValueError, match="trial matrix"):
        check(seal_receipt_dict(report))
    report = recorded()
    report["batches"][0]["trials"][0]["task"] = "unmatched"
    with pytest.raises(ValueError, match="unknown task"):
        check(seal_receipt_dict(report))


def test_reject_inconsistent_summary_and_turn_count():
    report = recorded()
    report["summaries"]["1/adaptive"]["passed"] += 1
    with pytest.raises(ValueError, match="summary"):
        check(seal_receipt_dict(report))
    report = recorded()
    report["batches"][0]["delta"]["quad_turns_total"] += 1
    with pytest.raises(ValueError, match="proxy turn count"):
        check(seal_receipt_dict(report))

def test_p95_uses_recorded_precision_and_second_slowest_of_24():
    rows = {i: {"elapsed_s": i / 10} for i in range(22)}
    rows.update({22: {"elapsed_s": 3.14159}, 23: {"elapsed_s": 10}})
    assert p95(rows) == 3.14159
    assert p95(dict(list(rows.items())[:12])) == 1.1


def test_resealed_mismatched_seed_fails_even_with_matching_arms():
    report = recorded()
    report["seed"] += 1
    with pytest.raises(ValueError, match="seed"):
        check(seal_receipt_dict(report))


def test_reject_unaccounted_read_and_unverified_correction():
    row = {"plan": {"reason": "explicit_reads", "pressure": {"active": 0}, "rounds": 0},
           "usage": {"tools": 2}, "prefetched_reads": 2, "draft_requests": 0,
           "delta_verified": False, "delta_corrected": False, "status": "complete", "strong_calls": 1}
    check_evidence(row, "adaptive")
    with pytest.raises(ValueError, match="prefetch plan"):
        check_evidence(row, "specagent")
    with pytest.raises(ValueError, match="prefetch count"):
        check_evidence({**row, "prefetched_reads": 3}, "adaptive")
    with pytest.raises(ValueError, match="unverified correction"):
        check_evidence({**row, "delta_corrected": True}, "adaptive")
    with pytest.raises(ValueError, match="strong handoff"):
        check_evidence({**row, "strong_calls": 0}, "adaptive")

def test_repeated_hardware_comparison_preserves_the_fixes():
    report = recorded("adaptive-scheduler-v6-r2.json")
    assert report["repeats"] == 2 and "source_sha256" in report
    gates = check(report)
    for arm in gates.values():
        assert arm["complete_and_available"] and arm["all_passed"]
        assert arm["p95_lower"] and arm["more_correct_per_min"]
        assert not arm["max_lower"]  # the earlier run still regressed at the maximum
        assert arm["prefetched_reads"] > 0
    inventory = [r for b in report["batches"] for r in b["trials"]
                 if r["task"] == "sa_hop_inventory_delta"]
    assert len(inventory) == 12 and all(r["delta_verified"] for r in inventory)
    dual_section = [r for b in report["batches"] if b["mode"] == "specagent"
                    for r in b["trials"] if r["task"] == "sa_drift_45k_dual_section"]
    assert len(dual_section) == 4 and all(r["draft_stop"] == "full_read_handoff" for r in dual_section)


def test_v6_observed_maximum_and_p95_clear_both_loads():
    report = recorded("adaptive-scheduler-v6-r3.json")
    assert report["repeats"] == 2
    for metrics in check(report).values():
        assert metrics["all_passed"] and metrics["complete_and_available"]
        assert metrics["p95_lower"] and metrics["max_lower"]
        assert metrics["max_s"]["adaptive"] < metrics["max_s"]["specagent"]
        # This run covered explicit reads. Separate workloads exercise queueing.
        assert metrics["prefetched_reads"] > 0 and metrics["drafted_turns"] == 0
