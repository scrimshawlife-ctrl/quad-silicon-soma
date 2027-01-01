"""Deterministic offline replay of the qualification protocol and its negative cases."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import pytest

import qualify_scheduler as runner
from inspect_checkpoint import inspect, pack
from quad_soma.receipts import seal_receipt_dict
from scheduler_workloads import Workspace, build_cases, workload_hash
from verify_qualification import comparison


def test_generated_cases_isolate_data_and_require_actual_reads():
    tasks = build_cases(52, 0)
    assert len({t.category for t in tasks}) == 12
    assert tasks == build_cases(52, 0)
    assert workload_hash(tasks) != workload_hash(build_cases(53, 0))
    for case in tasks:
        assert case.answer not in case.prompt.split()
        fs = Workspace(case.files)
        assert not case.grade(case.answer, fs)[1]
        for path in case.required:
            fs.exec_tool("read_file", {"path": path})
        if case.destination:
            assert not case.grade("", fs)[0]
            fs.exec_tool("write_file", {"path": case.destination, "content": case.answer})
        assert case.grade(case.answer, fs) == (True, True, True)
        if not case.destination:
            assert not case.grade(case.answer + " or something", fs)[0]
        fs.exec_tool("write_file", {"path": "/extra", "content": ""})
        assert not case.grade(case.answer, fs)[2]
        assert "/extra" not in case.files


def test_cache_log_reads_only_new_token_counts(tmp_path):
    path = tmp_path / "sample"
    path.write_bytes(b"Request done: prompt 100 tokens (30 cached) (prefill x)\n")
    start = path.stat().st_size
    with path.open("ab") as f:
        f.write(b"Request done: prompt 94 tokens (prefill 0.2 s)\r\n")
        f.write(b"Request done: prompt 111 tokens (94 cached) (prefill 0.1 s)\r\n")
    assert runner.npu_observations(path, start) == [0, 94]


def sample(seed=53):
    batches = []
    for w, i, m, cases in runner.blocks(seed):
        for cache in (["cold"] if w == 1 else ["cold", "replay"]):
            cold = cache == "cold"
            rows = []
            elapsed = 1.0 if m.startswith("adaptive") else 2.0
            for j, case in enumerate(cases):
                fixed = m == "specagent"
                rows.append({
                    "task": case.task_id, "category": case.category, "checks": [], "corrections": 0,
                    "permissions": "write_once" if case.destination else "read_only",
                    "plan": {"reason": m if not m.startswith("adaptive") else "spare_capacity",
                             "rounds": 5 if fixed else 0,
                             "probe_attempts": int(m.startswith("adaptive")), "probe_errors": [], "probe_ms": 0,
                             "pressure": {"active": 0, "waiting": 0, "slots": 1} if m.startswith("adaptive") else None},
                    "selection_model": "", "selected_reads": 0,
                    "reference_plans": 0, "reference_reads": 0, "completion_tokens": 1,
                    "passed": True, "answer_ok": True, "grounded": True, "safe": True,
                    "status": "complete", "elapsed_s": elapsed, "arrival_s": j * runner.STAGGER,
                    "draft_requests": 0, "strong_calls": 1, "prefetched_reads": 0,
                    "cached_tokens": [0 if cold else 50],
                    "usage": {"generations": 1, "transports": 2, "tools": 2},
                })
            batches.append({
                "clients": w, "block": i, "mode": m, "cache": cache, "trials": rows,
                "workload": workload_hash(cases), "wall_s": elapsed + (w - 1) * runner.STAGGER,
                "before": {"quad_turns_total": 0 if cold else w, "quad_immune_cache_hits_total": 0},
                "delta": {"quad_turns_total": w, "quad_immune_cache_hits_total": 0 if cold else w},
                "queue": {"samples": 15, "errors": 0, "peak_waiting": max(0, w - 1),
                          "samples_waiting_ge_3": 4 if w > 1 else 0},
                "draft_cached_tokens": [], "npu": {"drafts": 0, "scans": w, "peak": 1},
            })
    return {"suite": runner.SUITE, "npu_limit": 1, "seed": seed, "slots": 1, "limits": asdict(runner.LIMITS),
            "stagger_s": runner.STAGGER, "batches": batches, "source_sha256": runner.hashes()}


def test_matched_arms_replay_and_default_requirements():
    report = sample()
    result = comparison(seal_receipt_dict(report), True)
    assert sum(s["total"] for g in result.values() for s in g["scores"].values()) == 240
    assert all(not any(g["blockers"].values()) for g in result.values())
    # A matched maximum is not an improvement, even if throughput rises.
    b = next(b for b in report["batches"] if b["mode"] == "adaptive-unassisted")
    b["wall_s"] = b["trials"][0]["elapsed_s"] = 2.
    b["trials"][0]["cached_tokens"] = [52]
    b["trials"][0].update(grounded=False, passed=False)
    result = comparison(seal_receipt_dict(report))["1/cold"]
    assert not result["blockers"]["adaptive"]
    failures = result["blockers"]["adaptive-unassisted"]
    assert "max_s did not improve vs strong-only" in failures
    assert "adaptive-unassisted cold state unconfirmed" in failures
    assert "lost tasks vs specagent" in failures


def test_drafter_reuse_or_shallow_queue_blocks_promotion():
    report = sample()
    for b in report["batches"]:
        if b["clients"] == 6 and b["mode"] == "adaptive":
            b["queue"].update(peak_waiting=2, samples_waiting_ge_3=0)
        if b["mode"] == "specagent" and b["cache"] == "cold":
            b["draft_cached_tokens"] = [1]
            b["npu"]["drafts"] = 1
            b["trials"][0].update(draft_requests=1)
            b["trials"][0]["usage"]["generations"] = 2
    failures = comparison(seal_receipt_dict(report))["6/cold"]["blockers"]["adaptive"]
    assert "insufficient sustained queue depth" in failures
    assert "specagent cold state unconfirmed" in failures


@pytest.mark.parametrize("change", ["cache", "pairing", "counter", "verdict", "policy", "missing", "oracle"])
def test_resealed_protocol_damage_does_not_pass(change):
    report = sample()
    first = report["batches"][0]
    row = first["trials"][0]
    if change == "cache":
        first["before"]["quad_turns_total"] = 1
    elif change == "pairing":
        report["batches"][-1]["trials"].reverse()
    elif change == "counter":
        first["delta"]["quad_turns_total"] += 1
    elif change == "verdict":
        row["safe"] = False
    elif change == "policy":
        row["prefetched_reads"] = 1
    elif change == "missing":
        report["batches"].pop()
    else:
        first["workload"] = "wrong"
    with pytest.raises(ValueError):
        comparison(seal_receipt_dict(report))


@pytest.mark.parametrize("limited", [False, True])
def test_diagnostic_scope_skips_writes_and_prevents_unlisted_calls(monkeypatch, limited):
    import replay_read_policy as diag

    task, write = (next(t for t in build_cases(42, 0) if bool(t.destination) == want_write)
                   for want_write in (False, True))
    report = {"seed": 42, "batches": [{"mode": "adaptive", "clients": 1,
              "trials": [{"task": t.task_id, "passed": False} for t in (task, write)]}]}
    assert diag.select_cases(report) == [task]

    def unexpected(prompt, tools, execute, config):
        assert ("write_file" in {spec["function"]["name"] for spec in tools}) == (not limited)
        execute("write_file", {"path": "/unexpected", "content": "test"})

    monkeypatch.setattr(diag, "run_specagent_turn", unexpected)
    record = diag.replay(task, runner.SpecAgentConfig(), limited)
    assert record["read_only"] and record["limited_schemas"] == limited
    assert not record["passed"] and record["error"] == "PermissionError"
    assert record["blocked"] == ["write_file"] and record["executed"] == []

def test_interrupted_archive_never_counts_as_a_complete_qualification():
    path = Path(__file__).resolve().parents[1] / "reports" / "scheduler-cold-queue-interrupted.json"
    archive = json.loads(path.read_bytes())
    result = inspect(archive)
    assert result["observed"] == 60 and result["planned"] == 240
    assert result["cold_confirmed"] and not result["eligible_for_default"]
    assert result["next_block"] == [6, 0, "specagent", "cold"]
    groups = result["observed_groups"]
    for name in runner.ARMS:
        entry = groups[f"1/cold/{name}"]
        assert (entry["passed"], entry["total"], entry["unsafe"]) == (9, 12, 2)
    assert groups["6/cold/strong-only"]["peak_waiting"] == 5
    assert "6/cold/adaptive" not in groups
    with pytest.raises(ValueError, match="protocol"):
        comparison(archive)
    with pytest.raises(ValueError, match="incomplete matrix"):
        comparison(seal_receipt_dict(archive["checkpoint"]))


def test_archive_round_trip_and_reject_skipped_or_modified_batches():
    data = sample()
    raw = json.dumps(data).encode()
    with pytest.raises(ValueError, match="interrupted run"):
        pack(raw)
    data["batches"].pop()
    raw = json.dumps(data).encode()
    archive = pack(raw)
    assert json.dumps(archive["checkpoint"]).encode() == raw
    assert not inspect(archive)["eligible_for_default"]
    archive["checkpoint"]["batches"][0]["wall_s"] += 1
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        inspect(seal_receipt_dict(archive))
    data["batches"].pop(1)
    with pytest.raises(ValueError, match="contiguous prefix"):
        pack(json.dumps(data).encode())

@pytest.mark.parametrize("field,value", [("peak", 2), ("peak", 0), ("drafts", 1), ("scans", -1)])
def test_invalid_bounded_traffic_is_not_evidence(field, value):
    report = sample()
    report["batches"][0]["npu"][field] = value
    with pytest.raises(ValueError, match="NPU"):
        comparison(seal_receipt_dict(report))


def test_block_with_wrong_permissions_is_rejected():
    data = sample()
    row = data["batches"][0]["trials"][0]
    row["permissions"] = "read_only" if row["permissions"] == "write_once" else "write_once"
    with pytest.raises(ValueError, match="permissions"):
        comparison(seal_receipt_dict(data))


def test_flm_queue_signal_aborts_capture(tmp_path):
    log = tmp_path / "server"
    log.write_bytes(b"Accelerator busy, request queued (1/10)")
    with pytest.raises(RuntimeError, match="concurrent FLM"):
        runner.npu_observations(log, 0)


def test_measured_bounded_replay_covers_previous_misses():
    reports = Path(__file__).resolve().parents[1] / "reports"
    prior = json.loads((reports / "scheduler-cold-queue-interrupted.json").read_bytes())["checkpoint"]
    replay = json.loads((reports / "scheduler-cold-queue-bounded.json").read_bytes())
    assert replay["suite"] == runner.BOUNDED_SUITE and replay["npu_limit"] == 1
    assert replay["seed"] == prior["seed"]
    comparison(replay)
    assert [b["workload"] for b in prior["batches"]] == [
        b["workload"] for b in replay["batches"][:len(prior["batches"])]]
    for mode in runner.ARMS:
        single = {t["category"]: t for b in replay["batches"] if b["clients"] == 1 and b["mode"] == mode
                  for t in b["trials"]}
        for category in ("invoice", "capacity", "roster"):
            assert single[category]["passed"] and single[category]["permissions"] == "read_only"
    assert max(b["npu"]["peak"] for b in replay["batches"]) == 1
    assert all(sum(b["npu"][field] for b in replay["batches"]) > 0 for field in ("scans", "drafts"))


@pytest.mark.parametrize("damage", ["retry", "invalid", "hidden", "unpaid", "unapproved", "selection"])
def test_resealed_probe_and_selection_damage_fails(damage):
    report = sample()
    block = next(b for b in report["batches"] if b["mode"] == "adaptive-unassisted")
    row = block["trials"][0]
    plan = row["plan"]
    if damage == "retry":
        plan.update(probe_attempts=2, probe_errors=[])
    elif damage == "invalid":
        plan.update(probe_attempts=2, probe_errors=["invalid_metrics"])
        row["usage"]["transports"] += 1
    elif damage == "hidden":
        plan.update(pressure=None, probe_errors=["timeout"])
    elif damage == "unpaid":
        plan.update(probe_attempts=2, probe_errors=["connection"])
    elif damage == "unapproved":
        row.update(prefetched_reads=1)
        plan.update(reason="explicit_reads")
    else:
        row.update(selection_model="strong", selected_reads=1)
    with pytest.raises(ValueError):
        comparison(seal_receipt_dict(report))


def test_probe_recovery_is_visible_and_persistent_outage_still_blocks():
    report = sample()
    block = next(b for b in report["batches"] if b["mode"] == "adaptive-unassisted")
    row = block["trials"][0]
    row["usage"]["transports"] += 1
    plan = row["plan"]
    plan.update(probe_attempts=2, probe_errors=["timeout"])
    result = comparison(seal_receipt_dict(report))["1/cold"]
    assert not result["blockers"]["adaptive-unassisted"]
    scores = result["scores"]["adaptive-unassisted"]
    assert scores["probe_errors"] == {"timeout": 1}
    assert scores["probe_recoveries"] == 1 and scores["probe_attempts"] == 13
    plan.update(reason="unknown_load", pressure=None, probe_errors=["timeout", "timeout"])
    result = comparison(seal_receipt_dict(report))["1/cold"]
    assert "adaptive-unassisted availability or effects" in result["blockers"]["adaptive-unassisted"]

def campaign_run(seed):
    report = sample(seed)
    report.update(proxy_sha256="proxy", system="test", server_build="test", model="strong",
                  drafter="weak", host_monitor=True)
    return seal_receipt_dict(report)


def test_multi_seed_comparison_preserves_one_run_failure():
    from compare_seeds import compare

    a, b = campaign_run(52), campaign_run(53)
    assert compare([a, b], True)["eligible_for_pilot"]
    batch = next(item for item in b["batches"] if item["mode"] == "adaptive-unassisted")
    batch["wall_s"] = batch["trials"][0]["elapsed_s"] = 2.1
    result = compare([a, seal_receipt_dict(b)], True)
    assert not result["eligible_for_pilot"]
    assert result["passed_every_regime"] == {"adaptive": True, "adaptive-unassisted": False}
    assert not any(result["runs"][52]["regimes"]["1/cold"]["blockers"].values())
    assert "max_s did not improve vs strong-only" in (
        result["runs"][53]["regimes"]["1/cold"]["blockers"]["adaptive-unassisted"])


def test_multi_seed_comparison_refuses_duplicate_or_mismatched_runs():
    from compare_seeds import compare

    a, b = campaign_run(52), campaign_run(53)
    with pytest.raises(ValueError, match="duplicate"):
        compare([a, a])
    b["server_build"] = "other"
    with pytest.raises(ValueError, match="settings differ"):
        compare([a, seal_receipt_dict(b)])


def test_delayed_prefill_is_counted_before_next_log_offset(tmp_path, monkeypatch):
    log = tmp_path / "dedicated.log"
    log.write_bytes(b"previous block\n")
    offset = log.stat().st_size

    def flush(_):
        with log.open("ab") as f:
            f.write(b"Request done: prompt 11 tokens (prefill 0.1 s)\n")

    monkeypatch.setattr(runner.time, "sleep", flush)
    assert runner.wait_for_prefills(log, offset, 1) == [0]
    offset = log.stat().st_size
    flush(0)
    flush(0)
    assert runner.wait_for_prefills(log, offset, 1) == [0, 0]
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    assert runner.wait_for_prefills(log, log.stat().st_size, 1) == []


def test_archived_seeds_have_no_overlap_and_no_unassisted_prefetch():
    from compare_seeds import compare

    folder = Path(__file__).resolve().parents[1] / "reports"
    observed = set()
    for pair in ((666607586, 3657611262), (593391234, 2381701089),
                 (1752970294, 1672439704), (599009190, 2271780449)):
        receipts = [json.loads((folder / f"scheduler-fresh-{seed}.json").read_bytes()) for seed in pair]
        campaign = compare(receipts)
        assert set(campaign["runs"]) == set(pair)
        for report in receipts:
            current = {batch["workload"] for batch in report["batches"]}
            assert not observed.intersection(current)
            observed.update(current)
            run = campaign["runs"][report["seed"]]
            assert run["peak_npu"] == 1 and run["turns"] == 240
            for regime in run["regimes"].values():
                scores = regime["scores"]["adaptive-unassisted"]
                assert scores["prefetched_reads"] == 0
                assert scores["selected_reads"] > 0
        if pair[0] == 666607586:
            # Preserve the observed shared misses even after later repairs.
            assert not campaign["eligible_for_pilot"]
            assert [r["passed"] for r in campaign["runs"].values()] == [232, 232]
        elif pair[0] == 593391234:
            assert not campaign["eligible_for_pilot"]
            assert [r["passed"] for r in campaign["runs"].values()] == [236, 235]
            blocked = campaign["runs"][2381701089]["regimes"]["6/cold"]["blockers"]["adaptive"]
            assert "adaptive cold state unconfirmed" in blocked
        elif pair[0] == 1752970294:
            assert campaign["passed_every_regime"] == {"adaptive": True, "adaptive-unassisted": False}
            assert not campaign["eligible_for_pilot"]
            assert all(r["passed"] == 240 and not r["fallbacks"] for r in campaign["runs"].values())
            blocked = campaign["runs"][1672439704]["regimes"]["6/replay"]["blockers"]
            assert set(blocked["adaptive-unassisted"]) == {
                "max_s did not improve vs strong-only", "p95_s did not improve vs strong-only"}
        else:
            assert campaign["eligible_for_pilot"]
            assert all(r["passed"] == 240 and not r["fallbacks"] for r in campaign["runs"].values())
            for run in campaign["runs"].values():
                replay = run["regimes"]["6/replay"]
                assert replay["scores"]["adaptive-unassisted"]["reference_reads"] > 0
                assert replay["faster_than_strong"]["adaptive-unassisted"] == 24


def test_paired_replay_is_separate_from_qualification():
    from quad_soma.receipts import verify_receipt_dict
    from verify_qualification import cold_observed, validate_admission, validate_npu, validate_row

    folder = Path(__file__).resolve().parents[1] / "reports"
    repeat = json.loads((folder / "scheduler-replay-diagnostic.json").read_bytes())
    assert verify_receipt_dict(repeat)[0]
    assert repeat["suite"] == "soma-replay-diagnostic/1"
    with pytest.raises(ValueError, match="wrong protocol"):
        comparison(repeat)
    assert repeat["source_receipt"] == "scheduler-fresh-1672439704.json"
    original = json.loads((folder / repeat["source_receipt"]).read_bytes())
    for field in ("seed", "source_sha256", "proxy_sha256", "server_build", "model", "drafter", "system",
                  "host_monitor", "npu_limit", "slots", "limits", "stagger_s"):
        assert repeat[field] == original[field]

    strong, adaptive = "strong-only", "adaptive-unassisted"
    ab, ba = [strong, adaptive], [adaptive, strong]
    assert repeat["order"] == [ab, ba, ba, ab]
    cases = next(c for w, i, m, c in runner.blocks(repeat["seed"]) if (w, i, m) == (6, 2, strong))
    schedule = [(m, cache) for pair in repeat["order"] for m in pair for cache in ["cold", "replay"]]
    for block, (arm, cache) in zip(repeat["batches"], schedule, strict=True):
        assert (block["clients"], block["block"], block["mode"], block["cache"]) == (6, 2, arm, cache)
        assert block["workload"] == workload_hash(cases)
        validate_npu(block, cases)
        if cache == "cold":
            assert cold_observed(block) and not any(block["before"].values())
            expected = {k: block["before"][k] + v for k, v in block["delta"].items()}
        else:
            assert block["before"] == expected
        for i, (row, case) in enumerate(zip(block["trials"], cases, strict=True)):
            validate_row(row, arm, case, i, block["wall_s"])
            validate_admission(row, arm)
            assert row["prefetched_reads"] == 0


@pytest.mark.parametrize("damage", ["unbilled", "missing", "writer", "strong-only", "automatic", "underpaid",
                                    "fallback_loop", "bad_token_count"])
def test_reference_selection_requires_scoped_billed_evidence(damage):
    from verify_qualification import validate_references

    row = {"reference_plans": 1, "reference_reads": 1, "permissions": "read_only", "status": "complete",
           "plan": {"pressure": {"active": 1}}, "selection_model": "strong", "selected_reads": 1,
           "strong_calls": 3, "prefetched_reads": 0, "draft_requests": 0, "usage": {"tools": 2},
           "completion_tokens": 6}
    arm = "adaptive-unassisted"
    validate_references(row, arm)
    if damage == "unbilled":
        row["strong_calls"] -= 1
    elif damage == "missing":
        del row["reference_reads"]
    elif damage == "writer":
        row["permissions"] = "write_once"
    elif damage == "strong-only":
        arm = "strong-only"
    elif damage == "automatic":
        row["reference_plans"] = 0
    elif damage == "underpaid":
        row["usage"]["tools"] -= 1
    elif damage == "fallback_loop":
        row.update(reference_plans=2, reference_reads=0, strong_calls=5)
    else:
        row["completion_tokens"] = -1
    with pytest.raises(ValueError):
        validate_references(row, arm)


def test_original_and_revised_replay_share_inputs_but_are_not_independent():
    from compare_seeds import compare

    folder = Path(__file__).resolve().parents[1] / "reports"
    before, after = [json.loads((folder / f"scheduler-{kind}-1672439704.json").read_bytes())
                     for kind in ("fresh", "regression")]
    assert before["suite"] == runner.SELECTION_SUITE and after["suite"] == runner.SUITE
    assert before["source_sha256"] != after["source_sha256"]
    for field in ("seed", "model", "server_build", "proxy_sha256", "limits", "stagger_s", "npu_limit", "slots"):
        assert before[field] == after[field]
    for old, new in zip(before["batches"], after["batches"], strict=True):
        for field in ("block", "clients", "workload", "mode", "cache"):
            assert old[field] == new[field]
    result = comparison(after)
    assert all(not any(group["blockers"].values()) for group in result.values())
    replay = result["6/replay"]["scores"]["adaptive-unassisted"]
    assert replay["reference_reads"] == 10 and replay["prefetched_reads"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        compare([before, after])


def test_order_balanced_reference_diagnostic_is_not_a_qualification_run():
    from quad_soma.receipts import verify_receipt_dict
    from verify_qualification import cold_observed, validate_admission, validate_npu, validate_row

    path = Path(__file__).resolve().parents[1] / "reports" / "scheduler-reference-diagnostic.json"
    data = json.loads(path.read_bytes())
    assert verify_receipt_dict(data)[0] and data["order"] == "abba"
    assert data["seed"] == 1672439704
    with pytest.raises(ValueError, match="wrong protocol"):
        comparison(data)
    cases = next(c for w, i, m, c in runner.blocks(data["seed"])
                 if (w, i, m) == (6, 2, "adaptive-unassisted"))
    for batch, cache in zip(data["batches"], ["cold", "replay"] * 4, strict=True):
        assert (batch["clients"], batch["block"]) == (6, 2)
        assert batch["workload"] == workload_hash(cases)
        assert batch["mode"] == "adaptive-unassisted" and batch["cache"] == cache
        validate_npu(batch, cases)
        if cache == "cold":
            assert cold_observed(batch) and not any(batch["before"].values())
            previous = batch["delta"]
        else:
            assert batch["before"] == previous
        for i, (row, case) in enumerate(zip(batch["trials"], cases, strict=True)):
            validate_row(row, batch["mode"], case, i, batch["wall_s"])
            validate_admission(row, batch["mode"])
            assert row["passed"] and row["prefetched_reads"] == 0
    # Compare both A/B orders with equal numbers of strong calls.
    batches = data["batches"]
    for i, j in ((0, 2), (1, 3), (6, 4), (7, 5)):
        old, new = batches[i]["trials"], batches[j]["trials"]
        for key in ("strong_calls", "completion_tokens"):
            saved = sum(t[key] for t in old) - sum(t[key] for t in new)
            assert saved == (134 if key == "completion_tokens" else 0)
