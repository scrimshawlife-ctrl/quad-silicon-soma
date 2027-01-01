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


def sample():
    seed = 53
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
                             "rounds": 5 if fixed else 0},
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
    assert replay["suite"] == runner.SUITE and replay["npu_limit"] == 1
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
