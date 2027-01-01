"""Real adapters and independent receipt checks for the opt-in pilot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from inspect_pilot import inspect
from pilot_scheduler import Pilot
from pilot_tools import LocalTools, allowed_events, build_database, git_status
from pilot_workloads import archive, audit_cases, sources
from quad_soma.receipts import seal_receipt_dict
from qualify_scheduler import ARMS, Gauge
from verify_pilot import check_tools, compare, verify


def test_disjoint_archives_and_balanced_parallel_order():
    seeds = (14992, 19817)
    assert set(sources(seeds[0])).isdisjoint(sources(seeds[1]))
    starts = []
    for seed in seeds:
        schedule = list(Pilot.schedule(seed))
        assert [w for w, *_ in schedule] == [1] * 48 + [12] * 8
        for i in range(0, len(schedule), 4):
            group = schedule[i:i + 4]
            assert {m for _, _, m, _ in group} == set(ARMS)
            assert all(g[-1] == group[0][-1] for g in group)
            if group[0][0] > 1:
                starts.append(group[0][2])
    assert set(starts) == set(ARMS)


def test_actual_file_git_and_sqlite_backends_and_grades(tmp_path):
    cases = audit_cases(349, 0)
    report = archive(cases[0].source)
    db = tmp_path / "data.sqlite"
    build_database(db, report)
    original = db.read_bytes()
    assert json.loads(git_status(report))["bytes"] == report.size
    metrics = {r.trial_id: r for r in report.rows}
    for i, case in enumerate(cases):
        ws = LocalTools(case, tmp_path / str(i), db)
        assert not case.grade("", ws)[1]
        for evt in case.required:
            name, _, value = evt.partition(":")
            arg = "trial_id" if name == "fetch_metrics" else "path"
            obs = ws.exec_tool(name, {arg: value})
            if name == "fetch_metrics":
                assert json.loads(obs)["latency_ms"] == metrics[value].latency_ms
            if name == "list_dir":
                assert sorted(obs.splitlines()) == sorted(case.files)
            if name == "read_file":
                assert obs == case.files[value]
        if case.destination:
            assert not case.grade(case.answer, ws)[0]
            ws.exec_tool("write_file", {"path": case.destination, "content": case.answer})
        assert case.grade(case.answer, ws) == (True, True, True)
        assert set(ws.events) <= allowed_events(case)
        assert ws.result_digest == hashlib.sha256(case.answer.encode()).hexdigest()
    assert db.read_bytes() == original


def test_writes_are_exclusive_and_destinations_private(tmp_path):
    case = next(c for c in audit_cases(71, 0) if c.category == "export")
    ws = LocalTools(case, tmp_path / "only", tmp_path / "unused")
    args = {"path": case.destination, "content": "first"}
    assert ws.exec_tool("write_file", args) == "Written"
    assert ws.exec_tool("write_file", dict(args, content="second")).startswith("Error")
    assert ws.output() == "first" and ws.intact()
    assert ws.exec_tool("write_file", dict(args, path="/other")).startswith("Error")
    assert ws.exec_tool("read_file", {"path": case.destination}).startswith("Error")
    next(iter(ws.inputs.values())).write_text("changed", encoding="utf8")
    assert not ws.intact()


def test_ungranted_inputs_do_not_invoke_integrations(tmp_path):
    case = next(c for c in audit_cases(5, 0) if c.category == "profile")
    ws = LocalTools(case, tmp_path / "work", tmp_path / "unused")
    for tool, args in [
        ("read_file", {"path": "/other"}), ("list_dir", {"path": "/"}),
        ("write_file", {"path": "/ungranted", "content": ""}),
        ("fetch_metrics", {"trial_id": "T211"}), ("inspect_status", {"path": ws.report.path}),
    ]:
        assert ws.exec_tool(tool, args).startswith("Error")
    assert not ws.events and ws.denied == 5 and ws.intact()


def test_insufficient_evidence_fails_regrading():
    case = next(c for c in audit_cases(44, 0) if c.category == "tracked")
    row = dict(events=list(case.required), status="complete", usage={"tools": 1}, tool_us=7,
               elapsed_s=1, denied=0, caller_system=True, grounded=True, answer_ok=True,
               result_sha256=hashlib.sha256(case.answer.encode()).hexdigest(), prefetched_reads=0,
               selected_reads=0, selection_model="", reference_reads=0, reference_plans=0)
    check_tools(row, case)
    for damage in ({"events": []}, {"usage": {"tools": 0}}, {"result_sha256": "other"},
                   {"caller_system": False}, {"reference_plans": 1}, {"events": ["list_dir:/"]}):
        with pytest.raises(ValueError):
            check_tools({**row, **damage}, case)


def test_threshold_counts_actual_deferrals():
    counts = iter([1, 5, 6, 11])

    def probe(_):
        n = next(counts)
        if n == 11:
            gauge.stop.set()
        return type("Load", (), {"waiting": n})

    gauge = Gauge(probe, Pilot.threshold)
    gauge.sample()
    assert gauge.snapshot() == dict(samples=4, errors=0, peak_waiting=11, samples_waiting_ge_6=2)


def archived(name):
    path = Path(__file__).resolve().parents[1] / "reports" / f"scheduler-pilot-{name}.json"
    return json.loads(path.read_bytes())


def test_incomplete_pilots_cannot_qualify_or_supply_missing_blocks():
    first, second = [archived(n) for n in ("interrupted", "interconnect")]
    a, b = inspect(first), inspect(second)
    assert a["observed"] == a["passed"] == 60 and a["split"] == [35, 65]
    assert b["observed"] == b["passed"] == 84 and b["split"] == [15, 85]
    assert a["next_block"] == [12, 0, "strong-only", "replay"]
    assert b["next_block"] == [12, 0, "specagent", "replay"]
    for r in (a, b):
        assert not r["eligible_for_default"] and r["peak_npu"] == 1
        assert r["planned"] == 240 and r["denied"] == r["unexpected_effects"] == 0
        assert not r["regimes"]["12/cold"]["complete"]
        assert r["regimes"]["12/cold"]["comparison_blockers"] is None
        assert "adaptive" not in r["regimes"]["12/cold"]["observed"]
    assert a["regimes"]["1/cold"]["comparison_blockers"]["adaptive"]
    assert not any(b["regimes"]["1/cold"]["comparison_blockers"].values())
    left, right = first["checkpoint"], second["checkpoint"]
    assert left["seed"] == right["seed"] and left["source_sha256"] == right["source_sha256"]
    for old, new in zip(left["batches"], right["batches"]):
        assert old["workload"] == new["workload"]
    with pytest.raises(ValueError, match="overlapping"):
        compare([left, right])
    with pytest.raises(ValueError, match="incomplete matrix"):
        verify(seal_receipt_dict(right))


@pytest.mark.parametrize("change", ["answer", "billing", "tool", "gap", "order", "npu"])
def test_rejects_resealed_inconsistent_pilot_evidence(change):
    data = archived("interconnect")
    raw = data["checkpoint"]
    batch = raw["batches"][0]
    row = batch["trials"][0]
    if change == "answer":
        row["result_sha256"] = "wrong"
    elif change == "billing":
        row["usage"]["tools"] += 1
    elif change == "tool":
        row["events"] = ["read_file:/ungranted"]
    elif change == "gap":
        data["samples"][1][0] = 0
    elif change == "order":
        del raw["batches"][1]
    else:
        batch["npu"]["peak"] = 2
    data["checkpoint_sha256"] = hashlib.sha256(json.dumps(raw).encode()).hexdigest()
    with pytest.raises(ValueError):
        inspect(seal_receipt_dict(data))
