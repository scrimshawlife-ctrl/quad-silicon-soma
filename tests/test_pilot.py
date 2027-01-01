"""Real adapters and independent receipt checks for the opt-in pilot."""
from __future__ import annotations

import hashlib
import json

import pytest

from pilot_scheduler import Pilot
from pilot_tools import LocalTools, allowed_events, build_database, git_status
from pilot_workloads import archive, audit_cases, sources
from qualify_scheduler import ARMS, Gauge
from verify_pilot import check_tools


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
