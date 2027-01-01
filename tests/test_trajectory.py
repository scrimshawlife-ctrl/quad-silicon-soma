"""Deterministic transition tests. No model server, worker thread or wall-clock guesses."""
from __future__ import annotations

import json

import pytest

from quad_soma import specagent as sa


def call(name="read_file", path="/note"):
    return {"id": name, "function": {"name": name, "arguments": json.dumps({"path": path})}}


def simulator(monkeypatch, drafts, strong, execute, **options):
    requests = []
    telemetry = []
    cfg = sa.SpecAgentConfig(**options)
    phases = {cfg.npu_url: iter(drafts), cfg.strong_url: iter(strong)}

    def post(url, payload, *_):
        if url == cfg.telemetry_url:
            telemetry.append(payload)
            return {}
        requests.append((url, json.loads(json.dumps(payload))))
        event = next(phases[url])
        if isinstance(event, Exception):
            raise event
        message = {"content": event} if isinstance(event, str) else {"tool_calls": event}
        return {"choices": [{"message": message}]}

    monkeypatch.setattr(sa, "_post_json", post)
    result = sa.run_specagent_turn("inspect", [], execute, cfg)
    assert len(telemetry) == 1
    return result, requests, telemetry[0]


@pytest.mark.parametrize(("drafts", "stop"), [
    ([""], sa.DraftStop.NO_CALLS),
    ([OSError("offline")], sa.DraftStop.ERROR),
    ([[call()], [call()]], sa.DraftStop.DUPLICATE),
    ([[call(), call("write_file"), call(path="/ignored")]], sa.DraftStop.MUTATION),
])
def test_handoff_reasons_and_observed_counters(monkeypatch, drafts, stop):
    invoked = []
    def execute(name, args):
        invoked.append((name, args["path"]))
        return "x" * 5000

    result, requests, record = simulator(monkeypatch, drafts, ["ok"], execute)
    assert result.draft_stop == stop
    assert result.status == sa.TurnStatus.COMPLETE
    assert record["strong_gpu_calls"] == 1
    assert "gpu_calls_saved" not in record
    if stop in {sa.DraftStop.DUPLICATE, sa.DraftStop.MUTATION}:
        assert invoked == [("read_file", "/note")]
        assert requests[-1][1]["messages"][-1]["content"] == "x" * 5000
        assert record["accepted_steps"] == 1
    else:
        assert invoked == []


def test_empty_completion_is_distinct_from_exhaustion(monkeypatch):
    result, requests, _ = simulator(monkeypatch, [], [], None, max_draft_steps=0, max_strong_steps=0)
    assert result.status == sa.TurnStatus.EXHAUSTED
    assert result.draft_stop == sa.DraftStop.BUDGET
    assert not requests
    complete, _, _ = simulator(monkeypatch, [], [""], None, max_draft_steps=0)
    assert complete.final_content == result.final_content == ""
    assert complete.status == sa.TurnStatus.COMPLETE


def test_read_cache_expires_at_mutation(monkeypatch):
    actions = []

    def execute(name, _):
        actions.append(name)
        return "new" if "write_file" in actions else "old"

    result, requests, _ = simulator(
        monkeypatch, [[call()]], [[call()], [call("write_file")], [call()], "done"],
        execute, max_draft_steps=1,
    )
    assert actions == ["read_file", "write_file", "read_file"]
    assert requests[-1][1]["messages"][-1]["content"] == "new"
    assert result.repairs == 1


def test_missing_read_does_not_poison_repair(monkeypatch):
    answers = iter(["File not found", "present"])
    result, requests, _ = simulator(
        monkeypatch, [[call()]], [[call()], "done"], lambda *_: next(answers), max_draft_steps=1,
    )
    assert result.accepted_draft_steps == 0
    assert result.repairs == 1
    assert requests[-1][1]["messages"][-1]["content"] == "present"
