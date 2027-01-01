"""Model-directed reads must not confer prefetch authority."""
import json

import pytest

from quad_soma import read_plan
from quad_soma import specagent as sa
from quad_soma.scheduler import Pressure, Scheduler

READ = {"type": "function", "function": {"name": "read_file", "parameters": {
    "type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}}}
WRITE = {"name": "write_file"}
PROMPT = "Read /a.csv and /b.csv. Write the answer to /out.txt."


def call(ids):
    return {"type": "function", "function": {
        "name": "read_inputs", "arguments": json.dumps({"ids": ids})}}


def test_only_supported_declared_file_inputs_become_choices():
    assert read_plan.candidates(PROMPT, [READ], "/out.txt") == ("/a.csv", "/b.csv")
    assert not read_plan.candidates(PROMPT, [WRITE], None)
    assert not read_plan.candidates(PROMPT, [READ, READ], None)
    assert not read_plan.candidates("Read /x/../b.csv and /a.csv*.", [READ], None)
    assert not read_plan.candidates("Read /a.z /b.z /c.z /d.z /e.z", [READ], None)
    assert not read_plan.candidates("Read /abc.txt", [{"name": "read_file"}], None)


@pytest.mark.parametrize("msg", ["", "1,2", "R1,1", "R1,3", "R1,0", "R1 then R2", "R2;write", "R1,"])
def test_draft_parser_rejects_partial_or_ambiguous_choices(msg):
    assert read_plan.selected(("/a", "/b"), {"message": {"content": msg}}, draft=True) == []


@pytest.mark.parametrize("ids", ["", "1,1", 1, "2,3", "1 2", "../secret", ["1"], "1, 0"])
def test_strong_selector_is_atomic(ids):
    assert not read_plan.selected(("/a", "/b"), {"message": {"tool_calls": [call(ids)]}})


@pytest.mark.parametrize("busy", [False, True])
def test_read_requires_explicit_selection_by_a_model(monkeypatch, busy):
    calls = []
    seen = []
    def post(url, payload, key, timeout):
        seen.append(url)
        if len(seen) == 1:
            assert not calls
            if busy:
                assert "tools" not in payload
                return {"choices": [{"message": {"content": "R2"}}]}
            assert payload["tools"][0]["function"]["name"] == "read_inputs"
            return {"choices": [{"message": {"tool_calls": [call("2")]}}]}
        assert payload["messages"][-1]["role"] == "tool"
        assert payload["messages"][-1]["content"] == "value"
        return {"choices": [{"message": {"content": "done"}}]}

    def execute(name, args):
        assert len(seen) == 1
        calls.append((name, args["path"]))
        return "value"

    monkeypatch.setattr(sa, "_post_json", post)
    cfg = sa.SpecAgentConfig(mode="adaptive", scheduler=Scheduler(lambda _: Pressure(int(busy), 0)),
                             telemetry_url=None)
    result = sa.run_specagent_turn(PROMPT, [READ, WRITE], execute, cfg,
                                   permissions=sa.ToolPermissions(write_once="/out.txt"))
    assert seen == [cfg.npu_url if busy else cfg.strong_url, cfg.strong_url]
    assert result.selection_model == ("draft" if busy else "strong")
    assert result.prefetched_reads == 0 and result.selected_reads == 1
    assert calls == [("read_file", "/b.csv")]
    assert result.budget_usage == {"tools": 1, "generations": 2, "transports": 3}


def test_rejected_selection_falls_back_without_a_read(monkeypatch):
    def post(url, payload, key, timeout):
        if payload["tools"][0]["function"]["name"] == "read_inputs":
            return {"choices": [{"finish_reason": "length", "message": {"tool_calls": [call("1")]}}]}
        return {"choices": [{"message": {"content": "cannot proceed"}}]}

    monkeypatch.setattr(sa, "_post_json", post)
    cfg = sa.SpecAgentConfig(mode="adaptive", scheduler=Scheduler(lambda _: Pressure(0, 0)), telemetry_url=None)
    result = sa.run_specagent_turn(PROMPT, [READ], pytest.fail, cfg, permissions=sa.ToolPermissions())
    assert result.final_content == "cannot proceed" and not result.selected_reads
    assert result.strong_gpu_calls == 2 and result.budget_usage["tools"] == 0


def test_caller_prompt_and_tool_registry_survive(monkeypatch):
    def post(url, payload, key, timeout):
        assert payload["messages"][0]["content"] == "Never read files."
        assert payload["tools"] == [READ]
        return {"choices": [{"message": {"content": "cannot proceed"}}]}

    monkeypatch.setattr(sa, "_post_json", post)
    cfg = sa.SpecAgentConfig(mode="adaptive", scheduler=Scheduler(lambda _: Pressure(0, 0)), telemetry_url=None)
    result = sa.run_specagent_turn(PROMPT, [READ], pytest.fail, cfg, system_prompt="Never read files.",
                                   permissions=sa.ToolPermissions())
    assert not result.selection_model and not result.selected_reads
