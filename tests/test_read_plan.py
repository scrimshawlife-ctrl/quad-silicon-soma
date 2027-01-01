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


def test_only_supported_declared_file_inputs_become_choices():
    assert read_plan.candidates(PROMPT, [READ], "/out.txt") == ("/a.csv", "/b.csv")
    assert not read_plan.candidates(PROMPT, [WRITE], None)
    assert not read_plan.candidates(PROMPT, [READ, READ], None)
    assert not read_plan.candidates("Read /x/../b.csv and /a.csv*.", [READ], None)
    assert not read_plan.candidates("Read /a.z /b.z /c.z /d.z /e.z", [READ], None)
    assert not read_plan.candidates("Read /abc.txt", [{"name": "read_file"}], None)
    assert read_plan.candidates("What differs across /a.csv and /b.csv? Explain.", [READ], None) == (
        "/a.csv", "/b.csv")
    assert not read_plan.candidates("Read /x.tsv?region=west", [READ], None)


@pytest.mark.parametrize("msg", ["", "1,2", "R1,1", "R1,3", "R1,0", "R1 then R2", "R2;write", "R1,"])
def test_selector_rejects_partial_or_ambiguous_choices(msg):
    assert read_plan.selected(("/a", "/b"), "", {"message": {"content": msg}}) == []


@pytest.mark.parametrize("choice", [
    {"message": {"content": "R1"}, "finish_reason": "length"},
    {"message": {"content": "R1", "refusal": "denied"}},
    {"message": {"content": "R1", "tool_calls": [{"type": "function"}]}},
    {"message": {"content": "R1"}, "finish_reason": "tool_calls"},
    {"message": {"content": [1]}}, {"message": "R1"}, None,
])
def test_selector_requires_one_complete_response(choice):
    assert not read_plan.selected(("/a", "/b"), "", choice)


@pytest.mark.parametrize("selection", ["R1", "R2", "NONE", "R2,2"])
def test_incomplete_explicit_group_is_never_expanded(selection):
    choices = ("/a.csv", "/b.csv")
    assert not read_plan.selected(choices, PROMPT, {"message": {"content": selection}})


def test_complete_group_only_reads_what_the_model_selected():
    choices = ("/a.csv", "/b.csv")
    calls = read_plan.selected(choices, PROMPT, {"message": {"content": "R2,1"}})
    assert [json.loads(c["function"]["arguments"])["path"] for c in calls] == list(reversed(choices))


@pytest.mark.parametrize("busy", [False, True])
def test_read_requires_explicit_selection_by_a_model(monkeypatch, busy):
    calls = []
    seen = []
    def post(url, payload, key, timeout):
        seen.append(url)
        if len(seen) == 1:
            assert not calls
            assert "tools" not in payload
            return {"choices": [{"message": {"content": "R2"}}]}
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
    prompt = "Choose either /a.csv or /b.csv. Write the result to /out.txt."
    result = sa.run_specagent_turn(prompt, [READ, WRITE], execute, cfg,
                                   permissions=sa.ToolPermissions(write_once="/out.txt"))
    assert seen == [cfg.npu_url if busy else cfg.strong_url, cfg.strong_url]
    assert result.selection_model == ("draft" if busy else "strong")
    assert result.prefetched_reads == 0 and result.selected_reads == 1
    assert calls == [("read_file", "/b.csv")]
    assert result.budget_usage == {"tools": 1, "generations": 2, "transports": 3}


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("choice", [
    {"message": {"content": "R1"}},  # valid number but incomplete group
    {"finish_reason": "length", "message": {"content": "R1,2"}},
])
def test_rejected_selection_falls_back_without_a_read(monkeypatch, busy, choice):
    def post(url, payload, key, timeout):
        if "tools" not in payload:
            assert "R1,2" in payload["messages"][0]["content"]
            return {"choices": [choice]}
        assert payload["tools"] == [READ]
        return {"choices": [{"message": {"content": "cannot proceed"}}]}

    monkeypatch.setattr(sa, "_post_json", post)
    cfg = sa.SpecAgentConfig(mode="adaptive", scheduler=Scheduler(lambda _: Pressure(int(busy), 0)),
                             telemetry_url=None)
    result = sa.run_specagent_turn("Read /a.csv and /b.csv.", [READ], pytest.fail, cfg,
                                   permissions=sa.ToolPermissions())
    assert result.final_content == "cannot proceed" and not result.selected_reads
    assert result.strong_gpu_calls == 2 - int(busy)
    assert result.budget_usage == {"tools": 0, "generations": 2, "transports": 3}


@pytest.mark.parametrize("busy", [False, True])
def test_all_model_selected_reads_are_authorized_and_charged(monkeypatch, busy):
    reads, sent = [], []

    def post(url, payload, key, timeout):
        sent.append(url)
        if len(sent) == 1:
            assert not reads and "tools" not in payload
            return {"choices": [{"message": {"content": "R1,2"}}]}
        data = [m["content"] for m in payload["messages"] if m["role"] == "tool"]
        assert data == ["first", "second"]
        return {"choices": [{"message": {"content": "done"}}]}

    def execute(name, args):
        assert len(sent) == 1 and name == "read_file"
        reads.append(args["path"])
        return {"/first.md": "first", "/next.md": "second"}[args["path"]]

    monkeypatch.setattr(sa, "_post_json", post)
    cfg = sa.SpecAgentConfig(mode="adaptive", scheduler=Scheduler(lambda _: Pressure(int(busy), 0)),
                             telemetry_url=None)
    result = sa.run_specagent_turn("Compare /first.md and /next.md. Summarize.", [READ], execute, cfg,
                                   permissions=sa.ToolPermissions())
    assert result.status == "complete" and reads == ["/first.md", "/next.md"]
    assert result.selected_reads == 2 and result.prefetched_reads == 0
    assert result.budget_usage == {"tools": 2, "generations": 2, "transports": 3}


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
