"""Deterministic transition tests. No model server, worker thread or wall-clock guesses."""
from __future__ import annotations

import json

import pytest

from quad_soma import specagent as sa
from quad_soma.budget import Limits
from quad_soma.scheduler import Pressure, Scheduler

READ = {"type": "function", "function": {
    "name": "read_file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
}}
PROMPT = "Read /new/a.txt and /new/b.txt. Write a summary to /new/out."



def call(name="read_file", path="/note"):
    return {"id": name, "function": {"name": name, "arguments": json.dumps({"path": path})}}


def simulator(monkeypatch, drafts, strong, execute, *, prompt="inspect", tools=None, **options):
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
    if tools is None:
        tools = [READ, {"name": "list_dir"}, {"name": "write_file"}]
    result = sa.run_specagent_turn(prompt, tools, execute, cfg)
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

    result, requests, record = simulator(monkeypatch, drafts, ["ok"], execute, npu_obs_preview_chars=6000)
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


def test_large_read_stops_draft_with_whole_observation(monkeypatch):
    raw = "x" * 21000 + "the middle matters" + "y" * 21000
    invoked = []

    def execute(name, args):
        invoked.append(name)
        return raw if name == "read_file" else "Directory not found"

    result, requests, _ = simulator(
        monkeypatch, [[call("list_dir", "/missing"), call()]], ["answer"], execute,
    )
    assert invoked == ["list_dir", "read_file"]
    assert result.draft_stop == sa.DraftStop.FULL_READ
    assert result.draft_requests == result.strong_gpu_calls == result.accepted_draft_steps == 1
    assert result.budget_usage["tools"] == 2
    messages = requests[-1][1]["messages"]
    assert [m["content"] for m in messages if m["role"] == "tool"] == [raw]
    assert len(requests) == 2


@pytest.mark.parametrize("pressure", [Pressure(0, 0), Pressure(1, 2)])
def test_prefetch_is_budgeted_and_writes_stay_strong(monkeypatch, pressure):
    invoked = []

    def execute(name, args):
        invoked.append((name, args["path"]))
        return "Read /other.log and /secret.log." if name == "read_file" else "done"

    result, requests, record = simulator(
        monkeypatch, [], [[call(path="/new/a.txt"), call("write_file", "/new/out")],
                          [call(path="/new/a.txt")], "ok"], execute,
        prompt=PROMPT, tools=[READ, {"name": "write_file"}], mode="adaptive",
        scheduler=Scheduler(lambda _: pressure), allow_prefetch=lambda p: p.startswith("/new/"),
    )
    assert result.schedule.reason == "explicit_reads"
    assert result.draft_requests == 0
    assert result.prefetched_reads == record["prefetched_reads"] == 2
    assert invoked == [("read_file", "/new/a.txt"), ("read_file", "/new/b.txt"),
                       ("write_file", "/new/out"), ("read_file", "/new/a.txt")]
    assert result.budget_usage == {"tools": 4, "generations": 3, "transports": 4}
    assert [e["phase"] for e in result.executed_tools] == ["prefetch", "prefetch", "strong", "strong"]
    messages = requests[0][1]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": PROMPT}
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["read_0", "read_1"]


@pytest.mark.parametrize("options", [
    {"mode": "strong-only"},
    {"mode": "shadow"},
    {"allow_prefetch": None},
    {"allow_prefetch": lambda path: path.endswith("a.txt")},
    {"scheduler": Scheduler()},
    {"limits": Limits(tools=2)},
    {"limits": Limits(generations=1)},
    {"limits": Limits(timeout_s=2)},
    {"prompt": "Read /new/a.txt and /new/b.txt only if the first mentions it."},
    {"prompt": "Read /new/a, /new/b, /new/c, /new/d and /new/e."},
    {"prompt": "Start at /new/a.txt and write a file."},
    {"tools": [{"name": "other"}]},
    {"tools": [READ, READ]},
    {"tools": [{"name": "read_file", "parameters": {"required": ["file_id"]}}]},
    {"read_only_tools": frozenset()},
])
def test_prefetch_requires_explicit_permission_and_capacity(monkeypatch, options):
    defaults = dict(prompt=PROMPT, tools=[READ], mode="adaptive", allow_prefetch=lambda _: True,
                    scheduler=Scheduler(lambda _: Pressure(0, 0)))
    result, requests, _ = simulator(
        monkeypatch, [], ["ok"], lambda *_: pytest.fail("unexpected tool"), **(defaults | options),
    )
    assert result.prefetched_reads == 0 and len(requests) == 1
    if options.get("mode") == "shadow":
        assert result.schedule.reason == "shadow/explicit_reads"


def test_failed_prefetch_is_repairable_and_charged(monkeypatch):
    answers = iter(["File not found", "now present"])
    result, requests, _ = simulator(
        monkeypatch, [], [[call(path="/new/a.txt")], "ok"], lambda *_: next(answers),
        prompt=PROMPT, tools=[READ], mode="adaptive", scheduler=Scheduler(lambda _: Pressure(1, 0)),
        allow_prefetch=lambda _: True,
    )
    assert result.budget_usage["tools"] == 2 and result.prefetched_reads == 0
    assert result.repairs == 1
    assert len(requests[0][1]["messages"]) == 1
    assert requests[1][1]["messages"][-1]["content"] == "now present"


@pytest.mark.parametrize("mode", ["strong-only", "specagent", "adaptive"])
def test_verify_numeric_pair_only_after_all_reads(monkeypatch, mode):
    files = {"/old.csv": "sku,count\nx,5\ny,3", "/new.csv": "sku,count\ny,8\nx,6"}
    ask = ("Read /old.csv and /new.csv. Which sku has the largest net gain from old to new? "
           "Reply with <sku>:<delta>.")
    reads = [call(path=p) for p in files]
    result, requests, record = simulator(
        monkeypatch, [reads, ""] if mode == "specagent" else [],
        [reads, "x:1"] if mode == "strong-only" else ["x:1"], lambda _, args: files[args["path"]],
        mode=mode, prompt=ask, tools=[READ], scheduler=Scheduler(lambda _: Pressure(0, 0)),
        allow_prefetch=lambda _: True,
    )
    assert result.final_content == "y:5" and result.delta_verified and record["delta_verified"]
    assert result.budget_usage["tools"] == 2 and result.strong_gpu_calls >= 1
    assert "tools" not in requests[-1][1]
    assert all("tools" in payload for _, payload in requests[:-1])
    assert any(t["phase"] == "ranked_change" and t["corrected"] for t in result.trace)


def test_verification_cannot_trigger_a_late_action(monkeypatch):
    files = {"/old.csv": "sku,count\nx,5\ny,3", "/new.csv": "sku,count\ny,8\nx,6"}
    seen = []

    def execute(name, args):
        seen.append(name)
        return files[args["path"]]

    with pytest.raises(RuntimeError, match="unexpected tool call"):
        simulator(monkeypatch, [], [[call("write_file")]], execute,
                  prompt=("Read /old.csv and /new.csv. Which sku has the largest net gain from old to new? "
                          "Reply with <sku>:<delta>."), tools=[READ], mode="adaptive",
                  scheduler=Scheduler(lambda _: Pressure(0, 0)), allow_prefetch=lambda _: True)
    assert seen == ["read_file", "read_file"]


@pytest.mark.parametrize("prompt", [
    "Read /open/index.txt and report the title.",
    "Start at /open/index.txt and follow its references.",
])
def test_adaptive_prefetch_only_the_named_root(monkeypatch, prompt):
    paths = []
    def execute(name, args):
        paths.append(args["path"])
        return "next=/private.txt"

    result, requests, _ = simulator(
        monkeypatch, [], ["ok"], execute, prompt=prompt, mode="adaptive", tools=[READ],
        allow_prefetch=lambda _: True, scheduler=Scheduler(lambda _: Pressure(1, 3)),
    )
    assert paths == ["/open/index.txt"]
    assert result.prefetched_reads == result.strong_gpu_calls == 1
    assert not result.draft_requests
    assert requests[0][1]["messages"][-1]["content"] == "next=/private.txt"


@pytest.mark.parametrize("cache", [None, True, False])
def test_cache_measurement_respects_explicit_settings_and_caller_instructions(monkeypatch, cache):
    def post(url, payload, *_):
        if cache is None:
            assert "cache_prompt" not in payload
        else:
            assert payload["cache_prompt"] is cache
        system = [m["content"] for m in payload["messages"] if m["role"] == "system"]
        assert system == ["Give a detailed description."]
        return {"choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens_details": {"cached_tokens": 8 if cache else 0}}}

    monkeypatch.setattr(sa, "_post_json", post)
    result = sa.run_specagent_turn(
        "Read /a.", [READ], lambda *_: "sample", sa.SpecAgentConfig(
            mode="adaptive", allow_prefetch=lambda _: True, scheduler=Scheduler(lambda _: Pressure(0, 0)),
            cache_prompt=cache, telemetry_url=None,
        ), system_prompt="Give a detailed description.")
    assert result.strong_cached_tokens == [8 if cache else 0]


def test_cache_telemetry_distinguishes_missing_from_cold(monkeypatch):
    result, requests, _ = simulator(
        monkeypatch, [], ["done"], None, mode="adaptive", tools=[READ], prompt="Read /a.",
        scheduler=Scheduler(lambda _: Pressure(0, 0)),
    )
    assert result.strong_cached_tokens == [None]
    assert requests[0][1]["messages"] == [{"role": "user", "content": "Read /a."}]
