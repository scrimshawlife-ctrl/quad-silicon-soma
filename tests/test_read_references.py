"""The strong model must choose each follow-up using observed, scoped data."""
import json

import pytest

from quad_soma import read_plan
from quad_soma import specagent as sa
from quad_soma.budget import Limits
from quad_soma.scheduler import Pressure, Scheduler

READ = {"type": "function", "function": {"name": "read_file", "parameters": {
    "type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}}}
PROMPT = "Read /docs/start.txt and follow its links."
ENTRY = "next=/docs/map.ini"
MAP = 'active="/docs/v2.csv"\nold="/docs/v1.csv"'


def choices(data, *, tool="read_file", source="/docs/start.txt", prompt=PROMPT, seen=()):
    last = {"name": tool, "role": "tool", "content": data}
    cache = {sa._canonical_sig(tool, {"path": source}): data}
    return read_plan.references(prompt, last, cache, seen)


def reply(text, **extra):
    return {"choices": [{"message": {"content": text}, **extra}]}


def config(**kwargs):
    return sa.SpecAgentConfig(mode="adaptive", scheduler=Scheduler(lambda _: Pressure(0, 0)),
                              telemetry_url=None, **kwargs)


def test_references_require_a_unique_cached_source_and_a_named_directory():
    assert choices(MAP) == ("/docs/v2.csv", "/docs/v1.csv")
    assert choices("/docs/manual.pdf", tool="list_dir", source="/docs",
                   prompt="List /docs. Pick a manual.") == ("/docs/manual.pdf",)
    assert not choices(ENTRY, prompt="Read /other/pointer.ini")
    assert not choices(ENTRY, seen={"/docs/map.ini"})
    assert not choices(ENTRY, tool="search_files")
    last = {"name": "read_file", "role": "tool", "content": ENTRY}
    assert not read_plan.references(PROMPT, last, {}, {})
    cache = {sa._canonical_sig("read_file", {"path": p}): ENTRY for p in ("/docs/start.txt", "/a/x.ini")}
    assert not read_plan.references(PROMPT, last, cache, {})
    assert not read_plan.references(PROMPT, {**last, "role": "user"}, cache, {})


@pytest.mark.parametrize("data", [
    "notes: /unrelated/map.ini", "ref=/docs/../secret.csv", "ref=/docs/map.ini?x=1",
    "/docs/map.ini /other/map.ini", "/docs/sub/map.ini", "https://example.test/docs/map.ini",
    "ref=/docs/v1.csv\n" * 2, "x" * 4096 + "\n" + ENTRY,
    "\n".join(f"/docs/{n}.md" for n in range(5)),
])
def test_nonlocal_or_ambiguous_data_never_gives_a_shortcut(data):
    assert not choices(data)


@pytest.mark.parametrize("proposal", [
    {"message": {"content": "READ /docs/v1.csv"}}, {"message": {"content": "READ unknown.csv"}},
    {"message": {"content": "READ v1.csv\nREAD v2.csv"}}, {"message": {"content": "READ ../v1.csv"}},
    {"message": {"content": "READ v1.csv", "refusal": "no"}},
    {"message": {"content": "READ v1.csv", "tool_calls": [{"type": "function"}]}},
    {"message": {"content": "READ v1.csv", "function_call": {"name": "read_file"}}},
    {"message": {"content": "READ v1.csv"}, "finish_reason": "length"},
    {"message": {"content": "NONE"}}, None,
])
def test_no_extra_actions_or_path_repair_in_reference_selection(proposal):
    assert not read_plan.reference_call(choices(MAP), proposal, 1)


@pytest.mark.parametrize("prefetch", [False, True])
def test_strong_model_selects_each_observed_hop_in_a_separate_call(monkeypatch, prefetch):
    paths, posts = [], []
    data = {"/docs/start.txt": ENTRY, "/docs/map.ini": MAP, "/docs/v2.csv": "violet"}

    def post(url, payload, *_):
        posts.append(payload)
        observations = [m["content"] for m in payload["messages"] if m["role"] == "tool"]
        assert observations == [data[p] for p in paths]
        if not observations:
            return reply("R1")
        if len(paths) < 3:
            assert "tools" not in payload and payload["messages"][-1]["role"] == "user"
            assert all("v2.csv" not in m["content"] for m in payload["messages"]
                       if m["role"] in ("user", "system"))
            return reply("READ map.ini" if len(paths) == 1 else "READ v2.csv")
        assert payload["tools"] == [READ]
        return reply("violet")

    def execute(name, args):
        assert name == "read_file" and len(posts) == len(paths) + int(not prefetch)
        paths.append(args["path"])
        return data[paths[-1]]

    monkeypatch.setattr(sa, "_post_json", post)
    cfg = config(allow_prefetch=(lambda p: p == "/docs/start.txt") if prefetch else None)
    result = sa.run_specagent_turn(PROMPT, [READ], execute, cfg, permissions=sa.ToolPermissions())
    assert result.final_content == "violet" and paths == list(data)
    assert result.reference_plans == result.reference_reads == 2
    assert result.prefetched_reads == int(prefetch)
    assert result.budget_usage == {"tools": 3, "generations": len(posts), "transports": len(posts) + 1}


def test_inconclusive_selection_falls_back_once_with_no_extra_read(monkeypatch):
    posts = []
    reads = []

    def post(url, payload, *_):
        posts.append(payload)
        if len(posts) == 1:
            return reply("R1")
        if len(posts) == 2:
            return reply("READ nowhere.txt")
        assert payload["tools"] == [READ]
        return reply("Need more information")

    monkeypatch.setattr(sa, "_post_json", post)
    result = sa.run_specagent_turn(PROMPT, [READ], lambda n, a: reads.append(a) or ENTRY,
                                   config(), permissions=sa.ToolPermissions())
    assert result.reference_plans == 1 and result.reference_reads == 0
    assert reads == [{"path": "/docs/start.txt"}] and result.strong_gpu_calls == 3


@pytest.mark.parametrize("limits", [Limits(generations=2), Limits(transports=3)])
def test_no_reference_plan_with_only_the_final_generation_left(monkeypatch, limits):
    def post(url, payload, *_):
        return reply("R1" if "tools" not in payload else "finished")

    monkeypatch.setattr(sa, "_post_json", post)
    result = sa.run_specagent_turn(PROMPT, [READ], lambda n, a: ENTRY, config(limits=limits),
                                   permissions=sa.ToolPermissions())
    assert result.final_content == "finished" and result.reference_plans == 0


def test_model_choice_cannot_expand_resource_authorization(monkeypatch):
    responses = iter([reply("R1"), reply("READ map.ini")])
    monkeypatch.setattr(sa, "_post_json", lambda *a: next(responses))

    def execute(name, args):
        if args["path"] == "/docs/start.txt":
            return ENTRY
        raise PermissionError("restricted file")

    with pytest.raises(PermissionError, match="restricted file"):
        sa.run_specagent_turn(PROMPT, [READ], execute, config(), permissions=sa.ToolPermissions())


@pytest.mark.parametrize("mode,grant,system,probe", [
    ("strong-only", sa.ToolPermissions(), "", True),
    ("adaptive", None, "", True),
    ("adaptive", sa.ToolPermissions(), "Use ordinary tools only.", True),
    ("adaptive", sa.ToolPermissions(), "", False),
    ("adaptive", sa.ToolPermissions(write_once="/out.txt"), "", True),
])
def test_no_short_followup_outside_scoped_read_only_adaptive(monkeypatch, mode, grant, system, probe):
    cfg = sa.SpecAgentConfig(mode=mode, scheduler=Scheduler((lambda _: Pressure(0, 0)) if probe else None),
                             telemetry_url=None)
    posts = []

    def post(url, payload, *_):
        posts.append(payload)
        if len(posts) == 1:
            if "tools" not in payload:
                return reply("R1")
            action = {"id": "read", "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": "/docs/start.txt"})}}
            return {"choices": [{"message": {"tool_calls": [action]}}]}
        assert payload["tools"] == [READ]
        return reply("finished")

    monkeypatch.setattr(sa, "_post_json", post)
    result = sa.run_specagent_turn(PROMPT, [READ], lambda n, a: ENTRY, cfg, system_prompt=system,
                                   permissions=grant)
    assert result.final_content == "finished" and result.reference_plans == 0
