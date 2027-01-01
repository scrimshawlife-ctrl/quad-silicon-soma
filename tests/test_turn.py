"""The Python application layer is testable without binding an HTTP socket."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from quad_soma import turn
from quad_soma.cli import QuadProxyServer
from quad_soma.constraints import constraint_severity
from quad_soma.npu_subconscious import ImmuneScanResult, NpuSubconsciousConfig, verify_response_constraints
from quad_soma.rsi_galaxy import HarnessPolicy

CFG = NpuSubconsciousConfig(enabled=True, hw_probe_url="")
POLICY = HarnessPolicy(enabled=True)


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def test_shared_constraint_examples():
    rows = json.loads((Path(__file__).parent / "fixtures" / "constraints.json").read_text(encoding="utf-8"))
    for row in rows:
        result = verify_response_constraints(CFG, row["prompt"], row["reply"], force_npu=False)
        assert result.checked and result.ok == row["ok"], row
        assert (constraint_severity(row["prompt"], row["reply"]) == 0) == row["ok"], row


def test_best_constraint_candidate_survives_worse_last_retry():
    drafts = iter(["one", "one two", "one two three four five"])
    payload = {"messages": [{"role": "user", "content": "Exactly 3 words."}], "stream": True}
    result, event = turn.run_chat_turn(payload, "model", CFG, POLICY, lambda _: answer(next(drafts)))
    assert result["choices"][0]["message"]["content"] == "one two"
    assert event["self_corrected"]
    assert payload["stream"] and "model" not in payload


def test_repair_has_one_attempt_and_an_explicit_failure():
    calls = []
    body = {"messages": [], "tools": [{"function": {"name": "lookup", "parameters": {"required": ["key"]}}}]}

    def upstream(p):
        calls.append(p)
        return {"choices": [{"message": {"tool_calls": [{"function": {"name": "lookup", "arguments": "{}"}}]}}]}

    with pytest.raises(turn.UpstreamError, match="after one repair"):
        turn.run_chat_turn(body, "model", CFG, POLICY, upstream)
    assert len(calls) == 2
    assert "missing required" in calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize("schema", [
    {"name": "lookup", "parameters": {"required": ["key"]}},
    {"type": "function", "function": {"name": "lookup", "parameters": {"required": ["key"]}}},
    {"function": {"name": "lookup", "parameters": {"required": ["key"]}}},
])
def test_repair_reruns_policy_and_preserves_only_valid_call(schema):
    body = {"messages": [], "tools": [schema]}
    arguments = iter(["{}", '{"key":"ok"}'])

    def upstream(_):
        call = {"function": {"name": "lookup", "arguments": next(arguments)}}
        return {"choices": [{"message": {"tool_calls": [call]}}]}

    result, event = turn.run_chat_turn(body, "m", CFG, POLICY, upstream)
    assert result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"key":"ok"}'
    assert event["guard_actions"][0].startswith("repair:")


def test_parallel_scan_and_decode_overlap_without_latency_threshold(monkeypatch):
    rendezvous = threading.Barrier(2, timeout=3)
    body = {"messages": [{"role": "tool", "name": "read_doc", "content": "ordinary observation"}]}

    def scan(*_):
        rendezvous.wait()
        return ImmuneScanResult(scanned=True)

    def decode(payload):
        rendezvous.wait()
        assert payload["stream"] is False
        return answer("ok")

    monkeypatch.setattr(turn, "scan_tool_outputs_for_injection", scan)
    _, event = turn.run_chat_turn(body, "m", CFG, POLICY, decode)
    assert event["immune_scanned"]


def test_invalid_payload_and_broken_upstream_have_distinct_outcomes():
    with pytest.raises(turn.InvalidTurn):
        turn.run_chat_turn({"messages": 123}, "m", CFG, POLICY, lambda _: {})
    with pytest.raises(turn.UpstreamError):
        turn.run_chat_turn({"messages": []}, "m", CFG, POLICY, lambda _: {})


def test_hardware_poller_stops_on_close(monkeypatch):
    started = threading.Event()

    def fake_probe(*args, **kwargs):
        started.set()
        raise OSError("offline")

    monkeypatch.setattr("quad_soma.cli.urllib.request.urlopen", fake_probe)
    with QuadProxyServer(
        ("127.0.0.1", 0), upstream_url="http://127.0.0.1:1", upstream_model="mock", api_key="",
        npu_cfg=NpuSubconsciousConfig(hw_probe_url="http://127.0.0.1:1"), rsi_policy=POLICY,
    ) as proxy:
        assert started.wait(2)
    assert proxy._poller and not proxy._poller.is_alive()
