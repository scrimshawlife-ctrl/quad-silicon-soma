"""Policy, trajectory and accounting contracts. No hardware required."""
from __future__ import annotations

import json
import time

import pytest

from quad_soma import specagent as sa
from quad_soma.budget import BudgetExceeded, Limits, TurnBudget
from quad_soma.scheduler import Pressure, Scheduler, from_metrics
from quad_soma.turn import InvalidTurn, request_budget


@pytest.mark.parametrize("pressure, rounds, reason", [
    (Pressure(0, 0), 0, "spare_capacity"),
    (Pressure(1, 0, 2), 0, "spare_capacity"),
    (Pressure(1, 0), 1, "saturated"),
    (Pressure(1, 1), 3, "queued"),
    (Pressure(2, 4, 2), 5, "queued"),
    (None, 0, "unknown_load"),
])
def test_queue_policy(pressure, rounds, reason):
    scheduler = Scheduler(lambda timeout: pressure)
    with scheduler.admission("adaptive", TurnBudget(Limits()), 5, 3, True) as plan:
        assert (plan.rounds, plan.reason) == (rounds, reason)


def test_probe_failure_and_shadow_decision_do_not_execute_drafts():
    def disconnected(timeout):
        assert 0 < timeout <= .5
        raise TimeoutError()
    for probe in (None, disconnected):
        with Scheduler(probe).admission("adaptive", TurnBudget(Limits()), 5, 3, True) as plan:
            assert not plan.rounds and plan.reason == "unknown_load"
    scheduler = Scheduler(lambda _: Pressure(1, 5))
    with scheduler.admission("shadow", TurnBudget(Limits()), 3, 2, True) as plan:
        assert plan.rounds == 0 and plan.suggested_rounds == 3


def test_probe_gauges():
    text = "# HELP llama\nllamacpp:requests_processing 1.0\nllamacpp:requests_deferred 2\n"
    assert from_metrics(text, 3) == Pressure(1, 2, 3)
    for bad in ("", text * 2, text.replace("1.0", "nan"), text.replace("1.0", "-1")):
        with pytest.raises(ValueError):
            from_metrics(bad, 1)


def test_drafter_never_queues_and_releases_on_error():
    controller = Scheduler(lambda _: Pressure(1, 2))
    def admit():
        return controller.admission("adaptive", TurnBudget(Limits()), 5, 4, True)
    with pytest.raises(OSError):
        with admit() as first:
            assert first.rounds == 3
            with admit() as second:
                assert not second.rounds and second.reason == "drafter_busy"
            raise OSError()
    with admit() as later:
        assert later.rounds == 3


def test_reserve_and_cap_prevent_wasted_probes():
    seen = []
    controller = Scheduler(lambda t: seen.append(t))
    for limits, reads in [(Limits(1), True), (Limits(generations=1), True),
                          (Limits(transports=1), True), (Limits(), False)]:
        with controller.admission("adaptive", TurnBudget(limits), 5, 2, reads) as plan:
            assert plan.rounds == 0
    assert not seen


def tool(path="a"):
    return {"function": {"name": "read_file", "arguments": json.dumps({"path": path})}}


def choice(text="", calls=None):
    return {"choices": [{"message": {"content": text, "tool_calls": calls}}]}


def test_draft_timeout_preserves_strong_time(monkeypatch):
    now = [3.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    cfg = sa.SpecAgentConfig(limits=Limits(8, 2), strong_reserve_s=3, telemetry_url=None)
    def post(url, payload, key, timeout):
        if url == cfg.npu_url:
            assert timeout == 5
            now[0] += 5
            return choice(calls=[tool()])
        assert timeout == 3
        return choice("ok")
    monkeypatch.setattr(sa, "_post_json", post)
    r = sa.run_specagent_turn("read", [], pytest.fail, cfg)
    assert r.status == "complete" and r.final_content == "ok"
    assert r.draft_requests == 1 and r.draft_stop == "budget_exhausted"


def test_no_tools_after_deadline(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    def post(*args):
        now[0] += 4
        return choice(calls=[tool()])
    monkeypatch.setattr(sa, "_post_json", post)
    r = sa.run_specagent_turn("inspect", [], pytest.fail, sa.SpecAgentConfig(
        mode="strong-only", limits=Limits(3), telemetry_url=None))
    assert r.exhausted_by == "deadline" and r.status == "budget_exhausted"


def test_charges_inner_repairs_across_strong_rounds(monkeypatch):
    received = []
    def post(url, payload, key, timeout):
        received.append(payload["soma_budget"])
        return {**choice(calls=[tool("/a")]), "soma_budget": {"generations": 2, "transports": 3}}
    monkeypatch.setattr(sa, "_post_json", post)
    cfg = sa.SpecAgentConfig(mode="strong-only", limits=Limits(60, 4, 7), proxy_budget=True, telemetry_url=None)
    res = sa.run_specagent_turn("inspect", [{"name": "read_file"}], lambda *_: "data", cfg)
    assert len(received) == 2
    assert [(p["generations"], p["transports"]) for p in received] == [(4, 7), (2, 4)]
    assert res.exhausted_by == "generations" and res.budget_usage == {"generations": 4, "transports": 6, "tools": 1}


def test_normalization_and_multiple_calls_use_the_same_tool_allowance(monkeypatch):
    calls = []
    def execute(name, args):
        calls.append(args["path"])
        return "File not found" if args["path"] == "a" else "ok"
    monkeypatch.setattr(sa, "_post_json", lambda *_: choice(calls=[tool(), tool("b")]))
    cfg = sa.SpecAgentConfig(mode="strong-only", limits=Limits(tools=2), telemetry_url=None)
    res = sa.run_specagent_turn("inspect", [{"name": "read_file"}], execute, cfg)
    assert calls == ["a", "/a"] and res.exhausted_by == "tools"


def test_budget_metadata_must_be_valid_and_cannot_increase_limits():
    for bad in (None, True, {"generations": 0}, {"transports": -1}, {"timeout_ms": 1.5},
                {"typo": 1}, {"generations": True}, {"timeout_ms": 1 << 33}):
        with pytest.raises(InvalidTurn):
            request_budget({"soma_budget": bad})
    assert request_budget({"soma_budget": {"generations": 9000}}).limits.generations == 8
    for report in (None, {}, {"transports": 1, "generations": 22}):
        budget = TurnBudget(Limits())
        budget.admit()
        with pytest.raises(BudgetExceeded):
            budget.reconcile(report)


def test_reference_proxy_charges_repairs_and_strips_envelope():
    from quad_soma.npu_subconscious import NpuSubconsciousConfig
    from quad_soma.rsi_galaxy import HarnessPolicy
    from quad_soma.turn import run_chat_turn
    seen = []
    body = {"messages": [], "tools": [{"name": "read_file", "parameters": {"required": ["missing"]}}],
            "soma_budget": {"generations": 1}}
    def post(payload):
        assert "soma_budget" not in payload
        seen.append(1)
        return choice(calls=[tool()]) if len(seen) == 1 else choice("ok")
    def call():
        return run_chat_turn(body, "model", NpuSubconsciousConfig(), HarnessPolicy(), post)
    with pytest.raises(BudgetExceeded, match="generations"):
        call()
    assert len(seen) == 1
    seen.clear()
    body["soma_budget"]["generations"] = 2
    response, _ = call()
    assert response["soma_budget"]["generations"] == 2
    assert response["soma_budget"]["transports"] == 2


def test_saturated_turn_hands_off_exactly_once_and_debits_probe(monkeypatch):
    cfg = sa.SpecAgentConfig(
        mode="adaptive", proxy_budget=True, scheduler=Scheduler(lambda _: Pressure(1, 0)),
        limits=Limits(12, 4, 6), telemetry_url=None,
    )
    seen = []
    def post(url, payload, key, timeout):
        seen.append(url)
        if url == cfg.npu_url:
            assert "soma_budget" not in payload
            return choice(calls=[tool("/a")])
        assert payload["soma_budget"]["transports"] == 4
        assert payload["soma_budget"]["generations"] == 3
        assert payload["messages"][-1]["content"] == "grounded"
        return {**choice("answer"), "soma_budget": {"transports": 2, "generations": 1}}
    monkeypatch.setattr(sa, "_post_json", post)
    out = sa.run_specagent_turn("read", [{"name": "read_file"}], lambda *_: "grounded", cfg)
    assert out.schedule.reason == "saturated"
    assert seen == [cfg.npu_url, cfg.strong_url]
    assert out.budget_usage == {"transports": 4, "generations": 2, "tools": 1}
    assert out.final_content == "answer"


def test_reference_proxy_blocks_a_second_transport(monkeypatch):
    from quad_soma import turn
    from quad_soma.npu_subconscious import ImmuneScanResult, NpuSubconsciousConfig
    from quad_soma.rsi_galaxy import HarnessPolicy

    def scan(cfg, *_):
        assert cfg.wire_timeout() <= cfg.timeout_s
        return ImmuneScanResult(scanned=True)
    monkeypatch.setattr(turn, "scan_tool_outputs_for_injection", scan)
    body = {"messages": [{"role": "tool", "content": "sample"}], "soma_budget": {"transports": 1}}
    with pytest.raises(BudgetExceeded, match="transports"):
        turn.run_chat_turn(body, "m", NpuSubconsciousConfig(enabled=True, parallel_immune=False),
                           HarnessPolicy(), pytest.fail)


def test_draft_error_spends_attempt_and_preserves_one_strong_generation(monkeypatch):
    cfg = sa.SpecAgentConfig(limits=Limits(20, 2, 2), telemetry_url=None)
    def post(url, *_):
        if url == cfg.npu_url:
            raise TimeoutError()
        return choice("answered")
    monkeypatch.setattr(sa, "_post_json", post)
    result = sa.run_specagent_turn("read", [], pytest.fail, cfg)
    assert result.status == "complete" and result.draft_stop == "error"
    assert result.budget_usage == {"transports": 2, "generations": 2, "tools": 0}


def test_budgeted_proxy_errors_remain_distinct_from_model_failures(monkeypatch):
    import io
    import urllib.error
    def unavailable(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 503, "unavailable", {},
                                     io.BytesIO(b'{"error":{"type":"turn_budget","limit":"transports"}}'))
    monkeypatch.setattr(sa._OPENER, "open", unavailable)
    cfg = sa.SpecAgentConfig(mode="strong-only", proxy_budget=True, telemetry_url=None)
    out = sa.run_specagent_turn("go", [], pytest.fail, cfg)
    assert out.status == "budget_exhausted" and out.exhausted_by == "transports"


def test_fixed_wait_preserves_reserve_and_shares_admission_with_adaptive():
    scheduler = Scheduler(lambda _: Pressure(1, 2))
    with pytest.raises(OSError):
        with scheduler.admission("specagent", TurnBudget(Limits()), 5, 3, True) as fixed:
            assert fixed.rounds == 5
            with scheduler.admission("adaptive", TurnBudget(Limits()), 5, 3, True) as fallback:
                assert fallback.reason == "drafter_busy" and not fallback.rounds
            with scheduler.admission("specagent", TurnBudget(Limits(2)), 5, 3, True) as expired:
                assert expired.reason == "drafter_timeout" and not expired.rounds
            raise OSError()
    with scheduler.admission("adaptive", TurnBudget(Limits()), 5, 3, True) as after:
        assert after.rounds == 3

def test_transient_admission_failure_uses_fresh_sample_and_charges_both_gets():
    attempts = []
    def probe(timeout):
        attempts.append(timeout)
        if len(attempts) == 1:
            raise TimeoutError("private backend address")
        return Pressure(1, 3)

    budget = TurnBudget(Limits(transports=5))
    with Scheduler(probe).admission("adaptive", budget, 5, 4, True) as plan:
        assert attempts == [.25, .5]
        assert plan.reason == "queued" and plan.pressure == Pressure(1, 3)
        assert plan.rounds == 2 and budget.transports == 2 and budget.generations == 0
        assert plan.probe_attempts == 2 and plan.probe_errors == ("timeout",)
        assert "private" not in repr(plan)


@pytest.mark.parametrize("transports,err,reason,count", [
    (2, TimeoutError(), "timeout", 1), (4, ConnectionResetError(), "connection", 2),
    (4, ValueError(), "invalid_metrics", 1), (4, OSError(), "unavailable", 1),
])
def test_unavailable_probe_does_not_spend_strong_reserve_or_authorize_reads(transports, err, reason, count):
    def probe(_):
        raise err

    budget = TurnBudget(Limits(transports=transports))
    with Scheduler(probe).admission("adaptive", budget, 3, 2, True, prefetch=True) as plan:
        assert plan.reason == "unknown_load" and not plan.rounds and plan.pressure is None
        assert budget.transports == plan.probe_attempts == count
        assert plan.probe_errors == (reason,) * count
        budget.admit()


def test_retry_preserves_time_reserve(monkeypatch):
    now = [0.]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    attempts = []
    def slow(timeout):
        attempts.append(timeout)
        now[0] += timeout
        raise TimeoutError()

    budget = TurnBudget(Limits(5.125))
    with Scheduler(slow).admission("adaptive", budget, 3, 5, True) as plan:
        assert plan.reason == "unknown_load" and attempts == [.125]
        assert plan.probe_attempts == 1 and budget.remaining == 5


@pytest.mark.parametrize("status,attempt_count", [(503, 2), (401, 1), (429, 1)])
def test_http_probe_retry_is_limited_to_transient_statuses(status, attempt_count):
    import io
    import urllib.error
    def probe(_):
        raise urllib.error.HTTPError("http://localhost", status, "error", {}, io.BytesIO(b"secret"))

    with Scheduler(probe).admission("adaptive", TurnBudget(Limits()), 1, 0, True) as plan:
        assert plan.probe_attempts == attempt_count
        assert plan.probe_errors == (f"http_{status}",) * attempt_count
        assert plan.reason == "unknown_load" and "secret" not in repr(plan)
