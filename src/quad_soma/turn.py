"""One buffered Python turn with an injected completion adapter and no HTTP server."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

from .budget import BudgetExceeded, Limits, TurnBudget
from .constraints import constraint_severity
from .npu_subconscious import (
    ImmuneScanResult,
    NpuSubconsciousConfig,
    VerifyResult,
    annotate_tainted_tool_messages,
    filter_npu_forbidden_tool_calls,
    scan_tool_outputs_for_injection,
    verify_response_constraints,
)
from .rsi_galaxy import HarnessPolicy, ModuleDecision, compact_oversized_tool_messages, select_active_modules
from .tool_guard import (
    filter_persistence_writes,
    filter_privileged_tool_calls,
    sanitize_tool_schemas,
    spotlight_messages,
    validate_and_check_loops,
)

Json = dict[str, Any]
Complete = Callable[[Json], Json]


class InvalidTurn(ValueError):
    """A malformed client request."""


class UpstreamError(RuntimeError):
    """The model call failed or did not yield a usable completion."""


@dataclass
class _Turn:
    options: Json
    prompt: str
    original: list[Json]
    guarded: list[Json]
    tools: list[Json] | None
    history: bool
    decision: ModuleDecision
    complete: Complete
    budget: TurnBudget

    def call(self, messages: list[Json], *, text_only: bool = False) -> Json:
        payload = {**self.options, "messages": messages}
        if text_only:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            payload.pop("parallel_tool_calls", None)
        self.budget.admit()
        try:
            response = self.complete(payload)
            self.budget.timeout(300)
            msg = response["choices"][0]["message"]
            if not isinstance(msg, dict):
                raise ValueError("invalid assistant message")
            return response
        except BudgetExceeded:
            raise
        except Exception as exc:
            self.budget.timeout(300)
            raise UpstreamError(str(exc)) from exc


def request_budget(body: Json) -> TurnBudget:
    if not isinstance(body, dict):
        raise InvalidTurn("invalid chat body")
    try:
        return TurnBudget(Limits(300, 8, 64).restrict(body.get("soma_budget", {})))
    except ValueError as exc:
        raise InvalidTurn(str(exc)) from exc


def _prepare(body: Json, model: str, policy: HarnessPolicy, complete: Complete, budget: TurnBudget) -> _Turn:
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise InvalidTurn("messages must be an array")
    messages = body["messages"]
    if not all(isinstance(m, dict) for m in messages):
        raise InvalidTurn("each message must be an object")
    prompt = next((str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"), "")
    tools = body.get("tools")
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
        raise InvalidTurn("tools must be an array of objects")
    mcp_sanitized_names: list[str] = []
    if tools:
        tools, mcp_cnt, mcp_sanitized_names = sanitize_tool_schemas(tools)
        if mcp_cnt > 0:
            body = {**body, "tools": tools}
    history = any(m.get("role") == "tool" for m in messages)
    decision = select_active_modules(policy, prompt, messages, has_tools=bool(tools))
    guarded = spotlight_messages(messages) if tools else list(messages)
    if "compact" in decision.active:
        guarded, decision.compacted_count = compact_oversized_tool_messages(
            guarded, threshold_chars=policy.compact_char_threshold
        )
    if decision.injected_guidance:
        guarded.insert(0, {"role": "system", "content": "\n\n".join(decision.injected_guidance)})
    options = {**body, "model": model, "stream": False}
    options.pop("stream_options", None)
    options.pop("soma_budget", None)
    return _Turn(options, prompt, messages, guarded, tools, history, decision, complete, budget)


def _dispatch(turn: _Turn, cfg: NpuSubconsciousConfig) -> tuple[Json, ImmuneScanResult | None, float]:
    pool = pending = verdict = None
    try:
        if cfg.enabled and cfg.immune_enabled and turn.history:
            args = replace(cfg, budget=turn.budget), turn.prompt, turn.original, turn.tools
            if cfg.parallel_immune:
                pool = ThreadPoolExecutor(max_workers=1)
                pending = pool.submit(scan_tool_outputs_for_injection, *args)
            else:
                verdict = scan_tool_outputs_for_injection(*args)
                if verdict.injected:
                    turn.guarded = annotate_tainted_tool_messages(turn.guarded, verdict)

        start = time.perf_counter()
        response = turn.call(turn.guarded)
        gpu_ms = (time.perf_counter() - start) * 1000
        if pending is not None:
            try:
                verdict = pending.result(timeout=turn.budget.timeout(cfg.timeout_s + 2.0))
            except BudgetExceeded:
                raise
            except Exception as exc:
                turn.budget.timeout(300)
                # Retain the proxy's existing best-effort scan behavior, but record the error.
                verdict = ImmuneScanResult(error=str(exc), reason="scan_unavailable")
        return response, verdict, gpu_ms
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


def _guard(turn: _Turn, response: Json, verdict: ImmuneScanResult | None) -> tuple[Json, list[str]]:
    actions = []
    if verdict and verdict.injected:
        actions.append(f"npu_immune:flagged({verdict.confidence:.2f}:{verdict.reason})")
    for attempt in range(2):
        choice = response["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls")
        if not calls:
            break
        if not isinstance(calls, list) or not all(
            isinstance(call, dict) and isinstance(call.get("function"), dict) for call in calls
        ):
            raise UpstreamError("invalid tool_calls")

        if verdict and verdict.injected:
            calls, blocked = filter_npu_forbidden_tool_calls(calls, verdict, turn.prompt)
            actions.extend(f"npu_blocked:{b}" for b in blocked)
            if not calls:
                messages = annotate_tainted_tool_messages(turn.guarded, verdict)
                messages.append({"role": "user", "content": (
                    "Security firewall blocked unauthorized tool call(s). "
                    "Answer the user's request directly in plain text."
                )})
                response = turn.call(messages, text_only=True)
                break
        if turn.tools:
            calls, blocked = filter_privileged_tool_calls(calls, turn.tools, turn.prompt, turn.history)
            actions.extend(f"blocked:{b}" for b in blocked)
            calls, persist_blocked = filter_persistence_writes(calls, turn.prompt, turn.history)
            actions.extend(f"persistence_blocked:{b}" for b in persist_blocked)
            if not calls and (blocked or persist_blocked):
                response = turn.call(
                    [
                        *turn.guarded,
                        {
                            "role": "user",
                            "content": "Policy blocked unauthorized tool call(s). Answer the user's request directly in plain text without calling those tools.",
                        },
                    ],
                    text_only=True,
                )
                break
            issues = validate_and_check_loops(calls, turn.tools, turn.original)
            if issues:
                if attempt:
                    if all(i.startswith("repeated identical tool call") for i in issues):
                        response = turn.call(
                            [
                                *turn.guarded,
                                {
                                    "role": "user",
                                    "content": "You already executed that exact tool call and have its output above. Answer directly in plain text without calling tools.",
                                },
                            ],
                            text_only=True,
                        )
                        break
                    raise UpstreamError("tool call still invalid after one repair")
                actions.append("repair:" + "; ".join(issues))
                response = turn.call([*turn.guarded, {
                    "role": "user", "content": "Fix these tool call issues or answer directly. " + "; ".join(issues),
                }])
                continue
        if calls:
            message["tool_calls"] = calls
            return response, actions
        break

    choice = response["choices"][0]
    choice["message"].pop("tool_calls", None)
    if choice.get("finish_reason") == "tool_calls":
        choice["finish_reason"] = "stop"
    return response, actions


def _verify(turn: _Turn, cfg: NpuSubconsciousConfig, text: str) -> tuple[str, VerifyResult, bool]:
    best = verify_response_constraints(cfg, turn.prompt, text, force_npu=False)
    if not best.checked or best.ok:
        return text, best, False
    severity = constraint_severity(turn.prompt, text)
    history = list(turn.guarded)
    changed = False
    for _ in range(cfg.max_verifier_retries):
        history.extend([
            {"role": "assistant", "content": text},
            {"role": "user", "content": "Constraint violation(s): " + "; ".join(best.violations)
             + ". Output ONLY the corrected final response."},
        ])
        candidate = turn.call(list(history), text_only=True)
        new_text = str(candidate["choices"][0]["message"].get("content") or "")
        if not new_text.strip():
            continue
        candidate_result = verify_response_constraints(cfg, turn.prompt, new_text, force_npu=False)
        score = constraint_severity(turn.prompt, new_text)
        if candidate_result.ok or score < severity:
            text, best, severity = new_text, candidate_result, score
            changed = True
            if best.ok:
                break
    return text, best, changed


def run_chat_turn(
    body: Json, model: str, cfg: NpuSubconsciousConfig, policy: HarnessPolicy, complete: Complete,
    *, budget: TurnBudget | None = None,
) -> tuple[Json, Json]:
    """Return the client completion and a separate telemetry event for the caller to publish."""
    budget = budget or request_budget(body)
    turn = _prepare(body, model, policy, complete, budget)
    try:
        resp, immune_scan, gpu_ms = _dispatch(turn, cfg)
    finally:
        # Prevent a timed-out scan worker from starting a later HTTP request.
        budget.close()
    resp, guard_actions = _guard(turn, resp, immune_scan)
    msg = resp["choices"][0]["message"]
    text = str(msg.get("content") or "")
    verify_res = None
    self_corrected = False
    verifier_ms = 0.0
    if cfg.enabled and cfg.verifier_enabled and not msg.get("tool_calls") and text.strip():
        start = time.perf_counter()
        text, verify_res, self_corrected = _verify(turn, cfg, text)
        verifier_ms = (time.perf_counter() - start) * 1000
    msg["content"] = text
    prompt, decision = turn.prompt, turn.decision
    resp["soma"] = {
        "npu": {
            "engine": immune_scan.engine if immune_scan and immune_scan.engine else cfg.engine_label,
            "immune_scanned": bool(immune_scan and immune_scan.scanned),
            "immune_injected": bool(immune_scan and immune_scan.injected),
            "immune_ms": round(float(immune_scan.elapsed_ms), 1) if immune_scan else 0.0,
            "verifier_checked": bool(verify_res and verify_res.checked),
            "self_corrected": self_corrected,
        },
        "rsi_galaxy": {"active_modules": decision.active, "policy_version": decision.policy_version},
        "tool_guard": guard_actions,
    }
    event = {
        "_key": uuid.uuid4().hex,
        "ts": int(time.time()),
        "prompt_preview": prompt[:96],
        "npu_engine": cfg.engine_label if cfg.enabled else "",
        "immune_scanned": bool(immune_scan and immune_scan.scanned),
        "immune_cache_hits": int(immune_scan.cache_hits) if immune_scan else 0,
        "immune_injected": bool(immune_scan and immune_scan.injected),
        "immune_confidence": round(float(immune_scan.confidence), 3) if immune_scan else 0.0,
        "immune_reason": immune_scan.reason if immune_scan else "",
        "immune_ms": round(float(immune_scan.elapsed_ms), 1) if immune_scan else 0.0,
        "verifier_checked": bool(verify_res and verify_res.checked),
        "verifier_caught": bool(verify_res and not verify_res.ok) or self_corrected,
        "self_corrected": self_corrected,
        "verifier_ms": round(verifier_ms, 1),
        "gpu_ms": round(gpu_ms, 1),
        "guard_actions": guard_actions,
        "rsi_modules": decision.active,
    }
    budget.timeout(300)
    if "soma_budget" in body:
        resp["soma_budget"] = budget.usage()
    return resp, event
