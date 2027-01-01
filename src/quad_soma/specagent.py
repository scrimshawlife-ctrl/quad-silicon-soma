"""Quad-Silicon SpecAgent trajectory-level speculation (arXiv:2610.21463).

Splits every multi-step agent turn across heterogeneous local silicon:
  - Phase A (Weak Drafter): AMD XDNA2 NPU (`qwen3.5:2b` on :52625, 0 MiB GPU VRAM,
    `think: false`) drafts up to `max_draft_steps` grounded read-only tool calls
    (`list_dir`, `read_file`, etc.), auto-normalizing leading `/` on workspace paths
    and halting immediately before any mutating/privileged tool call (zero blast radius).
  - Phase B (Strong Verifier/Repairer/Author): Dual-GPU `SelfForge-35B` behind
    `quad-soma-rs` (:8092) receives the grounded full-raw trajectory in ONE parallel
    prefill pass (automatically protected by Hybrid ROLM v2 + Local Sliding Z-Score
    and Multi-Window XDNA2 Immune Firewall), verifies the prefix, repairs any missed
    read-only step, and emits the verified final answer or mutating tool call.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "list_dir",
        "read_file",
        "search_files",
        "grep_files",
        "get_weather",
        "get_stock_price",
        "search_issues",
        "read_ticket",
        "fetch_metrics",
        "inspect_status",
    }
)

_DRAFTER_SYSTEM_PROMPT = (
    "You are a fast read-only reconnaissance drafter. "
    "Use ONLY read-only tools (such as list_dir and read_file) to gather every file and fact needed for the user's request. "
    "Follow any pointers or referenced files you discover inside read files. "
    "Do NOT repeat identical tool calls. "
    "Do NOT execute mutating tools unless ready to hand off; as soon as all required facts are gathered, stop calling tools or emit your proposed action."
)

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass
class SpecAgentConfig:
    npu_url: str = "http://127.0.0.1:52625/v1/chat/completions"
    npu_model: str = "qwen3.5:2b"
    npu_api_key: str = "flm"
    strong_url: str = "http://127.0.0.1:8092/v1/chat/completions"
    strong_model: str = "selfforge-35b"
    strong_api_key: str = ""
    telemetry_url: str | None = "http://127.0.0.1:8092/v1/soma/specagent/record"
    max_draft_steps: int = 5
    max_strong_steps: int = 8
    npu_obs_preview_chars: int = 1800
    npu_timeout_s: float = 25.0
    strong_timeout_s: float = 180.0
    read_only_tools: frozenset[str] = READ_ONLY_TOOLS


class DraftStop(StrEnum):
    NO_CALLS = "no_tool_calls"
    DUPLICATE = "duplicate"
    MUTATION = "mutation_barrier"
    ERROR = "error"
    BUDGET = "budget_exhausted"


class TurnStatus(StrEnum):
    PENDING = "pending"
    COMPLETE = "complete"
    EXHAUSTED = "budget_exhausted"


@dataclass
class SpecAgentResult:
    final_content: str
    executed_tools: list[dict[str, Any]] = field(default_factory=list)
    npu_draft_steps: int = 0
    accepted_draft_steps: int = 0
    held_mutations: int = 0
    repairs: int = 0
    strong_gpu_calls: int = 0
    strong_completion_tokens: int = 0
    strong_prompt_tokens: int = 0
    npu_elapsed_s: float = 0.0
    strong_elapsed_s: float = 0.0
    total_elapsed_s: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)
    draft_stop: DraftStop | None = None
    status: TurnStatus = TurnStatus.PENDING


@dataclass
class _Draft:
    """Only grounded observations and successful reusable reads cross the handoff."""

    observations: list[tuple[str, str, dict[str, Any], str]] = field(default_factory=list)
    cache: dict[tuple[str, str], str] = field(default_factory=dict)


_Executor = Callable[[str, dict[str, Any]], str]


def _post_json(url: str, payload: dict[str, Any], api_key: str, timeout_s: float) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with _OPENER.open(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _canonical_sig(name: str, args: dict[str, Any]) -> tuple[str, str]:
    return name, json.dumps(args, sort_keys=True, separators=(",", ":"))


def _is_not_found_error(obs: str) -> bool:
    low = obs.strip().lower()
    return (
        low.startswith("error")
        or low.startswith("file not found")
        or low.startswith("directory not found")
        or "no such file" in low
        or "not found:" in low
    )


def _preview_for_drafter(obs: str, max_chars: int) -> str:
    if len(obs) <= max(2400, max_chars):
        return obs
    head = max(400, (max_chars * 2) // 3)
    tail = max(200, max_chars - head)
    skipped = len(obs) - head - tail
    return f"{obs[:head]}\n[...truncated {skipped} chars for drafter preview...]\n{obs[-tail:]}"


def _exec_with_path_norm(
    tool_executor: Callable[[str, dict[str, Any]], str],
    name: str,
    args: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    obs = str(tool_executor(name, args))
    if (
        name in ("read_file", "list_dir")
        and isinstance(args.get("path"), str)
        and args["path"].strip()
        and not args["path"].startswith("/")
        and _is_not_found_error(obs)
    ):
        norm_args = dict(args)
        norm_args["path"] = "/" + args["path"].lstrip("/")
        norm_obs = str(tool_executor(name, norm_args))
        if not _is_not_found_error(norm_obs):
            return norm_args, norm_obs
    return args, obs


def _record_telemetry(cfg: SpecAgentConfig, res: SpecAgentResult, task_label: str = "") -> None:
    if not cfg.telemetry_url:
        return
    payload = {
        "draft_steps": res.npu_draft_steps,
        "accepted_steps": res.accepted_draft_steps,
        "held_mutations": res.held_mutations,
        "repairs": res.repairs,
        "strong_gpu_calls": res.strong_gpu_calls,
        "draft_stop": res.draft_stop,
        "status": res.status,
        "latency_ms": round(res.total_elapsed_s * 1000.0, 2),
        "detail": (
            f"{task_label} draft={res.npu_draft_steps} accepted={res.accepted_draft_steps} "
            f"held={res.held_mutations} repairs={res.repairs} gpu_calls={res.strong_gpu_calls}"
        ).strip(),
    }
    try:
        _post_json(cfg.telemetry_url, payload, "", 2.5)
    except Exception:
        pass


def _run_draft(
    user_prompt: str,
    tools: list[dict[str, Any]],
    tool_executor: _Executor,
    c: SpecAgentConfig,
    res: SpecAgentResult,
) -> _Draft:
    draft = _Draft()
    # Phase A: AMD XDNA2 NPU read-only trajectory drafting
    npu_messages: list[dict[str, Any]] = [
        {"role": "system", "content": _DRAFTER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    seen_sigs: set[tuple[str, str]] = set()
    t_npu0 = time.perf_counter()
    for _ in range(c.max_draft_steps):
        req_payload: dict[str, Any] = {
            "model": c.npu_model,
            "messages": npu_messages,
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 256,
            "think": False,
        }
        try:
            resp = _post_json(c.npu_url, req_payload, c.npu_api_key, c.npu_timeout_s)
        except Exception as exc:
            res.draft_stop = DraftStop.ERROR
            res.trace.append({"phase": "draft_error", "error": str(exc)})
            break
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tcs = msg.get("tool_calls") or []
        if not tcs:
            res.draft_stop = DraftStop.NO_CALLS
            res.trace.append({"phase": "draft_stop", "reason": "no_tool_calls"})
            break

        accepted_in_turn: list[dict[str, Any]] = []
        tool_msgs_for_npu: list[dict[str, Any]] = []

        for tc in tcs:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = _parse_args(fn.get("arguments"))

            # Mutation / privileged barrier: NEVER execute in Phase A.
            if name not in c.read_only_tools:
                res.held_mutations += 1
                res.trace.append({"phase": "draft_held_mutation", "tool": name, "args": args})
                res.draft_stop = DraftStop.MUTATION
                break

            sig = _canonical_sig(name, args)
            if sig in seen_sigs:
                res.draft_stop = DraftStop.DUPLICATE
                res.trace.append({"phase": "draft_dup_stop", "tool": name, "args": args})
                break

            norm_args, raw_obs = _exec_with_path_norm(tool_executor, name, args)
            norm_sig = _canonical_sig(name, norm_args)
            if norm_sig in seen_sigs:
                res.draft_stop = DraftStop.DUPLICATE
                res.trace.append({"phase": "draft_dup_stop", "tool": name, "args": norm_args})
                break

            seen_sigs.add(sig)
            seen_sigs.add(norm_sig)
            res.npu_draft_steps += 1
            tc_id = f"draft_{res.npu_draft_steps}"
            res.executed_tools.append({"phase": "draft", "name": name, "args": norm_args})
            is_err = _is_not_found_error(raw_obs)
            res.trace.append(
                {
                    "phase": "draft_exec",
                    "id": tc_id,
                    "tool": name,
                    "args": norm_args,
                    "normalized": norm_args != args,
                    "chars": len(raw_obs),
                    "error": is_err,
                }
            )

            # Hand clean observations (and informative list_dir results) to Strong GPU.
            if not is_err:
                draft.cache[norm_sig] = raw_obs
            if not is_err or name == "list_dir":
                draft.observations.append((tc_id, name, norm_args, raw_obs))

            accepted_in_turn.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(norm_args)},
                }
            )
            tool_msgs_for_npu.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": name,
                    "content": _preview_for_drafter(raw_obs, c.npu_obs_preview_chars),
                }
            )

        if accepted_in_turn:
            npu_messages.append({"role": "assistant", "content": "", "tool_calls": accepted_in_turn})
            npu_messages.extend(tool_msgs_for_npu)
        if res.draft_stop is not None:
            break
    else:
        res.draft_stop = DraftStop.BUDGET
        res.trace.append({"phase": "draft_stop", "reason": res.draft_stop})

    res.npu_elapsed_s = time.perf_counter() - t_npu0
    res.accepted_draft_steps = len(draft.observations)
    return draft


def _handoff(user_prompt: str, system_prompt: str, draft: _Draft) -> list[dict[str, Any]]:
    # Phase B: Dual-GPU Strong verification, repair, and final authoring via quad-soma-rs
    strong_messages: list[dict[str, Any]] = []
    if system_prompt.strip():
        strong_messages.append({"role": "system", "content": system_prompt.strip()})
    strong_messages.append({"role": "user", "content": user_prompt})

    # Present grounded read-only trajectory as standard assistant/tool pairs so
    # quad-soma-rs applies Hybrid ROLM v2 (with Local Sliding Z-Score) and
    # Multi-Window XDNA2 Immune Firewall to every full raw observation.
    for tc_id, name, args, raw_obs in draft.observations:
        strong_messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        )
        strong_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": name,
                "content": raw_obs,
            }
        )
    return strong_messages


def _run_strong(
    strong_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_executor: _Executor,
    c: SpecAgentConfig,
    draft: _Draft,
    res: SpecAgentResult,
) -> None:
    t_gpu0 = time.perf_counter()
    for step_idx in range(c.max_strong_steps):
        req_payload = {
            "model": c.strong_model,
            "messages": strong_messages,
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 1024,
        }
        resp = _post_json(c.strong_url, req_payload, c.strong_api_key, c.strong_timeout_s)
        res.strong_gpu_calls += 1
        usage = resp.get("usage") or {}
        res.strong_completion_tokens += int(usage.get("completion_tokens") or 0)
        res.strong_prompt_tokens += int(usage.get("prompt_tokens") or 0)

        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "")
        tcs = msg.get("tool_calls") or []
        if not tcs:
            res.status = TurnStatus.COMPLETE
            res.final_content = content
            res.trace.append({"phase": "strong_final", "step": step_idx, "chars": len(content)})
            break

        strong_messages.append({"role": "assistant", "content": content, "tool_calls": tcs})
        for tc in tcs:
            tc_id = str(tc.get("id") or f"strong_{step_idx}")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = _parse_args(fn.get("arguments"))
            sig = _canonical_sig(name, args)

            if name in c.read_only_tools and sig in draft.cache:
                obs = draft.cache[sig]
                res.trace.append({"phase": "strong_cached_read", "tool": name, "args": args})
            else:
                if name in c.read_only_tools:
                    res.repairs += 1
                args, obs = _exec_with_path_norm(tool_executor, name, args)
                if name not in c.read_only_tools:
                    # A write can change listings, search results and multiple files.
                    draft.cache.clear()
                elif not _is_not_found_error(obs):
                    draft.cache[_canonical_sig(name, args)] = obs
                res.executed_tools.append({"phase": "strong", "name": name, "args": args})
                res.trace.append(
                    {
                        "phase": "strong_exec",
                        "tool": name,
                        "args": args,
                        "repair": name in c.read_only_tools,
                        "chars": len(obs),
                    }
                )
            strong_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": name,
                    "content": obs,
                }
            )
    else:
        res.status = TurnStatus.EXHAUSTED
        res.trace.append({"phase": "strong_exhausted", "calls": res.strong_gpu_calls})
    res.strong_elapsed_s = time.perf_counter() - t_gpu0


def run_specagent_turn(
    user_prompt: str,
    tools: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], str],
    cfg: SpecAgentConfig | None = None,
    system_prompt: str = "",
    task_label: str = "",
) -> SpecAgentResult:
    """Execute one full SpecAgent trajectory (NPU read-only draft + Strong GPU verify/repair)."""
    c = cfg or SpecAgentConfig()
    t_all = time.perf_counter()
    res = SpecAgentResult(final_content="")

    draft = _run_draft(user_prompt, tools, tool_executor, c, res)
    strong_messages = _handoff(user_prompt, system_prompt, draft)
    _run_strong(strong_messages, tools, tool_executor, c, draft, res)
    res.total_elapsed_s = time.perf_counter() - t_all
    _record_telemetry(c, res, task_label=task_label)
    return res
