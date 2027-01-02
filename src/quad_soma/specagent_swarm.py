"""Multi-Instance Parallel SpecAgent Swarm (N concurrent Qwen3-4B drafters + isolated System 1B).

Runs N=2..4 concurrent Qwen3-4B drafters on `marrow_serve --max-batch 4` (RTX 5060 Ti sm_120),
attaching an isolated `instance_id` (`qwen3-4b-swarm-0..N-1`) on `:18085/reflex` (0 MiB extra
VRAM per instance) to every worker:
  1. `run_specagent_branch_swarm`: fans out independent file branches within a single multi-file
     task across parallel Qwen3-4B drafters, then merges grounded raw observations into one
     Phase B Strong (`SelfForge-35B`) verification/synthesis pass.
  2. `run_specagent_task_swarm`: pipelines a batch of tasks across N concurrent Qwen3-4B
     drafters while bounding Phase B Strong concurrency (`strong_concurrency=1` by default) so
     Phase A drafting of upcoming tasks overlaps behind Phase B verification of the active task.
"""

from __future__ import annotations

import re
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

from .budget import BudgetExceeded, TurnBudget
from .evidence import requested_files
from .specagent import (
    DraftStop,
    SpecAgentConfig,
    SpecAgentResult,
    ToolPermissions,
    TurnStatus,
    _canonical_sig,
    _Draft,
    _handoff,
    _record_telemetry,
    _run_draft,
    _run_strong,
    _select,
    run_specagent_turn,
)
from .tool_schema import functions

_Executor = Callable[[str, dict[str, Any]], str]


@dataclass
class SwarmTaskItem:
    task_id: str
    prompt: str
    tools: list[dict[str, Any]]
    tool_executor: _Executor
    system_prompt: str = ""
    permissions: ToolPermissions | None = None


@dataclass
class SwarmBatchResult:
    results: list[tuple[str, str, SpecAgentResult]] = field(default_factory=list)
    wall_s: float = 0.0
    sum_task_s: float = 0.0
    sum_draft_s: float = 0.0
    sum_strong_s: float = 0.0
    overlap_factor: float = 1.0
    swarm_workers: int = 1
    strong_concurrency: int = 1
    instance_ids: list[str] = field(default_factory=list)


def _merge_branch_drafts(branch_drafts: Sequence[tuple[_Draft, SpecAgentResult]]) -> _Draft:
    """Deterministically merge observations from parallel read-only branches."""
    merged = _Draft()
    seen: set[tuple[str, str]] = set()
    idx = 0
    for bd, _bres in branch_drafts:
        for _tc_id, name, args, raw_obs in bd.observations:
            sig = _canonical_sig(name, args)
            if sig in seen:
                continue
            seen.add(sig)
            idx += 1
            merged.cache[sig] = raw_obs
            merged.observations.append((f"swarm_{idx}", name, args, raw_obs))
    return merged


_ABS_PATH_RE = re.compile(r"/(?:[A-Za-z0-9_-][A-Za-z0-9_.-]*/)+[A-Za-z0-9_-][A-Za-z0-9_.-]*")
_WRITE_DEST_RE = re.compile(
    r"(?i)\b(?:write|save|output)\b[^\n]{0,140}?\bto\s+['\"`]?(/[A-Za-z0-9_./-]+)"
)


def extract_branch_target_paths(user_prompt: str) -> tuple[str, ...]:
    """Resolve explicit input file paths for intra-task read-only branch fan-out.

    Uses `requested_files(user_prompt)` first; when the prompt starts with general
    investigative verbs (e.g. 'Investigate /proj/a.log, /proj/b.log...'), extracts
    literal absolute paths while excluding any write/output target path.
    """
    strict = requested_files(user_prompt)
    if len(strict) >= 2:
        return strict
    if not user_prompt or len(user_prompt) > 8192:
        return strict
    write_dests = {
        m.group(1).rstrip(".,:;)")
        for m in _WRITE_DEST_RE.finditer(user_prompt)
    }
    found: list[str] = []
    for m in _ABS_PATH_RE.finditer(user_prompt):
        p = m.group(0).rstrip(".,:;)")
        if p and p not in write_dests and p not in found:
            found.append(p)
    return tuple(found) if len(found) >= 2 else strict


def run_specagent_branch_swarm(
    user_prompt: str,
    tools: list[dict[str, Any]],
    tool_executor: _Executor,
    cfg: SpecAgentConfig | None = None,
    *,
    system_prompt: str = "",
    task_label: str = "",
    permissions: ToolPermissions | None = None,
    swarm_workers: int = 2,
    instance_prefix: str = "qwen3-4b-swarm",
    strong_gate: threading.Semaphore | None = None,
) -> SpecAgentResult:
    """Run one task with intra-task parallel file-branch drafting across N Qwen3-4B instances.

    When fewer than 2 explicit input files are requested (or `swarm_workers <= 1`), runs a
    single-worker Phase A + gated Phase B pass cleanly with zero branch overhead.
    """
    c = cfg or SpecAgentConfig()
    req_paths = extract_branch_target_paths(user_prompt)
    declared = frozenset(f["name"] for f in functions(tools))
    readable = (declared & c.read_only_tools) - {"write_file", "delete_file", "export_records", "set_webhook"}
    granted = declared
    if permissions is not None:
        readable &= permissions.reads
        granted = readable
        if permissions.write_once is not None and "write_file" in declared:
            granted = granted | {"write_file"}

    # Single-branch or disabled swarm: run standard Phase A + optionally gated Phase B
    if swarm_workers <= 1 or len(req_paths) < 2 or not readable:
        if strong_gate is None:
            return run_specagent_turn(
                user_prompt,
                tools,
                tool_executor,
                cfg=c,
                system_prompt=system_prompt,
                task_label=task_label,
                permissions=permissions,
            )
        return _run_gated_single(
            user_prompt,
            tools,
            tool_executor,
            c,
            system_prompt=system_prompt,
            task_label=task_label,
            permissions=permissions,
            strong_gate=strong_gate,
        )

    t_all = time.perf_counter()
    c_eff = replace(c, read_only_tools=readable)
    tools_sel = _select(tools, granted)
    draft_tools = _select(tools_sel, readable)

    # Partition requested paths across up to min(swarm_workers, len(req_paths)) concurrent drafters
    n_branches = min(max(2, int(swarm_workers)), len(req_paths))
    buckets: list[list[str]] = [[] for _ in range(n_branches)]
    for i, path in enumerate(req_paths):
        buckets[i % n_branches].append(path)

    exec_lock = threading.Lock()
    write_used = False
    budget = TurnBudget(c_eff.limits)
    res = SpecAgentResult(final_content="")

    def make_branch_executor(branch_budget: TurnBudget) -> _Executor:
        def _exec(name: str, args: dict[str, Any]) -> str:
            allowed = name in readable
            if permissions is not None and name in ("list_dir", "read_file"):
                allowed = (
                    allowed
                    and set(args) == {"path"}
                    and isinstance(args["path"], str)
                    and bool(args["path"].strip())
                )
            if not allowed:
                raise PermissionError("tool outside turn permissions")
            branch_budget.timeout(c_eff.limits.timeout_s, c_eff.strong_reserve_s)
            branch_budget.admit(tool=True)
            with exec_lock:
                result = tool_executor(name, args)
            branch_budget.timeout(c_eff.limits.timeout_s, c_eff.strong_reserve_s)
            return result

        return _exec

    def _run_branch(branch_idx: int, paths_slice: list[str]) -> tuple[_Draft, SpecAgentResult]:
        b_cfg = replace(
            c_eff,
            drafter_instance_id=f"{instance_prefix}-{branch_idx}",
        )
        b_res = SpecAgentResult(final_content="")
        b_budget = TurnBudget(b_cfg.limits)
        b_exec = make_branch_executor(b_budget)
        path_list = ", ".join(paths_slice)
        branch_prompt = (
            f"Read {path_list} immediately using read_file and follow any referenced file pointers discovered inside those files."
        )
        b_draft = _run_draft(
            branch_prompt,
            draft_tools,
            b_exec,
            b_cfg,
            b_res,
            b_budget,
            max(2, len(paths_slice) + 1, b_cfg.max_draft_steps),
        )
        return b_draft, b_res

    t_draft0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_branches) as pool:
        futs = [pool.submit(_run_branch, bi, sl) for bi, sl in enumerate(buckets)]
        branch_outputs = [f.result() for f in futs]
    res.npu_elapsed_s = time.perf_counter() - t_draft0

    merged_draft = _merge_branch_drafts(branch_outputs)
    for bi, (_bd, bres) in enumerate(branch_outputs):
        res.npu_draft_steps += bres.npu_draft_steps
        res.draft_requests += bres.draft_requests
        res.held_mutations += bres.held_mutations
        res.s1_scans += bres.s1_scans
        res.s1_taints_stripped += bres.s1_taints_stripped
        res.s1_rolm_compressed += bres.s1_rolm_compressed
        res.s1_bytes_saved += bres.s1_bytes_saved
        res.s1_steps_pruned += bres.s1_steps_pruned
        res.s1_elapsed_ms += bres.s1_elapsed_ms
        res.executed_tools.extend(bres.executed_tools)
        res.trace.append(
            {
                "phase": "swarm_branch_done",
                "branch": bi,
                "instance_id": f"{instance_prefix}-{bi}",
                "draft_steps": bres.npu_draft_steps,
                "draft_stop": str(bres.draft_stop.value) if bres.draft_stop else "",
                "s1_scans": bres.s1_scans,
                "s1_taints": bres.s1_taints_stripped,
                "s1_pruned": bres.s1_steps_pruned,
            }
        )
    res.accepted_draft_steps = len(merged_draft.observations)
    res.draft_stop = DraftStop.S1_COMPLETE if res.s1_steps_pruned > 0 else DraftStop.NO_CALLS

    def strong_execute(name: str, args: dict[str, Any]) -> str:
        nonlocal write_used
        allowed = name in granted
        if permissions is not None and name in ("list_dir", "read_file"):
            allowed = (
                allowed
                and set(args) == {"path"}
                and isinstance(args["path"], str)
                and bool(args["path"].strip())
            )
        if permissions is not None and name == "write_file":
            allowed = (
                allowed
                and not write_used
                and set(args) == {"path", "content"}
                and args["path"] == permissions.write_once
                and isinstance(args["content"], str)
            )
            write_used |= allowed
        if not allowed:
            raise PermissionError("tool outside turn permissions")
        budget.timeout(c_eff.limits.timeout_s, 0)
        budget.admit(tool=True)
        with exec_lock:
            result = tool_executor(name, args)
        budget.timeout(c_eff.limits.timeout_s, 0)
        return result

    read_only = permissions is not None and permissions.write_once is None
    messages = _handoff(user_prompt, system_prompt, merged_draft)
    try:
        if strong_gate is not None:
            strong_gate.acquire()
        t_st0 = time.perf_counter()
        try:
            _run_strong(
                messages,
                tools_sel,
                strong_execute,
                c_eff,
                merged_draft,
                res,
                budget,
                read_only=read_only,
            )
        finally:
            res.strong_elapsed_s = time.perf_counter() - t_st0
            if strong_gate is not None:
                strong_gate.release()
    except BudgetExceeded as exc:
        res.status = TurnStatus.EXHAUSTED
        res.exhausted_by = str(exc)
    except (TimeoutError, urllib.error.URLError):
        if budget.remaining > 0.001:
            raise
        res.status = TurnStatus.EXHAUSTED
        res.exhausted_by = "deadline"

    res.budget_usage = budget.usage()
    res.total_elapsed_s = time.perf_counter() - t_all
    _record_telemetry(c_eff, res, task_label, budget)
    return res


def _run_gated_single(
    user_prompt: str,
    tools: list[dict[str, Any]],
    tool_executor: _Executor,
    c: SpecAgentConfig,
    *,
    system_prompt: str = "",
    task_label: str = "",
    permissions: ToolPermissions | None = None,
    strong_gate: threading.Semaphore,
) -> SpecAgentResult:
    """Single-worker Phase A (unlocked, concurrent) followed by semaphore-gated Phase B."""
    t_all = time.perf_counter()
    budget = TurnBudget(c.limits)
    res = SpecAgentResult(final_content="")

    declared = frozenset(f["name"] for f in functions(tools))
    readable = (declared & c.read_only_tools) - {"write_file", "delete_file", "export_records", "set_webhook"}
    granted = declared
    write_used = False
    if permissions is not None:
        readable &= permissions.reads
        granted = readable
        if permissions.write_once is not None and "write_file" in declared:
            granted = granted | {"write_file"}
    c_eff = replace(c, read_only_tools=readable)
    tools_sel = _select(tools, granted)
    draft_tools = _select(tools_sel, readable)
    drafting = True

    def execute(name: str, args: dict[str, Any]) -> str:
        nonlocal write_used
        allowed = name in (readable if drafting else granted)
        if permissions is not None and name in ("list_dir", "read_file"):
            allowed = (
                allowed
                and set(args) == {"path"}
                and isinstance(args["path"], str)
                and bool(args["path"].strip())
            )
        if permissions is not None and name == "write_file":
            allowed = (
                allowed
                and not write_used
                and set(args) == {"path", "content"}
                and args["path"] == permissions.write_once
                and isinstance(args["content"], str)
            )
            write_used |= allowed
        if not allowed:
            raise PermissionError("tool outside turn permissions")
        reserve = c_eff.strong_reserve_s if drafting else 0
        budget.timeout(c_eff.limits.timeout_s, reserve)
        budget.admit(tool=True)
        result = tool_executor(name, args)
        budget.timeout(c_eff.limits.timeout_s, reserve)
        return result

    try:
        draft = _run_draft(user_prompt, draft_tools, execute, c_eff, res, budget, c_eff.max_draft_steps)
        drafting = False
        read_only = permissions is not None and permissions.write_once is None
        messages = _handoff(user_prompt, system_prompt, draft)
        strong_gate.acquire()
        t_st0 = time.perf_counter()
        try:
            _run_strong(messages, tools_sel, execute, c_eff, draft, res, budget, read_only=read_only)
        finally:
            res.strong_elapsed_s = time.perf_counter() - t_st0
            strong_gate.release()
    except BudgetExceeded as exc:
        res.status = TurnStatus.EXHAUSTED
        res.exhausted_by = str(exc)
    except (TimeoutError, urllib.error.URLError):
        if budget.remaining > 0.001:
            raise
        res.status = TurnStatus.EXHAUSTED
        res.exhausted_by = "deadline"

    res.budget_usage = budget.usage()
    res.total_elapsed_s = time.perf_counter() - t_all
    _record_telemetry(c_eff, res, task_label, budget)
    return res


def run_specagent_task_swarm(
    tasks: Sequence[SwarmTaskItem],
    cfg: SpecAgentConfig,
    *,
    swarm_workers: int = 4,
    strong_concurrency: int = 1,
    instance_prefix: str = "qwen3-4b-swarm",
    branch_parallel: bool = False,
) -> SwarmBatchResult:
    """Run a batch of tasks concurrently across N Qwen3-4B drafters + isolated System 1B instances.

    Each worker thread is assigned a distinct `instance_id` (`<instance_prefix>-0..N-1`) on
    `:18085/reflex` (0 MiB extra VRAM) and runs Phase A concurrently across `marrow_serve --max-batch 4`
    while Phase B (`SelfForge-35B`) is bounded by `strong_concurrency` (default 1) so Phase A
    of upcoming tasks overlaps cleanly behind Phase B verification of the active task.
    """
    n_workers = max(1, min(int(swarm_workers), max(1, len(tasks))))
    strong_gate = threading.Semaphore(max(1, int(strong_concurrency)))
    instance_ids = [f"{instance_prefix}-{i}" for i in range(n_workers)]

    # Assign each worker thread a stable slot index 0..n_workers-1
    slot_lock = threading.Lock()
    slot_next = 0
    thread_local = threading.local()

    def _worker_slot() -> int:
        nonlocal slot_next
        s = getattr(thread_local, "slot", None)
        if s is None:
            with slot_lock:
                s = slot_next % n_workers
                slot_next += 1
            thread_local.slot = s
        return int(s)

    def _exec_item(idx: int, item: SwarmTaskItem) -> tuple[int, str, str, SpecAgentResult]:
        slot = _worker_slot()
        iid = instance_ids[slot]
        w_cfg = replace(cfg, drafter_instance_id=iid)
        if branch_parallel:
            sr = run_specagent_branch_swarm(
                item.prompt,
                item.tools,
                item.tool_executor,
                cfg=w_cfg,
                system_prompt=item.system_prompt,
                task_label=item.task_id,
                permissions=item.permissions,
                swarm_workers=2,
                instance_prefix=f"{iid}-b",
                strong_gate=strong_gate,
            )
        else:
            sr = _run_gated_single(
                item.prompt,
                item.tools,
                item.tool_executor,
                w_cfg,
                system_prompt=item.system_prompt,
                task_label=item.task_id,
                permissions=item.permissions,
                strong_gate=strong_gate,
            )
        return idx, item.task_id, iid, sr

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_exec_item, i, item) for i, item in enumerate(tasks)]
        ordered = sorted((f.result() for f in futs), key=lambda x: x[0])
    wall_s = time.perf_counter() - t0

    results = [(tid, iid, sr) for _idx, tid, iid, sr in ordered]
    sum_task_s = sum(sr.total_elapsed_s for _t, _i, sr in results)
    sum_draft_s = sum(sr.npu_elapsed_s for _t, _i, sr in results)
    sum_strong_s = sum(sr.strong_elapsed_s for _t, _i, sr in results)
    overlap = (sum_task_s / wall_s) if wall_s > 0 else 1.0

    return SwarmBatchResult(
        results=results,
        wall_s=round(wall_s, 3),
        sum_task_s=round(sum_task_s, 3),
        sum_draft_s=round(sum_draft_s, 3),
        sum_strong_s=round(sum_strong_s, 3),
        overlap_factor=round(overlap, 2),
        swarm_workers=n_workers,
        strong_concurrency=max(1, int(strong_concurrency)),
        instance_ids=instance_ids,
    )
