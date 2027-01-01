#!/usr/bin/env python3
"""Quad-Silicon Soma v6 Multi-Instance Parallel SpecAgent Swarm Runner.

Imports the pinned 12-task `v6` workload (`TOOLS`, `SimFS`, `build_tasks`) untouched from
`scripts/eval_selfforge_v6_specagent.py` and runs N concurrent Qwen3-4B drafters on
`marrow_serve --max-batch 4` with isolated per-instance System 1B (`:18085/reflex`,
0 MiB extra VRAM per instance) pipelined into `SelfForge-35B` (`:8093`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_selfforge_v6_specagent import TOOLS, SimFS, build_tasks  # noqa: E402
from quad_soma.receipts import seal_receipt_file  # noqa: E402
from quad_soma.specagent import READ_ONLY_TOOLS, SpecAgentConfig  # noqa: E402
from quad_soma.specagent_swarm import SwarmTaskItem, run_specagent_task_swarm  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4, help="Concurrent Qwen3-4B drafter instances")
    ap.add_argument("--strong-concurrency", type=int, default=1, help="Max concurrent Strong Phase B calls")
    ap.add_argument("--branch-parallel", action="store_true", default=False)
    ap.add_argument("--drafter-url", default="http://127.0.0.1:18084/v1/chat/completions")
    ap.add_argument("--drafter-model", default="Qwen3-4B-Instruct-2507-Q4_K_M")
    ap.add_argument("--drafter-system1-url", default="http://127.0.0.1:18085/reflex")
    ap.add_argument("--instance-prefix", default="qwen3-4b-swarm")
    ap.add_argument("--strong-url", default="http://127.0.0.1:8093/v1/chat/completions")
    ap.add_argument("--strong-model", default="selfforge-35b")
    ap.add_argument("--telemetry-url", default="http://127.0.0.1:8093/v1/soma/specagent/record")
    ap.add_argument("--out", default="")
    ap.add_argument("--seal", action="store_true", default=True)
    ap.add_argument("--no-seal", dest="seal", action="store_false")
    args = ap.parse_args()

    api_key = os.environ.get("BENCH_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
    eval_path = SCRIPTS / "eval_selfforge_v6_specagent.py"
    eval_sha = hashlib.sha256(eval_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    tasks = build_tasks()
    fs_map = {t.task_id: SimFS(t.files) for t in tasks}
    items = [
        SwarmTaskItem(
            task_id=t.task_id,
            prompt=t.prompt,
            tools=TOOLS,
            tool_executor=fs_map[t.task_id].exec_tool,
        )
        for t in tasks
    ]

    cfg = SpecAgentConfig(
        npu_url=args.drafter_url,
        npu_model=args.drafter_model,
        npu_api_key="",
        strong_url=args.strong_url,
        strong_model=args.strong_model,
        strong_api_key=api_key,
        telemetry_url=args.telemetry_url or None,
        read_only_tools=READ_ONLY_TOOLS,
        drafter_mode="marrow",
        drafter_system1_url=args.drafter_system1_url or None,
        drafter_instance_id=f"{args.instance_prefix}-0",
    )

    print(
        f"=== v6 Multi-Instance Parallel SpecAgent Swarm workers={args.workers} "
        f"strong_conc={args.strong_concurrency} branch_parallel={args.branch_parallel} tasks={len(tasks)} ===",
        flush=True,
    )
    batch = run_specagent_task_swarm(
        items,
        cfg,
        swarm_workers=args.workers,
        strong_concurrency=args.strong_concurrency,
        instance_prefix=args.instance_prefix,
        branch_parallel=args.branch_parallel,
    )

    task_by_id = {t.task_id: t for t in tasks}
    passed = 0
    total_gpu_calls = 0
    total_comp_toks = 0
    total_prompt_toks = 0
    total_drafts = 0
    total_accepted = 0
    total_held = 0
    total_repairs = 0
    total_delta = 0
    total_s1_scans = 0
    total_s1_taints = 0
    total_s1_comp = 0
    total_s1_bytes = 0
    total_s1_pruned = 0
    total_s1_ms = 0.0
    per_instance_tasks: dict[str, int] = {}
    rows: list[dict[str, Any]] = []

    for idx, (tid, iid, sr) in enumerate(batch.results, 1):
        task = task_by_id[tid]
        fs = fs_map[tid]
        ok, reason = task.check(sr.final_content, fs)
        if ok:
            passed += 1
        per_instance_tasks[iid] = per_instance_tasks.get(iid, 0) + 1
        total_gpu_calls += sr.strong_gpu_calls
        total_comp_toks += sr.strong_completion_tokens
        total_prompt_toks += sr.strong_prompt_tokens
        total_drafts += sr.npu_draft_steps
        total_accepted += sr.accepted_draft_steps
        total_held += sr.held_mutations
        total_repairs += sr.repairs
        total_delta += int(bool(sr.delta_verified))
        total_s1_scans += sr.s1_scans
        total_s1_taints += sr.s1_taints_stripped
        total_s1_comp += sr.s1_rolm_compressed
        total_s1_bytes += sr.s1_bytes_saved
        total_s1_pruned += sr.s1_steps_pruned
        total_s1_ms += sr.s1_elapsed_ms
        print(
            f"[{idx:02d}/{len(tasks)}] {'PASS' if ok else 'FAIL'} {tid:26s} worker={iid:16s} "
            f"draft={sr.npu_elapsed_s:.2f}s strong={sr.strong_elapsed_s:.2f}s gpu={sr.strong_gpu_calls} "
            f"toks={sr.strong_completion_tokens} s1_taints={sr.s1_taints_stripped} s1_pruned={sr.s1_steps_pruned}"
            + (f" ({reason})" if not ok else ""),
            flush=True,
        )
        rows.append(
            {
                "task_id": tid,
                "category": task.category,
                "worker_instance_id": iid,
                "passed": ok,
                "reason": reason,
                "elapsed_s": round(sr.total_elapsed_s, 3),
                "draft_elapsed_s": round(sr.npu_elapsed_s, 3),
                "strong_elapsed_s": round(sr.strong_elapsed_s, 3),
                "gpu_calls": sr.strong_gpu_calls,
                "strong_completion_tokens": sr.strong_completion_tokens,
                "strong_prompt_tokens": sr.strong_prompt_tokens,
                "npu_draft_steps": sr.npu_draft_steps,
                "accepted_draft_steps": sr.accepted_draft_steps,
                "held_mutations": sr.held_mutations,
                "repairs": sr.repairs,
                "delta_verified": sr.delta_verified,
                "drafter_system1": {
                    "instance_id": iid,
                    "scans": sr.s1_scans,
                    "taints_stripped": sr.s1_taints_stripped,
                    "rolm_compressed": sr.s1_rolm_compressed,
                    "bytes_saved": sr.s1_bytes_saved,
                    "steps_pruned": sr.s1_steps_pruned,
                    "elapsed_ms": round(sr.s1_elapsed_ms, 2),
                    "draft_stop": str(sr.draft_stop.value) if sr.draft_stop else "",
                },
            }
        )

    by_cat: dict[str, dict[str, Any]] = {}
    for row in rows:
        c = by_cat.setdefault(row["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        if row["passed"]:
            c["passed"] += 1
    for c in by_cat.values():
        c["rate"] = round(c["passed"] / max(1, c["total"]), 4)

    ppm = (passed / batch.wall_s) * 60.0 if batch.wall_s > 0 else 0.0
    report = {
        "suite": "v6-specagent-trajectory-swarm",
        "version": "1.7.0",
        "evaluator_sha256": eval_sha,
        "mode": "specagent-swarm",
        "drafter_mode": "marrow",
        "drafter_model": args.drafter_model,
        "drafter_system1_enabled": bool(args.drafter_system1_url),
        "swarm_workers": batch.swarm_workers,
        "strong_concurrency": batch.strong_concurrency,
        "branch_parallel": bool(args.branch_parallel),
        "worker_instance_ids": batch.instance_ids,
        "tasks_per_instance": per_instance_tasks,
        "passed": passed,
        "total": len(tasks),
        "accuracy": round(passed / len(tasks), 4),
        "wall_elapsed_s": batch.wall_s,
        "sum_task_elapsed_s": batch.sum_task_s,
        "sum_draft_elapsed_s": batch.sum_draft_s,
        "sum_strong_elapsed_s": batch.sum_strong_s,
        "pipeline_overlap_factor": batch.overlap_factor,
        "ppm": round(ppm, 2),
        "total_gpu_calls": total_gpu_calls,
        "total_strong_completion_tokens": total_comp_toks,
        "total_strong_prompt_tokens": total_prompt_toks,
        "total_npu_draft_steps": total_drafts,
        "total_accepted_draft_steps": total_accepted,
        "total_held_mutations": total_held,
        "total_repairs": total_repairs,
        "total_delta_verified": total_delta,
        "drafter_system1_totals": {
            "instances": len(per_instance_tasks),
            "scans": total_s1_scans,
            "taints_stripped": total_s1_taints,
            "rolm_compressed": total_s1_comp,
            "bytes_saved": total_s1_bytes,
            "steps_pruned": total_s1_pruned,
            "total_ms": round(total_s1_ms, 2),
        },
        "by_category": by_cat,
        "results": rows,
    }
    print(
        f"\nSUMMARY swarm_workers={batch.swarm_workers} score={passed}/{len(tasks)} "
        f"wall={batch.wall_s:.2f}s (sum_task={batch.sum_task_s:.2f}s, overlap={batch.overlap_factor:.2f}x) "
        f"ppm={ppm:.2f} gpu_calls={total_gpu_calls} comp_toks={total_comp_toks} "
        f"s1_taints={total_s1_taints} s1_pruned={total_s1_pruned}",
        flush=True,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.seal:
            seal = seal_receipt_file(out_p)
            print(f"Wrote & sealed {out_p} (sha256={seal['receipt_seal']['sha256'][:16]}...)", flush=True)
    return 0 if passed == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
