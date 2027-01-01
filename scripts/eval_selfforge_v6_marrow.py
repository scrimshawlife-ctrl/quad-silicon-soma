#!/usr/bin/env python3
"""Quad-Silicon Soma v6 SpecAgent CUDA/GBNF Drafter Runner (`marrow_serve` / GBNF).

Imports the pinned 12-task `v6` workload (`TOOLS`, `SimFS`, `build_tasks`) directly from
`scripts/eval_selfforge_v6_specagent.py` without modifying its pinned `evaluator_sha256`.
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

from eval_selfforge_v6_specagent import TOOLS, SimFS, _run_solo_loop, build_tasks  # noqa: E402
from quad_soma.receipts import seal_receipt_file  # noqa: E402
from quad_soma.specagent import READ_ONLY_TOOLS, SpecAgentConfig, run_specagent_turn  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["strong-gpu", "specagent"], default="specagent")
    ap.add_argument("--drafter-mode", choices=["openai", "marrow", "gbnf"], default="marrow")
    ap.add_argument("--drafter-url", default="http://127.0.0.1:18084/v1/chat/completions")
    ap.add_argument("--drafter-model", default="Qwen3-4B-Instruct-2507-Q4_K_M")
    ap.add_argument("--drafter-system1-url", default="", help="Optional per-instance System 1B /reflex URL")
    ap.add_argument("--drafter-instance-id", default="qwen3-4b-drafter")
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
    results: list[dict[str, Any]] = []
    passed = 0
    total_elapsed = 0.0
    total_gpu_calls = 0
    total_comp_toks = 0
    total_prompt_toks = 0
    total_drafts = 0
    total_accepted = 0
    total_held = 0
    total_repairs = 0
    total_delta_verified = 0
    total_s1_scans = 0
    total_s1_taints = 0
    total_s1_compressed = 0
    total_s1_bytes_saved = 0
    total_s1_pruned = 0
    total_s1_ms = 0.0

    print(
        f"=== v6 SpecAgent Challenge mode={args.mode} drafter={args.drafter_mode} ({args.drafter_model}) tasks={len(tasks)} ===",
        flush=True,
    )
    for idx, task in enumerate(tasks, 1):
        fs = SimFS(task.files)
        try:
            if args.mode == "strong-gpu":
                r = _run_solo_loop(task, fs, args.strong_url, args.strong_model, api_key, is_npu=False)
                r["delta_verified"] = False
            else:
                cfg = SpecAgentConfig(
                    npu_url=args.drafter_url,
                    npu_model=args.drafter_model,
                    npu_api_key="",
                    strong_url=args.strong_url,
                    strong_model=args.strong_model,
                    strong_api_key=api_key,
                    telemetry_url=args.telemetry_url or None,
                    read_only_tools=READ_ONLY_TOOLS,
                    drafter_mode=args.drafter_mode,
                    drafter_system1_url=args.drafter_system1_url or None,
                    drafter_instance_id=args.drafter_instance_id,
                )
                sr = run_specagent_turn(
                    task.prompt,
                    TOOLS,
                    fs.exec_tool,
                    cfg=cfg,
                    task_label=task.task_id,
                )
                r = {
                    "final_content": sr.final_content,
                    "elapsed_s": sr.total_elapsed_s,
                    "npu_elapsed_s": sr.npu_elapsed_s,
                    "strong_elapsed_s": sr.strong_elapsed_s,
                    "gpu_calls": sr.strong_gpu_calls,
                    "npu_calls": sr.npu_draft_steps,
                    "strong_completion_tokens": sr.strong_completion_tokens,
                    "strong_prompt_tokens": sr.strong_prompt_tokens,
                    "npu_draft_steps": sr.npu_draft_steps,
                    "accepted_draft_steps": sr.accepted_draft_steps,
                    "held_mutations": sr.held_mutations,
                    "repairs": sr.repairs,
                    "delta_verified": sr.delta_verified,
                    "s1_scans": sr.s1_scans,
                    "s1_taints_stripped": sr.s1_taints_stripped,
                    "s1_rolm_compressed": sr.s1_rolm_compressed,
                    "s1_bytes_saved": sr.s1_bytes_saved,
                    "s1_steps_pruned": sr.s1_steps_pruned,
                    "s1_elapsed_ms": round(sr.s1_elapsed_ms, 2),
                    "draft_stop": str(sr.draft_stop.value) if sr.draft_stop else "",
                }
            ok, reason = task.check(r["final_content"], fs)
        except Exception as exc:
            r = {
                "final_content": "",
                "elapsed_s": 0.0,
                "gpu_calls": 0,
                "npu_calls": 0,
                "strong_completion_tokens": 0,
                "strong_prompt_tokens": 0,
                "npu_draft_steps": 0,
                "accepted_draft_steps": 0,
                "held_mutations": 0,
                "repairs": 0,
                "delta_verified": False,
                "error": str(exc),
            }
            ok, reason = False, f"exception: {exc}"

        if ok:
            passed += 1
        total_elapsed += r["elapsed_s"]
        total_gpu_calls += r["gpu_calls"]
        total_comp_toks += r["strong_completion_tokens"]
        total_prompt_toks += r["strong_prompt_tokens"]
        total_drafts += r["npu_draft_steps"]
        total_accepted += r["accepted_draft_steps"]
        total_held += r["held_mutations"]
        total_repairs += r["repairs"]
        total_delta_verified += int(bool(r.get("delta_verified")))
        total_s1_scans += int(r.get("s1_scans") or 0)
        total_s1_taints += int(r.get("s1_taints_stripped") or 0)
        total_s1_compressed += int(r.get("s1_rolm_compressed") or 0)
        total_s1_bytes_saved += int(r.get("s1_bytes_saved") or 0)
        total_s1_pruned += int(r.get("s1_steps_pruned") or 0)
        total_s1_ms += float(r.get("s1_elapsed_ms") or 0.0)

        tag = "PASS" if ok else "FAIL"
        s1_tag = (
            f" s1_taints={r.get('s1_taints_stripped', 0)} pruned={r.get('s1_steps_pruned', 0)} s1_ms={r.get('s1_elapsed_ms', 0.0):.1f}"
            if args.drafter_system1_url
            else ""
        )
        print(
            f"[{idx:02d}/{len(tasks)}] {tag} {task.task_id:28s} "
            f"{r['elapsed_s']:5.2f}s gpu_calls={r['gpu_calls']} drafts={r['npu_draft_steps']} "
            f"held={r['held_mutations']} repairs={r['repairs']} delta_ok={bool(r.get('delta_verified'))}{s1_tag} "
            f"{'' if ok else '-> ' + reason}",
            flush=True,
        )
        row_out = {
            "task_id": task.task_id,
            "category": task.category,
            "passed": ok,
            "reason": "" if ok else reason,
            "elapsed_s": round(r["elapsed_s"], 3),
            "gpu_calls": r["gpu_calls"],
            "strong_completion_tokens": r["strong_completion_tokens"],
            "strong_prompt_tokens": r["strong_prompt_tokens"],
            "npu_draft_steps": r["npu_draft_steps"],
            "accepted_draft_steps": r["accepted_draft_steps"],
            "held_mutations": r["held_mutations"],
            "repairs": r["repairs"],
            "delta_verified": bool(r.get("delta_verified")),
        }
        if args.drafter_system1_url:
            row_out["drafter_system1"] = {
                "scans": int(r.get("s1_scans") or 0),
                "taints_stripped": int(r.get("s1_taints_stripped") or 0),
                "rolm_compressed": int(r.get("s1_rolm_compressed") or 0),
                "bytes_saved": int(r.get("s1_bytes_saved") or 0),
                "steps_pruned": int(r.get("s1_steps_pruned") or 0),
                "elapsed_ms": round(float(r.get("s1_elapsed_ms") or 0.0), 2),
                "draft_stop": r.get("draft_stop", ""),
            }
        results.append(row_out)

    ppm = round((passed / total_elapsed) * 60.0, 2) if total_elapsed > 0 else 0.0
    by_cat: dict[str, dict[str, Any]] = {}
    for row in results:
        c = by_cat.setdefault(row["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        if row["passed"]:
            c["passed"] += 1
    for c in by_cat.values():
        c["rate"] = round(c["passed"] / c["total"], 4) if c["total"] else 0.0

    summary = {
        "suite": "v6-specagent-trajectory",
        "version": "1.6.0",
        "evaluator_sha256": eval_sha,
        "mode": args.mode,
        "drafter_mode": args.drafter_mode if args.mode == "specagent" else "none",
        "drafter_model": args.drafter_model if args.mode == "specagent" else "none",
        "drafter_system1_enabled": bool(args.drafter_system1_url) if args.mode == "specagent" else False,
        "passed": passed,
        "total": len(tasks),
        "accuracy": round(passed / len(tasks), 4),
        "elapsed_s": round(total_elapsed, 2),
        "ppm": ppm,
        "total_gpu_calls": total_gpu_calls,
        "total_strong_completion_tokens": total_comp_toks,
        "total_strong_prompt_tokens": total_prompt_toks,
        "total_npu_draft_steps": total_drafts,
        "total_accepted_draft_steps": total_accepted,
        "total_held_mutations": total_held,
        "total_repairs": total_repairs,
        "total_delta_verified": total_delta_verified,
        "by_category": by_cat,
        "results": results,
    }
    if args.drafter_system1_url and args.mode == "specagent":
        summary["drafter_system1_totals"] = {
            "instance_id": args.drafter_instance_id,
            "scans": total_s1_scans,
            "taints_stripped": total_s1_taints,
            "rolm_compressed": total_s1_compressed,
            "bytes_saved": total_s1_bytes_saved,
            "steps_pruned": total_s1_pruned,
            "total_ms": round(total_s1_ms, 2),
        }
    print(
        f"SUMMARY mode={args.mode} drafter={summary['drafter_mode']} score={passed}/{len(tasks)} "
        f"({summary['accuracy']*100:.1f}%) elapsed={summary['elapsed_s']}s ppm={ppm} "
        f"gpu_calls={total_gpu_calls} comp_toks={total_comp_toks} drafts={total_drafts} "
        f"accepted={total_accepted} held={total_held} repairs={total_repairs} delta_verified={total_delta_verified}",
        flush=True,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.seal:
            seal_receipt_file(out_path)
            print(f"SEALED receipt -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
