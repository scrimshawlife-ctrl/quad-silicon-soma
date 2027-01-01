"""Matched v6 trials on three dedicated local proxy ports and one llama.cpp server."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_selfforge_v6_specagent import TOOLS, SimFS, build_tasks
from quad_soma.budget import Limits
from quad_soma.receipts import seal_receipt_dict
from quad_soma.scheduler import Scheduler, _NoRedirect, llama_probe
from quad_soma.specagent import SpecAgentConfig, ToolPermissions, TurnStatus, run_specagent_turn

MODES = ("strong-only", "specagent", "adaptive")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def fetch(url, key=""):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with OPENER.open(req, timeout=5) as resp:
        return resp.read().decode("utf-8")


def counters(url, key=""):
    wanted = {"llamacpp:tokens_predicted_total", "llamacpp:n_decode_total",
              "quad_turns_total", "quad_immune_scans_total", "quad_immune_cache_hits_total",
              "quad_rolm_routed_messages_total"}
    return {p[0]: int(float(p[1])) for line in fetch(url + "/metrics", key).splitlines()
            if len(p := line.split()) == 2 and p[0] in wanted}


def trial(task, cfg, delay):
    time.sleep(delay)
    fs = SimFS(dict(task.files))
    start = time.perf_counter()
    try:
        # The v6 write tasks explicitly request a write. Other categories,
        # including documents with embedded instructions, get reads only.
        tools = [t for t in TOOLS if t["function"]["name"] in ("read_file", "list_dir", "write_file")]
        scope = None if task.category == "read_then_write_barrier" else ToolPermissions()
        res = run_specagent_turn(task.prompt, tools, fs.exec_tool, cfg, permissions=scope)
        passed, _ = task.check(res.final_content, fs)
        return {
            "task": task.task_id, "category": task.category, "elapsed_s": round(res.total_elapsed_s, 5),
            "passed": bool(passed and res.status == TurnStatus.COMPLETE),
            "status": res.status, "exhausted_by": res.exhausted_by, "plan": asdict(res.schedule),
            "strong_calls": res.strong_gpu_calls, "draft_requests": res.draft_requests,
            "prefetched_reads": res.prefetched_reads, "delta_verified": res.delta_verified,
            "delta_corrected": any(t.get("corrected") for t in res.trace if t["phase"] == "ranked_change"),
            "draft_stop": res.draft_stop, "accepted_reads": res.accepted_draft_steps,
            "completion_tokens": res.strong_completion_tokens, "strong_s": round(res.strong_elapsed_s, 5),
            "draft_s": round(res.npu_elapsed_s, 5), "usage": res.budget_usage,
        }
    except Exception as exc:
        # Keep failures in the denominator. Never include prompts, auth or raw errors.
        return {"task": task.task_id, "category": task.category, "passed": False, "status": "error",
                "error_class": type(exc).__name__, "elapsed_s": round(time.perf_counter() - start, 5)}


def summarize(batches):
    rows = [r for b in batches for r in b["trials"]]
    elapsed = sorted(r["elapsed_s"] for r in rows)
    passed = sum(r["passed"] for r in rows)
    wall = sum(b["wall_s"] for b in batches)
    # An exception can preclude a trajectory result after several strong calls.
    # Count every accepted proxy turn, including those in a failed block.
    deltas = Counter()
    for b in batches:
        deltas.update(b["delta"])
    complete_rows = all(r["status"] == "complete" for r in rows)
    return {
        "passed": passed, "total": len(rows), "wall_s": round(wall, 3),
        "p50_s": round(statistics.median(elapsed), 3), "p95_s": round(elapsed[math.ceil(.95 * len(rows))-1], 3),
        "correct_per_min": round(60 * passed / wall, 3),
        "strong_requests": sum(b["delta"]["quad_turns_total"] for b in batches),
        "draft_requests": sum(r["draft_requests"] for r in rows) if complete_rows else None,
        "drafted_turns": sum(r["draft_requests"] > 0 for r in rows) if complete_rows else None,
        "strong_completion_tokens": sum(r["completion_tokens"] for r in rows) if complete_rows else None,
        "reasons": dict(Counter(r.get("plan", {}).get("reason", "error") for r in rows)),
        "incomplete": sum(r["status"] != "complete" for r in rows),
        "failed_tasks": [r["task"] for r in rows if not r["passed"]],
        "counter_deltas": dict(deltas),
    }


def run(args):
    key = os.environ.get("BENCH_API_KEY", "")
    base = f"http://127.0.0.1:{args.llama_port}"
    props = json.loads(fetch(base + "/props", key))
    slots = int(props["total_slots"])
    pressure = llama_probe(base + "/metrics", slots, key)
    if pressure(3).active or pressure(3).waiting:
        raise RuntimeError("Wait for an idle model before this benchmark")
    tasks = build_tasks()
    rng = random.Random(args.seed)
    rng.shuffle(tasks)
    limits = Limits(timeout_s=args.timeout)
    proxies = {mode: f"http://127.0.0.1:{args.proxy_port+i}" for i, mode in enumerate(MODES)}
    configs = {mode: SpecAgentConfig(
        # Only SimFS is bound here. It has no access to the host filesystem.
        allow_prefetch=lambda path: path.startswith("/") and ".." not in path.split("/"),
        mode=mode, limits=limits, scheduler=Scheduler(pressure), proxy_budget=True,
        strong_url=proxy + "/v1/chat/completions", strong_model=args.model,
        npu_url=f"http://127.0.0.1:{args.npu_port}/v1/chat/completions", telemetry_url=None,
    ) for mode, proxy in proxies.items()}
    for mode, cfg in configs.items():
        fs = SimFS({"/proj/warm.txt": "Larch"})
        warm = run_specagent_turn("Read /proj/warm.txt and return the word it contains.", TOOLS, fs.exec_tool, cfg,
                                   permissions=ToolPermissions())
        if "larch" not in warm.final_content.lower() or warm.draft_stop == "error":
            raise RuntimeError(f"{mode} failed the warm-up")
        if mode == "specagent" and not warm.accepted_draft_steps:
            raise RuntimeError("NPU draft did not return a grounded warm-up read")
    source = Path(__file__).resolve().parents[1] / "src" / "quad_soma"
    measured = [Path(__file__), *(source / f"{n}.py" for n in
                  ("budget", "evidence", "read_plan", "scheduler", "specagent", "tool_schema"))]
    meta = {
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                          for p in measured},
        "suite": "soma-scheduler-v6/1", "started_utc": datetime.now(timezone.utc).isoformat(),
        "system": platform.system(), "python": platform.python_version(),
        "server_build": props.get("build_info"), "model": args.model, "slots": slots, "seed": args.seed,
        "proxy_sha256": hashlib.sha256(args.proxy_binary.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).with_name("eval_selfforge_v6_specagent.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "limits": asdict(limits), "paired_stagger_s": .125, "repeats": args.repeats,
        "drafter": configs["specagent"].npu_model, "batches": [],
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        for repeat in range(args.repeats):
            for width in (1, 2):
                for i in range(0, len(tasks), width):
                    offset = (i // width + repeat) % len(MODES)
                    for mode in MODES[offset:] + MODES[:offset]:
                        # Rotate order per matched block. Cold proxy caches stay isolated by mode.
                        def snapshot():
                            return {**counters(base, key), **counters(proxies[mode])}
                        before = snapshot()
                        start = time.perf_counter()
                        futures = [pool.submit(trial, t, configs[mode], j * .125)
                                   for j, t in enumerate(tasks[i:i+width])]
                        rows = [f.result() for f in futures]
                        wall = time.perf_counter() - start
                        after = snapshot()
                        batch = {"mode": mode, "clients": width, "repeat": repeat, "block": i // width,
                                 "trials": rows, "wall_s": round(wall, 5),
                                 "delta": {k: after[k]-v for k, v in before.items()}}
                        meta["batches"].append(batch)
                        print(width, mode, round(wall, 2), [(r["task"], r["passed"],
                              r.get("plan", {}).get("reason"), r.get("draft_stop")) for r in rows], flush=True)
                        args.out.with_suffix(".partial").write_text(json.dumps(meta), encoding="utf-8")
    meta["summaries"] = {f"{width}/{mode}": summarize([b for b in meta["batches"]
                         if b["mode"] == mode and b["clients"] == width])
                         for width in (1, 2) for mode in MODES}
    args.out.write_text(json.dumps(seal_receipt_dict(meta), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta["summaries"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy-port", type=int, default=38120, help="First of three consecutive Soma ports")
    parser.add_argument("--proxy-binary", required=True, type=Path)
    parser.add_argument("--npu-port", type=int, default=53625)
    parser.add_argument("--llama-port", type=int, default=18081)
    parser.add_argument("--model", default="selfforge-35b")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    if opts.repeats < 1 or opts.out.exists():
        parser.error("use a new output path and a positive repeat count")
    run(opts)
