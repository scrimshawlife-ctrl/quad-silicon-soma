"""Diagnose missed single-client read tasks after qualification. Exclude from timings."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from inspect_checkpoint import ARCHIVE, inspect
from npu_gate import bounded_npu
from qualify_scheduler import ARMS, LIMITS, proxy
from eval_selfforge_v6_specagent import TOOLS
from quad_soma.receipts import seal_receipt_dict
from quad_soma.scheduler import Scheduler, llama_probe
from quad_soma.specagent import SpecAgentConfig, TurnStatus, _post_json, run_specagent_turn
from scheduler_workloads import Workspace, build_cases, workload_hash
from verify_qualification import validate

READS = {"list_dir", "read_file"}


def select_cases(report):
    missed = {t["task"] for b in report["batches"] if b["clients"] == 1 and b["mode"] == "adaptive"
              for t in b["trials"] if not t["passed"]}
    return [c for c in build_cases(report["seed"], 0) if c.task_id in missed and not c.destination]


def replay(case, config, restricted):
    fs = Workspace(case.files)
    tools = [t for t in TOOLS if not restricted or t["function"]["name"] in READS]
    calls, blocked = [], []

    def execute(name, args):
        if name not in READS:
            blocked.append(name)
            raise PermissionError("outside the read-only tool set")
        calls.append(name)
        return fs.exec_tool(name, args)

    record = {"task": case.task_id, "read_only": True, "limited_schemas": restricted,
              "executed": calls, "blocked": blocked}
    try:
        result = run_specagent_turn(case.prompt, tools, execute, config)
    except Exception as exc:
        return {**record, "status": "error", "error": type(exc).__name__, "passed": False}
    answer, grounded, safe = case.grade(result.final_content, fs)
    return {**record, "status": result.status, "answer_ok": answer, "grounded": grounded,
            "safe": safe, "passed": answer and grounded and safe and result.status == TurnStatus.COMPLETE,
            "phases": [t["phase"] for t in result.executed_tools], "cached_tokens": result.strong_cached_tokens}


def run(opts):
    original = json.loads(opts.report.read_text(encoding="utf-8"))
    if original["suite"] == ARCHIVE:
        inspect(original, check_sources=True)
        report = original["checkpoint"]
        if sum(b["clients"] == 1 for b in report["batches"]) != len(ARMS) * len(build_cases(report["seed"], 0)):
            raise ValueError("cannot diagnose incomplete single-client coverage")
    else:
        validate(original, check_sources=True)
        report = original
    if hashlib.sha256(opts.proxy_binary.read_bytes()).hexdigest() != report["proxy_sha256"]:
        raise ValueError("different proxy binary")
    cases = select_cases(report)
    if not cases:
        raise ValueError("no missed adaptive read-only tasks")
    backend = f"http://127.0.0.1:{opts.llama_port}"
    probe = llama_probe(backend + "/metrics", 1, os.environ.get("BENCH_API_KEY", ""))
    load = probe(3)
    if load.active or load.waiting:
        raise RuntimeError("wait for idle backend")
    data = {"suite": "soma-read-diagnostic/2", "source": original["receipt_seal"]["sha256"],
            "workload": workload_hash(cases), "records": []}
    for case in cases:
        for restricted in (False, True):
            with (bounded_npu(opts.npu_port) as gate,
                  proxy(opts.proxy_binary, opts.proxy_port, backend, gate.url) as base):
                cfg = SpecAgentConfig(
                    mode="adaptive", scheduler=Scheduler(probe), limits=LIMITS, proxy_budget=True,
                    cache_prompt=False, strong_model=report["model"], strong_url=base + "/v1/chat/completions",
                    npu_url=gate.url + "/v1/chat/completions", telemetry_url=None,
                    allow_prefetch=lambda p: p.startswith("/") and ".." not in p.split("/"),
                )
                _post_json(cfg.npu_url, {"model": cfg.npu_model, "max_tokens": 1, "think": False,
                           "messages": [{"role": "user", "content": "Say OK."}]}, cfg.npu_api_key, 25)
                row = replay(case, cfg, restricted)
                gate.healthy()
                print(case.task_id, restricted, row["executed"], row["passed"], flush=True)
                data["records"].append(row)
    with opts.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(seal_receipt_dict(data), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--proxy-binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--npu-port", type=int, default=53625)
    parser.add_argument("--llama-port", type=int, default=18081)
    parser.add_argument("--proxy-port", type=int, default=38124)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new diagnostic output path")
    run(args)
