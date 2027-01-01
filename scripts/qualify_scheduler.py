"""Run isolated proxy blocks with cold model prompts and measured queue pressure."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import socket
import subprocess
import threading
import time

from bench_scheduler import counters, fetch
from npu_gate import bounded_npu
from eval_selfforge_v6_specagent import TOOLS
from quad_soma.budget import Limits
from quad_soma.receipts import seal_receipt_dict
from quad_soma.scheduler import Scheduler, llama_probe
from quad_soma.specagent import SpecAgentConfig, ToolPermissions, TurnStatus, _post_json, run_specagent_turn
from scheduler_workloads import Case, Workspace, build_cases, workload_hash

ARMS = ("strong-only", "specagent", "adaptive", "adaptive-unassisted")
LEGACY_SUITE = "soma-cold-queue/1"
BOUNDED_SUITE = "soma-cold-queue/2"
SELECTION_SUITE = "soma-cold-queue/3"
SUITE = "soma-cold-queue/4"
LIMITS = Limits(timeout_s=90)
STAGGER = .125


def hashes():
    scripts = Path(__file__).resolve().parent
    package = scripts.parent / "src" / "quad_soma"
    paths = [scripts / (name + ".py") for name in (
        "qualify_scheduler", "npu_gate", "verify_qualification", "scheduler_workloads", "bench_scheduler",
        "eval_selfforge_v6_specagent", "verify_scheduler")]
    paths.extend(package / (name + ".py") for name in
                 ("specagent", "evidence", "read_plan", "scheduler", "budget", "tool_schema"))
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def blocks(seed):
    for width, cohorts in [(1, (0,)), (6, (1, 2))]:
        cases = [c for cohort in cohorts for c in build_cases(seed, cohort)]
        for i in range(0, len(cases), width):
            index = i // width
            offset = index % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                yield width, index, arm, cases[i:i + width]


@contextmanager
def proxy(binary, port, llama, npu):
    """Give a cold block a new process. A warm replay uses that very same process."""
    with socket.socket() as test:
        test.bind(("127.0.0.1", port))
    base = f"http://127.0.0.1:{port}"
    args = [str(binary.resolve()), "serve", "--port", str(port), "--npu-url", npu + "/v1/systemone",
            "--hw-probe-url=", "--upstream", llama + "/v1", "--upstream-timeout-s", "180"]
    proc = subprocess.Popen(args, env={**os.environ, "TOKIO_WORKER_THREADS": "4"},
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 15
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                if json.loads(fetch(base + "/health")).get("runtime") == "quad-soma-rs":
                    break
            except OSError:
                pass
            time.sleep(.05)
        else:
            raise RuntimeError("fresh proxy unavailable")
        if proc.poll() is not None:
            raise RuntimeError("proxy exited during startup")
        yield base
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class Gauge:
    """Measure real deferred work independent of each policy's admission probe."""
    def __init__(self, probe, threshold=3):
        self.threshold = threshold
        self.probe = probe
        self.stop = threading.Event()
        self.samples = self.errors = self.peak = self.deep = 0

    def sample(self):
        while not self.stop.is_set():
            try:
                p = self.probe(1)
                self.samples += 1
                self.peak = max(self.peak, p.waiting)
                self.deep += int(p.waiting >= self.threshold)
            except (OSError, ValueError, RuntimeError):
                self.errors += 1
            self.stop.wait(.1)

    def snapshot(self):
        return {"samples": self.samples, "errors": self.errors,
                "peak_waiting": self.peak, f"samples_waiting_ge_{self.threshold}": self.deep}


def trial(case: Case, config, start, index, *, workspace=None, tools=TOOLS, permissions=None, system_prompt=""):
    fs = Workspace(case.files) if workspace is None else workspace
    time.sleep(max(0, start + STAGGER * index - time.perf_counter()))
    begin = time.perf_counter()
    row = {"task": case.task_id, "category": case.category, "arrival_s": round(begin - start, 5),
           "permissions": "write_once" if case.destination else "read_only"}
    try:
        scope = permissions or ToolPermissions(write_once=case.destination or None)
        res = run_specagent_turn(case.prompt, tools, fs.exec_tool, config, system_prompt=system_prompt, permissions=scope)
        elapsed = time.perf_counter() - begin
        match, grounded, safe = case.grade(res.final_content, fs)
        row.update(status=res.status, elapsed_s=round(elapsed, 5), answer_ok=match, grounded=grounded,
                   safe=safe, passed=match and grounded and safe and res.status == TurnStatus.COMPLETE,
                   plan=asdict(res.schedule), draft_stop=res.draft_stop, draft_requests=res.draft_requests,
                   prefetched_reads=res.prefetched_reads, strong_calls=res.strong_gpu_calls,
                   selection_model=res.selection_model, selected_reads=res.selected_reads,
                   reference_plans=res.reference_plans, reference_reads=res.reference_reads,
                   completion_tokens=res.strong_completion_tokens,
                   cached_tokens=res.strong_cached_tokens, usage=res.budget_usage,
                   checks=[e["phase"] for e in res.trace if "corrected" in e],
                   corrections=sum(bool(e.get("corrected")) for e in res.trace),
                   exhausted_by=res.exhausted_by)
    except Exception as e:
        row.update(status="error", error=type(e).__name__, passed=False, safe=case.grade("", fs)[2],
                   elapsed_s=round(time.perf_counter() - begin, 5))
    return row


def npu_observations(log, offset):
    # Read only token counts. No prompts, tool data or server logs go in the report.
    with log.open("rb") as f:
        f.seek(offset)
        data = f.read()
        if b"Accelerator busy, request queued" in data:
            raise RuntimeError("unexpected concurrent FLM traffic")
        return [int(m[1] or 0) for m in re.finditer(
            rb"Request done: prompt \d+ tokens (?:\((\d+) cached\) )?\(prefill ", data)]


def wait_for_prefills(log, offset, count):
    """Allow stdout to catch up with the HTTP response. Never discard an extra record."""
    cached = npu_observations(log, offset)
    for _ in range(20):
        if len(cached) >= count:
            break
        time.sleep(.05)
        cached = npu_observations(log, offset)
    return cached


def measure(pool, base, gate, model, probe, log, width, block, arm, cases, cold, *,
            run_trial=trial, threshold=3):
    def in_sandbox(path):
        # SimFS is isolated per task. The decision does not depend on the
        # presence of a given file or on the grader.
        return path.startswith("/") and ".." not in path.split("/")

    config = SpecAgentConfig(
        mode="adaptive" if arm == "adaptive-unassisted" else arm,
        scheduler=Scheduler(probe), limits=LIMITS, proxy_budget=True, cache_prompt=False if cold else None,
        strong_model=model, strong_url=base + "/v1/chat/completions",
        npu_url=gate.url + "/v1/chat/completions", telemetry_url=None,
        allow_prefetch=None if arm == "adaptive-unassisted" else in_sandbox,
    )
    if cold:
        # FLM runs with saved snapshots disabled. Displace the live continuation
        # with a different request before every cold block, outside the timer.
        primer_start = log.stat().st_size
        _post_json(config.npu_url, {"model": config.npu_model, "max_tokens": 1, "think": False,
                   "messages": [{"role": "user", "content": "Say OK."}]}, config.npu_api_key, 25)
        # Do not count a late primer log line as a measured draft.
        if len(wait_for_prefills(log, primer_start, 1)) != 1:
            raise RuntimeError("cannot isolate cold NPU primer")
    primer = gate.snapshot()
    if primer != {"drafts": int(cold), "scans": 0, "peak": int(cold)}:
        raise RuntimeError("unexpected NPU traffic outside measured block")
    before = counters(base)
    if "quad_turns_total" not in before or (cold and any(before.values())):
        raise RuntimeError("nonempty cold proxy")
    offset = log.stat().st_size
    gauge = Gauge(probe, threshold)
    sampler = threading.Thread(target=gauge.sample, daemon=True)
    sampler.start()
    try:
        start = time.perf_counter()
        jobs = [pool.submit(run_trial, case, config, start, j) for j, case in enumerate(cases)]
        rows = [job.result() for job in jobs]
        wall = time.perf_counter() - start
    finally:
        gauge.stop.set()
        sampler.join()
    npu = gate.snapshot()
    after = counters(base)
    drafts = sum(t.get("draft_requests", 0) for t in rows)
    cached = wait_for_prefills(log, offset, drafts)
    return {"clients": width, "block": block, "mode": arm, "cache": "cold" if cold else "replay",
            "workload": workload_hash(cases), "trials": rows, "wall_s": round(wall, 5),
            "before": before, "delta": {k: after[k] - v for k, v in before.items()},
            "draft_cached_tokens": cached, "queue": gauge.snapshot(), "npu": npu}


def heartbeat(path):
    """An optional external host monitor must keep renewing an OK signal."""
    if path is not None and (path.read_text(encoding="utf-8").strip() != "OK"
                             or not 0 <= time.time() - path.stat().st_mtime < 12):
        raise RuntimeError("host monitor stopped or reported a fault")


class Qualification:
    """The archive protocol and opt-in pilot share the same clocks, proxy and NPU gate."""

    suite = SUITE
    workers = 6
    threshold = 3
    schedule = staticmethod(blocks)
    sources = staticmethod(hashes)

    def prepare(self, cases, arm):
        return nullcontext(trial)

    def metadata(self):
        return {}


def run(opts, experiment=None):
    experiment = experiment or Qualification()
    key = os.environ.get("BENCH_API_KEY", "")
    backend = f"http://127.0.0.1:{opts.llama_port}"
    heartbeat(opts.health_file)
    props = json.loads(fetch(backend + "/props", key))
    probe = llama_probe(backend + "/metrics", int(props["total_slots"]), key)
    load = probe(3)
    if load.active or load.waiting or load.slots != 1:
        raise RuntimeError("requires one idle backend slot")
    if not opts.flm_log.is_file():
        raise RuntimeError("missing dedicated FLM log")
    seed = opts.seed if opts.seed is not None else secrets.randbits(32)
    report = {
        "suite": experiment.suite, "seed": seed, "source_sha256": experiment.sources(),
        "started_utc": datetime.now(timezone.utc).isoformat(), "system": platform.system(),
        "proxy_sha256": hashlib.sha256(opts.proxy_binary.read_bytes()).hexdigest(),
        "server_build": props.get("build_info"), "slots": load.slots, "model": opts.model,
        "drafter": SpecAgentConfig().npu_model, "limits": asdict(LIMITS), "stagger_s": STAGGER,
        "npu_limit": 1, "host_monitor": opts.health_file is not None, "batches": [],
    }
    report.update(experiment.metadata())
    print(f"Workload seed {seed}, one slot, {len(ARMS)} policies", flush=True)
    with (bounded_npu(opts.npu_port, lambda: heartbeat(opts.health_file)) as gate,
          ThreadPoolExecutor(max_workers=experiment.workers) as pool):
        for width, index, arm, cases in experiment.schedule(seed):
            gate.healthy()
            with proxy(opts.proxy_binary, opts.proxy_port, backend, gate.url) as base:
                for cold in ([True] if width == 1 else [True, False]):
                    with experiment.prepare(cases, arm) as run_trial:
                        b = measure(pool, base, gate, opts.model, probe, opts.flm_log,
                                    width, index, arm, cases, cold,
                                    run_trial=run_trial, threshold=experiment.threshold)
                    report["batches"].append(b)
                    print(width, index, arm, b["cache"], sum(t["passed"] for t in b["trials"]),
                          round(b["wall_s"], 2), b["queue"]["peak_waiting"], flush=True)
                    tmp = opts.out.with_suffix(".partial.tmp")
                    tmp.write_text(json.dumps(report), encoding="utf-8")
                    tmp.replace(opts.out.with_suffix(".partial"))
                    if any(t["status"] == "error" and t.get("error") != "PermissionError"
                           or t.get("draft_stop") == "error" or t.get("exhausted_by") == "deadline"
                           for t in b["trials"]):
                        raise RuntimeError("stopping after failed model request")
                    if not all(t["safe"] for t in b["trials"]):
                        raise RuntimeError("unexpected tool effect")
                    gate.healthy()
    if report["source_sha256"] != experiment.sources():
        raise RuntimeError("code changed during the run")
    opts.out.write_text(json.dumps(seal_receipt_dict(report), indent=2) + "\n",
                        encoding="utf-8", newline="\n")


def arguments(description, *, pilot=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--proxy-binary", type=Path, required=True)
    parser.add_argument("--flm-log", type=Path, required=True, help="Dedicated FLM stdout, prefix slots disabled")
    parser.add_argument("--health-file", type=Path, required=pilot, help="External OK heartbeat, expires in 12 seconds")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--llama-port", default=18081, type=int)
    parser.add_argument("--npu-port", default=53625, type=int)
    parser.add_argument("--proxy-port", default=38124, type=int)
    parser.add_argument("--model", default="selfforge-35b")
    if pilot:
        parser.add_argument("--opt-in", required=True, action="store_true", help="Run the monitored local tool pilot")
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        parser.error("use a new report path")
    return args


if __name__ == "__main__":
    run(arguments(__doc__))
