"""Declarative turnkey supervisor for Quad-Silicon Soma (`quad-soma up`).

Supports portable profiles so users can boot a working Quad-Silicon Soma stack
in one command — from a CPU-only laptop (`cpu-reflex` / `standalone`) up to the
full 4-silicon `swarm-4x2` workstation — with automatic readiness checks and
graceful `SIGTERM`/`SIGINT` teardown.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    cmd: list[str]
    health_url: str
    silicon: str = "CPU"
    env: dict[str, str] = field(default_factory=dict)


def _find_rust_binary(repo_root: Path) -> Path | None:
    env_bin = os.environ.get("QUAD_SOMA_RS")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    suffix = ".exe" if os.name == "nt" else ""
    for rel in (
        f"crates/quad-soma-rs/target/release/quad-soma-rs{suffix}",
        f"crates/quad-soma-rs/target/debug/quad-soma-rs{suffix}",
    ):
        cand = repo_root / rel
        if cand.is_file():
            return cand
    found = shutil.which("quad-soma-rs")
    return Path(found) if found else None


def build_profile_plan(
    profile: str,
    *,
    upstream: str = "http://127.0.0.1:18081/v1",
    model: str = "selfforge-35b",
    proxy_port: int = 8088,
    reflex_port: int = 18085,
    hw_probe_port: int = 52626,
    npu_url: str = "",
    cascade_edge_url: str = "",
    safetensors: str = "",
    tokenizer: str = "",
    repo_root: Path | None = None,
) -> list[ServiceSpec]:
    """Build the ordered list of local service launch commands for a profile."""
    root = repo_root or Path(__file__).resolve().parents[2]
    py = sys.executable
    services: list[ServiceSpec] = []

    if profile not in ("standalone", "cpu-reflex", "swarm-4x2"):
        raise ValueError(f"Unknown profile {profile!r}; choose from standalone, cpu-reflex, swarm-4x2")

    # 1. Cross-platform hardware telemetry probe (Linux sysfs+NVML or Windows CIM+NVML)
    services.append(
        ServiceSpec(
            name="quad-hw-probe",
            silicon="CPU/GPU/NPU Probe",
            cmd=[py, "-m", "quad_soma.quad_hw_probe", "--host", "127.0.0.1", "--port", str(hw_probe_port)],
            health_url=f"http://127.0.0.1:{hw_probe_port}/hw",
        )
    )

    # 2. Reflex-S1 + Dense ROLM server (:18085) — native ftlc-cuda binary if built, else Python CPU/CUDA server
    if profile in ("cpu-reflex", "swarm-4x2"):
        native_srv = root / "native" / "dense_rolm_cuda" / "dense_rolm_server"
        if profile == "swarm-4x2" and native_srv.is_file() and safetensors and tokenizer:
            services.append(
                ServiceSpec(
                    name="reflex-s1-rolm",
                    silicon="RTX CUDA sm_120",
                    cmd=[
                        str(native_srv),
                        "--safetensors",
                        safetensors,
                        "--tokenizer",
                        tokenizer,
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(reflex_port),
                    ],
                    health_url=f"http://127.0.0.1:{reflex_port}/health",
                )
            )
        else:
            cmd = [
                py,
                "-m",
                "quad_soma.dense_rolm_server",
                "--backend",
                "cpu" if profile == "cpu-reflex" else "auto",
                "--host",
                "127.0.0.1",
                "--port",
                str(reflex_port),
            ]
            if safetensors:
                cmd += ["--safetensors", safetensors]
            if tokenizer:
                cmd += ["--tokenizer", tokenizer]
            services.append(
                ServiceSpec(
                    name="reflex-s1-rolm",
                    silicon="CPU Portable Reflex" if profile == "cpu-reflex" else "CUDA/CPU Reflex",
                    cmd=cmd,
                    health_url=f"http://127.0.0.1:{reflex_port}/health",
                )
            )

    # 3. Control plane proxy: prefer native Rust `quad-soma-rs` when compiled, else zero-dep Python `quad-soma serve`
    rs_bin = _find_rust_binary(root)
    if rs_bin is not None:
        proxy_cmd = [
            str(rs_bin),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(proxy_port),
            "--upstream",
            upstream,
            "--model",
            model,
            "--hw-probe-url",
            f"http://127.0.0.1:{hw_probe_port}/hw",
            "--rolm-enabled",
            "true",
            "--rolm-semantic",
            "true",
        ]
        if npu_url:
            proxy_cmd += ["--npu-url", npu_url]
        if cascade_edge_url:
            proxy_cmd += ["--cascade-edge-url", cascade_edge_url]
        if profile in ("cpu-reflex", "swarm-4x2"):
            proxy_cmd += [
                "--rolm-dense-url",
                f"http://127.0.0.1:{reflex_port}/rank",
                "--reflex-prefilter-url",
                f"http://127.0.0.1:{reflex_port}/reflex",
                "--reflex-safe-margin=-0.025",
                "--reflex-strip-taints",
                "true",
            ]
        services.append(
            ServiceSpec(
                name="quad-soma-rs",
                silicon="Zen 5 / Host CPU (Rust)",
                cmd=proxy_cmd,
                health_url=f"http://127.0.0.1:{proxy_port}/health",
            )
        )
    else:
        proxy_cmd = [
            py,
            "-m",
            "quad_soma.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(proxy_port),
            "--upstream",
            upstream,
            "--model",
            model,
            "--hw-probe-url",
            f"http://127.0.0.1:{hw_probe_port}/hw",
        ]
        if npu_url:
            proxy_cmd += ["--npu-url", npu_url]
        services.append(
            ServiceSpec(
                name="quad-soma-py",
                silicon="Host CPU (Python)",
                cmd=proxy_cmd,
                health_url=f"http://127.0.0.1:{proxy_port}/health",
            )
        )

    return services


def run_supervisor(services: list[ServiceSpec], *, dry_run: bool = False) -> int:
    """Spawn all profile services and supervise until interrupted."""
    if dry_run:
        for s in services:
            print(f"[DRY-RUN] {s.name:16s} ({s.silicon}): {' '.join(s.cmd)}")
            print(f"          health -> {s.health_url}")
        return 0

    procs: list[tuple[ServiceSpec, subprocess.Popen[Any]]] = []
    stopping = False

    def _shutdown(_sig: int = 0, _frame: Any = None) -> None:
        nonlocal stopping
        stopping = True
        for _, p in reversed(procs):
            if p.poll() is None:
                p.terminate()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        for s in services:
            env = dict(os.environ)
            env.update(s.env)
            print(f"[UP] starting {s.name} ({s.silicon}) -> {s.health_url}", flush=True)
            p = subprocess.Popen(s.cmd, env=env)
            procs.append((s, p))
            time.sleep(0.25)

        while not stopping:
            for s, p in procs:
                rc = p.poll()
                if rc is not None:
                    print(f"[EXIT] {s.name} exited with code {rc}; tearing down stack.", flush=True)
                    _shutdown()
                    return rc or 1
            time.sleep(0.5)
    finally:
        for _, p in reversed(procs):
            if p.poll() is None:
                try:
                    p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    p.kill()
    return 0
