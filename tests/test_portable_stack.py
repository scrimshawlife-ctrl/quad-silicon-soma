"""Tests for portable CPU Reflex fallback, Linux sysfs hw probe, and `quad-soma up` supervisor."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from quad_soma.cli import main as cli_main
from quad_soma.dense_rolm_server import (
    DenseRolmService,
    PortableCpuEmbedder,
    PortableWhitespaceTokenizer,
    make_http_server,
)
from quad_soma.quad_hw_probe import poll_linux_snapshot
from quad_soma.supervisor import build_profile_plan
from quad_soma.system1_reflex import PerInstanceSystem1Engine


def test_portable_cpu_embedder_serves_rank_and_reflex_without_cuda() -> None:
    embedder = PortableCpuEmbedder()
    tok = PortableWhitespaceTokenizer()
    svc = DenseRolmService(embedder, tok, router=None)
    reflex = PerInstanceSystem1Engine(embedder, tok)
    srv = make_http_server("127.0.0.1", 0, svc, reflex=reflex)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=3.0) as resp:
            h = json.loads(resp.read().decode("utf-8"))
        assert h["ok"] is True
        assert "CPU" in h["device"]

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/rank",
            data=json.dumps(
                {
                    "query": "Which backup node took over after memory exhaustion?",
                    "snippets": [
                        "req_ok latency=12ms status=200",
                        "CRITICAL out of memory oom reaper failover backup node helios-7",
                        "heartbeat worker-04 ok",
                    ],
                    "top_k": 2,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=3.0) as resp:
            r = json.loads(resp.read().decode("utf-8"))
        assert r["positions"][0] == 1

        req_r = urllib.request.Request(
            f"http://127.0.0.1:{port}/reflex",
            data=json.dumps(
                {
                    "instance_id": "laptop-cpu-worker",
                    "query": "Check status",
                    "observation": "cluster=aurora-9 status=healthy",
                    "compress": False,
                    "sanitize": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_r, timeout=3.0) as resp:
            rf = json.loads(resp.read().decode("utf-8"))
        assert rf["instance_id"] == "laptop-cpu-worker"
        assert "aurora-9" in rf["cleaned_observation"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_linux_sysfs_hw_probe_reads_cpu_drm_and_accel(tmp_path: Path) -> None:
    proc_stat = tmp_path / "stat"
    proc_stat.write_text("cpu  100 0 100 800 0 0 0 0\n", encoding="utf-8")
    drm = tmp_path / "drm"
    dev = drm / "card1" / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text("0x1002\n", encoding="utf-8")
    (dev / "gpu_busy_percent").write_text("47\n", encoding="utf-8")
    accel = tmp_path / "accel"
    adev = accel / "accel0" / "device"
    adev.mkdir(parents=True)
    (adev / "busy_percent").write_text("23\n", encoding="utf-8")

    snap1, prev = poll_linux_snapshot(None, proc_stat=proc_stat, drm_root=drm, accel_root=accel)
    assert snap1["ok"] is True
    assert snap1["engine"] == "py-linux-sysfs"
    assert snap1["igpu_util_pct"] == 47.0
    assert snap1["npu_util_pct"] == 23.0
    assert snap1["luid_map"]["igpu"] == "card1"
    assert snap1["luid_map"]["npu"] == "accel0"

    # Second tick: 250 busy / 500 total -> 50.0% CPU
    proc_stat.write_text("cpu  250 0 200 1050 0 0 0 0\n", encoding="utf-8")
    snap2, _ = poll_linux_snapshot(prev, proc_stat=proc_stat, drm_root=drm, accel_root=accel)
    assert snap2["cpu_util_pct"] == 50.0


def test_supervisor_profile_plans_and_cli_dry_run(capsys: object) -> None:
    plan_cpu = build_profile_plan("cpu-reflex", proxy_port=8099, reflex_port=18099, hw_probe_port=52699)
    names = [s.name for s in plan_cpu]
    assert "quad-hw-probe" in names
    assert "reflex-s1-rolm" in names
    assert any(n in ("quad-soma-rs", "quad-soma-py") for n in names)

    rc = cli_main(["up", "--profile", "cpu-reflex", "--dry-run"])
    assert rc == 0
