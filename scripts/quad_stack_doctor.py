#!/usr/bin/env python3
"""Quad-Silicon Soma Stack Doctor — Parallel Health & Telemetry Verifier for All 4 Silicons.

Probes every local service in the Quad-Silicon Soma stack concurrently (zero external deps):
  1. AMD Zen 5 CPU  — `quad-soma-rs` proxy (`/health`, `/v1/soma/quad`) + C NVML/PDH probe (`/hw`)
  2. AMD Radeon 8060S — `SelfForge-35B` Phase-Attn `v15` sidecar (`/health`)
  3. NVIDIA RTX 5060 Ti — `marrow_serve` `Qwen3-4B` drafter (`/health`) + zero-Python `ftlc-cuda`
     `dense_rolm_server` (`/health`: CUDA Graph buckets + live per-instance System 1B table)
  4. AMD XDNA2 NPU  — FastFlowLM `d3:nano` + `d3:edge` System 1 cascade (TCP/HTTP readiness)

Exits 0 only when all required endpoints are reachable and healthy.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass
class ProbeSpec:
    name: str
    silicon: str
    url: str
    required: bool = True
    mode: str = "http_json"  # "http_json" | "http_ok" | "tcp"


def probe_endpoint(spec: ProbeSpec, timeout_s: float = 3.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    parsed = urlparse(spec.url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    if spec.mode == "tcp":
        try:
            with socket.create_connection((host, port), timeout=timeout_s):
                ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "name": spec.name,
                    "silicon": spec.silicon,
                    "url": spec.url,
                    "required": spec.required,
                    "ok": True,
                    "latency_ms": round(ms, 2),
                    "detail": "tcp_open",
                }
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "name": spec.name,
                "silicon": spec.silicon,
                "url": spec.url,
                "required": spec.required,
                "ok": False,
                "latency_ms": round(ms, 2),
                "error": str(exc),
            }

    try:
        req = urllib.request.Request(spec.url, method="GET")
        with _OPENER.open(req, timeout=timeout_s) as resp:
            status = int(resp.status)
            raw = resp.read().decode("utf-8", errors="replace")
        ms = (time.perf_counter() - t0) * 1000.0
        payload: Any = None
        if spec.mode == "http_json":
            try:
                payload = json.loads(raw)
            except Exception:
                payload = {"raw": raw[:200]}
        ok = 200 <= status < 300
        if isinstance(payload, dict) and payload.get("ok") is False:
            ok = False
        return {
            "name": spec.name,
            "silicon": spec.silicon,
            "url": spec.url,
            "required": spec.required,
            "ok": ok,
            "status": status,
            "latency_ms": round(ms, 2),
            "payload": payload,
        }
    except urllib.error.HTTPError as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "name": spec.name,
            "silicon": spec.silicon,
            "url": spec.url,
            "required": spec.required,
            "ok": False,
            "status": exc.code,
            "latency_ms": round(ms, 2),
            "error": f"HTTP {exc.code}",
        }
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "name": spec.name,
            "silicon": spec.silicon,
            "url": spec.url,
            "required": spec.required,
            "ok": False,
            "latency_ms": round(ms, 2),
            "error": str(exc),
        }


def run_doctor(specs: list[ProbeSpec], timeout_s: float = 3.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, len(specs))) as pool:
        results = list(pool.map(lambda s: probe_endpoint(s, timeout_s=timeout_s), specs))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    req_total = sum(1 for r in results if r["required"])
    req_ok = sum(1 for r in results if r["required"] and r["ok"])
    all_ok = req_ok == req_total

    return {
        "ok": all_ok,
        "required_healthy": req_ok,
        "required_total": req_total,
        "elapsed_ms": round(elapsed_ms, 2),
        "services": results,
    }


def _summarize_service(r: dict[str, Any]) -> str:
    if not r["ok"]:
        return r.get("error", f"status={r.get('status')}")
    p = r.get("payload")
    if not isinstance(p, dict):
        return r.get("detail", "ok")
    parts: list[str] = []
    if p.get("version"):
        parts.append(f"v{p['version']}")
    if p.get("npu_engine"):
        parts.append(str(p["npu_engine"]))
    if p.get("engine"):
        comp = f" ({p['compiler']})" if p.get("compiler") else ""
        parts.append(f"{p['engine']}{comp}")
    if p.get("cuda_graph_buckets"):
        parts.append(f"buckets={p['cuda_graph_buckets']}")
    if p.get("model"):
        parts.append(str(p["model"]))
    if p.get("prefix_cache_hits") is not None:
        parts.append(f"prefix_hits={p['prefix_cache_hits']}")
    if isinstance(p.get("system1_instances"), dict):
        parts.append(f"s1_instances={len(p['system1_instances'])}")
    if p.get("poll_ms") is not None:
        parts.append(f"poll={p['poll_ms']}ms")
    if p.get("status") and not parts:
        parts.append(str(p["status"]))
    return " ".join(parts) or "ok"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proxy-url", default="http://127.0.0.1:8093/health")
    ap.add_argument("--hw-probe-url", default="http://127.0.0.1:52626/hw")
    ap.add_argument("--strong-url", default="http://127.0.0.1:18082/health")
    ap.add_argument("--drafter-url", default="http://172.20.45.166:18084/health")
    ap.add_argument("--reflex-url", default="http://172.20.45.166:18085/health")
    ap.add_argument("--npu-nano-url", default="http://127.0.0.1:52625/v1/systemone")
    ap.add_argument("--npu-edge-url", default="http://127.0.0.1:52627/v1/systemone")
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    specs = [
        ProbeSpec("quad-soma-rs", "Zen 5 CPU", args.proxy_url, required=True, mode="http_json"),
        ProbeSpec("quad-hw-probe", "Zen 5 C NVML/PDH", args.hw_probe_url, required=True, mode="http_json"),
        ProbeSpec("phase-attn-35b", "Radeon 8060S UMA", args.strong_url, required=True, mode="http_json"),
        ProbeSpec("marrow-4b-drafter", "RTX 5060 Ti sm_120", args.drafter_url, required=True, mode="http_json"),
        ProbeSpec("reflex-s1-rolm", "RTX 5060 Ti sm_120", args.reflex_url, required=True, mode="http_json"),
        ProbeSpec("xdna2-d3-nano", "AMD XDNA2 NPU", args.npu_nano_url, required=True, mode="tcp"),
        ProbeSpec("xdna2-d3-edge", "AMD XDNA2 NPU", args.npu_edge_url, required=False, mode="tcp"),
    ]
    report = run_doctor(specs, timeout_s=args.timeout)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        for r in report["services"]:
            badge = "OK  " if r["ok"] else ("FAIL" if r["required"] else "WARN")
            print(
                f"[{badge}] {r['name']:18s} ({r['silicon']:18s}) "
                f"{r['latency_ms']:6.2f} ms  {_summarize_service(r)}"
            )
        print(
            f"\nQuad-Silicon Stack Doctor: {report['required_healthy']}/{report['required_total']} "
            f"required services healthy ({report['elapsed_ms']:.1f} ms)"
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
