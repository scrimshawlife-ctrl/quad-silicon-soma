"""Parity + latency benchmark comparing Windows backends against Apple ANE H13 receipt."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repo" / "layer-splice" / "tier2-ane"))

from tier2_ane.model import TemporalNeuralController  # noqa: E402
from tier2_ane.shm_bridge import Tier2TelemetrySnapshot  # noqa: E402
from xdna2_conductor import DEFAULT_PKG_DIR, Xdna2ConductorEngine, create_engine  # noqa: E402


def bench_backend(name: str, eng: Xdna2ConductorEngine, ref_out: np.ndarray, pairs: np.ndarray, iters: int = 300) -> dict:
    # Warmup
    for _ in range(25):
        out = eng.project(pairs)
    max_err = float(np.max(np.abs(out - ref_out)))
    num = float(np.dot(out.ravel().astype(np.float64), ref_out.ravel().astype(np.float64)))
    den = float(np.linalg.norm(out.ravel().astype(np.float64)) * np.linalg.norm(ref_out.ravel().astype(np.float64))) + 1e-12
    times_us = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        _ = eng.project(pairs)
        times_us.append((time.perf_counter_ns() - t0) / 1000.0)
    arr = np.array(times_us)
    return {
        "backend": name,
        "provider": eng.active_provider,
        "iters": iters,
        "p50_us": round(float(np.percentile(arr, 50)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "mean_us": round(float(np.mean(arr)), 2),
        "max_abs_err": round(max_err, 7),
        "cosine_sim": round(num / den, 6),
    }


def main() -> int:
    rng = np.random.default_rng(42)
    pairs = rng.standard_normal((64, 1024), dtype=np.float32)

    ref_model = TemporalNeuralController.load(DEFAULT_PKG_DIR / "weights.npz")
    ref_out = np.maximum(pairs @ ref_model.temporal.projection.T, 0.0)

    include_dml = "--include-dml" in sys.argv
    out_args = [a for a in sys.argv[1:] if a != "--include-dml"]
    backends = ("ort-cpu", "avx512", "avx512-bf16", "avx512-int8", "dml") if include_dml else ("ort-cpu", "avx512", "avx512-bf16", "avx512-int8")
    results = []
    for b in backends:
        try:
            eng = Xdna2ConductorEngine(DEFAULT_PKG_DIR, backend=b)
            row = bench_backend(b, eng, ref_out, pairs, iters=300)
            results.append(row)
            print(json.dumps(row), flush=True)
            eng.close()
        except Exception as exc:
            row = {"backend": b, "error": str(exc)[:240]}
            results.append(row)
            print(json.dumps(row), flush=True)
    if not include_dml:
        results.append({
            "backend": "dml",
            "skipped": True,
            "note": "skipped during active Vulkan llama-server load to avoid WDDM contention",
        })

    # Verify NeuralSplice --model-module contract directly (note: upstream
    # tier2_ane/ane_runtime.py imports POSIX-only fcntl on Windows).
    plugin_eng = create_engine(backend="auto")
    for required_attr in ("infer_snapshot", "backend_kind", "jobs_per_inference", "close"):
        assert hasattr(plugin_eng, required_attr), f"missing {required_attr}"
    snap = Tier2TelemetrySnapshot(
        telem_seq=1,
        latest_step=16,
        latest_timestamp_ns=time.monotonic_ns(),
        draft_k_cur=4,
        moe_k_train=8,
        vram_pressure=0.55,
        kv_occupancy=0.25,
        prompt_tokens=1024,
        hardware_flags=0,
        valid_steps=16,
        misses=2,
        recurrence=1,
        cycle_progress=0.4,
        window_features=rng.standard_normal((16, 8), dtype=np.float32),
        offered_last=4,
        matched_last=3,
        zero_match_run=0,
        margin_proposals_n=0,
        margin_last=[],
    )
    for _ in range(20):
        adv = plugin_eng.infer_snapshot(snap, ttl_steps=4, epoch=1)
    snap_ts = []
    for _ in range(100):
        adv = plugin_eng.infer_snapshot(snap, ttl_steps=4, epoch=1)
        snap_ts.append(float(adv.ane_exec_us))
    i8_eng = create_engine(backend="avx512-int8")
    for _ in range(20):
        _ = i8_eng.infer_snapshot(snap, ttl_steps=4, epoch=1)
    i8_ts = []
    for _ in range(100):
        adv_i8 = i8_eng.infer_snapshot(snap, ttl_steps=4, epoch=1)
        i8_ts.append(float(adv_i8.ane_exec_us))
    i8_eng.close()
    plugin_check = {
        "loaded_via": "xdna2_conductor.create_engine (contract verified)",
        "upstream_windows_blocker": "tier2_ane/ane_runtime.py unconditionally imports POSIX-only fcntl",
        "active_provider": plugin_eng.active_provider,
        "advisory_step": adv.issued_step,
        "spiral_prob_h8": round(float(adv.spiral_prob_h8), 5),
        "recommended_moe_k": int(adv.recommended_moe_k),
        "exec_us": round(float(np.median(snap_ts)), 2),
        "int8_exec_us_p50": round(float(np.median(i8_ts)), 2),
        "int8_exec_us_p95": round(float(np.percentile(i8_ts, 95)), 2),
    }
    plugin_eng.close()

    report = {
        "apple_ane_h13_reference": {"p50_us": 326.5, "p95_us": 380.2, "cpu_openblas_4t_p50_us": 859.24},
        "windows_evox3_results": results,
        "worker_plugin_check": plugin_check,
    }
    out_path = Path(out_args[0]) if out_args else ROOT / "bench-out" / "neuralsplice-xdna2-bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE:", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
