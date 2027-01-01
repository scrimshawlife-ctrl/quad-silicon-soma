#!/usr/bin/env python3
"""Reproducible A/B benchmark comparing nvcc vs ftlc-cuda on native/dense_rolm_cuda (sm_120)."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quad_soma.receipts import seal_receipt_file  # noqa: E402


def _build(cmd: list[str], cwd: Path) -> tuple[int, float, str]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    dt = time.perf_counter() - t0
    err = (p.stderr or p.stdout or "").strip()[:400]
    return p.returncode, dt, err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--arch", default="sm_120")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--nvcc", default="/usr/local/cuda/bin/nvcc")
    ap.add_argument("--ftlc-cuda", default="ftlc-cuda")
    ap.add_argument("--out", default=str(ROOT / "reports" / "ftlc-cuda-vs-nvcc-sm120.json"))
    args = ap.parse_args()

    cuda_dir = ROOT / "native" / "dense_rolm_cuda"
    nv_bin = Path("/tmp/drolm_nvcc_ab")
    ft_bin = Path("/tmp/drolm_ftlc_ab")
    cls_nv = Path("/tmp/cls_nvcc_ab.bin")
    cls_ft = Path("/tmp/cls_ftlc_ab.bin")

    rc_nv, t_nv, err_nv = _build(
        [args.nvcc, "-O3", "-std=c++17", f"-arch={args.arch}", "dense_rolm_bench.cu", "-lcublas", "-o", str(nv_bin)],
        cuda_dir,
    )
    if rc_nv != 0:
        raise RuntimeError(f"nvcc build failed: {err_nv}")
    rc_ft, t_ft, err_ft = _build(
        [args.ftlc_cuda, "-O3", "-std=c++17", f"-arch={args.arch}", "dense_rolm_bench.cu", "-lcublas", "-o", str(ft_bin)],
        cuda_dir,
    )
    if rc_ft != 0:
        raise RuntimeError(f"ftlc-cuda build failed: {err_ft}")

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64:/usr/lib/wsl/lib:" + env.get("LD_LIBRARY_PATH", "")
    p_nv = subprocess.run(
        [str(nv_bin), args.safetensors, "--iters", str(args.iters), "--dump-cls", str(cls_nv)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    p_ft = subprocess.run(
        [str(ft_bin), args.safetensors, "--iters", str(args.iters), "--dump-cls", str(cls_ft)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    j_nv = json.loads(p_nv.stdout)
    j_ft = json.loads(p_ft.stdout)

    a = struct.unpack("<384f", cls_nv.read_bytes())
    b = struct.unpack("<384f", cls_ft.read_bytes())
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    cos = dot / (na * nb)
    max_abs = max(abs(x - y) for x, y in zip(a, b))

    speedups: dict[str, Any] = {}
    for k in ("q1", "b4", "b8", "b16", "b64"):
        nv_p50 = j_nv["buckets"][k]["p50_ms"]
        ft_p50 = j_ft["buckets"][k]["p50_ms"]
        speedups[k] = round(nv_p50 / ft_p50, 3)

    report = {
        "suite": "ftlc-cuda-vs-nvcc-sm120",
        "version": "1.8.0",
        "arch": args.arch,
        "iters": args.iters,
        "device": j_nv["device"],
        "build": {
            "nvcc_build_s": round(t_nv, 3),
            "ftlc_cuda_build_s": round(t_ft, 3),
            "build_speedup_x": round(t_nv / t_ft, 2),
        },
        "parity": {
            "cls_cosine_similarity": round(cos, 10),
            "max_abs_err": float(f"{max_abs:.6e}"),
            "passed_fail_closed_gate": cos >= 0.99999,
        },
        "nvcc": j_nv,
        "ftlc_cuda": j_ft,
        "p50_speedup_nvcc_over_ftlc": speedups,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    seal = seal_receipt_file(out_p)
    print(json.dumps(report["build"]), json.dumps(report["parity"]), json.dumps(speedups))
    print(f"Sealed {out_p} sha256={seal['receipt_seal']['sha256'][:16]}...")
    return 0 if cos >= 0.99999 else 1


if __name__ == "__main__":
    raise SystemExit(main())
