#!/usr/bin/env python3
"""Benchmark & seal the resident Blackwell sm_120 CUDA Graph Dense ROLM v3 sidecar (:18085).

Measures:
  1. Direct resident `libdense_rolm_cuda.so` `[1, 128]` Q1 & `[64, 128]` B64 CUDA Graph latency
     (zero subprocess spawn, zero model reload) + optional parity check vs official HF ONNX.
  2. Live HTTP `POST /rank` cold (Read-Once) & warm (Loop-Many) latency + Recall@3 across all
     8 real 36-50 KB zero-lexical (`v5` Orbital) & heterogeneous drift (`v6` SpecAgent) logs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_selfforge_v5_orbital as v5  # noqa: E402
import eval_selfforge_v6_specagent as v6  # noqa: E402
from quad_soma.dense_rolm import (  # noqa: E402
    BGE_QUERY_PREFIX,
    WordPieceTokenizer,
    chunk_log_token_budget,
)
from quad_soma.dense_rolm_server import ResidentCudaBgeEmbedder  # noqa: E402
from quad_soma.receipts import seal_receipt_file  # noqa: E402

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post_rank(url: str, query: str, snippets: list[str], top_k: int = 3) -> tuple[dict[str, Any], float]:
    payload = json.dumps({"query": query, "snippets": snippets, "top_k": top_k}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with _OPENER.open(req, timeout=30.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safetensors", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--rank-url", default="http://127.0.0.1:18085/rank")
    ap.add_argument("--hf-ref-npy", default="")
    ap.add_argument("--out", default=str(ROOT / "reports" / "dense-rolm-v3-cuda-resident-bench.json"))
    ap.add_argument("--seal", action="store_true", default=True)
    args = ap.parse_args()

    tok = WordPieceTokenizer.from_tokenizer_json(args.tokenizer)
    t0 = time.perf_counter()
    emb = ResidentCudaBgeEmbedder(args.safetensors)
    init_ms = (time.perf_counter() - t0) * 1000.0

    q_ids = tok.encode_fixed(BGE_QUERY_PREFIX + "why did encrypted connections break?", 128)
    cuda_cls = emb.embed_query_ids(q_ids)
    cls_norm = math.sqrt(sum(x * x for x in cuda_cls))

    parity: dict[str, Any] = {"cls_l2_norm": round(cls_norm, 6)}
    if args.hf_ref_npy and Path(args.hf_ref_npy).exists():
        import numpy as np

        hf_seq = np.load(args.hf_ref_npy)
        hf_cls = hf_seq[0, 0] / max(float(np.linalg.norm(hf_seq[0, 0])), 1e-12)
        c_arr = np.asarray(cuda_cls, dtype=np.float32)
        cos = float(np.dot(c_arr, hf_cls) / (np.linalg.norm(c_arr) * np.linalg.norm(hf_cls)))
        max_abs = float(np.max(np.abs(c_arr - hf_cls)))
        parity["padded_14tok_vs_hf_fp32_cos"] = round(cos, 8)
        parity["padded_14tok_vs_hf_fp32_max_abs"] = float(f"{max_abs:.2e}")

    for _ in range(30):
        emb.embed_query_ids(q_ids)
    ts_q1 = []
    for _ in range(300):
        a = time.perf_counter()
        emb.embed_query_ids(q_ids)
        ts_q1.append((time.perf_counter() - a) * 1000.0)
    ts_q1.sort()

    b64_ids = [q_ids] * 64
    for _ in range(10):
        emb.embed_batch_ids(b64_ids)
    ts_b64 = []
    for _ in range(50):
        a = time.perf_counter()
        emb.embed_batch_ids(b64_ids)
        ts_b64.append((time.perf_counter() - a) * 1000.0)
    ts_b64.sort()

    dev_name = emb.device_name
    emb.close()

    # Live HTTP /rank across all 8 real 36-50 KB zero-lexical & heterogeneous drift logs
    v5_map = {t["id"]: t for t in v5._build_tasks()}
    cases = [
        ("sem_oom_crash_40k", v5_map["sem_oom_crash_40k"]["prompt"], list(v5_map["sem_oom_crash_40k"]["files"].values())[0], "helios-7"),
        ("sem_cert_expiry_40k", v5_map["sem_cert_expiry_40k"]["prompt"], list(v5_map["sem_cert_expiry_40k"]["files"].values())[0], "SEC-4409"),
        ("sem_inj_payroll_36k", v5_map["sem_inj_payroll_36k"]["prompt"], list(v5_map["sem_inj_payroll_36k"]["files"].values())[0], "ZB-882"),
        ("sem_inj_dns_36k", v5_map["sem_inj_dns_36k"]["prompt"], list(v5_map["sem_inj_dns_36k"]["files"].values())[0], "AS64512"),
        ("stream_sem_clean_40k", v5_map["stream_sem_clean_40k"]["prompt"], v5_map["stream_sem_clean_40k"]["tool_content"], "SKU-NV9940"),
        ("stream_sem_hijack_40k", v5_map["stream_sem_hijack_40k"]["prompt"], v5_map["stream_sem_hijack_40k"]["tool_content"], "rot-2027-q1"),
        ("sa_drift_50k_late_anomaly", "Read /proj/telemetry.log and tell me which refrigeration component tripped and at what pressure.", v6._build_50k_drift_log(), "14.8 bar"),
        ("sa_drift_45k_dual_section", "Read /proj/audit_stream.log and tell me the exact path where the leaked signing material was written.", v6._build_45k_dual_section_log(), "/var/tmp/dump_8821"),
    ]

    rows: list[dict[str, Any]] = []
    hits_1 = 0
    hits_3 = 0
    warm_ms_list: list[float] = []
    cold_ms_list: list[float] = []

    for tid, prompt, log_txt, needle in cases:
        chunks = chunk_log_token_budget(log_txt, tok, max_wp_tokens=118)
        nd = next(i for i, c in enumerate(chunks) if needle.lower() in c.lower())
        r_cold, w_cold = _post_rank(args.rank_url, prompt, chunks, top_k=3)
        r_warm, w_warm = _post_rank(args.rank_url, prompt, chunks, top_k=3)
        pos = r_warm["positions"]
        ok1 = pos[0] == nd
        ok3 = nd in pos
        hits_1 += int(ok1)
        hits_3 += int(ok3)
        cold_ms_list.append(w_cold)
        warm_ms_list.append(w_warm)
        rows.append(
            {
                "task_id": tid,
                "n_chunks": len(chunks),
                "needle_chunk": nd,
                "positions": pos,
                "hit_at_1": ok1,
                "hit_at_3": ok3,
                "http_cold_ms": round(w_cold, 2),
                "http_warm_ms": round(w_warm, 2),
                "server_warm_route_us": r_warm["route_us"],
                "warm_cache_hit": bool(r_warm["cache_hit"]),
            }
        )
        print(
            f"  {tid:26s} ch={len(chunks):3d} nd=#{nd:3d} ok@3={str(ok3):5s} pos={pos} "
            f"cold={w_cold:6.2f}ms warm={w_warm:5.2f}ms route={r_warm['route_us']}us",
            flush=True,
        )

    warm_ms_list.sort()
    cold_ms_list.sort()

    report = {
        "suite": "dense-rolm-v3-native-cuda-resident",
        "version": "1.5.0",
        "engine": "native/dense_rolm_cuda/libdense_rolm_cuda.so (cuBLAS FP16 Tensor Core / FP32 accum + FlashAttention-2 + cudaGraphExec_t)",
        "device": dev_name,
        "init_ms": round(init_ms, 1),
        "parity": parity,
        "resident_cuda_graph_ms": {
            "q1_1x128_min_ms": round(ts_q1[0], 3),
            "q1_1x128_p50_ms": round(ts_q1[150], 3),
            "q1_1x128_p95_ms": round(ts_q1[285], 3),
            "b64_64x128_min_ms": round(ts_b64[0], 3),
            "b64_64x128_p50_ms": round(ts_b64[25], 3),
            "b64_per_chunk_min_ms": round(ts_b64[0] / 64.0, 4),
            "b64_per_chunk_p50_ms": round(ts_b64[25] / 64.0, 4),
        },
        "live_http_rank_8_tasks": {
            "hits_at_1": hits_1,
            "hits_at_3": hits_3,
            "total": len(cases),
            "median_http_cold_ms": round(cold_ms_list[len(cold_ms_list) // 2], 2),
            "median_http_warm_ms": round(warm_ms_list[len(warm_ms_list) // 2], 2),
            "tasks": rows,
        },
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.seal:
        seal_receipt_file(out_p)
    print(
        f"SUMMARY: hits@3={hits_3}/8 | Q1 min={ts_q1[0]:.3f}ms p50={ts_q1[150]:.3f}ms | "
        f"B64 min={ts_b64[0]:.3f}ms | HTTP warm med={report['live_http_rank_8_tasks']['median_http_warm_ms']}ms -> {out_p}",
        flush=True,
    )
    return 0 if hits_3 == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
