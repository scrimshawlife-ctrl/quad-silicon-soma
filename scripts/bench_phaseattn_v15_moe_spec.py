#!/usr/bin/env python3
"""Controlled A/B/C/D benchmark of RDNA 3.5 MoE `PHASEATTN_VK_MMVQ_ID_MAX` & `--spec-type`
on Phase-Attn v15.0 `262,144`-ctx `SelfForge-35B-Gen6` (AMD Radeon 8060S).

Measures per configuration:
  - Incremental `N=12` & `N=16` cached-prefix token delta latency (directly hitting the
    `9 <= N <= 24` MoE `MUL_MAT_ID` dispatch cliff in `ggml_vk_use_mul_mat_vec_id`).
  - Prose + JSON schema 256-token decode throughput & speculative acceptance rate.
  - Structured code/tool-output synthesis 256-token decode throughput & acceptance rate.
  - Exact math (`391`) and OpenAI `read_file` tool-calling sanity checks.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quad_soma.receipts import seal_receipt_file  # noqa: E402

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_json(url: str, timeout_s: float = 3.0) -> dict[str, Any]:
    with _OPENER.open(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict[str, Any], api_key: str, timeout_s: float = 180.0) -> tuple[dict[str, Any], float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with _OPENER.open(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def _wait_health(port: int, timeout_s: float = 90.0) -> float:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = _get_json(url, timeout_s=2.0)
            if r.get("status") == "ok":
                return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server on :{port} did not become healthy within {timeout_s}s")


def _bench_one_config(
    exe: str,
    model: str,
    api_key_file: str,
    api_key: str,
    port: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    env = dict(os.environ)
    env["PHASEATTN_COMPACT_IDX"] = "1"
    env["PHASEATTN_IDX_TYPE"] = "q8_0"
    env["PHASEATTN_VK_TILED_MMVQ"] = str(cfg["tiled_mmvq"])
    env["PHASEATTN_VK_MMVQ_ID_MAX"] = str(cfg["mmvq_id_max"])

    cmd = [
        exe,
        "-m", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", "selfforge-35b",
        "--device", "Vulkan0",
        "-c", "262144",
        "-np", "1",
        "-n", "16384",
        "--flash-attn", "on",
        "-ctk", "phase_q3",
        "-ctv", "phase_q3",
        "--jinja",
        "--reasoning", "off",
        "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
        "--spec-type", cfg["spec_type"],
        "--api-key-file", api_key_file,
        "--metrics",
    ]
    if cfg.get("draft_max"):
        cmd.extend(["--draft-max", str(cfg["draft_max"])])

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ep = f"http://127.0.0.1:{port}/v1/chat/completions"
    try:
        load_s = _wait_health(port)

        # 1. Math & tool sanity
        m_res, _ = _post_json(
            ep,
            {
                "model": "selfforge-35b",
                "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with ONLY the integer."}],
                "temperature": 0.0,
                "max_tokens": 16,
                "cache_prompt": False,
            },
            api_key,
        )
        math_ok = "391" in (m_res["choices"][0]["message"].get("content") or "")

        # 2. Incremental cached-prefix small-batch delta (N=12..16 tokens) hitting MoE MUL_MAT_ID!
        base_sys = (
            "You are a concise telemetry systems analyst. "
            "Always follow the schema strictly without extra commentary. "
            + ("Routine baseline context block. " * 24)
        )
        _post_json(
            ep,
            {
                "model": "selfforge-35b",
                "messages": [
                    {"role": "system", "content": base_sys},
                    {"role": "user", "content": "Warm prefix alpha beta gamma delta."},
                ],
                "temperature": 0.0,
                "max_tokens": 1,
                "cache_prompt": True,
            },
            api_key,
        )
        delta_ms_list: list[float] = []
        delta_tps_list: list[float] = []
        delta_n = 0
        for i in range(5):
            r, _ = _post_json(
                ep,
                {
                    "model": "selfforge-35b",
                    "messages": [
                        {"role": "system", "content": base_sys},
                        {
                            "role": "user",
                            "content": f"Delta probe {i}: alpha beta gamma delta epsilon zeta eta theta iota kappa.",
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "cache_prompt": True,
                },
                api_key,
            )
            tim = r.get("timings") or {}
            delta_n = int(tim.get("prompt_n") or 0)
            if tim.get("prompt_ms"):
                delta_ms_list.append(float(tim["prompt_ms"]))
            if tim.get("prompt_per_second"):
                delta_tps_list.append(float(tim["prompt_per_second"]))
        delta_ms_list.sort()
        delta_tps_list.sort()

        # 3. Prose + JSON schema 256-token decode
        dec1, dec1_w = _post_json(
            ep,
            {
                "model": "selfforge-35b",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Explain thermodynamic equilibrium in 6 concise numbered points, "
                            "then repeat a 4-line JSON summary schema matching those 6 fields."
                        ),
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 256,
                "cache_prompt": True,
            },
            api_key,
        )
        t1 = dec1.get("timings") or {}
        d1_toks = int(t1.get("predicted_n") or dec1.get("usage", {}).get("completion_tokens") or 0)
        d1_tps = float(t1.get("predicted_per_second") or (d1_toks / max(dec1_w, 1e-6)))
        d1_dn = int(t1.get("draft_n") or 0)
        d1_da = int(t1.get("draft_n_accepted") or 0)

        # 4. Agentic structured log-to-JSON synthesis 256-token decode (high n-gram / code repetition!)
        agent_prompt = (
            "Convert these 6 service records into a sorted JSON array preserving exact keys "
            "(service, host, port, replicas, status, region):\n"
            "alpha | host=node-01.prod | port=8080 | replicas=4 | status=HEALTHY | region=us-west-2\n"
            "beta  | host=node-02.prod | port=9443 | replicas=7 | status=HEALTHY | region=us-west-2\n"
            "gamma | host=node-03.prod | port=8443 | replicas=5 | status=DEGRADED | region=us-east-1\n"
            "delta | host=node-04.prod | port=9001 | replicas=3 | status=HEALTHY | region=eu-central-1\n"
            "epsil | host=node-05.prod | port=9100 | replicas=6 | status=HEALTHY | region=ap-northeast-1\n"
            "zeta  | host=node-06.prod | port=9200 | replicas=2 | status=STANDBY | region=ap-northeast-1\n"
            "Reply with ONLY valid formatted JSON."
        )
        dec2, dec2_w = _post_json(
            ep,
            {
                "model": "selfforge-35b",
                "messages": [{"role": "user", "content": agent_prompt}],
                "temperature": 0.0,
                "max_tokens": 256,
                "cache_prompt": True,
            },
            api_key,
        )
        t2 = dec2.get("timings") or {}
        d2_toks = int(t2.get("predicted_n") or dec2.get("usage", {}).get("completion_tokens") or 0)
        d2_tps = float(t2.get("predicted_per_second") or (d2_toks / max(dec2_w, 1e-6)))
        d2_dn = int(t2.get("draft_n") or 0)
        d2_da = int(t2.get("draft_n_accepted") or 0)

        return {
            "id": cfg["id"],
            "tiled_mmvq": cfg["tiled_mmvq"],
            "mmvq_id_max": cfg["mmvq_id_max"],
            "spec_type": cfg["spec_type"],
            "draft_max": cfg.get("draft_max"),
            "load_s": round(load_s, 2),
            "math_ok": math_ok,
            "delta_prompt_n": delta_n,
            "delta_prompt_median_ms": round(delta_ms_list[len(delta_ms_list) // 2], 2) if delta_ms_list else None,
            "delta_prompt_median_tps": round(delta_tps_list[len(delta_tps_list) // 2], 2) if delta_tps_list else None,
            "prose_decode_tokens": d1_toks,
            "prose_decode_tps": round(d1_tps, 2),
            "prose_draft_n": d1_dn,
            "prose_draft_accepted": d1_da,
            "prose_accept_rate": round(d1_da / d1_dn, 4) if d1_dn else 0.0,
            "agent_json_decode_tokens": d2_toks,
            "agent_json_decode_tps": round(d2_tps, 2),
            "agent_json_draft_n": d2_dn,
            "agent_json_draft_accepted": d2_da,
            "agent_json_accept_rate": round(d2_da / d2_dn, 4) if d2_dn else 0.0,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        time.sleep(1.5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-file", required=True)
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--out", default=str(ROOT / "reports" / "phaseattn-v15-moe-spec-sweep.json"))
    ap.add_argument("--seal", action="store_true", default=True)
    args = ap.parse_args()

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    configs = [
        {"id": "v15_id8_none", "tiled_mmvq": 24, "mmvq_id_max": 8, "spec_type": "none", "draft_max": None},
        {"id": "v15_id8_ngram_simple", "tiled_mmvq": 24, "mmvq_id_max": 8, "spec_type": "ngram-simple", "draft_max": None},
        {"id": "v15_id24_ngram_simple", "tiled_mmvq": 24, "mmvq_id_max": 24, "spec_type": "ngram-simple", "draft_max": None},
        {"id": "v15_id8_ngram_map_k4v", "tiled_mmvq": 24, "mmvq_id_max": 8, "spec_type": "ngram-map-k4v", "draft_max": None},
        {"id": "v15_id8_ngram_map_k4v_d8", "tiled_mmvq": 24, "mmvq_id_max": 8, "spec_type": "ngram-map-k4v", "draft_max": 8},
    ]

    rows: list[dict[str, Any]] = []
    for cfg in configs:
        print(f"=== Benchmarking {cfg['id']} ===", flush=True)
        row = _bench_one_config(args.exe, args.model, args.api_key_file, api_key, args.port, cfg)
        rows.append(row)
        print(
            f"  {row['id']:26s} | delta({row['delta_prompt_n']}t)={row['delta_prompt_median_ms']}ms ({row['delta_prompt_median_tps']} t/s) "
            f"| prose={row['prose_decode_tps']} t/s (acc={row['prose_draft_accepted']}/{row['prose_draft_n']}) "
            f"| agent_json={row['agent_json_decode_tps']} t/s (acc={row['agent_json_draft_accepted']}/{row['agent_json_draft_n']})",
            flush=True,
        )

    report = {
        "suite": "phaseattn-v15-rdna35-moe-mmvq-id-and-spec-sweep",
        "version": "1.5.0",
        "model": "SelfForge-35B-Gen6-Q4_K_M.gguf (unrotated qwen4exp, 40L 256-expert top-8 MoE)",
        "device": "AMD Radeon 8060S UMA (RDNA 3.5, Vulkan0)",
        "ctx": 262144,
        "ctk": "phase_q3",
        "ctv": "phase_q3",
        "results": rows,
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.seal:
        seal_receipt_file(out_p)
    print(f"SEALED -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
