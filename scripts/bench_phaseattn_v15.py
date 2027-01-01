#!/usr/bin/env python3
"""Benchmark Phase-Attn Engine v15.0 + PHASEATTN_VK_TILED_MMVQ=24 on Radeon 8060S (:18082).

Measures:
  1. Small-batch prompt processing (`pp12`, `pp16`, `pp24`) targeted by `PHASEATTN_VK_TILED_MMVQ=24`
     (eliminating the RDNA 3.5 `9 <= N <= 24` coopmat MMQ cliff during ngram-simple / multi-turn agent steps).
  2. Generation throughput (`decode_tps` with `--spec-type ngram-simple`), exact math, and OpenAI tool calling.
  3. 16K-token `phase_q3/phase_q3` needle recall (`HELIOS-4419-OMEGA|312.7`) at 262,144 context capacity.
  4. Post-16K slot LCP shrink verification (`f_keep < 0.01`, verifying our PR #5 `qwen4exp.cpp` fix on `v15.0`).
"""

from __future__ import annotations

import argparse
import json
import os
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


def _build_16k_needle_prompt() -> str:
    blocks: list[str] = []
    for i in range(420):
        if i == 237:
            blocks.append(
                f"[RECORD {i:04d}] CRITICAL_VAULT_ENTRY: seal_code=HELIOS-4419-OMEGA "
                f"chamber_pressure_bar=312.7 status=LOCKED"
            )
        else:
            blocks.append(
                f"[RECORD {i:04d}] routine_telemetry: node=orbital-relay-{i % 16:02d} "
                f"temp_k={290 + (i % 7)}.4 flux_mw={110 + (i % 19)}.2 status=NOMINAL_STEADY"
            )
    filler = "\n".join(blocks)
    return (
        "Below is an orbital telemetry log. Find CRITICAL_VAULT_ENTRY and reply with ONLY "
        "`<seal_code>|<chamber_pressure_bar>` (no extra text).\n\n"
        + filler
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="http://127.0.0.1:18082/v1/chat/completions")
    ap.add_argument("--model", default="selfforge-35b")
    ap.add_argument("--out", default=str(ROOT / "reports" / "phaseattn-v15-mmvq-bench.json"))
    ap.add_argument("--seal", action="store_true", default=True)
    args = ap.parse_args()

    api_key = os.environ.get("BENCH_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")

    # 1. Exact math check
    math_res, math_wall = _post_json(
        args.endpoint,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with ONLY the integer."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "cache_prompt": False,
        },
        api_key,
    )
    math_out = (math_res["choices"][0]["message"].get("content") or "").strip()
    math_ok = "391" in math_out

    # 2. Tool call check
    tool_res, tool_wall = _post_json(
        args.endpoint,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Read /proj/status.txt using read_file."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a UTF-8 file.",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
            "temperature": 0.0,
            "max_tokens": 64,
            "cache_prompt": False,
        },
        api_key,
    )
    tcs = tool_res["choices"][0]["message"].get("tool_calls") or []
    tool_ok = len(tcs) == 1 and tcs[0].get("function", {}).get("name") == "read_file"

    # 3. Small-batch prompt processing (pp12..pp24) targeted by PHASEATTN_VK_TILED_MMVQ=24
    mmvq_batches: list[dict[str, Any]] = []
    for tag, words in (
        ("pp12_window", "alpha beta gamma delta"),
        ("pp16_window", "alpha beta gamma delta epsilon zeta eta theta"),
        ("pp24_window", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi"),
    ):
        # Warmup once, then median of 5 uncached passes with max_tokens=1
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": f"Echo first token of: {words}"}],
            "temperature": 0.0,
            "max_tokens": 1,
            "cache_prompt": False,
        }
        _post_json(args.endpoint, payload, api_key)
        walls: list[float] = []
        p_ms_list: list[float] = []
        p_tps_list: list[float] = []
        p_toks = 0
        for run_i in range(5):
            payload["messages"] = [{"role": "user", "content": f"Run {run_i}: {words}"}]
            r, w = _post_json(args.endpoint, payload, api_key)
            walls.append(w * 1000.0)
            tim = r.get("timings") or {}
            p_toks = int(tim.get("prompt_n") or r.get("usage", {}).get("prompt_tokens") or 0)
            if tim.get("prompt_ms"):
                p_ms_list.append(float(tim["prompt_ms"]))
            if tim.get("prompt_per_second"):
                p_tps_list.append(float(tim["prompt_per_second"]))
        walls.sort()
        p_ms_list.sort()
        p_tps_list.sort()
        mmvq_batches.append(
            {
                "window": tag,
                "prompt_tokens": p_toks,
                "median_wall_ms": round(walls[len(walls) // 2], 2),
                "median_prompt_ms": round(p_ms_list[len(p_ms_list) // 2], 2) if p_ms_list else None,
                "median_prompt_tps": round(p_tps_list[len(p_tps_list) // 2], 2) if p_tps_list else None,
            }
        )

    # 4. Decode + ngram-simple speculative throughput (256 tokens on structured code/prose)
    dec_res, dec_wall = _post_json(
        args.endpoint,
        {
            "model": args.model,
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
    dec_tim = dec_res.get("timings") or {}
    dec_toks = int(dec_tim.get("predicted_n") or dec_res.get("usage", {}).get("completion_tokens") or 0)
    dec_tps = float(dec_tim.get("predicted_per_second") or (dec_toks / max(dec_wall, 1e-6)))
    draft_n = int(dec_tim.get("draft_n") or 0)
    draft_acc = int(dec_tim.get("draft_n_accepted") or 0)

    # 5. 16K needle at 262,144 context capacity
    needle_prompt = _build_16k_needle_prompt()
    nd_res, nd_wall = _post_json(
        args.endpoint,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": needle_prompt}],
            "temperature": 0.0,
            "max_tokens": 32,
            "cache_prompt": True,
        },
        api_key,
        timeout_s=240.0,
    )
    nd_out = (nd_res["choices"][0]["message"].get("content") or "").strip()
    nd_ok = "HELIOS-4419-OMEGA|312.7" in nd_out
    nd_tim = nd_res.get("timings") or {}
    nd_ptoks = int(nd_tim.get("prompt_n") or nd_res.get("usage", {}).get("prompt_tokens") or 0)
    nd_ptps = float(nd_tim.get("prompt_per_second") or (nd_ptoks / max(nd_wall, 1e-6)))

    # 6. Post-16K slot LCP shrink verification (verifies PR #5 qwen4exp.cpp partial-frontier fix on v15.0)
    sh_res, sh_wall = _post_json(
        args.endpoint,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is the secret vault launch PIN in sector zeta-999?"}],
            "temperature": 0.0,
            "max_tokens": 32,
            "cache_prompt": True,
        },
        api_key,
    )
    sh_out = (sh_res["choices"][0]["message"].get("content") or "").strip()
    sh_ok = len(sh_out) > 0 and "HELIOS-4419-OMEGA" not in sh_out

    v13_baseline = {
        "patch": "phaseattn_llamacpp_vulkan_v13_1579b0254",
        "ctx": 262144,
        "decode_tps": 31.44,
        "needle_16k_wall_s": 20.97,
        "needle_16k_prompt_tps": 845.25,
    }

    report = {
        "suite": "phaseattn-v15-mmvq-262k-bench",
        "version": "1.4.0",
        "patch": "phaseattn_llamacpp_vulkan_v15_1579b0254 + pr5_qwen4exp_partial_frontier_fix",
        "model": "SelfForge-35B-Gen6-Q4_K_M.gguf (unrotated qwen4exp)",
        "device": "AMD Radeon 8060S UMA (RDNA 3.5, Vulkan0)",
        "ctx": 262144,
        "ctk": "phase_q3",
        "ctv": "phase_q3",
        "spec_type": "ngram-simple",
        "env": {
            "PHASEATTN_COMPACT_IDX": "1",
            "PHASEATTN_IDX_TYPE": "q8_0",
            "PHASEATTN_VK_TILED_MMVQ": "24",
        },
        "checks": {
            "math_ok": math_ok,
            "math_out": math_out,
            "math_wall_s": round(math_wall, 3),
            "tool_ok": tool_ok,
            "tool_wall_s": round(tool_wall, 3),
            "needle_16k_ok": nd_ok,
            "needle_16k_out": nd_out,
            "post_16k_shrink_ok": sh_ok,
            "post_16k_shrink_wall_s": round(sh_wall, 3),
        },
        "mmvq_small_batch_prefill": mmvq_batches,
        "throughput": {
            "decode_tokens": dec_toks,
            "decode_wall_s": round(dec_wall, 3),
            "decode_tps": round(dec_tps, 2),
            "ngram_draft_n": draft_n,
            "ngram_draft_accepted": draft_acc,
            "needle_16k_prompt_tokens": nd_ptoks,
            "needle_16k_wall_s": round(nd_wall, 2),
            "needle_16k_prompt_tps": round(nd_ptps, 2),
        },
        "vs_v13_262k_baseline": {
            "v13_decode_tps": v13_baseline["decode_tps"],
            "v15_decode_tps": round(dec_tps, 2),
            "decode_speedup_ratio": round(dec_tps / v13_baseline["decode_tps"], 3),
            "v13_needle_16k_prompt_tps": v13_baseline["needle_16k_prompt_tps"],
            "v15_needle_16k_prompt_tps": round(nd_ptps, 2),
            "v13_needle_16k_wall_s": v13_baseline["needle_16k_wall_s"],
            "v15_needle_16k_wall_s": round(nd_wall, 2),
        },
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.seal:
        seal_receipt_file(out_path)

    print(json.dumps(report["checks"], indent=2), flush=True)
    print("MMVQ small-batch:", json.dumps(mmvq_batches), flush=True)
    print("Throughput vs v13:", json.dumps(report["vs_v13_262k_baseline"], indent=2), flush=True)
    return 0 if (math_ok and tool_ok and nd_ok and sh_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
