#!/usr/bin/env python3
"""RSI-Galaxy Internalize stage: harvest verified traces into SFT & DPO JSONL capsules.

Windows-safe (zero POSIX `fcntl`). Reads Soma experience logs and verified eval
reports, skeletonizes passing responses via `quad_soma.rsi_galaxy.skeletonize_text`,
and emits clean SFT + DPO datasets ready for LoRA training and llama-server
`/lora-adapters` hot-mounting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from quad_soma.rsi_galaxy import build_internalization_records  # noqa: E402


def _check_lora_endpoint(url: str, api_key: str) -> dict[str, Any]:
    root = url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(f"{root}/lora-adapters", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        return {"reachable": True, "loaded_adapters": len(data) if isinstance(data, list) else 0}
    except Exception as exc:
        return {"reachable": False, "error": str(exc)[:120]}


def main() -> int:
    ap = argparse.ArgumentParser(description="Harvest verified RSI-Galaxy trajectories into SFT/DPO datasets.")
    ap.add_argument("--experience-dir", default="", help="Optional Soma bundle experience/*.jsonl directory")
    ap.add_argument("--report", action="append", default=[], help="Verified soma.eval_report/0.1 JSON files")
    ap.add_argument("--sft-out", default=str(ROOT / "datasets" / "rsi-internalize-sft.jsonl"))
    ap.add_argument("--dpo-out", default=str(ROOT / "datasets" / "rsi-internalize-dpo.jsonl"))
    ap.add_argument("--summary-out", default=str(ROOT / "reports" / "rsi-internalize-summary.json"))
    ap.add_argument("--llama-url", default=os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:18081"))
    args = ap.parse_args()

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    if args.experience_dir:
        edir = Path(args.experience_dir)
        if edir.is_dir():
            for jp in sorted(edir.glob("*.jsonl")):
                for line in jp.read_text(encoding="utf-8", errors="replace").splitlines():
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("kind") != "turn":
                        continue
                    data = ev.get("data") or {}
                    prompt = str(data.get("prompt") or "").strip()
                    resp = str(data.get("response") or "").strip()
                    if not prompt or not resp or data.get("tool_calls"):
                        continue
                    # Only internalize turns without unrecovered violations.
                    guards = [str(g) for g in (data.get("tool_guard") or [])]
                    if any("kept_original" in g for g in guards):
                        continue
                    sft, _ = build_internalization_records(
                        prompt=prompt,
                        final_response=resp,
                        source=jp.name,
                        task_id=str(ev.get("id") or ""),
                        passed=True,
                        active_modules=list((data.get("rsi_galaxy") or {}).get("active_modules") or []),
                    )
                    if sft and sft["id"] not in seen_ids:
                        seen_ids.add(sft["id"])
                        sft_rows.append(sft)

    report_pass_counts: dict[str, str] = {}
    for rp in args.report:
        p = Path(rp)
        if not p.is_file():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        tasks = doc.get("tasks") or []
        passed_n = sum(1 for t in tasks if float(t.get("score", 0.0)) >= 1.0)
        report_pass_counts[p.name] = f"{passed_n}/{len(tasks)}"
        for t in tasks:
            if float(t.get("score", 0.0)) < 1.0:
                continue
            tid = str(t.get("id") or "")
            kind = str(t.get("kind") or "task")
            # Emit compact trace metadata anchor for downstream task-specific SFT replay
            sft, _ = build_internalization_records(
                prompt=f"[verified:{p.stem}:{kind}] {tid}",
                final_response=f"PASS score=1.0 duration_s={t.get('duration_s', 0)}",
                source=p.name,
                task_id=tid,
                passed=True,
            )
            if sft and sft["id"] not in seen_ids:
                seen_ids.add(sft["id"])
                sft_rows.append(sft)

    sft_out = Path(args.sft_out)
    dpo_out = Path(args.dpo_out)
    sft_out.parent.mkdir(parents=True, exist_ok=True)
    dpo_out.parent.mkdir(parents=True, exist_ok=True)
    with sft_out.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_out.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    api_key = os.environ.get("BENCH_API_KEY", "")
    lora_status = _check_lora_endpoint(args.llama_url, api_key)
    summary = {
        "schema": "rsi_galaxy.internalize_summary/0.1",
        "sft_records": len(sft_rows),
        "dpo_records": len(dpo_rows),
        "reports_ingested": report_pass_counts,
        "llama_lora_endpoint": lora_status,
        "note": "Datasets written locally (gitignored). Use LoRA/QLoRA fine-tuning and hot-mount via POST /lora-adapters.",
    }
    sum_out = Path(args.summary_out)
    sum_out.parent.mkdir(parents=True, exist_ok=True)
    sum_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
