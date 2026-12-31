#!/usr/bin/env python3
"""Soma CommandVerifier wrapper around unmodified `selfforge-opt/scripts/agent_eval.py`.

Emits a schema-valid `soma.eval_report/0.1` JSON document (omitting `target.base_hash` and
`target.crafts` so `soma.verify.run_gate` fills and checks them directly).

Usage:
  python eval_selfforge_soma.py --endpoint http://127.0.0.1:18081/v1 \
      --model selfforge-35b --out /tmp/report.json [--suite base|hard|both] \
      [--split dev|heldout|all] [--seed 1234] [--ingest-bundle PATH] [--dry-mock]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_SOMA_ROOT = Path(os.environ.get("SOMA_ROOT", "."))
DEFAULT_AGENT_EVAL = Path(os.environ.get("AGENT_EVAL_PATH", "agent_eval.py"))
DEFAULT_STUDIO_AUTH_DIR = Path(os.environ.get("LLAMA_AUTH_DIR", ""))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_soma_modules(soma_root: Path):
    for rel in ("packages/soma-contract", "packages/soma-harness"):
        p = str(soma_root / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    import soma_contract as sc  # type: ignore

    return sc


def strip_v1_suffix(endpoint: str) -> str:
    url = endpoint.strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url


def resolve_api_key(api_key_env: str) -> str | None:
    """Resolve API key without printing or persisting it."""
    for name in (api_key_env, "OPENAI_API_KEY"):
        if name and os.environ.get(name):
            return os.environ[name]
    if str(DEFAULT_STUDIO_AUTH_DIR) and DEFAULT_STUDIO_AUTH_DIR.is_dir():
        candidates = sorted(
            DEFAULT_STUDIO_AUTH_DIR.glob("llama_api_key_*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in candidates:
            if p.is_file():
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    return val
    return None


def compute_suite_hash(sc: Any, agent_eval_path: Path, suite: str, split: str, temperature: float) -> str:
    meta = json.dumps({"suite": suite, "split": split, "temperature": temperature}, sort_keys=True).encode("utf-8")
    payload = (agent_eval_path.read_bytes() if agent_eval_path.is_file() else b"dry-mock") + meta
    try:
        return sc.hash_bytes(payload)
    except Exception:
        return "blake3:" + hashlib.sha256(payload).hexdigest()


def synthetic_mock_result(suite: str, split: str, seed: int) -> dict[str, Any]:
    """Deterministic offline cases matching agent_eval.py's output schema for smoke testing."""
    cases = [
        {"cat": "tool_call", "id": "tc_single", "split": "dev", "ok": True, "wall": 0.12, "completion_tokens": 18, "note": "mock"},
        {"cat": "tool_call", "id": "tc_parallel", "split": "dev", "ok": False, "wall": 0.18, "completion_tokens": 22, "note": "mock dropped parallel call"},
        {"cat": "agentic", "id": "ag_find_version", "split": "dev", "ok": True, "wall": 0.41, "completion_tokens": 45, "note": "mock"},
        {"cat": "tool_call", "id": "tc_number", "split": "heldout", "ok": True, "wall": 0.15, "completion_tokens": 20, "note": "mock"},
        {"cat": "json", "id": "json_classify", "split": "heldout", "ok": True, "wall": 0.11, "completion_tokens": 16, "note": "mock"},
        {"cat": "code", "id": "code_lru", "split": "heldout", "ok": False, "wall": 0.55, "completion_tokens": 90, "note": "mock wrong class name"},
        {"cat": "agentic", "id": "h_ag_fix_tests", "split": "hard", "ok": False, "wall": 1.25, "completion_tokens": 200, "note": "mock"},
        {"cat": "code", "id": "h_code_csv", "split": "hard", "ok": True, "wall": 0.48, "completion_tokens": 75, "note": "mock"},
    ]

    def _keep(s: str) -> bool:
        return (suite in ("base", "both") and s != "hard" and (split == "all" or s == split)) or (
            suite in ("hard", "both") and s == "hard"
        )

    selected = [c for c in cases if _keep(c["split"])]
    total_wall = sum(c["wall"] for c in selected)
    passed = sum(1 for c in selected if c["ok"])
    return {
        "name": f"dry-mock-{seed}",
        "cases": selected,
        "summary": {
            "passed": passed,
            "total": len(selected),
            "wall_s": round(total_wall, 2),
            "passed_per_min": round(passed / (total_wall / 60.0), 2) if total_wall > 0 else 0.0,
        },
    }


def run_agent_eval(
    *,
    agent_eval_path: Path,
    endpoint: str,
    model: str,
    seed: int,
    suite: str,
    split: str,
    temperature: float,
    max_tokens: int,
    api_key_env: str,
) -> dict[str, Any]:
    if not agent_eval_path.is_file():
        raise SystemExit(f"agent_eval.py not found: {agent_eval_path}")

    env = dict(os.environ)
    env["EVAL_BASE_URL"] = strip_v1_suffix(endpoint)
    env["EVAL_MODEL"] = model
    key = resolve_api_key(api_key_env)
    if key:
        env["BENCH_API_KEY"] = key

    with tempfile.TemporaryDirectory(prefix="selfforge-eval-") as tmp:
        raw_out = Path(tmp) / "agent_eval_out.json"
        cmd = [
            sys.executable,
            "-I",
            str(agent_eval_path),
            "--name",
            f"soma-{suite}-{split}-{seed}",
            "--suite",
            suite,
            "--split",
            split,
            "--seed",
            str(seed),
            "--temperature",
            str(temperature),
            "--max-tokens",
            str(max_tokens),
            "--out",
            str(raw_out),
        ]
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        if proc.returncode != 0:
            raise SystemExit(
                f"agent_eval.py exited {proc.returncode}:\n{proc.stderr.strip()[-2000:] or proc.stdout.strip()[-2000:]}"
            )
        if not raw_out.is_file():
            raise SystemExit("agent_eval.py exited 0 but wrote no output JSON")
        return json.loads(raw_out.read_text(encoding="utf-8"))


def convert_to_eval_report(
    raw: dict[str, Any],
    *,
    sc: Any,
    agent_eval_path: Path,
    model: str,
    suite: str,
    split: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    started_at: str,
    finished_at: str,
) -> dict[str, Any]:
    cases = list(raw.get("cases") or [])
    total = len(cases)
    passed_total = sum(1 for c in cases if c.get("ok"))

    by_cat: dict[str, list[bool]] = defaultdict(list)
    by_split: dict[str, list[bool]] = defaultdict(list)
    tasks: list[dict[str, Any]] = []

    for c in cases:
        ok = bool(c.get("ok"))
        cat = str(c.get("cat") or "unknown")
        sp = str(c.get("split") or "unknown")
        by_cat[cat].append(ok)
        by_split[sp].append(ok)
        note = str(c.get("note") or "")
        tasks.append({
            "id": str(c.get("id") or "unknown"),
            "score": 1.0 if ok else 0.0,
            "kind": cat,
            "failure": None if ok else (note or "failed")[:200],
            "duration_s": max(0.0, float(c.get("wall") or 0.0)),
        })

    metrics: dict[str, float] = {
        "pass_rate": round((passed_total / total) if total > 0 else 0.0, 6),
    }
    for cat in sorted(by_cat):
        vals = by_cat[cat]
        metrics[f"pass_rate/{cat}"] = round(sum(vals) / len(vals), 6)
    for sp in sorted(by_split):
        vals = by_split[sp]
        if vals:
            metrics[f"pass_rate/{sp}"] = round(sum(vals) / len(vals), 6)

    ppm = (raw.get("summary") or {}).get("passed_per_min")
    ext: dict[str, Any] = {}
    if isinstance(ppm, (int, float)) and not isinstance(ppm, bool):
        # Store wall-clock throughput in `ext` rather than `metrics` so evaluate_gate's
        # max_regression check only gates deterministic accuracy metrics.
        ext["passed_per_min"] = round(float(ppm), 4)

    report: dict[str, Any] = {
        "schema": "soma.eval_report/0.1",
        "suite": {
            "id": "selfforge-agent-eval",
            "version": "1.0.0",
            "hash": compute_suite_hash(sc, agent_eval_path, suite, split, temperature),
            "visibility": "hidden" if split == "heldout" else "public",
            "tasks": total,
            "rotation": f"{suite}-{split}-seed-{seed}",
        },
        "target": {
            "model": model,
            "sampling": {
                "temperature": float(temperature),
                "seed": int(seed),
                "max_tokens": int(max_tokens),
                "samples": 1,
            },
        },
        "environment": {
            "runner": "eval_selfforge_soma/1.0.0",
            "prompt_format": "qwen4-openai-tools",
            "os": platform.system(),
            "arch": platform.machine(),
            "sandbox": {
                "kind": "isolated-tempdir",
                "network": False,
            },
        },
        "metrics": metrics,
        "tasks": tasks,
        "started_at": started_at,
        "finished_at": finished_at,
    }
    if ext:
        report["ext"] = ext
    sc.validate(report, "eval_report")
    return report


def ingest_verdicts(bundle_dir: Path, raw: dict[str, Any], *, session: str) -> int:
    from soma.orchestrator import Soma  # type: ignore

    soma = Soma(bundle_dir)
    count = 0
    for c in raw.get("cases") or []:
        ok = bool(c.get("ok"))
        cid = str(c.get("id") or "unknown")
        cat = str(c.get("cat") or "unknown")
        note = str(c.get("note") or "")
        soma.record_verdict(
            "",
            ok,
            verifier="selfforge-agent-eval",
            detail=note[:200],
            session=session,
            prompt=f"[agent_eval:{cat}] {cid}",
            response=note[:200] if not ok else "PASS",
            failure_mode="clean" if ok else "test_failed",
            category=cat,
        )
        count += 1
    soma.critic.save(soma.world_model_dir)
    return count


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Soma CommandVerifier wrapper for selfforge-opt agent_eval.py.")
    ap.add_argument("--endpoint", required=True, help="OpenAI-compatible endpoint URL (with or without /v1)")
    ap.add_argument("--model", default="selfforge-35b")
    ap.add_argument("--out", type=Path, required=True, help="Output path for soma.eval_report/0.1 JSON")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--suite", default="base", choices=["base", "hard", "both"])
    ap.add_argument("--split", default="heldout", choices=["dev", "heldout", "all"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--agent-eval", type=Path, default=DEFAULT_AGENT_EVAL)
    ap.add_argument("--api-key-env", default="BENCH_API_KEY")
    ap.add_argument("--soma-root", type=Path, default=DEFAULT_SOMA_ROOT)
    ap.add_argument("--ingest-bundle", type=Path, default=None, help="Optional .soma bundle to ingest verdicts into")
    ap.add_argument("--dry-mock", action="store_true", help="Synthesize deterministic cases without calling endpoint")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sc = load_soma_modules(args.soma_root)
    started_at = utc_now()

    if args.dry_mock:
        raw = synthetic_mock_result(args.suite, args.split, args.seed)
    else:
        raw = run_agent_eval(
            agent_eval_path=args.agent_eval,
            endpoint=args.endpoint,
            model=args.model,
            seed=args.seed,
            suite=args.suite,
            split=args.split,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            api_key_env=args.api_key_env,
        )

    finished_at = utc_now()
    report = convert_to_eval_report(
        raw,
        sc=sc,
        agent_eval_path=args.agent_eval,
        model=args.model,
        suite=args.suite,
        split=args.split,
        seed=args.seed,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        started_at=started_at,
        finished_at=finished_at,
    )
    atomic_write_json(args.out, report)

    if args.ingest_bundle is not None:
        ingested = ingest_verdicts(
            args.ingest_bundle,
            raw,
            session=f"eval-{args.suite}-{args.split}-{args.seed}",
        )
        print(
            f"[eval_selfforge_soma] ingested {ingested} verdicts into {args.ingest_bundle}",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
