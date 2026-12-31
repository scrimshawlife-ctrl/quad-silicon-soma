#!/usr/bin/env python3
"""NPU 'Nightly Dreamer' self-forging daemon for Soma on AMD XDNA2 NPU.

Reads real Hermes/Soma experience logs (`experience/*.jsonl`) and failure files
(`datasets/v2-failures.jsonl` or `--eval-report` JSONs), grades turns and
synthesizes DPO preference pairs + a staged candidate handbook ENTIRELY on the
XDNA2 NPU (`http://127.0.0.1:25625/v1`) — 0 MiB GPU VRAM, zero interference
with llama-server's `-np 1` slot.

Fail-closed: never mutates the active BLAKE3 Soma epoch directly. Writes only to
`datasets/npu-dreamed-dpo.jsonl` and `staging/dreamed-handbook-candidate.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK_RE.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def call_npu(base_url: str, model: str, messages: list[dict[str, str]], *, max_tokens: int = 320, timeout_s: float = 45.0) -> str:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer flm"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    return str(((payload.get("choices") or [{}])[0]).get("message", {}).get("content") or "")


def _row_id(source: str, obj: dict[str, Any]) -> str:
    blob = json.dumps({"s": source, "id": obj.get("id") or obj.get("turn_id"), "p": (obj.get("prompt") or "")[:120], "f": (obj.get("failure") or obj.get("response") or "")[:120]}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def load_candidate_items(
    bundle_root: Path,
    extra_failures: list[Path],
    *,
    failures_only: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    items: list[tuple[str, dict[str, Any]]] = []
    exp_dir = bundle_root / "experience"
    if exp_dir.is_dir():
        for p in sorted(exp_dir.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                data = ev.get("data") if isinstance(ev.get("data"), dict) else ev
                if ev.get("kind") == "turn" or data.get("prompt"):
                    is_fail = bool(data.get("tool_guard"))
                    if failures_only and not is_fail:
                        continue
                    prompt = str(data.get("prompt") or "").strip()
                    response = str(data.get("response") or "").strip()
                    if prompt and response:
                        items.append((p.name, {
                            "turn_id": ev.get("id") or "",
                            "prompt": prompt[:1500],
                            "response": response[:1500],
                            "tool_guard": data.get("tool_guard") or [],
                            "is_failure": is_fail,
                        }))
    for fp in extra_failures:
        if not fp.is_file():
            continue
        if fp.suffix == ".jsonl":
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                items.append((fp.name, {
                    "id": obj.get("id") or "",
                    "prompt": str(obj.get("prompt") or obj.get("task") or "")[:1500],
                    "response": str(obj.get("response") or obj.get("output") or obj.get("failure") or "")[:1500],
                    "failure": str(obj.get("failure") or obj.get("note") or obj.get("detail") or "")[:800],
                    "is_failure": True,
                }))
        elif fp.suffix == ".json":
            try:
                doc = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            for t in doc.get("tasks") or []:
                if float(t.get("score", 1.0)) < 1.0:
                    items.append((fp.name, {
                        "id": str(t.get("id") or ""),
                        "prompt": f"Eval task {t.get('id')} ({t.get('kind')})",
                        "response": str(t.get("failure") or "")[:1200],
                        "failure": str(t.get("failure") or "")[:800],
                        "is_failure": True,
                    }))
    return items


def dream_once(
    *,
    bundle_root: Path,
    dpo_out: Path,
    handbook_out: Path,
    state_path: Path,
    extra_failures: list[Path],
    base_url: str,
    model: str,
    limit: int = 10,
    failures_only: bool = False,
) -> dict[str, Any]:
    state: dict[str, Any] = {"seen": [], "lessons": []}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    seen = set(state.get("seen") or [])
    lessons: list[dict[str, str]] = list(state.get("lessons") or [])

    items = load_candidate_items(bundle_root, extra_failures, failures_only=failures_only)
    processed = 0
    dpo_added = 0
    errors = 0

    dpo_out.parent.mkdir(parents=True, exist_ok=True)
    handbook_out.parent.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    sys_prompt = (
        "You are an offline AI coach running on an AMD XDNA2 NPU. Analyze one past agent turn or failure. "
        "Diagnose the root cause, write a concise reusable rule/lesson, and (if flawed) propose a better "
        "chosen answer. Reply JSON ONLY: "
        '{"ok": true/false, "failure_mode": "short_tag", "root_cause": "short sentence", '
        '"lesson": "one concise actionable rule", "chosen": "improved concise answer or empty string"}'
    )

    for source, obj in items:
        if processed >= limit:
            break
        rid = _row_id(source, obj)
        if rid in seen:
            continue
        user_msg = (
            f"SOURCE: {source}\n"
            f"KNOWN_FAILURE: {obj.get('is_failure', False)}\n"
            f"FAILURE_DETAIL: {obj.get('failure') or obj.get('tool_guard') or 'none'}\n"
            f"PROMPT:\n{obj.get('prompt', '')}\n\n"
            f"MODEL_RESPONSE:\n{obj.get('response', '')}"
        )
        try:
            raw = call_npu(base_url, model, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}])
            parsed = _extract_json(raw) or {}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors += 1
            print(f"[dreamer] NPU error on {rid}: {exc}", flush=True)
            continue

        seen.add(rid)
        processed += 1
        ok = bool(parsed.get("ok", not obj.get("is_failure")))
        fmode = str(parsed.get("failure_mode") or "unknown").strip()[:64]
        root_cause = str(parsed.get("root_cause") or "").strip()[:300]
        lesson = str(parsed.get("lesson") or "").strip()[:240]
        chosen = str(parsed.get("chosen") or "").strip()[:1500]

        if lesson:
            lessons.append({"id": rid, "source": source, "failure_mode": fmode, "rule": lesson})
        if (not ok or obj.get("is_failure")) and chosen:
            dpo_row = {
                "id": rid,
                "source": source,
                "prompt": obj.get("prompt", ""),
                "chosen": chosen,
                "rejected": obj.get("response", ""),
                "failure_mode": fmode,
                "root_cause": root_cause,
                "dreamed_by": f"xdna2-npu:{model}",
                "ts": int(time.time()),
            }
            with dpo_out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(dpo_row, ensure_ascii=False) + "\n")
            dpo_added += 1

    # Deduplicate lessons by normalized text
    dedup_lessons: list[dict[str, str]] = []
    seen_rules: set[str] = set()
    for l in lessons:
        norm = re.sub(r"\W+", " ", l.get("rule", "").lower()).strip()
        if norm and norm not in seen_rules:
            seen_rules.add(norm)
            dedup_lessons.append(l)

    candidate = {
        "schema": "soma.handbook_candidate/0.1",
        "generated_by": f"xdna2-npu:{model}",
        "updated_at": int(time.time()),
        "promote_note": "Review rules manually and gate with soma_contract.evaluate_gate before promoting into an active epoch.",
        "lesson_count": len(dedup_lessons),
        "invariants": dedup_lessons[-40:],
    }
    handbook_out.write_text(json.dumps(candidate, indent=2, ensure_ascii=False), encoding="utf-8")
    state_path.write_text(json.dumps({"seen": sorted(seen), "lessons": dedup_lessons}, indent=2), encoding="utf-8")

    return {
        "processed": processed,
        "skipped_seen": len(seen) - processed,
        "dpo_added": dpo_added,
        "total_lessons": len(dedup_lessons),
        "errors": errors,
        "dpo_out": str(dpo_out),
        "handbook_out": str(handbook_out),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NPU Nightly Dreamer daemon for Soma")
    ap.add_argument("--bundle", default="/home/myslef/.gemini/antigravity/scratch/selfforge-soma/selfforge-35b.soma")
    ap.add_argument("--dpo-out", default="/home/myslef/.gemini/antigravity/scratch/selfforge-soma/datasets/npu-dreamed-dpo.jsonl")
    ap.add_argument("--handbook-out", default="/home/myslef/.gemini/antigravity/scratch/selfforge-soma/selfforge-35b.soma/staging/dreamed-handbook-candidate.json")
    ap.add_argument("--state", default="/home/myslef/.gemini/antigravity/scratch/selfforge-soma/selfforge-35b.soma/staging/dreamer-state.json")
    ap.add_argument("--extra", action="append", default=[], help="Extra failure JSONL or eval report JSON path")
    ap.add_argument("--base-url", default="http://127.0.0.1:25625/v1")
    ap.add_argument("--model", default="qwen3.5:2b")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--failures-only", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=30)
    args = ap.parse_args()

    bundle_root = Path(args.bundle)
    dpo_out = Path(args.dpo_out)
    handbook_out = Path(args.handbook_out)
    state_path = Path(args.state)
    extra = [Path(p) for p in args.extra]

    if args.watch and not args.once:
        print(f"npu_dreamer watching {bundle_root} every {args.interval}s via {args.base_url} ({args.model})", flush=True)
        while True:
            res = dream_once(
                bundle_root=bundle_root,
                dpo_out=dpo_out,
                handbook_out=handbook_out,
                state_path=state_path,
                extra_failures=extra,
                base_url=args.base_url,
                model=args.model,
                limit=args.limit,
                failures_only=args.failures_only,
            )
            print(json.dumps(res), flush=True)
            time.sleep(args.interval)
    else:
        res = dream_once(
            bundle_root=bundle_root,
            dpo_out=dpo_out,
            handbook_out=handbook_out,
            state_path=state_path,
            extra_failures=extra,
            base_url=args.base_url,
            model=args.model,
            limit=args.limit,
            failures_only=args.failures_only,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
