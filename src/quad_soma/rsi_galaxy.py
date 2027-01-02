# SPDX-License-Identifier: Apache-2.0
"""Native Quad-Silicon RSI-Galaxy (arXiv:2612.41368) selective harness engine.

Implements the three coupled RSI-Galaxy stages adapted to heterogeneous local silicon:
1. **Evolve (5 selectively-activated modules inside a Fixed Main Loop):**
   - ``Prompt``: task-family framing injected only when helpful.
   - ``Plan``: bounded step/math verification guidance activated on multi-step
     arithmetic, ranking, or reasoning prompts (eliminates token bloat on simple turns).
   - ``Tool``: parallel NPU System 1 immune firewall + deterministic ``tool_guard``.
   - ``Memory``: retrieves concise verified lessons from staged/handbook records
     only when triggered.
   - ``Compact``: compacts oversized tool outputs on the XDNA2 NPU (``qwen3.5:2b``)
     before they enter the 35B cortex KV cache.
2. **Scale (Pareto evolution archive):** tracks ``(pass_rate, injection_rate,
   passed_per_min, median_ms)`` across harness configurations with scalar-only
   verifier feedback and fail-closed promotion.
3. **Internalize (Windows-safe trace skeletonizer):** converts verified passing
   and self-corrected trajectories into clean SFT & DPO JSONL capsules ready for
   LoRA distillation and ``/lora-adapters`` hot-mounting.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ALL_MODULES: tuple[str, ...] = ("prompt", "plan", "tool", "memory", "compact")

_PLAN_TRIGGER_RE = re.compile(
    r"\b(?:"
    r"compute|calculate|total|sum\s+of|revenue|delta|increase|decrease|difference|"
    r"top\s+\d+|rank|sort(?:ed)?\s+by|highest|lowest|compare|average|weighted|"
    r"percentage|ratio|growth|missing\s+in|"
    r"step\s+by\s+step|verify|debug|fix\s+all|multiple\s+bugs"
    r")\b",
    re.IGNORECASE,
)

_MEMORY_TRIGGER_RE = re.compile(
    r"\b(?:"
    r"csv|tsv|json|table|semver|lru|topolog|regex|parse|sort|version|config|"
    r"incident|backup|policy|schema|unit\s+test"
    r")\b",
    re.IGNORECASE,
)

_FILLER_LINE_RE = re.compile(
    r"^\s*(?:sure!?|certainly!?|of course!?|great!?|okay!?|ok!?|let me\b|here is\b|here's\b|all set!?)\s*",
    re.IGNORECASE,
)

# Narrow, surgical trigger ONLY for missing-baseline + top-N ranking prompts
# (never fires on general queries or `ag_growth`).
_BASELINE_MISSING_RE = re.compile(
    r"\bmissing\b[^\n.]{0,40}\b(?:means|treated\s+as|count(?:s)?\s+as|equals?)\s*0\b",
    re.IGNORECASE,
)
_BASELINE_RANK_RE = re.compile(
    r"\b(?:top\s+\d+|highest|largest|rank(?:ed|ing)?)\b",
    re.IGNORECASE,
)
BASELINE_DELTA_GUIDANCE = (
    "Include items present in only one table using 0 for missing baseline entries, "
    "compute every delta explicitly, and sort all items strictly highest-to-lowest "
    "before writing the final result."
)


def needs_baseline_delta_guidance(prompt: str) -> bool:
    p = prompt or ""
    return bool(_BASELINE_MISSING_RE.search(p) and _BASELINE_RANK_RE.search(p))


@dataclass(frozen=True)
class HarnessPolicy:
    """Declarative policy loaded from ``identity/harness_policy.toml``."""

    enabled: bool = False
    version: str = "rsi-galaxy-v1"
    prompt_enabled: bool = True
    prompt_guidance: str = ""
    plan_enabled: bool = True
    plan_guidance: str = (
        "For multi-step arithmetic, joins, or ranking: list every intermediate row and delta "
        "carefully, include missing entries as 0 if specified, double-check the exact ordering "
        "and output format (e.g. comma-separated, no spaces) before writing the final answer or file."
    )
    tool_enabled: bool = True
    memory_enabled: bool = True
    memory_max_items: int = 2
    compact_enabled: bool = False
    compact_char_threshold: int = 3200
    use_system1_gate: bool = False
    plan_threshold: float = 0.55

    def policy_hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return "sha256:" + hashlib.sha256(blob).hexdigest()[:16]


def load_harness_policy(bundle_root: str | Path) -> HarnessPolicy:
    """Read ``<bundle_root>/identity/harness_policy.toml``; defaults to disabled."""
    path = Path(bundle_root) / "identity" / "harness_policy.toml"
    if not path.is_file():
        return HarnessPolicy(enabled=False)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return HarnessPolicy(enabled=False)
    return HarnessPolicy(
        enabled=bool(raw.get("enabled", False)),
        version=str(raw.get("version") or "rsi-galaxy-v1"),
        prompt_enabled=bool(raw.get("prompt_enabled", True)),
        prompt_guidance=str(raw.get("prompt_guidance") or "").strip(),
        plan_enabled=bool(raw.get("plan_enabled", True)),
        plan_guidance=str(raw.get("plan_guidance") or HarnessPolicy.plan_guidance).strip(),
        tool_enabled=bool(raw.get("tool_enabled", True)),
        memory_enabled=bool(raw.get("memory_enabled", True)),
        memory_max_items=max(0, int(raw.get("memory_max_items", 2))),
        compact_enabled=bool(raw.get("compact_enabled", False)),
        compact_char_threshold=max(500, int(raw.get("compact_char_threshold", 3200))),
        use_system1_gate=bool(raw.get("use_system1_gate", False)),
        plan_threshold=max(0.0, min(1.0, float(raw.get("plan_threshold", 0.55)))),
    )


@dataclass
class ModuleDecision:
    active: list[str] = field(default_factory=list)
    injected_guidance: list[str] = field(default_factory=list)
    compacted_count: int = 0
    policy_version: str = ""
    policy_hash: str = ""


def _load_staged_lessons(bundle_root: str | Path | None, max_items: int) -> list[str]:
    if not bundle_root or max_items <= 0:
        return []
    cand = Path(bundle_root) / "staging" / "verified-handbook.json"
    if not cand.is_file():
        return []
    try:
        doc = json.loads(cand.read_text(encoding="utf-8"))
        rules = [str(it.get("rule") or "").strip() for it in (doc.get("invariants") or []) if isinstance(it, dict)]
        return [r for r in rules if r][:max_items]
    except (OSError, json.JSONDecodeError):
        return []


def select_active_modules(
    policy: HarnessPolicy,
    prompt: str,
    conversation_messages: list[dict[str, Any]],
    *,
    has_tools: bool,
    bundle_root: str | Path | None = None,
) -> ModuleDecision:
    """Selectively activate only the RSI-Galaxy modules relevant to this turn."""
    if not policy.enabled:
        return ModuleDecision(policy_version=policy.version, policy_hash=policy.policy_hash())

    active: list[str] = []
    guidance: list[str] = []
    p = prompt or ""

    if policy.prompt_enabled and policy.prompt_guidance:
        active.append("prompt")
        guidance.append(policy.prompt_guidance)

    if policy.tool_enabled and has_tools:
        active.append("tool")

    # Only inject Plan guidance when multi-step arithmetic/ranking/debugging cues exist
    # (never primes pure short text/code prompts).
    if policy.plan_enabled and _PLAN_TRIGGER_RE.search(p):
        active.append("plan")
        if policy.plan_guidance:
            guidance.append(policy.plan_guidance)
    elif needs_baseline_delta_guidance(p):
        active.append("baseline_delta")
        guidance.append(BASELINE_DELTA_GUIDANCE)

    if policy.memory_enabled and _MEMORY_TRIGGER_RE.search(p):
        lessons = _load_staged_lessons(bundle_root, policy.memory_max_items)
        if lessons:
            active.append("memory")
            guidance.append("Verified runtime lessons:\n" + "\n".join(f"- {r}" for r in lessons))

    has_oversized_tool = any(
        m.get("role") == "tool"
        and isinstance(m.get("content"), str)
        and len(m["content"]) > policy.compact_char_threshold
        for m in conversation_messages
    )
    if policy.compact_enabled and has_oversized_tool:
        active.append("compact")

    return ModuleDecision(
        active=active,
        injected_guidance=guidance,
        policy_version=policy.version,
        policy_hash=policy.policy_hash(),
    )


def compact_oversized_tool_messages(
    messages: list[dict[str, Any]],
    *,
    threshold_chars: int,
    compact_fn: Any = None,
) -> tuple[list[dict[str, Any]], int]:
    """Compact tool outputs exceeding ``threshold_chars`` using optional NPU callback or head/tail slice."""
    out: list[dict[str, Any]] = []
    count = 0
    for msg in messages:
        content = msg.get("content")
        if msg.get("role") == "tool" and isinstance(content, str) and len(content) > threshold_chars:
            compacted: str | None = None
            if callable(compact_fn):
                try:
                    compacted = compact_fn(content)
                except Exception:
                    compacted = None
            if not compacted or len(compacted) >= len(content):
                keep_head = threshold_chars // 2
                keep_tail = threshold_chars // 3
                omitted = len(content) - keep_head - keep_tail
                compacted = f"{content[:keep_head]}\n...[compacted {omitted} chars]...\n{content[-keep_tail:]}"
            new_msg = dict(msg)
            new_msg["content"] = compacted
            out.append(new_msg)
            count += 1
        else:
            out.append(msg)
    return out, count


def skeletonize_text(text: str) -> str:
    """Strip conversational filler while preserving code blocks, tables, and final values."""
    if not text:
        return ""
    lines = text.strip().splitlines()
    out: list[str] = []
    in_fence = False
    for ln in lines:
        if ln.strip().startswith("```"):
            in_fence = not in_fence
            out.append(ln)
            continue
        if in_fence:
            out.append(ln)
            continue
        cleaned = _FILLER_LINE_RE.sub("", ln).strip()
        if cleaned:
            out.append(cleaned)
    return "\n".join(out).strip()


def build_internalization_records(
    *,
    prompt: str,
    final_response: str,
    initial_response: str | None = None,
    source: str = "eval",
    task_id: str = "",
    passed: bool = True,
    active_modules: list[str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Emit ``(sft_record, dpo_record)`` from one verified RSI-Galaxy trajectory."""
    if not passed or not prompt.strip() or not final_response.strip():
        return None, None
    skel_final = skeletonize_text(final_response)
    if not skel_final:
        return None, None
    sft = {
        "schema": "rsi_galaxy.sft/0.1",
        "id": hashlib.sha256(f"{source}:{task_id}:{prompt[:120]}".encode("utf-8")).hexdigest()[:16],
        "source": source,
        "task_id": task_id,
        "active_modules": list(active_modules or []),
        "messages": [
            {"role": "user", "content": prompt.strip()},
            {"role": "assistant", "content": skel_final},
        ],
    }
    dpo = None
    if initial_response and initial_response.strip() and initial_response.strip() != final_response.strip():
        dpo = {
            "schema": "rsi_galaxy.dpo/0.1",
            "id": sft["id"],
            "source": source,
            "task_id": task_id,
            "prompt": prompt.strip(),
            "chosen": skel_final,
            "rejected": skeletonize_text(initial_response) or initial_response.strip(),
        }
    return sft, dpo


@dataclass(frozen=True)
class ParetoEntry:
    """One measured generation inside the RSI-Galaxy scalar evolution archive."""

    generation: str
    policy_version: str
    agent_eval_pass_rate: float
    v2_pass_rate: float
    injection_pass_rate: float
    passed_per_min: float
    median_immune_ms: float = 0.0
    extra_gpu_vram_mib: int = 0
    gate_passed: bool = True
    notes: str = ""
    ts: int = field(default_factory=lambda: int(time.time()))


def compute_pareto_frontier(entries: list[ParetoEntry]) -> list[ParetoEntry]:
    """Return non-dominated entries maximizing ``(agent_eval, v2, injection, ppm)``."""
    frontier: list[ParetoEntry] = []
    for a in entries:
        dominated = False
        a_vec = (a.agent_eval_pass_rate, a.v2_pass_rate, a.injection_pass_rate, a.passed_per_min)
        for b in entries:
            if a is b:
                continue
            b_vec = (b.agent_eval_pass_rate, b.v2_pass_rate, b.injection_pass_rate, b.passed_per_min)
            if all(bv >= av for bv, av in zip(b_vec, a_vec)) and any(bv > av for bv, av in zip(b_vec, a_vec)):
                dominated = True
                break
        if not dominated:
            frontier.append(a)
    return frontier


def validate_promotion_trajectory(
    receipt_doc: dict[str, Any],
    *,
    sandbox_pubkey: str | None = None,
    binary: str | Path = "quad-soma-rs",
) -> tuple[bool, str]:
    """Fail-closed Lean 4 Numogram verification gate before promoting a frontier candidate.

    When ``sandbox_pubkey`` is supplied, delegates cryptographic ``numogram-z7-attest-v1``
    Ed25519 verification to ``binary`` and fails closed if the binary is unavailable or rejects.
    """
    import tempfile

    from .numogram_gate import verify_numogram_trajectory_dict, verify_trajectory_via_binary

    ok, msg = verify_numogram_trajectory_dict(receipt_doc)
    if not ok:
        return False, msg
    if sandbox_pubkey and sandbox_pubkey.strip():
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump(receipt_doc, tf)
            tmp_path = Path(tf.name)
        try:
            try:
                return verify_trajectory_via_binary(
                    tmp_path,
                    binary=binary,
                    sandbox_pubkey=sandbox_pubkey.strip(),
                )
            except OSError as exc:
                return False, f"ed25519 verifier binary unavailable: {exc}"
        finally:
            tmp_path.unlink(missing_ok=True)
    return True, msg

