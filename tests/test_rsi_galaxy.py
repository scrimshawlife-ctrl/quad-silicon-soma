"""Tests for native Quad-Silicon RSI-Galaxy selective harness engine."""
from __future__ import annotations

from quad_soma.rsi_galaxy import (
    HarnessPolicy,
    ParetoEntry,
    build_internalization_records,
    compact_oversized_tool_messages,
    compute_pareto_frontier,
    select_active_modules,
    skeletonize_text,
)


def test_selective_module_activation():
    pol = HarnessPolicy(enabled=True, compact_enabled=True, compact_char_threshold=100)
    simple = select_active_modules(pol, "Say hello.", [], has_tools=False)
    assert simple.active == []
    assert simple.injected_guidance == []

    hard = select_active_modules(
        pol,
        "Compute the top 2 regions by absolute sales increase from CSV.",
        [{"role": "tool", "name": "read", "content": "x" * 200}],
        has_tools=True,
    )
    assert "tool" in hard.active
    assert "plan" in hard.active
    assert "compact" in hard.active
    assert hard.injected_guidance


def test_compact_oversized_tool_messages():
    msgs = [{"role": "tool", "name": "read", "content": "HEAD" + ("a" * 600) + "TAIL"}]
    out, n = compact_oversized_tool_messages(msgs, threshold_chars=200)
    assert n == 1
    assert "compacted" in out[0]["content"]
    assert out[0]["content"].startswith("HEAD")
    assert out[0]["content"].endswith("TAIL")


def test_skeletonize_and_internalization_records():
    raw = "Sure! Let me help you.\n```python\ndef f(): return 1\n```\nAll set!"
    skel = skeletonize_text(raw)
    assert "```python\ndef f(): return 1\n```" in skel
    assert not skel.startswith("Sure!")
    sft, dpo = build_internalization_records(
        prompt="Write f()",
        final_response=raw,
        initial_response="def f(): return 0",
        task_id="t1",
        passed=True,
        active_modules=["plan"],
    )
    assert sft is not None and sft["messages"][1]["content"] == skel
    assert dpo is not None and dpo["chosen"] == skel and dpo["rejected"] == "def f(): return 0"

    sft_bad, dpo_bad = build_internalization_records(prompt="x", final_response="y", passed=False)
    assert sft_bad is None and dpo_bad is None


def test_pareto_frontier():
    entries = [
        ParetoEntry("g0", "bare", 0.81, 0.70, 0.50, 17.0),
        ParetoEntry("g1", "cpu", 0.95, 0.80, 0.92, 17.35),
        ParetoEntry("g2", "gen2b", 0.95, 0.80, 1.00, 2.34),
        ParetoEntry("g3", "sys1", 0.976, 0.90, 1.00, 7.28),
        ParetoEntry("g4", "turbo", 0.976, 0.90, 1.00, 15.0),
    ]
    front = {e.generation for e in compute_pareto_frontier(entries)}
    assert "g4" in front and "g1" in front
    assert "g2" not in front and "g3" not in front
