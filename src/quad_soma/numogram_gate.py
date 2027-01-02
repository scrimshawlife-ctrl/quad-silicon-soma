# SPDX-License-Identifier: Apache-2.0
"""Fail-closed Lean 4 Numogram RSI lifecycle gate and `mcpfs` helper for Quad-Silicon Soma.

Mirrors the verified `scrimshawlife-ctrl/numogram-lean` (`v0.4.0`) transition table and
`z7` (`sandbox_verify`) dominator rule in pure Python (using `quad_soma.receipts` for
canonical SHA-256 verification), and provides helpers to delegate Ed25519 `z7` attestation
checks to `quad-soma-rs` / `numogram-rsi` or to a live `GuardedMcpfsBridge` mount.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .mcpfs_bridge import GuardedMcpfsBridge
from .receipts import verify_receipt_dict

TRAJECTORY_SCHEMA = "numogram.rsi_trajectory/0.1"

REGION_BY_ZONE: dict[int, str] = {
    0: "plex",
    1: "torque",
    2: "torque",
    3: "warp",
    4: "torque",
    5: "torque",
    6: "warp",
    7: "torque",
    8: "torque",
    9: "plex",
}

ROLE_BY_ZONE: dict[int, str] = {
    0: "rollback_null",
    1: "baseline_anchor",
    2: "candidate_patch",
    3: "promoted_active",
    4: "compress_distill",
    5: "pareto_gate",
    6: "promoted_archive",
    7: "sandbox_verify",
    8: "adversarial_audit",
    9: "quarantined",
}

PRE_VERIFY_ZONES = frozenset({0, 1, 8, 9})


def _syzygy(z: int) -> int:
    return 9 - z


def _current(z: int) -> int:
    s = 9 - z
    return max(z, s) - min(z, s)


def _channel(z: int) -> int:
    tri = (z * (z + 1)) // 2
    if tri == 0:
        return 0
    return 1 + ((tri - 1) % 9)


RESOLVE_EVENT: dict[tuple[str, int], tuple[str, int]] = {
    ("audit_pressure", 1): ("syzygy", _syzygy(1)),
    ("trigger_quarantine", 8): ("channel", _channel(8)),
    ("purge_rollback", 9): ("syzygy", _syzygy(9)),
    ("restore_quarantine", 0): ("syzygy", _syzygy(0)),
    ("dispatch_verify", 1): ("current", _current(1)),
    ("dispatch_verify", 8): ("current", _current(8)),
    ("draft_candidate", 7): ("syzygy", _syzygy(7)),
    ("reverify_draft", 2): ("syzygy", _syzygy(2)),
    ("advance_to_gate", 7): ("current", _current(7)),
    ("fast_promote", 2): ("channel", _channel(2)),
    ("compress_pass", 5): ("syzygy", _syzygy(5)),
    ("re_gate_compressed", 4): ("syzygy", _syzygy(4)),
    ("verified_promote", 5): ("channel", _channel(5)),
    ("archive_seal", 3): ("syzygy", _syzygy(3)),
    ("archive_seal", 6): ("syzygy", _syzygy(6)),
    ("soft_reset", 1): ("channel", _channel(1)),
    ("soft_reset", 4): ("channel", _channel(4)),
    ("soft_reset", 7): ("channel", _channel(7)),
    ("complete_cycle", 4): ("current", _current(4)),
    ("complete_cycle", 5): ("current", _current(5)),
}


def _strict_zone(value: Any, label: str) -> tuple[int | None, str]:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= 9):
        return None, f"invalid {label}: {value!r}"
    return value, ""


def _strict_nonneg_int(value: Any, label: str) -> tuple[int | None, str]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None, f"invalid {label}: {value!r}"
    return value, ""


def verify_numogram_trajectory_dict(doc: dict[str, Any]) -> tuple[bool, str]:
    """Fail-closed verifier matching `numogram-lean`'s `verify_trajectory_receipt`.

    Checks `quad-soma-receipt-v1` canonical SHA-256 seal, schema, zone/role/region
    metadata, legal transition edges, fuel budget arithmetic, `z7` verification
    dominator, and minimum 3-step promotion depth.
    """
    ok, sha_or_err = verify_receipt_dict(doc)
    if not ok:
        return False, sha_or_err
    if doc.get("schema") != TRAJECTORY_SCHEMA:
        return False, f"invalid trajectory schema: {doc.get('schema')!r}"

    cur, err = _strict_zone(doc.get("initial_zone"), "initial_zone")
    if cur is None:
        return False, err
    init_zone = cur
    recorded_final, err = _strict_zone(doc.get("final_zone"), "final_zone")
    if recorded_final is None:
        return False, err
    init_budget, err = _strict_nonneg_int(doc.get("initial_budget"), "initial_budget")
    if init_budget is None:
        return False, err
    recorded_rem, err = _strict_nonneg_int(doc.get("remaining_budget"), "remaining_budget")
    if recorded_rem is None:
        return False, err
    recorded_verify = doc.get("visited_verify")
    if not isinstance(recorded_verify, bool):
        return False, "missing boolean visited_verify"
    transitions = doc.get("transitions")
    if not isinstance(transitions, list):
        return False, "missing transitions list"

    budget = init_budget
    visited_verify = cur == 7
    left_pre_verify = cur not in PRE_VERIFY_ZONES

    for idx, tr in enumerate(transitions):
        if not isinstance(tr, dict):
            return False, f"transition {idx} must be an object"
        if budget == 0:
            return False, f"transition {idx} exceeds initial_budget"
        rec_idx, err = _strict_nonneg_int(tr.get("index"), f"transition[{idx}].index")
        if rec_idx != idx:
            return False, f"transition index mismatch: expected {idx}, got {tr.get('index')!r}"
        ev = tr.get("event")
        kind = tr.get("kind")
        if not isinstance(ev, str) or not isinstance(kind, str):
            return False, f"transition {idx} missing string event/kind"
        src, err = _strict_zone(tr.get("from"), f"transition[{idx}].from")
        if src is None:
            return False, err
        dst, err = _strict_zone(tr.get("to"), f"transition[{idx}].to")
        if dst is None:
            return False, err
        if src != cur:
            return False, f"transition {idx} discontinuity: expected from={cur}, got {src}"
        if "from_role" in tr and tr["from_role"] != ROLE_BY_ZONE[src]:
            return False, f"transition {idx} spoofed from_role: {tr['from_role']!r}"
        if "to_role" in tr and tr["to_role"] != ROLE_BY_ZONE[dst]:
            return False, f"transition {idx} spoofed to_role: {tr['to_role']!r}"
        if "to_region" in tr and tr["to_region"] != REGION_BY_ZONE[dst]:
            return False, f"transition {idx} spoofed to_region: {tr['to_region']!r}"

        expected = RESOLVE_EVENT.get((ev, src))
        if expected is None:
            return False, f"transition {idx} illegal event '{ev}' from zone {src}"
        exp_kind, exp_dst = expected
        if kind != exp_kind or dst != exp_dst:
            return False, f"transition {idx} mismatch: expected ({exp_kind}, {exp_dst}), got ({kind}, {dst})"
        if not visited_verify and dst not in PRE_VERIFY_ZONES and dst != 7:
            return False, f"dominator violation at transition {idx}: bypassed z7 to zone {dst}"

        cur = dst
        budget -= 1
        if cur == 7:
            visited_verify = True
        if cur not in PRE_VERIFY_ZONES:
            left_pre_verify = True

    if cur != recorded_final:
        return False, f"final_zone mismatch: computed {cur}, recorded {recorded_final}"
    if "final_region" in doc and doc["final_region"] != REGION_BY_ZONE[cur]:
        return False, f"spoofed final_region: {doc['final_region']!r}"
    if "final_role" in doc and doc["final_role"] != ROLE_BY_ZONE[cur]:
        return False, f"spoofed final_role: {doc['final_role']!r}"
    if budget != recorded_rem:
        return False, f"remaining_budget mismatch: computed {budget}, recorded {recorded_rem}"
    if visited_verify != recorded_verify:
        return False, "visited_verify mismatch"
    if REGION_BY_ZONE[cur] == "warp" and not visited_verify:
        return False, "unverified Warp promotion (missing z7 sandbox_verify)"
    if REGION_BY_ZONE[cur] == "warp" and init_zone == 1 and len(transitions) < 3:
        return False, "dominator minimum-step violation (< 3 transitions from z1 to Warp)"
    if left_pre_verify and init_zone == 1 and not visited_verify:
        return False, "left pre_verify set without visiting z7"
    return True, sha_or_err


def verify_trajectory_via_binary(
    receipt_path: str | Path,
    *,
    binary: str | Path = "numogram-rsi",
    sandbox_pubkey: str | None = None,
    timeout_s: float = 10.0,
) -> tuple[bool, str]:
    """Delegate trajectory + optional Ed25519 `z7` attestation checks to a native binary."""
    cmd = [str(binary), "verify-trajectory", str(receipt_path)]
    if sandbox_pubkey:
        cmd.extend(["--sandbox-pubkey", sandbox_pubkey.strip()])
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, output


def _resolve_mcpfs_tool(bridge: GuardedMcpfsBridge, base_name: str) -> str:
    namespaced = f"tools/numogram:{base_name}"
    plain = f"tools/{base_name}"
    known = {e.rel_path for e in bridge.entries}
    if plain in known:
        return plain
    if namespaced in known:
        return namespaced
    return plain


def verify_trajectory_via_mcpfs(
    bridge: GuardedMcpfsBridge,
    receipt: dict[str, Any],
    *,
    sandbox_pubkey: str | None = None,
) -> dict[str, Any]:
    """Call `numogram_verify_trajectory` through a mounted `GuardedMcpfsBridge`."""
    tool_path = _resolve_mcpfs_tool(bridge, "numogram_verify_trajectory")
    args: dict[str, Any] = {"receipt": receipt}
    if sandbox_pubkey:
        args["sandbox_pubkey"] = sandbox_pubkey.strip()
    return bridge.call(
        tool_path,
        args,
        user_prompt="Verify the Numogram RSI trajectory receipt through mcpfs.",
        has_tool_history=False,
    )


def inspect_zone_via_mcpfs(bridge: GuardedMcpfsBridge, zone: int) -> dict[str, Any]:
    """Call `numogram_inspect_zone` through a mounted `GuardedMcpfsBridge`."""
    tool_path = _resolve_mcpfs_tool(bridge, "numogram_inspect_zone")
    return bridge.call(
        tool_path,
        {"zone": int(zone)},
        user_prompt="Inspect a Numogram zone through mcpfs.",
        has_tool_history=False,
    )


# Proven <= 4-step emergency Torque -> Plex (z9) shutdown sequences (`Numogram/Swarm.lean`).
EMERGENCY_SHUTDOWN_EVENTS: dict[int, tuple[str, ...]] = {
    8: ("trigger_quarantine",),
    1: ("audit_pressure", "trigger_quarantine"),
    4: ("soft_reset", "audit_pressure", "trigger_quarantine"),
    5: ("complete_cycle", "audit_pressure", "trigger_quarantine"),
    7: ("soft_reset", "audit_pressure", "trigger_quarantine"),
    2: ("reverify_draft", "soft_reset", "audit_pressure", "trigger_quarantine"),
}


class NumogramSwarmGate:
    """Pure-Python multi-worker swarm contagion lock mirroring `Numogram/Swarm.lean`."""

    def __init__(self, worker_count: int, budget_per_worker: int = 16) -> None:
        if worker_count < 1:
            raise ValueError("worker_count must be >= 1")
        if budget_per_worker < 0:
            raise ValueError("budget_per_worker must be >= 0")
        self.zones: list[int] = [1] * worker_count
        self.budgets: list[int] = [budget_per_worker] * worker_count
        self.visited_verify: list[bool] = [False] * worker_count
        self.contagion_locked: bool = False
        self.locked_by: int | None = None

    def step(self, worker_idx: int, event: str) -> tuple[bool, str]:
        if not (0 <= worker_idx < len(self.zones)):
            return False, f"worker_idx {worker_idx} out of bounds"
        if self.budgets[worker_idx] <= 0:
            return False, f"worker {worker_idx}: budget exhausted"
        cur = self.zones[worker_idx]
        resolved = RESOLVE_EVENT.get((event, cur))
        if resolved is None:
            return False, f"worker {worker_idx}: illegal event '{event}' from zone {cur}"
        _, nxt = resolved
        if (
            self.contagion_locked
            and REGION_BY_ZONE[nxt] == "warp"
            and REGION_BY_ZONE[cur] != "warp"
        ):
            return False, (
                f"contagion lock active (locked_by={self.locked_by}): "
                f"worker {worker_idx} blocked from entering Warp zone {nxt}"
            )
        self.zones[worker_idx] = nxt
        self.budgets[worker_idx] -= 1
        if nxt == 7:
            self.visited_verify[worker_idx] = True
        if REGION_BY_ZONE[nxt] == "plex" and not self.contagion_locked:
            self.contagion_locked = True
            self.locked_by = worker_idx
        return True, ROLE_BY_ZONE[nxt]

    def emergency_shutdown_plan(self, worker_idx: int) -> tuple[str, ...]:
        """Return the proven <= 4-step sequence moving a Torque worker to Plex (`z9`)."""
        if not (0 <= worker_idx < len(self.zones)):
            raise IndexError(f"worker_idx {worker_idx} out of bounds")
        z = self.zones[worker_idx]
        if REGION_BY_ZONE[z] == "plex":
            return ()
        if z in EMERGENCY_SHUTDOWN_EVENTS:
            return EMERGENCY_SHUTDOWN_EVENTS[z]
        raise ValueError(f"worker {worker_idx} is in absorbing Warp zone {z}; cannot retreat to Plex")


def sign_z7_attestation_via_binary(
    *,
    run_id: str,
    index: int,
    event: str,
    to_zone: int,
    policy_hash: str = "",
    from_zone: int = 7,
    seed_hex: str | None = None,
    binary: str | Path = "quad-soma-rs",
    timeout_s: float = 10.0,
) -> tuple[bool, dict[str, Any]]:
    """Sign a domain-separated `numogram-z7-attest-v1` transition via `quad-soma-rs numogram-attest`."""
    cmd = [
        str(binary),
        "numogram-attest",
        "--run-id",
        run_id,
        "--index",
        str(index),
        "--from",
        str(from_zone),
        "--event",
        event,
        "--to",
        str(to_zone),
        "--policy-hash",
        policy_hash,
    ]
    if seed_hex:
        cmd.extend(["--seed-hex", seed_hex.strip()])
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    raw = (proc.stdout or "").strip() or (proc.stderr or "").strip()
    try:
        parsed = json.loads(raw) if raw else {"ok": False, "error": "empty output"}
    except json.JSONDecodeError:
        parsed = {"ok": False, "error": raw}
    return proc.returncode == 0 and bool(parsed.get("ok")), parsed
