# SPDX-License-Identifier: Apache-2.0
"""Tests for quad_soma.numogram_gate and rsi_galaxy.validate_promotion_trajectory."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from quad_soma.mcpfs_bridge import GuardedMcpfsBridge
from quad_soma.numogram_gate import (
    EMERGENCY_SHUTDOWN_EVENTS,
    TRAJECTORY_SCHEMA,
    NumogramSwarmGate,
    inspect_zone_via_mcpfs,
    sign_z7_attestation_via_binary,
    verify_numogram_trajectory_dict,
    verify_trajectory_via_mcpfs,
)
from quad_soma.receipts import seal_receipt_dict
from quad_soma.rsi_capsule import verify_capsule
from quad_soma.rsi_galaxy import validate_promotion_trajectory


def _find_quad_soma_rs() -> Path | None:
    env_bin = os.environ.get("QUAD_SOMA_RS")
    if env_bin:
        cand = Path(env_bin)
        if cand.is_file():
            return cand
    repo = Path(__file__).resolve().parents[1]
    for candidate in (
        repo / "crates" / "quad-soma-rs" / "target" / "release" / "quad-soma-rs",
        repo / "crates" / "quad-soma-rs" / "target" / "debug" / "quad-soma-rs",
    ):
        if candidate.is_file():
            return candidate
    found = shutil.which("quad-soma-rs")
    return Path(found) if found else None


def _find_numogram_rsi() -> Path | None:
    repo = Path(__file__).resolve().parents[1]
    sibling = repo.parent / "numogram-lean" / "crates" / "numogram-rsi" / "target" / "release" / "numogram-rsi"
    if sibling.is_file():
        return sibling
    found = shutil.which("numogram-rsi")
    return Path(found) if found else None


def _make_receipt(
    *,
    init_zone: int,
    final_zone: int,
    init_budget: int,
    remaining_budget: int,
    visited_verify: bool,
    transitions: list[dict],
) -> dict:
    return seal_receipt_dict(
        {
            "schema": TRAJECTORY_SCHEMA,
            "initial_zone": init_zone,
            "final_zone": final_zone,
            "initial_budget": init_budget,
            "remaining_budget": remaining_budget,
            "visited_verify": visited_verify,
            "transitions": transitions,
        }
    )


def test_valid_fast_promote_and_z2_reverify_draft() -> None:
    rec = _make_receipt(
        init_zone=1,
        final_zone=3,
        init_budget=8,
        remaining_budget=3,
        visited_verify=True,
        transitions=[
            {"index": 0, "event": "dispatch_verify", "from": 1, "kind": "current", "to": 7},
            {"index": 1, "event": "draft_candidate", "from": 7, "kind": "syzygy", "to": 2},
            {"index": 2, "event": "reverify_draft", "from": 2, "kind": "syzygy", "to": 7},
            {"index": 3, "event": "draft_candidate", "from": 7, "kind": "syzygy", "to": 2},
            {"index": 4, "event": "fast_promote", "from": 2, "kind": "channel", "to": 3},
        ],
    )
    ok, sha = verify_numogram_trajectory_dict(rec)
    assert ok and len(sha) == 64
    ok2, sha2 = validate_promotion_trajectory(rec)
    assert ok2 and sha2 == sha


def test_rejects_forged_plex_to_warp_and_unverified_jump() -> None:
    forged_plex = _make_receipt(
        init_zone=9,
        final_zone=3,
        init_budget=5,
        remaining_budget=4,
        visited_verify=True,
        transitions=[
            {"index": 0, "event": "fast_promote", "from": 9, "kind": "channel", "to": 3},
        ],
    )
    ok, _ = verify_numogram_trajectory_dict(forged_plex)
    assert not ok

    forged_skip = _make_receipt(
        init_zone=1,
        final_zone=3,
        init_budget=5,
        remaining_budget=4,
        visited_verify=False,
        transitions=[
            {"index": 0, "event": "fast_promote", "from": 1, "kind": "channel", "to": 3},
        ],
    )
    ok2, _ = verify_numogram_trajectory_dict(forged_skip)
    assert not ok2


def test_mcpfs_helpers_work_with_guarded_bridge(tmp_path: Path) -> None:
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir(parents=True)

    inspect_script = tools_dir / "numogram_inspect_zone"
    inspect_script.write_text(
        "#!/bin/bash\n"
        "# DESCRIPTION\n#   Inspect one Numogram zone.\n"
        'printf \'{"zone":7,"rsi_role":"sandbox_verify","region":"torque"}\\n\'\n',
        encoding="utf-8",
    )
    inspect_script.chmod(inspect_script.stat().st_mode | stat.S_IXUSR)

    verify_script = tools_dir / "numogram_verify_trajectory"
    verify_script.write_text(
        "#!/bin/bash\n"
        "# DESCRIPTION\n#   Verify a sealed Numogram RSI trajectory receipt.\n"
        'printf \'{"ok":true,"sha256":"%s"}\\n\' "deadbeef"\n',
        encoding="utf-8",
    )
    verify_script.chmod(verify_script.stat().st_mode | stat.S_IXUSR)

    bridge = GuardedMcpfsBridge(tmp_path, dense_rank_url=None, reflex_url=None)
    z7 = inspect_zone_via_mcpfs(bridge, 7)
    assert z7["ok"] is True
    assert z7["result"]["rsi_role"] == "sandbox_verify"

    ver = verify_trajectory_via_mcpfs(bridge, {"schema": TRAJECTORY_SCHEMA})
    assert ver["ok"] is True
    assert ver["result"]["ok"] is True
    assert json.dumps(ver["result"])


def test_swarm_gate_contagion_lock_and_all_torque_shutdowns() -> None:
    gate = NumogramSwarmGate(2, budget_per_worker=16)
    assert gate.step(0, "dispatch_verify")[0]
    assert gate.step(0, "draft_candidate")[0]
    assert gate.step(1, "audit_pressure")[0]
    assert gate.step(1, "trigger_quarantine")[0]
    assert gate.contagion_locked is True
    assert gate.locked_by == 1

    ok, msg = gate.step(0, "fast_promote")
    assert not ok
    assert "contagion lock" in msg

    # Verify proven <= 4-step shutdown from all 6 Torque zones {1, 2, 4, 5, 7, 8}.
    assert set(EMERGENCY_SHUTDOWN_EVENTS) == {1, 2, 4, 5, 7, 8}
    for torque_zone in sorted(EMERGENCY_SHUTDOWN_EVENTS):
        g = NumogramSwarmGate(1, budget_per_worker=16)
        g.zones[0] = torque_zone
        plan = g.emergency_shutdown_plan(0)
        assert 1 <= len(plan) <= 4
        for ev in plan:
            step_ok, _ = g.step(0, ev)
            assert step_ok, f"shutdown failed from z{torque_zone} on {ev}"
        assert g.zones[0] == 9
        assert g.emergency_shutdown_plan(0) == ()

    # Absorbing Warp zone cannot retreat to Plex.
    gw = NumogramSwarmGate(1, budget_per_worker=16)
    gw.zones[0] = 3
    with pytest.raises(ValueError, match="absorbing Warp"):
        gw.emergency_shutdown_plan(0)


def test_ed25519_attestation_and_promotion_gate_via_binary() -> None:
    binary = _find_quad_soma_rs()
    if binary is None:
        pytest.skip("quad-soma-rs binary not built")

    seed_hex = "42" * 32
    wrong_seed_hex = "99" * 32
    ok_att, att = sign_z7_attestation_via_binary(
        run_id="soma-py-attest",
        index=1,
        event="draft_candidate",
        to_zone=2,
        policy_hash="h1",
        seed_hex=seed_hex,
        binary=binary,
    )
    assert ok_att, att
    pubkey_hex = att["pubkey_hex"]

    ok_wrong_seed, wrong_att = sign_z7_attestation_via_binary(
        run_id="soma-py-attest",
        index=1,
        event="draft_candidate",
        to_zone=2,
        policy_hash="h1",
        seed_hex=wrong_seed_hex,
        binary=binary,
    )
    assert ok_wrong_seed, wrong_att

    # Refuse signing exits from non-z7 zones.
    bad_ok, _ = sign_z7_attestation_via_binary(
        run_id="soma-py-attest",
        index=0,
        from_zone=1,
        event="dispatch_verify",
        to_zone=7,
        policy_hash="h1",
        seed_hex=seed_hex,
        binary=binary,
    )
    assert not bad_ok

    rec = seal_receipt_dict(
        {
            "schema": TRAJECTORY_SCHEMA,
            "run_id": "soma-py-attest",
            "initial_zone": 1,
            "final_zone": 3,
            "initial_budget": 6,
            "remaining_budget": 3,
            "visited_verify": True,
            "sandbox_pubkey": pubkey_hex,
            "transitions": [
                {
                    "index": 0,
                    "event": "dispatch_verify",
                    "from": 1,
                    "kind": "current",
                    "to": 7,
                    "policy_hash": "h1",
                },
                {
                    "index": 1,
                    "event": "draft_candidate",
                    "from": 7,
                    "kind": "syzygy",
                    "to": 2,
                    "policy_hash": "h1",
                    "sandbox_attestation": att["signature_hex"],
                },
                {
                    "index": 2,
                    "event": "fast_promote",
                    "from": 2,
                    "kind": "channel",
                    "to": 3,
                    "policy_hash": "h1",
                },
            ],
        }
    )
    ok_val, detail = validate_promotion_trajectory(
        rec,
        sandbox_pubkey=pubkey_hex,
        binary=binary,
    )
    assert ok_val, detail

    ok_bad_pk, _ = validate_promotion_trajectory(
        rec,
        sandbox_pubkey=wrong_att["pubkey_hex"],
        binary=binary,
    )
    assert not ok_bad_pk

    ok_missing, missing_msg = validate_promotion_trajectory(
        rec,
        sandbox_pubkey=pubkey_hex,
        binary="nonexistent-quad-soma-rs-bin",
    )
    assert not ok_missing
    assert "unavailable" in missing_msg


def test_v04_sdft_capsule_verifies_with_rsi_capsule(tmp_path: Path) -> None:
    numogram_bin = _find_numogram_rsi()
    if numogram_bin is None:
        pytest.skip("numogram-rsi binary not available")

    out_dir = tmp_path / "capsule"
    proc = subprocess.run(
        [str(numogram_bin), "export-sdft-capsule", "--out", str(out_dir)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert proc.returncode == 0, proc.stderr
    ok, sha = verify_capsule(out_dir)
    assert ok, sha
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["train_rows"] == 16
