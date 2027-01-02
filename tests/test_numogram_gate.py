# SPDX-License-Identifier: Apache-2.0
"""Tests for quad_soma.numogram_gate and rsi_galaxy.validate_promotion_trajectory."""

from __future__ import annotations

import json
import stat
from pathlib import Path

from quad_soma.mcpfs_bridge import GuardedMcpfsBridge
from quad_soma.numogram_gate import (
    TRAJECTORY_SCHEMA,
    inspect_zone_via_mcpfs,
    verify_numogram_trajectory_dict,
    verify_trajectory_via_mcpfs,
)
from quad_soma.receipts import seal_receipt_dict
from quad_soma.rsi_galaxy import validate_promotion_trajectory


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
