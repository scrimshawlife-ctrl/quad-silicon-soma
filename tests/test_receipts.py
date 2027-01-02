"""Tests for cross-language canonical SHA-256 receipt sealing & verification."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from quad_soma.receipts import (
    RECEIPT_ALGORITHM,
    RECEIPT_SCHEMA,
    canonical_json_bytes,
    seal_receipt_dict,
    seal_receipt_file,
    verify_receipt_dict,
    verify_receipt_file,
)


@pytest.fixture
def rust_binary() -> Path:
    if "QUAD_SOMA_RS" in os.environ:
        binary = Path(os.environ["QUAD_SOMA_RS"])
        assert binary.is_file(), f"Missing configured Rust binary: {binary}"
        return binary.resolve()

    root = Path(__file__).resolve().parents[1]
    for rel in (
        "crates/quad-soma-rs/target/release/quad-soma-rs",
        "crates/quad-soma-rs/target/debug/quad-soma-rs",
    ):
        cand = root / (rel + (".exe" if os.name == "nt" else ""))
        if cand.exists():
            return cand
    pytest.skip("Build quad-soma-rs or set QUAD_SOMA_RS to test cross-language parity")


def test_canonical_json_and_seal_verify() -> None:
    a = {
        "z": [1, 2.5, "café", 0.0, -0.0, 100.0, 1e-7],
        "a": {"d": True, "b": "line1\nline2", "c": None},
        "emoji": "🚀",
        "ts": [1798769055.0931447, 1798769065.5527813, 1798769082.3194861],
    }
    b = {
        "ts": [1798769055.0931447, 1798769065.5527813, 1798769082.3194861],
        "emoji": "🚀",
        "a": {"c": None, "b": "line1\nline2", "d": True},
        "z": [1, 2.5, "café", 0.0, -0.0, 100.0, 1e-7],
    }
    assert canonical_json_bytes(a) == canonical_json_bytes(b)
    assert (
        canonical_json_bytes(a).decode("utf-8")
        == '{"a":{"b":"line1\\nline2","c":null,"d":true},"emoji":"\\ud83d\\ude80","ts":[1.798769055093e9,1.798769065553e9,1.798769082319e9],"z":[1,2.5e0,"caf\\u00e9",0.0,0.0,1e2,1e-7]}'
    )

    sealed = seal_receipt_dict(a)
    assert sealed["receipt_seal"]["schema"] == RECEIPT_SCHEMA
    assert sealed["receipt_seal"]["algorithm"] == RECEIPT_ALGORITHM
    ok, sha = verify_receipt_dict(sealed)
    assert ok, sha

    tampered = json.loads(json.dumps(sealed))
    tampered["z"][0] = 2
    ok_bad, _ = verify_receipt_dict(tampered)
    assert not ok_bad

    ok_missing, _ = verify_receipt_dict(a)
    assert not ok_missing


def test_cross_language_rust_python_parity(tmp_path: Path, rust_binary: Path) -> None:
    rs_bin = rust_binary

    py_file = tmp_path / "py_sealed.json"
    sample = {
        "suite": "v6-specagent",
        "score": 12,
        "ratio": 0.933,
        "ts": [1798769055.0931447, 1798769065.5527813, 1798769082.3194861],
        "edge_floats": [0.0, -0.0, 100.0, 2.5, 1e-7],
        "nested": {"note": "café 🚀", "items": [3, 1, 2], "ok": True, "err": None},
    }
    py_file.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    seal_receipt_file(py_file)
    ok, msg = verify_receipt_file(py_file)
    assert ok, msg

    proc = subprocess.run([str(rs_bin), "verify-receipt", str(py_file)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Rust failed to verify Python receipt: {proc.stdout}\n{proc.stderr}"

    rs_file = tmp_path / "rs_sealed.json"
    rs_file.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    proc_seal = subprocess.run([str(rs_bin), "seal-receipt", str(rs_file)], capture_output=True, text=True)
    assert proc_seal.returncode == 0, proc_seal.stderr
    ok_rs, msg_rs = verify_receipt_file(rs_file)
    assert ok_rs, f"Python failed to verify Rust receipt: {msg_rs}"

    # Verify byte-identical SHA-256 digests from both languages!
    py_sha = json.loads(py_file.read_text(encoding="utf-8"))["receipt_seal"]["sha256"]
    rs_sha = json.loads(rs_file.read_text(encoding="utf-8"))["receipt_seal"]["sha256"]
    assert py_sha == rs_sha

def test_both_readers_verify_repository_reports(rust_binary: Path) -> None:
    reports = Path(__file__).resolve().parents[1] / "reports"
    files = sorted(
        set(reports.glob("v6-specagent-*.json"))
        | set(reports.glob("*phaseattn*.json"))
        | set(reports.glob("dense-rolm-*.json"))
        | set(reports.glob("system1-reflex-*.json"))
        | set(reports.glob("v6-twin-system1-*.json"))
        | set(reports.glob("v6-swarm-*.json"))
        | set(reports.glob("ftlc-cuda-*.json"))
        | set(reports.glob("public-security-*.json"))
        | set(reports.glob("semantic-mcp-*.json"))
        | set(reports.glob("mcpfs-*.json"))
        | set(reports.glob("specagent-branch-*.json"))
        | set(reports.glob("arboris-moe-*.json"))
    )
    assert len(files) >= 48, "The v2.2 set has 48 distinct core sealed reports (65 total with scheduler/pilot)"
    files.extend(sorted(reports.glob("adaptive-scheduler-v6*.json")))
    files.append(reports / "scheduler-cold-queue-interrupted.json")
    files.append(reports / "scheduler-cold-queue-bounded.json")
    files.extend(sorted(reports.glob("scheduler-fresh-*.json")))
    files.append(reports / "scheduler-replay-diagnostic.json")
    files.append(reports / "scheduler-reference-diagnostic.json")
    files.append(reports / "scheduler-regression-1672439704.json")
    files.extend(sorted(reports.glob("scheduler-pilot-*.json")))
    for path in files:
        ok, detail = verify_receipt_file(path)
        assert ok, (path.name, detail)
    subprocess.run([str(rust_binary), "verify-receipt", *map(str, files)], check=True)
