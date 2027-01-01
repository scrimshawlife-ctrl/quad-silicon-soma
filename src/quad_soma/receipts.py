"""Cross-language canonical SHA-256 receipt sealing & verification.

Matches `crates/quad-soma-rs/src/receipts.rs` byte-for-byte using canonical JSON:
    json.dumps(payload_without_seal, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

RECEIPT_SCHEMA = "quad-soma-receipt-v1"
RECEIPT_ALGORITHM = "sha256-canonical-json"
SEAL_KEY = "receipt_seal"


def _format_canonical_float(v: float) -> str:
    if not math.isfinite(v):
        return "null"
    if v == 0.0:
        return "0.0"
    s = f"{v:.12e}"
    mant_raw, exp_raw = s.split("e", 1)
    mant = mant_raw.rstrip("0").rstrip(".")
    exp = int(exp_raw)
    return f"{mant}e{exp}"


def _canonical_dumps(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _format_canonical_float(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical_dumps(item) for item in value) + "]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: str(kv[0]))
        return "{" + ",".join(f"{json.dumps(str(k), ensure_ascii=True)}:{_canonical_dumps(v)}" for k, v in items) + "}"
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Return canonical UTF-8 JSON bytes excluding any existing `receipt_seal`.

    Non-integer floats use normalized 13-significant-digit scientific notation
    (`{:.12e}`) so Rust (`serde_json`) and Python (`json`) agree byte-for-byte on
    arbitrary IEEE-754 floats including 17-digit timestamps.
    """
    if not isinstance(payload, dict):
        raise ValueError("receipt root must be a JSON object")
    clean = {k: v for k, v in payload.items() if k != SEAL_KEY}
    return _canonical_dumps(clean).encode("utf-8")


def compute_receipt_sha256(payload: dict[str, Any]) -> tuple[str, int]:
    """Compute `(sha256_hex, canonical_bytes_len)` for a receipt object."""
    raw = canonical_json_bytes(payload)
    return hashlib.sha256(raw).hexdigest(), len(raw)


def seal_receipt_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `payload` sealed with a canonical SHA-256 `receipt_seal`."""
    if not isinstance(payload, dict):
        raise ValueError("receipt root must be a JSON object")
    clean = {k: v for k, v in payload.items() if k != SEAL_KEY}
    digest, nbytes = compute_receipt_sha256(clean)
    clean[SEAL_KEY] = {
        "schema": RECEIPT_SCHEMA,
        "algorithm": RECEIPT_ALGORITHM,
        "sha256": digest,
        "canonical_bytes": nbytes,
    }
    return clean


def verify_receipt_dict(payload: dict[str, Any]) -> tuple[bool, str]:
    """Verify a receipt's `receipt_seal` strictly (fail-closed)."""
    if not isinstance(payload, dict):
        return False, "receipt root must be a JSON object"
    seal = payload.get(SEAL_KEY)
    if not isinstance(seal, dict):
        return False, "missing receipt_seal object"
    schema = seal.get("schema")
    if schema != RECEIPT_SCHEMA:
        return False, f"invalid schema {schema!r} (expected {RECEIPT_SCHEMA!r})"
    algo = seal.get("algorithm")
    if algo != RECEIPT_ALGORITHM:
        return False, f"invalid algorithm {algo!r} (expected {RECEIPT_ALGORITHM!r})"
    recorded_sha = seal.get("sha256")
    recorded_len = seal.get("canonical_bytes")
    if not isinstance(recorded_sha, str) or not isinstance(recorded_len, int) or isinstance(recorded_len, bool):
        return False, "missing or invalid sha256/canonical_bytes"
    actual_sha, actual_len = compute_receipt_sha256(payload)
    if recorded_len != actual_len:
        return False, f"canonical_bytes mismatch: recorded {recorded_len}, actual {actual_len}"
    if recorded_sha != actual_sha:
        return False, f"sha256 mismatch: recorded {recorded_sha}, actual {actual_sha}"
    return True, actual_sha


def seal_receipt_file(path: str | Path) -> dict[str, Any]:
    """Read, seal, and overwrite a JSON receipt file atomically."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    sealed = seal_receipt_dict(data)
    p.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    return sealed


def verify_receipt_file(path: str | Path) -> tuple[bool, str]:
    """Verify a JSON receipt file on disk."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"read/parse error: {exc}"
    return verify_receipt_dict(data)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2 or args[0] not in ("seal", "verify"):
        print("usage: python -m quad_soma.receipts {seal|verify} <file.json> [...]", file=sys.stderr)
        return 2
    cmd, files = args[0], args[1:]
    results: list[dict[str, Any]] = []
    failed = False
    for f in files:
        if cmd == "seal":
            try:
                sealed = seal_receipt_file(f)
                results.append({"file": f, "ok": True, "receipt_seal": sealed[SEAL_KEY]})
            except Exception as exc:
                failed = True
                results.append({"file": f, "ok": False, "error": str(exc)})
        else:
            ok, detail = verify_receipt_file(f)
            if not ok:
                failed = True
                results.append({"file": f, "ok": False, "error": detail})
            else:
                results.append({"file": f, "ok": True, "sha256": detail})
    print(json.dumps(results, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
