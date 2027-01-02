#!/usr/bin/env python3
"""Export a sealed Soma RSI capsule for the Spark SDFT/SelfForge cycle.

Offline and stdlib-only. Reads Soma reports and optional experience logs,
writes Spark-compatible task JSONL plus a canonical SHA-256 sealed manifest.
Does not train, does not contact a live endpoint, and does not change serving.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from quad_soma.rsi_capsule import (  # noqa: E402
    default_reports,
    export_capsule,
    verify_capsule,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export a sealed Soma RSI capsule for Spark SDFT.")
    ap.add_argument(
        "--report",
        action="append",
        default=[],
        help="Soma eval or public-security JSON receipt (repeatable). Defaults to the committed capsule set.",
    )
    ap.add_argument("--experience-dir", default="", help="Optional Soma bundle experience/*.jsonl directory")
    ap.add_argument("--out", default=str(ROOT / "datasets" / "rsi-spark-capsule"))
    ap.add_argument("--verify", action="store_true", help="Verify an existing capsule directory and exit")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    if args.verify:
        ok, detail = verify_capsule(out_dir)
        print(json.dumps({"ok": ok, "detail": detail, "capsule": str(out_dir)}, indent=2))
        return 0 if ok else 1

    reports = [Path(p) for p in args.report] if args.report else default_reports(ROOT)
    experience = Path(args.experience_dir) if args.experience_dir else None
    manifest = export_capsule(reports=reports, out_dir=out_dir, experience_dir=experience, root=ROOT)
    summary = {
        "schema": manifest["schema"],
        "out": str(out_dir),
        "counts": manifest["counts"],
        "train_target": manifest["train_target"],
        "receipt_sha256": manifest["receipt_seal"]["sha256"],
        "spark_handoff": manifest["spark_handoff"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
