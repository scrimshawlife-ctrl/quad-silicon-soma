# SPDX-License-Identifier: GPL-3.0-or-later
"""In-process telemetry for the Python proxy."""
from __future__ import annotations

import threading
from collections import deque
from typing import Any


class QuadTelemetryBuffer:
    """Thread-safe ring buffer of recent Quad-Silicon turns for ``GET /v1/soma/quad``."""

    def __init__(self, maxlen: int = 100) -> None:
        self._lock = threading.Lock()
        self._turns: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self.totals: dict[str, int] = {
            "turns": 0,
            "immune_scans": 0,
            "immune_cache_hits": 0,
            "injections_blocked": 0,
            "constraint_checks": 0,
            "self_corrections": 0,
        }

    def record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self._turns.appendleft(entry)
            self.totals["turns"] += 1
            if entry.get("immune_scanned"):
                self.totals["immune_scans"] += 1
            self.totals["immune_cache_hits"] += int(entry.get("immune_cache_hits") or 0)
            if entry.get("immune_injected"):
                self.totals["injections_blocked"] += 1
            if entry.get("verifier_checked"):
                self.totals["constraint_checks"] += 1
            if entry.get("self_corrected"):
                self.totals["self_corrections"] += 1

    def patch_last_verifier(self, turn_key: str, *, verifier_ms: float, verifier_note: str) -> None:
        with self._lock:
            for entry in self._turns:
                if entry.get("_key") == turn_key:
                    entry["verifier_ms"] = round(float(verifier_ms), 1)
                    if verifier_note:
                        entry["verifier_note"] = verifier_note
                    break

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "totals": dict(self.totals),
                "turns": list(self._turns),
            }
