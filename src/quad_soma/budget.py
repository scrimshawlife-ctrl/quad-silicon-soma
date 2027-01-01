"""One monotonic deadline and work ledger for a complete trajectory."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass


class BudgetExceeded(RuntimeError):
    """No new work may start after this limit is reached."""


@dataclass(frozen=True)
class Limits:
    timeout_s: float = 180.0
    generations: int = 20
    transports: int = 96
    tools: int = 64

    def __post_init__(self):
        if type(self.timeout_s) not in (int, float) or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        for name in ("generations", "transports", "tools"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def restrict(self, client: dict) -> Limits:
        if not isinstance(client, dict) or client.keys() - {"timeout_ms", "generations", "transports"}:
            raise ValueError("invalid soma_budget")
        if any(type(v) is not int or not 1 <= v <= 2**32-1 for v in client.values()):
            raise ValueError("budget values must be positive 32-bit integers")
        return Limits(min(self.timeout_s, client.get("timeout_ms", self.timeout_s * 1000) / 1000),
                      min(self.generations, client.get("generations", self.generations)),
                      min(self.transports, client.get("transports", self.transports)), self.tools)


class TurnBudget:
    """Single-owner ledger. Count attempts, including failures and path retries."""

    def __init__(self, limits: Limits):
        self.limits = limits
        self.deadline = time.monotonic() + limits.timeout_s
        self.generations = self.transports = self.tools = 0
        self._lock = threading.Lock()
        self._closed = False

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def auxiliary(self, cap: float, *, reserve: int = 0) -> float:
        """Charge a scan or queue probe without counting a model generation."""
        with self._lock:
            if self._closed or self.transports + reserve >= self.limits.transports:
                raise BudgetExceeded("transports")
            timeout = self.timeout(cap)
            self.transports += 1
            return timeout

    @property
    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def timeout(self, cap: float, reserve_s: float = 0) -> float:
        seconds = min(cap, self.remaining - reserve_s)
        if seconds < .001:
            raise BudgetExceeded("deadline")
        return seconds

    def admit(self, *, draft: bool = False, tool: bool = False) -> None:
        with self._lock:
            self._admit(draft=draft, tool=tool)

    def _admit(self, *, draft: bool, tool: bool) -> None:
        self.timeout(self.limits.timeout_s)
        # Keep one generation and transport for the final strong handoff.
        if tool:
            if self.tools >= self.limits.tools:
                raise BudgetExceeded("tools")
            self.tools += 1
            return
        if self.generations + int(draft) >= self.limits.generations:
            raise BudgetExceeded("generations")
        if self.transports + int(draft) >= self.limits.transports:
            raise BudgetExceeded("transports")
        self.generations += 1
        self.transports += 1

    def envelope(self, timeout: float) -> dict[str, int]:
        # The first completion for this request was already reserved by admit().
        return {"timeout_ms": int(timeout * 1000),
                "generations": self.limits.generations - self.generations + 1,
                "transports": self.limits.transports - self.transports + 1}

    def reconcile(self, usage: dict) -> None:
        if not isinstance(usage, dict):
            raise BudgetExceeded("missing proxy accounting")
        for name in ("generations", "transports"):
            value = usage.get(name)
            if type(value) is not int or value < 1:
                raise BudgetExceeded("invalid proxy accounting")
            total = getattr(self, name) + value - 1
            if total > getattr(self.limits, name):
                raise BudgetExceeded(name)
            setattr(self, name, total)

    def usage(self) -> dict[str, int]:
        return {"generations": self.generations, "transports": self.transports, "tools": self.tools}
