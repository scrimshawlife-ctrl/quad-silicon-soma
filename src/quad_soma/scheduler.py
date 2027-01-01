"""Admission at the trajectory boundary. No task labels or benchmark data."""
from __future__ import annotations

import http.client
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Callable

from .budget import BudgetExceeded, TurnBudget


@dataclass(frozen=True)
class Pressure:
    active: int
    waiting: int
    slots: int = 1

    def __post_init__(self):
        if (any(type(n) is not int for n in (self.active, self.waiting, self.slots))
                or min(self.active, self.waiting) < 0 or self.slots < 1):
            raise ValueError("invalid server load")


@dataclass(frozen=True)
class Plan:
    rounds: int
    reason: str
    pressure: Pressure | None = None
    suggested_rounds: int = 0
    probe_attempts: int = 0
    probe_errors: tuple[str, ...] = ()
    probe_ms: int = 0


def from_metrics(text: str, slots: int) -> Pressure:
    """Only accept a complete, finite pair of llama.cpp gauges."""
    gauges = {}
    names = ("llamacpp:requests_processing", "llamacpp:requests_deferred")
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in names:
            value = float(parts[1])
            if not value.is_integer() or parts[0] in gauges:
                raise ValueError("invalid load gauge")
            gauges[parts[0]] = int(value)
    if len(gauges) != 2:
        raise ValueError("missing load gauges")
    return Pressure(*(gauges[name] for name in names), slots)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def llama_probe(url: str, slots: int, api_key: str = "") -> Callable[[float], Pressure]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def probe(timeout: float) -> Pressure:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        with opener.open(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
            return from_metrics(r.read(256 * 1024).decode("utf-8"), slots)
    return probe


def _probe_failure(error: Exception) -> tuple[str, bool]:
    """Only repeat transient failures of the read-only metrics request."""
    if isinstance(error, urllib.error.HTTPError):
        error.close()
        return f"http_{error.code}", error.code in (408, 502, 503, 504)
    if isinstance(error, urllib.error.URLError):
        error = error.reason
    if isinstance(error, TimeoutError):
        return "timeout", True
    if isinstance(error, (ConnectionError, http.client.IncompleteRead)):
        return "connection", True
    if isinstance(error, ValueError):
        return "invalid_metrics", False
    return "unavailable", False


class Scheduler:
    """Share an instance across clients to avoid building a second draft queue."""

    def __init__(self, probe: Callable[[float], Pressure] | None = None):
        self.probe = probe
        self._drafter = threading.BoundedSemaphore(1)

    def _choose(self, budget: TurnBudget, rounds: int, reserve: float, has_reads: bool, prefetch: bool) -> Plan:
        if not has_reads or not rounds:
            return Plan(0, "no_read_work")
        if min(budget.limits.generations, budget.limits.transports) < 2 or budget.remaining <= reserve:
            return Plan(0, "reserve_strong")
        if self.probe is None:
            return Plan(0, "unknown_load")
        # A prefill can briefly stall the metrics endpoint. A second GET is
        # safe, but must leave a transport and time for the strong handoff.
        started = time.monotonic()
        attempts = 0
        failures = []
        plan = Plan(0, "unknown_load")
        for cap in (.25, .5):
            try:
                timeout = budget.timeout(cap, reserve)
                timeout = budget.auxiliary(timeout, reserve=1)
            except BudgetExceeded:
                break
            attempts += 1
            try:
                pressure = self.probe(timeout)
                if not isinstance(pressure, Pressure):
                    raise ValueError("invalid pressure")
            except Exception as exc:
                reason, retryable = _probe_failure(exc)
                failures.append(reason)
                if retryable:
                    continue
                break
            plan = self._loaded(pressure, budget, rounds, reserve, prefetch)
            break
        return replace(plan, probe_attempts=attempts, probe_errors=tuple(failures),
                       probe_ms=round((time.monotonic() - started) * 1000))

    @staticmethod
    def _loaded(pressure: Pressure, budget: TurnBudget, rounds: int, reserve: float, prefetch: bool) -> Plan:
        # Independent reads authorized by the caller need neither a planning
        # generation nor the accelerator semaphore. Leave tool headroom for repair.
        if prefetch and budget.remaining > reserve:
            return Plan(0, "explicit_reads", pressure)
        if not pressure.waiting and pressure.active < pressure.slots:
            return Plan(0, "spare_capacity", pressure)
        # A busy slot gets one speculative round. Queue depth permits more work.
        desired = 1 if not pressure.waiting else 3 if pressure.waiting < 3 else 5
        if budget.remaining <= reserve:
            return Plan(0, "reserve_strong", pressure)
        allowed = min(desired, rounds, budget.limits.generations - 1, budget.limits.transports - budget.transports - 1)
        if allowed <= 0:
            return Plan(0, "reserve_strong", pressure)
        return Plan(allowed, "queued" if pressure.waiting else "saturated", pressure, allowed)

    @contextmanager
    def admission(self, mode: str, budget: TurnBudget, rounds: int, reserve: float, has_reads: bool, *, prefetch: bool = False):
        if mode == "strong-only" or (mode == "specagent" and not rounds):
            yield Plan(0, mode)
            return
        if mode == "specagent":
            # Fixed speculation waits its turn. Charge that wait to this turn's
            # deadline and preserve the strong reserve, unlike adaptive bypass.
            wait = max(0.0, budget.remaining - reserve)
            if not self._drafter.acquire(timeout=wait):
                yield Plan(0, "drafter_timeout")
                return
            try:
                yield Plan(rounds, mode)
            finally:
                self._drafter.release()
            return
        if mode not in ("adaptive", "shadow"):
            raise ValueError("unknown scheduler mode")
        plan = self._choose(budget, rounds, reserve, has_reads, prefetch)
        if mode == "shadow":
            yield replace(plan, rounds=0, reason="shadow/" + plan.reason, suggested_rounds=plan.rounds)
        elif not plan.rounds:
            yield plan
        elif not self._drafter.acquire(blocking=False):
            yield replace(plan, rounds=0, reason="drafter_busy")
        else:
            try:
                yield plan
            finally:
                self._drafter.release()
