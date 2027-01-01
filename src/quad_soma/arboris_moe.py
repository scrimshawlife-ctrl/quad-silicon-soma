"""Arboris Online Adaptive Sum-Over-Paths MoE Expert Prefetcher (pure Python stdlib).

Ported from the Space-Saving `(count << 16) | target_eid` cross-layer transition algorithm
in `drakestapleton/omega-mv` (`om/gpu/engine/arboris_q4.om`, MIT License), parametrized for
sparse Mixture-of-Experts models such as `SelfForge-35B-Gen6` (`Qwen4-35B-A3B`: 40 layers,
256 experts/layer, top-8 routed experts per token).

Maintains 16 Space-Saving transition slots per `(layer -> layer+1, source_expert)` edge,
predicts layer `L+1`'s top-K active experts via sum-over-paths scoring over layer `L`'s
active set, and tracks live hit rate / expert prefetch coverage with zero critical-path
allocation.
"""

from __future__ import annotations

import array
from dataclasses import dataclass
from typing import Sequence

_SLOTS = 16
_HALVE_THRESHOLD = 65000


@dataclass(frozen=True)
class ArborisStats:
    layers: int
    num_experts: int
    top_k: int
    table_bytes: int
    observations: int
    predictions_total: int
    predictions_hits: int
    hit_rate: float


class ArborisMoEPrefetcher:
    """Online Space-Saving cross-layer MoE expert transition predictor."""

    def __init__(self, *, layers: int = 40, num_experts: int = 256, top_k: int = 8) -> None:
        if layers < 2:
            raise ValueError("layers must be >= 2")
        if num_experts < 1 or num_experts > 65535:
            raise ValueError("num_experts must be in [1, 65535]")
        if top_k < 1 or top_k > num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        self.layers = layers
        self.transitions = layers - 1
        self.num_experts = num_experts
        self.top_k = top_k
        # Packed uint32: (count << 16) | target_eid
        self._edges = array.array("I", [0]) * (self.transitions * num_experts * _SLOTS)
        self._scores = array.array("Q", [0]) * num_experts
        self._touched: list[int] = []
        self.observations = 0
        self.predictions_total = 0
        self.predictions_hits = 0

    @property
    def table_bytes(self) -> int:
        return len(self._edges) * 4

    def reset(self) -> None:
        for i in range(len(self._edges)):
            self._edges[i] = 0
        self.observations = 0
        self.predictions_total = 0
        self.predictions_hits = 0

    def _halve_row(self, base: int) -> None:
        edges = self._edges
        for s in range(_SLOTS):
            w = edges[base + s]
            if w != 0:
                cnt = (w >> 16) >> 1
                edges[base + s] = ((cnt << 16) | (w & 0xFFFF)) if cnt > 0 else 0

    def update_edge(self, trans: int, src_eid: int, tgt_eid: int) -> None:
        if not (0 <= trans < self.transitions):
            raise IndexError(f"transition {trans} out of range [0, {self.transitions})")
        if not (0 <= src_eid < self.num_experts and 0 <= tgt_eid < self.num_experts):
            raise IndexError("expert id out of range")
        base = (trans * self.num_experts + src_eid) * _SLOTS
        edges = self._edges
        empty_idx = _SLOTS
        min_idx = 0
        min_cnt = 65536
        for s in range(_SLOTS):
            w = edges[base + s]
            if w == 0:
                if empty_idx == _SLOTS:
                    empty_idx = s
            else:
                eid = w & 0xFFFF
                cnt = w >> 16
                if eid == tgt_eid:
                    cnt += 1
                    if cnt > _HALVE_THRESHOLD:
                        self._halve_row(base)
                        cnt >>= 1
                    edges[base + s] = (cnt << 16) | tgt_eid
                    return
                if cnt < min_cnt:
                    min_cnt = cnt
                    min_idx = s
        if empty_idx < _SLOTS:
            edges[base + empty_idx] = (1 << 16) | tgt_eid
        else:
            # Space-Saving replacement: replace minimum counter and increment
            new_cnt = min(min_cnt + 1, _HALVE_THRESHOLD)
            edges[base + min_idx] = (new_cnt << 16) | tgt_eid

    def predict_next(self, trans: int, src_experts: Sequence[int], k: int | None = None) -> list[int]:
        """Sum-over-paths top-K prediction for layer `trans + 1` given layer `trans` experts."""
        if not (0 <= trans < self.transitions):
            raise IndexError(f"transition {trans} out of range [0, {self.transitions})")
        k_eff = self.top_k if k is None else max(1, min(k, self.num_experts))
        edges = self._edges
        scores = self._scores
        touched = self._touched
        touched.clear()

        for src in src_experts:
            if 0 <= src < self.num_experts:
                base = (trans * self.num_experts + src) * _SLOTS
                for s in range(_SLOTS):
                    w = edges[base + s]
                    if w != 0:
                        tgt = w & 0xFFFF
                        cnt = w >> 16
                        if scores[tgt] == 0:
                            touched.append(tgt)
                        scores[tgt] += cnt

        ranked = sorted(touched, key=lambda eid: (-scores[eid], eid))[:k_eff]
        for eid in touched:
            scores[eid] = 0
        touched.clear()
        return ranked

    def observe_token_trace(self, layer_experts: Sequence[Sequence[int]]) -> tuple[int, int]:
        """Evaluate predictions online across a full token's layer trace, then update tables."""
        n = min(len(layer_experts), self.layers)
        hits = 0
        total = 0
        for trans in range(n - 1):
            src = layer_experts[trans]
            tgt = layer_experts[trans + 1]
            pred = self.predict_next(trans, src, k=len(tgt) or self.top_k)
            if pred:
                tgt_set = set(tgt)
                hits += sum(1 for p in pred if p in tgt_set)
            total += len(tgt)
            for s_eid in src:
                for t_eid in tgt:
                    self.update_edge(trans, s_eid, t_eid)
        self.observations += 1
        self.predictions_hits += hits
        self.predictions_total += total
        return hits, total

    def stats(self) -> ArborisStats:
        rate = (self.predictions_hits / self.predictions_total) if self.predictions_total > 0 else 0.0
        return ArborisStats(
            layers=self.layers,
            num_experts=self.num_experts,
            top_k=self.top_k,
            table_bytes=self.table_bytes,
            observations=self.observations,
            predictions_total=self.predictions_total,
            predictions_hits=self.predictions_hits,
            hit_rate=round(rate, 4),
        )
