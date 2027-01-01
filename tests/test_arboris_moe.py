"""Unit tests for the Arboris Online Adaptive Sum-Over-Paths MoE Expert Prefetcher."""

from __future__ import annotations

import random

from quad_soma.arboris_moe import ArborisMoEPrefetcher


def test_arboris_moe_learns_cross_layer_expert_transitions() -> None:
    arb = ArborisMoEPrefetcher(layers=40, num_experts=256, top_k=8)
    # 39 transitions * 256 experts * 16 slots * 4 bytes = 638,976 bytes (~624 KiB)
    assert arb.table_bytes == 39 * 256 * 16 * 4

    # Simulate a domain-coherent MoE routing trajectory (e.g., code/JSON tool calling)
    # where layer L+1 deterministically co-activates a shifted expert cluster plus 1 noisy expert.
    rng = random.Random(2027)
    base_clusters = [[(l * 7 + k) % 256 for k in range(8)] for l in range(40)]

    first_hits, first_tot = arb.observe_token_trace(base_clusters)
    assert first_hits == 0 and first_tot == 39 * 8

    for _ in range(15):
        noisy_trace = []
        for l in range(40):
            exps = list(base_clusters[l])
            exps[-1] = rng.randrange(0, 256)
            noisy_trace.append(exps)
        arb.observe_token_trace(noisy_trace)

    # After online adaptation, sum-over-paths predicts >= 7/8 of the stable cluster per layer
    pred_l1 = arb.predict_next(0, base_clusters[0], k=8)
    overlap = len(set(pred_l1) & set(base_clusters[1]))
    assert overlap >= 7, f"expected >=7/8 predicted experts, got {overlap} ({pred_l1})"
    st = arb.stats()
    assert st.observations == 16
    assert st.hit_rate >= 0.75


def test_arboris_space_saving_eviction_and_halving() -> None:
    arb = ArborisMoEPrefetcher(layers=2, num_experts=32, top_k=4)
    # Fill all 16 Space-Saving slots for src=0 with distinct targets 0..15, then insert heavy hitter 19
    for tgt in range(16):
        arb.update_edge(0, 0, tgt)
    for _ in range(20):
        arb.update_edge(0, 0, 19)
    pred = arb.predict_next(0, [0], k=4)
    assert pred[0] == 19
