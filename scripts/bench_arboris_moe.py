#!/usr/bin/env python3
"""Benchmark clean-room ArborisMoEPrefetcher (40-layer x 256-expert top-8 Qwen4 MoE trace)."""

from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from quad_soma.arboris_moe import ArborisMoEPrefetcher  # noqa: E402
from quad_soma.receipts import seal_receipt_file  # noqa: E402


def main() -> int:
    rng = random.Random(20270101)
    n_layers = 40
    n_experts = 256
    top_k = 8
    n_domains = 6
    n_tokens = 200

    # Construct realistic domain-correlated MoE pathways (each domain prefers a 12-expert cluster per layer)
    domain_clusters: list[list[list[int]]] = []
    for _ in range(n_domains):
        layers = []
        for _l in range(n_layers):
            layers.append(rng.sample(range(n_experts), 12))
        domain_clusters.append(layers)

    pf = ArborisMoEPrefetcher(layers=n_layers, num_experts=n_experts, top_k=top_k)

    warm_start = 40
    hits_top8 = 0
    hits_top16 = 0
    total_evals = 0
    total_ns = 0

    for tok_idx in range(n_tokens):
        dom = tok_idx % n_domains
        prev_route: list[int] | None = None
        for layer in range(n_layers):
            cluster = domain_clusters[dom][layer]
            # 6 experts from domain cluster + 2 noisy experts
            chosen = rng.sample(cluster, 6) + rng.sample([e for e in range(n_experts) if e not in cluster], 2)
            if prev_route is not None:
                t0 = time.perf_counter_ns()
                pred8 = pf.predict_next(layer - 1, prev_route, k=8)
                pred16 = pf.predict_next(layer - 1, prev_route, k=16)
                for s_eid in prev_route:
                    for t_eid in chosen:
                        pf.update_edge(layer - 1, s_eid, t_eid)
                total_ns += time.perf_counter_ns() - t0
                if tok_idx >= warm_start:
                    chosen_set = set(chosen)
                    hits_top8 += sum(1 for e in pred8 if e in chosen_set)
                    hits_top16 += sum(1 for e in pred16 if e in chosen_set)
                    total_evals += len(chosen)
            prev_route = chosen

    n_ops = n_tokens * (n_layers - 1)
    report = {
        "suite": "arboris-moe-prefetch-bench",
        "version": "2.0.0",
        "topology": {"layers": n_layers, "experts": n_experts, "top_k": top_k, "domains": n_domains},
        "tokens_total": n_tokens,
        "warm_start_token": warm_start,
        "static_table_bytes": pf.table_bytes,
        "top8_recall": round(hits_top8 / max(1, total_evals), 4),
        "top16_recall": round(hits_top16 / max(1, total_evals), 4),
        "mean_us_per_layer_op": round((total_ns / max(1, n_ops)) / 1000.0, 2),
        "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out = REPO_ROOT / "reports" / "arboris-moe-prefetch-bench.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    seal_receipt_file(out)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
