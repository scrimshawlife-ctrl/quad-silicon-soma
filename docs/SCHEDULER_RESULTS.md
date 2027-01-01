# Hardware comparison of the three scheduling policies

**Keep adaptive opt-in.** With two clients, adaptive increased correct completions per minute by 9.7% and used six fewer strong requests than strong-only. Its slowest task grew from 13.00 to 13.86 seconds. That misses the latency target. Each client count had one matched pass. Use the [scheduler guide](SCHEDULER.md) to reproduce the run or try shadow mode.

## Results

| Clients | Policy | Passed | Wall time | Median | P95 | Strong requests | Correct/min |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Strong-only | 11/12 | 144.05 s | 11.77 s | 22.07 s | 34 | 4.58 |
| 1 | SpecAgent | 10/12 | 190.93 s | 12.74 s | 33.12 s | 22 | 3.14 |
| 1 | Adaptive | 11/12 | 134.83 s | 10.41 s | 19.58 s | 34 | 4.89 |
| 2 | Strong-only | 11/12 | 54.68 s | 7.84 s | 13.00 s | 34 | 12.07 |
| 2 | SpecAgent | 10/12 | 96.82 s | 14.79 s | 20.11 s | 22 | 6.20 |
| 2 | Adaptive | 11/12 | 49.86 s | 6.71 s | 13.86 s | 28 | 13.24 |

**One client.** Adaptive saw a free slot on every task and chose the direct path 12 times. Its wall-time difference from strong-only is run variation. All three policies missed the inventory-delta question.

**Two clients.** Adaptive took the direct path on six turns and drafted one round on each of the other six. It finished eight tasks faster than strong-only and passed the same eleven. Its median fell from 7.84 to 6.71 seconds, but its p95 increased by 0.86 seconds. The second client entered each pair 125 ms after the first. The proxy caches had already seen these tasks in the sequential pass. Compare policies within each row group. The difference between row groups includes cache effects.

## Task outcomes

| Clients | Task | Strong-only | SpecAgent | Adaptive |
|---:|---|---|---|---|
| 1 | `sa_drift_45k_dual_section` | Pass | Rejected | Pass |
| 1 | `sa_hop_inventory_delta` | Miss | Miss | Miss |
| 2 | `sa_drift_45k_dual_section` | Pass | Rejected | Pass |
| 2 | `sa_hop_inventory_delta` | Miss | Miss | Miss |

Fixed SpecAgent failed the dual-section log task in both runs. The proxy rejected an invalid tool call after one unsuccessful repair each time. The timed rows preserve the exception class, and the proxy logs confirmed the cause. Both failures count toward elapsed time and request totals, including the five strong requests in the single-client failure. The verifier reports incomplete coverage for each three-policy comparison because of these two rejected turns. Strong-only and adaptive both completed every turn.

## Scope and evidence

- The native Windows proxy used Rust 1.101.0 and the GNU target. The workstation had a Ryzen AI Max+ 395, an RTX 5060 Ti, a Radeon 8060S and an AMD XDNA2 NPU. The existing SelfForge-35B-Gen6 Q4_K_M server ran llama.cpp build `b13002-e339c7d31` with one slot and a 35/65 Vulkan split. FastFlowLM 1.0.18 ran Qwen3.5 2B and D3 Nano in performance mode. There was no Edge cascade or custom identity bundle.
- The timed agent and proxy source is `8f3c50b`. The [sealed receipt](../reports/adaptive-scheduler-v6.json) records the executable and evaluator hashes, policy decisions, per-task outcomes, block timings and counter deltas. No prompts, file contents, credentials or model replies are required to check the totals.
- All arms used the same simulation, read normalization, strong loop and 90-second trajectory limit. The 12 pinned v6 tasks ran once per policy at each client count. Proxy cache state was private to each arm. The shared backend stayed running. Policy order rotated. This was a live workstation with ordinary background activity, including local builds and tests.
- Strong requests are the sum of each dedicated proxy's `quad_turns_total` deltas. This includes attempts that end in exceptions. The initial logger summed returned trajectory objects and missed failed requests. The published summaries were recomputed from the unchanged timed blocks. Missing row-only totals are null. The measurement seal before this accounting correction is recorded under `provenance`.
- P95 is the slowest observation in each group of 12. Timings are descriptive. The single-slot test does not qualify deep queues, independent workloads, general model quality or energy savings. No default route or installed server was changed.

## Verify offline

```
python scripts/verify_scheduler.py reports/adaptive-scheduler-v6.json
cargo run --locked --manifest-path crates/quad-soma-rs/Cargo.toml -- verify-receipt reports/adaptive-scheduler-v6.json
```

The verifier checks the seal, evaluator identity, matched trials, work limits, turn counts and aggregate calculations. It reports quality and latency comparisons separately. A valid receipt can describe an unsuccessful policy.
