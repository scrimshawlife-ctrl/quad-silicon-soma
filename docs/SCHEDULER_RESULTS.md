# Hardware comparison of the three scheduling policies

Adaptive p95 was **10.9% lower with one client** and **11.4% lower with two** than strong-only. All 144 turns passed, including all 12 inventory trials and every SpecAgent long-log trial. Adaptive remains opt-in. Fixed SpecAgent is still the default for the trajectory entry point.

## Two matched passes

| Clients | Policy | Passed | Median | P95 | Wall time | Correct/min | Strong requests |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Strong-only | 24/24 | 4.62 s | 7.745 s | 109.76 s | 13.119 | 66 |
| 1 | SpecAgent | 24/24 | 6.87 s | 13.243 s | 183.99 s | 7.826 | 30 |
| 1 | Adaptive | 24/24 | 3.36 s | 6.903 s | 83.69 s | 17.206 | 52 |
| 2 | Strong-only | 24/24 | 5.39 s | 12.085 s | 91.05 s | 15.816 | 66 |
| 2 | SpecAgent | 24/24 | 11.75 s | 20.391 s | 170.10 s | 8.466 | 30 |
| 2 | Adaptive | 24/24 | 4.22 s | 10.711 s | 72.23 s | 19.935 | 48 |

Adaptive completed 31.2% more correct tasks per minute with one client and 26.0% more with two. It was faster on 19/24 and 18/24 matched turns respectively. With two clients it used 48 strong requests versus 66 for strong-only and 30 for fixed SpecAgent.

Each row pools two passes over the same 12 pinned v6 tasks. P95 is the 23rd of 24 sorted turn times. The comparison uses the recorded times before display rounding. Wall time sums block durations and counts concurrent work once. Strong requests use the dedicated proxy counters, including requests that require internal retries.

### Slowest turn in each pass

| Clients | Pass | Strong-only | SpecAgent | Adaptive |
|---:|---:|---:|---:|---:|
| 1 | 1 | 7.75 s | 16.69 s | 10.16 s |
| 1 | 2 | 8.35 s | 12.23 s | 6.90 s |
| 2 | 1 | 9.39 s | 22.84 s | 8.40 s |
| 2 | 2 | 12.56 s | 18.54 s | 12.83 s |

The first single-client pass still had a slower worst case under adaptive. Following the conditional file pointer took 10.16 seconds, versus 7.75 for strong-only. In the second paired pass the file chain took 12.83 seconds under adaptive and 12.56 under strong-only. At this sample size a single additional slow turn can change the result.

## What changed

**Inventory.** All three policies used the same arithmetic check. After reading the three CSVs, the controller joined the first and last snapshots by key and compared every signed change. The correct inventory result was `valve:72`. The controller changed 12 of 12 raw model responses (4 strong-only, 4 fixed SpecAgent, 4 adaptive). The correction counter includes formatting changes. These scores measure the complete controller.

**Tool validation.** Fixed SpecAgent handed the complete read to the strong proxy on all eight long-log turns. All four trials on the previously failing dual-section log passed without a terminal tool validation error. The new handoff prevented the drafter from planning extra directory lookups from a partial preview. The proxy kept its existing validation and repair limits.

**Scheduling.** Adaptive prefetched 64 explicitly authorized reads across 28 of 48 turns. It used the NPU drafter on 0 of 24 single-client turns and 4 of 24 paired turns. The comparison measures the combined effect of load-aware scheduling and read planning. It cannot isolate the contribution of the NPU drafter.

## Method and limits

- Native Windows with a Ryzen AI Max+ 395, RTX 5060 Ti, Radeon 8060S and XDNA2. SelfForge 35B Gen6 Q4_K_M ran under llama.cpp `b13002-e339c7d31` with one slot and a 35/65 Vulkan split. FastFlowLM 1.0.18 supplied Qwen3.5 2B and D3 Nano. The models and proxy ran on hardware. The tools and files used the evaluator's in-memory simulation.
- [Measured controller and runner](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/98cc2a17808172e6ab4c1be529ac339a1b59157b) and [sealed trial data](../reports/adaptive-scheduler-v6-r2.json). The receipt includes hashes of the Rust executable, Python controller modules, harness and unchanged evaluator. It omits credentials, prompts, file contents and model replies.
- Seed 1234, temperature zero, one 90-second budget per trajectory, and three separate proxy processes with private caches. After a common warm-up task, each repeat ran sequential trials before paired trials staggered by 125 ms. The policy order rotated across blocks. The same model backend and caches stayed warm across repeats. No incomplete observations were dropped.
- This is a repeated workload on a live workstation. It does not establish performance on independent tasks, cold starts or deeper queues. Verify those cases before promoting adaptive.
- The [earlier 72 trials](../reports/adaptive-scheduler-v6.json) and [earlier analysis](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/5ec379a58628f81ff8ec0cef30ef1557fd212b31/docs/SCHEDULER_RESULTS.md) are preserved. Use the strong-only arm from this rerun as the latency reference. Background load and cache state can change across runs.

## Verify offline

```
python scripts/verify_scheduler.py --check-sources reports/adaptive-scheduler-v6-r2.json
cargo run --locked --manifest-path crates/quad-soma-rs/Cargo.toml -- verify-receipt reports/adaptive-scheduler-v6-r2.json
```

The [scheduler guide](SCHEDULER.md) describes the opt-in path policy and hardware reproduction steps. Omit `--check-sources` on a different controller revision. The verifier recomputes timings and work counts from all rows. A valid seal alone cannot prove that a policy met the target.
