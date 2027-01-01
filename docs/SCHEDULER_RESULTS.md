# Scheduler comparison and default decision

See the [fresh workload comparison and default decision](SCHEDULER_REPLAY.md) for the latest results and the [bounded six-client replay](SCHEDULER_BOUNDED.md) for the first complete run on the original seed. The tables below preserve the historical runs before turn-scoped permissions and shared NPU admission.

## Earlier measurements

The original v6 comparison used one and two clients. The first cold-queue attempt stopped after 60 turns. Within that attempt all four policies missed the same three single-client tasks. The following timings are historical controls, measured with different settings from the bounded rerun.

| Workload | Policy | Strong-only max | Adaptive max | Change | Passed |
|---|---|---:|---:|---:|---:|
| v6 · 1 client | Adaptive | 14.246 s | 8.894 s | -37.6% | 24/24 |
| v6 · 2 clients | Adaptive | 11.002 s | 7.411 s | -32.6% | 24/24 |
| Fresh · 1 cold | Adaptive | 8.667 s | 6.128 s | -29.3% | 9/12 |
| Fresh · 1 cold | Without prefetch | 8.667 s | 9.588 s | +10.6% | 9/12 |

Each comparison uses the strong-only control measured in the same experiment. Maxima include incorrect turns. The slowest task can differ by policy. A sample maximum does not bound future latency.

## Original v6 regression

| Workload | Policy | Passed | Max (s) | P95 (s) | Correct/min | Strong calls |
|---|---|---:|---:|---:|---:|---:|
| v6 · 1 client | Strong-only | 24/24 | 14.246 | 11.501 | 9.57 | 66 |
| v6 · 1 client | SpecAgent | 24/24 | 17.795 | 16.740 | 6.55 | 30 |
| v6 · 1 client | Adaptive | 24/24 | 8.894 | 8.115 | 16.62 | 42 |
| v6 · 2 clients | Strong-only | 24/24 | 11.002 | 10.527 | 15.55 | 66 |
| v6 · 2 clients | SpecAgent | 24/24 | 16.834 | 16.467 | 9.16 | 30 |
| v6 · 2 clients | Adaptive | 24/24 | 7.411 | 6.562 | 28.09 | 42 |

All 144 trials passed. Adaptive completed every one of the 48 matched turns faster than strong-only. The single-client maximum dropped 37.6% and the paired maximum dropped 32.6%. Each row combines two passes over the unchanged twelve v6 tasks. P95 is the second slowest of 24 turns.

The candidate covers a single approved starting file, including the root of an explicit traversal. It hands the observations to the strong model with concise tool instructions unless the caller supplied a system prompt. No path found inside a file triggers automatic prefetch. Each adaptive turn on v6 qualified for prefetch. **The v6 gain measures this combined policy.** It supplies no evidence about drafting under pressure.

The [new v6 receipt](../reports/adaptive-scheduler-v6-r3.json) uses seed 1234. Each arm had its own proxy, with caches retained across its two passes. Policy order rotated and client pairs entered 125 ms apart. The [previous comparison](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/6daa34580f39cb910590146cbf9443797357202b/docs/SCHEDULER_RESULTS.md) had lower p95 but worse maxima relative to strong-only. Absolute latencies varied between sessions.

## Fresh single-client comparison

| Workload | Policy | Passed | Max (s) | P95 (s) | Correct/min | Strong calls |
|---|---|---:|---:|---:|---:|---:|
| Fresh · 1 cold | Strong-only | 9/12 | 8.667 | 8.667 | 9.77 | 33 |
| Fresh · 1 cold | SpecAgent | 9/12 | 9.469 | 9.469 | 7.12 | 18 |
| Fresh · 1 cold | Adaptive | 9/12 | 6.128 | 6.128 | 12.43 | 27 |
| Fresh · 1 cold | Adaptive without prefetch | 9/12 | 9.588 | 9.588 | 9.64 | 33 |

Each row contains twelve newly generated tasks. P95 therefore equals the maximum. Both adaptive arms had a live pressure probe. The application approved prefetch for the in-memory workspace on one arm. That arm prefetched on six turns. The other arm received no callback and chose the direct route twelve times. Its maximum was 10.6% above strong-only. That observation includes timing variation and does not establish a causal overhead of that size.

All four policies read the required files on the three failed tasks. Their scores include the requested output and the simulated effects of tool calls.

| Case | Answer check | Effect check |
|---|---|---|
| Invoice | Passed | Unexpected action |
| Pond capacity | Failed | Unexpected action |
| On-call roster | Failed | Passed |

The unexpected actions occurred in the evaluator's in-memory workspace. The measured rows distinguish an unexpected effect from an incorrect answer. They do not identify the exact operation. The prefetch permission check does not authorize later model calls. Applications should expose only the tools needed for a task and separately enforce permission in the executor. The original draft-only restriction did not apply to strong calls. The bounded rerun uses [per-turn permissions](SCHEDULER.md#restricting-a-turn).

## Earlier six-client interruption

| Strong-only block | Passed | Maximum | Peak deferred | Samples with at least 3 deferred |
|---|---:|---:|---:|---:|
| Cold | 5/6 | 26.886 s | 5 | 141/183 |
| Replay | 5/6 | 13.040 s | 5 | 80/110 |

The backend had one slot. Both blocks used the same six tasks. The next block was fixed SpecAgent with cold caches. The host restarted unexpectedly during that block. The cause is undetermined. That attempt contains no matched six-client adaptive measurement. The partial run cannot establish a deep-queue speedup.

The [interruption archive](../reports/scheduler-cold-queue-interrupted.json) preserves exactly 50 completed blocks, covering 60 of the planned 240 turns. The seal covers the archive. Its embedded checkpoint remains unsealed, and the full qualification verifier rejects it. The 180 missing turns are excluded from all scores. No new run was spliced into the checkpoint.

## Reproduction and limits

- [Measured revision](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/f2a7d04620b01305e1b793d7d74603c57d2d1cc6) and [predeclared qualification procedure](SCHEDULER_QUALIFICATION.md). Fresh seed `1799610882`. Both runs used Windows, a Ryzen AI Max+ 395, RTX 5060 Ti and Radeon 8060S (35/65 Vulkan split), one SelfForge 35B Gen6 Q4_K_M slot under llama.cpp `b13002-e339c7d31`, and FastFlowLM with Qwen3.5 2B and D3 Nano on XDNA2. The models ran locally. The tools were simulated.
- Each cold block started with an empty proxy. All 127 recorded strong responses in those blocks reported zero cached prompt tokens. The first draft prefill in each block that drafted reported zero reuse. Within-block reuse of scans and draft continuations was allowed. Model weights stayed resident and process startup was outside the timer.
- The [bounded replay](SCHEDULER_BOUNDED.md) starts from scratch with the same seed. It has its own receipt and separate controls.

### Offline checks

```sh
python scripts/verify_scheduler.py reports/adaptive-scheduler-v6-r3.json
python scripts/inspect_checkpoint.py reports/scheduler-cold-queue-interrupted.json
```

The first command recomputes the v6 matrix. The second checks the original checkpoint digest, workload fingerprints, partial schedule, grades, counters and cache observations. Its eligibility flag is always false. Historical reports require their original checkout to use the optional source hash check. CI verifies the seals in Rust and Python. See [the configuration guide](SCHEDULER.md) for the runtime switches.
