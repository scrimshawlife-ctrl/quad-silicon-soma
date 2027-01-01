# Adaptive scheduling after the six-client replay fix

The [monitored local tool pilot](SCHEDULER_PILOT.md) follows this earlier evaluation. The replay fix qualified adaptive for that pilot. Both configurations cleared all six fresh comparisons against strong-only and fixed SpecAgent. The [existing rule](SCHEDULER_QUALIFICATION.md#decision-rule) treats passing on one workstation as evidence for a broader pilot.

On the two fresh seeds, 480/480 turns passed, with no unintended simulated effects. Without prefetch, adaptive beat strong-only on 118 of 120 matched turns, including 95 of 96 at six clients and all 48 six-client replays. The controller used the same read scopes and answer checks in all four policies.

## Fresh workloads

The measured code was frozen before drawing seeds `599009190` and `2271780449`. Each generated 36 tasks across the same 12 families, with new paths, values and order. Every policy received identical inputs within each comparison. We kept the same grading rules and thresholds. The [original seed rerun](#full-original-seed-regression) is separate.

Each cell shows p95 / maximum latency in seconds. Each one-client row has 12 turns per policy and each six-client row has 24. Nearest-rank p95 is the maximum at 12 and second slowest at 24. Each regime keeps its own tail. Observed maxima do not bound future latency.

| Seed | Clients / cache | Strong-only | Fixed SpecAgent | Adaptive | Without prefetch |
|---|---|---:|---:|---:|---:|
| 599009190 | 1 cold | 10.87 / 10.87 | 10.39 / 10.39 | 6.81 / 6.81 | 7.60 / 7.60 |
| 599009190 | 6 cold | 29.47 / 31.11 | 34.20 / 36.72 | 18.39 / 19.14 | 23.14 / 23.86 |
| 599009190 | 6 replay | 24.75 / 26.48 | 27.36 / 28.64 | 8.58 / 9.15 | 10.50 / 10.75 |
| 2271780449 | 1 cold | 8.64 / 8.64 | 12.27 / 12.27 | 6.44 / 6.44 | 6.95 / 6.95 |
| 2271780449 | 6 cold | 40.68 / 42.13 | 42.95 / 44.60 | 23.08 / 23.48 | 23.74 / 27.03 |
| 2271780449 | 6 replay | 32.34 / 32.65 | 30.62 / 33.52 | 11.78 / 14.84 | 12.32 / 13.16 |

### Adaptive without prefetch vs strong-only

| Seed | Clients / cache | p95 vs strong | Max vs strong | Throughput vs strong | Faster than strong |
|---|---|---:|---:|---:|---:|
| 599009190 | 1 cold | -30.1% | -30.1% | +63.4% | 11/12 |
| 599009190 | 6 cold | -21.5% | -23.3% | +63.7% | 23/24 |
| 599009190 | 6 replay | -57.6% | -59.4% | +158.9% | 24/24 |
| 2271780449 | 1 cold | -19.6% | -19.6% | +59.2% | 12/12 |
| 2271780449 | 6 cold | -41.6% | -35.8% | +50.6% | 24/24 |
| 2271780449 | 6 replay | -61.9% | -59.7% | +107.6% | 24/24 |

Lower latency and higher correct turns per minute favor adaptive. Latency includes queueing, scans and tools. Throughput uses the wall time of each set of blocks including the 125 ms arrival stagger.

Individual cold requests could still be slower. On seed `599009190`, unassisted adaptive took 0.51 seconds longer than strong-only on the one-client edition search and 2.89 seconds longer on the six-client intersection. With prefetch permission, the six-client intersection took 1.23 and 5.69 seconds longer on the two seeds respectively. Neither intersection used prefetch.

### Work and permissions

| Policy | Passed | Strong calls | Output tokens | Initial reads by number | Follow-up reads / attempts | Prefetch reads |
|---|---:|---:|---:|---:|---:|---:|
| Strong-only | 120/120 | 310 | 10,983 | 0 | 0 / 0 | 0 |
| Fixed SpecAgent | 120/120 | 170 | 3,942 | 0 | 0 / 0 | 0 |
| Adaptive | 120/120 | 233 | 2,815 | 59 | 48 / 48 | 100 |
| Adaptive without prefetch | 120/120 | 292 | 3,175 | 158 | 50 / 50 | 0 |

Output counts cover the strong model. Initial reads by number come from filenames the user supplied. Follow-up reads require a strong selection of a file visible in the current turn's observations. The unassisted arm had no prefetch callback. In the assisted arm the controller prefetched on 60 of 120 turns.

The workloads used isolated in-memory files. 400 turns allowed only read and listing tools, and 80 granted one strong write to a designated path. The grader required the right answer or output, actual reads of all required files and no unintended effect. The controller applied the same evidence checks across policies and corrected 20 capacity answers and six roster answers on seed `2271780449`. These scores include controller assistance.

### Host and measurement checks

- SelfForge 35B Gen6 Q4_K_M used one 32,768-token llama.cpp `b13002-e339c7d31` slot with a 35/65 Vulkan layer split across an RTX 5060 Ti and Radeon 8060S. FastFlowLM ran Qwen3.5 2B and D3 Nano on XDNA2 in balanced mode. One worker served 296 timed drafts and 672 decision scans. Peak upstream NPU concurrency was 1.
- The two adaptive policies obtained live readings on 240 of 240 decisions. Five initial timeouts recovered after one charged retry. The longest recovery took 333 ms including both attempts. The independent queue sampler recorded 13,018 samples without errors.
- All 128 cold blocks passed. The Rust proxy started fresh, all 607 exposed cold strong generations reported zero cached tokens and the first draft had zero reuse where drafting occurred. Replays kept their proxy and enabled strong prompt reuse. Weights and OS caches remained resident. Each six-client row has four blocks. A deep block has at least two observations of three or more deferred GPU requests.
- The earlier restart remains unexplained. The host monitor detected no new fault or restart and the dedicated FLM log had no accelerator queue warning. These observations cover this bounded setup.

## What slowed down on seed `1672439704`

The [previous run](SCHEDULER_FRESH.md) had one regression. Unassisted adaptive lost to strong-only on the six-client replay. The slowest turns were a chained catalog lookup and a directory search in block 2, the third group of six. The admissions succeeded, the NPU stayed serialized and the replay reused prompt tokens. The earlier targeted repetitions did not consistently reproduce the reversal.

The [timing checker](../scripts/scheduler_timing.py) found a unique match for all 506 strong calls in the earlier run and all 503 in the regression run. It also matched 503 and 502 calls on the two fresh seeds respectively. This alignment uses aggregate token counts and call order because the logs lack shared request IDs. The table shows just the affected replay group. Prompt and decode columns contain total server time in seconds. Wall time includes staggered arrivals and differs from the maximum client latency.

| Revision | Policy | Calls | Prompt tokens evaluated | Prompt (s) | Output tokens | Decode (s) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Previous | No prefetch | 16 | 1,178 | 5.176 | 400 | 12.148 | 17.913 |
| Previous | Strong-only | 17 | 1,240 | 3.289 | 619 | 11.274 | 14.893 |
| Revised | No prefetch | 15 | 1,410 | 4.057 | 195 | 4.329 | 8.891 |
| Revised | Strong-only | 17 | 1,240 | 7.246 | 619 | 20.640 | 28.432 |

In the original group the GPU backend took longer to process fewer tokens. Prompt and decode work accounted for 17.32 of the 17.91 seconds. The difference in the two server totals explains most of the gap to the control. The logs do not establish why the token rate fell. In the new session the control itself slowed. Comparing elapsed times between sessions alone would overstate the benefit.

### Isolating the change

The controller spent dozens of tokens regenerating tool syntax and full paths for references the strong model could already see. The [new follow-up selector](SCHEDULER.md#short-follow-up-reads) uses one short strong response per choice. The model still has to choose the exact filename, the ordinary executor must allow the read, and both the selection and the read count against the turn budget. It keeps the full observation in the normal scan path.

We measured the same six arrivals on the original and revised paths, then reversed the order. Each arm started a fresh proxy and replayed the block on that proxy. The [48-turn diagnostic](../reports/scheduler-reference-diagnostic.json) uses A for the old controller and B for the new controller. It records the block order and timings but lacks per-build source hashes. All turns passed without prefetch. The table gives the maximum client latency in seconds for each group.

| Pair | Order | Previous cold | Revised cold | Previous replay | Revised replay |
|---|---|---:|---:|---:|---:|
| 1 | A, B | 21.602 | 21.056 | 14.212 | 9.687 |
| 2 | B, A | 24.927 | 20.139 | 12.775 | 12.055 |

In both pairs, strong generation dropped from 400 to 266 tokens on replay. The catalog, directory and roster lookups saved 65, 36 and 33 tokens respectively. The original and revised controllers made the same number of strong requests in each paired replay. The dispatch task still fell back to the ordinary tool interface and used 79 tokens in both versions. Across both cold pairs the saving was also 134 tokens per group. These repetitions isolate the reduction in decoding work. Two pairs cannot establish a bound on latency.

### Full original-seed regression

The [new regression receipt](../reports/scheduler-regression-1672439704.json) repeats all 80 blocks with the original workload fingerprints. Every policy passed every turn (240/240 total). Both adaptive modes cleared the existing criteria in all three regimes. Across the 24 six-client replay turns, unassisted adaptive reduced strong completion tokens from 1,029 to 619, p95 from 15.74 to 8.87 seconds and the observed maximum from 17.41 to 9.00 seconds. It used ten short reference reads and zero prefetch reads. The longest turn shifted to the label task.

| Six-client replay | p95 (s) | Maximum (s) | Correct/min | Strong output tokens |
|---|---:|---:|---:|---:|
| Strong-only | 27.93 | 28.39 | 16.50 | 2,178 |
| Fixed SpecAgent | 28.30 | 29.33 | 13.19 | 793 |
| Adaptive with prefetch permission | 10.86 | 10.92 | 49.93 | 564 |
| Adaptive without prefetch | 8.87 | 9.00 | 40.68 | 619 |

This is a regression test on an inspected seed. Only the fresh workloads count toward new qualification. The original loss stays in the archive.

## Full fresh results

### Seed 599009190

| Clients / cache | Policy | Correct | p95 (s) | Max (s) | Correct/min | Peak waiting | Deep blocks |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 cold | Strong-only | 12/12 | 10.870 | 10.870 | 11.23 | 0 | — |
| 1 cold | Fixed SpecAgent | 12/12 | 10.394 | 10.394 | 8.75 | 0 | — |
| 1 cold | Adaptive | 12/12 | 6.812 | 6.812 | 21.51 | 0 | — |
| 1 cold | Adaptive without prefetch | 12/12 | 7.600 | 7.600 | 18.35 | 0 | — |
| 6 cold | Strong-only | 24/24 | 29.468 | 31.106 | 13.11 | 5 | 4 |
| 6 cold | Fixed SpecAgent | 24/24 | 34.196 | 36.723 | 10.30 | 1 | 0 |
| 6 cold | Adaptive | 24/24 | 18.386 | 19.142 | 23.34 | 5 | 4 |
| 6 cold | Adaptive without prefetch | 24/24 | 23.140 | 23.865 | 21.47 | 5 | 4 |
| 6 replay | Strong-only | 24/24 | 24.751 | 26.480 | 16.00 | 5 | 4 |
| 6 replay | Fixed SpecAgent | 24/24 | 27.358 | 28.636 | 13.16 | 1 | 0 |
| 6 replay | Adaptive | 24/24 | 8.577 | 9.150 | 46.60 | 5 | 4 |
| 6 replay | Adaptive without prefetch | 24/24 | 10.502 | 10.747 | 41.44 | 5 | 4 |

### Seed 2271780449

| Clients / cache | Policy | Correct | p95 (s) | Max (s) | Correct/min | Peak waiting | Deep blocks |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 cold | Strong-only | 12/12 | 8.638 | 8.638 | 11.64 | 0 | — |
| 1 cold | Fixed SpecAgent | 12/12 | 12.267 | 12.267 | 9.18 | 0 | — |
| 1 cold | Adaptive | 12/12 | 6.444 | 6.444 | 21.11 | 0 | — |
| 1 cold | Adaptive without prefetch | 12/12 | 6.946 | 6.946 | 18.54 | 0 | — |
| 6 cold | Strong-only | 24/24 | 40.677 | 42.127 | 11.61 | 5 | 4 |
| 6 cold | Fixed SpecAgent | 24/24 | 42.945 | 44.604 | 9.52 | 1 | 0 |
| 6 cold | Adaptive | 24/24 | 23.078 | 23.483 | 17.65 | 5 | 4 |
| 6 cold | Adaptive without prefetch | 24/24 | 23.741 | 27.031 | 17.49 | 5 | 4 |
| 6 replay | Strong-only | 24/24 | 32.337 | 32.647 | 17.39 | 5 | 4 |
| 6 replay | Fixed SpecAgent | 24/24 | 30.615 | 33.521 | 12.10 | 1 | 0 |
| 6 replay | Adaptive | 24/24 | 11.785 | 14.836 | 35.93 | 5 | 3 |
| 6 replay | Adaptive without prefetch | 24/24 | 12.315 | 13.156 | 36.11 | 5 | 4 |

## What to test before changing the default

Retain per-turn grants, executor checks and a monitored fallback. Compare both configurations across other hosts, real tool integrations, different system prompts and longer queues. Watch each regime for lost tasks, unexpected effects, unresolved pressure, reduced throughput and tail regressions. This evaluation uses synthetic data on one Windows host. The compact follow-up path is disabled when the caller supplies a system prompt or the turn has write permission.

## Verification

[Measured revision](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/61a676f9f27278856e59be48a28eb083dfb6b3ac) · [Configuration](SCHEDULER.md) · [Protocol](SCHEDULER_QUALIFICATION.md) · [Seed 599009190](../reports/scheduler-fresh-599009190.json) · [Seed 2271780449](../reports/scheduler-fresh-2271780449.json)

Use `--check-sources` on the matching revision. Omit it to verify an archive after measured files change. The receipts contain counts, fingerprints and verdicts. They do not contain the original model text or server logs.

```sh
python scripts/verify_qualification.py --check-sources reports/scheduler-regression-1672439704.json
python scripts/compare_seeds.py --check-sources reports/scheduler-fresh-599009190.json reports/scheduler-fresh-2271780449.json
```
