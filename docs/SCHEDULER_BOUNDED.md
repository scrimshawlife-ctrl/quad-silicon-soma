# Six clients with bounded NPU concurrency

**Historical decision for seed 1799610882.** See the [fresh workload results](SCHEDULER_REPLAY.md) for the current decision. With approved prefetch, adaptive finished faster than strong-only on all 48 matched six-client turns. Its slowest observed turn improved by 32.3% cold and 44.5% on replay. This run failed the promotion rule. One adaptive admission had no usable load signal. Without prefetch, adaptive lost to strong-only on single-client latency and throughput and on six-client replay latency.

The [sealed receipt](../reports/scheduler-cold-queue-bounded.json) covers a complete run from the beginning, with 240 turns across 80 blocks. Every turn produced the correct result, read the required sources and avoided unintended effects. The [interrupted attempt](SCHEDULER_RESULTS.md#earlier-six-client-interruption) remains separate. Seed `1799610882` deliberately reproduces the original inputs. The three failures informed the fixes, so this is regression evidence. Generalization to unseen inputs remains open.

## Observed performance

Latency runs from the client's arrival through the strong handoff, including draft admission, model queueing and tools. Throughput uses total block wall time including the 125 ms client stagger. Each replay follows its cold block on the same proxy. Weights remain resident.

| Clients and cache | Policy | Passed | p95 (s) | Max (s) | Correct/min | Peak waiting | Deep blocks | Strong calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 cold | Strong-only | 12/12 | 6.099 | 6.099 | 16.62 | 0 | — | 31 |
| 1 cold | Fixed SpecAgent | 12/12 | 13.086 | 13.086 | 9.74 | 0 | — | 17 |
| 1 cold | Adaptive | 12/12 | 4.617 | 4.617 | 22.77 | 0 | — | 25 |
| 1 cold | Adaptive without prefetch | 12/12 | 6.275 | 6.275 | 15.83 | 0 | — | 31 |
| 6 cold | Strong-only | 24/24 | 24.374 | 24.637 | 16.12 | 5 | 4 | 62 |
| 6 cold | Fixed SpecAgent | 24/24 | 31.852 | 32.320 | 11.37 | 1 | 0 | 34 |
| 6 cold | Adaptive | 24/24 | 15.337 | 16.691 | 24.24 | 5 | 4 | 46 |
| 6 cold | Adaptive without prefetch | 24/24 | 20.940 | 22.473 | 17.76 | 5 | 4 | 58 |
| 6 replay | Strong-only | 24/24 | 13.615 | 15.300 | 25.42 | 5 | 4 | 62 |
| 6 replay | Fixed SpecAgent | 24/24 | 24.703 | 26.217 | 14.59 | 0 | 0 | 34 |
| 6 replay | Adaptive | 24/24 | 8.336 | 8.488 | 42.60 | 4 | 4 | 46 |
| 6 replay | Adaptive without prefetch | 24/24 | 15.100 | 15.787 | 25.91 | 5 | 4 | 58 |

For each six-client arm there were four blocks. A deep block has at least two samples with three or more requests waiting at the GPU backend. Strong-only and both adaptive arms met this threshold in all four blocks in each cache regime. Fixed SpecAgent spent more time waiting for its serialized draft permit and saw at most one waiting GPU request. Its wait is included in latency. Nearest-rank p95 is the maximum at 12 turns and the second slowest at 24. These are sample maxima on a single host.

### Adaptive with approved prefetch vs strong-only

| Regime | Maximum vs strong-only | p95 vs strong-only | Correct/min vs strong-only | Faster matched turns |
|---|---:|---:|---:|---:|
| Single-client cold | -24.3% | -24.3% | +37.0% | 10/12 |
| Six-client cold | -32.3% | -37.1% | +50.4% | 24/24 |
| Six-client replay | -44.5% | -38.8% | +67.6% | 24/24 |

The assisted arm prefetched on 12 of 24 turns and drafted on four in each six-client regime. It used 46 strong requests per regime against strong-only's 62. In the cold comparison, the slowest adaptive case was `c2-packing` at 16.691 s. The slowest strong-only case was `c1-catalog` at 24.637 s.

## What changed the answers

The [workload generator and grader](../scripts/scheduler_workloads.py) are unchanged. The benchmark supplied a caller-owned [permission scope](SCHEDULER.md#restricting-a-turn) to each policy. All 200 read-only turns saw only read and listing tools. The remaining 40 permitted one strong write to the exact declared target. There were zero unexpected simulated effects. An executor still has to enforce filesystem access in a real application.

| Prior miss | What the controller does | Passed across all arms and loads |
|---|---|---:|
| Invoice | Closes the tool exchange when the named files have been read and requests a bare integer. | 20/20 |
| Capacity | Checks the requested ordinal on an unambiguous two-column numeric table and constrains the final reply. | 20/20 |
| Roster | Requests the missing reference and then asks for the matched value from the second column. | 20/20 |

All policies used the same checks. The controller corrected 12 of 20 capacity answers after the model proposed another key in the table. The other eight needed no substitution. Both the computation and any follow-up inference are included in the measurements. The model selected and requested the second file for each roster lookup. No task ID, expected answer or grader output was supplied to the controller. The receipt contains grades and check counts, without raw model text.

## Host and concurrency

The prior host restart is unexplained. The final FLM log from that attempt recorded five queued requests. Queueing coincided with the failure, but does not establish a cause. This rerun followed a quiet observation period and successful checks at one, two and four clients. No monitored host fault, restart or FLM queue warning occurred during the run. These observations apply only to the bounded configuration.

- Windows, Ryzen AI Max+ 395, RTX 5060 Ti and Radeon 8060S. SelfForge 35B Gen6 Q4_K_M used a 35/65 Vulkan layer split, one 32,768-token slot and llama.cpp `b13002-e339c7d31`. Qwen3.5 2B and D3 Nano ran on XDNA2 in balanced mode. Both controls and candidates used the same setup. Compare arms within this run because the server settings changed from the earlier attempt.
- One loopback worker handled both endpoints, with an observed peak of one upstream request. It served 145 timed draft requests and 313 timed decision calls. The 64 one-token cold primers are outside the timed counts. Each fixed SpecAgent turn waits for the shared draft permit within its deadline. Adaptive can bypass it. No drafts failed.
- All 64 cold blocks passed the cache checks. Each of the 304 exposed strong responses reported zero cached tokens. For every cold block that drafted, the first draft had zero reuse. Every replay arm showed both proxy hits and strong prefix reuse. All 6,027 independent queue samples succeeded.
- The scheduler's separate admission probe returned `unknown_load` on `c2-intersection` in the third cold six-client block. That turn went directly to the strong model and passed in 10.815 s. The trace cannot distinguish a timeout from another unusable reading. The strict verifier classifies this as an availability blocker, even with all answers correct and no unintended effects.
- Without prefetch, single-client p95 and maximum were 6.275 s against 6.099 s for strong-only. Its throughput was 15.83 against 16.62 correct turns/min. Six-client replay p95 and maximum were 15.100 and 15.787 s against 13.615 and 15.300 s. The predeclared rule requires both adaptive arms to pass.

## Reproduce and review

Use the [bounded protocol](SCHEDULER_QUALIFICATION.md) with `--seed 1799610882` on an idle, stable host to reproduce the workloads. The [measured source revision](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/2956525096d989f4263f6c143910e158504d5596) matches the normalized source hashes in the receipt. Run the following offline from this PR. Add `--check-sources` only when verifying the original measured checkout.

```sh
python scripts/verify_qualification.py reports/scheduler-cold-queue-bounded.json
python scripts/inspect_checkpoint.py reports/scheduler-cold-queue-interrupted.json
```

A valid seal alone does not satisfy the promotion rule. The [next evaluation](SCHEDULER_DISCOVERY.md) records admission errors and compares latency without prefetch on two new seeds with the same safety limits.
