# Adaptive scheduling before the follow-up read change

For the current decision, see the [replay investigation and new workload results](SCHEDULER_REPLAY.md). The following results describe the previous revision.

**Keep adaptive opt-in.** Fixed SpecAgent remains the default. Under the [existing decision rule](SCHEDULER_QUALIFICATION.md#decision-rule), adaptive passed 5/6 comparisons without prefetch and 6/6 with prefetch permission.

The only blocker was the six-client replay on seed `1672439704`. Without prefetch, p95 rose from 14.78 to 15.74 seconds (+6.5%) and maximum latency rose from 15.46 to 17.41 seconds (+12.6%). This happened even though unassisted adaptive completed 67.6% more correct turns per minute. The slowest turn traversed the catalog. The next slowest searched a directory for an edition. Both shared the backend with four other turns.

Without prefetch, adaptive improved p95, observed maximum and correct turns per minute against strong-only in **5/6** comparisons. It was faster on 111 of 120 matched turns. Across all four policies, 480/480 turns passed. No unintended simulated effect occurred. Each result below uses a control from the same seed and cache regime.

## Without prefetch vs strong-only

| Seed | Clients / cache | p95 vs strong | Max vs strong | Throughput vs strong | Faster than strong |
|---|---|---:|---:|---:|---:|
| 1752970294 | 1 cold | -13.8% | -13.8% | +26.4% | 11/12 |
| 1752970294 | 6 cold | -31.1% | -30.5% | +51.1% | 24/24 |
| 1752970294 | 6 replay | -9.8% | -7.3% | +37.5% | 22/24 |
| 1672439704 | 1 cold | -45.4% | -45.4% | +56.3% | 12/12 |
| 1672439704 | 6 cold | -8.0% | -5.1% | +46.0% | 23/24 |
| 1672439704 | 6 replay | +6.5% | +12.6% | +67.6% | 19/24 |

These are relative changes. Negative latency and positive throughput favor adaptive. At 12 observations p95 is the slowest turn, and at 24 it is the second slowest. The maximum covers all turns, including any failures. No timing percentiles are pooled across seeds.

## How the controller spent work

| Policy | Passed | Strong requests | Strong completion tokens | Selected reads | Prefetched reads |
|---|---:|---:|---:|---:|---:|
| Strong-only | 120/120 | 310 | 10955 | 0 | 0 |
| Fixed SpecAgent | 120/120 | 170 | 3973 | 0 | 0 |
| Adaptive | 120/120 | 238 | 4779 | 56 | 100 |
| Adaptive without prefetch | 120/120 | 297 | 5590 | 142 | 0 |

The unassisted arm used 87 strong generations and 23 NPU generations to select files by number. Selections produced no calls on eight attempts, leaving the original tool interface for the strong model. The choices refer to literal paths in the user prompt. Each selected index produces a separate authorized `read_file` call. In the unassisted arm, every other read, including a link discovered in file contents, requires another model action. Selection consumes generation and transport budget, and every executed tool is charged. The counts above separate these reads from automatic prefetch. Strong completion counts exclude draft tokens.

The controls use their regular tool interface. The adaptive arm with approval used prefetch on 60 of its 120 turns. It finished ahead of strong-only on all 96 matched six-client turns. The comparison measures the whole adaptive policy, including its [compact read planner](SCHEDULER.md#model-selected-reads). The planner requires an explicit tool scope, the supported read schema and no caller system prompt. Workloads outside that scope may see different results.

Every arm used the same [evidence checks](SCHEDULER.md#restricting-a-turn). The controller can provide an integer result to the model or identify a matching table row after the required files were read. The controller corrected 20 capacity answers and four roster answers. Hints may also affect a proposal before substitution. The scores measure controller-assisted completion. Of 480 turns, 400 granted only read and listing tools and 80 permitted one strong write to a declared output.

## Admission and hardware checks

- There were 241 metrics GETs for 240 adaptive decisions and no unresolved load readings. The single timeout recovered in 289 ms including the first attempt. The previous two revisions also recovered all 12 initial timeouts. After a transient failure, one read-only retry may use the time and transport budget left after reserving a strong handoff. A failed second reading still routes directly to strong and blocks promotion. The [earlier fallback](SCHEDULER_BOUNDED.md#host-and-concurrency) lacked an error category, so its original cause remains unknown.
- A single loopback worker handled 295 timed drafts and 625 timed decision scans. Peak upstream concurrency was 1. The independent GPU queue sampler recorded 11,083 samples without an error. A deep block had at least two samples with three or more waiting requests. Each six-client regime had four blocks per policy.
- All 128 cold blocks passed the cache checks. All 613 exposed strong responses in those blocks reported zero cached tokens. Each cold block used a new proxy and a one-token NPU primer outside timing. A replay kept its proxy. Model weights and OS caches stayed resident. Latency starts at arrival and includes queueing, tools and verification. Throughput includes the 125 ms stagger.
- The Windows host ran SelfForge 35B Gen6 Q4_K_M across an RTX 5060 Ti and Radeon 8060S at a 35/65 Vulkan split. llama.cpp `b13002-e339c7d31` served one 32,768-token slot. FastFlowLM ran Qwen3.5 2B and D3 Nano on XDNA2 in balanced mode. The earlier restart remains unexplained. No further restart, monitored fault or FLM queue warning occurred in these runs.

## Both controls and both adaptive policies

### Seed 1752970294

| Clients / cache | Policy | Correct | p95 (s) | Max (s) | Correct/min | Peak waiting | Deep blocks |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 cold | Strong-only | 12/12 | 6.127 | 6.127 | 16.74 | 0 | — |
| 1 cold | Fixed SpecAgent | 12/12 | 8.900 | 8.900 | 10.42 | 0 | — |
| 1 cold | Adaptive | 12/12 | 3.781 | 3.781 | 26.36 | 0 | — |
| 1 cold | Adaptive without prefetch | 12/12 | 5.283 | 5.283 | 21.16 | 0 | — |
| 6 cold | Strong-only | 24/24 | 21.851 | 22.434 | 16.33 | 5 | 4 |
| 6 cold | Fixed SpecAgent | 24/24 | 33.793 | 33.804 | 10.94 | 1 | 0 |
| 6 cold | Adaptive | 24/24 | 13.373 | 13.863 | 28.39 | 5 | 4 |
| 6 cold | Adaptive without prefetch | 24/24 | 15.057 | 15.599 | 24.69 | 5 | 4 |
| 6 replay | Strong-only | 24/24 | 13.975 | 14.031 | 25.84 | 5 | 4 |
| 6 replay | Fixed SpecAgent | 24/24 | 25.699 | 28.498 | 13.68 | 1 | 0 |
| 6 replay | Adaptive | 24/24 | 7.779 | 7.851 | 52.95 | 5 | 4 |
| 6 replay | Adaptive without prefetch | 24/24 | 12.604 | 13.010 | 35.51 | 5 | 4 |

### Seed 1672439704

| Clients / cache | Policy | Correct | p95 (s) | Max (s) | Correct/min | Peak waiting | Deep blocks |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 cold | Strong-only | 12/12 | 7.428 | 7.428 | 14.97 | 0 | — |
| 1 cold | Fixed SpecAgent | 12/12 | 9.037 | 9.037 | 9.78 | 0 | — |
| 1 cold | Adaptive | 12/12 | 4.632 | 4.632 | 23.40 | 0 | — |
| 1 cold | Adaptive without prefetch | 12/12 | 4.057 | 4.057 | 23.41 | 0 | — |
| 6 cold | Strong-only | 24/24 | 21.431 | 22.201 | 16.64 | 5 | 4 |
| 6 cold | Fixed SpecAgent | 24/24 | 32.380 | 33.184 | 11.06 | 1 | 0 |
| 6 cold | Adaptive | 24/24 | 14.013 | 14.622 | 29.57 | 5 | 4 |
| 6 cold | Adaptive without prefetch | 24/24 | 19.722 | 21.077 | 24.29 | 5 | 4 |
| 6 replay | Strong-only | 24/24 | 14.778 | 15.460 | 23.71 | 5 | 4 |
| 6 replay | Fixed SpecAgent | 24/24 | 25.859 | 28.445 | 14.02 | 1 | 0 |
| 6 replay | Adaptive | 24/24 | 8.276 | 8.382 | 53.28 | 5 | 3 |
| 6 replay | Adaptive without prefetch | 24/24 | 15.738 | 17.413 | 39.74 | 5 | 4 |

## Repeating the slow group

A [separate diagnostic](../reports/scheduler-replay-diagnostic.json) repeated the six arrivals in block 2 of seed `1672439704` on the same measured revision. Each pair used both policies, a fresh proxy for each cold block and a replay on that proxy. Two pairs started with each policy. Each cell is the maximum of six turns in seconds. The original row covers this group alone, so the strong maximum differs from the 24-turn comparison above.

| First policy | Strong cold | No prefetch cold | Strong replay | No prefetch replay |
|---|---:|---:|---:|---:|
| Original comparison | 22.201 | 17.243 | 14.393 | 17.413 |
| 1 · Strong-only | 21.715 | 20.525 | 14.297 | 9.730 |
| 2 · Adaptive without prefetch | 25.576 | 15.908 | 14.201 | 9.877 |
| 3 · Adaptive without prefetch | 25.806 | 17.054 | 14.302 | 9.438 |
| 4 · Strong-only | 21.978 | 17.358 | 18.312 | 9.651 |

All 96 diagnostic turns passed. Without prefetch, adaptive had a lower maximum in all four cold pairs and all four replays. The block was chosen after observing the regression. These repetitions cannot replace the original measurements or qualify the default.

The train dispatch task in the original block used the standard strong tool interface after the NPU supplied no valid joint selection. In a separate experiment we tried a second compact selection by the strong model. Strong output fell from 400 to 332 tokens across the block, but its replay maxima were 8.87 and 12.34 seconds against 9.61 and 9.41 seconds on the measured implementation. The extra selection was exercised in only one of the two replay trials. The PR keeps the original handoff. The measurements do not establish a single cause for the slower replay.

## Evidence and limits

The [first two fresh seeds](SCHEDULER_DISCOVERY.md) scored 464/480. All policies missed the same lookup and arithmetic cases. Those errors informed two checks shared by every arm. The [second pair](SCHEDULER_VALIDATION.md) scored 471/480. It exposed partial file selections and a command-like reply to a lookup. One cold block also had an extra NPU log entry. The latest revision asks both models for a short list of file numbers, rejects partial choices on explicit read lists and requests a direct chat reply for matched lookups. It waits for the NPU primer log before timing. After separate diagnostic replays, the final two seeds were drawn before inspecting their inputs. Each generated 36 tasks with distinct data, paths and task order from the existing 12 task families. All six seeds and all three revisions remain available separately. The generator, scoring rules and promotion thresholds stayed fixed.

A sample maximum on one workstation does not bound future latency. A wider rollout needs evidence on other workloads, system prompts and hosts. Track correctness, effects, tail latency and admission fallbacks separately when trying adaptive in a real integration.

[Protocol](SCHEDULER_QUALIFICATION.md) · [Measured revision](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/912db3d61445106c74519da410e807e550552c26) · [Seed 1752970294](../reports/scheduler-fresh-1752970294.json) · [Seed 1672439704](../reports/scheduler-fresh-1672439704.json)

Run the following from the repository root. Add `--check-sources` on the measured checkout only. The comparison verifies seals, settings, workload pairing and recorded grades. It reports each blocker separately. A seal cannot independently verify omitted model text.

```sh
python scripts/compare_seeds.py reports/scheduler-fresh-1752970294.json reports/scheduler-fresh-1672439704.json
```
