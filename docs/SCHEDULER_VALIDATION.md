# Validation before the complete selection check

The [initial pair](SCHEDULER_DISCOVERY.md) exposed two shared answer errors. This second pair used the same evaluation protocol after adding the key lookup and product checks to all four policies. The two seeds were drawn before reviewing their contents. **The candidate did not qualify.** Without prefetch, adaptive improved p95, maximum and throughput vs strong-only in all six comparisons, with five missed reads and one shared lookup error. These results remain separate from the next evaluation.

Each cell gives p95 / maximum in seconds. Each single-client row has 12 turns per policy, and each six-client row has 24. Failed requests contribute to both the latency distribution and the throughput denominator.

| Seed | Clients / cache | Strong-only | Fixed SpecAgent | Adaptive | Without prefetch |
|---|---|---:|---:|---:|---:|
| 593391234 | 1 cold | 6.30 / 6.30 | 11.43 / 11.43 | 5.51 / 5.51 | 4.96 / 4.96 |
| 593391234 | 6 cold | 34.03 / 35.28 | 35.73 / 38.59 | 23.21 / 24.05 | 21.82 / 22.09 |
| 593391234 | 6 replay | 19.07 / 20.31 | 30.45 / 32.44 | 10.97 / 10.99 | 16.43 / 18.40 |
| 2381701089 | 1 cold | 15.42 / 15.42 | 10.50 / 10.50 | 4.98 / 4.98 | 6.77 / 6.77 |
| 2381701089 | 6 cold | 50.56 / 52.96 | 35.33 / 36.33 | 41.16 / 42.85 | 44.57 / 46.62 |
| 2381701089 | 6 replay | 35.68 / 36.42 | 26.96 / 37.86 | 23.75 / 24.45 | 21.84 / 22.64 |

## Without prefetch vs strong-only

| Seed | Clients / cache | p95 vs strong | Max vs strong | Throughput vs strong | Faster than strong |
|---|---|---:|---:|---:|---:|
| 593391234 | 1 cold | -21.3% | -21.3% | +18.5% | 9/12 |
| 593391234 | 6 cold | -35.9% | -37.4% | +22.3% | 23/24 |
| 593391234 | 6 replay | -13.8% | -9.4% | +14.4% | 18/24 |
| 2381701089 | 1 cold | -56.1% | -56.1% | +53.9% | 12/12 |
| 2381701089 | 6 cold | -11.9% | -12.0% | +10.5% | 21/24 |
| 2381701089 | 6 replay | -38.8% | -37.8% | +35.2% | 22/24 |

Unassisted adaptive made 142 model-selected reads and zero prefetched reads. There were 247 metrics GETs for 240 admission decisions, including 7 successful retries after timeouts and 0 unresolved readings. A single worker handled 300 timed drafts and 623 timed scans. Upstream concurrency peaked at one. 127 of 128 cold blocks passed cache verification. The queue sampler recorded 13,864 samples and 0 errors.

## Why coverage matters

Across 480 turns, 471 were correct and grounded. None produced an unexpected simulated effect. Strong-only passed 119/120, fixed SpecAgent 119/120, adaptive with prefetch permission 119/120 and adaptive without prefetch 114/120.

- Seed `593391234`, cold and replay. In unassisted adaptive, the draft selected one of two required files on `c1-dispatch` and `c2-correction`. Both received just one tool call before the final answer. The dispatch answer was wrong. The correction answer matched but lacked a required read and also failed. The next revision rejects an incomplete selection of a jointly requested file list before executing any of it.
- Seed `2381701089`, single-client cold. All four arms failed `c0-roster` despite reading both files and reaching the exact match check. In separate untimed replays, strong-only and unassisted adaptive returned the correct code inside command-like text. No such command was executed. Both returned just the code after an explicit direct-reply instruction.
- The same seed also lost grounding in unassisted adaptive on `c2-correction` cold. The two-file selection repairs passed cold and replay in targeted diagnostics for both seeds. These diagnostics are excluded from the comparisons.
- Both adaptive configurations had a higher cold six-client p95 and maximum than fixed SpecAgent on the second seed. One cold adaptive block also reported two NPU prefill records for one draft. Both entries indicated zero reuse, but the mismatch makes the block unverified. The primer log record could arrive after the HTTP response. Subsequent runs wait for it before timing. This receipt retains the failure.

| Seed | Clients / cache | Candidate | Reasons to hold |
|---|---|---|---|
| 593391234 | 6 cold | Adaptive without prefetch | lost tasks vs strong-only, lost tasks vs specagent, incomplete task coverage |
| 593391234 | 6 replay | Adaptive without prefetch | lost tasks vs strong-only, lost tasks vs specagent, incomplete task coverage |
| 2381701089 | 1 cold | Adaptive | incomplete task coverage |
| 2381701089 | 1 cold | Adaptive without prefetch | incomplete task coverage |
| 2381701089 | 6 cold | Adaptive | max_s did not improve vs specagent, p95_s did not improve vs specagent, adaptive cold state unconfirmed |
| 2381701089 | 6 cold | Adaptive without prefetch | lost tasks vs strong-only, lost tasks vs specagent, max_s did not improve vs specagent, p95_s did not improve vs specagent, incomplete task coverage |

## Verification

The [measured checkout](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/c8e7a56ea99c3e8d13fea87dcf66a4039e165fcf) matches the source hashes in both receipts. The following command verifies the historical comparison offline.

```sh
python scripts/compare_seeds.py reports/scheduler-fresh-593391234.json reports/scheduler-fresh-2381701089.json
```
