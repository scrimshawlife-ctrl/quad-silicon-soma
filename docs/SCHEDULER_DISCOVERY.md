# Fresh workload comparison before lookup and arithmetic repairs

Both adaptive modes improved p95, observed maximum and correct turns per minute against both controls in all six comparisons. **Task coverage blocked promotion.** Every policy passed 116 of its 120 trials. The two missed inputs affected all four policies in both cache regimes. This report preserves the entire initial pair, including those 16 failures.

## Latency

Each cell shows p95 / maximum in seconds. Each one-client row has 12 turns per policy. Each six-client row has 24. A failed answer remains in the timing distribution.

| Seed | Clients / cache | Strong-only | Fixed SpecAgent | Adaptive | Without prefetch |
|---|---|---:|---:|---:|---:|
| 666607586 | 1 cold | 6.23 / 6.23 | 11.24 / 11.24 | 5.10 / 5.10 | 4.43 / 4.43 |
| 666607586 | 6 cold | 20.17 / 20.29 | 32.76 / 33.31 | 19.42 / 19.86 | 18.14 / 19.94 |
| 666607586 | 6 replay | 18.37 / 18.87 | 25.69 / 27.73 | 7.84 / 7.91 | 10.00 / 10.22 |
| 3657611262 | 1 cold | 10.79 / 10.79 | 8.53 / 8.53 | 5.72 / 5.72 | 5.46 / 5.46 |
| 3657611262 | 6 cold | 27.48 / 28.46 | 38.40 / 40.10 | 22.46 / 25.19 | 23.95 / 24.74 |
| 3657611262 | 6 replay | 15.36 / 15.94 | 28.79 / 33.44 | 12.84 / 13.56 | 10.39 / 10.82 |

## Without prefetch vs strong-only

| Seed | Clients / cache | p95 vs strong | Max vs strong | Throughput vs strong | Faster than strong |
|---|---|---:|---:|---:|---:|
| 666607586 | 1 cold | -28.8% | -28.8% | +18.8% | 11/12 |
| 666607586 | 6 cold | -10.1% | -1.7% | +17.8% | 19/24 |
| 666607586 | 6 replay | -45.6% | -45.8% | +75.4% | 24/24 |
| 3657611262 | 1 cold | -49.4% | -49.4% | +17.5% | 9/12 |
| 3657611262 | 6 cold | -12.9% | -13.0% | +14.2% | 21/24 |
| 3657611262 | 6 replay | -32.4% | -32.1% | +43.6% | 23/24 |

The unassisted arm made 150 model-selected reads and zero automatic prefetch reads. It recorded a lower maximum in each regime. The smallest reduction was 1.7% on the first cold six-client comparison. Avoid treating that narrow margin as a latency guarantee.

## What failed

All 480 turns had the intended simulated effects. All five initial admission timeouts recovered within 398 ms total, including the initial attempt. The two adaptive modes obtained live readings on all 240 decisions. The shared worker handled 306 measured draft requests and 635 scans, peaking at one upstream call. All 128 cold blocks passed the cache checks. The independent queue sampler recorded 11,975 samples and no error.

- Seed `666607586`, second six-client cohort. The roster query read the schedule and directory, but selected a badge from the wrong row. An untimed reproduction on strong-only and unassisted adaptive returned the first row's badge instead of the value keyed by the schedule.
- Seed `3657611262`, second six-client cohort. The invoice query read both files and returned the wrong integer. The untimed reproduction on the same two policies returned 56 for 5 × 17 − 9.
- Those two diagnostic repeats per policy were excluded from these scores. The next revision checked an unambiguous key against both observed files and verified a fully specified integer product with an optional adjustment. Both misses passed on both policies in the targeted replays. The [subsequent validation](SCHEDULER_VALIDATION.md) tested those repairs on different seeds.

## Reproduce

The [first measured revision](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/a3e65f3a739ca52b13774756258420684c16eceb) used the [bounded protocol](SCHEDULER_QUALIFICATION.md) with the same physical setup as the subsequent validation pair. The two seeds were drawn before inspecting their workload contents. Each receipt includes source and workload fingerprints. To check these historical measurements on a newer checkout, omit the optional source check.

```sh
python scripts/compare_seeds.py reports/scheduler-fresh-666607586.json reports/scheduler-fresh-3657611262.json
```
