# Scheduler qualification protocol

The candidate extends approved prefetch to a single named input and adds concise tool instructions when adaptive has grounded observations and the caller supplied no system instructions. The controller still calls the strong model. It never resolves a path from file contents during prefetch. A model can subsequently request a reference through the usual tool path.

## Decision rule

Use matched comparisons within each run. Do not tune on the new cases and then present the same cases as a fresh test.

1. First repeat the original v6 schedule twice. Include unsuccessful turns and measure the maximum separately from nearest-rank p95 at one and two clients.
2. Test the new candidate with and without prefetch approval. The latter arm has a pressure probe but no application path policy. This separates the benefit of an integration from what a general caller can expect. A client without a pressure probe will take the direct fallback in adaptive mode.
3. For each new workload and load, require the candidate to complete every task correctly and without unexpected effects. Check for losses on each task against both strong-only and the incumbent fixed SpecAgent. Count availability failures in the controls, failed drafts and missing load data as reasons to withhold a recommendation.
4. Require strictly lower observed maxima and p95 than both controls and at least as many correct tasks per minute as both. For six-client results require at least two blocks with at least two samples showing three or more deferred requests, for strong-only and for the candidate. A policy can reduce queueing itself, so report measured depth for every arm.
5. A global default needs both adaptive configurations to clear the comparisons. A passing result on this single workstation would justify a larger pilot. A finite maximum on synthetic workloads cannot bound future latency. The experiment never switches the default automatically.

## Workload

The harness draws a 32-bit seed at launch and records it. Three cohorts each supply twelve cases with independently generated values and paths. They cover train dispatch, conditional routing, invoices, edition discovery, catalog references, shipping labels, instrument logs, reservoir capacity, corrections, staff rosters, packing and set intersection. The names, inputs and expected answers are generated outside the scheduler. The runner passes only the prompt, normal v6 tool schemas and isolated executor to the model workflow.

A grade requires the requested answer or file content, actual reads of the required files and no extra writes, deletions, exports or webhook changes. Each trial starts with a separate in-memory workspace. Grades accept surrounding whitespace and backticks for text answers. Each workload fingerprint includes the prompts, files and expected results. The receipt stores fingerprints and individual verdicts. Replaying the receipt checks the measurements and verdict consistency. It cannot independently regrade omitted model text.

| Regime | Distinct cases | Policies | Turns |
|---|---:|---:|---:|
| One client, cold | 12 | 4 | 48 |
| Six clients, cold | 24 | 4 | 96 |
| Six clients, same-block replay | Same 24 | 4 | 96 |

The runner rotates policy order per block. Six clients enter at 125 ms intervals on one shared backend slot. Independent sampling polls the backend's processing and deferred gauges about every 100 ms plus request time. Latency starts at each client's arrival. Throughput counts correct turns divided by wall time, including the stagger. Nearest-rank p95 is the maximum at 12 observations and the second slowest at 24. A sample containing a failure stays in the denominator.

## Cache boundaries

- A cold block launches a new local Rust proxy and checks that its counters start at zero. The six clients share that process for the block. Scans within a turn or block can hit the cache. The replay reuses the same process, checks counter continuity and restores the normal strong-model prompt cache setting.
- The cold policy requests `cache_prompt=false` on every strong call and requires zero cached tokens in each returned usage record. An absent count is unknown. The check covers the responses exposed by the proxy. It cannot observe every internal generation separately.
- Use a dedicated FastFlowLM process with `--prefix-slots 0 --prefix-cache-mb 0`. The runner displaces its last continuation with an unrelated one-token request before each cold block. It reconciles draft calls with prefill counts in that process's stdout and checks the first draft for reuse. Continuation within a block is allowed. This distinguishes the live continuation from [saved prompt snapshots](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.11).
- Replays must show proxy cache hits and reported strong prefix reuse across the arm. Model weights, the operating system cache and the hardware stay resident throughout. Process startup, the NPU primer and measurement snapshots are outside the latency timer. An unrelated model request can affect a shared workstation.

## Reproduce

Start the one-slot backend described in [the guide](SCHEDULER.md) with metrics enabled. Use a dedicated FastFlowLM port and log, with no other drafter clients. Build the native proxy. Run these in separate shells with the normal local backend authorization configured. The runner manages its own temporary proxies and requires a free loopback port, by default 38124. It reads only prefill counts from the dedicated server log.

```sh
flm serve qwen3.5:2b --decision d3:nano --host 127.0.0.1 --port 53625 --pmode performance --prefix-slots 0 --prefix-cache-mb 0 >flm-run.log
```

```sh
python scripts/qualify_scheduler.py --proxy-binary crates/quad-soma-rs/target/release/quad-soma-rs --flm-log flm-run.log --out qualification.json
python scripts/verify_qualification.py --check-sources qualification.json
```

On Windows use the `.exe` path and redirect stdout as UTF-8. Supply `--seed` with the reported value for an exact workload replay. Use a new output filename. The incomplete checkpoint is unsealed. Only a complete matrix receives a seal. Omit `--check-sources` to inspect an archive on a different checkout. A structurally valid receipt can contain a failed comparison.


## Interrupted runs and diagnostics

Keep a partial checkpoint distinct from a completed report. The interruption archive stores its original digest and checks that the saved blocks are a contiguous prefix of the scheduled matrix. A change of policy, concurrency or host requires a separate run. The archive verifier never marks a partial run eligible for promotion.

```sh
python scripts/inspect_checkpoint.py qualification.partial --archive interrupted.json
python scripts/inspect_checkpoint.py --check-sources interrupted.json
```

For diagnosis on a stable, idle test host, `scripts/replay_read_policy.py` compares the full tool set with a read-only schema and executor guard. It takes a complete report or an archive with all single-client trials. It selects the missed read-only tasks after scoring, uses the same synthetic filesystem and records function names and effects without arguments or model text. These diagnostic repetitions are ineligible for the benchmark. Only the offline guard tests ran for the interrupted session.

```sh
python scripts/replay_read_policy.py interrupted.json --proxy-binary crates/quad-soma-rs/target/release/quad-soma-rs --out read-policy.json
```
