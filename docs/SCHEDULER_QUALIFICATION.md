# Scheduler qualification protocol

The [monitored pilot](SCHEDULER_PILOT.md) extends the checks below to real Git, SQLite and filesystem operations with up to 12 clients. Its receipts and decision are separate from the in-memory workload.

The candidate extends approved prefetch to a single named input and adds concise tool instructions when adaptive has grounded observations and the caller supplied no system instructions. The controller still calls the strong model. It never resolves a path from file contents during prefetch. A model can subsequently request a reference through the usual tool path. From version 3, a scoped turn can use [model-selected reads](SCHEDULER.md#model-selected-reads) even when the caller has disabled prefetch.

## Decision rule

Use matched comparisons within each run. Do not tune on the new cases and then present the same cases as a fresh test.

1. First repeat the original v6 schedule twice. Include unsuccessful turns and measure the maximum separately from nearest-rank p95 at one and two clients.
2. Test the new candidate with and without prefetch approval. The latter arm has a pressure probe but no application path policy. This separates the benefit of an integration from what a general caller can expect. A client without a pressure probe will take the direct fallback in adaptive mode.
3. For each new workload and load, require the candidate to complete every task correctly and without unexpected effects. Check for losses on each task against both strong-only and the incumbent fixed SpecAgent. Count availability failures in the controls, failed drafts and missing load data as reasons to withhold a recommendation.
4. Require strictly lower observed maxima and p95 than both controls and at least as many correct tasks per minute as both. For six-client results require at least two blocks with at least two samples showing three or more deferred requests, for strong-only and for the candidate. A policy can reduce queueing itself, so report measured depth for every arm.
5. A global default needs both adaptive configurations to clear the comparisons. A passing result on this single workstation would justify a larger pilot. A finite maximum on synthetic workloads cannot bound future latency. The experiment never switches the default automatically.

## Workload

The harness draws a 32-bit seed at launch and records it. Three cohorts each supply twelve cases with independently generated values and paths. They cover train dispatch, conditional routing, invoices, edition discovery, catalog references, shipping labels, instrument logs, reservoir capacity, corrections, staff rosters, packing and set intersection. The names, inputs and expected answers are generated outside the scheduler. The runner uses the v6 tool schemas with a caller-defined grant. A read-only task receives only the two read tools. For each of the two write tasks per cohort, the executor also permits a single strong write to the specified output. No reference answer or required read set goes to the controller. The grant is enforced before tool execution regardless of what the model requests. The role of the scorer is unchanged.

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
- Use a dedicated FastFlowLM process with `--prefix-slots 0 --prefix-cache-mb 0`. The runner displaces its last continuation with an unrelated one-token request before each cold block. Starting with the final selection revision, the runner waits for exactly one primer prefill record before it starts timing. Any missing or extra primer record stops the run. It reconciles draft calls with prefill counts in that process's stdout and checks the first draft for reuse. Continuation within a block is allowed. This distinguishes the live continuation from [saved prompt snapshots](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.11).
- Replays must show proxy cache hits and reported strong prefix reuse across the arm. Model weights, the operating system cache and the hardware stay resident throughout. Process startup, the NPU primer and measurement snapshots are outside the latency timer. An unrelated model request can affect a shared workstation.

## Bounded NPU protocol

Versions 2 through 4 retain the workload, order, deadlines, grading and promotion rule. Replaying a previously inspected seed is a regression test. Keep the first interrupted attempt and subsequent complete runs separate.

1. Share a scheduler across the clients in a block. The fixed control waits for a drafting permit within the turn budget. Adaptive uses a nonblocking permit. No permit is held across the strong handoff.
2. Route Python drafting and all Rust decision scans through the same single-worker loopback server. It completes an upstream response before serving another request. A transport failure or invalid upstream status closes the gate to further dispatch. A dedicated FLM process is essential because unrelated clients can bypass this worker.
3. Count actual upstream draft and scan requests per block, excluding the cold primer. The verifier checks the observed peak, the draft counts against client records, the scope of each task and evidence-check counts. A batch with an FLM accelerator queue warning aborts the run.
4. An optional external monitor can atomically write `OK` to the path supplied with `--health-file`. Refresh the file more often than every 12 seconds. An expired or negative signal stops new blocks and NPU dispatch. It cannot recall already issued work. Agree on host-specific stop conditions and check health at low client counts first. An uninterrupted run alone cannot diagnose a previous reset.

## Fresh seeds and admission evidence

Version 3 adds the number, elapsed time and error categories of metrics requests to each plan. A second successful reading is a recovery. The first error remains visible and both GETs are charged. Failing to obtain a usable sample still blocks promotion even if the strong fallback returns a correct answer. The separate queue sampler does not supply admission readings.

The receipt also records which model selected file numbers, the number of selected inputs and the strong completion token count. The verifier distinguishes model-selected tool calls from application-approved prefetch. It rejects a prefetch in the unassisted arm and checks the generation and transport costs of selection. All arms within a measured revision use the same strong model, declared permissions, evidence checks and grading rules. All drafting policies use the same NPU model.

Version 4 records strong follow-up selections, executed reference reads and completion tokens. An initial file selection, a subsequent read of a reference and application-approved prefetch are separate operations. The verifier checks that reference selections have a source tool result, a strong generation per attempt, a final generation on completion and a charged tool per executed read. Only read-only adaptive turns with a valid load reading may use them. The version 3 archives remain verifiable. The comparison rejects mixed versions.

For a multi-seed evaluation, choose distinct seeds before reviewing the inputs. Use the same measured source files, server build, models, proxy and resource limits for each run. Test every regime against both controls in each run separately. The comparison refuses duplicate seeds, overlapping workload fingerprints and differences in recorded settings. Neither the maximum nor the p95 is pooled across runs. Passing all gates supports a broader pilot. The script does not change the runtime default.

## Reproduce

Start the one-slot backend described in [the guide](SCHEDULER.md) with metrics enabled. Use a dedicated FastFlowLM port and log, with no other drafter clients. Build the native proxy. Run these in separate shells with the normal local backend authorization configured. The runner manages its own temporary proxies and requires a free loopback port, by default 38124. It reads prefill counts and looks for accelerator queue warnings in the dedicated server log.

```sh
flm serve qwen3.5:2b --decision d3:nano --host 127.0.0.1 --port 53625 --pmode balanced --prefix-slots 0 --prefix-cache-mb 0 >flm-run.log
```

```sh
python scripts/qualify_scheduler.py --proxy-binary crates/quad-soma-rs/target/release/quad-soma-rs --flm-log flm-run.log --out qualification.json
python scripts/verify_qualification.py --check-sources qualification.json
```

On Windows use the `.exe` path and redirect stdout as UTF-8. Supply `--seed` with the reported value for an exact workload replay. Use a new output filename. To compare two complete receipts of the same version (3 or 4), run `python scripts/compare_seeds.py --check-sources first.json second.json`. The incomplete checkpoint is unsealed. Only a complete matrix receives a seal. Omit `--check-sources` to inspect an archive on a different checkout. A structurally valid receipt can contain a failed comparison.

## Attributing one-slot server time

For an optional breakdown, keep the dedicated llama.cpp server's timing log locally. The following command uses the per-request prompt and decode records. It matches a unique contiguous sequence using the number of calls and total completion tokens in every block of a complete receipt. It rejects missing or ambiguous matches, overlapping timing records and server time exceeding measured block time. Use a clean log from a single slot. Treat a match as supporting evidence. The server log and the receipt do not share request IDs.

```sh
python scripts/scheduler_timing.py qualification.json llama-stderr.log
```

The report includes numerical timings and counts. It contains no log lines. Prompt and decode time are server work, while elapsed client latency also includes admission, queueing, scans and tool execution. Clients overlap, so summing their latencies would count the same queue delay several times.

## Interrupted runs and diagnostics

Keep a partial checkpoint distinct from a completed report. The interruption archive stores its original digest and checks that the saved blocks are a contiguous prefix of the scheduled matrix. A change of policy, concurrency or host requires a separate run. The archive verifier never marks a partial run eligible for promotion.

```sh
python scripts/inspect_checkpoint.py qualification.partial --archive interrupted.json
python scripts/inspect_checkpoint.py --check-sources interrupted.json
```

For diagnosis on a stable, idle test host, `scripts/replay_read_policy.py` compares full and limited schemas with a read-only executor guard on both arms. It takes a complete report or an archive with all single-client trials. It selects the missed read-only tasks after scoring, uses the same synthetic filesystem and records function names and effects without arguments or model text. These diagnostic repetitions are ineligible for the benchmark. Use the matching checkout for its source check. The new bounded regression uses the ordinary runner and original seed instead of this diagnostic script.

```sh
python scripts/replay_read_policy.py interrupted.json --proxy-binary crates/quad-soma-rs/target/release/quad-soma-rs --out read-policy.json
```
