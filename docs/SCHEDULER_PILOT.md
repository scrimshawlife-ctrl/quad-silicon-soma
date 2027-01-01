# Monitored pilot with Git, SQLite and local files

**Keep fixed SpecAgent as the default.** Neither attempt yielded a complete 12-client comparison. The single-client data justify keeping adaptive available by opt-in. They give no basis for a deep-queue recommendation. No deployment or default change took place.

We planned 240 turns on each of two seeds. Both attempts used seed `3969966144`. The first recorded 60 turns, the second 84, all correct, grounded and within the tool grants. These sets overlap. No results were pooled or carried over. Seed `1530161145` never started.

## One client, cold

Every cell represents 12 correct turns. The columns are separate attempts. Compare policies within a split. The prefetch-enabled arm used eight approved reads per attempt. The other adaptive arm used zero prefetch reads, seven initial file selections and two model-selected follow-ups per attempt.

| Policy | 35/65 p95 = max (s) | Correct/min | 15/85 p95 = max (s) | Correct/min |
|---|---:|---:|---:|---:|
| Strong-only | 9.71788 | 15.66 | 6.76958 | 14.87 |
| Fixed SpecAgent | 6.49009 | 12.04 | 8.51668 | 11.17 |
| Adaptive with prefetch permission | 6.49060 | 23.20 | 4.79007 | 20.85 |
| Adaptive without prefetch | 6.00790 | 19.27 | 5.14004 | 17.85 |

At 35/65 the adaptive arm with prefetch permission had higher throughput but narrowly lost on the maximum against fixed SpecAgent. At 15/85 both adaptive modes passed the single-client comparisons. Twelve tasks per arm on one machine are too few to distinguish a sub-millisecond difference from normal variation. We preserved the original strict comparison.

## Twelve clients

Only these blocks completed. Every row contains one group of 12. No adaptive block completed at 12 clients. The first run stopped during strong-only replay. The second stopped during fixed SpecAgent replay. Each regime needs two groups for every policy.

| NVIDIA/Radeon | Cache | Policy | Passed | Max (s) | Correct/min | Peak waiting | Samples with ≥6 waiting |
|---|---|---|---:|---:|---:|---:|---:|
| 35/65 | cold | Strong-only | 12/12 | 38.55 | 14.20 | 11 | 207 |
| 15/85 | cold | Strong-only | 12/12 | 49.13 | 14.26 | 11 | 258 |
| 15/85 | cold | Fixed SpecAgent | 12/12 | 55.89 | 12.57 | 1 | 0 |
| 15/85 | replay | Strong-only | 12/12 | 36.03 | 19.41 | 11 | 229 |

The eight-client ramp reached seven waiting requests with adaptive without prefetch. The ramp used a different workload and does not supply a missing control or pilot result. Earlier six-client synthetic successes also stay outside this comparison.

## Executed tools and NPU traffic

| Split | Git lookups | SQL queries | File reads | Listings | Writes | NPU drafts | Decision scans | Peak pilot NPU requests |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 35/65 | 10 | 25 | 50 | 5 | 10 | 28 | 104 | 1 |
| 15/85 | 14 | 35 | 70 | 7 | 14 | 56 | 124 | 1 |

All completed cold blocks passed the cache checks. All 24 adaptive admissions in each attempt obtained a live reading. Neither attempt recorded a rejected tool request, an unexpected effect or an accelerator queue warning. These counts cover completed blocks. The shared worker limits upstream traffic through the pilot only.

## What the pilot exercised

The [previous six-client benchmark](SCHEDULER_REPLAY.md) qualified adaptive for an opt-in trial. We ran this pilot against local integrations on the same Windows workstation. It used operator-style prompts built from past hardware measurements, with no production traffic or user documents. We kept the scheduler, strong and draft models, grader requirements, per-turn grants and budgets fixed across policies.

| Integration | Work submitted to the models | Evidence required |
|---|---|---|
| Git | Inspect a committed report directly or find its name via a manifest | A live `git ls-tree` lookup and the correct blob size. The manifest task also requires reading the manifest. |
| SQLite | Retrieve a latency, follow an index, compare two latencies, or extract a task name | A parameterized query for every requested ID against an on-disk database opened read-only. The original receipt supplies the expected values. |
| Filesystem | Read one or two JSON records, search a JSONL log, follow a reference, or list a directory and open the highest numbered file | Actual file reads, the directory listing where requested and the exact requested value. |
| Exports | Write one ID from disk or a task name from SQLite | The required read, exclusive creation of the one allowed file and inspection of its contents. Other input files must stay unchanged. |

Git paths, SQLite IDs and virtual filenames come from the trial’s allowlist. The adapters expose only fixed operations with typed arguments. A tool request cannot choose an arbitrary host path. Each trial gets a disposable directory. A fresh database and directories are built before timing and discarded after each block, including replay. The runner checks the database bytes after each block. Four policies see the same task order, tool schemas and permissions. Three of the 12 task types supply caller system instructions. Those turns exercise the existing bypass of compact model selectors.

### Inputs and controls

After freezing the [measured code](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/24c83ce5616972f8d2dcc95dd1de4a796c697692), we drew one even and one odd seed. Each samples three archived reports without replacement from its own half of the eight-report corpus. The runner checks each seal and compares the archive bytes with the committed Git blob. The first seed uses 599009190, 593391234 and 666607586. The reserved second seed would use 1672439704, 2271780449 and 2381701089. A separate ramp used seed 128440. Its source reports partly overlap the corpus. We reused the planned seeds after the interruption and did not tune the controller on the results.

Each seed was scheduled for 12 single-client cold tasks and two groups of 12 concurrent clients, first cold and then repeated on the same proxy. Policy order rotates. Each policy starts one of the four parallel groups across both seeds. Clients arrive 125 ms apart. Each turn has 90 seconds, 20 generations, 96 transports and 64 tool operations. The strong backend has one 32,768-token slot. Latency includes model queues and real tool calls. Correct turns per minute use the full block wall time including stagger, checks and failed turns. Table values are rounded for display. The verifier uses saved precision. With 12 observations, nearest-rank p95 equals the maximum. With 24, it is the second slowest turn.

The [original decision rule](SCHEDULER_QUALIFICATION.md#decision-rule) applies to each policy, seed and load separately. For this pilot a deep block needs at least two samples with **six or more deferred GPU requests**, above the previous six-client peak of five. Both parallel blocks must qualify for strong-only and the candidate. Fixed drafting can serialize clients before the GPU. It is still compared on quality, availability, p95, maximum and throughput. The pilot also flags rejected adapter calls and sampling errors for the candidate or either control. The global default requires both adaptive modes to pass every comparison. The verifier never changes runtime settings.

### Why both attempts stopped

We started with the previous 35/65 NVIDIA/Radeon Vulkan split. The watchdog stopped the first attempt when NVIDIA free memory dropped from 4,834 to 291 MiB in about 13 seconds. GPU temperature was 46.38 °C at that sample. The logs do not establish which process consumed that memory. The monitor also had a 22.914-second gap earlier in this attempt. [The interrupted archive](../reports/scheduler-pilot-interrupted.json) retains the unsealed checkpoint and numeric samples. All 60 completed turns passed. An unfinished replay has no score. At one client the adaptive maximum with prefetch permission was 6.49060 seconds vs 6.49009 for fixed SpecAgent, a 0.51 ms loss under the strict rule.

We stopped only the pilot servers and reran the ramp at one, four and eight clients. We restarted seed `3969966144` with the same measured revision and a **15/85 Vulkan split** to leave NVIDIA memory available. All four policies used this split for the second attempt. The split and task mix changed from the six-client campaign, so comparing absolute times across campaigns would conflate several changes.

The [second archive](../reports/scheduler-pilot-interconnect.json) records a Windows WHEA-Logger event 19, a corrected processor bus/interconnect error, on APIC 0, bank 28. A separate FastFlowLM process started five seconds before the warning and another llama-server started one second after it. The last completed block had already been saved. A matching warning occurred about seven minutes before a previous unexpected reboot. This timing establishes no causal link. The second attempt had 9,292 MiB free on the NVIDIA device at the last sample. Neither attempt restarted the OS. We shut down both pilot backends and left other services alone.

The monitors checked for boot changes, hardware and display errors, resource exhaustion, NVIDIA temperature above 80 °C, less than 500 MiB free NVIDIA memory and less than 3,072 MiB available system memory. The runner checks a heartbeat before each block and NPU dispatch. A stale or negative signal stops work at these checks. It cannot recall in-flight work. The archives include sample offsets in milliseconds, memory in MiB and temperature in hundredths of a degree Celsius. An archive seal covers a partial checkpoint and the accompanying observations. It cannot turn a prefix into a complete receipt or establish the cause of a fault.

## Verification

[Measured revision](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/24c83ce5616972f8d2dcc95dd1de4a796c697692) · [Adapters](../scripts/pilot_tools.py) · [Workload builder](../scripts/pilot_workloads.py) · [Protocol](SCHEDULER_QUALIFICATION.md)

```sh
python scripts/inspect_pilot.py --check-sources reports/scheduler-pilot-interrupted.json
python scripts/inspect_pilot.py --check-sources reports/scheduler-pilot-interconnect.json
```

Use `--check-sources` only when the measured files match. The inspector reconstructs the schedule, tool grants, answer digests, budgets and queue evidence. It leaves incomplete comparisons empty. Both receipt readers check the archives. The original model text, device logs and local filesystem paths are excluded.

## Conditions for resuming

First resolve the processor warning and confirm host stability. Reserve a period with exclusive access to FastFlowLM and the strong backend. The [Windows guard](../scripts/watch_pilot.ps1) adds explicit process checks after these interruptions. It samples processes and cannot prevent a competing client from starting between samples or sharing the same service. Use a dedicated host window. The guard never starts or stops services.

On Windows with PowerShell 7, run `./scripts/watch_pilot.ps1 -Preflight` before launching the dedicated servers. Follow the [one-slot backend and balanced NPU setup](SCHEDULER_QUALIFICATION.md#reproduce), using a fixed GPU split across both seeds. This pilot used SelfForge 35B Gen6 Q4_K_M on an RTX 5060 Ti and Radeon 8060S with llama.cpp build `b13002-e339c7d31`, Qwen3.5 2B and D3 Nano on XDNA2 in balanced mode. Cold blocks start a new Rust proxy and disable strong prompt reuse. Replays share the proxy. Weights and OS caches stay resident.

Start the guard in its own terminal with the actual process IDs and new output paths. Use a new directory for each attempt. The example assumes the repository root and default pilot ports except for the strong server on 38181.

```powershell
./scripts/watch_pilot.ps1 -FlmPid $flm.Id -LlamaPid $llama.Id -HealthFile pilot.health -SamplesFile pilot.csv
```

Run a low-client health check before the matrix. Keep the guard active throughout. Stop it after the pilot. Record the split, monitor data and build with the measurements. Restart both seeds from the beginning on the same settings. Treat the first as a repeat. A fresh evaluation after any tuning needs two newly drawn opposite-parity seeds.

```powershell
$common = @('--opt-in','--proxy-binary','crates/quad-soma-rs/target/release/quad-soma-rs.exe',
            '--flm-log','flm-run.log','--health-file','pilot.health','--llama-port','38181')
python scripts/pilot_scheduler.py @common --seed 3969966144 --out first.json
if ($LASTEXITCODE) { throw 'Pilot stopped' }
python scripts/pilot_scheduler.py @common --seed 1530161145 --out second.json
if ($LASTEXITCODE) { throw 'Pilot stopped' }
python scripts/verify_pilot.py --check-sources first.json second.json
```
