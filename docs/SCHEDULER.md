# Scheduler and turn budgets

The scheduler runs in the Python trajectory controller, where the tool executor is available. See the [fresh-seed hardware comparison](SCHEDULER_REPLAY.md), [earlier results](SCHEDULER_RESULTS.md) and the [cold-cache and queue protocol](SCHEDULER_QUALIFICATION.md) for the evidence behind the default. Each trajectory makes its decision before the first model call. The strong model still receives every turn. Both Soma proxies enforce request limits even for clients that do not use the scheduler.

## Enable it for a local agent

Use one scheduler per drafter in each client process and reuse the configuration. Set `BENCH_API_KEY` through the local environment if the metrics server requires it. The probe sends that key to the configured metrics URL only. It declines redirects.

```
import os

from quad_soma.budget import Limits
from quad_soma.scheduler import Scheduler, llama_probe
from quad_soma.specagent import SpecAgentConfig, ToolPermissions, run_specagent_turn

load = llama_probe("http://127.0.0.1:18081/metrics", slots=1,
                   api_key=os.environ.get("BENCH_API_KEY", ""))
config = SpecAgentConfig(
    mode="adaptive",
    scheduler=Scheduler(load),
    limits=Limits(timeout_s=90, generations=20, transports=96, tools=64),
    strong_reserve_s=5,
    proxy_budget=True,
    telemetry_url=None,
)

# The application supplies the prompt, tool schemas and executor.
result = run_specagent_turn(prompt, tools, execute_tool, config, permissions=ToolPermissions())
print(result.schedule, result.status, result.budget_usage, result.exhausted_by)
```

Adjust `slots` to match the server's configured parallelism. The sample uses the normal proxy and drafter addresses on ports 8092 and 52625. The benchmark uses separate temporary addresses. The agent must supply a trustworthy read-only allowlist and executor. An ordinary chat POST alone cannot run the local drafting loop.

### Restricting a turn

Give the controller the narrowest list of tools the application trusts. The example above grants only declared `read_file` and `list_dir` functions. Both models see just the permitted schemas. An unadvertised strong call raises `PermissionError` before it reaches the executor. This check also applies to prefetch and normalized path retries. Temporary grants are scoped to a single turn even if clients share a config.

- Use `ToolPermissions(reads=frozenset({"read_file"}))` to disable listings. A custom read needs to be declared in the schemas, the application's `read_only_tools` registry and the per-turn grant. Only register operations the application has verified to be side-effect free.
- For an explicitly approved output, pass `ToolPermissions(write_once=approved_destination)` and declare `write_file`. Only the strong phase may submit the exact destination and string content, once. No path repair is attempted on writes. The application supplies the grant independently of the prompt and model outputs.
- For compatibility, omitting `permissions` grants the strong model the tools supplied by the caller. Never pass a general-purpose tool catalog to an untrusted turn without restricting it. The executor must still enforce resource access, path containment, data handling and argument validation. An application that authorizes a prefetch has granted no extra rights to follow links.

Read-only turns use a short synthesis instruction when the caller supplies none. All modes share the same response checks. A check can narrow a response only after the necessary reads.

- **Integer products.** A request for an integer result can close the tool exchange. For explicit multiplication of two named fields, optionally followed by one named addition or subtraction, the controller checks bounded signed integers from key-value files. It requires exactly the referenced fields, with no duplicates. Its numeric hint can correct an integer proposal. It never evaluates file contents as code.
- **Referenced lookups.** A missing requested reference prompts the model for a second read. A directory pointer never triggers an automatic read. When a question specifies a unique property and requests the second column of a two-column table, the controller checks for a unique exact match on the first column. It can correct a proposed table value or intermediate key. No match, duplicate keys or ambiguous inputs disable substitution.
- **Ordinal rankings.** On a two-column integer CSV with distinct values the controller can compute the requested rank and supply a numeric row hint. It only corrects a proposal that matches a known table key.

The trace records the type of each check and whether it changed the proposed text. Refusals and free-form explanations are preserved. Model quality and controller-assisted task success are different measurements.

### Decisions

| Mode or load | Draft allowance |
|---|---|
| `strong-only` | Zero rounds, no load probe |
| `specagent` | Up to `max_draft_steps`, five by default. This keeps the existing entry point's default policy. |
| `shadow` | Request the load and report a proposed round count, then run strong-only. |
| Adaptive with approved explicit reads | Read the requested files directly and skip NPU planning |
| Adaptive with free slots and no queue | Zero rounds |
| All slots occupied, no queued request | One round |
| One or two deferred requests | Up to three rounds |
| At least three deferred requests | Up to five rounds |

The scheduler uses live load and available budget. It has no access to task labels or benchmark results. Each admission GET reads both `llamacpp:requests_processing` and `llamacpp:requests_deferred`. The first request has a 250 ms timeout. A timeout, interrupted connection or HTTP 408, 502, 503 or 504 permits one more GET with a 500 ms timeout. Each timeout is capped by the remaining turn time minus the strong reserve. Both attempts count against the transport allowance. The retry never consumes the final transport. There is no cached load estimate.

A missing probe, malformed reading or unrecovered failure selects `unknown_load`. That plan goes straight to the strong model without drafting, prefetch or compact selection. A valid retry proceeds with its new reading. The plan records `probe_attempts`, `probe_ms` and a list of error categories in `probe_errors`, without exception text, credentials or URLs. Shadow and a busy drafter retain these fields. Only the read-only metrics request has this retry policy.

An NPU error after admission ends drafting and preserves the completed observations for the strong handoff. Each shared scheduler admits one draft trajectory at a time. Fixed SpecAgent waits for the permit up to the turn deadline minus its strong reserve. A timeout selects a direct handoff and appears as `drafter_timeout`. Adaptive skips a busy permit immediately. This local permit cannot coordinate separate processes or safety scans. The [qualification harness](SCHEDULER_QUALIFICATION.md) also serializes both FLM endpoints through one loopback worker.

## Read planning and handoff

### Model-selected reads

When a turn has explicit `ToolPermissions`, adaptive can present up to four literal input filenames from the user's request as numbered choices. The controller excludes the authorized write destination. This optimization requires the ordinary `read_file(path)` schema, a usable load sample, tool and generation headroom and no caller-supplied system prompt.

With free strong capacity or a busy drafter, the first strong generation chooses the files. Under pressure, an admitted NPU draft can make the same choice in one round. The model returns the input numbers in a short reply such as `R1,3`. Each selected file becomes an individual `read_file` call through the ordinary grant, executor and tool budget. The strong model receives the results through the usual scan path.

When the request begins with an explicit list of files to read together, the model must select the whole list or defer. For example, a reply of `R1` to “Compare /a.txt and /b.txt” runs zero reads. The strong model then has the regular tool interface and remaining turn budget. The controller never inserts missing IDs. For other requests the model can select a subset. Truncation, duplicate IDs, unknown numbers, refusals, mixed actions and unrecognized replies invalidate the whole selection.

Check `selection_model` and `selected_reads` separately from `prefetched_reads`. Without a prefetch callback every file read still requires a model decision. The application must enforce path access.

### Short follow-up reads

On an adaptive, explicitly read-only turn, the strong model can select a referenced file with a short response such as `READ items.csv`. This requires a live pressure reading, a supported `read_file(path)` schema, no caller system prompt and budget left for a subsequent answer. The proxy receives the full conversation and raw tool output through the normal scan path. The controller does not copy file content into its instruction.

The latest observation must match a unique successful read or directory listing in this turn. The controller considers up to four unvisited absolute paths in a result of at most 4,096 characters. They must be in the same directory as a user-named file or in the directory the user named for a listing. The model has to supply the exact filename including extension. A mixed, missing, ambiguous or truncated selection opens no files and leaves the remaining budget for the ordinary tool interface. The application still has to authorize every resource.

The next generation receives the actual read result. `reference_plans` counts strong-model selections attempted, and `reference_reads` counts the resulting reads. Neither count includes the initial model selection or any prefetch. There is no cross-turn reuse of tool decisions or observations.

### Application-approved prefetch

When an application already has a trusted path policy, it can supply a synchronous `allow_prefetch` callback on `SpecAgentConfig`. Leave it unset for a general-purpose executor. In the benchmark, reads go to the task's in-memory `SimFS` only. The following example assumes the application has an immutable map of authorized virtual text files for this turn.

```python
config.allow_prefetch = authorized_text_files.__contains__
```

After a successful load probe, adaptive can read one to four explicit paths from a leading user request such as `Read /docs/a.txt and /docs/b.txt. Summarize the differences.` A traversal such as `Start at /docs/index.txt and follow its references` authorizes consideration of the literal first path only. The application must approve it. This saves a planning generation. The controller requires a single eligible `read_file(path)` schema, permission for the entire list and a spare tool call. A missing permission or an unsupported request falls back to the usual queue policy. Shadow records `shadow/explicit_reads` without executing a prefetch.

The reads use the same executor, budget, full tool observations and cache invalidation as drafts. They run in order. A missing file ends prefetch and the strong model can repair it. `prefetched_reads` counts successful reads separately from NPU requests. Prefetch never follows instructions or links found in file contents. The callback authorizes this optimization only. The executor must enforce access for **all** callers, including model requests, and handle symlinks and other filesystem semantics if applicable.

**Concise handoff.** When adaptive already has observations, it asks the strong model to call further tools directly and keep the answer brief unless detail is requested. It leaves a caller-supplied system instruction intact. A direct fallback with no evidence preserves the ordinary strong prompt. An explicit read-only scope takes precedence across all policies.

**Measuring prompt reuse.** The optional `cache_prompt` field passes a boolean through to a compatible strong backend. The default omits the field. `strong_cached_tokens` contains each returned strong response's reported cached token count. `None` means unreported and must never be treated as zero. Proxy scans, drafter continuation, model residency and the operating system cache are separate.

**Large observations.** When a draft result exceeds `max(2400, npu_obs_preview_chars)` characters, the controller finishes that batch subject to the mutation barrier and hands the full successful reads to the strong proxy. This avoids drafting more calls from a preview with a missing middle. The old preview setting now controls this threshold. Failed reads do not become strong evidence. The proxy still applies its regular scanning, routing and validation.

**Keyed changes.** All three policies use the same deterministic check for a narrow text-only request. It requires named CSV files, an explicit start and end, a largest or smallest signed change and an exact key/delta pair. Once the requested reads are present, it joins the two endpoint tables by key. Both need matching two-column headers, the same unique keys and integer values. It computes every end value minus its start value. Incomplete joins, ambiguous requests and ties stay with the model.

For an unambiguous result the controller omits tools on the final call and supplies the winning baseline row number and signed change as a numeric follow-up. The strong model still returns the answer. The controller can correct a known key and integer pair and records the correction. Refusals and free text pass through. A structured tool call in this final phase fails without execution. A mutation clears all read evidence.

## Budget semantics

- **Time.** One monotonic deadline starts when the controller enters the turn. Each draft request is capped to leave the strong reserve. The remaining timeout is passed to each strong request. The Python client checks the deadline before and after synchronous I/O and tool calls. It cannot interrupt an already-running executor or undo an effect. External executors need their own cancellation and idempotency contracts.
- **Generations.** Draft and strong attempts each count once, including failed attempts. A proxy can use additional attempts for recovery, correction, pre-write review, stream fallback or a retry. Generation accounting measures attempted work. Use backend metrics to measure actual decode activity.
- **Transports.** The ledger includes load probes, drafts, strong backend attempts, active device scans and reranking calls. An outer strong proxy call reserves one transport for its first backend attempt. The proxy returns total usage for the call and the client adds the difference. Health polling, measurement snapshots and post-turn telemetry are separate. The transport count does not double-count the client-to-proxy hop.
- **Tool executions.** Each executor invocation counts, including a normalized-path retry. Cache hits do not invoke the executor. Draft rounds can propose more than one call. A draft cannot consume the last model request or transport. A required action that no longer fits stops the trajectory with `budget_exhausted` and a reason.
- **Compatibility.** With `proxy_budget=False`, the client limits its own work and omits the Soma extension for generic backends. Enable it for nested accounting on either updated proxy. Missing or inconsistent usage then stops the turn. On a failed proxy call, the client knows the attempted outer call and may lack the final count of internal work.

### Wire contract

Clients may tighten a server limit by sending a top-level `soma_budget` object in a chat completion request. All three fields are optional positive 32-bit integers. Unknown fields or invalid values yield 400.

```
{
  "messages": [{"role": "user", "content": "Summarize the note."}],
  "soma_budget": {"timeout_ms": 12000, "generations": 3, "transports": 12}
}
```

Both proxies strip this field before forwarding. Successful negotiated JSON replies include `soma_budget.generations` and `soma_budget.transports`. A refusal before response commitment returns HTTP 503 for work limits or 504 for the deadline, with `error.type = turn_budget` and `error.limit`. Once an SSE reply is committed the proxy can only close the stream. Streaming replies do not carry a usage envelope.

Rust defaults to eight generation attempts and 64 transports per chat request. Adjust `--max-turn-generations`, `--max-turn-transports` and `--upstream-timeout-s`. The last now also bounds the whole Rust chat path after the body is read, including preparation, scanning, correction and stream delivery. The deadline follows the request task. Model work must stay in its budget scope. Post-delivery ambiguity no longer triggers a transparent retry of a buffered POST. The explicit speculative SSE-to-JSON fallback still consumes a new generation.

The Python reference proxy uses caps of 300 seconds, eight generations and 64 transports. Network timeout values limit individual blocking operations. Python checks elapsed time at each transition. The Rust adapter additionally cancels request futures at the deadline. Neither adapter can guarantee cancellation on an independent model server.

## Reproduce the hardware comparison

The runner uses the existing v6 task generator, simulated files and check functions unchanged. All three policies use the same updated strong loop, including its read cache and path normalization. This makes the comparison about scheduling. Historical `_run_solo_loop` timing is not a control for this experiment.

1. Start one local llama.cpp server with the desired model, metrics and a known slot count. Configure its local benchmark key in the environment. The measured run used `selfforge-35b` on port 18081, one slot and the 35/65 Vulkan split.
2. Start a dedicated FastFlowLM instance with `flm.exe serve qwen3.5:2b --decision d3:nano --host 127.0.0.1 --port 53625 --pmode performance`. This run uses the Nano scanner without the optional Edge cascade.
3. Build `cargo build --release --locked --manifest-path crates/quad-soma-rs/Cargo.toml`. Launch three instances of that executable with the same options and different ports. Each has an independent in-memory cache. The example below uses PowerShell and stops only its own children.

```
$binary = (Resolve-Path crates/quad-soma-rs/target/release/quad-soma-rs.exe).Path
$processes = @()
$env:TOKIO_WORKER_THREADS = "4"
try {
    foreach ($port in 38120..38122) {
        $options = @("serve", "--port", $port, "--upstream", "http://127.0.0.1:18081/v1",
                     "--npu-url", "http://127.0.0.1:53625/v1/systemone",
                     "--hw-probe-url=", "--upstream-timeout-s", "180")
        $processes += Start-Process -FilePath $binary -ArgumentList $options -WindowStyle Hidden -PassThru
    }
    Start-Sleep -Seconds 2
    if ($processes.HasExited -contains $true) { throw "A proxy failed to start" }
    python scripts/bench_scheduler.py --proxy-binary $binary --repeats 2 --out scheduler-run.json
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed" }
    python scripts/verify_scheduler.py --check-sources scheduler-run.json
} finally {
    foreach ($p in $processes) {
        if (!$p.HasExited) { Stop-Process -Id $p.Id }
    }
}
```

The first proxy runs strong-only, the second fixed SpecAgent and the third adaptive. A warm-up validates a grounded read before measurement. The runner shuffles the 12 tasks with seed 1234 and rotates policy order each block. Each repeat runs single-client trials first, then pairs of different tasks staggered by 125 ms. Matched policies get the same order, groupings, temperature zero and 90-second trajectory limit. An in-progress file is unsealed. Only a completed matrix produces the final sealed report. The example runs two repeats, or 144 timed turns. The optional `--check-sources` flag compares LF-normalized hashes of the controller modules and runner against the current checkout. Omit it to verify a historical report on a newer revision.

**Read the results.** Wall time adds each policy's block durations including the stagger and client overhead. Per-task latency starts when the trajectory begins. P50 is the median. P95 is nearest rank, which equals the maximum at 12 observations and the second slowest at 24. The strict comparison uses unrounded recorded seconds. Correct tasks per minute uses the block wall time. Global llama.cpp counters can include other users of that backend. Verification checks each dedicated proxy's turn count separately. A seal authenticates no publisher and cannot prove causation.

Before enabling a policy by default, check for new failures on paired tasks and compare p95 and correct completions per minute at the same offered load. Test more repetitions, independent held-out workloads, cold caches and sustained queue depths. One run with two clients and a single slot cannot validate the deeper queue thresholds.
