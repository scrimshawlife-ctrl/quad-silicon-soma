# Quad-Silicon Soma · Control plane audit

> This page records the initial audit at `ca57329`. The [scheduler and budget guide](SCHEDULER.md) describes the subsequent implementation. See the [hardware results](SCHEDULER_RESULTS.md) for the follow-up run on Windows.

**Review base** [b550779 on main](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/tree/b550779d64c37c2d1525a5c9e0202e04d94a257d) · **Local branch** `refactor/turn-lifecycle` · **Decision** Ready for offline review. Keep live routing unchanged until hardware trials.

## What to do first

Keep the strong model as the low-latency default on an idle workstation. Test NPU drafting as an optional way to conserve strong-model capacity under load. In both stored v6 comparisons drafting won on elapsed time for only **2 of 12 tasks**, with exactly the same wrong answer on the same task. Buying fewer requests currently costs time.

The most consequential architectural problem was the absence of a clear point of commitment. A single Rust function could select a route, launch work, consume bytes, decide whether to retry, verify a candidate and write to the client. This branch separates those decisions. The next engineering milestone should be a **single deadline and work budget per turn** across transport, fallback and verification. That makes the cost of a routing decision measurable and enforceable.

This review covers the Rust and Python proxies, SpecAgent, ROLM, the Windows bridge, native worker lifecycle, telemetry, receipts and offline evaluation. Findings distinguish local tests, historical measurements and untested proposals. No live models or hardware services were used.

## Where complexity accumulated

The base has 16 non-merge commits. `server.rs` and `main.rs` each changed in 10, and `npu.rs` in 9. All three changed together 9 times, including initial imports. This small history suggested where to inspect. The concrete evidence was a mixture of independent reasons to edit each file.

| Scope | Base → branch, physical lines | Responsibility after the split |
|---|---:|---|
| Rust `main.rs` | 1,851 → 324 | Configuration and startup. Bench and test fixtures moved to their own modules. |
| Rust `server.rs` | 1,264 → 317 | Listener, connection and endpoint dispatch. The chat coordinator is 29 lines, down from 821 in `handle_chat`. |
| Rust `npu.rs` | 1,284 → 782 | Device clients, scan policy and cache. Constraint rules and counter storage now live outside the client. |
| Python `cli.py` | 386 → 240 | HTTP adapter. `do_POST` went from 171 to 27 lines and calls the testable `turn.run_chat_turn`. |
| Python `npu_subconscious.py` | 835 → 627 | Device integration. Deterministic checks and telemetry can be used without constructing the client. |
| Python `specagent.py` | 399 → 459 | Explicit results, draft, handoff and strong phases. The public orchestrator went from 220 to 19 lines. |

Physical lines include comments and in-tree tests. Rust `src` grew from 6,886 to 7,519 lines and Python `src/quad_soma` from 3,289 to 3,489. The benefit is that a transport or model change can be tested at a smaller boundary. Remaining long functions include `handle_conn` (223 lines), `scan_tool_outputs` (213), `route_messages_hybrid` (149) and `_run_draft` (118).

### Dependency boundaries

- **Rust HTTP** owns one buffered reader for the connection. `server/chat/request.rs` chooses the route, prepares message views and adapts the NPU to `SemanticRanker`. `rolm.rs` has no NPU import. Cache identity now includes chunk layout and the semantic ranker namespace.
- **Rust turn** owns the model work. `dispatch.rs` coordinates the scan and decode, `upstream.rs` owns the backend protocol, `events.rs` inspects event boundaries, `recovery.rs` owns candidate transitions and `response.rs` consumes a single terminal reply. Paths here are relative to `crates/quad-soma-rs/src/server/chat/`.
- **Python reference path** keeps `cli.py` as an adapter. `turn.py` accepts a completion function. `tool_schema.py` provides a common schema reader for the scanner and validator, including untagged nested functions. Both languages consume the same 12 constraint fixtures in `tests/fixtures/constraints.json`. Python remains JSON-only.
- **Trajectory** owns read-only drafting and the strong handoff in `src/quad_soma/specagent.py`. The caller provides the tool executor. The read-only allowlist and executor must agree about effects. Rust sees observations and telemetry, without needing a Python runtime.
- **Native and offline paths** remain optional. The C dense router is exercised by `rolm_router_bench.c`. The Rust request path does not call `ns_rolm_route_int8`. Keep kernel timings separate from end-to-end routing measurements.

## State machines

The first seven rows describe turn execution. Later rows identify longer-lived resources and offline decisions. “Explicit” means this branch has named choices, phases or terminal values. “Implicit” means state is still distributed across control flow or mutable fields.

| Machine and owner | Events and transitions | Invariant or unresolved exit |
|---|---|---|
| 01 · Connection · `server.rs` | Accept → read request → dispatch → write → read next or close | One reader survives keep-alive. A failed committed stream closes without a second HTTP response. |
| 02 · Route · `request.rs` · explicit | Prepare → direct SSE, speculative SSE or buffered. Scan is Skip, Before or Parallel. | Plain unconstrained streaming without tools or history goes direct. With tool history, only parallel scan and no constraints allow speculation. All other cases use JSON generation. |
| 03 · Join · `dispatch.rs` · explicit | Start scan and work → first result → await other or drop work → continue or redirect | A blocked target can stop the local socket. Actual cancellation on the model server is unmeasured. Buffered work and streams have distinct redirects. |
| 04 · Event stream · `events.rs` · explicit | Hold bytes → parse complete events → release text at `[DONE]` or request JSON fallback | Tool-capable speculation can hold 1 MiB of raw SSE. An observed tool delta, overflow, parse failure or premature EOF triggers a fresh buffered generation using the existing verdict. |
| 05 · Candidate · `recovery.rs` · explicit | Assess → accept text or calls, request plaintext, repair schema, recover XML, request missing write → reassess replacement | Schema, XML and missing-write attempts each have a one-use flag. A second invalid schema fails. No tool executes inside the proxy. Missing-write recovery can still end as text. |
| 06 · Verification · `recovery/` | Constrained text → score → correct within budget → keep best. Audited write → inspect one target → check marked content → patch or reject | Text can retain violations. Ambiguous targets or missing or invalid audit content now yield 502 when audit is required. Format checks do not prove arithmetic. |
| 07 · Reply · `response.rs` · explicit | Bad request, live stream, held text or buffered candidate → one writer → finished or closed | Buffered SSE carries indexed tool calls, finish reason and terminal event. Buffered policies target the first choice. Multi-choice parity remains open. |
| 08 · SpecAgent · `specagent.py` · explicit | Draft → no call, duplicate, mutation barrier, draft error or budget → handoff → strong loop → complete or exhausted | Draft budget counts model rounds. A round can propose several calls. Empty completion and exhaustion differ. Strong exceptions still propagate. A mutation invalidates earlier read results. |
| 09 · ROLM · `rolm.rs` | Index lookup → lexical shortlist → optional semantic rerank or lexical fallback → pack | Separate routed turns and messages. Test changes to layout and ranker independently. Track retained evidence in addition to compression. |
| 10 · Scan cache · `npu.rs` · implicit | Window → hit or device call → cache or error → combine verdicts | A successful partial scan is different from a complete scan. Cache persistence and availability still share a module with model policy. |
| 11 · Bridge · `win_fast_bridge.py` · implicit | Start worker → register request → receive headers and chunks → done, error, timeout or worker loss | Pending ownership on timeout and worker replacement needs an explicit generation and cleanup contract. |
| 12 · Hardware sampling · both proxies | Server start → poll → update snapshot → repeat → stop | Rust polling is scoped to the listener through `JoinSet`. Python signals and joins its polling thread. Running Python scan work can outlive a cancelled future. |
| 13 · Native pool · `neuralsplice_avx512.c` | Idle → launch → ready → dispatch generation → join barrier → shutdown. Partial launch → join created workers → single thread | Acknowledgments must equal actual workers. Concurrent independent dispatches still share global state. Serialize callers pending an explicit pool handle. |
| 14 · Offline evolution · `scripts/rsi_*` | Propose → evaluate → select → record → extract examples → stage for review | Make eligibility for training and promotion explicit. A passing training example gives no evidence of held-out generalization. |

## Changes that affect callers

| Base behavior or risk | Branch behavior | How to verify |
|---|---|---|
| Replacing a buffered reader between requests could discard the next pipelined request. Multiple paths wrote to the same client. | Preserve the reader. Resolve a `Reply` once. Malformed chat JSON returns 400. After response commitment, a transport error closes the stream. | Rust `tests/lifecycle.rs` sends two pipelined requests, breaks an active stream and checks early delivery on a plain stream. |
| Speculative bytes could be released before a later tool delta. Buffered streaming could lose tool calls. | Wait for the scan. If tools are possible, inspect through the terminal event. Otherwise relay incrementally. Buffered streaming preserves tool IDs, arguments and indices for the chosen candidate. | Fragmented and late calls, multiline data, split UTF-8, incomplete streams, held byte cap and one-scan fallback. |
| A repair could return an invalid replacement or reuse an unverified write. Python discarded issues on part of the schema path. | Recheck replacements, cap schema repair at one and report persistent invalidity as 502. The Rust pre-write audit rejects ambiguous repairs. | Loopback backend returns bad replacements and missing verification markers. Python `tests/test_turn.py` supplies scripted completions. |
| Reusing a failed or pre-mutation read could mislead the strong loop. Accepted drafts were reported as saved requests. | Invalidate on mutation, skip caching recognized missing-file results and distinguish acceptance, requests and exhaustion. Informative `list_dir` errors can still appear in the handoff. | `tests/test_trajectory.py` and `tests/test_comparison.py`. An accepted step means it was included in the handoff. |
| Changing chunk boundaries or semantic ranker could reuse stale routing results. | Index by layout and include ranker identity in the semantic cache. Separate turn and message counts. | Rust fake rankers and layout tests need no model. |
| A receipt parity test returned successfully when the Rust executable was absent in the Python CI job. | The Rust CI job builds the binary and supplies `QUAD_SOMA_RS`. An explicit invalid path fails. Local Python runs without a binary skip visibly. | Both writers round-trip and both readers verify the 12 sealed reports. |
| The native pool waited for threads even when creation failed. | Join only started workers, fall back to the caller and permit later reinitialization. | On Linux the old library timed out under injected first-start failure. `test_pool.c` tests three failure positions, FP32 results, recovery and repeated shutdown. |

**Cost of the streaming decision.** A speculative tool-enabled response can lose its time-to-first-token benefit even when the final answer is plain text. A fallback can pay for a second generation and can change the answer. The 1 MiB cap applies to held raw events per inspected stream, excluding parser scratch space, other requests and backend buffers. Plain, unconstrained streaming without tools or tool history stays incremental. The local checks do not quantify this cost on the workstation.

**Metrics migration.** Plot `quad_specagent_strong_gpu_calls_total` for observed strong requests and `quad_specagent_accepted_steps_total` for handoffs. Old producers can still supply `gpu_calls_saved`. Treat the legacy series as a separate population and annotate the deployment boundary for the routed-turn counter. Set up paired evaluations for savings. An endpoint request can trigger additional model work inside the proxy.

## Paired v6 evidence

`scripts/compare_specagent.py` checks each report seal, suite, mode, version, unique task IDs, matching categories and aggregate counts before comparing individual tasks. Each row below is one recorded suite pair. Arrows run from strong-only to draft-assisted.

| Pair | Passed | Elapsed | Strong requests | Strong completion tokens | Faster with draft |
|---|---:|---:|---:|---:|---:|
| Main · [strong](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/b550779d64c37c2d1525a5c9e0202e04d94a257d/reports/v6-specagent-strong-gpu.json) / [draft](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/b550779d64c37c2d1525a5c9e0202e04d94a257d/reports/v6-specagent-quad.json) | 11 → 11 of 12 | 56.78 → 117.40 s | 34 → 21 | 1,682 → 1,011 | 2 of 12 |
| Phase-Attn · [strong](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/b550779d64c37c2d1525a5c9e0202e04d94a257d/reports/v6-strong-phaseattn.json) / [draft](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/b550779d64c37c2d1525a5c9e0202e04d94a257d/reports/v6-specagent-phaseattn.json) | 11 → 11 of 12 | 94.32 → 183.12 s | 34 → 18 | 1,798 → 942 | 2 of 12 |

- **Accounting error.** The [legacy telemetry](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/b550779d64c37c2d1525a5c9e0202e04d94a257d/reports/v6-specagent-telemetry.json) credits 33 saved calls for 33 accepted reads. The paired main reports show 13 fewer requests, a 38.2% reduction. The sidecar saved 16. Added elapsed time per net request avoided was 4.66 s and 5.55 s respectively. Neither ratio establishes a queue-time threshold.
- **Largest regression.** On `sa_drift_45k_dual_section` the main pair went from 4.446 to 27.088 s and from two to five strong requests. This one task accounts for 22.642 of the 60.62 added seconds, or 37.4%. The sidecar went from 5.192 to 32.441 s and two to three requests. Instrument repeated reads, routing, queue delay and strong retries separately before changing the NPU model.
- **Common miss.** All four runs produced `bolt:30` on `sa_hop_inventory_delta`. The [original fixture](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/b550779d64c37c2d1525a5c9e0202e04d94a257d/scripts/eval_selfforge_v6_specagent.py#L254-L268) gives Q3 minus Q1 gains of 30 for bolt, 72 for valve, 13 for gasket and 49 for relay. A deterministic keyed join would select `valve:72`. Test a generic ranking operation on fresh tables with shuffled rows, missing keys, ties and negative gains. Keep the pinned evaluator intact.
- **Limits.** These observations come from historical runs, one observation per task and mode. The seals check artifact consistency. They cannot demonstrate identical runtime conditions, latency percentiles, energy use or a performance change caused by this branch.

## Engineering sequence

### 1 · Before migrating traffic

**One budget across the turn.** `http.rs` can retry a stale pooled socket while `server/chat/upstream.rs` can try a completion up to three times. Repairs and SSE fallback add work. Pass a monotonic deadline and separate transport and generation counters into every attempt. Allow transparent replay only when delivery is known or the backend guarantees safe replay. Test a connection loss before send, after headers and during a generation. Require one terminal outcome, a known attempt count and no work admitted after expiry.

**Expose what was actually checked.** Rust scans the routed view before spotlighting. Four 2,200-character windows at stride 1,900 cover at most 7,900 contiguous characters per long routed item. Python uses the original messages with a 2,400-character prefix per item. Expose input, retained and examined lengths plus `complete`, `partial`, `unavailable` and `disabled` outcomes. Decide which actions require full coverage, then test both adapters against one expected-results matrix. Keep raw user content out of labels.

**Own the Windows bridge lifecycle.** In `win_fast_bridge.py`, `request` registers a pending object before worker readiness. The reader reconciles the current process, and handler timeout or disconnect lacks a matching unregister operation. Split the embedded worker protocol from the relay. Give requests a worker generation, byte limit, deadline and idempotent finish. Exercise a worker restart, a silent peer and a disconnected consumer. Require zero orphaned pending entries and no cross-generation deliveries.

### 2 · Establish the performance frontier

**Try a scheduler in shadow mode.** Start with direct strong execution for interactive requests. Replay matched tasks under idle, one waiting request and sustained backlog. Randomize run order across draft budgets of 0, 1, 3 and 5 rounds. Separate cold and warm caches. Log model and backend revisions, queue delay, draft wall time, strong requests, actual decode work, first event, end-to-end p50/p95 and per-task outcomes. Include unseen tasks and repeated measurements. Track queued and active requests from the actual server build when available.

Compare each policy at the same offered load. Reject a latency policy that introduces new task failures or raises p95. Evaluate a capacity policy on completed correct tasks per minute under a stated latency ceiling. Keep a direct fallback. Never route using benchmark IDs. Do not enable automatic selection until the holdout supports it.

**Bound cache lifetime.** Rust `npu.rs` reads the entire persisted cache, appends synchronously and clears all in-memory entries at a 512-entry insertion boundary. Move persistence behind a bounded store with a versioned namespace for model and calibration, incremental eviction and compaction. Measure warm hit rate, startup time, bytes on disk and p95 through at least two capacity cycles. Separately measure ROLM evidence recall at fixed context budgets before trying the native dense router.

### 3 · Reduce long-term drift

**Publish a capability snapshot.** Keep the Rust streaming path and Python JSON path explicit. Emit the active model, policy revision, effective feature switches, scan limits and adapter capabilities at startup. Remove or implement the unused Rust `async_verifier_audit` switch. Extend shared fixtures to malformed input, recovery, tool shapes, message ordering and multiple choices. Reject unsupported modes explicitly or test every returned choice.

**Separate learning from evaluation.** `scripts/rsi_galaxy_evolve.py` uses fixed generation definitions and a selection rule narrower than the reported suites. The [internalization summary](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/blob/b550779d64c37c2d1525a5c9e0202e04d94a257d/reports/rsi-internalize-summary.json) records 289 SFT examples and zero preference pairs. Record data provenance and task-family splits. Freeze a held-out set before generating examples. Require an independent replay across latency, correctness and capacity before promotion. Keep automatic training and deployment outside the serving loop.

## Research behind the design

The recommendations below are engineering judgments applied to this repository. The linked primary sources describe the relevant behavior and constraints.

- **Connection ownership.** Dropping a buffered reader discards its unread bytes, and pipelined responses must preserve request order. Keep one reader per connection. [Tokio BufReader](https://docs.rs/tokio/latest/tokio/io/struct.BufReader.html) · [HTTP/1.1 § 9.3.2](https://www.rfc-editor.org/rfc/rfc9112.html#section-9.3.2)
- **Structured lifetime.** Dropping a task handle detaches its task. A selected operation that is cancelled and then recreated can lose progress. Retain the same pinned future when it must resume, and dispose of abandoned sockets. [Tokio JoinHandle](https://docs.rs/tokio/latest/tokio/task/struct.JoinHandle.html) · [Tokio cancellation safety](https://docs.rs/tokio/latest/tokio/macro.select.html#cancellation-safety)
- **Stream commitment.** Blank lines delimit events and repeated data fields form a single message. Tool arguments can arrive as indexed fragments. Test event boundaries independently of HTTP chunks. [WHATWG event streams](https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation) · [OpenAI streaming function calls](https://developers.openai.com/api/docs/guides/function-calling#streaming)
- **Retry semantics.** Automatic retries of operations with uncertain effects require evidence about replayability. Classify the stage of failure before repeating an upstream POST. [HTTP Semantics § 9.2.2](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2.2)
- **State and shutdown.** Explicit final states and parallel regions make completion conditions reviewable. Cooperative stop signals give polling threads an exit path. [W3C SCXML](https://www.w3.org/TR/scxml/) · [Python thread objects](https://docs.python.org/3/library/threading.html#thread-objects)
- **Measurement.** Keep each metric tied to one quantity. The upstream llama.cpp server documents active and deferred requests and decode counters. Confirm availability and definitions on each installed build. [Prometheus metric naming](https://prometheus.io/docs/practices/naming/) · [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Reproduce and review

Use Python 3.11 or newer with pytest, a Rust toolchain and Linux GCC for the native test. Run from the checkout root. The comparison commands read stored files and need no model service.

```
cargo test --locked --manifest-path crates/quad-soma-rs/Cargo.toml
cargo build --locked --manifest-path crates/quad-soma-rs/Cargo.toml
export QUAD_SOMA_RS="$PWD/crates/quad-soma-rs/target/debug/quad-soma-rs"
python3 -m pytest -q -rs
export PYTHONPATH=src
python3 scripts/compare_specagent.py reports/v6-specagent-strong-gpu.json reports/v6-specagent-quad.json
python3 scripts/compare_specagent.py reports/v6-strong-phaseattn.json reports/v6-specagent-phaseattn.json
bash native/neuralsplice_avx512/build.sh
(
  cd native/neuralsplice_avx512
  gcc -O2 -march=x86-64 -std=c11 -pthread neuralsplice_avx512.c test_pool.c -Wl,--wrap=pthread_create -o /tmp/soma-test-pool
  timeout 10s /tmp/soma-test-pool
)
```

**Local evidence.** Ubuntu under WSL passed 45 Rust tests and 39 Python tests, including both cross-language checks. Two of those Python tests require the Rust executable. The base passed 31 Rust and 20 Python tests with the executable available. The C fallback test uses a Linux linker wrapper. Native and portable C builds compiled locally. The evaluation scripts, dependency manifests and historical reports are unchanged.

**Review order.** Start with `tests/lifecycle.rs`, `tests/test_trajectory.py`, `tests/test_turn.py` and `native/neuralsplice_avx512/test_pool.c`. Then review coordinator decisions, wire changes, metric names and staged rollout criteria. Keep a previous binary and configuration available as a unit. Validate startup and shutdown on Windows, then run paired model tests with the same prompts, cache state, concurrency and backend build before any rollout.

**Open verification.** No native Windows Rust, Win32 worker, live FastFlowLM, GPU/NPU, real client compatibility, sustained load, remote CI or deployment run is claimed. Local mock backends exercise protocol ordering and failure behavior. A receipt seal describes a stored result, and does not qualify a new build.
