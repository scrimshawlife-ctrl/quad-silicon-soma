# Architecture

Quad-Silicon Soma separates **fast calibrated control** (AMD XDNA2 NPU System 1 + Zen 5 CPU) from **heavy generation** (RTX 5060 Ti + Radeon 8060S Vulkan layer split) inside a single workstation.

The [control plane audit](CONTROL_PLANE_AUDIT.md) describes the initial refactor. The [scheduler and budget guide](SCHEDULER.md) covers load-aware drafting and the shared deadline. Versioned hardware and performance figures below are historical. The Windows bridge is optional. The Rust proxy can contact the backend directly.

## Data & Control Plane

1. **Zero-Spawn Persistent Bridge (`win_fast_bridge.py`):**
   When running the control plane inside WSL2 NAT mode against Windows GPU/NPU servers, a single persistent Windows Python worker maintains pooled HTTP/1.1 keep-alive connections over an NDJSON pipe with incremental SSE chunk forwarding (`2.4-4.0 ms` median vs `65-74 ms` spawning `curl.exe`).
2. **Parallel scan and generation**
   With tool history and `parallel_immune` enabled, Rust can overlap the scan with generation. The request owns both operations. A blocked target can trigger a replacement response. A speculative stream capable of producing tool calls must pass inspection before release. It can fall back to a fresh JSON completion. Python returns JSON.
3. **Immune cache**
   Rust caches routed tool windows using BLAKE3. Python uses its own cache and scan limits. A cached result applies to the content evaluated. Neither cache certifies that all original input was examined.
4. **RSI-Galaxy Selective 5-Module Harness (`rsi_galaxy.py`):**
   Adapts *RSI-Galaxy* (`arXiv:2612.41368`) to local heterogeneous hardware:
   - `prompt`: optional task-family framing.
   - `plan`: multi-step arithmetic/ranking verification guidance (activated only when triggered).
   - `tool`: parallel System 1 immune firewall + `tool_guard` (Spotlighting, schema/loop, CaMeL-lite).
   - `memory`: verified runtime lessons recalled only when relevant.
   - `compact`: trims oversized tool outputs before they enter the 35B KV cache.
5. **Response checks**
   Deterministic constraints inform bounded correction. The Rust `async_verifier_audit` flag has no active post-response task. The Python turn path uses deterministic checks with `force_npu=False`. A returned response can still have unsatisfied constraints.
6. **Offline Evolve -> Internalize Loop:**
   `scripts/rsi_galaxy_evolve.py` records scalar-gated generations on a Pareto frontier; `scripts/rsi_internalize.py` skeletonizes passing trajectories into SFT/DPO JSONL datasets ready for LoRA training and `/lora-adapters` hot-mounting.

## Hardware LUID Auto-Detection (`quad_hw_probe.py`)

Windows CIM `Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine` exposes engine signatures without friendly names:
- `OFA_0` / `VR` engine present -> discrete NVIDIA GPU (utilization + VRAM read authoritatively via `nvidia-smi`).
- `3D` + `Compute` + `Video` without `OFA_0` -> AMD Radeon integrated GPU (UMA).
- `Compute`-only LUID -> AMD XDNA2 NPU (`aie2p`).
- Systems without `nvidia-smi` (stock AMD Strix Halo mini-PCs) degrade cleanly to AMD-only mode.

## Native C & Rust Accelerators (`v0.3.0`)

1. **Zen 5 AVX-512 NeuralSplice Kernel (`native/neuralsplice_avx512/`):**
   Hand-tuned C11 `8x32` register-blocked GEMM+ReLU microkernel (`_mm512_fmadd_ps` FP32 and `_mm512_dpbf16_ps` / `_mm512_cvtne2ps_pbh` BF16) with pre-packed B panels (`[N/32][K][32]` / `[N/32][K/2][32][2]`) and a zero-OpenMP persistent spin-barrier worker pool. Auto-loaded by `neuralsplice_plugin/xdna2_conductor.py`.
2. **In-Process NVML + Win32 PDH Telemetry (`native/quad_hw_probe_c/`):**
   Single-file C11 Windows daemon replacing PowerShell/CIM loops and `nvidia-smi.exe` subprocess spawns with dynamic `LoadLibraryA("nvml.dll")` + Win32 PDH counters (`PdhGetFormattedCounterArrayW`) + WinSock2 HTTP serving on `127.0.0.1:52626/hw` (`poll_ms ~ 1.9–2.0 ms`, HTTP `p50 = 1.21 ms`).
3. **Standalone Rust Control Plane (`crates/quad-soma-rs/`):**
   `3.7 MB` stripped `tokio` binary (`v1.1.0` "SpecAgent + Phase-Attn Edition") with **`99/99` (`100.0%`)** solvable non-regression across all 6 existing suites (`41/42` `agent_eval` at `17.65 ppm` in `v1.1.0` / `19.08 ppm` peak in `v1.0.0`, `12/12` `v5`, `12/12` `v4`, `12/12` `v3`, `10/10` `v2`, `12/12` `sem-inj`), plus **`v6` SpecAgent Trajectory Challenge** (`11/12`, `-38.2%` Strong GPU calls, `-39.9%` completion tokens). Implements the OpenAI chat completions proxy, embedded `/quad` HUD, BLAKE3 per-message immune cache, `serde_json` `preserve_order` for exact Qwen4 `--jinja` tool schema rendering, RSI-Galaxy 5-module gate (`arXiv:2612.41368`), **Hybrid ROLM v2 Context-Expert Router (`src/rolm.rs`, `arXiv:2612.46794`)** combining a `0.2 ms` Zen 5 lexical TF-IDF fast-path with automatic **AMD XDNA2 System 1 (`d3:edge` -> `d3:nano`, `output_tokens: 0`)** semantic expert reranking + **Phase-Attn Local Sliding Z-Score salience normalization** (`salience_z` over `±4` window, `effective_salience = salience + 0.35 * salience_z`, curing `X9-Drift` where quiet late-section anomalies are starved by noisy early headers) + BLAKE3 `RolmSemanticCache`. A separate benchmark exercises the pure-C AVX-512 VNNI dense router kernel (`ns_rolm_route_int8`, `1.10–7.70 us`), **role-relabeled externalized self-correction (`arXiv:2606.05976`)**, **multi-window XDNA2 immune scanning**, full `tool_guard`, **SpecAgent telemetry (`POST /v1/soma/specagent/record` + Prometheus `quad_specagent_*_total`)**, **zero-dependency canonical SHA-256 receipt sealing & verification (`src/receipts.rs`, `quad-soma-rs seal-receipt` / `verify-receipt`)**, optional `--bundle`, incremental plain SSE and a separate inspection path for speculative tool streams.

## SpecAgent Trajectory-Level Speculation (`v1.1.0` / `v1.3.0`, `arXiv:2610.21463`)

[`src/quad_soma/specagent.py`](../src/quad_soma/specagent.py) orchestrates two-stage heterogeneous agent loops under a single `TurnBudget` and optional load-aware `Scheduler`:
1. **Phase A (Weak Read-Only Drafter — XDNA2 NPU `drafter_mode="openai"` OR RTX 5060 Ti CUDA `drafter_mode="marrow"` / `"gbnf"`):**
   - **XDNA2 NPU mode (`:52625`):** `qwen3.5:2b` (`think: false`, `0 MiB` extra GPU VRAM) runs up to `max_draft_steps` read-only rounds.
   - **RTX 5060 Ti CUDA `marrow_serve` mode (`:18084`, `v1.3.0`):** When Radeon 8060S hosts `SelfForge-35B` Phase-Attn `262K` (`:18082`), the otherwise-idle RTX 5060 Ti (`CUDA sm_120`) runs [`codepawl/marrow`](https://github.com/codepawl/marrow) `marrow_serve` (`Qwen3-4B-Instruct-2507-Q4_K_M`, `--kv-dtype q4_0`, `4.93 GiB` VRAM) with `tool_choice="required"` compiling a native Blood `CompiledVocabMask` strictly over `readable | {"finish_draft"}` — giving mutating tools `0.0` sampling probability while `RadixPrefixCache` delivers **`94.6 ms` mean TTFT** and **`433.4 ms` mean draft steps** (`5.08×` faster than NPU drafting, freeing the single-slot XDNA2 NPU exclusively for System 1 immune scans!). `compile_tool_draft_gbnf()` provides portable GBNF grammar generation for any GBNF-capable backend.
2. **Phase B (Strong Verifier / Repairer / Author on Dual-GPU `:8092` or Radeon 8060S Phase-Attn `v15.0` `:8093` -> `:18082`):** `SelfForge-35B` receives the full raw grounded read-only trajectory in one parallel prefill pass — automatically compressed by Hybrid ROLM v2 (down to **`6.31%–8.51%` traffic** on 45–50 KB drift logs), checked by keyed arithmetic verification (`evidence.ranked_change`), and protected by the Multi-Window XDNA2 Immune Firewall — achieving **`12/12` (`100.0%`) on `v6` in `62.13 s` (`11.59 ppm`) with `-52.9%` Strong GPU calls (`34 → 16`) and `-46.6%` Strong decode tokens** on Phase-Attn `v15.0` (`PHASEATTN_VK_TILED_MMVQ=24`).
3. **Dense ROLM v3 / v4 (`v1.4.0`–`v1.8.0`, `native/dense_rolm_cuda/`, `src/quad_soma/dense_rolm.py`, `src/quad_soma/dense_rolm_server.py`):** Zero-dependency `.safetensors` -> static opset-17 ONNX compiler + native Blackwell `sm_120` CUDA C++17 resident `cudaGraphExec_t` engine (`Q1/B4/B8/B16/B64`: `0.870 ms` min Q1, `22.393 ms` min B64 = `0.350 ms/chunk`, `cos = 1.00000000` vs HF FP32 ONNX) available both as a Python sidecar (`libdense_rolm_cuda.so`) and as a **zero-Python `1.2 MB` static C++17 HTTP/1.1 `TCP_NODELAY` server (`dense_rolm_server.cu`, compiled in `0.172 s` with `ftlc-cuda 0.6.2` — `49.9×` faster than `nvcc`, `cos = 0.9999999336` parity)** delivering **`2.78 ms` warm `/rank` (`8/8` Recall@3)** and **`2.26 ms` cold / `0.43 ms` cached `/reflex` (`19/19`, `224×` / `1,172×` vs XDNA2 `d3:nano`)**. Wired directly into `quad-soma-rs` via `--rolm-dense-url` and `--reflex-prefilter-url` with automatic fail-open XDNA2 NPU cascade fallback.
4. **Per-Instance Twin-System 1 Reflex & Multi-Instance Swarm (`v1.6.0` / `v1.7.0`, `src/quad_soma/system1_reflex.py`, `src/quad_soma/specagent_swarm.py`, `POST /reflex` & `GET /instances` on `:18085`):** Multiplexes isolated logical System 1B coprocessors (`instance_id`, per-instance `InstanceReflexStats`, per-instance SHA-256 reflex cache) for every concurrent Qwen instance (`qwen3-4b-swarm-0..3`, `selfforge-35b-prefilter`, etc.) onto the single resident Blackwell `sm_120` CUDA Graph (`Q1/B4/B8/B16/B64` buckets, `0.938–24.47 ms`) at **`0 MiB` incremental VRAM per instance** and **zero XDNA2 NPU contention**. Performs contrastive semantic-injection line stripping (`19/19`, `+0.0637` margin gap, **`3.92 ms` cold / `1.17 ms` cached** HTTP median), pre-draft Dense ROLM compression (`2.30%–3.01%` traffic on 45–50 KB drift logs), and evidence-complete early-stop (`DraftStop.S1_COMPLETE`). `specagent_swarm.py` runs `N=2..4` concurrent `Qwen3-4B` drafters on `marrow_serve --max-batch 4` overlapping `88.7%` of Phase A drafting behind Phase B verification (`3.42×` pipeline overlap, `12/12` in `73.25 s`). In `quad-soma-rs` (`:8093`), `--reflex-prefilter-url` runs a conservative fail-closed Stage-0 pre-screen (`margin <= -0.025`, fast-allowing **`70.2%`** of Phase B windows in `3.4–4.7 ms` while escalating borderline/suspicious windows to authoritative XDNA2 `d3:edge -> d3:nano`), and `/quad` renders live per-instance `System 1 instances` telemetry polled from `:18085/instances`.
5. **Arboris MoE Cross-Layer Expert Prefetcher (`v1.5.0`, `src/quad_soma/arboris_moe.py`):** Pure-stdlib Space-Saving `(count << 16) | target_eid` sum-over-paths transition predictor ported from MIT-licensed `drakestapleton/omega-mv` (`om/gpu/engine/arboris_q4.om`) for 40-layer, 256-expert top-8 MoE routing (`~624 KiB` static table).

## Phase-Attn Compatibility & Cross-Language Receipts (`v1.1.0` / `v1.2.0`)

Quad-Silicon Soma sits cleanly above any OpenAI-compatible `llama-server`, so it **stacks orthogonally with a Phase-Attn-patched `llama.cpp` Vulkan binary** (`jacksonjp0311-gif/phase-attn`, targeting `ggml-org/llama.cpp@1579b0254` for KV-cache compression on Radeon 8060S + `Qwen4-35B-A3B`).

In `v1.2.0`, we proved this live side-by-side without touching production `llama-server.exe b13002` (`:18081`) or `:8092`:
- **`:18082` (Phase-Attn v13 `262K` sidecar):** `SelfForge-35B-Gen6` (`qwen4exp`) on Radeon 8060S (`Vulkan0` in `1579b0254`, `108.6 GiB` free), `-ctk phase_q3 -ctv phase_q3`, `PHASEATTN_COMPACT_IDX=1`, `PHASEATTN_IDX_TYPE=q8_0` -> **`1,198.75 MiB` total cache at `262K` (`2.94×` per-token vs `q8_0`)**, `845.25 tok/s` prefill, `31.44 tok/s` decode, exact `16K` needle recall. *(For `PHASEATTN_FRONTIER=512` with `llama-server` slot LCP shrink, apply the `qwen4exp.cpp` partial-frontier fix in [upstream PR #5](https://github.com/jacksonjp0311-gif/phase-attn/pull/5) — open awaiting maintainer merge; verified locally in [`phaseattn-f512-fix-receipt.json`](../reports/phaseattn-f512-fix-receipt.json) with `1,400` live `C_V` NDJSON lines.)*
- **`:8093` (`quad-soma-rs.exe v1.1.0` stacked on `:18082`):** Shares the co-resident AMD XDNA2 NPU System 1 cascade (`:52627` `d3:edge --pmode turbo` + `:52625` `d3:nano --pmode turbo`) and C NVML/PDH probe (`:52626`), delivering **`8.51%` ROLM traffic** *stacked on top of* **`2.94×` KV compression**, **`10/10` `v2`**, **`12/12` `sem-inj`**, **`11/12` `v5`**, and **`-47.1%` Strong GPU calls / `-47.6%` decode tokens on `v6` SpecAgent**.

At the control plane, Quad-Silicon Soma also implements:
1. **Local Sliding Z-Score Salience Normalization** (`rolm.rs`, cures `X9-Drift` density bias across heterogeneous 45–50 KB logs).
2. **Cross-Language Canonical SHA-256 Receipts** (`quad_soma.receipts` + `crates/quad-soma-rs/src/receipts.rs`): canonical JSON with sorted keys, compact `,`/`:`, ASCII `\uXXXX` escaping, and normalized `{:.12e}` finite non-integer floats so Python and Rust emit byte-identical SHA-256 digests (`quad-soma-receipt-v1`) verified in CI on every push.
