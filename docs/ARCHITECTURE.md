# Architecture

Quad-Silicon Soma separates **fast calibrated control** (AMD XDNA2 NPU System 1 + Zen 5 CPU) from **heavy generation** (RTX 5060 Ti + Radeon 8060S Vulkan layer split) inside a single workstation.

## Data & Control Plane

1. **Zero-Spawn Persistent Bridge (`win_fast_bridge.py`):**
   When running the control plane inside WSL2 NAT mode against Windows GPU/NPU servers, a single persistent Windows Python worker maintains pooled HTTP/1.1 keep-alive connections over an NDJSON pipe with incremental SSE chunk forwarding (`2.4-4.0 ms` median vs `65-74 ms` spawning `curl.exe`).
2. **Speculative Parallel Dual-Silicon Execution (`parallel_immune`):**
   On turns containing untrusted `role == "tool"` outputs, Soma dispatches `POST /v1/systemone` (`d3:nano`, `output_tokens: 0`) to the XDNA2 NPU **concurrently** with the dual-GPU `SelfForge-35B` decode. Clean turns pay zero extra NPU latency; injected tool calls are intercepted before execution and redirected to a safe plaintext fallback.
3. **Per-Message SHA-256 Immune Cache:**
   Each tool output is hashed individually with `(user_prompt, tool_name, tools_sig, tool_content)`. Multi-step agent loops scan each new tool output at most once on the NPU.
4. **RSI-Galaxy Selective 5-Module Harness (`rsi_galaxy.py`):**
   Adapts *RSI-Galaxy* (`arXiv:2612.41368`) to local heterogeneous hardware:
   - `prompt`: optional task-family framing.
   - `plan`: multi-step arithmetic/ranking verification guidance (activated only when triggered).
   - `tool`: parallel System 1 immune firewall + `tool_guard` (Spotlighting, schema/loop, CaMeL-lite).
   - `memory`: verified runtime lessons recalled only when relevant.
   - `compact`: trims oversized tool outputs before they enter the 35B KV cache.
5. **Async Non-Blocking Post-Cortex Audit:**
   Deterministic constraint checks (`~0.1 ms`) gate retries immediately. Clean replies return at full speed while System 1 logs its calibrated `P(satisfies)` score asynchronously for the `/quad` HUD.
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
   `3.6 MB` stripped `tokio` binary with full Soma parity (`41/42` `agent_eval` at `17.50 ppm`, `12/12` `v4` ROLM, `12/12` `v3`, `10/10` hard v2, `12/12` sem-inj), implementing the OpenAI chat completions proxy, embedded `/quad` HUD, BLAKE3 per-message immune cache, `serde_json` `preserve_order` for exact Qwen4 `--jinja` tool schema rendering, RSI-Galaxy 5-module gate, **ROLM Context-Expert Router (`src/rolm.rs`, `arXiv:2612.46794`)** with line-aligned overlapping chunking, document IDF boilerplate suppression, BLAKE3 Read-Once cache, and query-conditioned Loop-Many dot-product routing (`11.57%` traffic ratio on 28–40 KB logs, code-file threshold protection), **multi-window XDNA2 immune scanning** (`split_scan_windows` 2200/1900/4 over post-ROLM content), full `tool_guard` CaMeL-lite + canonical JSON key-sorted loop detection + unsolicited scratch-script dead-end guard + stray answered-tool stripping + unfulfilled-write recovery, markdown table sort + alpha word-count `constraint_severity` checks, automatic GBNF grammar compiler, Prometheus `/metrics`, optional `--bundle` (`SOUL.md`/`TOOLS.md`), zero-buffer SSE passthrough, and **speculative `tokio::select!` abort-on-hijack**.
