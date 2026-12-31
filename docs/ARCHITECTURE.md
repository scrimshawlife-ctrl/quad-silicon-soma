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
