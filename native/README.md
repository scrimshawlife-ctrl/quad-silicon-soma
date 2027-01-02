# Native Accelerators (`v2.1.0`)

Drop-in CUDA C++17, C11 AVX-512 VNNI, C11 Win32/NVML, and Rust accelerators powering the hot paths of Quad-Silicon Soma.

## 1. Blackwell `sm_120` CUDA Graph Dense ROLM & Zero-Python `Reflex-S1` (`dense_rolm_cuda/`)
- Standalone Apache-2.0 CUDA C++17 `BAAI/bge-small-en-v1.5` engine (`cuBLAS` FP16 Tensor Core / FP32 accumulation + online FlashAttention-2 `[PAD]`-masked MHSA + 5 pre-captured `cudaGraphExec_t` buckets: `Q1 [1,128]`, `B4 [4,128]`, `B8 [8,128]`, `B16 [16,128]`, `B64 [64,128]`).
- **`dense_rolm_server.cu` + `safetensors_bge.hpp`:** Zero-Python `1.2 MB` POSIX `TCP_NODELAY` + HTTP/1.1 keep-alive server with native `.safetensors` loading and `~8 µs` C++ WordPiece tokenizer serving `POST /reflex`, `POST /rank`, `GET /instances`, `GET /health`, and `GET /metrics` on `:18085` (**`2.26 ms` cold / `0.43 ms` cached** `Reflex-S1`, **`2.78 ms`** warm `/rank`).
- **`dense_rolm_bench.cu`:** Standalone bucket + numerical parity benchmark (`nvcc` vs `ftlc-cuda`, `cos = 0.9999999336`).
- **`dense_rolm_cuda.cu`:** Shared library (`libdense_rolm_cuda.so`) for the Python `ctypes` fallback (`src/quad_soma/dense_rolm_server.py`).
- Build with `bash native/dense_rolm_cuda/build.sh` (auto-selects `ftlc-cuda 0.6.2` for `0.172 s` static server builds — `49.9×` faster than `nvcc` — or falls back cleanly to `nvcc`).

## 2. Zen 5 AVX-512 VNNI NeuralSplice & Dense ROLM Router (`neuralsplice_avx512/`)
- Hand-tuned C11 `8x32` register-blocked GEMM+ReLU microkernels:
  - **INT8 VNNI (`vpdpbusd`, `16T`):** `20.40 us` p50 (`cos = 0.999950`, `16.0×` faster than Apple M1/M2 ANE `326.50 us`).
  - **FP32 (`_mm512_fmadd_ps`, `16T`):** `39.40 us` p50 (`cos = 1.0`).
  - **BF16 (`_mm512_dpbf16_ps`, `16T`):** `41.10 us` p50.
- **`ns_rolm_route_int8` (`rolm_router_bench.c`):** Pure-C AVX-512 VNNI `vpdpbusd` dense chunk router (`1.10–7.70 us` for `256`–`2,048` chunks at `Recall@4 = 1.0000`).
- Zero-OpenMP persistent spin-barrier worker pool with startup failure & recovery tests (`test_pool.c`).
- Builds on Linux (`./build.sh` -> `libneuralsplice_avx512.so`, portable `x86-64` fallback on CI) and Windows (`build.ps1` -> `neuralsplice_avx512.dll` via `clang.exe`). Auto-loaded by `neuralsplice_plugin/xdna2_conductor.py`.

## 3. In-Process Windows 4-Silicon Telemetry Daemon (`quad_hw_probe_c/`)
- Single-file C11 daemon using `LoadLibraryA("nvml.dll")` + Win32 PDH (`pdh.dll`) + WinSock2 (`ws2_32.dll`).
- Zero PowerShell, zero CIM, zero `nvidia-smi.exe` subprocess spawns (`poll_ms = 1.17–1.90 ms`, HTTP `p50 = 1.21 ms`); degrades cleanly to AMD-only mode if `nvml.dll` is absent.
- Build on Windows with `powershell -ExecutionPolicy Bypass -File build.ps1` -> `quad_hw_probe.exe`.
- Serves `GET http://127.0.0.1:52626/hw` (`--port <N>`, `--interval-ms <MS>`).

## 4. Native Rust Control Plane (`../crates/quad-soma-rs/`)
- Standalone `v2.1.0` `tokio` binary (`cargo build --release --locked`, `59/59` tests, `74,276 req/s` `/health`, **`0.0%` ASR vs `55.0%` Bare** on InjecAgent + OWASP MCP03 + ClawTrojan, `5/5` zero-keyword semantic MCP blocks) implementing:
  - **Lexical + BLAKE3-cached Reflex-S1 semantic MCP tool-schema sanitizer (`sanitize_tool_schemas` + `sanitize_tool_schemas_semantic`)** stripping hidden `<IMPORTANT>`/`<SYSTEM>`/HTML blocks, zero-keyword paraphrased directives, and covert exfiltration parameters before forwarding `tools[]`, plus **ClawTrojan persistence write defense (`filter_persistence_writes`)**.
  - OpenAI `/v1/chat/completions` proxy with incremental plain SSE and guarded speculative tool-stream inspection.
  - **Stage-0 Blackwell `Reflex-S1` pre-filter (`--reflex-prefilter-url`)** fast-allowing `70.2%` of clean Phase B windows in `1.0–1.5 ms`, with fail-closed `Reflex-S1` alarm bypass (`skip d3:edge → d3:nano`).
  - **Surgical line-level taint stripping (`--reflex-strip-taints`)**, multi-injection capability confinement, and CaMeL-lite privileged/egress tool guard.
  - **Hybrid ROLM v2/v4** (Blackwell `:18085/rank` + XDNA2 fallback + Phase-Attn local sliding Z-score salience).
  - Persistent **BLAKE3** immune cache, RSI-Galaxy 5-module gate, deterministic constraint grammar/repair, embedded `/quad` HUD (with live per-instance System 1 table), Prometheus `/metrics`, and cross-language canonical **SHA-256 receipt sealing & verification** (`seal-receipt` / `verify-receipt`).
