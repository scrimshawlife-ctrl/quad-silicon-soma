# Native Accelerators (`v0.3.0`)

Drop-in C11 and Rust replacements for the hottest non-GPU paths in Quad-Silicon Soma.

## 1. Zen 5 AVX-512 NeuralSplice Tier-2 Kernel (`neuralsplice_avx512/`)
- Hand-tuned `8x32` register-blocked GEMM+ReLU microkernel (`_mm512_fmadd_ps` FP32 + `_mm512_dpbf16_ps` / `_mm512_cvtne2ps_pbh` BF16).
- Pre-packed `B` panels (`[N/32][K][32]` FP32, `[N/32][K/2][32][2]` BF16) + L1-cached packed `A` tile + zero-OpenMP persistent spin-barrier worker pool.
- Builds on Linux (`./build.sh` -> `libneuralsplice_avx512.so`, portable `x86-64` fallback when AVX-512 is absent) and Windows (`build.ps1` -> `neuralsplice_avx512.dll` via `clang.exe`).
- Auto-loaded by `neuralsplice_plugin/xdna2_conductor.py` (`backend="auto"` / `"avx512"` / `"avx512-bf16"`).

## 2. In-Process Windows 4-Silicon Telemetry Daemon (`quad_hw_probe_c/`)
- Single-file C11 daemon using `LoadLibraryA("nvml.dll")` + Win32 PDH (`pdh.dll`) + WinSock2 (`ws2_32.dll`).
- Zero PowerShell, zero CIM, zero `nvidia-smi.exe` subprocess spawns; degrades cleanly to AMD-only mode if `nvml.dll` is absent.
- Build on Windows with `powershell -ExecutionPolicy Bypass -File build.ps1` -> `quad_hw_probe.exe`.
- Serves the exact `/hw` JSON contract on `http://127.0.0.1:52626/hw` (`--port <N>`, `--interval-ms <MS>`).

## 3. Native Rust Control Plane (`../crates/quad-soma-rs/`)
- Single stripped `2.9 MB` binary (`cargo build --release`) implementing OpenAI chat completions proxy, zero-buffer SSE passthrough, BLAKE3 per-message immune cache, RSI-Galaxy 5-module gate, `tool_guard`, deterministic constraint repair, embedded `/quad` HUD, and **speculative parallel System 1 with immediate abort-on-hijack** (`tokio::select!`).
- Optional two-stage `--cascade-edge-url` fast-allow support (`d3:edge` -> `d3:nano`).
