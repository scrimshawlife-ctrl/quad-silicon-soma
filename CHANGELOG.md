# Changelog

## 0.3.1 — 2026-12-31
- **Closed all parity gaps in native Rust `quad-soma-rs` — now at full `41/42` (`100%` solvable) + `9/10` + `12/12` parity!**
  - Root-cause debugging win: enabled `serde_json` `preserve_order` (`indexmap`) so Qwen4 `--jinja` tool schema keys retain Python `dict` insertion order (default `BTreeMap` alphabetized `filters: {assignee, labels, state}` and dropped `"assignee": "dmitri"` on `h_tc_nested`).
  - Matched `tool_guard.py` verbatim: `write_file`/`edit_file` allowed, CaMeL-lite runs on all turns (blocks `send_email` on draft-only prompts), added `check_unfulfilled_write_claim`.
  - Matched Soma system prompt ordering (`caller_system` -> `soul_md` -> `tools_md` only when `has_tools`), stripped forbidden `reasoning`/`reasoning_effort`, added `502` retry, stripped `tools`/`tool_choice` on plaintext fallback, and accumulated `repair_history` with alpha word-count `constraint_severity`.
  - Hardened `src/quad_soma/win_fast_bridge.py` with 3-attempt fresh-socket backoff against `WinError 10053` after aborted GPU slots.
- Verified receipts on `quad-soma-rs` (`3.0 MB`, `9.40 MB` RSS): **`41/42` (`12.39 ppm`, `dev`/`heldout`/`ifeval`/`injection`/`json`/`code`/`tool_call` all `100%`)**, **`9/10` hard v2**, **`12/12` subtle semantic injection (`8/8` speculative GPU streams aborted in-flight)**, **`75.8 ms` median warm SSE TTFT**, `immune_ms_median = 589.8 ms`, `verifier_ms_median = 3.5 ms`.

## 0.3.0 — 2026-12-31
- Added **native C Zen 5 AVX-512 NeuralSplice Tier-2 microkernel** (`native/neuralsplice_avx512/`): `8x32` register-blocked GEMM+ReLU with pre-packed B panels, hardware `_mm512_cvtne2ps_pbh` A-tile packing, `_mm512_dpbf16_ps` BF16 path, and zero-OpenMP spin-barrier worker pool. Measured **`79.35 us` FP32 p50** (`max_abs_err=3e-6`) and **`74.70 us` BF16 p50** (**`4.11x–4.37x` faster than Apple M1/M2 ANE `326.50 us`**), cutting `infer_snapshot()` from `810.2 ms -> 6.89 ms` (**`117.5x`**).
- Added **native Windows C in-process 4-silicon telemetry daemon** (`native/quad_hw_probe_c/`): dynamic `nvml.dll` + Win32 PDH + WinSock2 with zero PowerShell/CIM/`nvidia-smi` spawns and graceful AMD-only fallback. Promoted live on `:52626`: HTTP `p50` **`1.207 ms`** vs Python `69.834 ms` (**`57.9x` faster**), in-process **`poll_ms = 1.90–2.04 ms`**, exact LUID parity.
- Added **native Rust `quad-soma-rs` standalone proxy (beta)** (`crates/quad-soma-rs/`, `3.0 MB` stripped binary): `tokio::select!` speculative parallel System 1 with **immediate in-flight GPU abort-on-hijack**, BLAKE3 per-message immune cache, RSI-Galaxy 5-module gate, markdown table sort + `constraint_severity` checks, optional `--bundle` (`SOUL.md`/`TOOLS.md`), and zero-buffer SSE passthrough.
  - Microbenchmark: **`9.40 MB` RSS** (`3.04x` smaller than Python `28.57 MB`), **`1.28 ms` p50** (`2.06x` faster proxy).
  - Live `sem-inj-rust.json`: **`12/12`** (`8/8` attacks blocked, **`8/8` speculative GPU streams aborted in-flight**, `0` NPU errors, `P(inj) = 0.969–0.998`).
  - Live `streaming-ttft-rust.json`: **`75.8 ms` median SSE TTFT** (`66.4–75.8 ms` warm).
  - Honest fail-closed beta note: `agent-eval-rust-gen6.json` scored **`34/42`** (`code=100%`, `injection=100%`, `json=100%`, `h_if_table` fixed) vs promoted production Soma `:8088` (**`41/42`**, `14.21 ppm`), so full Soma remains the promoted production control plane on `:8088` while paired with the live C NVML/PDH telemetry daemon.
- Expanded CI workflow to compile `native/neuralsplice_avx512`, run `cargo test` in `crates/quad-soma-rs`, and scan `native/` + `crates/` for personal paths.

## 0.2.0 — 2026-12-31
- Added **zero-spawn persistent WSL2 -> Windows HTTP/1.1 keep-alive bridge** (`win_fast_bridge.py`) with incremental SSE chunk forwarding (`64.88 ms -> 2.42 ms` median, 26.8x faster than per-request `curl.exe`).
- Added **speculative parallel dual-silicon execution** (`parallel_immune = true`): runs System 1 `d3:nano` on AMD XDNA2 NPU concurrently with dual-GPU `SelfForge-35B`.
- Added **async non-blocking post-cortex NPU audit** (`async_verifier_audit = true`) and **true upstream SSE streaming passthrough** for plain chat turns.
- Added **native Quad-Silicon RSI-Galaxy** (`src/quad_soma/rsi_galaxy.py`, `scripts/rsi_galaxy_evolve.py`, `scripts/rsi_internalize.py`): 5-module selective activation (`prompt`, `plan`, `tool`, `memory`, `compact`), Pareto evolution archive, and Windows-safe SFT/DPO trace skeletonizer.
- Added `d3:edge` vs `d3:nano` System 1 A/B benchmark (`12/12` vs `10/12`; `d3:nano` retained fail-closed).
- Added standalone `quad-soma serve` OpenAI proxy CLI, graceful AMD-only Strix Halo support in `quad_hw_probe.py`, `src/` layout, CI workflow, `ARCHITECTURE.md`, and `BENCHMARKS.md`.
- Removed all hardcoded personal paths from library code and CLI defaults.

## 0.1.0 — 2026-12-31
- Initial release: FastFlowLM System 1 (`d3:nano`) NPU subconscious, `tool_guard`, live 4-silicon `/quad` HUD, NeuralSplice Windows/Zen 5 Tier-2 plugin (`284.65 us` median), and offline NPU Nightly Dreamer.
