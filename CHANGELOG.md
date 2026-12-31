# Changelog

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
