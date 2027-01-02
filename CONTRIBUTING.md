# Contributing

Contributions are welcome — especially:
- Additional NPU/accelerator backends (e.g., Vitis AI EP, Linux XRT, Qualcomm Hexagon, ROCm/CUDA kernels).
- Additional verifiable indirect prompt-injection & multi-hop agent test cases (`scripts/eval_semantic_injection.py`, `scripts/bench_system1_reflex.py`).
- Cross-platform hardware probes (Linux sysfs AMD GPU/NPU counters alongside Windows NVML/PDH).

## Ground Rules

1. **Zero secrets or personal paths:** Never commit API keys, `.env` files, or local host home-directory paths. CI fails if any appear in source or docs.
2. **Zero-dependency core:** Keep `src/quad_soma/` Python 3.11+ stdlib only (optional extras go under `[project.optional-dependencies]`).
3. **Fail-closed, receipt-backed claims:** Every performance or accuracy claim must ship with a canonical SHA-256 sealed JSON receipt under `reports/` (`python -m quad_soma.receipts seal ...`) and pass fail-closed gating without regressions on benign controls or pinned evaluators.
4. **Pre-PR verification checklist:**
   ```bash
   cargo test --locked --manifest-path crates/quad-soma-rs/Cargo.toml
   cargo build --locked --manifest-path crates/quad-soma-rs/Cargo.toml
   QUAD_SOMA_RS="$PWD/crates/quad-soma-rs/target/debug/quad-soma-rs" pytest -q
   bash native/neuralsplice_avx512/build.sh
   ```
5. **Live stack sanity check (when running hardware evals):**
   ```bash
   python3 scripts/quad_stack_doctor.py
   ```
