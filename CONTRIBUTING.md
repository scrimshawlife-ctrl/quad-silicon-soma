# Contributing

Contributions are welcome — especially:
- Additional NPU backends / execution providers (e.g., Vitis AI EP, Linux XRT, Qualcomm Hexagon).
- Additional verifiable indirect prompt-injection test cases (`scripts/eval_semantic_injection.py`).
- Cross-platform hardware probes (Linux sysfs AMD GPU/NPU counters alongside Windows CIM).

## Ground Rules

1. Never commit API keys, `.env` files, or local auth paths.
2. Keep `src/quad_soma/` zero-dependency (Python 3.11+ stdlib only; optional extras go under `[project.optional-dependencies]`).
3. Every performance or accuracy claim must ship with a reproducible JSON receipt under `reports/` and pass fail-closed gating (no regressions on benign controls or pinned evals).
4. Run `pytest -q` before opening a PR.
