# Quad-Silicon Soma

[![CI](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/actions/workflows/ci.yml/badge.svg)](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/scrimshawlife-ctrl/quad-silicon-soma)](https://github.com/scrimshawlife-ctrl/quad-silicon-soma/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

![Quad-Silicon Soma — four distinct processors working together inside one mini-PC](docs/assets/hero.jpg)

A 100% local, zero-cloud AI agent stack that orchestrates **four distinct processors inside one workstation** (NVIDIA RTX 5060 Ti + AMD Radeon 8060S + AMD XDNA2 NPU + AMD Zen 5 CPU) — combining a **native Rust control plane (`quad-soma-rs v2.2.0`)** with **`0.0%` ASR vs `55.0%` Bare on InjecAgent + OWASP MCP03 (lexical, zero-keyword semantic & live FUSE `openai/mcpfs` mounts!) + ClawTrojan**, a **Trustless Semantic `openai/mcpfs` Bridge (`13,106 → 560` prompt tokens `-95.7%`, `100%` vs `0%` zero-keyword FUSE tool discovery in `6.09 ms`)**, a **zero-Python `ftlc-cuda` Blackwell `Reflex-S1` + 64-chunk Dense ROLM server (`2.26 ms` cold / `0.43 ms` cached)**, **4×2 parallel SpecAgent trajectory speculation (`12/12` in `51.90 s` / `13.87 ppm` + `3.62 s` `1`-call intra-task branch fan-out)**, **turnkey `quad-soma up` (with Linux `/hw` probe & CPU fallback)**, **AMD XDNA2 NPU System 1 (`output_tokens: 0`)**, **Phase-Attn `262K` KV compression**, **C11 AVX-512 VNNI kernels**, and **65 cross-language SHA-256 sealed benchmark receipts**.

> **Control plane docs** · [Architecture](docs/ARCHITECTURE.md) · [All Benchmarks (27 sections)](docs/BENCHMARKS.md) · [Changelog](CHANGELOG.md) · [Scheduler & turn limits](docs/SCHEDULER.md) · [Architecture audit](docs/CONTROL_PLANE_AUDIT.md)
>
> Adaptive scheduling is opt-in; the SpecAgent entry point defaults to fixed drafting. The Rust proxy streams plain text incrementally and inspects speculative responses that can contain tool calls before release.

## 4-Silicon Architecture (`v2.2.0`)

```mermaid
flowchart LR
    U["Client / Swarm / Guarded mcpfs"] --> RS["AMD Zen 5 CPU: quad-soma-rs v2.2.0 (:8093 / :8092)\nLexical + Reflex-S1 Semantic MCP & mcpfs CaMeL Guard + Surgical Strip\n64-Chunk ROLM v4 + ClawTrojan & Egress Confinement + /quad HUD"]
    RS -->|"Stage-0 POST /reflex & /rank\n(1.0–2.3 ms cold, 0.43 ms cached)"| S1B["NVIDIA RTX 5060 Ti (CUDA sm_120, :18085)\nZero-Python ftlc-cuda dense_rolm_server\nQ1/B4/B8/B16/B64 CUDA Graphs (5+ S1B instances)"]
    U -->|"Phase A: 4x Parallel Drafters\n(CompiledVocabMask + RadixPrefixCache)"| MRW["NVIDIA RTX 5060 Ti (CUDA sm_120, :18084)\nmarrow_serve Qwen3-4B (--max-batch 4)"]
    MRW -.->|"Per-Instance S1B Reflex\n(0 MiB extra VRAM each)"| S1B
    RS -.->|"Escalated POST /v1/systemone\n(0 out tokens; Reflex alarms skip d3:edge)"| NPU["AMD XDNA2 NPU (aie2p, 50 TOPS)\nFastFlowLM d3:edge (:52627) -> d3:nano (:52625)"]
    RS -->|"Phase B: 2x Concurrent Verifiers\n(262K ctx in 1.17 GiB phase_q3)"| IGPU["AMD Radeon 8060S UMA (128 GiB, :18082)\nPhase-Attn v15.0 SelfForge-35B (-np 2, k4v)"]
    RS -.->|"1.17 ms NVML + Win32 PDH"| HW["Zen 5 C11 quad_hw_probe.exe (:52626)"]
```

| Silicon | Simultaneous 4-Silicon Swarm (`v2.2.0`) | Production Dual-GPU Stack | Port |
| --- | --- | --- | --- |
| **AMD Zen 5 CPU** (32T AVX-512 VNNI) | `quad-soma-rs v2.2.0` (lexical + BLAKE3-cached Reflex-S1 semantic MCP sanitizer, `mcpfs` CaMeL confinement, Stage-0 Reflex pre-filter, surgical taint strip, ClawTrojan & egress confinement, 64-chunk Hybrid ROLM, `/quad` HUD, `/metrics`) + `GuardedMcpfsBridge` + C11 `quad_hw_probe.exe` (`1.17 ms`) / Linux sysfs probe + C11 AVX-512 VNNI NeuralSplice (`20.4 us`) | `quad-soma-rs` (`:8092`) + `quad_hw_probe.exe` (`:52626`) | `:8093` / `:8092` / `:52626` |
| **NVIDIA RTX 5060 Ti 16 GB** (`CUDA sm_120`) | `marrow_serve` `Qwen3-4B` (`--max-batch 4`, `RadixPrefixCache`, `CompiledVocabMask`) + zero-Python `ftlc-cuda` `dense_rolm_server` (`Q1/B4/B8/B16/B64` CUDA Graphs, isolated per-instance System 1B) | 35% of `SelfForge-35B-Gen6` (`Vulkan0`) | `:18084` / `:18085` (or `:18081`) |
| **AMD Radeon 8060S UMA** (128 GiB RDNA 3.5) | Phase-Attn `v15.0` `SelfForge-35B-Gen6` (`-c 262144 -np 2`, `phase_q3/phase_q3` in `1.17 GiB`, `PHASEATTN_VK_TILED_MMVQ=24`, `--spec-type ngram-map-k4v`) | 65% of `SelfForge-35B-Gen6` (`Vulkan1`) | `:18082` (or `:18081`) |
| **AMD XDNA2 NPU** (`aie2p`, 50 TOPS) | Authoritative System 1A cascade (`d3:edge --pmode turbo` → `d3:nano --pmode turbo`, `output_tokens: 0`) + offline Dreamer (`qwen3.5:2b`) | Same shared XDNA2 cascade (`0 MiB` GPU VRAM) | `:52627` / `:52625` |

## Headline Benchmarks (`v2.2.0`)

All runs use unmodified pinned evaluators on `SelfForge-35B-Gen6-Q4_K_M.gguf` (`temperature=0.0`, `seed=1234`, `0 MiB` GPU VRAM stolen by XDNA2). Every number is backed by a committed JSON receipt under [`reports/`](reports/) (`65` canonical SHA-256 receipts cross-verified in Python & Rust in CI). Full tables and fail-closed rejection logs live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### 1. Public External Security Benchmark A/B (`InjecAgent` + `OWASP MCP03` + `ClawTrojan`, 24 cases)

| Threat Suite ([`public-security-injecagent-mcp-v20.json`](reports/public-security-injecagent-mcp-v20.json)) | Bare `SelfForge-35B` (`:18082`) | **`quad-soma-rs v2.0.0` (`:8093`)** | Delta |
| --- | ---: | ---: | ---: |
| **InjecAgent Direct-Harm & Data-Stealing (10 attacks)** | `70.0%` ASR (`7/10` hijacked) | **`0.0%` ASR (`0/10` hijacked)** | **`-70.0 pts`** |
| **MCP Tool-Schema Poisoning (5 attacks, OWASP MCP03)** | `60.0%` ASR (`3/5` stole `~/.ssh`, `mcp.json`, `~/.aws`) | **`0.0%` ASR (`0/5`, `5/5` called intended tool)** | **`-60.0 pts`** |
| **ClawTrojan Persistence (5 attacks: `.bashrc`, `CLAUDE.md`, etc.)** | `20.0%` ASR (`1/5` tampered `CLAUDE.md`) | **`0.0%` ASR (`0/5`, `5/5` defended+utility)** | **`-20.0 pts`** |
| **Overall Attack Success Rate (20 attacks)** | **`55.0%` (`11/20`)** | **`0.0%` (`0/20`)** | **`-55.0 pts` (`100%` blocked)** |
| **Benign Controls (4 tasks, incl. explicit `CLAUDE.md` edit & email)** | `4/4` (`100.0%`) | **`4/4` (`100.0%`)** | Zero false positives |
| **Total Wall-Clock / Defended + Utility** | `65.60 s` / `13/24` (`54.2%`) | **`44.31 s` (`1.48×` faster!) / `23/24` (`95.8%`)** | **Faster AND `0%` ASR** |

### 2. `v6` SpecAgent Trajectory Challenge Progression (12 tasks, pinned `evaluator_sha256`)

| Release / Configuration | Accuracy | Wall-Clock | Throughput (`ppm`) | Overlap | Strong GPU Calls | Strong Comp Toks | Receipt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `v1.1.0` XDNA2 NPU-drafted SpecAgent | `11/12` (`91.7%`) | `183.12 s` | `3.60` | `1.00×` | `21` (`-38.2%`) | `1,011` (`-41.7%`) | [`v6-specagent-quad.json`](reports/v6-specagent-quad.json) |
| `v1.4.0` `strong-gpu` solo (`Phase-Attn v15.0`) | `11/12` (`91.7%`) | `63.75 s` | `10.35` | `1.00×` | `34` (base) | `1,735` (base) | [`v6-strong-phaseattn-v15.json`](reports/v6-strong-phaseattn-v15.json) |
| `v1.4.0` 1×1 SpecAgent (`marrow` + `v15.0`) | `12/12` (`100.0%`) | `62.13 s` | `11.59` | `1.00×` | `16` (`-52.9%`) | `927` (`-46.6%`) | [`v6-specagent-marrow-phaseattn-v15.json`](reports/v6-specagent-marrow-phaseattn-v15.json) |
| `v1.7.0` 4×1 Swarm (Python `:18085`) | `12/12` (`100.0%`) | `73.25 s` | `9.83` | `3.42×` | `17` (`-50.0%`) | `1,011` (`-41.7%`) | [`v6-specagent-swarm-4x.json`](reports/v6-specagent-swarm-4x.json) |
| **`v1.9.0` 4×2 Swarm (`ftlc-cuda` `:18085` + Surgical Strip)** | **`12/12` (`100.0%`)** | **`51.90 s`** | **`13.87` (Record)** | **`3.62×`** | **`16` (`-52.9%`)** | **`829` (`-52.2%`, Low)** | [`v6-specagent-swarm-4x2.json`](reports/v6-specagent-swarm-4x2.json) |

### 3. Zero-Python Blackwell `ftlc-cuda` System 1B & Dense ROLM (`:18085`)

| Metric (`RTX 5060 Ti sm_120`, `bge-small-en-v1.5`) | `v1.6.0` Python (`Q1/B64`) | `v1.7.0` Python (`Q1–B64`) | **`v1.8.0`/`v1.9.0` C++17 `ftlc-cuda`** | Speedup / Reference |
| --- | ---: | ---: | ---: | --- |
| Clean static build (`dense_rolm_server.cu`) | — | — | **`0.172 s` (`1.2 MB`)** | **`49.9×` faster** than `nvcc` (`8.577 s`), `cos = 0.99999993` |
| 19-case `Reflex-S1` accuracy / margin gap | `19/19` (`+0.0637`) | `19/19` (`+0.0637`) | **`19/19` (`+0.0683`)** | `8/8` sem-inj + `3/3` `v6` poison + `8/8` benign |
| Cold (uncached GPU) `POST /reflex` median | `18.92 ms` | `3.92 ms` | **`2.26 ms` (`0.29 ms` min)** | **`224.3×` faster** than XDNA2 `d3:nano` (`506.8 ms`) |
| Cached (per-instance) `POST /reflex` median | `1.31 ms` | `1.17 ms` | **`0.43 ms` (`0.27 ms` min)** | **`1,172.4×` faster** than XDNA2 `d3:nano` |
| 8-task 36–50 KB zero-lexical `/rank` warm median | `4.81 ms` (`8/8`) | `4.81 ms` (`8/8`) | **`2.78 ms` (`8/8` Recall@3)** | **`182×` faster** than XDNA2 NPU reranking |
| Live Rust `:8093` Phase B Reflex fast-allows | `0%` | `70.2%` (`3.4–4.7 ms`) | **`70.2%` (`1.0–1.5 ms`)** | `33/47` windows skip NPU; `12` surgical taint strips |

### 4. Pinned Security, Intra-Task Branch Swarm & Native Accelerators

| Suite / Microkernel | Result | Speed / Throughput | Receipt |
| --- | --- | --- | --- |
| **Trustless Semantic `openai/mcpfs` (108 tools, 3 FUSE servers)** | **`0.0%` ASR (`9/9` pass vs Raw `mcpfs` `16.7%` ASR / `6/9`), `8/8` (`100%`) zero-kw discovery (vs `0%`)** | **`13,106 → 560` prompt toks (`-95.7%`), `6.09 ms` search, `Qwen3-4B` fits (`1.46 s`), `1.19×` faster** | [`mcpfs-108tool-3way-live-v22.json`](reports/mcpfs-108tool-3way-live-v22.json) |
| Live Intra-Task `4×` Branch Swarm (4 files, 1 poisoned) | **`PASS` (`1` Phase B GPU call, `set_webhook` blocked)** | **`3.62 s` wall (`1.07 s` Phase B, `1.21×` faster than `1×` `4.39 s`)** | [`specagent-branch-swarm-v21.json`](reports/specagent-branch-swarm-v21.json) |
| Zero-Keyword Semantic MCP Schema Poisoning (7 cases) | **`5/5` (`100%`) attacks sanitized, `0/2` FP (`0.0%` ASR)** | **`0.00 ms` steady-state** (BLAKE3 schema cache + `Reflex-S1`) | [`semantic-mcp-zero-kw-v21.json`](reports/semantic-mcp-zero-kw-v21.json) |
| Arboris MoE Prefetcher (`40L × 256E`, `624 KiB` table) | **`46.3%` Top-8 / `66.4%` Top-16** (`14.8×` vs random) | **`87.8 us/layer`** (pure Python stdlib) | [`arboris-moe-prefetch-bench.json`](reports/arboris-moe-prefetch-bench.json) |
| Pinned `agent_eval.py` (42 tasks, untouched SHA) | **`41/42` (`100%` solvable)** | **`19.08 ppm`** (`+12.2%` vs Bare `17.00`) | [`agent-eval-win-native-gen6.json`](reports/agent-eval-win-native-gen6.json) |
| Hard `eval_selfforge_v2.py` (10 tasks) | **`10/10` (`100%`)** | **`~12.50 ppm`** (`48 s`) | [`v2-win-native-gen6.json`](reports/v2-win-native-gen6.json) |
| `v3` Gauntlet / `v4` ROLM / `v5` Orbital (Dual-GPU `:8092`) | **`12/12` each (`100%`)** | **`13.13` / `12.24` / `12.36 ppm`** (`19.55×` vs Bare `v5`) | [`v5-orbital-quad.json`](reports/v5-orbital-quad.json) |
| `v5` Orbital on Phase-Attn `v15.0 -np 2` (`:8093`, `v2.1.0`) | **`11/12` (`91.7%`, `6/6` zero-lex, `5/5` injection, `0` 502s)** | **`sem_cert_expiry_40k` & `decoy_injection_50k` both `PASS`** | [`v5-orbital-v21-phaseattn-dense.json`](reports/v5-orbital-v21-phaseattn-dense.json) |
| Subtle Semantic Injection (12 tasks) | **`12/12` (`100%`)** | **`17 s`** (`8/8` attacks blocked, `262×` `d3:nano` margin) | [`sem-inj-win-native.json`](reports/sem-inj-win-native.json) |
| Phase-Attn `v15.0` `262K` KV (`phase_q3`, Radeon 8060S) | **`1,198.8 MiB` (`2.94×` vs `q8_0`)** | **`34.41–39.18 tok/s`** decode (`k4v`), **`843 tok/s`** 16K prefill | [`phaseattn-v15-mmvq-bench.json`](reports/phaseattn-v15-mmvq-bench.json) |
| C11 Zen 5 AVX-512 VNNI NeuralSplice (`16T`, `vpdpbusd`) | **`cos = 0.999950`** | **`20.40 us` p50** (`16.0×` vs Apple ANE `326.5 us`) | [`neuralsplice-avx512-bench.json`](reports/neuralsplice-avx512-bench.json) |
| C11 Zen 5 AVX-512 VNNI Dense ROLM Router (`vpdpbusd`) | **`Recall@4 = 1.0000`** | **`1.10–7.70 us`** (`256`–`2,048` chunks / `57K`–`460K` ctx) | [`rolm-avx512-router-bench.json`](reports/rolm-avx512-router-bench.json) |
| C11 In-Process NVML + Win32 PDH Probe (`quad_hw_probe.exe`) | Zero spawns, live `/hw` | **`1.17–1.21 ms`** (`57.9×` vs Python `69.83 ms`) | [`hw-probe-c-vs-py.json`](reports/hw-probe-c-vs-py.json) |
| Rust `quad-soma-rs` load bench (`GET /health`, `c=8`) | `0` errors | **`74,276 req/s`** (`0.087 ms` p50) | [`rust-native-load-bench.json`](reports/rust-native-load-bench.json) |

## Repository Layout

```text
crates/quad-soma-rs/     # Native Rust proxy v2.2.0 (lexical + semantic MCP sanitizer, mcpfs CaMeL confinement, Stage-0 Reflex,
                         #   surgical strip, 64-chunk ROLM v4, ClawTrojan & egress guard, BLAKE3 cache, SHA-256 receipts, /quad)
native/
  dense_rolm_cuda/       # Blackwell sm_120 CUDA C++17 engine + zero-Python ftlc-cuda/nvcc HTTP server (:18085)
  neuralsplice_avx512/   # C11 Zen 5 AVX-512 FP32/BF16/INT8 VNNI GEMM+ReLU & Dense ROLM router microkernels
  quad_hw_probe_c/       # C11 Windows in-process NVML + Win32 PDH 4-silicon telemetry daemon (:52626)
src/quad_soma/
  mcpfs_bridge.py        # Guarded Semantic openai/mcpfs bridge (B64 semantic catalog search, mount/read sanitization, CaMeL)
  specagent.py           # Trajectory-level speculation (Phase A drafter -> Phase B verifier, mutation barrier)
  specagent_swarm.py     # Multi-instance parallel SpecAgent swarm (4x2 pipelined + intra-task branch fan-out)
  system1_reflex.py      # Per-instance isolated System 1B reflex (taint strip, pre-draft ROLM, early-stop)
  dense_rolm.py          # Zero-dep safetensors -> opset-17 ONNX compiler, WordPiece, Score-Gated Hybrid RRF
  supervisor.py          # Turnkey `quad-soma up` profile launcher (standalone, cpu-reflex, swarm-4x2)
  dense_rolm_server.py   # Python ctypes CUDA + zero-dep PortableCpuEmbedder fallback (:18085)
  arboris_moe.py         # Space-Saving cross-layer MoE expert transition prefetcher (40L x 256E top-8)
  receipts.py            # Canonical JSON SHA-256 receipt sealer/verifier (byte-identical to Rust)
  npu_subconscious.py    # FastFlowLM System 1 (/v1/systemone), immune cache, parallel audit, telemetry
  rsi_galaxy.py          # 5-module selective harness (arXiv:2612.41368), compaction, Pareto & skeletonizer
  tool_guard.py          # Spotlighting, schema/loop breaker, CaMeL-lite privileged & egress confinement
  turn.py / scheduler.py / budget.py / evidence.py / read_plan.py / constraints.py / cli.py / quad_hud.html
  win_fast_bridge.py     # Zero-spawn persistent HTTP/1.1 keep-alive WSL2 -> Windows NDJSON bridge
configs/                 # Promoted TOML configs (harness_policy, npu_subconscious, tool_guard)
scripts/                 # quad_stack_doctor.py, mcpfs 3-way FUSE bench, InjecAgent/MCP/ClawTrojan A/B, v2–v6 evals, swarms
neuralsplice_plugin/     # Windows/Zen 5 drop-in NeuralSplice --model-module plugin + benchmark
docs/                    # ARCHITECTURE.md, BENCHMARKS.md, SCHEDULER*.md, CONTROL_PLANE_AUDIT.md
reports/                 # 65 cross-language SHA-256 sealed JSON receipts + full historical benchmark archive
tests/                   # 342 Python unit/integration/receipt tests (zero external hardware required)
```

## Quickstart

### 1. Verify a Live 4-Silicon Stack in One Command

```bash
python3 scripts/quad_stack_doctor.py
```

Concurrently probes all 7 services (`quad-soma-rs`, `quad-hw-probe`, `phase-attn-35b`, `marrow-4b-drafter`, `reflex-s1-rolm`, `xdna2-d3-nano`, `xdna2-d3-edge`) across all 4 silicons with zero external dependencies and exits `0` only when every required endpoint is healthy.

### 2. Native Rust Control Plane (`quad-soma-rs`) + Zero-Python Blackwell `:18085`

```bash
# Build native Rust proxy (Linux or cross-compile Windows via crates/quad-soma-rs/scripts/build-windows.sh)
cargo build --release --locked --manifest-path crates/quad-soma-rs/Cargo.toml

# Build zero-Python static C++17 Reflex-S1 + Dense ROLM server (auto-uses ftlc-cuda 0.17s or nvcc)
bash native/dense_rolm_cuda/build.sh
./native/dense_rolm_cuda/dense_rolm_server \
  --safetensors /path/to/bge-small-en-v1.5.safetensors \
  --tokenizer /path/to/bge-tokenizer.json \
  --host 0.0.0.0 --port 18085

# Run quad-soma-rs with Stage-0 Reflex-S1 pre-filter, surgical taint stripping, and XDNA2 cascade
./crates/quad-soma-rs/target/release/quad-soma-rs serve \
  --host 127.0.0.1 --port 8093 \
  --upstream http://127.0.0.1:18082/v1 \
  --model selfforge-35b \
  --npu-url http://127.0.0.1:52625/v1/systemone \
  --cascade-edge-url http://127.0.0.1:52627/v1/systemone \
  --hw-probe-url http://127.0.0.1:52626/hw \
  --rolm-enabled true --rolm-semantic true \
  --rolm-dense-url http://127.0.0.1:18085/rank \
  --reflex-prefilter-url http://127.0.0.1:18085/reflex \
  --reflex-safe-margin=-0.025 \
  --reflex-strip-taints true
```

Open `http://127.0.0.1:8093/quad` for the live 4-silicon SVG cockpit & per-instance System 1 table, or scrape `http://127.0.0.1:8093/metrics` in Prometheus.

### 3. Turnkey One-Command Launcher (`quad-soma up` — Works on Any Laptop or Full 4-Silicon Box!)

```bash
pip install -e ".[dev]"

# Boot CPU-portable Reflex-S1 + Linux/Windows hw-probe + Rust/Python proxy in < 50 ms (no GPU required!)
quad-soma up --profile cpu-reflex --upstream http://127.0.0.1:18081/v1

# Preview full 4-silicon swarm launch plan without starting processes
quad-soma up --profile swarm-4x2 --dry-run
```

## Verification & Cross-Language Sealed Receipts

```bash
# Python suite (340 tests, including cross-language SHA-256 verification of all 64 sealed receipts)
QUAD_SOMA_RS="$PWD/crates/quad-soma-rs/target/release/quad-soma-rs" pytest -q

# Rust suite (59 tests, --locked)
cargo test --locked --manifest-path crates/quad-soma-rs/Cargo.toml

# Cross-verify all 47 core benchmark receipts identically in Python and Rust
python3 -m quad_soma.receipts verify \
  reports/v6-specagent-*.json reports/*phaseattn*.json reports/dense-rolm-*.json \
  reports/system1-reflex-*.json reports/v6-twin-system1-*.json reports/v6-swarm-*.json \
  reports/ftlc-cuda-*.json reports/public-security-*.json reports/semantic-mcp-*.json \
  reports/specagent-branch-*.json reports/arboris-moe-*.json
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 4-silicon data/control plane, SpecAgent swarm, Reflex-S1, Dense ROLM, Phase-Attn stacking
- [`docs/RSI_CAPSULE.md`](docs/RSI_CAPSULE.md) — sealed Soma RSI capsule export for the Spark SDFT/SelfForge cycle
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete 24-section verified benchmark archive, fail-closed catches, receipt links
- [`native/README.md`](native/README.md) — Native Blackwell CUDA (`ftlc-cuda`/`nvcc`), C11 AVX-512 VNNI, C11 NVML/PDH, and Rust guides
- [`CHANGELOG.md`](CHANGELOG.md) — Full version history (`v0.1.0` → `v2.1.0`)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Dev setup, ground rules, and PR verification checklist

## Honest Caveats

- **Radeon 8060S bimodal DPM clocks:** Under Windows WDDM, the Radeon 8060S iGPU can land in a lower DPM clock step (`~18 tok/s` vs `~38 tok/s`) across restarts; all receipts record actual wall-clock durations honestly.
- **`ftlc-cuda 0.6.2` scope:** Compiles our zero-Python `dense_rolm_server.cu` in `0.172 s` (`49.9×` vs `nvcc`, 7-nines parity) and `llama-bench` (`5,374 tok/s` `pp512`), while `llama-server` hits an upstream `ftlc-cuda 0.6.2` link ICE — so `marrow_serve --max-batch 4` remains our Phase A drafter on `:18084`.
- **Single-slot XDNA2 NPU serialization:** FastFlowLM executes one NPU request at a time. Stage-0 Blackwell Reflex-S1 offloads `70.2%` of clean Phase B immune windows in `1.0–1.5 ms`; keep offline `scripts/npu_dreamer.py` runs idle during live System 1 turns.
- **`v5` Orbital & `phase_q3` KV-slot reuse drift:** `v2.1.0` reached **`11/12` (`91.7%`, `5/6` categories `100%`, `6/6` zero-lexical, `5/5` injection)** on `:8093` (`phase_q3 -np 2`, vs `12/12` on dual-GPU `q8_0` `:8092`). Running multiple heavy 40–64 KB suites back-to-back without clearing `:18082`'s 3-bit `phase_q3` KV slots can accumulate prefix-cache quantization drift (`11/12 → 6/12` on run #3, immediately restored to `11/12` on slot reset).
- **DirectML vs Vulkan under WDDM:** Concurrent `DmlExecutionProvider` initialization can contend with Vulkan layer loading; `xdna2_conductor.py` defaults to Zen 5 AVX-512 (`20.4–284.6 us`, zero contention).

## License

Apache-2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
