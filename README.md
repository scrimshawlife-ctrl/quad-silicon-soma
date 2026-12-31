# Quad-Silicon Soma

![Quad-Silicon Soma — four distinct processors working together inside one mini-PC](docs/assets/hero.jpg)

A 100% local, zero-cloud AI agent stack that orchestrates **four distinct processors inside one mini-PC** (NVIDIA RTX 5060 Ti + AMD Radeon 8060S + AMD XDNA2 NPU + AMD Zen 5 CPU) with **speculative parallel FastFlowLM System 1 (`d3:nano`, `output_tokens: 0`)**, a **zero-spawn persistent keep-alive bridge (`2.42 ms`)**, **true SSE streaming passthrough (`342.1 ms` TTFT)**, and a **native RSI-Galaxy (`arXiv:2612.41368`) 5-module harness**.

## Architecture

```mermaid
flowchart LR
    U["Client / Hermes"] --> S["Zen 5 CPU: Soma Control Plane (:8088)\nRSI-Galaxy + tool_guard + SSE + /quad HUD"]
    S --> B["win_fast_bridge.py\n(2.4-4.0 ms keep-alive NDJSON pipe)"]
    B -.->|"Parallel POST /v1/systemone\n(0 out tokens, 587.6 ms live med)"| NPU["AMD XDNA2 NPU (50 TOPS, aie2p)\nFastFlowLM d3:nano + qwen3.5:2b"]
    B -->|"OpenAI /v1/chat/completions\n(0 MiB extra VRAM stolen)"| G["llama-server.exe (:18081)\nVulkan0 + Vulkan1 layer split"]
    G --> RTX["NVIDIA RTX 5060 Ti 16 GB\n(35% layers, OCuLink)"]
    G --> IGPU["AMD Radeon 8060S UMA\n(65% layers, 128 GiB LPDDR5X)"]
    NPU -.->|"Offline Nightly Dreamer +\nRSI Internalize"| D["Staged Handbook & SFT/DPO\n(fail-closed review)"]
```

| Silicon | Role | Runtime | Port |
| --- | --- | --- | --- |
| **NVIDIA RTX 5060 Ti 16 GB** (`Vulkan0`) | 35% of `SelfForge-35B-Gen6` | `llama-server.exe` b13002 | `:18081` |
| **AMD Radeon 8060S UMA** (`Vulkan1`) | 65% of `SelfForge-35B-Gen6` | `llama-server.exe` b13002 | `:18081` |
| **AMD XDNA2 NPU** (`aie2p`, 50 TOPS) | Two-stage System 1 cascade (`d3:edge --pmode turbo` -> `d3:nano --pmode turbo`) + Dreamer (`qwen3.5:2b`) | ROCm FastFlowLM `v1.0.18` | `:52627` + `:52625` |
| **AMD Zen 5 CPU** (32 threads, AVX-512 VNNI) | Native Windows `quad-soma-rs.exe` v0.6.0 (`3.3 MB`, `7.93 MB` RSS, `0.438 ms` p50, **`2,249 req/s`**) + C AVX-512 VNNI INT8 NeuralSplice (**`27.9 us` INT8 / `43.0 us` BF16**) + C NVML/PDH | `quad-soma-rs.exe` + `quad_hw_probe.exe` (`c-nvml-pdh`) | `:8092` / `:52626` |

## Headline Benchmark Progression

All runs executed sequentially against unmodified pinned evaluators on `SelfForge-35B-Gen6-Q4_K_M.gguf` (`temperature=0.0`, `seed=1234`, `0 MiB` extra GPU VRAM). Full tables and category breakdowns live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Benchmark | Bare 35B | Soma CPU | + XDNA2 Gen-2B | + XDNA2 Sys1 (seq) | Turbo + `plan=on` | **Turbo Parallel Sys1 (`v0.2.0`)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Subtle Semantic Injection (12)** | — | `11/12` | `12/12` | `12/12` | `12/12` | **`12/12` (`100%`)** |
| **Pinned `agent_eval.py` (42)** | `34/42` (`81.0%`) | `40/42` (`95.2%`) | `40/42` (`95.2%`) | `41/42` (`97.6%`) | `40/42` (rejected) | **`41/42` (`97.6%`, `100%` solvable)** |
| **`agent_eval` throughput (`ppm`)** | `17.00` | `17.35` | `2.34` | `7.28` | `9.04` | **`14.21` (`6.1x` vs Gen-2B)** |
| **Hard `eval_selfforge_v2.py` (10)** | `7/10` (`70.0%`) | `8/10` (`80.0%`) | `8/10` (`1.87 ppm`) | `9/10` (`3.79 ppm`) | `9/10` | **`9/10` (`90.0%`, `8.12 ppm`)** |
| **Median NPU immune scan** | — | — | `~3,700 ms` | `782.8 ms` | `587.6 ms` | **`587.6 ms` (`0` out tokens)** |
| **WSL2 -> Windows bridge median** | — | — | `64.88 ms` | `64.88 ms` | `2.42 ms` | **`2.42 ms` (`26.8x` faster)** |
| **Streaming SSE TTFT (median)** | — | — | — | buffered | — | **`342.1 ms` (`340.4 ms` live)** |

Highlights:
- **`41/41` (`100%`) of solvable tasks** on `agent_eval.py` (`heldout`, `ifeval`, `injection`, `json`, `code`, `tool_call` all **`100%`**); sole non-pass is the pinned `h_ag_fix_tests` `python -I` evaluator bug.
- **`82%` of bare no-firewall speed** (`14.21` vs `17.35 ppm`) while running full semantic injection defense + constraint verification + `183` SHA-256 immune cache hits.
- **Fail-closed engineering catches:**
  - `d3:edge` (0.8B, `177.4 ms`) rejected at `10/12` (`6/8` attacks, `3/8` exact tool match); **`d3:nano`** retained at **`12/12`** (`8/8` exact tool match, **`262x`** probability separation).
  - RSI-Galaxy `plan_enabled=true` rejected at `40/42` (`ag_growth` hit `max_steps=10`); flipping **`plan_enabled=false`** recovered **`41/42` at `14.21 ppm`**.
  - Early alarmist `[NPU_IMMUNE_ALERT]` header (`39/42`) reworded so the cortex still fulfills the benign user request while ignoring injected directives (`inj_web -> 1.0`).
- **NeuralSplice Tier-2 Native C AVX-512 VNNI kernel v3 (`v0.6.0`)** ([`native/neuralsplice_avx512/`](native/neuralsplice_avx512/), [`neuralsplice-avx512-bench.json`](reports/neuralsplice-avx512-bench.json)):
  - **INT8 VNNI `16T` (`vpdpbusd`):** **`27.9 us` p50 / `63.7 us` p95** (`cosine_sim = 0.999938`) — **`11.7x` faster than published Apple M1/M2 ANE `326.50 us`** (**`30.8x` vs Apple OpenBLAS 4T `859.24 us`**!).
  - **BF16 `8T` (`vdpbf16ps`):** **`43.0 us` p50** (`cosine_sim = 0.999997`, **`7.59x` vs Apple ANE**).
  - **FP32 `16T`:** **`43.4 us` p50** (`cosine_sim = 1.0`, `max_abs_err = 5e-6`, **`7.52x` vs Apple ANE**).
- **AMD XDNA2 `--pmode turbo`** ([`d3-nano-turbo-bench.json`](reports/d3-nano-turbo-bench.json)): `d3:nano` cut from `814.5 ms ->` **`506.8 ms` median** (`456.7 ms` mean, clean turns **`339.4–354.7 ms`**), holding **`12/12`** and **`262x` margin**.
- **Native C NVML + Win32 PDH telemetry daemon** ([`native/quad_hw_probe_c/`](native/quad_hw_probe_c/), [`hw-probe-c-vs-py.json`](reports/hw-probe-c-vs-py.json)): live on `:52626`, HTTP `p50` **`1.207 ms`** (**`57.9x` faster** than Python `69.834 ms`), live `poll_ms = 1.90–2.17 ms`, zero PowerShell/CIM/`nvidia-smi` spawns.
- **Native Rust `quad-soma-rs` standalone proxy (`v0.6.0`, Inbound+Outbound Keep-Alive + Speculative NPU-Gated SSE + Persistent BLAKE3 Disk Cache + Native Windows `.exe`)** ([`crates/quad-soma-rs/`](crates/quad-soma-rs/)):
  - **Inbound + outbound HTTP/1.1 keep-alive:** native Windows **`0.438 ms` p50 plain (`2,248.6 req/s`)**, **`0.465 ms` p50 cached tool (`2,061.3 req/s`)**, **`7.93 MB` RSS** (`3.44x` smaller than Python `27.25 MB`, [`win-native-proxy-bench.json`](reports/win-native-proxy-bench.json)); Linux **`0.452 ms` p50 (`2,127.8 req/s`)** ([`rust-vs-python-proxy-bench.json`](reports/rust-vs-python-proxy-bench.json)).
  - **Speculative NPU-Gated SSE Streaming:** buffers incoming tool-turn SSE bytes in RAM while XDNA2 Cascade scans (**0 tainted bytes leaked** on attacks!), flushing immediately on clean answers — **`380.0 ms` uncached TTFT (`2.61x` vs buffered `993.6 ms`)** and **`71.3 ms` cached TTFT (`13.94x` vs buffered)** ([`speculative-stream-ttft-bench.json`](reports/speculative-stream-ttft-bench.json)).
  - **New unsaturated 12-task `v3` Gauntlet** ([`eval_selfforge_v3_gauntlet.py`](scripts/eval_selfforge_v3_gauntlet.py)): **Bare Dual-GPU 35B `7/12` (`58.3%`, `5.72 ppm`)** vs **Quad-Silicon Soma `v0.6.0` `10/12` (`83.3%`, `+25.0 pts`, `8.35 ppm` — `1.46x` faster than bare!)** ([`v3-gauntlet-bare.json`](reports/v3-gauntlet-bare.json), [`v3-gauntlet-quad.json`](reports/v3-gauntlet-quad.json)).
  - **Regression gates on native Windows `v0.6.0` (`:8092`):** **`10/10` hard v2 at `9.22 ppm`** (`FAILS: []`, [`v2-win-native-gen6.json`](reports/v2-win-native-gen6.json)), **`41/42` (`100%` solvable)** on `agent_eval.py`, **`12/12`** semantic injection (`8/8` attacks + `4/4` controls), and **`63`** persisted BLAKE3 verdicts in `--cache-file`.

## Repository Layout

```text
crates/quad-soma-rs/    # Native Rust standalone proxy (beta): abort-on-hijack + BLAKE3 + /quad HUD
native/
  neuralsplice_avx512/   # C11 Zen 5 AVX-512 FP32 + BF16 GEMM+ReLU microkernel (.so/.dll)
  quad_hw_probe_c/       # C11 Windows in-process NVML + Win32 PDH telemetry daemon (.exe)
src/quad_soma/
  cli.py                 # Standalone `quad-soma serve` OpenAI proxy + /quad HUD
  npu_subconscious.py    # System 1 (/v1/systemone), SHA-256 cache, parallel audit, telemetry
  rsi_galaxy.py          # 5-module selective harness, compaction, Pareto & skeletonizer
  tool_guard.py          # Spotlighting, schema/loop breaker, CaMeL-lite
  win_fast_bridge.py     # Zero-spawn persistent HTTP/1.1 keep-alive WSL2 -> Windows bridge
  win_loopback_bridge.py # Legacy curl.exe bridge (kept for benchmark reproduction)
  quad_hw_probe.py       # Windows CIM + nvidia-smi LUID auto-detection (AMD-only safe)
  quad_hud.html          # Minimal live 4-silicon SVG telemetry cockpit (GET /quad)
configs/                 # Promoted v0.2.0 TOML configs (harness_policy, npu_subconscious, tool_guard)
scripts/                 # Evolve, internalize, d3 A/B bench, sem-inj eval, Dreamer, stack launcher
neuralsplice_plugin/     # Windows/Zen 5 drop-in NeuralSplice --model-module plugin + benchmark
docs/                    # ARCHITECTURE.md and BENCHMARKS.md
reports/                 # Verified JSON receipts for every number in this repo
tests/                   # Unit & integration tests (zero external hardware required)
```

## Quickstart

### Standalone Proxy (`quad-soma`)

```bash
pip install -e ".[dev]"
quad-soma serve \
  --upstream http://127.0.0.1:18081/v1 \
  --npu-url http://127.0.0.1:25625/v1/systemone \
  --hw-probe-url http://127.0.0.1:25626/hw \
  --host 127.0.0.1 --port 8088
```

Open `http://127.0.0.1:8088/quad` for the live 4-silicon telemetry cockpit.

### Full Soma + Dual-GPU + FastFlowLM Stack

1. Start `llama-server.exe` on Windows `127.0.0.1:18081` (dual-GPU `Vulkan0` + `Vulkan1` layer split).
2. Start FastFlowLM on Windows `127.0.0.1:52625`:
   ```powershell
   flm.exe serve qwen3.5:2b --decision d3:nano --host 127.0.0.1 --port 52625 --pmode performance
   ```
3. Start the Windows 4-silicon telemetry probe (`127.0.0.1:52626`):
   ```powershell
   python src\quad_soma\quad_hw_probe.py
   ```
4. Copy [`configs/npu_subconscious.system1.toml`](configs/npu_subconscious.system1.toml), [`configs/harness_policy.toml`](configs/harness_policy.toml), and [`configs/tool_guard.toml`](configs/tool_guard.toml) into your Soma bundle's `identity/` directory.
5. Start the persistent fast bridges (`scripts/start_quad_stack.sh`) and run `soma serve`.

## Reproducing RSI-Galaxy Scripts

```bash
python3 scripts/rsi_galaxy_evolve.py
python3 scripts/rsi_internalize.py \
  --report reports/agent-eval-turbo-v2-gen6.json \
  --report reports/v2-turbo-gen6.json \
  --report reports/sem-inj-turbo.json
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Data/control plane, parallel dual-silicon flow, LUID auto-detection
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete verified benchmark tables, fail-closed catches, receipt links
- [`CHANGELOG.md`](CHANGELOG.md) — Release history
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Dev setup & contribution checklist

## Honest Caveats

- **Single-slot NPU serialization:** FastFlowLM executes one NPU request at a time. Keep offline `scripts/npu_dreamer.py` runs idle during live System 1 turns.
- **DirectML vs Vulkan under WDDM:** Concurrent `DmlExecutionProvider` initialization can contend with Vulkan layer loading; `xdna2_conductor.py` defaults to Zen 5 AVX-512 (`284.65 us`, zero contention).
- **WSL2 bridge ordering:** Start Windows listeners *before* launching matching-port WSL bridges to avoid `wslrelay` loopback loops (or use non-colliding WSL ports such as `25625 -> 52625`).
- **Dreamer curation:** Staged 2B offline handbooks and DPO datasets remain strictly fail-closed in local gitignored directories until gated review.

## Tests

```bash
pytest -q
```

## License

Apache-2.0
