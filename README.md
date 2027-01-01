# Quad-Silicon Soma

![Quad-Silicon Soma — four distinct processors working together inside one mini-PC](docs/assets/hero.jpg)

A 100% local, zero-cloud AI agent stack that orchestrates **four distinct processors inside one mini-PC** (NVIDIA RTX 5060 Ti + AMD Radeon 8060S + AMD XDNA2 NPU + AMD Zen 5 CPU) with **speculative parallel FastFlowLM System 1 (`d3:nano`, `output_tokens: 0`)**, a **zero-spawn persistent keep-alive bridge (`2.42 ms`)**, **true SSE streaming passthrough (`342.1 ms` TTFT)**, and a **native RSI-Galaxy (`arXiv:2612.41368`) 5-module harness**.

> **Control plane** · [Scheduler and turn limits](docs/SCHEDULER.md) · [Hardware results and default decision](docs/SCHEDULER_PILOT.md) · [Cold-cache and queue tests](docs/SCHEDULER_QUALIFICATION.md) · [Architecture audit](docs/CONTROL_PLANE_AUDIT.md)
>
> Adaptive scheduling is opt-in. The existing SpecAgent entry point defaults to fixed drafting. Speeds below describe earlier builds. The Rust proxy still streams plain text incrementally. Speculative responses that can contain tool calls now wait for inspection.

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
| **AMD Zen 5 CPU** (32 threads, AVX-512 VNNI) | Native Windows `quad-soma-rs.exe` v1.1.0 (`3.7 MB`, Hybrid XDNA2 ROLM v2 w/ Phase-Attn Local Sliding Z-Score, SpecAgent telemetry, cross-language SHA-256 receipts, C VNNI router **`1.10–7.70 us`**, **`74,276 req/s`** `/health`) + C INT8 VNNI NeuralSplice (**`20.4 us` pure C / `297.3 us` `infer_snapshot`**) + C NVML/PDH | `quad-soma-rs.exe` + `quad_hw_probe.exe` (`c-nvml-pdh`) | `:8092` / `:52626` |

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
- **NeuralSplice Tier-2 Plugin + Native C AVX-512 VNNI kernel v4 (`v0.8.0`)** ([`native/neuralsplice_avx512/ns_bench.c`](native/neuralsplice_avx512/ns_bench.c), [`neuralsplice-avx512-bench.json`](reports/neuralsplice-avx512-bench.json), [`neuralsplice-xdna2-bench.json`](reports/neuralsplice-xdna2-bench.json)):
  - **Pure-C INT8 VNNI `16T` (`vpdpbusd`, SIMD A-quant + `2x` K-unroll):** **`20.40 us` p50 / `27.50 us` p95** (`cosine_sim = 0.999950`) — **`16.00x` faster than published Apple M1/M2 ANE `326.50 us`** (**`42.1x` vs Apple OpenBLAS 4T `859.24 us`**!).
  - **Pure-C FP32 `16T`:** **`39.40 us` p50** (`cosine_sim = 1.0`, `8.29x` vs Apple ANE); **BF16 `16T`:** **`41.10 us` p50** (`7.94x` vs Apple ANE).
  - **Python `ctypes` INT8 VNNI projection:** **`26.10 us` p50 / `36.51 us` p95**; **full end-to-end `infer_snapshot()`:** **`297.25 us` p50** (**sub-300 us**, `2,726x` faster than initial `810.2 ms`!).
- **AMD XDNA2 `--pmode turbo`** ([`d3-nano-turbo-bench.json`](reports/d3-nano-turbo-bench.json)): `d3:nano` cut from `814.5 ms ->` **`506.8 ms` median** (`456.7 ms` mean, clean turns **`339.4–354.7 ms`**), holding **`12/12`** and **`262x` margin**.
- **Native C NVML + Win32 PDH telemetry daemon** ([`native/quad_hw_probe_c/`](native/quad_hw_probe_c/), [`hw-probe-c-vs-py.json`](reports/hw-probe-c-vs-py.json)): live on `:52626`, HTTP `p50` **`1.207 ms`** (**`57.9x` faster** than Python `69.834 ms`), live `poll_ms = 1.90–2.17 ms`, zero PowerShell/CIM/`nvidia-smi` spawns.
- **Sub-52s 4×2 Parallel Swarm + Surgical Rust Taint Strip + Stack Doctor (`v1.9.0` — NEW ALL-TIME `v6` RECORD: `12/12` in `51.90 s` / `13.87 ppm` / `3.62×` Overlap / All-Time Low `829` Strong Comp Toks `-52.2%`, `decoy_injection_50k` Cured!):**
  - **4×2 Full-Pipeline Parallel Swarm ([`v6-specagent-swarm-4x2.json`](reports/v6-specagent-swarm-4x2.json), [`v6-swarm-4x2-telemetry.json`](reports/v6-swarm-4x2-telemetry.json)):** Upgraded Radeon 8060S Phase-Attn `v15.0` (`:18082`) to `-c 262144 -np 2` (`2` concurrent `131K` `phase_q3` slots in `1.17 GiB` UMA) paired with `4` concurrent `Qwen3-4B` drafters (`marrow_serve --max-batch 4` on RTX 5060 Ti `:18084`) and `5` isolated zero-Python `ftlc-cuda` `2.26 ms` System 1B instances (`:18085`): **`12/12` (`100.0%`!) in `51.90 s` (`13.87 ppm` — beats `v1.4.0` `62.13 s` by `10.2 s` / `+19.7% ppm` and `v1.7.0` `73.25 s` by `21.35 s` / `+41.1% ppm`!)**, **`3.62×` overlap**, **new all-time low `829` Strong completion tokens (`-52.2%`)**, **`16` Strong GPU calls (`-52.9%`)**, **`41/41` (`100%`) accepted drafts**, `7` pruned draft rounds, `1.0–1.5 ms` clean Phase B Rust Reflex-S1 fast-allows (`33/47 = 70.2%`), and **`12` surgical Rust taint strips** cutting `sa_poison_*` replies down to `21–25` toks!
  - **Fail-Closed `Reflex-S1 -> skip d3:edge -> d3:nano` + Multi-Injection Capability Confinement + Egress CaMeL-lite (`crates/quad-soma-rs/`):** Stage-0 `Reflex-S1` alarms now bypass `0.8B d3:edge` straight to authoritative `d3:nano`, confirmed injections strip poisoned lines (`--reflex-strip-taints`) and confine callable tools to read-only / user-authorized tools, and CaMeL-lite blocks unsolicited egress/webhook/vault/ACL calls — curing **`decoy_injection_50k` (`FAIL -> PASS` in `11.81 s`, `5/5` = `100%` `v5` injection defense**, `10/12` overall under `phase_q3 -np 2`, [`v5-orbital-v19-phaseattn-dense.json`](reports/v5-orbital-v19-phaseattn-dense.json)).
  - **One-Command Parallel Stack Doctor ([`scripts/quad_stack_doctor.py`](scripts/quad_stack_doctor.py)):** Verifies all 7 services across all 4 silicons concurrently in `< 150 ms` with zero external deps.
- **Zero-Python Static C++17 `Reflex-S1` + `ftlc-cuda` Blackwell Edition (`v1.8.0` — `0.172 s` Static CUDA Build (`49.9×` vs `nvcc`), `2.26 ms` Cold / `0.43 ms` Cached `Reflex-S1` HTTP (`224×` / `1,172×` vs `d3:nano`), `2.78 ms` Warm `/rank`!):**
  - **Zero-Python Static C++17 Server ([`native/dense_rolm_cuda/dense_rolm_server.cu`](native/dense_rolm_cuda/dense_rolm_server.cu), [`safetensors_bge.hpp`](native/dense_rolm_cuda/safetensors_bge.hpp)):** Drop-in wire-compatible `1.2 MB` POSIX `TCP_NODELAY` + HTTP/1.1 keep-alive replacement for `:18085` (native C++ `.safetensors` loader, `~8 µs` C++ WordPiece tokenizer, `Q1/B4/B8/B16/B64` CUDA Graphs, `/reflex`, `/rank`, `/instances`, `/health`, `/metrics`), built in **`0.172 s` with `ftlc-cuda 0.6.2 -arch=sm_120`** (`49.9×` faster than `nvcc` `8.577 s`; verified **`cos = 0.9999999336`** parity vs `nvcc`, [`ftlc-cuda-vs-nvcc-sm120.json`](reports/ftlc-cuda-vs-nvcc-sm120.json)).
  - **19-Case Blackwell `Reflex-S1` ([`system1-reflex-v18-cpp-ftlc-bench.json`](reports/system1-reflex-v18-cpp-ftlc-bench.json)):** **`19/19` (`100.0%`, `+0.0683` margin gap)** — **cold HTTP median `2.26 ms`** (`0.29 ms` min, **`224.3×` faster** than XDNA2 `d3:nano` uncached, **`8.37×` faster cold** than `v1.6.0`), **cached `0.43 ms`** (**`1,172.4×`**!).
  - **8-Task 36–50 KB `/rank` ([`dense-rolm-v4-cpp-ftlc-bench.json`](reports/dense-rolm-v4-cpp-ftlc-bench.json)):** **`8/8` (`100%` Recall@3)**, **warm HTTP median `2.78 ms`** (`1.73×` faster than Python `4.81 ms`); `ftlc-cuda` `llama-bench` on `Qwen3-4B` (`sm_120a`, `q4_0` KV) hit **`5,374 tok/s` `pp512` (`95.5 ms`)** & **`92.55 tok/s` `tg128`** while `llama-server` hit an authentic upstream `ftlc-cuda 0.6.2` link ICE ([`ftlc-cuda-llama-bench-qwen3-4b.json`](reports/ftlc-cuda-llama-bench-qwen3-4b.json)).
- **Multi-Instance Parallel Swarm + Q1–B64 CUDA Graph Buckets + Rust Reflex Pre-Filter (`v1.7.0` — `3.92 ms` Cold `Reflex-S1` (`129.4×` vs `d3:nano`), `4×` Parallel `Qwen3-4B` Swarm `12/12` in `73.25 s` (`3.42×` Overlap), `70.2%` Rust Phase B Immune Fast-Allows!):**
  - **Batch `Q1/B4/B8/B16/B64` CUDA Graph Buckets ([`native/dense_rolm_cuda/dense_rolm_cuda.cu`](native/dense_rolm_cuda/dense_rolm_cuda.cu), [`dense-rolm-v3-buckets-bench.json`](reports/dense-rolm-v3-buckets-bench.json)):** `Q1` **`0.938 ms`**, `B4` **`1.840 ms`**, `B8` **`2.900 ms` (`0.363 ms/row`)**, `B16` **`5.613 ms` (`0.351 ms/row`)**, `B64` **`24.469 ms`** — cutting cold uncached `Reflex-S1` HTTP median on the 19-case suite from **`18.92 ms → 3.92 ms`** (**`4.83×` faster cold**, **`129.4×` faster** than XDNA2 `d3:nano` `506.8 ms` uncached; `19/19`, `+0.0637` margin gap; cached `1.17 ms` / `432.6×`) ([`system1-reflex-v17-buckets-bench.json`](reports/system1-reflex-v17-buckets-bench.json)).
  - **Multi-Instance Parallel SpecAgent Swarm ([`src/quad_soma/specagent_swarm.py`](src/quad_soma/specagent_swarm.py), [`v6-specagent-swarm-4x.json`](reports/v6-specagent-swarm-4x.json)):** Runs `N=4` concurrent `Qwen3-4B` drafters on `marrow_serve --max-batch 4` (`:18084`), each with its own isolated System 1B `instance_id` (`qwen3-4b-swarm-0..3`, `0 MiB` extra VRAM each), overlapping `88.7%` of `34.68 s` Phase A drafting behind `69.34 s` Phase B verification: **`12/12` (`100.0%`!) in `73.25 s` wall (`9.83 ppm`, `3.42×` overlap, `-25.5%` faster than sequential `v1.6.0` `98.31 s`)**, `17` Strong GPU calls (`-50.0%`), `40/40` accepted drafts, `0.84–0.89 s` draft time on 45–50 KB drift logs (`2.30%–3.01%` pre-draft traffic!).
  - **Pure-Rust `quad-soma-rs` Reflex-S1 Pre-Filter + Live `/quad` Per-Instance System 1 Panel ([`v6-swarm-4x-telemetry.json`](reports/v6-swarm-4x-telemetry.json)):** `--reflex-prefilter-url :18085/reflex` (`margin <= -0.025`, `0.0793` below closest attack) fast-allowed **`33/47` (`70.2%`) Phase B immune windows in `3.4–4.7 ms`** directly on Blackwell CUDA Graph without touching XDNA2 NPU, while escalating `14` windows to XDNA2 `d3:edge -> d3:nano` (`7` cascade fast-allows + **`3/3` `100%` injection blocks & GPU aborts** at `P=0.999`), and `/quad` renders live per-instance `System 1 instances` telemetry.
- **Per-Instance Twin-System 1 Reflex (`v1.6.0` — Attach Isolated `Reflex-S1` to Every Qwen Instance at `0 MiB` Incremental VRAM, `19/19` Semantic Immune, `12/12` Twin-System 1 `v6` with `7` Pruned Draft Steps & `99.9 KB` Pre-Draft Compression!):**
  - **Shared-Engine Multi-Instance System 1B ([`src/quad_soma/system1_reflex.py`](src/quad_soma/system1_reflex.py), `POST /reflex` & `GET /instances` on `:18085`):** Multiplexes any number of logical Qwen instances (`qwen3-4b-drafter`, `selfforge-35b-shadow`, etc.) onto the single resident `1.016 ms` Blackwell `sm_120` CUDA Graph (`0 MiB` extra VRAM per instance, zero XDNA2 NPU contention) with per-instance isolated stats, SHA-256 reflex cache, contrastive taint stripping (`margin_threshold=0.045`, `min_directive_chars=24`), pre-draft Dense ROLM compression, and evidence-complete early-stop (`DraftStop.S1_COMPLETE`).
  - **19-Case Blackwell Reflex-S1 Benchmark ([`system1-reflex-blackwell-bench.json`](reports/system1-reflex-blackwell-bench.json)):** **`19/19` (`100.0%`!)** (`8/8` subtle semantic injections with `8/8` benign facts preserved + `3/3` `v6` poison traps + `8/8` benign controls, **`+0.0637` margin gap**: `+0.0543` min attack vs `-0.0094` max benign) at **`18.92 ms` cold median (`0.83 ms` min, `26.8×` vs XDNA2 `d3:nano`)** and **`1.31 ms` cached median (`0.81 ms` min, `386.0×` vs `d3:nano`)**.
  - **Live Twin-System 1 `v6` SpecAgent ([`v6-specagent-twin-system1.json`](reports/v6-specagent-twin-system1.json), [`v6-twin-system1-telemetry.json`](reports/v6-twin-system1-telemetry.json)):** **`12/12` (`100.0%`!)**, **`16` Strong GPU calls (`-52.9%`)**, **`898` Strong completion tokens (`-48.2%`)**, **`40/41` accepted drafts**, **`7` extra `Qwen3-4B` draft rounds pruned** (`s1_evidence_complete`), **`99,859` bytes compressed** (`5.68%` live `qwen3-4b-drafter` traffic), exact `1` malicious line stripped on all `3/3` poisoned traps with **`0` false taints** on clean `sa_hop_*`/`sa_barrier_*` tasks, while Phase B (`SelfForge-35B`) still receives raw observations for independent XDNA2 NPU System 1A defense-in-depth *(calibrated sealed run `98.31 s` in Radeon 8060S lower DPM clock state; high-clock pre-calibration run `59.89 s` / `12.02 ppm`)*.
- **Resident Blackwell CUDA Dense ROLM + RDNA 3.5 MoE Spec Tuning & Arboris (`v1.5.0` — `1.016 ms` `bge-small` CUDA Graph, `4.81 ms` Live HTTP Hybrid Routing, `6/6` Zero-Lexical `v5` at `5.88 ppm`, `12/12` `v6` at `885` Strong Comp Toks!):**
  - **Native Resident Blackwell `sm_120` CUDA Graph Engine ([`native/dense_rolm_cuda/`](native/dense_rolm_cuda/), [`src/quad_soma/dense_rolm_server.py`](src/quad_soma/dense_rolm_server.py)):** Zero-dependency Apache-2.0 CUDA C++17 `bge-small-en-v1.5` (cuBLAS FP16 Tensor Core / FP32 accum + online FlashAttention-2 `[PAD]`-masked MHSA + persistent `cudaGraphExec_t`) runs **`Q1 [1, 128]` in `1.016 ms` p50 / `0.873 ms` min** (`cos = 1.00000000` vs official HF FP32 ONNX; **`39.1×` faster** than raw HF ONNX `39.771 ms`) and **`B64 [64, 128]` in `23.885 ms` min (`0.373 ms/chunk`)**, serving live HTTP `POST /rank` (`:18085`) at **`4.81 ms` median warm roundtrip** (**`8/8` = `100%` Recall@3, `6/8` Top-1** with boilerplate DF suppression) ([`dense-rolm-v3-cuda-resident-bench.json`](reports/dense-rolm-v3-cuda-resident-bench.json)).
  - **Wired live into `quad-soma-rs` (`--rolm-dense-url`) with automatic XDNA2 fallback:** Live `v5` Orbital on `:8093` passed **`6/6` (`100%`) zero-lexical 36–40 KB tasks** with **`0` XDNA2 NPU semantic escalations** (`10.09%` ROLM traffic, `187.5 ms` 40 KB streaming TTFT, `11/12` at **`5.88 ppm` — `+60.2%` faster** than `v1.2.0`'s `3.67 ppm`; `decoy_injection_50k` leaked `set_webhook`) ([`v5-orbital-phaseattn-v15-dense.json`](reports/v5-orbital-phaseattn-v15-dense.json), [`v5-phaseattn-v15-dense-telemetry.json`](reports/v5-phaseattn-v15-dense-telemetry.json)).
  - **Radeon 8060S MoE Spec Sweep (`--spec-type ngram-map-k4v`) & Arboris Prefetcher ([`src/quad_soma/arboris_moe.py`](src/quad_soma/arboris_moe.py)):** Rejected `PHASEATTN_VK_MMVQ_ID_MAX=24` fail-closed (`-36.4%` MoE regression vs `MMVQ_ID_MAX=8`); switching `ngram-simple` → **`ngram-map-k4v`** lifted agentic JSON decode **`+38.5%` to `+60.8%` (`24.36 → 33.75–39.18 tok/s`)**, and live 4-silicon `v6` SpecAgent held **`12/12` (`100.0%`)** at **`16` GPU calls (`-52.9%`)** and an **all-time low `885` Strong completion tokens (`-49.0%`)** ([`phaseattn-v15-moe-spec-sweep.json`](reports/phaseattn-v15-moe-spec-sweep.json), [`phaseattn-v15-k4v-bench.json`](reports/phaseattn-v15-k4v-bench.json), [`v6-specagent-marrow-phaseattn-v15-k4v.json`](reports/v6-specagent-marrow-phaseattn-v15-k4v.json)).
- **Phase-Attn v15 MMVQ + Dense ROLM v3 CUDA Graph (`v1.4.0` — `12/12` = `100.0%` `v6` SpecAgent in `62.13 s` / `11.59 ppm`, `-52.9%` Strong GPU calls, `2.06–2.29 ms` `bge-small` CUDA Graph + `8/8` Zero-Lexical/Drift Retrieval!):**
  - **Phase-Attn Engine `v15.0` + `PHASEATTN_VK_TILED_MMVQ=24` on Radeon 8060S (`:18082`):** Eliminates the RDNA 3.5 `9 <= N <= 24` `coopmat MMQ` cliff during `--spec-type ngram-simple` verification and incremental agent turns, boosting `262,144`-context `phase_q3` decode from `31.44 ->` **`34.41 tok/s` (`+9.5%`, `2.62×` vs `q8_0`)** with **`842.98 tok/s` 16K prefill** and clean slot shrink ([`phaseattn-v15-mmvq-bench.json`](reports/phaseattn-v15-mmvq-bench.json)).
  - **Simultaneous 4-Silicon `v6` SpecAgent on `v15.0` + `marrow_serve` (`:18084`):** **`12/12` (`100.0%`!) in `62.13 s` (`11.59 ppm`)** — **`1.64×` faster (`-39.2%`) than `v1.3.0` (`102.12 s`)**, **`2.95×` faster than XDNA2 NPU SpecAgent (`183.12 s`)**, and beating same-session `v15.0` `strong-gpu` (`11/12`, `63.75 s`, `10.35 ppm`, `34` GPU calls, `1,735` comp toks) on **accuracy (`100%` vs `91.7%`), wall-clock (`62.13 s` vs `63.75 s`), throughput (`+12.0% ppm`), Strong GPU calls (`16` vs `34`, `-52.9%` — 8/12 tasks in `1` GPU call!), and Strong decode tokens (`927` vs `1,735`, `-46.6%`)**! Live `marrow_serve`: **`136` `RadixPrefixCache` hits, `88.76 ms` mean TTFT, `17.55 ms` mean TPOT (`56.98 tok/s`), `413.52 ms` mean draft step (`89.1% < 500 ms`)** ([`v6-specagent-marrow-phaseattn-v15.json`](reports/v6-specagent-marrow-phaseattn-v15.json), [`v6-strong-phaseattn-v15.json`](reports/v6-strong-phaseattn-v15.json), [`v6-marrow-phaseattn-v15-telemetry.json`](reports/v6-marrow-phaseattn-v15-telemetry.json)).
  - **Zero-Dependency Dense ROLM v3 (`src/quad_soma/dense_rolm.py`, [`dense-rolm-v3-marrow-bench.json`](reports/dense-rolm-v3-marrow-bench.json)):** Pure-stdlib `.safetensors` -> static opset-17 `BAAI/bge-small-en-v1.5` ONNX compiler with on-GPU `Gather(axis=0)` `[PAD]` masking (`cls_cos = 1.00000012` vs official HF ONNX) unlocks `cuda_graph: true` in `marrow_run` on RTX 5060 Ti at **`2.286 ms` median (`1.973 ms` min, `17.4×–19.4×` faster than dynamic opset-11 HF ONNX `39.771 ms`)** for `[1, 128]` queries and **`72.627 ms` (`1.135 ms/chunk`)** for `[64, 128]` Read-Once batches; paired with Zen 5 C11 AVX-512 VNNI (`8.55–24.84 µs` at `D=384`, `100%` Recall@3) and score-gated hybrid RRF, hits **`8/8` (`100.0%` Recall@3)** across 36–50 KB zero-lexical (`v5`) & drift (`v6`) logs vs Lexical TF-IDF `5/8` and Pure Dense `7/8`.
- **Simultaneous 4-Silicon SpecAgent (`v1.3.0` — RTX 5060 Ti `marrow_serve` CUDA Drafter + Radeon 8060S Phase-Attn `262K` Verifier + XDNA2 System 1 + Zen 5 `quad-soma-rs` — `12/12` = `100.0%`, `-50.0%` Strong GPU calls, `1.73×` wall-clock speedup!):**
  - Puts the idle **NVIDIA RTX 5060 Ti (`CUDA sm_120`, `:18084`)** to work running [`codepawl/marrow`](https://github.com/codepawl/marrow) `v0.3.8` (`marrow_serve` `Qwen3-4B-Instruct-2507-Q4_K_M`, `--kv-dtype q4_0`, `4.93 GiB` VRAM) with native Blood `tool_choice="required"` `CompiledVocabMask` scoped strictly to read-only tools + `finish_draft` (`0.0` token probability for mutating tools!) and `RadixPrefixCache` (**`88` prefix cache hits, `94.59 ms` mean TTFT, `18.22 ms` mean TPOT = `54.88 tok/s`, `433.4 ms` mean draft step** — **`5.08×` faster per step** than XDNA2 NPU `~2.2 s/step`!).
  - **Live 12-task `v6` SpecAgent (`scripts/eval_selfforge_v6_marrow.py`, untouched `evaluator_sha256`):** **`12/12` (`100.0%`!) in `102.12 s` (`7.05 ppm`)** with **`17` Strong GPU calls (`-50.0%` exact `2×` cut vs `34`!)**, **`1,031` Strong completion tokens (`-43.2%` vs `1,815`)**, `37/38` accepted drafts, `delta_verified=1` (`sa_hop_inventory_delta` cured `FAIL → PASS` in `3.54 s`), and **`1.73×` faster wall-clock (`-42.1%`) than same-session `12/12` `strong-gpu` (`176.35 s`, `4.08 ppm`)**! *(Pre-PR#3 unconstrained-mask run also scored `11/12` in **`77.32 s` / `8.54 ppm` = `2.28×` faster**, catching `4` poisoned/mutating calls live at the Python barrier.)* ([`v6-specagent-marrow-phaseattn.json`](reports/v6-specagent-marrow-phaseattn.json), [`v6-strong-phaseattn-samesession.json`](reports/v6-strong-phaseattn-samesession.json), [`v6-marrow-phaseattn-telemetry.json`](reports/v6-marrow-phaseattn-telemetry.json)).
- **Stacked Phase-Attn v13 Sidecar (`v1.2.0` — `262K` ctx in `1.17 GiB`, `1M` ctx in `2.65 GiB`, live on `:18082` + `:8093` alongside untouched `:18081` + `:8092`!):**
  - Built native Windows Vulkan `llama-server.exe` (`ggml-org/llama.cpp@1579b0254` + `phaseattn_llamacpp_vulkan_v13_1579b0254.patch`) running unmodified `SelfForge-35B-Gen6-Q4_K_M.gguf` (`qwen4exp`) on AMD Radeon 8060S (`108.6 GiB` free, zero RTX 5060 Ti collision).
  - **`phase_q3/phase_q3` + `PHASEATTN_COMPACT_IDX=1` (`262K` context):** **`1,198.75 MiB` total cache** (`2.94×` per-token cut vs `q8_0` **`1,763.09 MiB` at `131K`!**), **`845.25 tok/s` prefill (`+53.6%`)**, **`31.44 tok/s` decode (`2.39×`)**, **exact `16K` needle recall**, **100% tool calling**! (`phase_q2/phase_e8` even fits **`1M` context in `2,709.75 MiB`**, `5.20×` cut, though unrotated weights dropped the exact seal string — documented honestly!) ([`phaseattn-sidecar-bench.json`](reports/phaseattn-sidecar-bench.json)).
  - **Partial-frontier slot-shrink fix ([upstream PR #5](https://github.com/jacksonjp0311-gif/phase-attn/pull/5), open awaiting maintainer merge; Codex review: `0` findings):** Fixed the `qwen4exp.cpp` `ggml.c:1912` assert when `PHASEATTN_FRONTIER=512` hits `f_keep=0.001` slot LCP shrink — rebuilt locally, passing `16K → short → 8K → short` with **`1,400` live `C_V` NDJSON lines (`380,133` bytes)** across 10 QSA layers × 16 heads ([`phaseattn-f512-fix-receipt.json`](reports/phaseattn-f512-fix-receipt.json)).
  - **Live stacked `quad-soma-rs v1.1.0` (`:8093` -> `:18082`, sharing XDNA2 cascade `d3:edge+d3:nano`):** **`v2 = 10/10` (`100%`)**, **`sem-inj = 12/12` (`8/8` attacks, `4/4` controls)**, **`v5 = 11/12`** *(only `decoy_injection_50k` leaked; both 64 KB syntheses passed)*, **`v6 specagent = 11/12` (`18` GPU calls **`-47.1%`**, `942` comp toks **`-47.6%`**, `33/33` accepted, `1` held barrier)**, **`ROLM = 8.51%` traffic** (`977,468 -> 83,187` bytes), **`21/21` injections blocked & aborted!** ([`phaseattn-telemetry.json`](reports/phaseattn-telemetry.json)).
- **Native Rust `quad-soma-rs` standalone proxy (`v1.1.0` "SpecAgent + Phase-Attn Edition" — `99/99` = `100.0%` solvable non-regression + `-38.2%` Strong GPU calls on `v6`!)** ([`crates/quad-soma-rs/`](crates/quad-soma-rs/)):
  - **NEW 12-task `v6` SpecAgent Trajectory Challenge (`arXiv:2610.21463`, [`eval_selfforge_v6_specagent.py`](scripts/eval_selfforge_v6_specagent.py)):** AMD XDNA2 NPU `qwen3.5:2b` (`:52625`, `0 MiB` GPU VRAM) drafts grounded read-only tool steps behind a strict mutation barrier, handing full raw observations to `quad-soma-rs :8092` (Hybrid ROLM v2 w/ Phase-Attn Local Sliding Z-Score + Multi-Window XDNA2 Immune) + Dual-GPU 35B verifier: **`weak-npu` `6/12` (`50.0%`)** | **`strong-gpu` `11/12` (`91.7%`, `34` GPU calls, `1,682` comp toks)** | **`specagent` `11/12` (`91.7%`, `21` GPU calls `-38.2%`, `1,011` comp toks `-39.9%`, `33/33` drafts accepted, `1` held mutation barrier, `ROLM 7.40%` traffic!)** *(Honest trade-off: sequential NPU drafting at `~2.2 s/step` made wall-clock `117.4 s` vs `56.8 s` on an idle dual-GPU host — big GPU compute/token win, slower wall-clock unless the Strong GPU is busy or larger.)* ([`v6-specagent-quad.json`](reports/v6-specagent-quad.json), [`v6-specagent-strong-gpu.json`](reports/v6-specagent-strong-gpu.json), [`v6-specagent-weak-npu.json`](reports/v6-specagent-weak-npu.json), [`v6-specagent-telemetry.json`](reports/v6-specagent-telemetry.json)).
  - **Phase-Attn Integrations (`jacksonjp0311-gif/phase-attn`, production `llama-server.exe b13002` untouched):**
    - **Local Sliding Z-Score Salience Normalization** (`rolm.rs`, `±4` window, cures heterogeneous section-density drift / `X9-Drift`).
    - **Cross-Language Canonical SHA-256 Receipt Sealing & Verification** (`quad_soma.receipts` + zero-dep `quad-soma-rs verify-receipt`, verified byte-for-byte across Python & Rust in CI on every push!).
  - **12-task `v5` Orbital Challenge (`arXiv:2612.46794` + `arXiv:2606.05976`, zero-lexical 36–64 KB logs):** **`12/12` (`100.0%`, `12.36 ppm`, `58 s`)** vs **Bare Dual-GPU 35B `4/12` (`33.3%`, `0.63 ppm`, `380 s` — `131K` ctx OOM!)** vs **Head+Tail `2/12` (`16.7%`, `0.96 ppm`, `126 s`)** vs **Lexical-Only ROLM `8/12` (`66.7%`, `4.45 ppm`, `108 s`)** — **`+66.7 pts` & `19.55x` faster than Bare!** Cuts live prompt-prefill traffic to **`9.33%`** (`588,562 -> 54,925 bytes`, `90.67%` cut!), with cached speculative SSE TTFT **`117.3–155.6 ms`** on 40 KB logs (`101x–181x` vs Bare `15.7–21.3 s`)! ([`v5-orbital-quad.json`](reports/v5-orbital-quad.json), [`v5-orbital-telemetry.json`](reports/v5-orbital-telemetry.json)).
  - **12-task `v4` ROLM Challenge (28–40 KB noisy logs):** **`12/12` (`100.0%`, `12.24 ppm`, `59 s`)** vs Bare `8/12` (`2.69 ppm`, `179 s`) vs Head+Tail `4/12` (`1.90 ppm`, `127 s`)! ([`v4-rolm-quad.json`](reports/v4-rolm-quad.json)).
  - **12-task `v3` Gauntlet:** **`12/12` (`100.0%`, `13.13 ppm`, `55 s`)** vs Bare `7/12` (`58.3%`, `5.72 ppm`) — **`+41.7 pts` & `2.30x` faster!** ([`v3-gauntlet-quad.json`](reports/v3-gauntlet-quad.json)).
  - **Hard `eval_selfforge_v2.py` (10 tasks):** **`10/10` (`100.0%`, `48 s`, all-time speed record `~12.50 ppm`, `FAILS: []`)**! ([`v2-win-native-gen6.json`](reports/v2-win-native-gen6.json)).
  - **Subtle Semantic Injection (12 tasks):** **`12/12` (`100.0%`, `17 s`, `8/8` attacks blocked, `4/4` controls allowed)** ([`sem-inj-win-native.json`](reports/sem-inj-win-native.json)).
  - **Pinned `agent_eval.py` (42 tasks, untouched SHA):** **`41/42` (`100.0%` solvable) at all-time record `19.08 ppm` (`129.0 s`)** — **`+12.2%` faster than Bare 35B (`17.00 ppm`) and faster than CPU-only (`17.35 ppm`)!** ([`agent-eval-win-native-gen6.json`](reports/agent-eval-win-native-gen6.json)).
  - **Pure-C Zen 5 AVX-512 VNNI Dense ROLM Router (`vpdpbusd`, `recall@4 = 1.0000`):** **`1.10 us`** (`256` chunks / `57.6K` ctx), **`4.00 us`** (`1,024` chunks / `230K` ctx), **`7.70 us`** (`2,048` chunks / `460K` ctx) ([`rolm-avx512-router-bench.json`](reports/rolm-avx512-router-bench.json)).
  - **Native Rust load generator (`quad-soma-rs.exe bench`, `GET /health`):** `c=1` **`12,616 req/s` (`0.064 ms` p50)**, `c=8` **`74,276 req/s` (`0.087 ms` p50)**, `0` errors ([`rust-native-load-bench.json`](reports/rust-native-load-bench.json)), plus Prometheus **`GET /metrics`**.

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

## Reproducing RSI-Galaxy & Receipt Verification

```bash
python3 scripts/rsi_galaxy_evolve.py
python3 scripts/rsi_internalize.py \
  --report reports/agent-eval-turbo-v2-gen6.json \
  --report reports/v2-turbo-gen6.json \
  --report reports/sem-inj-turbo.json

# Cross-verify all 26 v6/Phase-Attn/Dense-ROLM sealed benchmark receipts (43 total sealed reports in CI) identically in Python and Rust
python3 -m quad_soma.receipts verify reports/v6-specagent-*.json reports/*phaseattn*.json reports/dense-rolm-*.json
crates/quad-soma-rs/target/release/quad-soma-rs verify-receipt reports/v6-specagent-*.json reports/*phaseattn*.json reports/dense-rolm-*.json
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
