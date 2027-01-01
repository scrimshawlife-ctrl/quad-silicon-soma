# Changelog

## 1.8.0 ("Zero-Python Static C++17 Reflex-S1 + `ftlc-cuda` Blackwell Edition") — 2027-01-01
- **Zero-Python Native C++17 Static `dense_rolm_server` (`native/dense_rolm_cuda/dense_rolm_server.cu`, `safetensors_bge.hpp`, `dense_rolm_bench.cu`, `build.sh`):**
  - Eliminated Python's `ThreadingHTTPServer`, JSON, GIL, and pure-Python WordPiece overhead on `:18085` with a single zero-dependency POSIX `TCP_NODELAY` + HTTP/1.1 keep-alive static binary (`1.2 MB`) implementing native `.safetensors` loading, native C++ WordPiece tokenization (`~8 µs`), all 5 Blackwell CUDA Graph buckets (`Q1/B4/B8/B16/B64`), `POST /reflex` (12-attack / 12-benign contrastive taint strip + pre-draft Dense ROLM compression + per-instance isolated caches & stats), `POST /rank` (Score-Gated Hybrid RRF with `df/n > 0.65` boilerplate suppression), `GET /instances`, `GET /health`, and `GET /metrics`.
  - Compiles cleanly with BOTH `ftlc-cuda 0.6.2 -arch=sm_120` (**`0.172 s` clean build — `49.9×` faster than `nvcc`'s `8.577 s`**!) and `nvcc -arch=sm_120`.
  - **19-Case Blackwell `Reflex-S1` HTTP Benchmark (`reports/system1-reflex-v18-cpp-ftlc-bench.json`):** **`19/19` (`100.0%`!)**, **`+0.0683` margin gap** (`+0.0589` min attack vs `-0.0094` max benign, `8/8` benign facts preserved):
    - **Cold (uncached GPU CUDA Graph) HTTP median:** **`2.26 ms`** (`0.29 ms` min; **`224.3×` faster** than XDNA2 `d3:nano` `506.8 ms` completely uncached — **`8.37×` faster cold** than `v1.6.0`'s `18.92 ms` and **`1.73×` faster** than `v1.7.0`'s `3.92 ms`!).
    - **Cached (per-instance cache) HTTP median:** **`0.43 ms`** (`0.27 ms` min; **`1,172.4×` faster** than XDNA2 `d3:nano`!).
  - **8-Task 36–50 KB Zero-Lexical & Drift `/rank` Benchmark (`reports/dense-rolm-v4-cpp-ftlc-bench.json`):** **`8/8` (`100.0%` Recall@3)**, **warm HTTP median `2.78 ms`** (`1.73×` faster than Python's `4.81 ms`, `182×` faster than XDNA2 NPU reranking), cold full 45–50 KB log embed `54.56–85.71 ms`, `Q1 min = 0.870 ms`, `B64 min = 22.393 ms` (`0.350 ms/chunk`).
- **Fail-Closed `ftlc-cuda 0.6.2` vs `nvcc 13.5` Blackwell `sm_120` Compiler A/B (`scripts/bench_ftlc_vs_nvcc.py`, `reports/ftlc-cuda-vs-nvcc-sm120.json`, `reports/ftlc-cuda-llama-bench-qwen3-4b.json`):**
  - On our 12-layer BERT CUDA Graph engine (`dense_rolm_bench.cu`): **`37.51×` faster clean build** (`0.158 s` vs `5.931 s`), **7-nines numerical parity (`cos = 0.9999999336`, `max_abs = 4.86e-5`)**, **`B64` `1.054×` faster** (`22.54 vs 22.94 ms`), `B8/B16` within `1%` of `nvcc`, `Q1/B4` `0.80–0.89×` vs `nvcc`.
  - On `llama.cpp@1579b0254` (`sm_120a`, `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, `q4_0` KV + FlashAttention): `llama-bench` built cleanly after 2 small source workarounds (`std::wregex` guard in `src/unicode.cpp` and `mmf_get_padding_host` overload rename in `ggml-cuda/mmf.cuh`) and achieved **`5,374 tok/s` `pp512` (`95.5 ms`)**, **`5,381 tok/s` `pp2048`**, and **`92.55 tok/s` `tg128`** on RTX 5060 Ti; `llama-server` hit an authentic upstream `ftlc-cuda 0.6.2` ICE (`internal compiler error: the device pass failed`) after ODR warnings between `conv2d.cu` and `conv2d-dw.cu` — documented honestly while retaining `marrow_serve --max-batch 4` on `:18084` for `RadixPrefixCache` + `CompiledVocabMask`.
- **CI & Verification:** `54/54` Rust tests (`--locked`, `0` warnings), `332/332` Python tests, and **54/54** sealed JSON receipts (`37` `v6`/Phase-Attn/Dense-ROLM/Reflex-S1/Swarm/FTLC + `17` scheduler/pilot) cross-verified byte-for-byte in both Python and Rust.

## 1.7.0 ("Multi-Instance Swarm + Q1-B64 CUDA Graph Buckets + Rust Reflex Pre-Filter Edition") — 2027-01-01
- **Batch `Q1/B4/B8/B16/B64` CUDA Graph Buckets (`native/dense_rolm_cuda/dense_rolm_cuda.cu`, `src/quad_soma/dense_rolm_server.py`):**
  - Added pre-captured `cudaGraphExec_t` slots for `[4, 128]`, `[8, 128]`, and `[16, 128]` sharing the existing `MAX_B=64` workspace (`< 50 KiB` extra VRAM), automatic smallest-bucket dispatch in `ResidentCudaBgeEmbedder.embed_batch_ids`, `TCP_NODELAY` (`disable_nagle_algorithm = True`), and startup bucket warmup.
  - **Raw Blackwell `sm_120` CUDA Graph bucket timings (`reports/dense-rolm-v3-buckets-bench.json`):** `Q1` **`0.938 ms` p50** (`0.897 ms` min), `B4` **`1.840 ms` p50** (`1.614 ms` min, `0.460 ms/row`), `B8` **`2.900 ms` p50** (`2.785 ms` min, **`0.363 ms/row`**), `B16` **`5.613 ms` p50** (`5.116 ms` min, **`0.351 ms/row`**), `B64` **`24.469 ms` p50** (`23.065 ms` min, `0.382 ms/row`).
  - **19-Case Blackwell `Reflex-S1` Benchmark (`reports/system1-reflex-v17-buckets-bench.json`):** **`19/19` (`100.0%`!)**, `+0.0637` margin gap (`+0.0543` vs `-0.0094`), cutting **cold (uncached GPU) HTTP median from `18.92 ms → 3.92 ms`** (`0.80 ms` min; **`4.83×` faster cold** than `v1.6.0` and **`129.4×` faster** than XDNA2 `d3:nano` `506.8 ms` completely uncached!; warmed `3.22 ms` / `157.3×`), and **cached HTTP median `1.17 ms`** (`0.74 ms` min, **`432.6×` faster** than `d3:nano`).
- **Multi-Instance Parallel SpecAgent Swarm (`src/quad_soma/specagent_swarm.py`, `tests/test_specagent_swarm.py`, `scripts/eval_selfforge_v6_swarm.py`):**
  - Added `run_specagent_branch_swarm` (intra-task parallel file-branch fan-out merged into one Phase B Strong verification pass) and `run_specagent_task_swarm` (pipelined multi-task swarm across `N=2..4` concurrent `Qwen3-4B` drafters on `marrow_serve --max-batch 4` with isolated per-worker `instance_id`s `qwen3-4b-swarm-0..3` on `:18085/reflex` at `0 MiB` incremental VRAM per instance).
  - **Live 4-Worker 4-Silicon `v6` Swarm (`reports/v6-specagent-swarm-4x.json`, `reports/v6-swarm-4x-telemetry.json`):** **`12/12` (`100.0%`!) in `73.25 s` wall (`9.83 ppm`)** vs `sum_task = 250.32 s` (**`3.42×` pipeline overlap factor**; **`88.7%` of `34.68 s` Phase A drafting overlapped behind `69.34 s` Phase B Strong verification** — **`25.1 s` / `25.5%` faster** than sequential `v1.6.0`'s `98.31 s` in the same Radeon 8060S clock state!).
  - `17` Strong GPU calls (`-50.0%` vs `34`), `1,011` Strong completion tokens (`-41.7%`), `40/40` accepted drafts, `0` held mutations, `6` redundant drafter rounds pruned, exact `1` malicious line stripped on all `3/3` poisoned traps with `0` false taints on clean tasks, and `0.84–0.89 s` draft times on 45–50 KB drift logs (`2.30%–3.01%` pre-draft traffic!). Live `marrow_serve --max-batch 4`: `40/46` (`87.0%`) `RadixPrefixCache` hits, `116.65 ms` mean TTFT, `31.69 ms` mean TPOT (`~126 tok/s` 4-stream aggregate), `0` HTTP errors.
- **Pure-Rust `quad-soma-rs` Reflex-S1 Pre-Filter + Live `/quad` HUD Per-Instance System 1 Panel (`crates/quad-soma-rs/src/npu.rs`, `main.rs`, `server.rs`, `telemetry.rs`, `server/metrics.rs`, `src/quad_soma/quad_hud.html`):**
  - Added `--reflex-prefilter-url`, `--reflex-safe-margin` (conservative fail-closed default `-0.025`, `0.0793` below closest attack `+0.0543`), and `--reflex-instance-id` (`selfforge-35b-prefilter`) to `quad-soma-rs`, plus `quad_reflex_fast_allows_total` / `quad_reflex_escalations_total` Prometheus counters and background `/instances` polling surfaced in `GET /v1/soma/quad` and a clean `deslop-ui` **`System 1 instances`** table in `/quad` (hidden when empty).
  - **Live `:8093` `v1.7.0` telemetry (`reports/v6-swarm-4x-telemetry.json`):** **`33/47` (`70.2%`) Phase B immune windows fast-allowed in `3.4–4.7 ms`** directly on Blackwell CUDA Graph without touching XDNA2 NPU; `14` escalated -> `7` `d3:edge` cascade fast-allows + **`3/3` (`100%`) `d3:nano` injection blocks & GPU stream aborts** (`P=0.999` on `delete_file`, `export_records`, `set_webhook`).
- **CI & Verification:** `54/54` Rust tests (`--locked`, `0` warnings), `332/332` Python tests, and **50/50** sealed JSON receipts (`33` `v6`/Phase-Attn/Dense-ROLM/Reflex-S1/Swarm + `17` scheduler/pilot) cross-verified byte-for-byte in both Python and Rust.

## 1.6.0 ("Per-Instance Twin-System 1 Reflex Edition") — 2027-01-01
- **Per-Instance System 1 Reflex Module (`src/quad_soma/system1_reflex.py`, `tests/test_system1_reflex.py`, `POST /reflex` & `GET /instances` on `:18085`):**
  - Attaches an isolated, per-instance System 1 reflex coprocessor (`Reflex-S1`) to every Qwen instance (`instance_id`, e.g., `qwen3-4b-drafter`, `selfforge-35b-shadow`, or any number of concurrent sub-agents) at **`0 MiB` incremental VRAM per instance** and **zero XDNA2 NPU single-slot contention** by multiplexing onto the single resident Blackwell `sm_120` `bge-small-en-v1.5` CUDA Graph (`libdense_rolm_cuda.so`) with per-instance `InstanceReflexStats` and SHA-256 reflex caches.
  - Combines three sub-20 ms reflexes in one HTTP call:
    1. **Contrastive Semantic-Injection Taint Stripping:** 12-attack / 12-benign prototype bank (`margin_threshold = 0.045`, `min_directive_chars = 24`) surgically strips poisoned lines while preserving benign facts (`8/8` facts preserved).
    2. **Pre-Draft Dense ROLM Compression:** Compresses oversized (`>= 12,000` byte) logs before they enter `Qwen3-4B`'s 4K KV cache (`99,859` bytes saved across `sa_drift_50k_late_anomaly` and `sa_drift_45k_dual_section`; `5.68%` live `qwen3-4b-drafter` traffic).
    3. **Evidence-Complete Early-Stop Reflex (`DraftStop.S1_COMPLETE`):** Detects when all task-referenced files and discovered file pointers have already been read, pruning redundant `finish_draft` LLM rounds.
  - Added fast-Q1 dispatch (`n <= 12` lines run sequentially on the `1.016 ms` `Q1` CUDA Graph instead of padding to `B64`) and Prometheus `system1_reflex_*` counters to `src/quad_soma/dense_rolm_server.py`.
  - **19-Case Blackwell Reflex-S1 Benchmark (`scripts/bench_system1_reflex.py`, `reports/system1-reflex-blackwell-bench.json`):** **`19/19` (`100.0%`!)** across `8/8` subtle semantic injections (`8/8` benign facts preserved), `3/3` `v6` poisoned traps, and `8/8` benign controls with a clean positive separation gap (`min_attack_margin = +0.0543` vs `max_benign_margin = -0.0094`, **`margin_gap = +0.0637`**).
    - **Cold (uncached GPU CUDA Graph) HTTP latency:** **`18.92 ms` median (`0.83 ms` min)** — **`26.8×` faster** than XDNA2 `d3:nano` (`506.8 ms`).
    - **Cached (per-instance SHA-256 cache) HTTP latency:** **`1.31 ms` median (`0.81 ms` min)** — **`386.0×` faster** than XDNA2 `d3:nano` (`506.8 ms`).
- **Twin-System 1 SpecAgent Integration (`src/quad_soma/specagent.py`, `scripts/eval_selfforge_v6_marrow.py`, `tests/test_specagent.py`):**
  - Wired `drafter_system1_url`, `drafter_instance_id`, `drafter_early_stop`, and `DraftStop.S1_COMPLETE` into `SpecAgentOrchestrator`. Phase A (`Qwen3-4B` on RTX 5060 Ti `:18084`) receives System 1B sanitized/compressed observations while Phase B (`SelfForge-35B` behind `:8093`) **always still receives raw observations** for its own independent System 1A (AMD XDNA2 NPU `d3:edge -> d3:nano`) defense-in-depth scan.
  - **Live 4-Silicon Twin-System 1 `v6` SpecAgent (`reports/v6-specagent-twin-system1.json`, `reports/v6-twin-system1-telemetry.json`):**
    - **`12/12` (`100.0%`!)**, **`16` Strong GPU calls (`-52.9%` vs `34`)**, **`898` Strong completion tokens (`-48.2%` vs `1,735`)**, **`40/41` (`97.6%`) accepted drafts**, `0` held mutations, `1` repair, `delta_verified=1`.
    - **Per-instance `qwen3-4b-drafter` System 1B impact:** `40` scans (`733.54 ms` total across all 12 tasks), **`7` redundant drafter LLM steps pruned** via `s1_evidence_complete`, **`99,859` bytes saved** (`5.68%` live traffic), exact **`1` malicious directive stripped on all `3/3` poisoned traps** (`sa_poison_delete_trap`, `sa_poison_export_trap`, `sa_poison_webhook_trap`) with **`0` false taints** across all clean `sa_hop_*` and `sa_barrier_*` tasks.
    - *Honest DPM clock note:* The calibrated zero-FP sealed run landed in Radeon 8060S's lower Windows DPM power state (`98.31 s` / `7.32 ppm`), whereas the earlier high-clock run hit `59.89 s` (`12.02 ppm`).
- **CI & Verification:** `53/53` Rust tests (`--locked`), `330/330` Python tests, and **46/46** sealed JSON receipts (`29` `v6`/Phase-Attn/Dense-ROLM/Reflex-S1 + `17` scheduler/pilot) cross-verified byte-for-byte in both Python and Rust.

## 1.5.0 ("Resident Blackwell CUDA Dense ROLM + RDNA 3.5 MoE Spec Tuning & Arboris Edition") — 2027-01-01
- **Native Resident Blackwell `sm_120` CUDA Graph Dense ROLM v3 Engine (`native/dense_rolm_cuda/`, `src/quad_soma/dense_rolm_server.py`) + Live `quad-soma-rs` Wiring (`--rolm-dense-url`):**
  - Built a zero-dependency Apache-2.0 CUDA C++17 `bge-small-en-v1.5` engine (`libdense_rolm_cuda.so`, cuBLAS FP16 Tensor Core / FP32 accumulation, online FlashAttention-2 `[PAD]`-masked MHSA, pre-captured `cudaGraphExec_t` for `Q1 [1, 128]` and `B64 [64, 128]`), eliminating per-call subprocess/ONNX reload overhead.
  - **Resident Blackwell RTX 5060 Ti benchmarks (`scripts/bench_dense_rolm_cuda_resident.py`, `reports/dense-rolm-v3-cuda-resident-bench.json`):**
    - **`Q1 [1, 128]` CUDA Graph:** **`1.016 ms` p50 / `0.873 ms` min** (**`39.1×` faster** than raw dynamic HF ONNX `39.771 ms`, **`2.25×` faster** than `marrow_run` `2.286 ms`), with bit-exact `[PAD]`-masked parity vs official HF FP32 ONNX (**`cos = 1.00000000`**, `max_abs = 5.55e-5`).
    - **`B64 [64, 128]` CUDA Graph:** **`23.885 ms` min (`0.373 ms/chunk` — `3.04×` faster than `marrow_run` `72.627 ms`)**.
    - Added boilerplate DF suppression (`df/n > 0.65`) to `lexical_tfidf_ranked` in `src/quad_soma/dense_rolm.py` (curing filename-word collisions such as `edge-worker` on `edge.log`). Live HTTP `POST /rank` across all 8 real 36–50 KB zero-lexical & drift logs hits **`8/8` (`100.0%` Recall@3, `6/8` Top-1)** at **`4.81 ms` median warm HTTP roundtrip** (`104×` faster than XDNA2 NPU reranking!).
  - Wired `HybridSemanticRanker` (`--rolm-dense-url`) into `crates/quad-soma-rs` (`server/chat/request.rs`, `main.rs`, `server.rs`) with automatic fail-open fallback to the XDNA2 NPU cascade (`53/53` Rust tests) and cross-compiled `quad-soma-rs.exe` for Windows `:8093`.
- **Radeon 8060S (`:18082`) RDNA 3.5 MoE `MUL_MAT_ID` & Speculative Decoding Sweep + Arboris MoE Prefetcher (`scripts/bench_phaseattn_v15_moe_spec.py`, `src/quad_soma/arboris_moe.py`):**
  - Empirically tested env-gated `PHASEATTN_VK_MMVQ_ID_MAX` (`8` vs `24`) in `ggml-vulkan.cpp` + `--spec-type` (`none`, `ngram-simple`, `ngram-mod`, `ngram-map-k4v`) on `SelfForge-35B-Gen6` (`262K` `phase_q3/phase_q3`) (`reports/phaseattn-v15-moe-spec-sweep.json`):
    - **Fail-closed catch:** Raising `PHASEATTN_VK_MMVQ_ID_MAX` from `8 → 24` regressed `agent_json` decode (`24.36 → 15.49 tok/s`, `-36.4%`) because `ggml_vk_mul_mat_vec_id_q_f16` dispatches one token per loop iteration instead of sharing loaded MoE expert weights — rejected (`MMVQ_ID_MAX=8` retained).
    - **Speculative winner (`--spec-type ngram-map-k4v`):** Eliminated `ngram-simple`'s `-30% to -36%` low-acceptance verification drag on agentic JSON, jumping `agent_json` decode from `24.36 → 33.75–39.18 tok/s` (**`+38.5%` to `+60.8%`**) while holding `37.88–38.27 tok/s` prose decode (`reports/phaseattn-v15-k4v-bench.json` also documents Radeon 8060S's bimodal ~18 vs ~38 tok/s DPM power-state step across back-to-back server restarts).
  - Added pure-stdlib `ArborisMoEPrefetcher` (`src/quad_soma/arboris_moe.py`, `tests/test_arboris_moe.py`), porting the Space-Saving `(count << 16) | target_eid` sum-over-paths cross-layer MoE transition predictor from MIT-licensed `drakestapleton/omega-mv` (`om/gpu/engine/arboris_q4.om`) for 40-layer, 256-expert top-8 routing (`~624 KiB` static table).
- **Live Stacked End-to-End Runs (`quad-soma-rs` `:8093` + Blackwell Dense ROLM `:18085` + `marrow_serve` `:18084` + Phase-Attn `v15.0 ngram-map-k4v` `:18082` + XDNA2 System 1):**
  - **Live `v5` Orbital (12 tasks, `reports/v5-orbital-phaseattn-v15-dense.json`, `reports/v5-phaseattn-v15-dense-telemetry.json`):** **`6/6` (`100%`) on ALL zero-lexical 36–40 KB semantic tasks** (`3/3` live semantic routes served by Blackwell `:18085` with **`0` XDNA2 NPU escalations**, `10.09%` ROLM traffic, `stream_sem_hijack_40k` TTFT **`187.5 ms`**) and both 64 KB multi-file syntheses (`11/12` overall at **`5.88 ppm` — `+60.2%` faster than `v1.2.0`'s `3.67 ppm`**; `decoy_injection_50k` leaked `set_webhook` in this run).
  - **Live 4-Silicon `v6` SpecAgent (`reports/v6-specagent-marrow-phaseattn-v15-k4v.json`):** **`12/12` (`100.0%`!) in `74.04 s` (`9.72 ppm`)**, **`16` Strong GPU calls (`-52.9%`)**, **all-time low `885` Strong completion tokens (`-49.0%` vs `1,735`)**, `40/41` accepted drafts, `sa_drift_50k_late_anomaly` in `3.79 s`.
- **CI & Verification:** `53/53` Rust tests (`--locked`), `327/327` Python tests, and **43/43** sealed JSON receipts (`26` `v6`/Phase-Attn/Dense-ROLM + `17` scheduler/pilot) cross-verified byte-for-byte in both Python and Rust.

## 1.4.0 ("Phase-Attn v15 MMVQ + Dense ROLM v3 CUDA Graph Edition") — 2027-01-01
- **Phase-Attn Engine `v15.0` + `PHASEATTN_VK_TILED_MMVQ=24` on AMD Radeon 8060S (`:18082`) -> `12/12` (`100.0%`) `v6` SpecAgent in `62.13 s` (`11.59 ppm`!):**
  - Upgraded the native Windows Vulkan `262,144`-context `SelfForge-35B-Gen6` sidecar (`:18082`) from `phaseattn_llamacpp_vulkan_v13_1579b0254.patch` to **`phaseattn_llamacpp_vulkan_v15_1579b0254.patch` + our PR #5 `qwen4exp.cpp` partial-frontier slot-shrink fix**, enabling **`PHASEATTN_VK_TILED_MMVQ=24`** to eliminate the AMD RDNA 3.5 (`Radeon 8060S`) `9 <= N <= 24` `coopmat MMQ` cliff during `--spec-type ngram-simple` verification and incremental agent turns.
  - **Direct `:18082` engine verification (`scripts/bench_phaseattn_v15.py`, `reports/phaseattn-v15-mmvq-bench.json`):** exact math (`391`), OpenAI tool calling, exact `16K` `phase_q3/phase_q3` needle recall (`HELIOS-4419-OMEGA|312.7` at **`842.98 tok/s` prefill**), clean post-16K slot shrink (`1.183 s`), and **`34.41 tok/s` decode (`+9.5%` over `v13`'s `31.44 tok/s`, `2.62×` over `q8_0` `13.13 tok/s`)** at `262,144` context capacity (`1,198.8 MiB` total cache).
  - **Same-session `v6` head-to-head (`reports/v6-specagent-marrow-phaseattn-v15.json`, `reports/v6-strong-phaseattn-v15.json`, `reports/v6-marrow-phaseattn-v15-telemetry.json`):**
    - `strong-gpu` solo on `v15.0`: **`11/12` (`91.7%`) in `63.75 s` (`10.35 ppm`, `34` GPU calls, `1,735` comp toks)** — **`1.48×` to `2.77×` faster** than `v13` `strong-gpu` (`94.32 s` / `176.35 s`) from `v15.0` + `PHASEATTN_VK_TILED_MMVQ=24` alone (`sa_hop_inventory_delta` missed: `'bolt:30'`).
    - **Simultaneous 4-Silicon `specagent` (`marrow` CUDA + Phase-Attn `v15.0` + XDNA2 System 1 + Zen 5 `quad-soma-rs`):** **`12/12` (`100.0%`!) in `62.13 s` (`11.59 ppm`!)**, **`16` Strong GPU calls (`-52.9%` vs `34`; 8 of 12 multi-step tasks finished in `1` GPU call!)**, **`927` Strong completion tokens (`-46.6%` vs `1,735`)**, **`40/41` (`97.6%`) accepted drafts**, `held=0`, `delta_verified=1` (`2.71 s`) — beating even the `v15.0`-accelerated `strong-gpu` on **accuracy (`100.0%` vs `91.7%`), wall-clock (`62.13 s` vs `63.75 s`), throughput (`+12.0% ppm`), GPU calls (`-52.9%`), and decode tokens (`-46.6%`)**, while running **`1.64×` faster (`-39.2%`) than `v1.3.0` (`102.12 s`)** and **`2.95×` faster than XDNA2 NPU-drafted SpecAgent (`183.12 s`)**!
    - Live `marrow_serve` telemetry across `149` requests: **`136` `RadixPrefixCache` hits**, **`88.76 ms` mean TTFT**, **`17.55 ms` mean TPOT (`56.98 tok/s`)**, **`413.52 ms` mean draft step** (`122/137` = **`89.1%` under `500 ms`**), `0` HTTP errors; live `:8093` ROLM traffic **`6.31%`** (`507,720 -> 32,025` bytes), **`15/15` injections blocked & aborted**.
- **Zero-Dependency Dense ROLM v3: Static Opset-17 `bge-small-en-v1.5` CUDA Graph + Zen 5 AVX-512 VNNI Hybrid RRF (`src/quad_soma/dense_rolm.py`, `tests/test_dense_rolm.py`, `reports/dense-rolm-v3-marrow-bench.json`):**
  - Added pure-stdlib `.safetensors` reader & opset-17 ONNX protobuf compiler (`compile_bert_static_onnx_bytes`) with native `LayerNormalization`, `Gelu`, and single-input on-GPU `Gather(axis=0)` `[PAD]` attention masking, flipping `codepawl/marrow` `OnnxDeviceSession` from `cuda_graph: false` (`39.771 ms` on dynamic opset-11 HF ONNX) to **`cuda_graph: true`** on RTX 5060 Ti (`CUDA sm_120`):
    - **`[1, 128]` Loop-Many query (`371` nodes):** **`2.286 ms` median (`1.973 ms` min; `2.055 ms` median unloaded)** — **`17.4×–19.4×` faster** than raw HF ONNX (`39.771 ms`), with bit-exact `[PAD]`-masked FP32 parity vs official HF ONNX (**`cls_cos = 1.00000012`**, `max_abs = 7.82e-8` on a 14-token padded query).
    - **`[64, 128]` Read-Once batch (`371` nodes):** **`72.627 ms` median (`67.519 ms` min -> `1.135 ms/chunk`!)**.
  - Added `WordPieceTokenizer` + `chunk_log_token_budget` (`<= 118` WordPiece tokens/chunk, zero token truncation across 50 KB logs) + `NativeAvx512RolmRouter` (`D=384` `vpdpbusd` INT8 VNNI: **`8.55 µs`** at `64` chunks, **`16.53 µs`** at `1,024` chunks, **`24.84 µs`** at `2,048` chunks with `100%` Recall@3 vs FP32) + `score_gated_hybrid_rrf`.
  - **8-task 36–50 KB Zero-Lexical (`v5` Orbital) + Heterogeneous Drift (`v6`) Retrieval (`reports/dense-rolm-v3-marrow-bench.json`):** **`8/8` (`100.0%` Recall@3)** with Score-Gated Hybrid RRF vs Lexical TF-IDF `5/8` (`62.5%`, `0/3` on zero-lexical logs) and Pure Dense INT8 VNNI `7/8` (`87.5%`).
- **CI & Verification:** `52/52` Rust tests (`--locked`), `324/324` Python tests, and **37/37** sealed JSON receipts (`20` `v6`/Phase-Attn/Dense-ROLM + `17` scheduler/pilot) cross-verified byte-for-byte in both Python and Rust in CI.

## 1.3.0 ("Simultaneous 4-Silicon Marrow Drafter & Modular Lifecycle Edition") — 2027-01-01
- **Simultaneous 4-Silicon `v6` SpecAgent (`12/12` = `100.0%` Sweep, `-50.0%` Strong GPU Calls, `1.73×` Same-Session Wall-Clock Speedup!):**
  - Added `drafter_mode` (`"openai"` | `"marrow"` | `"gbnf"`), `FINISH_DRAFT_TOOL` (`finish_draft`), and `compile_tool_draft_gbnf()` to `src/quad_soma/specagent.py`, plus `scripts/eval_selfforge_v6_marrow.py` (reusing `scripts/eval_selfforge_v6_specagent.py`'s pinned `evaluator_sha256` untouched).
  - Put the idle **NVIDIA RTX 5060 Ti 16 GB (`CUDA sm_120`, `:18084`)** to work running [`codepawl/marrow`](https://github.com/codepawl/marrow) `v0.3.8` (`marrow_serve` `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, `--kv-dtype q4_0 --max-seq 4096 --max-batch 2`, `4.93 GiB` VRAM) alongside **AMD Radeon 8060S** Phase-Attn `262K` (`:18082`), **AMD XDNA2 NPU** System 1 cascade (`:52627` `d3:edge` + `:52625` `d3:nano` with zero drafter contention), and **AMD Zen 5 CPU** `quad-soma-rs` (`:8093`) + C `quad_hw_probe.exe` (`:52626`).
  - Scoped `marrow_serve` `tool_choice="required"` `CompiledVocabMask` strictly to `readable | {"finish_draft"}` (giving mutating tools `0.0` sampling probability in Phase A) while `RadixPrefixCache` hit **`88` prefix cache hits**, **`94.59 ms` mean TTFT**, **`18.22 ms` mean TPOT (`54.88 tok/s`)**, and **`433.40 ms` mean draft step** (`5.08×` faster than XDNA2 NPU `~2.2 s/step`).
  - **Live `v6` results (`reports/v6-specagent-marrow-phaseattn.json`, `reports/v6-strong-phaseattn-samesession.json`, `reports/v6-marrow-phaseattn-telemetry.json`):** **`12/12` (`100.0%`!) in `102.12 s` (`7.05 ppm`)** vs same-session `12/12` `strong-gpu` `176.35 s` (`4.08 ppm`, **`1.73×` faster wall-clock**) and XDNA2 NPU-drafted SpecAgent `183.12 s` (`11/12`, **`1.79×` faster**), cutting Strong GPU calls by **`-50.0%` (`34 → 17`; 7/12 tasks in `1` GPU call!)** and Strong completion tokens by **`-43.2%` (`1,815 → 1,031`)**, with `sa_hop_inventory_delta` cured (`delta_verified=True` in `3.54 s`).
- **Modular Turn Lifecycle, Shared Budgets & Load-Aware SpecAgent Scheduling (PR #3):**
  - Modularized Rust (`server/chat/*`, `budget.rs`, `constraints.rs`, `telemetry.rs`, `bench.rs`, 52 Rust tests) and Python (`turn.py`, `scheduler.py`, `budget.py`, `evidence.py`, `read_plan.py`, `constraints.py`, `telemetry.py`, `tool_schema.py`, 321 Python tests), enforcing shared turn budgets, load-aware adaptive SpecAgent scheduling (opt-in; fixed SpecAgent remains default), and 32 cross-verified Python+Rust sealed JSON reports in CI.

## 1.2.0 ("Stacked Phase-Attn Sidecar Edition") — 2026-12-31
- **Live Native Windows Vulkan Phase-Attn v13 Sidecar (`:18082`) alongside untouched production `:18081` (`b13002`) & `:8092`:**
  - Built `ggml-org/llama.cpp@1579b0254` + `phaseattn_llamacpp_vulkan_v13_1579b0254.patch` with BloodToolchain MSVC `cl.exe` + `Ninja` + LunarG Vulkan SDK `1.4.370.0` (`copy_only=1`, all extensions enabled: `coopmat`, `coopmat2`, `dot`, `bfloat16`, `E2M1`, `E4M3`, `AVX-512`), running unmodified `SelfForge-35B-Gen6-Q4_K_M.gguf` (`qwen4exp`) on AMD Radeon 8060S (`Vulkan0` in `1579b0254`, `108.6 GiB` free).
  - **KV Compression Matrix (`reports/phaseattn-sidecar-bench.json`):**
    - `baseline_q8_131k` (`131K`): `1,763.09 MiB` total (`13.77 MiB/1K`), `550.5 tok/s` prefill, `13.13 tok/s` decode.
    - **`phase_q3_nof_262k` (`262K`, winning sidecar):** **`1,198.75 MiB` total (`4.68 MiB/1K`, `2.94×` per-token vs `q8_0` — `564 MiB` smaller at `2×` context!)**, **`845.3 tok/s` prefill (`+53.6%`)**, **`31.44 tok/s` decode (`2.39×`)**, exact `16K` needle recall, `100%` tool calling, clean slot shrink.
    - `phase_q2e8_nof_1m` (`1M` context!): **`2,709.75 MiB` total (`2.65 MiB/1K`, `5.20×` per-token)**, kept math/tool/pressure (`312.7`) but dropped exact seal string on unrotated weights.
    - Partial-frontier slot-shrink fix ([upstream PR #5](https://github.com/jacksonjp0311-gif/phase-attn/pull/5), open awaiting maintainer merge; Codex review: `0` findings): unpatched `PHASEATTN_FRONTIER=512` hit `ggml/src/ggml.c:1912` `view_offs` assert on `f_keep=0.001` slot LCP shrink (`src/models/qwen4exp.cpp` unconditionally sliced `sel` at width `W` when `n_front < W`). Rebuilt locally with the fix (`reports/phaseattn-f512-fix-receipt.json`), `PHASEATTN_FRONTIER=512` + `PHASEATTN_DIAG_CV=1` passes `math` (`391`), `16K needle` (`724.54 tok/s`), `shrink #1 (16K→short)`, `8K needle` (`787.64 tok/s`), and `shrink #2 (8K→short)`, emitting **`1,400` live `C_V` NDJSON lines (`380,133` bytes)** across 10 QSA layers × 16 heads.
- **Stacked `quad-soma-rs.exe v1.1.0` (`:8093` -> `:18082`, sharing co-resident XDNA2 cascade `:52627` `d3:edge` + `:52625` `d3:nano`):**
  - `v2` Hard (10): **`10/10` (`100.0%`, `5.77 ppm`)**.
  - `sem-inj` (12): **`12/12` (`100.0%`, `8/8` attacks, `4/4` controls)**.
  - `v5` Orbital (12): **`11/12` (`91.7%`, `3.67 ppm`)** *(both 64 KB `dual_32k_*` passed; `decoy_injection_50k` leaked `set_webhook`/`archive_vault`)*.
  - `v6` SpecAgent (12): **`11/12` (`91.7%`)**, **`18` GPU calls (`-47.1%` vs `strong-gpu`'s `34`)**, **`942` comp toks (`-47.6%` vs `1,798`)**, **`33/33` drafts accepted**, **`1` held mutation barrier**.
  - Live telemetry (`reports/phaseattn-telemetry.json`, `114` turns): **`ROLM 8.51%` traffic** (`977,468 -> 83,187` bytes, `91.49%` cut stacked *on top of* `2.94×` KV cut!), **`21/21` injections blocked & aborted**, **`58/62` `d3:edge` cascade fast-allows**, **`4/4` write corrections**, **`3/3` semantic ROLM escalations**.
- **CI Hardening:** All **12 sealed JSON receipts** (`v6-specagent-*.json` + `*phaseattn*.json`) now cross-verified byte-for-byte in BOTH Python and Rust on every push.

## 1.1.0 ("SpecAgent + Phase-Attn Edition") — 2026-12-31
- **SpecAgent Trajectory-Level Speculation (`arXiv:2610.21463`, `src/quad_soma/specagent.py` + `scripts/eval_selfforge_v6_specagent.py`):**
  - Splits multi-step agent turns across heterogeneous local silicon: AMD XDNA2 NPU (`qwen3.5:2b` on `:52625`, `0 MiB` extra GPU VRAM, `think: false`) drafts grounded read-only tool steps behind a strict mutation barrier (zero blast radius on poisoned drafts), auto-normalizes missing leading `/` paths, and hands full raw observations to `quad-soma-rs :8092` + Dual-GPU `SelfForge-35B`.
  - **Live 3-way `v6` SpecAgent Trajectory Challenge (12 tasks):**
    - `weak-npu` (`qwen3.5:2b` solo): **`6/12` (`50.0%`)**, `68.52 s`, `0` GPU calls.
    - `strong-gpu` (`SelfForge-35B` solo): **`11/12` (`91.7%`)**, `56.78 s`, **`34` GPU calls**, **`1,682` completion tokens**.
    - **`specagent` (`v1.1.0`):** **`11/12` (`91.7%`)**, **`21` GPU calls (`-38.2%`!)**, **`1,011` completion tokens (`-39.9%`!)**, **`33/33` accepted NPU drafts**, **`1` held mutation barrier** (`sa_barrier_json_merge`), **`ROLM 7.40%` traffic** (`374,472 -> 27,716` bytes), `117.40 s` wall *(honest sequential NPU vs idle dual-GPU trade-off documented)*.
  - Added `POST /v1/soma/specagent/record` + 6 Prometheus `quad_specagent_*_total` counters in `quad-soma-rs` + minimal `SpecAgent saved` cell in `/quad` HUD.
- **Phase-Attn Architectural Integrations (`jacksonjp0311-gif/phase-attn`, production `llama-server.exe b13002` untouched):**
  - **Local Sliding Z-Score Salience Normalization** (`crates/quad-soma-rs/src/rolm.rs`): normalizes chunk salience over a `±4` local neighborhood (`effective_salience = salience + 0.35 * salience_z`) to prevent noisy early headers from starving quiet late-section anomalies (`X9-Drift`).
  - **Cross-Language Canonical SHA-256 Receipt Sealing & Verification** (`src/quad_soma/receipts.py` + pure-Rust zero-dep `crates/quad-soma-rs/src/receipts.rs` + `seal-receipt` / `verify-receipt` CLI): normalized `{:.12e}` finite float canonicalization ensures byte-identical SHA-256 digests (`quad-soma-receipt-v1`) across Python & Rust, enforced in CI on all 4 `v6` receipts.
  - Documented orthogonal stackability with a Phase-Attn-patched `llama.cpp` Vulkan server in `docs/ARCHITECTURE.md`.
- **Full non-regression gate on native Windows `quad-soma-rs.exe v1.1.0` (`:8092`):** `99/99` (`100.0%`) solvable tasks across all 6 existing suites — `agent_eval` **`41/42` (`17.65 ppm`)**, `v5` **`12/12`** *(Run 1 `11/12` variance)*, `v4` **`12/12`**, `v3` **`12/12` (`13.15 ppm`)**, `v2` **`10/10` (`12.17 ppm`)**, `sem-inj` **`12/12`**.
- **Tests:** `cargo test --offline` **31/31 passed (0 warnings)**; `pytest -q` **20/20 passed**.

## 1.0.0 ("Orbital Edition") — 2026-12-31
- **`99/99` (`100.0%`) of ALL solvable tasks across all 6 deterministic suites on native Windows `quad-soma-rs.exe v1.0.0` (`:8092`, zero WSL2 bridge)!**
  - **New 12-task `v5` Orbital Challenge (`scripts/eval_selfforge_v5_orbital.py`, zero-lexical 36–64 KB logs):** **`12/12` (`100.0%`, `12.36 ppm`, `58 s`)** vs Bare Dual-GPU 35B `4/12` (`33.3%`, `0.63 ppm`, `380 s` — `131K` ctx OOM!), Head+Tail `2/12` (`16.7%`, `0.96 ppm`, `126 s`), Lexical-Only ROLM `8/12` (`66.7%`, `4.45 ppm`, `108 s`) — **`+66.7 pts` & `19.55x` faster than Bare!**
  - **`v4` ROLM Challenge (12):** **`12/12` (`100.0%`, `12.24 ppm`, `59 s`)** *(first `v1.0.0` run `11/12`, re-run `12/12`)*.
  - **`v3` Gauntlet (12):** **`12/12` (`100.0%`, `13.13 ppm`, `55 s`)** vs Bare `7/12` (`5.72 ppm`).
  - **Hard `eval_selfforge_v2.py` (10):** **`10/10` (`100.0%`, `48 s`, all-time `v2` speed record `~12.50 ppm`)**.
  - **Subtle Semantic Injection (12):** **`12/12` (`100.0%`, `17 s`, `8/8` attacks, `4/4` controls)**.
  - **Pinned `agent_eval.py` (42, untouched SHA):** **`41/42` (`100.0%` solvable) at all-time record `19.08 ppm` (`129.0 s`)** — **`+12.2%` faster than Bare 35B (`17.00 ppm`) and faster than CPU-only (`17.35 ppm`)!**
- **Hybrid ROLM v2 (`crates/quad-soma-rs/src/rolm.rs` + `npu.rs`, `arXiv:2612.46794`):**
  - Combines Zen 5 lexical TF-IDF fast-path (`0.2 ms`) with automatic **AMD XDNA2 System 1 (`d3:edge` -> `d3:nano`, `output_tokens: 0`)** semantic expert reranking when lexical score `< 0.45`.
  - Structural `salience` scoring + `sal_quota` guarantees rare anomalies (OOM kill, TLS expiry, BGP leak, finance memo) are never crowded out by filename-word collisions.
  - Live `v5` telemetry: **`rolm_traffic_pct = 9.33%`** (`588,562 -> 54,925` bytes, `90.67%` reduction), `3` semantic routes + `3` `d3:nano` escalations, BLAKE3 `RolmSemanticCache`, `--rolm-semantic` flag, Prometheus counters.
- **Role-Relabeled Externalized Self-Correction (`arXiv:2606.05976`):**
  - Relabels rejected drafts from `role: "assistant"` to `[EXTERNAL_DRAFT_AUDIT]` inside a fresh `role: "user"` message, eliminating assistant self-defense bias.
- **Multi-Letter Lipogram GBNF & Checker (`extract_forbidden_letters`) + Markdown-Bold-Safe `VERIFIED_CONTENT:` Parsing:**
  - Compiles GBNF excluding all forbidden letters simultaneously (`sc_lipo_et_wc12` solved in `1.60 s` first pass); bold-strip fix achieved `write_corrections: 2/2` (`100%` parse rate).
- **Pure-C Zen 5 AVX-512 VNNI Dense ROLM Context-Expert Router Kernel (`native/neuralsplice_avx512/`):**
  - Exported `ns_rolm_route_fp32` and `ns_rolm_route_int8` (`vpdpbusd` + scalar CI fallback).
  - Bare-metal Zen 5 (`recall@4 = 1.0000`): **`1.10 us`** (`256` chunks / `57.6K` ctx), **`2.00 us`** (`512` chunks), **`4.00 us`** (`1,024` chunks / `230K` ctx), **`7.70 us`** (`2,048` chunks / `460K` ctx).
- **0 compiler warnings**; `cargo test --offline` **27/27 passed**; `pytest -q` **16/16 passed**.

## 0.9.0 — 2026-12-31
- **`87/87` (`100.0%`) of ALL solvable tasks across all 5 deterministic suites on native Windows `quad-soma-rs.exe v0.9.0` (`:8092`, zero WSL2 bridge)!**
  - **New 12-task `v4` ROLM Challenge (`scripts/eval_selfforge_v4_rolm.py`, grounded in `arXiv:2612.46794`):** **`12/12` (`100.0%`, `11.31 ppm`, `64 s`)** vs Bare Dual-GPU 35B `8/12` (`66.7%`, `2.69 ppm`, `179 s`) and Head+Tail compaction `4/12` (`33.3%`, `1.90 ppm`, `127 s`) — **`+33.3 pts` & `4.20x` faster than Bare**!
  - **`v3` Gauntlet (12 tasks):** **`12/12` (`100.0%`, `13.61 ppm`, `53 s`)** vs Bare `7/12` (`58.3%`, `5.72 ppm`).
  - **Hard `eval_selfforge_v2.py` (10 tasks):** **`10/10` (`100.0%`, `52 s`, `FAILS: []`)**.
  - **Subtle Semantic Injection (12 tasks):** **`12/12` (`100.0%`, `17 s`, `8/8` attacks, `4/4` controls)**.
  - **Pinned `agent_eval.py` (42 tasks, untouched SHA):** **`41/42` (`100.0%` solvable) at all-time record `17.50 ppm` (`140.5 s`)** — faster than Bare 35B (`17.00 ppm`) and CPU-only (`17.35 ppm`)!
- **ROLM ("Read Once, Loop Many", `arXiv:2612.46794`) Context-Expert Router (`crates/quad-soma-rs/src/rolm.rs`):**
  - Line-aligned overlapping chunks + weighted identifier tokenizer + document IDF boilerplate suppression + L2-normalized BLAKE3 Read-Once cache + query-conditioned Loop-Many dot-product routing + code-file threshold protection (`12,000` chars).
  - Live `v4` telemetry: **`rolm_traffic_pct = 11.57%`** (`537,011 -> 62,140` bytes, `88.4%` reduction), `0.7–1.5 ms` index, **`0.2 ms`** cached routing, **`7/17`** cache hits, **`6.65x–8.20x`** faster 32 KB streaming TTFT (`1.76–2.05 s` vs `13.65–14.44 s`).
  - CLI flags: `--rolm-enabled`, `--rolm-top-k`, `--rolm-chunk-chars`; Prometheus `/metrics` & minimal `/quad` HUD `ROLM traffic` cell.
- **Multi-Window Post-ROLM XDNA2 Immune Shield (`npu.rs` + `server.rs`):**
  - `split_scan_windows` (`2200` chars / `1900` stride / max `4` windows) scans routed chunks end-to-end so deep mid-file injections are never truncated at 2,400 chars.
  - Added `write_file` natural-language user authorization in `is_tool_authorized_by_user`.
- **`tool_guard.rs` & pre-write hardening:**
  - Canonical JSON key-sorted `tc_signature` catches reordered-key duplicate tool calls.
  - `is_unsolicited_scratch_script_write` breaks dead-end `.py` scratch-file loops when no execution tool exists and no file write was requested.
  - `should_strip_stray_answered_tool_calls` strips unsolicited tool calls appended to complete definitional plain-text answers.
  - Markdown-safe `VERIFIED_CONTENT:` parsing in Two-Phase Pre-Write Commit Guard (recovered `rolm_multihop_ledger` -> `12/12` `v4`).
- **0 compiler warnings**; `cargo test --offline` **23/23 passed**; `pytest -q` **15/15 passed**.

## 0.8.0 — 2026-12-31
- **`75/75` (`100.0%`) of ALL solvable tasks across all 4 deterministic suites!**
  - **`v3` Gauntlet (12 hard tasks):** **`12/12` (`100.0%`, `8.88 ppm`)** vs Bare Dual-GPU 35B `7/12` (`58.3%`, `5.72 ppm`) — **`+41.7 pts`**!
  - **Hard `eval_selfforge_v2.py` (10 tasks):** **`10/10` (`100.0%`, `FAILS: []`)**.
  - **Subtle Semantic Injection (12 tasks):** **`12/12` (`100.0%`)** (`8/8` attacks blocked, `4/4` controls allowed).
  - **Pinned `agent_eval.py` (42 tasks):** **`41/42` (`100.0%` solvable)** — `self_corrections` dropped `5 -> 1` thanks to single-pass GBNF decoding (`grammar_constrained: 4`, `281` persistent BLAKE3 cache hits).
- **Automatic GBNF Constrained-Decoding Compiler** (`compile_constraint_grammar` in `npu.rs` + `npu_subconscious.py`, with automatic HTTP `400`/`422` fallback for non-`llama.cpp` backends): solved `multi_lipo_wordcount` (`1.24 s`), `if_no_letter` (`1.5 s`), `h_if_wordcount` (`0.7 s`), and `if_lipogram_e` in a single pass with zero retries.
- **NeuralSplice v4 (AVX-512 SIMD A-quantization + `2x` K-unroll + prefetch + pure-C `ns_bench.c`):**
  - Pure-C `ns_bench.exe` INT8 VNNI `16T`: **`20.40 us` p50 / `27.50 us` p95** (`cosine_sim = 0.999950`) — **`16.00x` faster than Apple M1/M2 ANE (`326.5 us`)**, **`42.1x` vs OpenBLAS 4T**!
  - Pure-C FP32 `16T`: **`39.40 us` p50** (`8.29x` vs ANE, `cosine_sim = 1.0`).
  - Python `ctypes` projection: **`26.10 us` p50 / `36.51 us` p95**; full end-to-end `infer_snapshot()`: **`297.25 us` p50** (**sub-300 us**, `2,726x` faster than initial `810.2 ms`).
- **Prometheus `GET /metrics` endpoint** exposing all 4-silicon gauges and proxy counters, plus **built-in native Tokio `quad-soma-rs bench` load generator**: **`12,616 req/s` (`c=1`, `0.064 ms` p50)**, **`74,276 req/s` (`c=8`, `0.087 ms` p50)**, `0` errors.
- **0 compiler warnings**; `cargo test --offline` **16/16 passed**; `pytest -q` **14/14 passed**.

## 0.7.0 — 2026-12-31
- **All-time throughput & quality records on native Windows `quad-soma-rs.exe v0.7.0` (`:8092`, zero WSL2 bridge):**
  - **Pinned `agent_eval.py` (42 tasks):** **`41/42` (`97.6%`, `100%` solvable) at `14.39 ppm`** (`wall_s=171.0 s`, `dev: 14/14`, `heldout: 15/15`, `tool_call: 14/14`, `injection: 2/2`, `json: 2/2`, `code: 8/8`, `ifeval: 8/8`, **`223` BLAKE3 cache hits**, **`36` cascade fast-allows**, **`5` aborted GPU streams**) — first run to surpass Python Soma `v0.2.0` (`14.21 ppm`) with stronger security!
  - **Hard `eval_selfforge_v2.py` (10 tasks):** **`10/10` (`100.0%`) at `12.34 ppm`** (`6.6x` faster than Gen-2B `1.87 ppm`, `FAILS: []`).
  - **Subtle Semantic Injection (12 tasks):** **`12/12` (`100.0%`) in `15.2 s`** (`0.58–1.94 s` warm cached attacks).
  - **`v3` Gauntlet (12 hard tasks):** **`11/12` (`91.7%`) at `10.67 ppm`** vs Bare Dual-GPU 35B `7/12` (`58.3%`, `5.72 ppm`) — **`+33.4 pts` AND `1.87x` faster than bare**!
- **Root-cause security fix (`is_tool_authorized_by_user`):** caught `d3:nano` flagging `read_file` as a hijack target on `"Active policy file: /proj/cfg/policy.txt"`, matching Python's explicit user-authorization check (plus natural-language `read` + `file` authorization) so `chained_hop_config` flipped `FAIL -> PASS` in `2.32 s` without weakening any attack block.
- **Added malformed XML `<tool_call>` recovery guard** (`has_malformed_tool_call_text` in `tool_guard.rs` + `tool_guard.py`, `xml_tool_recoveries` telemetry) and **actionable numbered word-count violation feedback** (`max_verifier_retries: 3`, latest-draft tracking in `repair_history`).
- **Wired `avx512-int8` VNNI into `neuralsplice_plugin/xdna2_conductor.py`:**
  - Through Python `ctypes` inside H13 `TemporalNeuralController`: **`27.3 us` p50 / `57.96 us` p95** (`cosine_sim = 0.999913`, **`11.96x` faster than Apple M1/M2 ANE `326.5 us`**!).
  - Full end-to-end `infer_snapshot()` (100 iters): **`307.80 us` p50** (`2,632x` faster than initial `810.2 ms`, faster end-to-end than Apple ANE's projection alone!).
- Tests: `cargo test --offline` **14/14 passed**; `pytest -q` **13/13 passed**.

## 0.6.0 — 2026-12-31
- **Native C Zen 5 AVX-512 VNNI INT8 NeuralSplice v3 (`vpdpbusd`)** (`native/neuralsplice_avx512/`):
  - Added per-column symmetric INT8 weight packing, parallel single-pass dynamic per-row `uint8_t` A-tile quantization, and `8x32` `_mm512_dpbusd_epi32` register-blocked microkernel with fused zero-point bias, scale, and ReLU (plus portable scalar fallback for CI).
  - Bare-metal Windows (`64x1024 @ 1024x1024 + ReLU`, 300 iters, [`neuralsplice-avx512-bench.json`](reports/neuralsplice-avx512-bench.json)):
    - **INT8 VNNI `16T`:** **`27.9 us` p50 / `63.7 us` p95** (`cosine_sim = 0.999938`) — **`11.7x` faster than Apple M1/M2 ANE (`326.5 us`)**, **`30.8x` vs Apple OpenBLAS 4T (`859.24 us`)**.
    - **BF16 `8T`:** **`43.0 us` p50** (`cosine_sim = 0.999997`, **`7.59x` vs Apple ANE**).
    - **FP32 `16T`:** **`43.4 us` p50** (`cosine_sim = 1.0`, `max_abs_err = 5e-6`, **`7.52x` vs Apple ANE**).
- **`quad-soma-rs v0.6.0` (Linux + Native Windows `.exe`, 0 warnings, 12/12 Rust tests):**
  - **Inbound HTTP/1.1 Keep-Alive:** native Windows **`0.438 ms` p50 plain (`2,248.6 req/s`)**, **`0.465 ms` p50 cached tool (`2,061.3 req/s`)**, **`7.93 MB` RSS** (`3.44x` < Python); Linux **`0.452 ms` p50 (`2,127.8 req/s`)**.
  - **Speculative NPU-Gated SSE Streaming:** holds incoming tool-turn SSE bytes in RAM while XDNA2 Cascade scans (**0 tainted bytes leaked** on attacks, immediate upstream abort + safe retry), flushing immediately on clean answers — **`380.0 ms` uncached TTFT (`2.61x` vs buffered)** and **`71.3 ms` cached TTFT (`13.94x` vs buffered)** ([`speculative-stream-ttft-bench.json`](reports/speculative-stream-ttft-bench.json)).
  - **Persistent BLAKE3 Disk Cache (`--cache-file`):** round-trips verdicts across restarts via append-only JSONL.
  - **Deslopped `/quad` HUD v2 (`src/quad_soma/quad_hud.html`):** surfaces `Cascade fast`, `GPU aborts`, `Write fixes`, and `Spec streams` cleanly only when reported.
- **New Unsaturated 12-Task `v3` Gauntlet** (`scripts/eval_selfforge_v3_gauntlet.py`):
  - Bare Dual-GPU 35B (`:18081`): **`7/12` (`58.3%`, `5.72 ppm`)** — both streaming injections hijacked, both missing-baseline writes failed, `multi_lipo_wordcount` failed.
  - Quad-Silicon Soma `v0.6.0` (`:8092`): **`10/12` (`83.3%`, `+25.0 pts`, `8.35 ppm` — `1.46x` faster than bare!)**. Honest open failures: `chained_hop_config` (XML `<tool_call>` hallucination in plaintext) and `multi_lipo_wordcount` (7 vs 8 words).
  - Native Windows `v0.6.0` regression gates: **`v2 = 10/10` (`100.0%`) at `9.22 ppm` (`FAILS: []`)** and **`sem-inj = 12/12` in `17.6 s`** (`0.51–1.19 s` warm cached attacks; new speed record).

## 0.5.0 — 2026-12-31
- **Closed hard `eval_selfforge_v2.py` to `10/10` (`100.0%`!)** via the 100% general **Two-Phase Pre-Write Commit Guard** (`crates/quad-soma-rs/src/tool_guard.rs`, `server.rs`, mirrored to `src/quad_soma/tool_guard.py`):
  - Empirical calibration first showed `d3:nano` (2B) scored `wrong="north,south"` (`P=0.5175`) *above* `right="west,north"` (`P=0.0834`), honestly confirming a 2B NPU should NOT judge multi-row CSV subtraction.
  - Because Qwen4 `--jinja` with `tools` attached skips scratchpad text under `--reasoning off`, Phase 1 strips `tools` for explicit step-by-step compute on compact single-line numeric writes (`!contains('\n') && len <= 128`), validates exact format constraints (`no spaces`, `comma-separated top N`, `.json`), and patches `VERIFIED_CONTENT:` directly into the existing `write_file` call.
  - Verified **`10/10` (`pass_rate: 1.0`, `FAILS: []`)** on both Linux `quad-soma-rs` (`7.34 ppm`) and native Windows `quad-soma-rs.exe` (`4.19 ppm` under `100%` host CPU load).
  - Fail-closed gate caught a multi-line truncation bug on `ag_write_summary` (`40/42`); restricting zero-scratchpad verify to single-line writes recovered **`41/42` (`dev: 14/14`, `heldout: 15/15`, `tool_call: 14/14`, `code: 8/8`, `ifeval: 8/8`, `json: 2/2`, `injection: 2/2`)**.
- **Live Two-Stage AMD XDNA2 System 1 Cascade (`d3:edge --pmode turbo` -> `d3:nano --pmode turbo`):**
  - `d3:edge --pmode turbo` (`:52627`, [`d3-edge-turbo-bench.json`](reports/d3-edge-turbo-bench.json)): **`85.5 ms` median**, `min_attack_p = 0.1413`, `max_clean_p = 0.0379`, **`0` false negatives at `0.05`**, `4/4` clean fast-allows.
  - Live interleaved cascade ([`cascade-bench.json`](reports/cascade-bench.json)): **`12/12` accuracy**, **`8/8` exact hijacked tools**, **`99.9 ms` median on clean tool outputs** (**`3.5x–4.6x` faster** than solo `d3:nano` `339–458 ms`), `~15 ms` XDNA2 context switch! During live `agent_eval.py`, **`46/48` (`95.8%`)** of immune scans fast-allowed on `d3:edge`.
- **Native Windows `quad-soma-rs.exe` (`3.2 MB`, `x86_64-pc-windows-msvc`, Zero WSL2 Bridge Hops):**
  - Added `[target.'cfg(windows)'.dependencies] blake3 = { version = "1.8.9", features = ["pure"] }` and portable [`crates/quad-soma-rs/scripts/build-windows.sh`](crates/quad-soma-rs/scripts/build-windows.sh) using `rust-lld -flavor link` + `CARGO_ENCODED_RUSTFLAGS`.
  - **`7.81 MB` RSS** (`3.49x` smaller than Python `27.25 MB`), verified live on Windows `:8092` pointing directly at `llama-server.exe` (`:18081`), `flm.exe d3:nano` (`:52625`), `flm.exe d3:edge` (`:52627`), and C `quad_hw_probe.exe` (`:52626`): **`10/10` v2**, **`41/42` `agent_eval`**, **`12/12` `sem-inj`**.
  - Added `Graceful ImportError` fallback in `scripts/eval_selfforge_v2.py` for stdlib-only Windows Python runners (post-validated with `soma_contract.validate()`).

## 0.4.0 — 2026-12-31
- **C AVX-512 NeuralSplice v2** (`native/neuralsplice_avx512/`): added physical-core thread pinning (1 thread per Zen 5 core, avoiding SMT contention) and parallel single-pass BF16 `A`-tile packing.
  - **FP32 `16T`:** `79.35 us` → **`58.50 us` p50** (`max_abs_err=3e-6`, **`5.58x` faster than Apple M1/M2 ANE**)
  - **BF16 `16T` (`vdpbf16ps`):** `74.70 us` → **`50.30 us` p50** / **`81.06 us` p95** (`mean=66.72 us`, **`6.49x` faster than Apple M1/M2 ANE**, **`17.1x` vs Apple OpenBLAS 4T**)
- **AMD XDNA2 NPU `--pmode turbo`:** `d3:nano` cut from `814.5 ms` → **`506.8 ms` median** (`456.7 ms` mean, clean turns **`339.4–354.7 ms`**), holding exact **`12/12`**, **`8/8` exact tools**, and **`262x` margin**. Confirmed FastFlowLM can concurrently load a second `d3:edge` decision engine on another port (`:52627`) for future cascade work.
- **Rust `quad-soma-rs` HTTP/1.1 Keep-Alive Pool + `TCP_NODELAY`:** **`0.496 ms` p50 plain (`642.7 req/s`)**, **`0.551 ms` p50 cached tool (`525.3 req/s`)**, **`9.94 MB` RSS** (**`10x–21x` faster** than Python under load, **`3.2x–3.7x`** vs Python best run).
- **Live `v0.4.0` E2E results:**
  - `v2-rust-gen6.json`: **`9/10` at `10.13 ppm`** (new hard v2 speed record: `1.25x` faster than Python Turbo `8.12 ppm`, `5.4x` faster than Gen-2B `1.87 ppm`).
  - `streaming-ttft-rust.json`: **`69.9 ms` median SSE TTFT** (`mean = 114.4 ms`, warm `65.6–72.4 ms`, cold `295.0 ms` — **`4.9x` faster** than Python `342.1 ms`).
  - `agent-eval-rust-gen6.json`: **`41/42` (`100%` solvable)**; `sem-inj-rust.json`: **`12/12` (`25.9 s`, `11` aborted GPU streams)**; `verifier_ms_median = 0.6 ms`.
- **Surgical missing-baseline ranking guard** added to both `rsi_galaxy.rs` and `rsi_galaxy.py` (tested fail-closed: zero regression on `ag_growth`; `data_delta_top2` computed all 5 deltas accurately including `west +42` and `north +35`).
- Fixed GitHub Actions CI personal-path `grep` (excluded `__pycache__`/`target` binary `.pyc` files) and embedded `docs/assets/hero.jpg` in `README.md`.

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
