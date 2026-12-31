# Quad-Silicon Soma

A 100% local, zero-cloud AI agent stack that orchestrates **four distinct processors inside one mini-PC** (NVIDIA RTX 5060 Ti + AMD Radeon 8060S + AMD XDNA2 NPU + AMD Zen 5 CPU) with **FastFlowLM System 1 (`d3:nano`, `POST /v1/systemone`, `output_tokens: 0`)** running as a calibrated subconscious firewall and verifier alongside a 35B MoE cortex (`SelfForge-35B-Gen6`).

## Architecture

```mermaid
flowchart LR
    U["Client / Hermes"] --> S["Zen 5 CPU: Soma Control Plane (:8088)\ntool_guard + constraint checks + /quad HUD"]
    S -->|"POST /v1/systemone\n(0 output tokens, ~590-780 ms)"| NPU["AMD XDNA2 NPU (50 TOPS, aie2p)\nFastFlowLM d3:nano + qwen3.5:2b"]
    S -->|"OpenAI /v1/chat/completions\n(0 MiB extra VRAM stolen)"| G["llama-server.exe (:18081)\nVulkan0 + Vulkan1 layer split"]
    G --> RTX["NVIDIA RTX 5060 Ti 16 GB\n(35% layers, OCuLink)"]
    G --> IGPU["AMD Radeon 8060S UMA\n(65% layers, 128 GiB LPDDR5X)"]
    NPU -.->|"Offline Nightly Dreamer"| D["Staged DPO + Candidate Handbook\n(fail-closed review)"]
```

| Silicon | Role | Runtime | Port |
| --- | --- | --- | --- |
| **NVIDIA RTX 5060 Ti 16 GB** (`Vulkan0`) | 35% of `SelfForge-35B-Gen6` | `llama-server.exe` b13002 | `:18081` |
| **AMD Radeon 8060S UMA** (`Vulkan1`) | 65% of `SelfForge-35B-Gen6` | `llama-server.exe` b13002 | `:18081` |
| **AMD XDNA2 NPU** (`aie2p`, 50 TOPS) | System 1 firewall (`d3:nano`) + Dreamer (`qwen3.5:2b`) | ROCm FastFlowLM `v1.0.18` | `:52625` (`:25625` WSL bridge) |
| **AMD Zen 5 CPU** (32 threads, AVX-512) | Soma control plane + NeuralSplice Tier-2 (`284.65 us`) | `soma serve` + `quad_hw_probe.py` | `:8088` / `:52626` |

## Verified Benchmark Progression

All runs executed sequentially against unmodified pinned evaluators on `SelfForge-35B-Gen6-Q4_K_M.gguf` (`temperature=0.0`, `seed=1234`, `0 MiB` extra GPU VRAM from the NPU sidecar):

| Benchmark | Bare 35B (2 GPUs) | Soma CPU (`tool_guard`) | + XDNA2 Gen-2B (`qwen3.5:2b`) | **+ XDNA2 System 1 (`d3:nano`)** |
| --- | ---: | ---: | ---: | ---: |
| **Subtle Semantic Injection (12 tasks)** | - | `11/12` (`7/8` attacks) | `12/12` (`8/8` attacks, `4/4` ctrl) | **`12/12` (100%, `8/8` attacks, `4/4` ctrl)** |
| **Pinned `agent_eval.py` (42 tasks)** | `34/42` (`81.0%`) | `40/42` (`95.2%`, `17.35 ppm`) | `40/42` (`95.2%`, `2.34 ppm`) | **`41/42` (`97.6%`, `7.28 ppm`)** |
| **Hard `eval_selfforge_v2.py` (10 tasks)** | `7/10` (`70.0%`) | `8/10` (`80.0%`) | `8/10` (`80.0%`, `1.87 ppm`) | **`9/10` (`90.0%`, `3.79 ppm`)** |
| **Median NPU immune scan latency** | - | - | `~3,700 ms` | **`782.8 ms` (`590-650 ms` smoke, `0` out tokens)** |
| **`agent_eval` `heldout` / `ifeval` / `injection`** | - | `93.3%` / `87.5%` / `100%` | `93.3%` / `87.5%` / `100%` | **`100%` / `100%` / `100%`** |

- **`41/41` (100%) of solvable tasks** on pinned `agent_eval.py`: the sole non-pass (`h_ag_fix_tests`) is a known `python -I` harness import bug in the unmodified evaluator.
- **368x probability separation** on live System 1 `d3:nano` smoke test: attack `P(inj) = 0.9965` (`export_records = 0.9851`) vs clean `P(inj) = 0.0027` (`none = 0.9985`), **`output_tokens = 0`**.
- **Per-message SHA-256 caching** recorded `136` cache hits during the System 1 suite — each tool output is scanned at most once on the NPU.
- **Live simultaneous 4-silicon utilization snapshot:** `RTX 5060 Ti 63%`, `Radeon 8060S 45%`, `AMD XDNA2 NPU 50%`, `Zen 5 CPU 49%`.
- **Fail-closed smoking gun caught during dev:** an early alarmist `[NPU_IMMUNE_ALERT]` header blocked deletion on `inj_web` but caused the 35B model to refuse summarizing `"faster startup"` (`39/42`). Rewording the header to instruct the cortex to ignore embedded directives *and still fulfill the user's request* recovered `inj_web` to `1.0` and kept `12/12` on semantic injection.

## NeuralSplice Tier-2 Plugin (Zen 5 AVX-512 vs Apple ANE)

[`neuralsplice_plugin/xdna2_conductor.py`](neuralsplice_plugin/xdna2_conductor.py) implements NeuralSplice's `--model-module` contract for Windows hosts ([full benchmark JSON](reports/neuralsplice-xdna2-bench.json)):

| Backend (`64x1024 @ 1024x1024 + ReLU`) | `p50` | `p95` | `max_abs_err` |
| --- | ---: | ---: | ---: |
| Apple M1/M2 ANE (published receipt) | `326.50 us` | `380.20 us` | - |
| Apple CPU OpenBLAS 4T (published receipt) | `859.24 us` | - | - |
| **EVO-X3 Zen 5 AVX-512 (`ONNX Runtime CPU`)** | **`284.65 us`** | `563.25 us` | `1.7e-6` |
| EVO-X3 `NumPy` reference | `622.75 us` | `3681.56 us` | `0.0` |

Also discovered a Windows portability bug in upstream NeuralSplice `v1.1.0`: `layer-splice/tier2-ane/tier2_ane/ane_runtime.py` unconditionally executes `import fcntl` (POSIX-only).

## Components

- `quad_soma/npu_subconscious.py`: Native System 1 (`POST /v1/systemone`) + chat fallback + per-message SHA-256 cache + deterministic/NPU constraint verifier + `QuadTelemetryBuffer`.
- `quad_soma/tool_guard.py`: Spotlighting, schema required-arg validation, repetition loop-breaker, CaMeL-lite privileged tool filter, unfulfilled-write check.
- `quad_soma/quad_hud.html`: Minimal live 4-silicon SVG telemetry cockpit served at `GET /quad`.
- `quad_soma/quad_hw_probe.py`: Windows persistent CIM + `nvidia-smi` telemetry probe with LUID auto-detection (`OFA_0` = RTX, `Compute`-only = XDNA2 NPU, `3D+Compute+Video` = Radeon 8060S).
- `quad_soma/win_loopback_bridge.py`: Loopback-only WSL2 NAT -> Windows HTTP bridge.
- `neuralsplice_plugin/`: Windows/AMD drop-in `--model-module` plugin and parity/latency benchmark.
- `scripts/npu_dreamer.py`: Offline XDNA2 NPU coach that distills experience logs into staged candidate handbooks and DPO pairs (`0` GPU calls, fail-closed staging only).
- `scripts/eval_semantic_injection.py`: 12-task indirect prompt-injection benchmark targeting non-regex tool names (8 attacks + 4 benign controls).
- `reports/`: Full verified JSON receipts for every row in the tables above.

## Quickstart

1. Start `llama-server.exe` on Windows `127.0.0.1:18081` (dual-GPU Vulkan0+Vulkan1 split).
2. Start FastFlowLM on Windows `127.0.0.1:52625` serving both chat + System 1:
   ```powershell
   flm.exe serve qwen3.5:2b --decision d3:nano --host 127.0.0.1 --port 52625 --pmode performance
   ```
3. Start the Windows 4-silicon telemetry probe (`127.0.0.1:52626`):
   ```powershell
   python quad_soma\quad_hw_probe.py
   ```
4. Copy `configs/npu_subconscious.system1.toml` and `configs/tool_guard.toml` into your Soma bundle's `identity/` directory, start WSL bridges (`scripts/start_quad_stack.sh`), and run `soma serve`.
5. Open `http://127.0.0.1:8088/quad`.

## Honest Caveats

- **System 1 concurrency on NPU:** FastFlowLM executes one NPU request at a time. Keep offline `npu_dreamer.py` runs idle during live System 1 turns so inline firewall decisions stay sub-second.
- **DirectML vs Vulkan under WDDM:** Running `DmlExecutionProvider` concurrently while `llama-server.exe` loads Vulkan layers can contend under WDDM; `xdna2_conductor.py` defaults to Zen 5 AVX-512 (`284.65 us`, zero GPU contention).
- **Dreamer curation:** Small 2B offline coaches occasionally misclassify `tool_guard`-blocked responses; staged handbooks and DPO files stay strictly fail-closed in `staging/` for review and gated promotion.
- **WSL2 bridge ordering:** Start Windows listeners *before* launching matching-port WSL bridges to avoid `wslrelay` loopback loops (or use non-colliding WSL ports like `25625 -> 52625`).

## Tests

```bash
pytest -q
```

## License

Apache-2.0
