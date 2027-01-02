# NeuralSplice Windows / AMD Tier-2 Plugin

Drop-in `--model-module` plugin implementing NeuralSplice's `tier2_ane.worker`
contract (`create_engine(backend=...)` -> `infer_snapshot`, `backend_kind`,
`jobs_per_inference`, `close`) for Windows x86_64 hosts.

## Measured H13 Latency (`64x1024 @ 1024x1024 + ReLU`)

| Backend | Median (`p50`) | `p95` | `max_abs_err` |
| --- | ---: | ---: | ---: |
| **EVO-X3 Native C11 Zen 5 AVX-512 VNNI (`16T`, `vpdpbusd`)** | **`20.40 us`** (`16.0×` vs ANE) | `27.50 us` | `cos = 0.999950` |
| **EVO-X3 Native C11 Zen 5 AVX-512 FP32 (`16T`)** | **`39.40 us`** (`8.3×` vs ANE) | — | `cos = 1.0` |
| **EVO-X3 Zen 5 AVX-512 (`ONNX Runtime CPUExecutionProvider`)** | **`284.65 us`** (`1.15×` vs ANE) | `563.25 us` | `1.7e-6` |
| Apple M1/M2 ANE (NeuralSplice published receipt) | `326.50 us` | `380.20 us` | - |
| Apple CPU OpenBLAS 4T (published receipt) | `859.24 us` | - | - |
| EVO-X3 `NumPy` reference | `622.75 us` | `3681.56 us` | `0.0` |

## Upstream Windows Portability Note

In NeuralSplice `v1.1.0`, `layer-splice/tier2-ane/tier2_ane/ane_runtime.py`
unconditionally executes `import fcntl` (POSIX-only), which raises
`ModuleNotFoundError` on Windows Python before `worker.py` can load any custom
`--model-module` plugin. Guarding `fcntl` behind a platform check unblocks
Windows plugins completely.

## Usage

```powershell
python bench_xdna2_conductor.py out.json
# Pass --include-dml only when no Vulkan llama-server holds the GPU under WDDM.
```
