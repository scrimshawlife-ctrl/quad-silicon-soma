"""Open-source AMD XDNA2 / Windows DirectML & Zen 5 plugin for NeuralSplice Tier-2.

Implements NeuralSplice's exact ``--model-module`` contract for
``layer-splice/tier2-ane/tier2_ane/worker.py``:
    create_engine(backend="auto"|"dml"|"vitisai"|"ort-cpu"|"numpy")
returning an object with:
    infer_snapshot(snap, *, ttl_steps, epoch) -> Tier2Advisory
    backend_kind: int
    jobs_per_inference: int
    close() -> None

Replaces Apple Silicon's ANE projection (64x1024 @ 1024x1024 + ReLU) in
NeuralSplice's H13 Temporal Neural Controller with ONNX Runtime (DirectML /
Vitis AI EP / Zen 5 AVX-512 CPU) or NumPy reference execution.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np

# Ensure NeuralSplice's tier2-ane package is importable when loaded standalone.
_REPO_TIER2 = Path(__file__).resolve().parent / "repo" / "layer-splice" / "tier2-ane"
if _REPO_TIER2.is_dir() and str(_REPO_TIER2) not in sys.path:
    sys.path.insert(0, str(_REPO_TIER2))

from tier2_ane.model import (  # noqa: E402
    OUT_LOGITS,
    TemporalContext,
    TemporalNeuralController,
    featurize_batch,
    sigmoid,
    softmax,
)
from tier2_ane.shm_bridge import (  # noqa: E402
    TIER2_ACTION_NONE,
    TIER2_BACKEND_CPU_REF,
    TIER2_ROUTE_DUAL_QUANT_SPLIT,
    TIER2_ROUTE_KEEP_CURRENT,
    TIER2_ROUTE_XKV_PREFILL_OFFLOAD,
    Tier2Advisory,
    Tier2TelemetrySnapshot,
)
from tier2_ane.trajectories import decide_cost_veto, decide_preemptive_action  # noqa: E402

DEFAULT_PKG_DIR = _REPO_TIER2 / "artifacts" / "h13"
DEFAULT_ONNX_CACHE = Path(__file__).resolve().parent / "h13_proj.onnx"


def _find_avx512_lib() -> Path | None:
    name = "neuralsplice_avx512.dll" if os.name == "nt" else "libneuralsplice_avx512.so"
    here = Path(__file__).resolve().parent
    candidates = [
        here / name,
        here / "native" / "neuralsplice_avx512" / name,
        here.parent / "native" / "neuralsplice_avx512" / name,
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _weights_file(pkg_dir: Path) -> Path:
    return pkg_dir / "weights.npz" if pkg_dir.is_dir() else pkg_dir


def export_h13_projection_onnx(pkg_dir: Path, out_path: Path) -> Path:
    """Export H13's single (64x1024) x (1024x1024) + ReLU temporal block to ONNX."""
    import onnx  # type: ignore
    from onnx import TensorProto, helper, numpy_helper  # type: ignore

    model = TemporalNeuralController.load(_weights_file(pkg_dir))
    assert model.temporal is not None, f"{pkg_dir} has no temporal projection"
    proj_t = np.ascontiguousarray(model.temporal.projection.T, dtype=np.float32)

    inp = helper.make_tensor_value_info("pairs", TensorProto.FLOAT, [64, proj_t.shape[0]])
    out = helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [64, proj_t.shape[1]])
    w_init = numpy_helper.from_array(proj_t, name="proj_T")
    mm_node = helper.make_node("MatMul", ["pairs", "proj_T"], ["mm_out"], name="h13_matmul")
    relu_node = helper.make_node("Relu", ["mm_out"], ["hidden"], name="h13_relu")
    graph = helper.make_graph([mm_node, relu_node], "h13_temporal_proj", [inp], [out], initializer=[w_init])
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx_model.ir_version = 9
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, str(out_path))
    return out_path


class Xdna2ConductorEngine:
    """Drop-in Windows/AMD backend for NeuralSplice's Neural Conductor worker."""

    def __init__(self, pkg_dir: Path = DEFAULT_PKG_DIR, backend: str = "auto") -> None:
        self.pkg_dir = Path(pkg_dir)
        self.model = TemporalNeuralController.load(_weights_file(self.pkg_dir))
        self.history = TemporalContext()
        self.backend_kind = TIER2_BACKEND_CPU_REF
        self.jobs_per_inference = 1
        self.requested_backend = backend
        self.active_backend = "numpy"
        self.active_provider = "NumPy"
        self._session = None
        self._input_name = "pairs"
        self._ns_lib = None
        self._ns_packed_fp32 = None
        self._ns_packed_bf16 = None
        self._ns_packed_int8 = None
        self._ns_out_buf: np.ndarray | None = None
        self._ns_mode: str | None = None

        if backend != "numpy":
            if backend in ("auto", "avx512", "avx512-bf16", "avx512-int8"):
                if self._init_avx512(backend):
                    return
                if backend in ("avx512", "avx512-bf16", "avx512-int8"):
                    raise RuntimeError("neuralsplice_avx512 native library not found")
            self._init_ort(backend)

    def _init_avx512(self, backend: str) -> bool:
        lib_path = _find_avx512_lib()
        if lib_path is None or self.model.temporal is None:
            return False
        lib = ctypes.CDLL(str(lib_path))
        lib.ns_isa_info.restype = ctypes.c_char_p
        isa = (lib.ns_isa_info() or b"").decode("ascii", "replace")
        if "avx512f" not in isa and backend != "auto":
            return False
        env_mode = os.environ.get("SPLICE_AVX512_MODE", "").strip().lower()
        want_int8 = backend == "avx512-int8" or (backend == "auto" and env_mode == "int8")
        want_bf16 = backend == "avx512-bf16" or (backend == "auto" and env_mode == "bf16")
        use_int8 = want_int8 and "vnni" in isa
        use_bf16 = (not use_int8) and want_bf16 and "bf16" in isa
        if backend == "avx512-int8" and not use_int8:
            return False
        if backend == "avx512-bf16" and not use_bf16:
            return False
        threads = int(os.environ.get("SPLICE_AVX512_THREADS", "16"))
        lib.ns_init(threads)
        b_mat = np.ascontiguousarray(self.model.temporal.projection.T, dtype=np.float32)
        k_dim, n_dim = b_mat.shape
        n_panels = (n_dim + 31) // 32
        fp = ctypes.POINTER(ctypes.c_float)
        up = ctypes.POINTER(ctypes.c_uint16)
        if use_int8:
            lib.ns_packed_b_int8_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
            lib.ns_packed_b_int8_bytes.restype = ctypes.c_size_t
            lib.ns_pack_b_int8.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.ns_gemm_relu_int8_packed.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            sz = int(lib.ns_packed_b_int8_bytes(k_dim, n_dim))
            packed_i8 = (ctypes.c_uint8 * sz)()
            lib.ns_pack_b_int8(b_mat.ctypes.data, k_dim, n_dim, ctypes.byref(packed_i8))
            self._ns_packed_int8 = packed_i8
            self._ns_threads = threads
            self._ns_mode = "int8"
            self.active_backend = "avx512-int8"
            self.active_provider = f"NativeC-{isa}-INT8-{threads}T"
        elif use_bf16:
            k_pairs = (k_dim + 1) // 2
            packed = np.empty(n_panels * k_pairs * 32 * 2, dtype=np.uint16)
            lib.ns_pack_b_bf16(b_mat.ctypes.data_as(fp), packed.ctypes.data_as(up), k_dim, n_dim)
            self._ns_packed_bf16 = packed
            self._ns_mode = "bf16"
            self.active_backend = "avx512-bf16"
            self.active_provider = f"NativeC-{isa}-BF16-{threads}T"
        else:
            packed = np.empty(n_panels * k_dim * 32, dtype=np.float32)
            lib.ns_pack_b_fp32(b_mat.ctypes.data_as(fp), packed.ctypes.data_as(fp), k_dim, n_dim)
            self._ns_packed_fp32 = packed
            self._ns_mode = "fp32"
            self.active_backend = "avx512"
            self.active_provider = f"NativeC-{isa}-FP32-{threads}T"
        self._ns_lib = lib
        self._ns_k = k_dim
        self._ns_n = n_dim
        return True

    def _init_ort(self, backend: str) -> None:
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError:
            if backend in ("dml", "vitisai", "ort-cpu"):
                raise
            return

        onnx_path = DEFAULT_ONNX_CACHE
        if not onnx_path.is_file():
            export_h13_projection_onnx(self.pkg_dir, onnx_path)

        available = ort.get_available_providers()
        if backend == "vitisai":
            providers = ["VitisAIExecutionProvider", "CPUExecutionProvider"]
        elif backend == "dml":
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        elif backend == "ort-cpu":
            providers = ["CPUExecutionProvider"]
        else:  # auto
            providers = []
            for p in ("VitisAIExecutionProvider", "CPUExecutionProvider", "DmlExecutionProvider"):
                if p in available:
                    providers.append(p)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(os.environ.get("SPLICE_ORT_THREADS", "4"))
        self._session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        used = self._session.get_providers()
        self.active_provider = used[0] if used else "CPUExecutionProvider"
        if "VitisAI" in self.active_provider:
            self.active_backend = "vitisai"
        elif "Dml" in self.active_provider:
            self.active_backend = "dml"
        else:
            self.active_backend = "ort-cpu"

    def project(self, pairs: np.ndarray) -> np.ndarray:
        pairs_f32 = np.ascontiguousarray(pairs, dtype=np.float32)
        if self._ns_lib is not None:
            m_dim = int(pairs_f32.shape[0])
            n_dim = int(self._ns_n)
            k_dim = int(self._ns_k)
            if self._ns_out_buf is None or self._ns_out_buf.shape != (m_dim, n_dim):
                self._ns_out_buf = np.empty((m_dim, n_dim), dtype=np.float32)
            fp = ctypes.POINTER(ctypes.c_float)
            if self._ns_mode == "int8" and self._ns_packed_int8 is not None:
                self._ns_lib.ns_gemm_relu_int8_packed(
                    pairs_f32.ctypes.data,
                    ctypes.byref(self._ns_packed_int8),
                    self._ns_out_buf.ctypes.data,
                    m_dim, n_dim, k_dim, int(self._ns_threads),
                )
            elif self._ns_mode == "bf16" and self._ns_packed_bf16 is not None:
                up = ctypes.POINTER(ctypes.c_uint16)
                self._ns_lib.ns_gemm_relu_bf16(
                    pairs_f32.ctypes.data_as(fp),
                    self._ns_packed_bf16.ctypes.data_as(up),
                    self._ns_out_buf.ctypes.data_as(fp),
                    m_dim, n_dim, k_dim,
                )
            elif self._ns_packed_fp32 is not None:
                self._ns_lib.ns_gemm_relu_fp32(
                    pairs_f32.ctypes.data_as(fp),
                    self._ns_packed_fp32.ctypes.data_as(fp),
                    self._ns_out_buf.ctypes.data_as(fp),
                    m_dim, n_dim, k_dim,
                )
            return self._ns_out_buf
        if self._session is not None:
            return self._session.run(None, {self._input_name: pairs_f32})[0]
        h = pairs_f32 @ self.model.temporal.projection.T
        return np.maximum(h, 0, out=h)

    def infer_snapshot(self, snap: Tier2TelemetrySnapshot, *, ttl_steps: int, epoch: int) -> Tier2Advisory:
        t0 = time.perf_counter_ns()
        aux = np.array(
            [
                snap.vram_pressure,
                snap.kv_occupancy,
                min(1.0, snap.prompt_tokens / 8192.0),
                float(snap.hardware_flags) / 7.0,
            ],
            dtype=np.float32,
        )
        x = featurize_batch(
            snap.window_features[None, :, :],
            aux[None, :],
            self.model.feat_mean,
            self.model.feat_std,
        )[0]
        logits, _ = self.model.forward_raw(x[None, :], quantize_fp16=False)
        logits = logits[0]

        veto_prob = 0.0
        if self.model.temporal is not None:
            self.history.update(snap.window_features, snap.latest_step, snap.valid_steps)
            pairs = self.history.frames
            encoded = self.model.temporal.encode(
                pairs, aux, snap.misses, snap.recurrence, snap.cycle_progress
            )
            proj = self.project(encoded)
            logits = self.model.temporal.decode(proj, logits)
            if (vl := self.model.temporal.veto_logit(proj)) is not None:
                veto_prob = float(sigmoid(np.array([vl]))[0])

        exec_us = (time.perf_counter_ns() - t0) / 1000.0
        p_h8 = float(sigmoid(logits[0:1])[0])
        p_h16 = float(sigmoid(logits[1:2])[0])
        proactive_prob = max(p_h8, p_h16)
        preempt = decide_preemptive_action(p_h8, p_h16, snap.draft_k_cur)
        margin_min = min(snap.margin_last) if snap.margin_proposals_n and snap.margin_last else None
        if (veto_act := decide_cost_veto(veto_prob, snap.draft_k_cur, margin_min)) != TIER2_ACTION_NONE:
            preempt = veto_act

        moe_k_train = snap.moe_k_train if snap.moe_k_train > 0 else 8
        moe_probs = softmax(logits[2:5])
        rec_k = (4, 8, 16)[int(np.argmax(moe_probs))]
        eq4_en = rec_k != moe_k_train
        alpha_hint = 1.0 if not eq4_en else (0.79 if rec_k < moe_k_train else 1.05)
        diff_score = float(moe_probs[2] + 0.5 * moe_probs[1])

        route_probs = softmax(logits[5:8])
        route_cls = int(np.argmax(route_probs))
        route_enum = (
            TIER2_ROUTE_KEEP_CURRENT,
            TIER2_ROUTE_XKV_PREFILL_OFFLOAD,
            TIER2_ROUTE_DUAL_QUANT_SPLIT,
        )[route_cls]

        return Tier2Advisory(
            issued_step=snap.latest_step,
            valid_until_step=snap.latest_step + max(1, ttl_steps),
            issued_timestamp_ns=time.monotonic_ns(),
            ane_exec_us=exec_us,
            proactive_spiral_prob=proactive_prob,
            spiral_prob_h8=p_h8,
            spiral_prob_h16=p_h16,
            preemptive_action=preempt,
            recommended_moe_k=rec_k,
            eq4_rescale_enabled=eq4_en,
            eq4_alpha_hint=alpha_hint,
            moe_difficulty_score=diff_score,
            recommended_phase_route=route_enum,
            route_confidence=float(route_probs[route_cls]),
            backend_kind=self.backend_kind,
            worker_alive_epoch=epoch,
        )

    def close(self) -> None:
        self._session = None
        if self._ns_lib is not None:
            self._ns_lib.ns_shutdown()
            self._ns_lib = None


def create_engine(backend: str = "auto") -> Xdna2ConductorEngine:
    """Entry point expected by ``tier2_ane.worker --model-module``."""
    return Xdna2ConductorEngine(backend=backend)
