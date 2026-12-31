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

        if backend != "numpy":
            self._init_ort(backend)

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


def create_engine(backend: str = "auto") -> Xdna2ConductorEngine:
    """Entry point expected by ``tier2_ane.worker --model-module``."""
    return Xdna2ConductorEngine(backend=backend)
