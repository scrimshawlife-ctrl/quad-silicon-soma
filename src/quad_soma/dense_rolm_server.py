"""Resident Dense ROLM v3 HTTP Sidecar (Blackwell sm_120 CUDA Graph + Zen 5 AVX-512 VNNI).

Zero third-party Python dependencies (pure stdlib + ctypes):
  - Loads `BAAI/bge-small-en-v1.5` `.safetensors` once into `libdense_rolm_cuda.so`
    (`cudaGraphExec_t` for `[1, 128]` queries and `[64, 128]` Read-Once batches).
  - Caches quantized INT8 chunk embeddings (`ns_rolm_route_int8`) by SHA-256 of snippets.
  - Combines Dense INT8 VNNI + non-zero Lexical TF-IDF via `score_gated_hybrid_rrf`.
  - Serves `POST /rank`, `GET /health`, and `GET /metrics` for `quad-soma-rs --rolm-dense-url`.
"""

from __future__ import annotations

import argparse
import array
import ctypes
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

from .dense_rolm import (
    BGE_QUERY_PREFIX,
    NativeAvx512RolmRouter,
    WordPieceTokenizer,
    _build_pos_plus_tt0_f32,
    lexical_tfidf_ranked,
    load_safetensors_f32,
    quantize_keys_int8,
    score_gated_hybrid_rrf,
)
from .system1_reflex import PerInstanceSystem1Engine

_LAYERS = 12
_SEQ = 128
_H = 384
_BATCH = 64


class _DenseRolmWeightsDesc(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_int),
        ("word_emb", ctypes.c_void_p),
        ("pos_tt", ctypes.c_void_p),
        ("emb_ln_w", ctypes.c_void_p),
        ("emb_ln_b", ctypes.c_void_p),
        ("w_q", ctypes.c_void_p * _LAYERS),
        ("b_q", ctypes.c_void_p * _LAYERS),
        ("w_k", ctypes.c_void_p * _LAYERS),
        ("b_k", ctypes.c_void_p * _LAYERS),
        ("w_v", ctypes.c_void_p * _LAYERS),
        ("b_v", ctypes.c_void_p * _LAYERS),
        ("w_o", ctypes.c_void_p * _LAYERS),
        ("b_o", ctypes.c_void_p * _LAYERS),
        ("ln1_w", ctypes.c_void_p * _LAYERS),
        ("ln1_b", ctypes.c_void_p * _LAYERS),
        ("w_ff1", ctypes.c_void_p * _LAYERS),
        ("b_ff1", ctypes.c_void_p * _LAYERS),
        ("w_ff2", ctypes.c_void_p * _LAYERS),
        ("b_ff2", ctypes.c_void_p * _LAYERS),
        ("ln2_w", ctypes.c_void_p * _LAYERS),
        ("ln2_b", ctypes.c_void_p * _LAYERS),
    ]


def _buf_ptr(raw: bytes, keepalive: list[Any]) -> int:
    buf = ctypes.create_string_buffer(raw, len(raw))
    keepalive.append(buf)
    return ctypes.addressof(buf)


class ResidentCudaBgeEmbedder:
    """Persistent `libdense_rolm_cuda.so` wrapper holding Q1 & B64 CUDA Graphs in VRAM."""

    def __init__(self, safetensors_path: str | Path, lib_path: str | Path | None = None) -> None:
        if lib_path is None:
            repo_root = Path(__file__).resolve().parents[2]
            lib_path = repo_root / "native" / "dense_rolm_cuda" / "libdense_rolm_cuda.so"
        self.lib_path = Path(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._lib.drolm_cuda_create.argtypes = [ctypes.POINTER(_DenseRolmWeightsDesc)]
        self._lib.drolm_cuda_create.restype = ctypes.c_void_p
        self._lib.drolm_cuda_embed_q1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._lib.drolm_cuda_embed_q1.restype = ctypes.c_int
        self._bucket_fns: list[tuple[int, Any, Any, Any]] = []
        for bsz, sym in ((4, "drolm_cuda_embed_b4"), (8, "drolm_cuda_embed_b8"), (16, "drolm_cuda_embed_b16")):
            fn = getattr(self._lib, sym, None)
            if fn is not None:
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_float),
                ]
                fn.restype = ctypes.c_int
                self._bucket_fns.append(
                    (bsz, fn, (ctypes.c_int32 * (bsz * _SEQ))(), (ctypes.c_float * (bsz * _H))())
                )
        self._lib.drolm_cuda_embed_b64.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._lib.drolm_cuda_embed_b64.restype = ctypes.c_int
        self._lib.drolm_cuda_device_name.restype = ctypes.c_char_p
        self._lib.drolm_cuda_destroy.argtypes = [ctypes.c_void_p]

        weights = load_safetensors_f32(safetensors_path)
        pos_tt = _build_pos_plus_tt0_f32(
            weights["embeddings.position_embeddings.weight"],
            weights["embeddings.token_type_embeddings.weight"],
            _SEQ,
        )
        vocab_size = int(weights["embeddings.word_embeddings.weight"].shape[0])

        keep: list[Any] = []
        desc = _DenseRolmWeightsDesc()
        desc.vocab_size = vocab_size
        desc.word_emb = _buf_ptr(weights["embeddings.word_embeddings.weight"].raw_le_f32, keep)
        desc.pos_tt = _buf_ptr(pos_tt.raw_le_f32, keep)
        desc.emb_ln_w = _buf_ptr(weights["embeddings.LayerNorm.weight"].raw_le_f32, keep)
        desc.emb_ln_b = _buf_ptr(weights["embeddings.LayerNorm.bias"].raw_le_f32, keep)

        for li in range(_LAYERS):
            p = f"encoder.layer.{li}"
            desc.w_q[li] = _buf_ptr(weights[f"{p}.attention.self.query.weight"].raw_le_f32, keep)
            desc.b_q[li] = _buf_ptr(weights[f"{p}.attention.self.query.bias"].raw_le_f32, keep)
            desc.w_k[li] = _buf_ptr(weights[f"{p}.attention.self.key.weight"].raw_le_f32, keep)
            desc.b_k[li] = _buf_ptr(weights[f"{p}.attention.self.key.bias"].raw_le_f32, keep)
            desc.w_v[li] = _buf_ptr(weights[f"{p}.attention.self.value.weight"].raw_le_f32, keep)
            desc.b_v[li] = _buf_ptr(weights[f"{p}.attention.self.value.bias"].raw_le_f32, keep)
            desc.w_o[li] = _buf_ptr(weights[f"{p}.attention.output.dense.weight"].raw_le_f32, keep)
            desc.b_o[li] = _buf_ptr(weights[f"{p}.attention.output.dense.bias"].raw_le_f32, keep)
            desc.ln1_w[li] = _buf_ptr(weights[f"{p}.attention.output.LayerNorm.weight"].raw_le_f32, keep)
            desc.ln1_b[li] = _buf_ptr(weights[f"{p}.attention.output.LayerNorm.bias"].raw_le_f32, keep)
            desc.w_ff1[li] = _buf_ptr(weights[f"{p}.intermediate.dense.weight"].raw_le_f32, keep)
            desc.b_ff1[li] = _buf_ptr(weights[f"{p}.intermediate.dense.bias"].raw_le_f32, keep)
            desc.w_ff2[li] = _buf_ptr(weights[f"{p}.output.dense.weight"].raw_le_f32, keep)
            desc.b_ff2[li] = _buf_ptr(weights[f"{p}.output.dense.bias"].raw_le_f32, keep)
            desc.ln2_w[li] = _buf_ptr(weights[f"{p}.output.LayerNorm.weight"].raw_le_f32, keep)
            desc.ln2_b[li] = _buf_ptr(weights[f"{p}.output.LayerNorm.bias"].raw_le_f32, keep)

        self._lock = threading.Lock()
        self._handle = self._lib.drolm_cuda_create(ctypes.byref(desc))
        if not self._handle:
            raise RuntimeError("drolm_cuda_create failed")
        self._q1_in = (ctypes.c_int32 * _SEQ)()
        self._q1_out = (ctypes.c_float * _H)()
        self._b64_in = (ctypes.c_int32 * (_BATCH * _SEQ))()
        self._b64_out = (ctypes.c_float * (_BATCH * _H))()

    @property
    def device_name(self) -> str:
        return self._lib.drolm_cuda_device_name().decode("utf-8", errors="replace")

    @property
    def graph_buckets(self) -> list[int]:
        return [1, *(b for b, _, _, _ in self._bucket_fns), _BATCH]

    def _run_bucket_unlocked(
        self,
        sub: Sequence[Sequence[int]],
        bsz: int,
        fn: Any,
        in_buf: Any,
        out_buf: Any,
    ) -> list[list[float]]:
        flat = array.array("i", [0] * (bsz * _SEQ))
        for r, row in enumerate(sub):
            lim = min(len(row), _SEQ)
            base = r * _SEQ
            flat[base : base + lim] = array.array("i", row[:lim])
        ctypes.memmove(in_buf, flat.tobytes(), bsz * _SEQ * 4)
        rc = fn(self._handle, in_buf, out_buf)
        if rc != 0:
            raise RuntimeError(f"drolm_cuda_embed_b{bsz} failed: {rc}")
        out_arr = array.array("f")
        out_arr.frombytes(ctypes.string_at(out_buf, len(sub) * _H * 4))
        return [out_arr[r * _H : (r + 1) * _H].tolist() for r in range(len(sub))]

    def embed_query_ids(self, ids_128: Sequence[int]) -> list[float]:
        arr_in = array.array("i", [0] * _SEQ)
        lim = min(len(ids_128), _SEQ)
        arr_in[:lim] = array.array("i", ids_128[:lim])
        with self._lock:
            ctypes.memmove(self._q1_in, arr_in.tobytes(), _SEQ * 4)
            rc = self._lib.drolm_cuda_embed_q1(self._handle, self._q1_in, self._q1_out)
            if rc != 0:
                raise RuntimeError(f"drolm_cuda_embed_q1 failed: {rc}")
            out_arr = array.array("f")
            out_arr.frombytes(ctypes.string_at(self._q1_out, _H * 4))
            return out_arr.tolist()

    def embed_batch_ids(self, rows_ids: Sequence[Sequence[int]]) -> list[list[float]]:
        n = len(rows_ids)
        if n == 0:
            return []
        if n == 1:
            return [self.embed_query_ids(rows_ids[0])]
        # Fallback if built without B4/B8/B16 buckets
        if not self._bucket_fns and n <= 12:
            return [self.embed_query_ids(row) for row in rows_ids]
        out: list[list[float]] = []
        with self._lock:
            pos = 0
            while pos < n:
                rem = n - pos
                if rem == 1:
                    row = rows_ids[pos]
                    arr_in = array.array("i", [0] * _SEQ)
                    lim = min(len(row), _SEQ)
                    arr_in[:lim] = array.array("i", row[:lim])
                    ctypes.memmove(self._q1_in, arr_in.tobytes(), _SEQ * 4)
                    rc = self._lib.drolm_cuda_embed_q1(self._handle, self._q1_in, self._q1_out)
                    if rc != 0:
                        raise RuntimeError(f"drolm_cuda_embed_q1 failed: {rc}")
                    out_arr = array.array("f")
                    out_arr.frombytes(ctypes.string_at(self._q1_out, _H * 4))
                    out.append(out_arr.tolist())
                    pos += 1
                    continue
                chosen = None
                for bsz, fn, in_buf, out_buf in self._bucket_fns:
                    if rem <= bsz:
                        chosen = (bsz, fn, in_buf, out_buf)
                        break
                if chosen is not None:
                    bsz, fn, in_buf, out_buf = chosen
                    out.extend(self._run_bucket_unlocked(rows_ids[pos : pos + rem], bsz, fn, in_buf, out_buf))
                    pos += rem
                else:
                    take = min(rem, _BATCH)
                    out.extend(
                        self._run_bucket_unlocked(
                            rows_ids[pos : pos + take],
                            _BATCH,
                            self._lib.drolm_cuda_embed_b64,
                            self._b64_in,
                            self._b64_out,
                        )
                    )
                    pos += take
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.drolm_cuda_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class DenseRolmService:
    """Thread-safe Read-Once/Loop-Many Dense ROLM v3 ranking service."""

    def __init__(
        self,
        embedder: ResidentCudaBgeEmbedder,
        tokenizer: WordPieceTokenizer,
        router: NativeAvx512RolmRouter,
        *,
        max_cache_entries: int = 256,
    ) -> None:
        self.embedder = embedder
        self.tokenizer = tokenizer
        self.router = router
        self.max_cache_entries = max_cache_entries
        self._cache_lock = threading.Lock()
        self._doc_cache: OrderedDict[str, tuple[Any, Any, Any, int]] = OrderedDict()
        self._stats_lock = threading.Lock()
        self.requests_total = 0
        self.cache_hits_total = 0
        self.total_embed_ms = 0.0
        self.total_route_us = 0.0
        self.total_req_ms = 0.0

    def _snippets_key(self, snippets: Sequence[str]) -> str:
        h = hashlib.sha256()
        h.update(f"{len(snippets)}:".encode("ascii"))
        for s in snippets:
            b = s.encode("utf-8", errors="replace")
            h.update(f"{len(b)}:".encode("ascii"))
            h.update(b)
        return h.hexdigest()

    def rank(self, query: str, snippets: Sequence[str], top_k: int = 3) -> dict[str, Any]:
        t0 = time.perf_counter()
        n = len(snippets)
        if n == 0:
            return {"positions": [], "cache_hit": False, "embed_ms": 0.0, "route_us": 0.0, "total_ms": 0.0}
        k_eff = max(1, min(int(top_k), n))
        doc_key = self._snippets_key(snippets)

        with self._cache_lock:
            cached = self._doc_cache.get(doc_key)
            if cached is not None:
                self._doc_cache.move_to_end(doc_key)

        t_emb0 = time.perf_counter()
        cache_hit = cached is not None
        if cached is None:
            encoded = [self.tokenizer.encode_fixed(s, _SEQ) for s in snippets]
            embs = self.embedder.embed_batch_ids(encoded)
            q_i8, scales, ksums, _, _ = quantize_keys_int8(embs)
            cached = (q_i8, scales, ksums, n)
            with self._cache_lock:
                self._doc_cache[doc_key] = cached
                if len(self._doc_cache) > self.max_cache_entries:
                    self._doc_cache.popitem(last=False)

        q_ids = self.tokenizer.encode_fixed(BGE_QUERY_PREFIX + query, _SEQ)
        q_vec = self.embedder.embed_query_ids(q_ids)
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        q_i8, scales, ksums, n_cached = cached
        k_cand = min(16, n_cached)
        t_rt0 = time.perf_counter_ns()
        if self.router is not None:
            q_arr = (ctypes.c_float * _H)(*q_vec)
            out_idx = (ctypes.c_int * k_cand)()
            out_sc = (ctypes.c_float * k_cand)()
            self.router._lib.ns_rolm_route_int8(
                q_arr, q_i8, scales, ksums, n_cached, _H, k_cand, out_idx, out_sc
            )
            dense_cands = [int(out_idx[i]) for i in range(k_cand)]
            top1_score = float(out_sc[0]) if k_cand > 0 else 0.0
        else:
            scored: list[tuple[float, int]] = []
            for idx in range(n_cached):
                base = idx * _H
                sc = float(scales[idx])
                dot = sum(q_vec[j] * float(q_i8[base + j]) for j in range(_H)) * sc
                scored.append((dot, idx))
            scored.sort(key=lambda x: x[0], reverse=True)
            dense_cands = [idx for _, idx in scored[:k_cand]]
            top1_score = scored[0][0] if scored else 0.0
        route_us = (time.perf_counter_ns() - t_rt0) / 1000.0

        lex_ranked = lexical_tfidf_ranked(query, snippets)
        positions = score_gated_hybrid_rrf(dense_cands, lex_ranked, top_k=k_eff)
        total_ms = (time.perf_counter() - t0) * 1000.0

        with self._stats_lock:
            self.requests_total += 1
            if cache_hit:
                self.cache_hits_total += 1
            self.total_embed_ms += embed_ms
            self.total_route_us += route_us
            self.total_req_ms += total_ms

        return {
            "positions": positions,
            "dense_top": dense_cands[:k_eff],
            "top1_dense_score": round(top1_score, 4),
            "cache_hit": cache_hit,
            "embed_ms": round(embed_ms, 3),
            "route_us": round(route_us, 2),
            "total_ms": round(total_ms, 3),
        }

    def snapshot_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            n = self.requests_total
            return {
                "requests_total": n,
                "cache_hits_total": self.cache_hits_total,
                "cache_entries": len(self._doc_cache),
                "mean_embed_ms": round(self.total_embed_ms / n, 3) if n else 0.0,
                "mean_route_us": round(self.total_route_us / n, 2) if n else 0.0,
                "mean_total_ms": round(self.total_req_ms / n, 3) if n else 0.0,
            }


def make_http_server(
    host: str,
    port: int,
    service: DenseRolmService,
    reflex: PerInstanceSystem1Engine | None = None,
) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                stats = service.snapshot_stats()
                payload: dict[str, Any] = {
                    "ok": True,
                    "status": "ok",
                    "engine": "dense_rolm_cuda_v3",
                    "device": service.embedder.device_name,
                    "cuda_graph_buckets": list(getattr(service.embedder, "graph_buckets", [1, _BATCH])),
                    "c_router_isa": getattr(service.router, "isa_info", "python-fallback"),
                    "reflex_enabled": reflex is not None,
                    **stats,
                }
                if reflex is not None:
                    payload["system1_instances"] = reflex.snapshot_instances()
                self._send_json(HTTPStatus.OK, payload)
            elif self.path == "/instances":
                self._send_json(
                    HTTPStatus.OK,
                    {"instances": reflex.snapshot_instances() if reflex is not None else {}},
                )
            elif self.path == "/metrics":
                st = service.snapshot_stats()
                lines = [
                    "# TYPE dense_rolm_requests_total counter",
                    f"dense_rolm_requests_total {st['requests_total']}",
                    "# TYPE dense_rolm_cache_hits_total counter",
                    f"dense_rolm_cache_hits_total {st['cache_hits_total']}",
                    "# TYPE dense_rolm_mean_total_ms gauge",
                    f"dense_rolm_mean_total_ms {st['mean_total_ms']}",
                    "# TYPE dense_rolm_mean_route_us gauge",
                    f"dense_rolm_mean_route_us {st['mean_route_us']}",
                ]
                if reflex is not None:
                    for iid, ist in reflex.snapshot_instances().items():
                        lbl = iid.replace('"', "")
                        lines.append(f'system1_reflex_scans_total{{instance="{lbl}"}} {ist["scans"]}')
                        lines.append(f'system1_reflex_taints_detected_total{{instance="{lbl}"}} {ist["taints_detected"]}')
                        lines.append(f'system1_reflex_taints_stripped_total{{instance="{lbl}"}} {ist["taints_stripped"]}')
                        lines.append(f'system1_reflex_rolm_compressed_total{{instance="{lbl}"}} {ist["rolm_compressed"]}')
                lines.append("")
                raw = "\n".join(lines).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in ("/rank", "/reflex"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 8 * 1024 * 1024:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid body length"})
                    return
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/rank":
                    query = str(body.get("query") or "")
                    snippets = [str(x) for x in (body.get("snippets") or [])]
                    top_k = int(body.get("top_k") or 3)
                    res = service.rank(query, snippets, top_k=top_k)
                    self._send_json(HTTPStatus.OK, res)
                else:
                    if reflex is None:
                        self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "reflex engine not enabled"})
                        return
                    res = reflex.reflex_observation(
                        instance_id=str(body.get("instance_id") or "default"),
                        query=str(body.get("query") or ""),
                        observation=str(body.get("observation") or ""),
                        compress=bool(body.get("compress", True)),
                        sanitize=bool(body.get("sanitize", True)),
                        rolm_threshold_chars=(
                            int(body["rolm_threshold_chars"]) if body.get("rolm_threshold_chars") is not None else None
                        ),
                        top_k=(int(body["top_k"]) if body.get("top_k") is not None else None),
                    )
                    self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return _Server((host, port), _Handler)


class PortableCpuEmbedder:
    """Zero-dependency CPU fallback embedder (`D=384`, L2-normalized) for laptops/CI without CUDA.

    Implements the exact `embed_query_ids` / `embed_batch_ids` contract expected by
    `DenseRolmService` and `PerInstanceSystem1Engine` using signed feature hashing over
    token IDs and bigrams so `quad-soma up --profile cpu-reflex` boots in <50 ms anywhere.
    """

    def __init__(self, device_name: str = "CPU (portable-hash-384)") -> None:
        self.device_name = device_name
        self.graph_buckets = [1]

    def _embed_one(self, ids: Sequence[int]) -> list[float]:
        vec = [0.0] * _H
        active = [int(t) for t in ids if int(t) not in (0, 101, 102)]
        if not active:
            return vec
        for i, tok in enumerate(active):
            h1 = (tok * 2654435761) & 0xFFFFFFFF
            vec[h1 % _H] += 1.0 if (h1 & 0x10000) == 0 else -1.0
            if i + 1 < len(active):
                bg = ((tok * 1000003) ^ (active[i + 1] * 2654435761)) & 0xFFFFFFFF
                vec[bg % _H] += 0.5 if (bg & 0x10000) == 0 else -0.5
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            inv = 1.0 / norm
            vec = [v * inv for v in vec]
        return vec

    def embed_query_ids(self, ids: Sequence[int]) -> list[float]:
        return self._embed_one(ids)

    def embed_batch_ids(self, id_rows: Sequence[Sequence[int]]) -> list[list[float]]:
        return [self._embed_one(row) for row in id_rows]

    def close(self) -> None:
        return


class PortableWhitespaceTokenizer:
    """Zero-dependency tokenizer fallback when no `bge-tokenizer.json` file is supplied."""

    _TOK_RE = re.compile(r"[a-z0-9_./:-]+")

    def encode_fixed(self, text: str, max_len: int = _SEQ) -> list[int]:
        toks = self._TOK_RE.findall((text or "").lower())
        ids = [101]
        for t in toks[: max(0, max_len - 2)]:
            digest = hashlib.blake2b(t.encode("utf-8"), digest_size=4).digest()
            ids.append(1000 + (int.from_bytes(digest, "little") % 29000))
        ids.append(102)
        if len(ids) < max_len:
            ids.extend([0] * (max_len - len(ids)))
        return ids[:max_len]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--safetensors", default="", help="Path to bge-small-en-v1.5 model.safetensors")
    ap.add_argument("--tokenizer", default="", help="Path to bge-small-en-v1.5 tokenizer.json")
    ap.add_argument("--backend", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--cuda-lib", default=None, help="Optional path to libdense_rolm_cuda.so")
    ap.add_argument("--avx-lib", default=None, help="Optional path to libneuralsplice_avx512.so")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18085)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    use_cuda = args.backend == "cuda"
    if args.backend == "auto" and args.safetensors and Path(args.safetensors).is_file():
        default_lib = (
            Path(args.cuda_lib)
            if args.cuda_lib
            else Path(__file__).resolve().parents[2] / "native" / "dense_rolm_cuda" / "libdense_rolm_cuda.so"
        )
        use_cuda = default_lib.is_file()

    if use_cuda:
        if not args.safetensors or not args.tokenizer:
            raise SystemExit("--backend cuda requires --safetensors and --tokenizer")
        embedder: Any = ResidentCudaBgeEmbedder(args.safetensors, lib_path=args.cuda_lib)
        tok: Any = WordPieceTokenizer.from_tokenizer_json(args.tokenizer)
        router: Any = NativeAvx512RolmRouter(lib_path=args.avx_lib)
    else:
        embedder = PortableCpuEmbedder()
        tok = (
            WordPieceTokenizer.from_tokenizer_json(args.tokenizer)
            if args.tokenizer and Path(args.tokenizer).is_file()
            else PortableWhitespaceTokenizer()
        )
        try:
            router = NativeAvx512RolmRouter(lib_path=args.avx_lib)
        except Exception:
            router = None

    svc = DenseRolmService(embedder, tok, router)
    reflex = PerInstanceSystem1Engine(embedder, tok)
    # Warm up all CUDA Graph buckets (Q1/B4/B8/B16/B64) so the first cold request hits P0 speed.
    warm_row = tok.encode_fixed("Startup warmup check for CUDA graph bucket readiness.", _SEQ)
    for bsz in embedder.graph_buckets:
        embedder.embed_batch_ids([warm_row] * bsz)
    srv = make_http_server(args.host, args.port, svc, reflex=reflex)
    router_isa = getattr(router, "isa_info", "python-fallback")
    print(
        f"dense-rolm-v3 + reflex-s1 listening on http://{args.host}:{args.port} "
        f"device={embedder.device_name!r} router={router_isa!r} "
        f"ready_ms={(time.perf_counter() - t0) * 1000.0:.1f}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        embedder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
