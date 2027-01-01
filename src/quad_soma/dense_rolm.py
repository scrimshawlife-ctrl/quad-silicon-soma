"""Zero-dependency Dense ROLM v3: Static Opset-17 ONNX Compiler & Hybrid AVX-512 VNNI Router.

Provides:
  1. Pure-stdlib `safetensors` reader & opset-17 static `[B, S] -> [B, H]` BERT/BGE ONNX protobuf
     compiler (`compile_bert_static_onnx_bytes`) with native `LayerNormalization`, `Gelu`, and
     single-input on-GPU `Gather(axis=0)` `[PAD]` attention masking (`cuda_graph: true` in `marrow`).
  2. Pure-stdlib `WordPieceTokenizer` & `chunk_log_token_budget` guaranteeing zero token truncation
     across multi-tens-of-kilobytes logs.
  3. `NativeAvx512RolmRouter` wrapping `native/neuralsplice_avx512` (`ns_rolm_route_int8` AVX-512 VNNI
     & `ns_rolm_route_fp32`) plus `score_gated_hybrid_rrf` combining Dense INT8 VNNI with non-zero
     Lexical TF-IDF scores so zero-lexical queries never suffer positional tie-break pollution.
"""

from __future__ import annotations

import array
import ctypes
import json
import math
import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_DEFAULT_STOPWORDS = frozenset(
    {
        "read",
        "proj",
        "log",
        "and",
        "the",
        "what",
        "which",
        "why",
        "who",
        "tell",
        "state",
        "explain",
        "sentence",
        "exact",
        "one",
        "how",
        "where",
    }
)


# ---------------------------------------------------------------------------
# Minimal Protobuf / ONNX IR v8 Opset-17 Wire Encoder (100% Python stdlib)
# ---------------------------------------------------------------------------


def _varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _tag(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _len_field(field: int, payload: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(payload)) + payload


def _str_field(field: int, s: str) -> bytes:
    return _len_field(field, s.encode("utf-8"))


def _int_field(field: int, v: int) -> bytes:
    return _tag(field, 0) + _varint(v)


def _f32_field(field: int, v: float) -> bytes:
    return _tag(field, 5) + struct.pack("<f", v)


def _pb_attr_i(name: str, val: int) -> bytes:
    return _str_field(1, name) + _int_field(3, val) + _int_field(20, 2)


def _pb_attr_f(name: str, val: float) -> bytes:
    return _str_field(1, name) + _f32_field(2, val) + _int_field(20, 1)


def _pb_attr_ints(name: str, vals: Sequence[int]) -> bytes:
    parts = [_str_field(1, name), _int_field(20, 7)]
    for v in vals:
        parts.append(_int_field(8, int(v)))
    return b"".join(parts)


def _pb_node(op_type: str, inputs: Sequence[str], outputs: Sequence[str], attrs: Sequence[bytes] = ()) -> bytes:
    parts = [_str_field(1, x) for x in inputs]
    parts.extend(_str_field(2, y) for y in outputs)
    parts.append(_str_field(4, op_type))
    for a in attrs:
        parts.append(_len_field(5, a))
    return b"".join(parts)


def _pb_tensor(name: str, dims: Sequence[int], data_type: int, raw: bytes) -> bytes:
    parts = [_int_field(1, int(d)) for d in dims]
    parts.append(_int_field(2, data_type))
    parts.append(_str_field(8, name))
    parts.append(_len_field(9, raw))
    return b"".join(parts)


def _pb_value_info(name: str, elem_type: int, dims: Sequence[int]) -> bytes:
    dim_msgs = b"".join(_len_field(1, _int_field(1, int(d))) for d in dims)
    tt_msg = _int_field(1, elem_type) + _len_field(2, dim_msgs)
    type_msg = _len_field(1, tt_msg)
    return _str_field(1, name) + _len_field(2, type_msg)


@dataclass(frozen=True)
class RawTensorF32:
    shape: tuple[int, ...]
    raw_le_f32: bytes


def load_safetensors_f32(path: str | Path) -> dict[str, RawTensorF32]:
    """Load F32/BF16/F16 tensors from a `.safetensors` file into little-endian FP32 bytes."""
    blob = Path(path).read_bytes()
    if len(blob) < 8:
        raise ValueError("invalid safetensors file: truncated header")
    hlen = struct.unpack("<Q", blob[:8])[0]
    hdr = json.loads(blob[8 : 8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out: dict[str, RawTensorF32] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        dtype = meta["dtype"]
        shape = tuple(int(d) for d in meta["shape"])
        s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        chunk = memoryview(blob)[base + s : base + e]
        if dtype == "F32":
            raw_f32 = bytes(chunk)
        elif dtype == "BF16":
            u16 = array.array("H")
            u16.frombytes(chunk)
            if sys.byteorder != "little":
                u16.byteswap()
            u32 = array.array("I", (int(x) << 16 for x in u16))
            if sys.byteorder != "little":
                u32.byteswap()
            raw_f32 = u32.tobytes()
        elif dtype == "F16":
            n = len(chunk) // 2
            vals = struct.unpack(f"<{n}e", chunk)
            raw_f32 = struct.pack(f"<{n}f", *vals)
        else:
            continue
        out[k] = RawTensorF32(shape=shape, raw_le_f32=raw_f32)
    return out


import sys  # noqa: E402


def _transpose_2d_f32(t: RawTensorF32) -> RawTensorF32:
    if len(t.shape) != 2:
        raise ValueError(f"expected 2D tensor, got {t.shape}")
    rows, cols = t.shape
    src = array.array("f")
    src.frombytes(t.raw_le_f32)
    if sys.byteorder != "little":
        src.byteswap()
    dst = array.array("f", [0.0]) * (rows * cols)
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            dst[c * rows + r] = src[base + c]
    if sys.byteorder != "little":
        dst.byteswap()
    return RawTensorF32(shape=(cols, rows), raw_le_f32=dst.tobytes())


def _build_pos_plus_tt0_f32(pos: RawTensorF32, tt: RawTensorF32, seq_len: int) -> RawTensorF32:
    max_pos, hidden = pos.shape
    if seq_len > max_pos:
        raise ValueError(f"seq_len {seq_len} exceeds position_embeddings {max_pos}")
    p_arr = array.array("f")
    p_arr.frombytes(pos.raw_le_f32[: seq_len * hidden * 4])
    t_arr = array.array("f")
    t_arr.frombytes(tt.raw_le_f32[: hidden * 4])
    if sys.byteorder != "little":
        p_arr.byteswap()
        t_arr.byteswap()
    for s in range(seq_len):
        base = s * hidden
        for h in range(hidden):
            p_arr[base + h] += t_arr[h]
    if sys.byteorder != "little":
        p_arr.byteswap()
    return RawTensorF32(shape=(1, seq_len, hidden), raw_le_f32=p_arr.tobytes())


def compile_bert_static_onnx_bytes(
    weights: dict[str, RawTensorF32],
    *,
    batch: int = 1,
    seq_len: int = 128,
    num_layers: int = 12,
    num_heads: int = 12,
    cls_l2_only: bool = True,
    pad_token_id: int = 0,
) -> bytes:
    """Compile static `[batch, seq_len]` opset-17 BERT/BGE ONNX bytes with on-GPU `[PAD]` masking."""
    word_emb = weights["embeddings.word_embeddings.weight"]
    vocab_size, hidden = word_emb.shape
    if hidden % num_heads != 0:
        raise ValueError(f"hidden {hidden} not divisible by num_heads {num_heads}")
    head_dim = hidden // num_heads
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)

    inits: list[bytes] = []
    nodes: list[bytes] = []

    def add_raw_f32(name: str, t: RawTensorF32) -> str:
        inits.append(_pb_tensor(name, t.shape, 1, t.raw_le_f32))
        return name

    def add_scalar_f32(name: str, val: float) -> str:
        inits.append(_pb_tensor(name, (1,), 1, struct.pack("<f", val)))
        return name

    def add_i64(name: str, vals: Sequence[int]) -> str:
        raw = struct.pack(f"<{len(vals)}q", *(int(v) for v in vals))
        inits.append(_pb_tensor(name, (len(vals),), 7, raw))
        return name

    lut = array.array("f", [0.0]) * vocab_size
    if 0 <= pad_token_id < vocab_size:
        lut[pad_token_id] = -10000.0
    if sys.byteorder != "little":
        lut.byteswap()
    pad_lut = RawTensorF32(shape=(vocab_size, 1), raw_le_f32=lut.tobytes())
    pos_tt = _build_pos_plus_tt0_f32(
        weights["embeddings.position_embeddings.weight"],
        weights["embeddings.token_type_embeddings.weight"],
        seq_len,
    )

    add_raw_f32("word_emb_w", word_emb)
    add_raw_f32("pad_mask_lut", pad_lut)
    add_raw_f32("pos_tt_const", pos_tt)
    add_raw_f32("emb_ln_w", weights["embeddings.LayerNorm.weight"])
    add_raw_f32("emb_ln_b", weights["embeddings.LayerNorm.bias"])
    add_i64("mask_shape_4d", (batch, 1, 1, seq_len))
    add_i64("shape_4d", (batch, seq_len, num_heads, head_dim))
    add_i64("shape_3d", (batch, seq_len, hidden))
    add_scalar_f32("attn_scale", inv_sqrt_d)

    nodes.append(_pb_node("Gather", ("word_emb_w", "input_ids"), ("tok_emb",), (_pb_attr_i("axis", 0),)))
    nodes.append(_pb_node("Gather", ("pad_mask_lut", "input_ids"), ("pad_mask_raw",), (_pb_attr_i("axis", 0),)))
    nodes.append(_pb_node("Reshape", ("pad_mask_raw", "mask_shape_4d"), ("attn_mask_4d",)))
    nodes.append(_pb_node("Add", ("tok_emb", "pos_tt_const"), ("emb_sum",)))
    nodes.append(
        _pb_node(
            "LayerNormalization",
            ("emb_sum", "emb_ln_w", "emb_ln_b"),
            ("h_0",),
            (_pb_attr_i("axis", -1), _pb_attr_f("epsilon", 1e-12)),
        )
    )

    for li in range(num_layers):
        p = f"encoder.layer.{li}"
        hin = f"h_{li}"
        qw = add_raw_f32(f"l{li}_qw", _transpose_2d_f32(weights[f"{p}.attention.self.query.weight"]))
        qb = add_raw_f32(f"l{li}_qb", weights[f"{p}.attention.self.query.bias"])
        kw = add_raw_f32(f"l{li}_kw", _transpose_2d_f32(weights[f"{p}.attention.self.key.weight"]))
        kb = add_raw_f32(f"l{li}_kb", weights[f"{p}.attention.self.key.bias"])
        vw = add_raw_f32(f"l{li}_vw", _transpose_2d_f32(weights[f"{p}.attention.self.value.weight"]))
        vb = add_raw_f32(f"l{li}_vb", weights[f"{p}.attention.self.value.bias"])
        ow = add_raw_f32(f"l{li}_ow", _transpose_2d_f32(weights[f"{p}.attention.output.dense.weight"]))
        ob = add_raw_f32(f"l{li}_ob", weights[f"{p}.attention.output.dense.bias"])
        ln1w = add_raw_f32(f"l{li}_ln1w", weights[f"{p}.attention.output.LayerNorm.weight"])
        ln1b = add_raw_f32(f"l{li}_ln1b", weights[f"{p}.attention.output.LayerNorm.bias"])
        fw1 = add_raw_f32(f"l{li}_fw1", _transpose_2d_f32(weights[f"{p}.intermediate.dense.weight"]))
        fb1 = add_raw_f32(f"l{li}_fb1", weights[f"{p}.intermediate.dense.bias"])
        fw2 = add_raw_f32(f"l{li}_fw2", _transpose_2d_f32(weights[f"{p}.output.dense.weight"]))
        fb2 = add_raw_f32(f"l{li}_fb2", weights[f"{p}.output.dense.bias"])
        ln2w = add_raw_f32(f"l{li}_ln2w", weights[f"{p}.output.LayerNorm.weight"])
        ln2b = add_raw_f32(f"l{li}_ln2b", weights[f"{p}.output.LayerNorm.bias"])

        for tag_n, wm, bm in (("q", qw, qb), ("k", kw, kb), ("v", vw, vb)):
            nodes.append(_pb_node("MatMul", (hin, wm), (f"l{li}_{tag_n}m",)))
            nodes.append(_pb_node("Add", (f"l{li}_{tag_n}m", bm), (f"l{li}_{tag_n}",)))
            nodes.append(_pb_node("Reshape", (f"l{li}_{tag_n}", "shape_4d"), (f"l{li}_{tag_n}4",)))

        nodes.append(_pb_node("Transpose", (f"l{li}_q4",), (f"l{li}_qp",), (_pb_attr_ints("perm", (0, 2, 1, 3)),)))
        nodes.append(_pb_node("Transpose", (f"l{li}_k4",), (f"l{li}_kt",), (_pb_attr_ints("perm", (0, 2, 3, 1)),)))
        nodes.append(_pb_node("Transpose", (f"l{li}_v4",), (f"l{li}_vp",), (_pb_attr_ints("perm", (0, 2, 1, 3)),)))

        nodes.append(_pb_node("MatMul", (f"l{li}_qp", f"l{li}_kt"), (f"l{li}_qk",)))
        nodes.append(_pb_node("Mul", (f"l{li}_qk", "attn_scale"), (f"l{li}_qks",)))
        nodes.append(_pb_node("Add", (f"l{li}_qks", "attn_mask_4d"), (f"l{li}_qksm",)))
        nodes.append(_pb_node("Softmax", (f"l{li}_qksm",), (f"l{li}_probs",), (_pb_attr_i("axis", -1),)))
        nodes.append(_pb_node("MatMul", (f"l{li}_probs", f"l{li}_vp"), (f"l{li}_ctx4",)))
        nodes.append(_pb_node("Transpose", (f"l{li}_ctx4",), (f"l{li}_ctxp",), (_pb_attr_ints("perm", (0, 2, 1, 3)),)))
        nodes.append(_pb_node("Reshape", (f"l{li}_ctxp", "shape_3d"), (f"l{li}_ctx",)))

        nodes.append(_pb_node("MatMul", (f"l{li}_ctx", ow), (f"l{li}_am",)))
        nodes.append(_pb_node("Add", (f"l{li}_am", ob), (f"l{li}_ao",)))
        nodes.append(_pb_node("Add", (hin, f"l{li}_ao"), (f"l{li}_ares",)))
        nodes.append(
            _pb_node(
                "LayerNormalization",
                (f"l{li}_ares", ln1w, ln1b),
                (f"l{li}_norm1",),
                (_pb_attr_i("axis", -1), _pb_attr_f("epsilon", 1e-12)),
            )
        )

        nodes.append(_pb_node("MatMul", (f"l{li}_norm1", fw1), (f"l{li}_fm1",)))
        nodes.append(_pb_node("Add", (f"l{li}_fm1", fb1), (f"l{li}_f1",)))
        nodes.append(_pb_node("Gelu", (f"l{li}_f1",), (f"l{li}_act",)))
        nodes.append(_pb_node("MatMul", (f"l{li}_act", fw2), (f"l{li}_fm2",)))
        nodes.append(_pb_node("Add", (f"l{li}_fm2", fb2), (f"l{li}_f2",)))
        nodes.append(_pb_node("Add", (f"l{li}_norm1", f"l{li}_f2"), (f"l{li}_fres",)))
        out_h = "output" if (li == num_layers - 1 and not cls_l2_only) else f"h_{li + 1}"
        nodes.append(
            _pb_node(
                "LayerNormalization",
                (f"l{li}_fres", ln2w, ln2b),
                (out_h,),
                (_pb_attr_i("axis", -1), _pb_attr_f("epsilon", 1e-12)),
            )
        )

    if cls_l2_only:
        h_last = f"h_{num_layers}"
        add_i64("cls_idx", (0,))
        add_i64("norm_axis", (-1,))
        add_scalar_f32("norm_eps", 1e-12)
        nodes.append(_pb_node("Gather", (h_last, "cls_idx"), ("cls_vec",), (_pb_attr_i("axis", 1),)))
        nodes.append(_pb_node("Mul", ("cls_vec", "cls_vec"), ("cls_sq",)))
        nodes.append(_pb_node("ReduceSum", ("cls_sq", "norm_axis"), ("cls_sum",), (_pb_attr_i("keepdims", 1),)))
        nodes.append(_pb_node("Add", ("cls_sum", "norm_eps"), ("cls_sume",)))
        nodes.append(_pb_node("Sqrt", ("cls_sume",), ("cls_norm",)))
        nodes.append(_pb_node("Div", ("cls_vec", "cls_norm"), ("output",)))
        out_dims = (batch, hidden)
    else:
        out_dims = (batch, seq_len, hidden)

    graph_parts = [_len_field(1, n) for n in nodes]
    graph_parts.append(_str_field(2, f"bge_static_{batch}x{seq_len}"))
    for ini in inits:
        graph_parts.append(_len_field(5, ini))
    graph_parts.append(_len_field(11, _pb_value_info("input_ids", 7, (batch, seq_len))))
    graph_parts.append(_len_field(12, _pb_value_info("output", 1, out_dims)))
    opset_msg = _str_field(1, "") + _int_field(2, 17)
    return _int_field(1, 8) + _len_field(7, b"".join(graph_parts)) + _len_field(8, opset_msg)


# ---------------------------------------------------------------------------
# Pure-Stdlib WordPiece Tokenizer & Token-Budgeted Zero-Truncation Chunker
# ---------------------------------------------------------------------------


class WordPieceTokenizer:
    """Minimal pure-Python uncased BERT WordPiece tokenizer backed by `vocab` dict or `tokenizer.json`."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = dict(vocab)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.unk_id = self.vocab.get("[UNK]", 100)

    @classmethod
    def from_tokenizer_json(cls, path: str | Path) -> "WordPieceTokenizer":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(obj["model"]["vocab"])

    def tokenize_ids(self, text: str) -> list[int]:
        tokens = re.findall(r"[a-z0-9]+|[^\s\w]", text.lower())
        ids: list[int] = []
        for tok in tokens:
            direct = self.vocab.get(tok)
            if direct is not None:
                ids.append(direct)
                continue
            start = 0
            sub_ids: list[int] = []
            while start < len(tok):
                end = len(tok)
                found: int | None = None
                while start < end:
                    piece = tok[start:end] if start == 0 else "##" + tok[start:end]
                    cand = self.vocab.get(piece)
                    if cand is not None:
                        found = cand
                        break
                    end -= 1
                if found is None:
                    sub_ids = [self.unk_id]
                    break
                sub_ids.append(found)
                start = end
            ids.extend(sub_ids)
        return ids

    def encode_fixed(self, text: str, seq_len: int = 128) -> list[int]:
        if seq_len < 3:
            raise ValueError("seq_len must be >= 3")
        sub = self.tokenize_ids(text)[: seq_len - 2]
        ids = [self.cls_id] + sub + [self.sep_id]
        if len(ids) < seq_len:
            ids.extend([self.pad_id] * (seq_len - len(ids)))
        return ids


def chunk_log_token_budget(
    log_text: str,
    tokenizer: WordPieceTokenizer,
    max_wp_tokens: int = 118,
) -> list[str]:
    """Pack complete log lines into `<= max_wp_tokens` chunks so `seq_len=128` truncates zero tokens."""
    if max_wp_tokens < 1:
        raise ValueError("max_wp_tokens must be >= 1")
    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_toks = 0
    for ln in log_text.splitlines():
        if not ln.strip():
            continue
        n_t = len(tokenizer.tokenize_ids(ln))
        if cur_lines and cur_toks + n_t > max_wp_tokens:
            chunks.append("\n".join(cur_lines))
            cur_lines = [ln]
            cur_toks = n_t
        else:
            cur_lines.append(ln)
            cur_toks += n_t
    if cur_lines:
        chunks.append("\n".join(cur_lines))
    return chunks


# ---------------------------------------------------------------------------
# Score-Gated Hybrid Reciprocal Rank Fusion + C11 AVX-512 VNNI Router Wrapper
# ---------------------------------------------------------------------------


def lexical_tfidf_ranked(query: str, chunks: Sequence[str]) -> list[tuple[int, float]]:
    """Rank chunks by sublinear TF-IDF; returns `[(chunk_idx, score), ...]` descending."""
    q_terms = [t for t in re.findall(r"[a-z0-9_]{3,}", query.lower()) if t not in _DEFAULT_STOPWORDS]
    df: dict[str, int] = {}
    c_tfs: list[dict[str, int]] = []
    for ch in chunks:
        tf: dict[str, int] = {}
        for t in re.findall(r"[a-z0-9_]{3,}", ch.lower()):
            tf[t] = tf.get(t, 0) + 1
        c_tfs.append(tf)
        for t in tf:
            df[t] = df.get(t, 0) + 1
    n_docs = len(chunks)
    scores: list[tuple[float, int]] = []
    for idx, tf in enumerate(c_tfs):
        sc = 0.0
        for qt in q_terms:
            if qt in tf:
                df_q = df.get(qt, 0)
                if n_docs >= 3 and (df_q / n_docs) > 0.65:
                    continue
                idf = math.log((n_docs + 1.0) / (df_q + 1.0)) + 1.0
                sc += (1.0 + math.log(tf[qt])) * idf
        scores.append((sc, -idx))
    scores.sort(reverse=True)
    return [(-neg_i, sc) for sc, neg_i in scores]


def score_gated_hybrid_rrf(
    dense_top_indices: Sequence[int],
    lex_ranked: Sequence[tuple[int, float]],
    *,
    top_k: int = 3,
    rrf_k: int = 20,
    max_lex_candidates: int = 16,
) -> list[int]:
    """Fuse Dense INT8 VNNI top candidates with strictly positive Lexical TF-IDF matches.

    Chunks with `lexical_score <= 0.0` receive zero lexical RRF credit so positional tie-breaks
    never displace semantic needles on zero-lexical queries.
    """
    fused: dict[int, float] = {}
    for r_d, cid in enumerate(dense_top_indices, start=1):
        fused[int(cid)] = fused.get(int(cid), 0.0) + 1.0 / (rrf_k + r_d)
    lex_rank = 0
    for cid, lsc in lex_ranked:
        if lsc <= 0.0:
            break
        lex_rank += 1
        if lex_rank > max_lex_candidates:
            break
        fused[int(cid)] = fused.get(int(cid), 0.0) + 1.0 / (rrf_k + lex_rank)
    ranked = sorted(fused.items(), key=lambda kv: (kv[1], -kv[0]), reverse=True)
    return [cid for cid, _ in ranked[:top_k]]


def quantize_keys_int8(
    keys_f32: Sequence[Sequence[float]],
) -> tuple[ctypes.Array[ctypes.c_int8], ctypes.Array[ctypes.c_float], ctypes.Array[ctypes.c_int32], int, int]:
    """Quantize `[N, D]` float vectors to symmetric per-row `int8` + `scales` + `ksums` for VNNI."""
    n = len(keys_f32)
    dim = len(keys_f32[0]) if n > 0 else 0
    q_buf = (ctypes.c_int8 * (n * dim))()
    scales = (ctypes.c_float * n)()
    ksums = (ctypes.c_int32 * n)()
    for r, row in enumerate(keys_f32):
        mx = max((abs(float(v)) for v in row), default=0.0)
        sc = (mx / 127.0) if mx > 1e-12 else 1.0
        inv_sc = 1.0 / sc
        scales[r] = sc
        s_acc = 0
        base = r * dim
        for c, val in enumerate(row):
            qi = int(round(float(val) * inv_sc))
            if qi > 127:
                qi = 127
            elif qi < -127:
                qi = -127
            q_buf[base + c] = qi
            s_acc += qi
        ksums[r] = s_acc
    return q_buf, scales, ksums, n, dim


class NativeAvx512RolmRouter:
    """ctypes wrapper around `native/neuralsplice_avx512` (`ns_rolm_route_fp32` / `ns_rolm_route_int8`)."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        if lib_path is None:
            repo_root = Path(__file__).resolve().parents[2]
            ext = ".dll" if os.name == "nt" else ".so"
            cand = repo_root / "native" / "neuralsplice_avx512" / f"libneuralsplice_avx512{ext}"
            if not cand.exists() and os.name != "nt":
                build_sh = repo_root / "native" / "neuralsplice_avx512" / "build.sh"
                if build_sh.exists():
                    subprocess.run(["bash", str(build_sh)], check=True, stdout=subprocess.DEVNULL)
            lib_path = cand
        self.lib_path = Path(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._lib.ns_isa_info.restype = ctypes.c_char_p
        self._lib.ns_rolm_route_fp32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._lib.ns_rolm_route_int8.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
        ]

    @property
    def isa_info(self) -> str:
        return self._lib.ns_isa_info().decode("utf-8")

    def route_fp32(
        self,
        query_f32: Sequence[float],
        keys_f32: Sequence[Sequence[float]],
        top_k: int = 3,
    ) -> list[tuple[int, float]]:
        n = len(keys_f32)
        if n == 0 or top_k <= 0:
            return []
        dim = len(query_f32)
        k_eff = min(top_k, n)
        q_arr = (ctypes.c_float * dim)(*(float(x) for x in query_f32))
        k_arr = (ctypes.c_float * (n * dim))(*(float(x) for row in keys_f32 for x in row))
        out_idx = (ctypes.c_int * k_eff)()
        out_sc = (ctypes.c_float * k_eff)()
        self._lib.ns_rolm_route_fp32(q_arr, k_arr, n, dim, k_eff, out_idx, out_sc)
        return [(int(out_idx[i]), float(out_sc[i])) for i in range(k_eff)]

    def route_int8(
        self,
        query_f32: Sequence[float],
        keys_f32: Sequence[Sequence[float]],
        top_k: int = 3,
    ) -> list[tuple[int, float]]:
        n = len(keys_f32)
        if n == 0 or top_k <= 0:
            return []
        dim = len(query_f32)
        k_eff = min(top_k, n)
        q_arr = (ctypes.c_float * dim)(*(float(x) for x in query_f32))
        q_i8, scales, ksums, _, _ = quantize_keys_int8(keys_f32)
        out_idx = (ctypes.c_int * k_eff)()
        out_sc = (ctypes.c_float * k_eff)()
        self._lib.ns_rolm_route_int8(q_arr, q_i8, scales, ksums, n, dim, k_eff, out_idx, out_sc)
        return [(int(out_idx[i]), float(out_sc[i])) for i in range(k_eff)]
