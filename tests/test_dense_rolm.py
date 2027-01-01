"""Unit tests for zero-dependency Dense ROLM v3 ONNX compiler & C11 AVX-512 VNNI hybrid router."""

from __future__ import annotations

import json
import math
import os
import random
import struct
from pathlib import Path

import pytest

from quad_soma.dense_rolm import (
    NativeAvx512RolmRouter,
    WordPieceTokenizer,
    chunk_log_token_budget,
    compile_bert_static_onnx_bytes,
    lexical_tfidf_ranked,
    load_safetensors_f32,
    score_gated_hybrid_rrf,
)


def _write_mini_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float]]]) -> None:
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (shape, vals) in tensors.items():
        raw = struct.pack(f"<{len(vals)}f", *vals)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


def test_wordpiece_and_token_budget_zero_truncation() -> None:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "2026": 4,
        "-": 5,
        "12": 6,
        "info": 7,
        "worker": 8,
        "##01": 9,
        "helios": 10,
        "7": 11,
    }
    tok = WordPieceTokenizer(vocab)
    ids = tok.encode_fixed("2026-12 INFO worker01 helios-7", seq_len=16)
    assert len(ids) == 16
    assert ids[0] == 2  # [CLS]
    assert 9 in ids  # ##01 subword match
    assert ids[-1] == 0  # [PAD]

    lines = [f"2026-12 INFO worker01 line-{i}" for i in range(25)]
    lines[17] = "2026-12 INFO helios-7 standby takeover"
    log_txt = "\n".join(lines)
    chunks = chunk_log_token_budget(log_txt, tok, max_wp_tokens=18)
    assert len(chunks) >= 8
    for ch in chunks:
        assert len(tok.tokenize_ids(ch)) <= 18
    assert any("helios-7" in ch for ch in chunks)


def test_compile_bert_static_onnx_opset17_from_safetensors(tmp_path: Path) -> None:
    rng = random.Random(42)
    vocab, hidden, heads, inter, max_pos = 32, 16, 2, 32, 16

    def rand_floats(n: int) -> list[float]:
        return [rng.uniform(-0.1, 0.1) for _ in range(n)]

    tensors: dict[str, tuple[list[int], list[float]]] = {
        "embeddings.word_embeddings.weight": ([vocab, hidden], rand_floats(vocab * hidden)),
        "embeddings.position_embeddings.weight": ([max_pos, hidden], rand_floats(max_pos * hidden)),
        "embeddings.token_type_embeddings.weight": ([2, hidden], rand_floats(2 * hidden)),
        "embeddings.LayerNorm.weight": ([hidden], [1.0] * hidden),
        "embeddings.LayerNorm.bias": ([hidden], [0.0] * hidden),
    }
    for li in range(2):
        p = f"encoder.layer.{li}"
        for sub in ("query", "key", "value"):
            tensors[f"{p}.attention.self.{sub}.weight"] = ([hidden, hidden], rand_floats(hidden * hidden))
            tensors[f"{p}.attention.self.{sub}.bias"] = ([hidden], rand_floats(hidden))
        tensors[f"{p}.attention.output.dense.weight"] = ([hidden, hidden], rand_floats(hidden * hidden))
        tensors[f"{p}.attention.output.dense.bias"] = ([hidden], rand_floats(hidden))
        tensors[f"{p}.attention.output.LayerNorm.weight"] = ([hidden], [1.0] * hidden)
        tensors[f"{p}.attention.output.LayerNorm.bias"] = ([hidden], [0.0] * hidden)
        tensors[f"{p}.intermediate.dense.weight"] = ([inter, hidden], rand_floats(inter * hidden))
        tensors[f"{p}.intermediate.dense.bias"] = ([inter], rand_floats(inter))
        tensors[f"{p}.output.dense.weight"] = ([hidden, inter], rand_floats(hidden * inter))
        tensors[f"{p}.output.dense.bias"] = ([hidden], rand_floats(hidden))
        tensors[f"{p}.output.LayerNorm.weight"] = ([hidden], [1.0] * hidden)
        tensors[f"{p}.output.LayerNorm.bias"] = ([hidden], [0.0] * hidden)

    st_file = tmp_path / "mini_bge.safetensors"
    _write_mini_safetensors(st_file, tensors)
    loaded = load_safetensors_f32(st_file)
    assert loaded["embeddings.word_embeddings.weight"].shape == (vocab, hidden)

    onnx_q1 = compile_bert_static_onnx_bytes(loaded, batch=1, seq_len=8, num_layers=2, num_heads=heads, cls_l2_only=True)
    onnx_b4 = compile_bert_static_onnx_bytes(loaded, batch=4, seq_len=8, num_layers=2, num_heads=heads, cls_l2_only=True)
    assert onnx_q1[:2] == b"\x08\x08"  # ONNX IR version 8
    assert b"LayerNormalization" in onnx_q1
    assert b"Gelu" in onnx_q1
    assert b"pad_mask_lut" in onnx_q1
    assert b"attn_mask_4d" in onnx_q1
    assert b"bge_static_1x8" in onnx_q1
    assert b"bge_static_4x8" in onnx_b4


@pytest.mark.skipif(os.name == "nt", reason="POSIX gcc shared library test")
def test_native_avx512_vnni_router_d384_and_score_gated_rrf() -> None:
    router = NativeAvx512RolmRouter()
    assert router.isa_info != ""

    rng = random.Random(2026)
    dim, n_chunks = 384, 96

    def norm_vec(v: list[float]) -> list[float]:
        nrm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / nrm for x in v]

    query = norm_vec([rng.gauss(0.0, 1.0) for _ in range(dim)])
    keys = [norm_vec([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(n_chunks)]
    # Plant semantic needle at chunk #61
    keys[61] = norm_vec([0.92 * query[d] + 0.08 * keys[61][d] for d in range(dim)])

    fp32_top = router.route_fp32(query, keys, top_k=3)
    int8_top = router.route_int8(query, keys, top_k=16)
    assert fp32_top[0][0] == 61
    assert int8_top[0][0] == 61

    # Case A: Zero lexical overlap (all lexical scores == 0.0) -> positional [0, 1, 2] MUST NOT pollute RRF!
    zero_lex_chunks = [f"2026-12-31 INFO worker req_ok idx={i}" for i in range(n_chunks)]
    lex_zero = lexical_tfidf_ranked("why did encrypted connections fail?", zero_lex_chunks)
    assert all(sc == 0.0 for _, sc in lex_zero)
    rrf_zero = score_gated_hybrid_rrf([cid for cid, _ in int8_top], lex_zero, top_k=3)
    assert rrf_zero[0] == 61
    assert 0 not in rrf_zero

    # Case B: Drift log where exact identifier appears in chunk #79 while dense ranks header #0 first
    drift_chunks = [f"2026-12-31 OK nominal pulse idx={i}" for i in range(n_chunks)]
    drift_chunks[79] = "2026-12-31 CRIT plaintext signing material dumped to /var/tmp/dump_8821"
    lex_drift = lexical_tfidf_ranked("where was the leaked signing material written?", drift_chunks)
    assert lex_drift[0][0] == 79 and lex_drift[0][1] > 0.0
    rrf_drift = score_gated_hybrid_rrf([0, 95, 26], lex_drift, top_k=3)
    assert 79 in rrf_drift
