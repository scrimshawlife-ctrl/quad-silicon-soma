/*
 * Quad-Silicon Soma — Minimal zero-dependency safetensors loader for BAAI/bge-small-en-v1.5.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace drolm_st {

struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t start = 0;
    uint64_t end = 0;
};

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Minimal JSON header parser tailored to safetensors flat object schema:
// { "tensor.name": {"dtype":"F32","shape":[384,384],"data_offsets":[0,589824]}, ... }
struct SafetensorsFile {
    std::vector<uint8_t> raw;
    uint64_t data_base = 0;
    std::unordered_map<std::string, TensorInfo> tensors;

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static std::string parse_str(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return {};
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i < s.size() && s[i] == '"') ++i;
        return out;
    }

    static int64_t parse_i64(const std::string& s, size_t& i) {
        skip_ws(s, i);
        bool neg = false;
        if (i < s.size() && s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i++] - '0');
        }
        return neg ? -v : v;
    }

    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') { parse_str(s, i); return; }
        if (s[i] == '{' || s[i] == '[') {
            char open = s[i], close = (open == '{') ? '}' : ']';
            int depth = 0;
            while (i < s.size()) {
                if (s[i] == '"') { parse_str(s, i); continue; }
                if (s[i] == open) ++depth;
                else if (s[i] == close) { --depth; ++i; if (depth == 0) return; continue; }
                ++i;
            }
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        std::streamsize sz = f.tellg();
        if (sz < 16) return false;
        f.seekg(0, std::ios::beg);
        raw.resize((size_t)sz);
        if (!f.read((char*)raw.data(), sz)) return false;

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, raw.data(), 8);
        if (8 + hdr_len > (uint64_t)raw.size()) return false;
        data_base = 8 + hdr_len;
        std::string hdr((const char*)raw.data() + 8, (size_t)hdr_len);

        size_t i = 0;
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') return false;
        ++i;
        while (i < hdr.size()) {
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == '}') break;
            std::string key = parse_str(hdr, i);
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ':') ++i;
            skip_ws(hdr, i);
            if (key == "__metadata__" || i >= hdr.size() || hdr[i] != '{') {
                skip_value(hdr, i);
            } else {
                ++i; // '{'
                TensorInfo ti;
                while (i < hdr.size()) {
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == '}') { ++i; break; }
                    std::string fkey = parse_str(hdr, i);
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == ':') ++i;
                    skip_ws(hdr, i);
                    if (fkey == "dtype") {
                        ti.dtype = parse_str(hdr, i);
                    } else if (fkey == "shape" && i < hdr.size() && hdr[i] == '[') {
                        ++i;
                        while (i < hdr.size()) {
                            skip_ws(hdr, i);
                            if (hdr[i] == ']') { ++i; break; }
                            ti.shape.push_back(parse_i64(hdr, i));
                            skip_ws(hdr, i);
                            if (i < hdr.size() && hdr[i] == ',') ++i;
                        }
                    } else if (fkey == "data_offsets" && i < hdr.size() && hdr[i] == '[') {
                        ++i;
                        ti.start = (uint64_t)parse_i64(hdr, i);
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                        ti.end = (uint64_t)parse_i64(hdr, i);
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ']') ++i;
                    } else {
                        skip_value(hdr, i);
                    }
                    skip_ws(hdr, i);
                    if (i < hdr.size() && hdr[i] == ',') ++i;
                }
                tensors[key] = std::move(ti);
            }
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ',') ++i;
        }
        return !tensors.empty();
    }

    bool read_f32(const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape_out = nullptr) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const TensorInfo& ti = it->second;
        if (data_base + ti.end > raw.size() || ti.end < ti.start) return false;
        if (shape_out) *shape_out = ti.shape;
        const uint8_t* ptr = raw.data() + data_base + ti.start;
        size_t nbytes = (size_t)(ti.end - ti.start);
        if (ti.dtype == "F32") {
            size_t n = nbytes / 4;
            out.resize(n);
            std::memcpy(out.data(), ptr, n * 4);
            return true;
        } else if (ti.dtype == "F16") {
            size_t n = nbytes / 2;
            out.resize(n);
            for (size_t k = 0; k < n; ++k) {
                uint16_t h = 0;
                std::memcpy(&h, ptr + k * 2, 2);
                out[k] = fp16_to_f32(h);
            }
            return true;
        } else if (ti.dtype == "BF16") {
            size_t n = nbytes / 2;
            out.resize(n);
            for (size_t k = 0; k < n; ++k) {
                uint16_t b = 0;
                std::memcpy(&b, ptr + k * 2, 2);
                out[k] = bf16_to_f32(b);
            }
            return true;
        }
        return false;
    }
};

struct BgeWeightsHost {
    int vocab_size = 0;
    std::vector<float> word_emb, pos_tt, emb_ln_w, emb_ln_b;
    std::vector<float> w_q[12], b_q[12], w_k[12], b_k[12], w_v[12], b_v[12];
    std::vector<float> w_o[12], b_o[12], ln1_w[12], ln1_b[12];
    std::vector<float> w_ff1[12], b_ff1[12], w_ff2[12], b_ff2[12], ln2_w[12], ln2_b[12];

    bool load_from_safetensors(const std::string& path) {
        SafetensorsFile st;
        if (!st.load(path)) return false;
        std::vector<int64_t> shp;
        if (!st.read_f32("embeddings.word_embeddings.weight", word_emb, &shp) || shp.size() != 2) return false;
        vocab_size = (int)shp[0];
        std::vector<float> pos_emb, tt_emb;
        if (!st.read_f32("embeddings.position_embeddings.weight", pos_emb)) return false;
        if (!st.read_f32("embeddings.token_type_embeddings.weight", tt_emb)) return false;
        if (!st.read_f32("embeddings.LayerNorm.weight", emb_ln_w)) return false;
        if (!st.read_f32("embeddings.LayerNorm.bias", emb_ln_b)) return false;

        pos_tt.resize(128 * 384);
        for (int s = 0; s < 128; ++s) {
            for (int h = 0; h < 384; ++h) {
                pos_tt[s * 384 + h] = pos_emb[s * 384 + h] + tt_emb[h];
            }
        }
        for (int li = 0; li < 12; ++li) {
            std::string p = "encoder.layer." + std::to_string(li);
            if (!st.read_f32(p + ".attention.self.query.weight", w_q[li]) ||
                !st.read_f32(p + ".attention.self.query.bias", b_q[li]) ||
                !st.read_f32(p + ".attention.self.key.weight", w_k[li]) ||
                !st.read_f32(p + ".attention.self.key.bias", b_k[li]) ||
                !st.read_f32(p + ".attention.self.value.weight", w_v[li]) ||
                !st.read_f32(p + ".attention.self.value.bias", b_v[li]) ||
                !st.read_f32(p + ".attention.output.dense.weight", w_o[li]) ||
                !st.read_f32(p + ".attention.output.dense.bias", b_o[li]) ||
                !st.read_f32(p + ".attention.output.LayerNorm.weight", ln1_w[li]) ||
                !st.read_f32(p + ".attention.output.LayerNorm.bias", ln1_b[li]) ||
                !st.read_f32(p + ".intermediate.dense.weight", w_ff1[li]) ||
                !st.read_f32(p + ".intermediate.dense.bias", b_ff1[li]) ||
                !st.read_f32(p + ".output.dense.weight", w_ff2[li]) ||
                !st.read_f32(p + ".output.dense.bias", b_ff2[li]) ||
                !st.read_f32(p + ".output.LayerNorm.weight", ln2_w[li]) ||
                !st.read_f32(p + ".output.LayerNorm.bias", ln2_b[li])) {
                return false;
            }
        }
        return true;
    }

    template <typename DescT>
    void fill_desc(DescT& d) const {
        d.vocab_size = vocab_size;
        d.word_emb = word_emb.data();
        d.pos_tt = pos_tt.data();
        d.emb_ln_w = emb_ln_w.data();
        d.emb_ln_b = emb_ln_b.data();
        for (int li = 0; li < 12; ++li) {
            d.w_q[li] = w_q[li].data();
            d.b_q[li] = b_q[li].data();
            d.w_k[li] = w_k[li].data();
            d.b_k[li] = b_k[li].data();
            d.w_v[li] = w_v[li].data();
            d.b_v[li] = b_v[li].data();
            d.w_o[li] = w_o[li].data();
            d.b_o[li] = b_o[li].data();
            d.ln1_w[li] = ln1_w[li].data();
            d.ln1_b[li] = ln1_b[li].data();
            d.w_ff1[li] = w_ff1[li].data();
            d.b_ff1[li] = b_ff1[li].data();
            d.w_ff2[li] = w_ff2[li].data();
            d.b_ff2[li] = b_ff2[li].data();
            d.ln2_w[li] = ln2_w[li].data();
            d.ln2_b[li] = ln2_b[li].data();
        }
    }
};

} // namespace drolm_st
