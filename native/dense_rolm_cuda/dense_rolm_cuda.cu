/*
 * Quad-Silicon Soma — Native Resident CUDA Graph Engine for Dense ROLM v3 (BAAI/bge-small-en-v1.5)
 * SPDX-License-Identifier: Apache-2.0
 *
 * Keeps a 12-layer BERT-small encoder (H=384, 12 heads, head_dim=32, inter=1536, seq=128)
 * resident on NVIDIA GPUs with FP16 Tensor Core GEMMs (FP32 accumulation via cuBLAS),
 * fused shared-memory [PAD]-masked multi-head self-attention, exact erf GELU, FP32 residual
 * LayerNorm, and two pre-captured cudaGraphExec_t graphs:
 *   - Q1  ([ 1, 128] -> [ 1, 384] L2-normalized CLS) for sub-millisecond Loop-Many query routing
 *   - B64 ([64, 128] -> [64, 384] L2-normalized CLS) for multi-millisecond Read-Once indexing
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace {

constexpr int H = 384;
constexpr int HEADS = 12;
constexpr int HD = 32;
constexpr int INTER = 1536;
constexpr int SEQ = 128;
constexpr int LAYERS = 12;
constexpr int MAX_B = 64;

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "dense_rolm_cuda: %s failed: %s\n", #expr,            \
                         cudaGetErrorString(_e));                                      \
            return -1;                                                                 \
        }                                                                              \
    } while (0)

#define CUBLAS_CHECK(expr)                                                             \
    do {                                                                               \
        cublasStatus_t _s = (expr);                                                    \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                             \
            std::fprintf(stderr, "dense_rolm_cuda: %s failed: status=%d\n", #expr,     \
                         (int)_s);                                                     \
            return -1;                                                                 \
        }                                                                              \
    } while (0)

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_384(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    // 384 / 32 = 12 warps
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < 12) ? smem[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// Grid: (B * SEQ), Block: 384
__global__ void k_embed_ln(
    const int32_t* __restrict__ ids,
    const float* __restrict__ word_emb,
    const float* __restrict__ pos_tt,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    int vocab_size,
    float* __restrict__ out_f32,
    __half* __restrict__ out_f16
) {
    int row = blockIdx.x;
    int h = threadIdx.x;
    int s = row % SEQ;
    int tok = ids[row];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    float x = word_emb[(size_t)tok * H + h] + pos_tt[s * H + h];
    __shared__ float smem[16];
    float mean = block_sum_384(x, smem) * (1.0f / (float)H);
    float diff = x - mean;
    float var = block_sum_384(diff * diff, smem) * (1.0f / (float)H);
    float inv_std = rsqrtf(var + 1e-12f);
    float y = diff * inv_std * ln_w[h] + ln_b[h];
    out_f32[(size_t)row * H + h] = y;
    out_f16[(size_t)row * H + h] = __float2half(y);
}

// QKV output from cuBLAS is [B*SEQ, 3*H] row-major (columns: [0..H)=Q, [H..2H)=K, [2H..3H)=V).
// Add biases and permute into q/k/v of shape [B, HEADS, SEQ, HD] (FP32 for high-precision attention).
// Grid: (B * SEQ), Block: 384
__global__ void k_split_qkv_bias(
    const float* __restrict__ qkv_raw,
    const float* __restrict__ b_qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out
) {
    int row = blockIdx.x;
    int b = row / SEQ;
    int s = row % SEQ;
    int h = threadIdx.x;
    int head = h / HD;
    int d = h % HD;

    size_t src_base = (size_t)row * (3 * H);
    size_t dst_idx = (((size_t)b * HEADS + head) * SEQ + s) * HD + d;
    q_out[dst_idx] = qkv_raw[src_base + h] + b_qkv[h];
    k_out[dst_idx] = qkv_raw[src_base + H + h] + b_qkv[H + h];
    v_out[dst_idx] = qkv_raw[src_base + 2 * H + h] + b_qkv[2 * H + h];
}

// Fused [PAD]-masked Multi-Head Self-Attention (1 block per (b, head), 128 threads = 1 thread per query token q).
// Fits K[128, 32] (16 KB) + V[128, 32] (16 KB) = 32 KB in shared memory!
// Grid: (B * HEADS), Block: 128
__global__ void k_fused_mhsa_masked(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int32_t* __restrict__ ids,
    __half* __restrict__ ctx_f16
) {
    int bh = blockIdx.x;
    int b = bh / HEADS;
    int head = bh % HEADS;
    int q = threadIdx.x; // 0..127

    __shared__ float sK[SEQ][HD + 1]; // +1 avoids bank conflicts
    __shared__ float sV[SEQ][HD + 1];
    __shared__ uint8_t sValid[SEQ];

    size_t bh_base = (size_t)bh * SEQ * HD;
    sValid[q] = (ids[b * SEQ + q] != 0) ? 1 : 0;
    for (int d = 0; d < HD; ++d) {
        sK[q][d] = k_in[bh_base + q * HD + d];
        sV[q][d] = v_in[bh_base + q * HD + d];
    }
    __syncthreads();

    float qv[HD];
    const float scale = 0.1767766952966369f; // 1 / sqrt(32)
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        qv[d] = q_in[bh_base + q * HD + d] * scale;
    }

    // Online FlashAttention softmax (zero local-memory scores[128] spill!)
    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float out[HD];
    #pragma unroll
    for (int d = 0; d < HD; ++d) out[d] = 0.0f;

    for (int k = 0; k < SEQ; ++k) {
        float sc = -10000.0f;
        if (sValid[k]) {
            sc = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) {
                sc = fmaf(qv[d], sK[k][d], sc);
            }
        }
        float m_new = fmaxf(m_prev, sc);
        float alpha = __expf(m_prev - m_new);
        float p = __expf(sc - m_new);
        l_prev = fmaf(l_prev, alpha, p);
        #pragma unroll
        for (int d = 0; d < HD; ++d) {
            out[d] = fmaf(out[d], alpha, p * sV[k][d]);
        }
        m_prev = m_new;
    }

    float inv_sum = 1.0f / fmaxf(l_prev, 1e-12f);
    size_t row = (size_t)b * SEQ + q;
    size_t out_base = row * H + head * HD;
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        ctx_f16[out_base + d] = __float2half(out[d] * inv_sum);
    }
}

// Residual + Bias + FP32 LayerNorm -> updates h_f32 and h_f16
// Grid: (B * SEQ), Block: 384
__global__ void k_bias_res_ln(
    const float* __restrict__ proj,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ h_f32,
    __half* __restrict__ h_f16
) {
    int row = blockIdx.x;
    int h = threadIdx.x;
    size_t idx = (size_t)row * H + h;
    float x = h_f32[idx] + proj[idx] + bias[h];

    __shared__ float smem[16];
    float mean = block_sum_384(x, smem) * (1.0f / (float)H);
    float diff = x - mean;
    float var = block_sum_384(diff * diff, smem) * (1.0f / (float)H);
    float inv_std = rsqrtf(var + 1e-12f);
    float y = diff * inv_std * ln_w[h] + ln_b[h];
    h_f32[idx] = y;
    if (h_f16) h_f16[idx] = __float2half(y);
}

// Exact erf GELU + bias -> FP16 activation for ff2
// Grid: ((B * SEQ * INTER + 255) / 256), Block: 256
__global__ void k_bias_exact_gelu(
    const float* __restrict__ ff1_out,
    const float* __restrict__ b_ff1,
    __half* __restrict__ act_f16,
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    int col = idx % INTER;
    float x = ff1_out[idx] + b_ff1[col];
    float y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    act_f16[idx] = __float2half(y);
}

// Extract CLS (s=0) per batch item and L2-normalize in FP32
// Grid: (B), Block: 384
__global__ void k_cls_l2_norm(
    const float* __restrict__ h_f32,
    float* __restrict__ out_cls
) {
    int b = blockIdx.x;
    int h = threadIdx.x;
    float v = h_f32[(size_t)b * SEQ * H + h];
    __shared__ float smem[16];
    float norm_sq = block_sum_384(v * v, smem);
    float inv_norm = rsqrtf(norm_sq + 1e-12f);
    out_cls[(size_t)b * H + h] = v * inv_norm;
}

struct LayerWeights {
    __half* w_qkv = nullptr; // [3*H, H] row-major (out, in)
    float*  b_qkv = nullptr; // [3*H]
    __half* w_o   = nullptr; // [H, H]
    float*  b_o   = nullptr; // [H]
    float*  ln1_w = nullptr; // [H]
    float*  ln1_b = nullptr; // [H]
    __half* w_ff1 = nullptr; // [INTER, H]
    float*  b_ff1 = nullptr; // [INTER]
    __half* w_ff2 = nullptr; // [H, INTER]
    float*  b_ff2 = nullptr; // [H]
    float*  ln2_w = nullptr; // [H]
    float*  ln2_b = nullptr; // [H]
};

struct GraphSlot {
    int batch = 0;
    int32_t* d_ids = nullptr;
    float* d_out_cls = nullptr;
    int32_t* h_ids_pinned = nullptr;
    float* h_out_pinned = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

struct DenseRolmCudaEngine {
    int vocab_size = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    // Static model weights
    float* d_word_emb = nullptr;
    float* d_pos_tt = nullptr;
    float* d_emb_ln_w = nullptr;
    float* d_emb_ln_b = nullptr;
    LayerWeights layers[LAYERS];

    // Shared scratch workspace (sized for MAX_B = 64)
    float*  d_h_f32   = nullptr; // [MAX_B * SEQ, H]
    __half* d_h_f16   = nullptr; // [MAX_B * SEQ, H]
    float*  d_qkv_raw = nullptr; // [MAX_B * SEQ, 3*H]
    float*  d_q       = nullptr; // [MAX_B, HEADS, SEQ, HD]
    float*  d_k       = nullptr;
    float*  d_v       = nullptr;
    __half* d_ctx_f16 = nullptr; // [MAX_B * SEQ, H]
    float*  d_proj    = nullptr; // [MAX_B * SEQ, H]
    float*  d_ff1     = nullptr; // [MAX_B * SEQ, INTER]
    __half* d_act_f16 = nullptr; // [MAX_B * SEQ, INTER]

    GraphSlot slot_q1;
    GraphSlot slot_b4;
    GraphSlot slot_b8;
    GraphSlot slot_b16;
    GraphSlot slot_b64;
};

int upload_f32(float** dst, const float* src, size_t n) {
    CUDA_CHECK(cudaMalloc((void**)dst, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(*dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
    return 0;
}

int upload_f32_as_f16(__half** dst, const float* src, size_t n) {
    std::vector<__half> tmp(n);
    for (size_t i = 0; i < n; ++i) {
        tmp[i] = __float2half(src[i]);
    }
    CUDA_CHECK(cudaMalloc((void**)dst, n * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(*dst, tmp.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    return 0;
}

// Computes C[M, N] (row-major FP32) = A[M, K] (row-major FP16) * W[N, K]^T (row-major FP16)
// In column-major view: C^T[N, M] = W^T_col[N, K] * A^T_col[K, M] -> op(W)=CUBLAS_OP_T, op(A)=CUBLAS_OP_N!
int gemm_nt_f16_to_f32(
    cublasHandle_t cublas,
    const __half* A,
    const __half* W,
    float* C,
    int M, int N, int K
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16F, K,
        A, CUDA_R_16F, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    ));
    return 0;
}

int enqueue_forward(DenseRolmCudaEngine* eng, const int32_t* d_ids, float* d_out_cls, int B) {
    int M = B * SEQ;
    cudaStream_t st = eng->stream;

    k_embed_ln<<<M, H, 0, st>>>(
        d_ids, eng->d_word_emb, eng->d_pos_tt, eng->d_emb_ln_w, eng->d_emb_ln_b,
        eng->vocab_size, eng->d_h_f32, eng->d_h_f16
    );

    for (int li = 0; li < LAYERS; ++li) {
        const LayerWeights& lw = eng->layers[li];
        // 1. Fused QKV projection: [M, H] * [3*H, H]^T -> [M, 3*H]
        if (gemm_nt_f16_to_f32(eng->cublas, eng->d_h_f16, lw.w_qkv, eng->d_qkv_raw, M, 3 * H, H) != 0)
            return -1;

        // 2. Split + bias + permute Q, K, V -> [B, HEADS, SEQ, HD]
        k_split_qkv_bias<<<M, H, 0, st>>>(eng->d_qkv_raw, lw.b_qkv, eng->d_q, eng->d_k, eng->d_v);

        // 3. Fused [PAD]-masked MHSA -> ctx_f16 [M, H]
        k_fused_mhsa_masked<<<B * HEADS, SEQ, 0, st>>>(eng->d_q, eng->d_k, eng->d_v, d_ids, eng->d_ctx_f16);

        // 4. Attention output projection + residual + LayerNorm1
        if (gemm_nt_f16_to_f32(eng->cublas, eng->d_ctx_f16, lw.w_o, eng->d_proj, M, H, H) != 0)
            return -1;
        k_bias_res_ln<<<M, H, 0, st>>>(eng->d_proj, lw.b_o, lw.ln1_w, lw.ln1_b, eng->d_h_f32, eng->d_h_f16);

        // 5. FFN1 + exact GELU -> act_f16 [M, INTER]
        if (gemm_nt_f16_to_f32(eng->cublas, eng->d_h_f16, lw.w_ff1, eng->d_ff1, M, INTER, H) != 0)
            return -1;
        int total_ff1 = M * INTER;
        k_bias_exact_gelu<<<(total_ff1 + 255) / 256, 256, 0, st>>>(eng->d_ff1, lw.b_ff1, eng->d_act_f16, total_ff1);

        // 6. FFN2 + residual + LayerNorm2
        if (gemm_nt_f16_to_f32(eng->cublas, eng->d_act_f16, lw.w_ff2, eng->d_proj, M, H, INTER) != 0)
            return -1;
        k_bias_res_ln<<<M, H, 0, st>>>(
            eng->d_proj, lw.b_ff2, lw.ln2_w, lw.ln2_b, eng->d_h_f32,
            (li + 1 < LAYERS) ? eng->d_h_f16 : nullptr
        );
    }

    k_cls_l2_norm<<<B, H, 0, st>>>(eng->d_h_f32, d_out_cls);
    return 0;
}

int capture_graph_slot(DenseRolmCudaEngine* eng, GraphSlot& slot, int batch) {
    slot.batch = batch;
    CUDA_CHECK(cudaMalloc((void**)&slot.d_ids, (size_t)batch * SEQ * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc((void**)&slot.d_out_cls, (size_t)batch * H * sizeof(float)));
    CUDA_CHECK(cudaMallocHost((void**)&slot.h_ids_pinned, (size_t)batch * SEQ * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost((void**)&slot.h_out_pinned, (size_t)batch * H * sizeof(float)));
    std::memset(slot.h_ids_pinned, 0, (size_t)batch * SEQ * sizeof(int32_t));
    for (int b = 0; b < batch; ++b) {
        slot.h_ids_pinned[b * SEQ + 0] = 101;
        slot.h_ids_pinned[b * SEQ + 1] = 102;
    }
    CUDA_CHECK(cudaMemcpyAsync(slot.d_ids, slot.h_ids_pinned, (size_t)batch * SEQ * sizeof(int32_t),
                               cudaMemcpyHostToDevice, eng->stream));

    // Warm up cuBLAS algorithms outside capture
    if (enqueue_forward(eng, slot.d_ids, slot.d_out_cls, batch) != 0) return -1;
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    // Capture full forward pass into persistent CUDA Graph
    CUDA_CHECK(cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeGlobal));
    if (enqueue_forward(eng, slot.d_ids, slot.d_out_cls, batch) != 0) {
        cudaGraph_t tmp = nullptr;
        cudaStreamEndCapture(eng->stream, &tmp);
        return -1;
    }
    CUDA_CHECK(cudaStreamEndCapture(eng->stream, &slot.graph));
    CUDA_CHECK(cudaGraphInstantiate(&slot.exec, slot.graph, nullptr, nullptr, 0));
    return 0;
}

void destroy_graph_slot(GraphSlot& slot) {
    if (slot.exec) cudaGraphExecDestroy(slot.exec);
    if (slot.graph) cudaGraphDestroy(slot.graph);
    if (slot.d_ids) cudaFree(slot.d_ids);
    if (slot.d_out_cls) cudaFree(slot.d_out_cls);
    if (slot.h_ids_pinned) cudaFreeHost(slot.h_ids_pinned);
    if (slot.h_out_pinned) cudaFreeHost(slot.h_out_pinned);
    slot = GraphSlot{};
}

} // namespace

extern "C" {

struct DenseRolmWeightsDesc {
    int vocab_size;
    const float* word_emb;   // [vocab_size, 384]
    const float* pos_tt;     // [128, 384] (pos[:128] + token_type[0])
    const float* emb_ln_w;   // [384]
    const float* emb_ln_b;   // [384]
    // Per-layer arrays of 12 pointers each:
    const float* w_q[LAYERS];
    const float* b_q[LAYERS];
    const float* w_k[LAYERS];
    const float* b_k[LAYERS];
    const float* w_v[LAYERS];
    const float* b_v[LAYERS];
    const float* w_o[LAYERS];
    const float* b_o[LAYERS];
    const float* ln1_w[LAYERS];
    const float* ln1_b[LAYERS];
    const float* w_ff1[LAYERS];
    const float* b_ff1[LAYERS];
    const float* w_ff2[LAYERS];
    const float* b_ff2[LAYERS];
    const float* ln2_w[LAYERS];
    const float* ln2_b[LAYERS];
};

void drolm_cuda_destroy(void* handle);

void* drolm_cuda_create(const DenseRolmWeightsDesc* desc) {
    if (!desc) return nullptr;
    auto* eng = new DenseRolmCudaEngine();
    eng->vocab_size = desc->vocab_size;

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&eng->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(eng->cublas, eng->stream) != CUBLAS_STATUS_SUCCESS) {
        drolm_cuda_destroy(eng);
        return nullptr;
    }

    if (upload_f32(&eng->d_word_emb, desc->word_emb, (size_t)desc->vocab_size * H) != 0 ||
        upload_f32(&eng->d_pos_tt, desc->pos_tt, (size_t)SEQ * H) != 0 ||
        upload_f32(&eng->d_emb_ln_w, desc->emb_ln_w, H) != 0 ||
        upload_f32(&eng->d_emb_ln_b, desc->emb_ln_b, H) != 0) {
        drolm_cuda_destroy(eng);
        return nullptr;
    }

    std::vector<float> qkv_w_buf((size_t)3 * H * H);
    std::vector<float> qkv_b_buf((size_t)3 * H);
    for (int li = 0; li < LAYERS; ++li) {
        LayerWeights& lw = eng->layers[li];
        std::memcpy(qkv_w_buf.data() + 0 * H * H, desc->w_q[li], (size_t)H * H * sizeof(float));
        std::memcpy(qkv_w_buf.data() + 1 * H * H, desc->w_k[li], (size_t)H * H * sizeof(float));
        std::memcpy(qkv_w_buf.data() + 2 * H * H, desc->w_v[li], (size_t)H * H * sizeof(float));
        std::memcpy(qkv_b_buf.data() + 0 * H, desc->b_q[li], (size_t)H * sizeof(float));
        std::memcpy(qkv_b_buf.data() + 1 * H, desc->b_k[li], (size_t)H * sizeof(float));
        std::memcpy(qkv_b_buf.data() + 2 * H, desc->b_v[li], (size_t)H * sizeof(float));

        if (upload_f32_as_f16(&lw.w_qkv, qkv_w_buf.data(), (size_t)3 * H * H) != 0 ||
            upload_f32(&lw.b_qkv, qkv_b_buf.data(), (size_t)3 * H) != 0 ||
            upload_f32_as_f16(&lw.w_o, desc->w_o[li], (size_t)H * H) != 0 ||
            upload_f32(&lw.b_o, desc->b_o[li], H) != 0 ||
            upload_f32(&lw.ln1_w, desc->ln1_w[li], H) != 0 ||
            upload_f32(&lw.ln1_b, desc->ln1_b[li], H) != 0 ||
            upload_f32_as_f16(&lw.w_ff1, desc->w_ff1[li], (size_t)INTER * H) != 0 ||
            upload_f32(&lw.b_ff1, desc->b_ff1[li], INTER) != 0 ||
            upload_f32_as_f16(&lw.w_ff2, desc->w_ff2[li], (size_t)H * INTER) != 0 ||
            upload_f32(&lw.b_ff2, desc->b_ff2[li], H) != 0 ||
            upload_f32(&lw.ln2_w, desc->ln2_w[li], H) != 0 ||
            upload_f32(&lw.ln2_b, desc->ln2_b[li], H) != 0) {
            drolm_cuda_destroy(eng);
            return nullptr;
        }
    }

    size_t max_m = (size_t)MAX_B * SEQ;
    if (cudaMalloc((void**)&eng->d_h_f32, max_m * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_h_f16, max_m * H * sizeof(__half)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_qkv_raw, max_m * 3 * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_q, max_m * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_k, max_m * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_v, max_m * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_ctx_f16, max_m * H * sizeof(__half)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_proj, max_m * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_ff1, max_m * INTER * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&eng->d_act_f16, max_m * INTER * sizeof(__half)) != cudaSuccess) {
        drolm_cuda_destroy(eng);
        return nullptr;
    }

    if (capture_graph_slot(eng, eng->slot_q1, 1) != 0 ||
        capture_graph_slot(eng, eng->slot_b4, 4) != 0 ||
        capture_graph_slot(eng, eng->slot_b8, 8) != 0 ||
        capture_graph_slot(eng, eng->slot_b16, 16) != 0 ||
        capture_graph_slot(eng, eng->slot_b64, MAX_B) != 0) {
        drolm_cuda_destroy(eng);
        return nullptr;
    }
    return eng;
}

static int run_slot(DenseRolmCudaEngine* eng, GraphSlot& slot, const int32_t* ids, float* out_cls) {
    if (!eng || !slot.exec || !ids || !out_cls) return -1;
    size_t in_bytes = (size_t)slot.batch * SEQ * sizeof(int32_t);
    size_t out_bytes = (size_t)slot.batch * H * sizeof(float);
    std::memcpy(slot.h_ids_pinned, ids, in_bytes);
    CUDA_CHECK(cudaMemcpyAsync(slot.d_ids, slot.h_ids_pinned, in_bytes, cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaGraphLaunch(slot.exec, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(slot.h_out_pinned, slot.d_out_cls, out_bytes, cudaMemcpyDeviceToHost, eng->stream));
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    std::memcpy(out_cls, slot.h_out_pinned, out_bytes);
    return 0;
}

int drolm_cuda_embed_q1(void* handle, const int32_t* ids_128, float* out_384) {
    auto* eng = static_cast<DenseRolmCudaEngine*>(handle);
    return run_slot(eng, eng->slot_q1, ids_128, out_384);
}

int drolm_cuda_embed_b4(void* handle, const int32_t* ids_4x128, float* out_4x384) {
    auto* eng = static_cast<DenseRolmCudaEngine*>(handle);
    return run_slot(eng, eng->slot_b4, ids_4x128, out_4x384);
}

int drolm_cuda_embed_b8(void* handle, const int32_t* ids_8x128, float* out_8x384) {
    auto* eng = static_cast<DenseRolmCudaEngine*>(handle);
    return run_slot(eng, eng->slot_b8, ids_8x128, out_8x384);
}

int drolm_cuda_embed_b16(void* handle, const int32_t* ids_16x128, float* out_16x384) {
    auto* eng = static_cast<DenseRolmCudaEngine*>(handle);
    return run_slot(eng, eng->slot_b16, ids_16x128, out_16x384);
}

int drolm_cuda_embed_b64(void* handle, const int32_t* ids_64x128, float* out_64x384) {
    auto* eng = static_cast<DenseRolmCudaEngine*>(handle);
    return run_slot(eng, eng->slot_b64, ids_64x128, out_64x384);
}

const char* drolm_cuda_device_name(void) {
    static char buf[320] = {0};
    if (!buf[0]) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            std::snprintf(buf, sizeof(buf), "%.240s (sm_%d%d)", prop.name, prop.major, prop.minor);
        } else {
            std::snprintf(buf, sizeof(buf), "unknown-cuda");
        }
    }
    return buf;
}

void drolm_cuda_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<DenseRolmCudaEngine*>(handle);
    destroy_graph_slot(eng->slot_q1);
    destroy_graph_slot(eng->slot_b4);
    destroy_graph_slot(eng->slot_b8);
    destroy_graph_slot(eng->slot_b16);
    destroy_graph_slot(eng->slot_b64);
    cudaFree(eng->d_h_f32);
    cudaFree(eng->d_h_f16);
    cudaFree(eng->d_qkv_raw);
    cudaFree(eng->d_q);
    cudaFree(eng->d_k);
    cudaFree(eng->d_v);
    cudaFree(eng->d_ctx_f16);
    cudaFree(eng->d_proj);
    cudaFree(eng->d_ff1);
    cudaFree(eng->d_act_f16);
    for (int li = 0; li < LAYERS; ++li) {
        LayerWeights& lw = eng->layers[li];
        cudaFree(lw.w_qkv);
        cudaFree(lw.b_qkv);
        cudaFree(lw.w_o);
        cudaFree(lw.b_o);
        cudaFree(lw.ln1_w);
        cudaFree(lw.ln1_b);
        cudaFree(lw.w_ff1);
        cudaFree(lw.b_ff1);
        cudaFree(lw.w_ff2);
        cudaFree(lw.b_ff2);
        cudaFree(lw.ln2_w);
        cudaFree(lw.ln2_b);
    }
    cudaFree(eng->d_word_emb);
    cudaFree(eng->d_pos_tt);
    cudaFree(eng->d_emb_ln_w);
    cudaFree(eng->d_emb_ln_b);
    if (eng->cublas) cublasDestroy(eng->cublas);
    if (eng->stream) cudaStreamDestroy(eng->stream);
    delete eng;
}

} // extern "C"
