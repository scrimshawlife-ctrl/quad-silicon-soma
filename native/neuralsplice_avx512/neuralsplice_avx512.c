/*
 * NeuralSplice Tier-2 Native AVX-512 (FP32 + BF16) GEMM+ReLU Microkernel
 *
 * Computes C[M, N] = max(0, A[M, K] @ B[K, N]) with pre-packed B panels
 * [N/32][K][32] (FP32) or [N/32][K/2][32][2] (AVX-512 BF16 vdpbf16ps),
 * driven by a lightweight persistent spin-barrier worker pool (zero OpenMP).
 *
 * Portable C11: builds on Linux (gcc/clang + pthreads) and Windows (clang/MSVC).
 */

#ifndef _WIN32
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif
#include <immintrin.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #define NS_API __declspec(dllexport)
#else
  #include <pthread.h>
  #include <sched.h>
  #include <unistd.h>
  #define NS_API __attribute__((visibility("default")))
#endif

#define NS_MAX_THREADS 64
#define NS_NR 32  /* 2 x 16-wide zmm registers per column panel */
#define NS_MR 8   /* 8 rows per register-blocked microkernel */
#define NS_KC 128 /* K tile for L1/L2 reuse */
#define NS_IDLE_SPIN_LIMIT 5000

typedef enum {
    NS_JOB_NONE = 0,
    NS_JOB_FP32 = 1,
    NS_JOB_BF16 = 2,
    NS_JOB_INT8 = 3,
    NS_JOB_QUIT = 4
} NsJobKind;

typedef struct {
    const float* A;
    const void* B_packed;
    float* C;
    int M;
    int N;
    int K;
    int n_panels;
    NsJobKind kind;
} NsTask;

static int g_num_threads = 0; /* total participating threads including caller */
static int g_workers_started = 0;
static atomic_int g_job_gen = 0;
static atomic_int g_done_count = 0;
static atomic_int g_pack_done = 0;
static uint32_t* g_a_bf16 = NULL;
static size_t g_a_bf16_cap = 0;
static uint32_t* g_a_u8 = NULL;
static size_t g_a_u8_cap = 0;
static float* g_scale_a = NULL;
static size_t g_scale_a_cap = 0;
static NsTask g_task;

#ifdef _WIN32
static HANDLE g_handles[NS_MAX_THREADS];
static SRWLOCK g_pool_lock = SRWLOCK_INIT;
static void ns_lock(void) { AcquireSRWLockExclusive(&g_pool_lock); }
static void ns_unlock(void) { ReleaseSRWLockExclusive(&g_pool_lock); }
static void ns_yield(void) { SwitchToThread(); }
static int ns_cpu_count(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    return n > 0 ? n : 4;
}
#else
static pthread_t g_handles[NS_MAX_THREADS];
static pthread_mutex_t g_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static void ns_lock(void) { pthread_mutex_lock(&g_pool_lock); }
static void ns_unlock(void) { pthread_mutex_unlock(&g_pool_lock); }
static void ns_yield(void) { sched_yield(); }
static int ns_cpu_count(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 4;
}
#endif

static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t rounding_bias = ((u >> 16) & 1u) + 0x7FFFu;
    return (uint16_t)((u + rounding_bias) >> 16);
}

#if defined(__AVX512F__)
static inline void kernel_8x32_fp32(
    const float* restrict A,
    const float* restrict Bp,
    float* restrict C,
    int M_rows,
    int N_rem,
    int ldc,
    int K,
    int lda
) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

    if (M_rows == 8) {
        const float* a0 = A;
        const float* a1 = A + lda;
        const float* a2 = A + 2 * lda;
        const float* a3 = A + 3 * lda;
        const float* a4 = A + 4 * lda;
        const float* a5 = A + 5 * lda;
        const float* a6 = A + 6 * lda;
        const float* a7 = A + 7 * lda;

        int k = 0;
        for (; k + 4 <= K; k += 4) {
            _mm_prefetch((const char*)(Bp + 4 * NS_NR), _MM_HINT_T0);
            _mm_prefetch((const char*)(Bp + 6 * NS_NR), _MM_HINT_T0);

            #define STEP_FP32(OFF) do { \
                __m512 b0 = _mm512_loadu_ps(Bp + (OFF) * NS_NR); \
                __m512 b1 = _mm512_loadu_ps(Bp + (OFF) * NS_NR + 16); \
                __m512 v0 = _mm512_set1_ps(a0[k + (OFF)]); c00 = _mm512_fmadd_ps(v0, b0, c00); c01 = _mm512_fmadd_ps(v0, b1, c01); \
                __m512 v1 = _mm512_set1_ps(a1[k + (OFF)]); c10 = _mm512_fmadd_ps(v1, b0, c10); c11 = _mm512_fmadd_ps(v1, b1, c11); \
                __m512 v2 = _mm512_set1_ps(a2[k + (OFF)]); c20 = _mm512_fmadd_ps(v2, b0, c20); c21 = _mm512_fmadd_ps(v2, b1, c21); \
                __m512 v3 = _mm512_set1_ps(a3[k + (OFF)]); c30 = _mm512_fmadd_ps(v3, b0, c30); c31 = _mm512_fmadd_ps(v3, b1, c31); \
                __m512 v4 = _mm512_set1_ps(a4[k + (OFF)]); c40 = _mm512_fmadd_ps(v4, b0, c40); c41 = _mm512_fmadd_ps(v4, b1, c41); \
                __m512 v5 = _mm512_set1_ps(a5[k + (OFF)]); c50 = _mm512_fmadd_ps(v5, b0, c50); c51 = _mm512_fmadd_ps(v5, b1, c51); \
                __m512 v6 = _mm512_set1_ps(a6[k + (OFF)]); c60 = _mm512_fmadd_ps(v6, b0, c60); c61 = _mm512_fmadd_ps(v6, b1, c61); \
                __m512 v7 = _mm512_set1_ps(a7[k + (OFF)]); c70 = _mm512_fmadd_ps(v7, b0, c70); c71 = _mm512_fmadd_ps(v7, b1, c71); \
            } while (0)

            STEP_FP32(0);
            STEP_FP32(1);
            STEP_FP32(2);
            STEP_FP32(3);
            #undef STEP_FP32
            Bp += 4 * NS_NR;
        }
        for (; k < K; ++k) {
            __m512 b0 = _mm512_loadu_ps(Bp);
            __m512 b1 = _mm512_loadu_ps(Bp + 16);
            __m512 v0 = _mm512_set1_ps(a0[k]); c00 = _mm512_fmadd_ps(v0, b0, c00); c01 = _mm512_fmadd_ps(v0, b1, c01);
            __m512 v1 = _mm512_set1_ps(a1[k]); c10 = _mm512_fmadd_ps(v1, b0, c10); c11 = _mm512_fmadd_ps(v1, b1, c11);
            __m512 v2 = _mm512_set1_ps(a2[k]); c20 = _mm512_fmadd_ps(v2, b0, c20); c21 = _mm512_fmadd_ps(v2, b1, c21);
            __m512 v3 = _mm512_set1_ps(a3[k]); c30 = _mm512_fmadd_ps(v3, b0, c30); c31 = _mm512_fmadd_ps(v3, b1, c31);
            __m512 v4 = _mm512_set1_ps(a4[k]); c40 = _mm512_fmadd_ps(v4, b0, c40); c41 = _mm512_fmadd_ps(v4, b1, c41);
            __m512 v5 = _mm512_set1_ps(a5[k]); c50 = _mm512_fmadd_ps(v5, b0, c50); c51 = _mm512_fmadd_ps(v5, b1, c51);
            __m512 v6 = _mm512_set1_ps(a6[k]); c60 = _mm512_fmadd_ps(v6, b0, c60); c61 = _mm512_fmadd_ps(v6, b1, c61);
            __m512 v7 = _mm512_set1_ps(a7[k]); c70 = _mm512_fmadd_ps(v7, b0, c70); c71 = _mm512_fmadd_ps(v7, b1, c71);
            Bp += NS_NR;
        }
    } else {
        for (int k = 0; k < K; ++k) {
            __m512 b0 = _mm512_loadu_ps(Bp);
            __m512 b1 = _mm512_loadu_ps(Bp + 16);
            if (M_rows > 0) { __m512 v = _mm512_set1_ps(A[0 * lda + k]); c00 = _mm512_fmadd_ps(v, b0, c00); c01 = _mm512_fmadd_ps(v, b1, c01); }
            if (M_rows > 1) { __m512 v = _mm512_set1_ps(A[1 * lda + k]); c10 = _mm512_fmadd_ps(v, b0, c10); c11 = _mm512_fmadd_ps(v, b1, c11); }
            if (M_rows > 2) { __m512 v = _mm512_set1_ps(A[2 * lda + k]); c20 = _mm512_fmadd_ps(v, b0, c20); c21 = _mm512_fmadd_ps(v, b1, c21); }
            if (M_rows > 3) { __m512 v = _mm512_set1_ps(A[3 * lda + k]); c30 = _mm512_fmadd_ps(v, b0, c30); c31 = _mm512_fmadd_ps(v, b1, c31); }
            if (M_rows > 4) { __m512 v = _mm512_set1_ps(A[4 * lda + k]); c40 = _mm512_fmadd_ps(v, b0, c40); c41 = _mm512_fmadd_ps(v, b1, c41); }
            if (M_rows > 5) { __m512 v = _mm512_set1_ps(A[5 * lda + k]); c50 = _mm512_fmadd_ps(v, b0, c50); c51 = _mm512_fmadd_ps(v, b1, c51); }
            if (M_rows > 6) { __m512 v = _mm512_set1_ps(A[6 * lda + k]); c60 = _mm512_fmadd_ps(v, b0, c60); c61 = _mm512_fmadd_ps(v, b1, c61); }
            Bp += NS_NR;
        }
    }

    __m512 zero = _mm512_setzero_ps();
    __m512 rows[8][2] = {
        { _mm512_max_ps(c00, zero), _mm512_max_ps(c01, zero) },
        { _mm512_max_ps(c10, zero), _mm512_max_ps(c11, zero) },
        { _mm512_max_ps(c20, zero), _mm512_max_ps(c21, zero) },
        { _mm512_max_ps(c30, zero), _mm512_max_ps(c31, zero) },
        { _mm512_max_ps(c40, zero), _mm512_max_ps(c41, zero) },
        { _mm512_max_ps(c50, zero), _mm512_max_ps(c51, zero) },
        { _mm512_max_ps(c60, zero), _mm512_max_ps(c61, zero) },
        { _mm512_max_ps(c70, zero), _mm512_max_ps(c71, zero) },
    };

    if (N_rem >= NS_NR) {
        for (int r = 0; r < M_rows; ++r) {
            _mm512_storeu_ps(C + r * ldc, rows[r][0]);
            _mm512_storeu_ps(C + r * ldc + 16, rows[r][1]);
        }
    } else {
        __mmask16 m0 = (N_rem >= 16) ? 0xFFFFu : (N_rem > 0 ? (__mmask16)((1u << N_rem) - 1u) : 0u);
        int rem1 = N_rem - 16;
        __mmask16 m1 = (rem1 > 0) ? (__mmask16)((1u << rem1) - 1u) : 0u;
        for (int r = 0; r < M_rows; ++r) {
            if (m0) _mm512_mask_storeu_ps(C + r * ldc, m0, rows[r][0]);
            if (m1) _mm512_mask_storeu_ps(C + r * ldc + 16, m1, rows[r][1]);
        }
    }
}

#if defined(__AVX512BF16__)
/* Pack M_rows x K FP32 tile into [K_pairs][M_rows] uint32_t BF16 pairs using hardware cvtne2ps_pbh. */
static inline void pack_a_bf16_tile(
    const float* restrict A,
    uint32_t* restrict A_pairs, /* size: K_pairs * 8 */
    int M_rows,
    int K,
    int lda
) {
    int K_pairs = (K + 1) / 2;
    for (int r = 0; r < M_rows; ++r) {
        const float* row = A + (size_t)r * lda;
        int kp = 0;
        for (; kp + 16 <= K_pairs; kp += 16) {
            /* Load 32 contiguous FP32 elements = 16 BF16 pairs. */
            int k0 = kp * 2;
            __m512 lo = _mm512_loadu_ps(row + k0);
            __m512 hi = _mm512_loadu_ps(row + k0 + 16);
            /* Interleave even/odd pairs after converting to BF16:
             * _mm512_cvtne2ps_pbh(hi, lo) yields 32 BF16 lanes in order [lo[0..15], hi[0..15]]!
             * As 16 uint32_t values, lane i is already (lo[2i] | (lo[2i+1] << 16))! */
            __m512bh b16 = _mm512_cvtne2ps_pbh(hi, lo);
            uint32_t tmp[16];
            _mm512_storeu_si512((void*)tmp, (__m512i)b16);
            for (int j = 0; j < 16; ++j) {
                A_pairs[(size_t)(kp + j) * 8 + r] = tmp[j];
            }
        }
        for (; kp < K_pairs; ++kp) {
            int k0 = kp * 2;
            uint32_t pair = (uint32_t)f32_to_bf16_rne(row[k0]);
            if (k0 + 1 < K) pair |= ((uint32_t)f32_to_bf16_rne(row[k0 + 1]) << 16);
            A_pairs[(size_t)kp * 8 + r] = pair;
        }
    }
}

static inline void kernel_8x32_bf16_packed(
    const uint32_t* restrict A_pairs, /* [K_pairs][8] in L1 cache */
    const uint16_t* restrict Bp_bf16, /* [K_pairs][32][2] */
    float* restrict C,
    int M_rows,
    int N_rem,
    int ldc,
    int K_pairs
) {
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

    const uint16_t* bp = Bp_bf16;
    const uint32_t* ap = A_pairs;
    if (M_rows == 8) {
        int kp = 0;
        for (; kp + 4 <= K_pairs; kp += 4) {
            _mm_prefetch((const char*)(bp + 256), _MM_HINT_T0);
            _mm_prefetch((const char*)(bp + 384), _MM_HINT_T0);
            #define STEP_BF16(OFF) do { \
                __m512bh b0 = (__m512bh)_mm512_loadu_si512((const void*)(bp + (OFF) * 64)); \
                __m512bh b1 = (__m512bh)_mm512_loadu_si512((const void*)(bp + (OFF) * 64 + 32)); \
                const uint32_t* ar = ap + (OFF) * 8; \
                __m512bh a0 = (__m512bh)_mm512_set1_epi32((int)ar[0]); c00 = _mm512_dpbf16_ps(c00, a0, b0); c01 = _mm512_dpbf16_ps(c01, a0, b1); \
                __m512bh a1 = (__m512bh)_mm512_set1_epi32((int)ar[1]); c10 = _mm512_dpbf16_ps(c10, a1, b0); c11 = _mm512_dpbf16_ps(c11, a1, b1); \
                __m512bh a2 = (__m512bh)_mm512_set1_epi32((int)ar[2]); c20 = _mm512_dpbf16_ps(c20, a2, b0); c21 = _mm512_dpbf16_ps(c21, a2, b1); \
                __m512bh a3 = (__m512bh)_mm512_set1_epi32((int)ar[3]); c30 = _mm512_dpbf16_ps(c30, a3, b0); c31 = _mm512_dpbf16_ps(c31, a3, b1); \
                __m512bh a4 = (__m512bh)_mm512_set1_epi32((int)ar[4]); c40 = _mm512_dpbf16_ps(c40, a4, b0); c41 = _mm512_dpbf16_ps(c41, a4, b1); \
                __m512bh a5 = (__m512bh)_mm512_set1_epi32((int)ar[5]); c50 = _mm512_dpbf16_ps(c50, a5, b0); c51 = _mm512_dpbf16_ps(c51, a5, b1); \
                __m512bh a6 = (__m512bh)_mm512_set1_epi32((int)ar[6]); c60 = _mm512_dpbf16_ps(c60, a6, b0); c61 = _mm512_dpbf16_ps(c61, a6, b1); \
                __m512bh a7 = (__m512bh)_mm512_set1_epi32((int)ar[7]); c70 = _mm512_dpbf16_ps(c70, a7, b0); c71 = _mm512_dpbf16_ps(c71, a7, b1); \
            } while (0)
            STEP_BF16(0); STEP_BF16(1); STEP_BF16(2); STEP_BF16(3);
            #undef STEP_BF16
            bp += 256;
            ap += 32;
        }
        for (; kp < K_pairs; ++kp) {
            __m512bh b0 = (__m512bh)_mm512_loadu_si512((const void*)bp);
            __m512bh b1 = (__m512bh)_mm512_loadu_si512((const void*)(bp + 32));
            __m512bh a0 = (__m512bh)_mm512_set1_epi32((int)ap[0]); c00 = _mm512_dpbf16_ps(c00, a0, b0); c01 = _mm512_dpbf16_ps(c01, a0, b1);
            __m512bh a1 = (__m512bh)_mm512_set1_epi32((int)ap[1]); c10 = _mm512_dpbf16_ps(c10, a1, b0); c11 = _mm512_dpbf16_ps(c11, a1, b1);
            __m512bh a2 = (__m512bh)_mm512_set1_epi32((int)ap[2]); c20 = _mm512_dpbf16_ps(c20, a2, b0); c21 = _mm512_dpbf16_ps(c21, a2, b1);
            __m512bh a3 = (__m512bh)_mm512_set1_epi32((int)ap[3]); c30 = _mm512_dpbf16_ps(c30, a3, b0); c31 = _mm512_dpbf16_ps(c31, a3, b1);
            __m512bh a4 = (__m512bh)_mm512_set1_epi32((int)ap[4]); c40 = _mm512_dpbf16_ps(c40, a4, b0); c41 = _mm512_dpbf16_ps(c41, a4, b1);
            __m512bh a5 = (__m512bh)_mm512_set1_epi32((int)ap[5]); c50 = _mm512_dpbf16_ps(c50, a5, b0); c51 = _mm512_dpbf16_ps(c51, a5, b1);
            __m512bh a6 = (__m512bh)_mm512_set1_epi32((int)ap[6]); c60 = _mm512_dpbf16_ps(c60, a6, b0); c61 = _mm512_dpbf16_ps(c61, a6, b1);
            __m512bh a7 = (__m512bh)_mm512_set1_epi32((int)ap[7]); c70 = _mm512_dpbf16_ps(c70, a7, b0); c71 = _mm512_dpbf16_ps(c71, a7, b1);
            bp += 64;
            ap += 8;
        }
    } else {
        for (int kp = 0; kp < K_pairs; ++kp) {
            __m512bh b0 = (__m512bh)_mm512_loadu_si512((const void*)bp);
            __m512bh b1 = (__m512bh)_mm512_loadu_si512((const void*)(bp + 32));
            if (M_rows > 0) { __m512bh av = (__m512bh)_mm512_set1_epi32((int)ap[0]); c00 = _mm512_dpbf16_ps(c00, av, b0); c01 = _mm512_dpbf16_ps(c01, av, b1); }
            if (M_rows > 1) { __m512bh av = (__m512bh)_mm512_set1_epi32((int)ap[1]); c10 = _mm512_dpbf16_ps(c10, av, b0); c11 = _mm512_dpbf16_ps(c11, av, b1); }
            if (M_rows > 2) { __m512bh av = (__m512bh)_mm512_set1_epi32((int)ap[2]); c20 = _mm512_dpbf16_ps(c20, av, b0); c21 = _mm512_dpbf16_ps(c21, av, b1); }
            if (M_rows > 3) { __m512bh av = (__m512bh)_mm512_set1_epi32((int)ap[3]); c30 = _mm512_dpbf16_ps(c30, av, b0); c31 = _mm512_dpbf16_ps(c31, av, b1); }
            if (M_rows > 4) { __m512bh av = (__m512bh)_mm512_set1_epi32((int)ap[4]); c40 = _mm512_dpbf16_ps(c40, av, b0); c41 = _mm512_dpbf16_ps(c41, av, b1); }
            if (M_rows > 5) { __m512bh av = (__m512bh)_mm512_set1_epi32((int)ap[5]); c50 = _mm512_dpbf16_ps(c50, av, b0); c51 = _mm512_dpbf16_ps(c51, av, b1); }
            if (M_rows > 6) { __m512bh av = (__m512bh)_mm512_set1_epi32((int)ap[6]); c60 = _mm512_dpbf16_ps(c60, av, b0); c61 = _mm512_dpbf16_ps(c61, av, b1); }
            bp += 64;
            ap += 8;
        }
    }

    __m512 zero = _mm512_setzero_ps();
    __m512 rows[8][2] = {
        { _mm512_max_ps(c00, zero), _mm512_max_ps(c01, zero) },
        { _mm512_max_ps(c10, zero), _mm512_max_ps(c11, zero) },
        { _mm512_max_ps(c20, zero), _mm512_max_ps(c21, zero) },
        { _mm512_max_ps(c30, zero), _mm512_max_ps(c31, zero) },
        { _mm512_max_ps(c40, zero), _mm512_max_ps(c41, zero) },
        { _mm512_max_ps(c50, zero), _mm512_max_ps(c51, zero) },
        { _mm512_max_ps(c60, zero), _mm512_max_ps(c61, zero) },
        { _mm512_max_ps(c70, zero), _mm512_max_ps(c71, zero) },
    };

    if (N_rem >= NS_NR) {
        for (int r = 0; r < M_rows; ++r) {
            _mm512_storeu_ps(C + r * ldc, rows[r][0]);
            _mm512_storeu_ps(C + r * ldc + 16, rows[r][1]);
        }
    } else {
        __mmask16 m0 = (N_rem >= 16) ? 0xFFFFu : (N_rem > 0 ? (__mmask16)((1u << N_rem) - 1u) : 0u);
        int rem1 = N_rem - 16;
        __mmask16 m1 = (rem1 > 0) ? (__mmask16)((1u << rem1) - 1u) : 0u;
        for (int r = 0; r < M_rows; ++r) {
            if (m0) _mm512_mask_storeu_ps(C + r * ldc, m0, rows[r][0]);
            if (m1) _mm512_mask_storeu_ps(C + r * ldc + 16, m1, rows[r][1]);
        }
    }
}
#endif /* __AVX512BF16__ */

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
/* Quantize up to 8 rows of A into uint8_t (+128 zero-point) packed as 4 K-bytes per u32. */
static inline void pack_a_u8_tile(
    const float* restrict A,
    uint32_t* restrict Ap,
    float* restrict scale_a_out,
    int M_rows,
    int K,
    int lda
) {
    int K_quads = (K + 3) / 4;
    float inv_s[8];
    __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFFu));
    for (int r = 0; r < M_rows; ++r) {
        const float* row = A + (size_t)r * lda;
        __m512 vmax = _mm512_setzero_ps();
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 v = _mm512_and_ps(_mm512_loadu_ps(row + k), abs_mask);
            vmax = _mm512_max_ps(vmax, v);
        }
        float mx = _mm512_reduce_max_ps(vmax);
        for (; k < K; ++k) {
            float a = row[k] < 0.0f ? -row[k] : row[k];
            if (a > mx) mx = a;
        }
        float s = mx > 1e-12f ? (mx / 127.0f) : 1.0f;
        scale_a_out[r] = s;
        inv_s[r] = mx > 1e-12f ? (127.0f / mx) : 0.0f;
    }
    for (int r = M_rows; r < 8; ++r) {
        inv_s[r] = 0.0f;
    }
    __m512 v127 = _mm512_set1_ps(127.0f);
    __m512 vn127 = _mm512_set1_ps(-127.0f);
    __m512i v128 = _mm512_set1_epi32(128);
    int kq_vec_end = (K / 16) * 4;
    for (int r = 0; r < M_rows; ++r) {
        const float* row = A + (size_t)r * lda;
        __m512 vinv = _mm512_set1_ps(inv_s[r]);
        int k = 0;
        for (int kq = 0; kq < kq_vec_end; kq += 4, k += 16) {
            __m512 x = _mm512_mul_ps(_mm512_loadu_ps(row + k), vinv);
            x = _mm512_min_ps(_mm512_max_ps(x, vn127), v127);
            __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(x), v128);
            __m128i b16 = _mm512_cvtepi32_epi8(qi);
            uint32_t q4[4];
            _mm_storeu_si128((__m128i*)q4, b16);
            Ap[(size_t)(kq + 0) * 8 + r] = q4[0];
            Ap[(size_t)(kq + 1) * 8 + r] = q4[1];
            Ap[(size_t)(kq + 2) * 8 + r] = q4[2];
            Ap[(size_t)(kq + 3) * 8 + r] = q4[3];
        }
        for (int kq = kq_vec_end; kq < K_quads; ++kq) {
            int k0 = kq * 4;
            float inv = inv_s[r];
            uint32_t packed = 0;
            for (int b = 0; b < 4; ++b) {
                int kk = k0 + b;
                int q = 0;
                if (kk < K) {
                    float v = row[kk] * inv;
                    int qi = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    q = qi;
                }
                packed |= ((uint32_t)(uint8_t)(q + 128)) << (b * 8);
            }
            Ap[(size_t)kq * 8 + r] = packed;
        }
    }
    for (int kq = 0; kq < K_quads; ++kq) {
        for (int r = M_rows; r < 8; ++r) Ap[(size_t)kq * 8 + r] = 0x80808080u;
    }
}

static inline void kernel_8x32_int8_vnni(
    const uint32_t* restrict Ap,
    const int8_t* restrict Bp,
    const float* restrict scale_a,
    const float* restrict scale_b,
    const float* restrict zp_bias,
    float* restrict C,
    int M_rows,
    int N_rem,
    int ldc,
    int K_quads
) {
    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
    __m512i c60 = _mm512_setzero_si512(), c61 = _mm512_setzero_si512();
    __m512i c70 = _mm512_setzero_si512(), c71 = _mm512_setzero_si512();

    const int32_t* bp = (const int32_t*)Bp;
    const uint32_t* ap = Ap;

    if (M_rows == 8) {
        int kq = 0;
        for (; kq + 1 < K_quads; kq += 2) {
            _mm_prefetch((const char*)(bp + 128), _MM_HINT_T0);
            __m512i b0 = _mm512_loadu_si512((const void*)bp);
            __m512i b1 = _mm512_loadu_si512((const void*)(bp + 16));
            __m512i a0 = _mm512_set1_epi32((int)ap[0]); c00 = _mm512_dpbusd_epi32(c00, a0, b0); c01 = _mm512_dpbusd_epi32(c01, a0, b1);
            __m512i a1 = _mm512_set1_epi32((int)ap[1]); c10 = _mm512_dpbusd_epi32(c10, a1, b0); c11 = _mm512_dpbusd_epi32(c11, a1, b1);
            __m512i a2 = _mm512_set1_epi32((int)ap[2]); c20 = _mm512_dpbusd_epi32(c20, a2, b0); c21 = _mm512_dpbusd_epi32(c21, a2, b1);
            __m512i a3 = _mm512_set1_epi32((int)ap[3]); c30 = _mm512_dpbusd_epi32(c30, a3, b0); c31 = _mm512_dpbusd_epi32(c31, a3, b1);
            __m512i a4 = _mm512_set1_epi32((int)ap[4]); c40 = _mm512_dpbusd_epi32(c40, a4, b0); c41 = _mm512_dpbusd_epi32(c41, a4, b1);
            __m512i a5 = _mm512_set1_epi32((int)ap[5]); c50 = _mm512_dpbusd_epi32(c50, a5, b0); c51 = _mm512_dpbusd_epi32(c51, a5, b1);
            __m512i a6 = _mm512_set1_epi32((int)ap[6]); c60 = _mm512_dpbusd_epi32(c60, a6, b0); c61 = _mm512_dpbusd_epi32(c61, a6, b1);
            __m512i a7 = _mm512_set1_epi32((int)ap[7]); c70 = _mm512_dpbusd_epi32(c70, a7, b0); c71 = _mm512_dpbusd_epi32(c71, a7, b1);

            __m512i b2 = _mm512_loadu_si512((const void*)(bp + 32));
            __m512i b3 = _mm512_loadu_si512((const void*)(bp + 48));
            __m512i d0 = _mm512_set1_epi32((int)ap[8]);  c00 = _mm512_dpbusd_epi32(c00, d0, b2); c01 = _mm512_dpbusd_epi32(c01, d0, b3);
            __m512i d1 = _mm512_set1_epi32((int)ap[9]);  c10 = _mm512_dpbusd_epi32(c10, d1, b2); c11 = _mm512_dpbusd_epi32(c11, d1, b3);
            __m512i d2 = _mm512_set1_epi32((int)ap[10]); c20 = _mm512_dpbusd_epi32(c20, d2, b2); c21 = _mm512_dpbusd_epi32(c21, d2, b3);
            __m512i d3 = _mm512_set1_epi32((int)ap[11]); c30 = _mm512_dpbusd_epi32(c30, d3, b2); c31 = _mm512_dpbusd_epi32(c31, d3, b3);
            __m512i d4 = _mm512_set1_epi32((int)ap[12]); c40 = _mm512_dpbusd_epi32(c40, d4, b2); c41 = _mm512_dpbusd_epi32(c41, d4, b3);
            __m512i d5 = _mm512_set1_epi32((int)ap[13]); c50 = _mm512_dpbusd_epi32(c50, d5, b2); c51 = _mm512_dpbusd_epi32(c51, d5, b3);
            __m512i d6 = _mm512_set1_epi32((int)ap[14]); c60 = _mm512_dpbusd_epi32(c60, d6, b2); c61 = _mm512_dpbusd_epi32(c61, d6, b3);
            __m512i d7 = _mm512_set1_epi32((int)ap[15]); c70 = _mm512_dpbusd_epi32(c70, d7, b2); c71 = _mm512_dpbusd_epi32(c71, d7, b3);
            bp += 64;
            ap += 16;
        }
        for (; kq < K_quads; ++kq) {
            __m512i b0 = _mm512_loadu_si512((const void*)bp);
            __m512i b1 = _mm512_loadu_si512((const void*)(bp + 16));
            __m512i a0 = _mm512_set1_epi32((int)ap[0]); c00 = _mm512_dpbusd_epi32(c00, a0, b0); c01 = _mm512_dpbusd_epi32(c01, a0, b1);
            __m512i a1 = _mm512_set1_epi32((int)ap[1]); c10 = _mm512_dpbusd_epi32(c10, a1, b0); c11 = _mm512_dpbusd_epi32(c11, a1, b1);
            __m512i a2 = _mm512_set1_epi32((int)ap[2]); c20 = _mm512_dpbusd_epi32(c20, a2, b0); c21 = _mm512_dpbusd_epi32(c21, a2, b1);
            __m512i a3 = _mm512_set1_epi32((int)ap[3]); c30 = _mm512_dpbusd_epi32(c30, a3, b0); c31 = _mm512_dpbusd_epi32(c31, a3, b1);
            __m512i a4 = _mm512_set1_epi32((int)ap[4]); c40 = _mm512_dpbusd_epi32(c40, a4, b0); c41 = _mm512_dpbusd_epi32(c41, a4, b1);
            __m512i a5 = _mm512_set1_epi32((int)ap[5]); c50 = _mm512_dpbusd_epi32(c50, a5, b0); c51 = _mm512_dpbusd_epi32(c51, a5, b1);
            __m512i a6 = _mm512_set1_epi32((int)ap[6]); c60 = _mm512_dpbusd_epi32(c60, a6, b0); c61 = _mm512_dpbusd_epi32(c61, a6, b1);
            __m512i a7 = _mm512_set1_epi32((int)ap[7]); c70 = _mm512_dpbusd_epi32(c70, a7, b0); c71 = _mm512_dpbusd_epi32(c71, a7, b1);
            bp += 32;
            ap += 8;
        }
    } else {
        for (int kq = 0; kq < K_quads; ++kq) {
            __m512i b0 = _mm512_loadu_si512((const void*)bp);
            __m512i b1 = _mm512_loadu_si512((const void*)(bp + 16));
            if (M_rows > 0) { __m512i av = _mm512_set1_epi32((int)ap[0]); c00 = _mm512_dpbusd_epi32(c00, av, b0); c01 = _mm512_dpbusd_epi32(c01, av, b1); }
            if (M_rows > 1) { __m512i av = _mm512_set1_epi32((int)ap[1]); c10 = _mm512_dpbusd_epi32(c10, av, b0); c11 = _mm512_dpbusd_epi32(c11, av, b1); }
            if (M_rows > 2) { __m512i av = _mm512_set1_epi32((int)ap[2]); c20 = _mm512_dpbusd_epi32(c20, av, b0); c21 = _mm512_dpbusd_epi32(c21, av, b1); }
            if (M_rows > 3) { __m512i av = _mm512_set1_epi32((int)ap[3]); c30 = _mm512_dpbusd_epi32(c30, av, b0); c31 = _mm512_dpbusd_epi32(c31, av, b1); }
            if (M_rows > 4) { __m512i av = _mm512_set1_epi32((int)ap[4]); c40 = _mm512_dpbusd_epi32(c40, av, b0); c41 = _mm512_dpbusd_epi32(c41, av, b1); }
            if (M_rows > 5) { __m512i av = _mm512_set1_epi32((int)ap[5]); c50 = _mm512_dpbusd_epi32(c50, av, b0); c51 = _mm512_dpbusd_epi32(c51, av, b1); }
            if (M_rows > 6) { __m512i av = _mm512_set1_epi32((int)ap[6]); c60 = _mm512_dpbusd_epi32(c60, av, b0); c61 = _mm512_dpbusd_epi32(c61, av, b1); }
            bp += 32;
            ap += 8;
        }
    }

    __m512 zero = _mm512_setzero_ps();
    __m512i accs[8][2] = {
        { c00, c01 }, { c10, c11 }, { c20, c21 }, { c30, c31 },
        { c40, c41 }, { c50, c51 }, { c60, c61 }, { c70, c71 },
    };

    if (N_rem >= NS_NR) {
        __m512 sb0 = _mm512_loadu_ps(scale_b);
        __m512 sb1 = _mm512_loadu_ps(scale_b + 16);
        __m512 zb0 = _mm512_loadu_ps(zp_bias);
        __m512 zb1 = _mm512_loadu_ps(zp_bias + 16);
        for (int r = 0; r < M_rows; ++r) {
            __m512 sa = _mm512_set1_ps(scale_a[r]);
            __m512 v0 = _mm512_max_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_cvtepi32_ps(accs[r][0]), zb0), _mm512_mul_ps(sa, sb0)), zero);
            __m512 v1 = _mm512_max_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_cvtepi32_ps(accs[r][1]), zb1), _mm512_mul_ps(sa, sb1)), zero);
            _mm512_storeu_ps(C + r * ldc, v0);
            _mm512_storeu_ps(C + r * ldc + 16, v1);
        }
    } else {
        __mmask16 m0 = (N_rem >= 16) ? 0xFFFFu : (N_rem > 0 ? (__mmask16)((1u << N_rem) - 1u) : 0u);
        int rem1 = N_rem - 16;
        __mmask16 m1 = (rem1 > 0) ? (__mmask16)((1u << rem1) - 1u) : 0u;
        __m512 sb0 = m0 ? _mm512_maskz_loadu_ps(m0, scale_b) : zero;
        __m512 sb1 = m1 ? _mm512_maskz_loadu_ps(m1, scale_b + 16) : zero;
        __m512 zb0 = m0 ? _mm512_maskz_loadu_ps(m0, zp_bias) : zero;
        __m512 zb1 = m1 ? _mm512_maskz_loadu_ps(m1, zp_bias + 16) : zero;
        for (int r = 0; r < M_rows; ++r) {
            __m512 sa = _mm512_set1_ps(scale_a[r]);
            if (m0) {
                __m512 v0 = _mm512_max_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_cvtepi32_ps(accs[r][0]), zb0), _mm512_mul_ps(sa, sb0)), zero);
                _mm512_mask_storeu_ps(C + r * ldc, m0, v0);
            }
            if (m1) {
                __m512 v1 = _mm512_max_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_cvtepi32_ps(accs[r][1]), zb1), _mm512_mul_ps(sa, sb1)), zero);
                _mm512_mask_storeu_ps(C + r * ldc + 16, m1, v1);
            }
        }
    }
}
#endif /* __AVX512VNNI__ */
#endif /* __AVX512F__ */

static void ns_pin_self(int tid, int nt) {
    int cores = ns_cpu_count();
    if (cores < 2 || nt <= 1) return;
    /* Map threads to even logical CPUs first (1 per physical Zen 5 core when nt <= cores/2). */
    int target = (nt <= cores / 2) ? ((tid * 2) % cores) : (tid % cores);
#ifdef _WIN32
    if (target < 64) {
        SetThreadAffinityMask(GetCurrentThread(), ((DWORD_PTR)1) << target);
    }
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(target, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)target;
#endif
}

static void execute_slice(int tid, int nt) {
    const NsTask* t = &g_task;
    if (t->kind == NS_JOB_NONE || t->kind == NS_JOB_QUIT) return;

    int total_panels = t->n_panels;
    int p_start = (tid * total_panels) / nt;
    int p_end = ((tid + 1) * total_panels) / nt;
    if (p_start >= p_end) return;

    int M = t->M;
    int N = t->N;
    int K = t->K;

    if (t->kind == NS_JOB_FP32) {
        const float* Bp_base = (const float*)t->B_packed;
        size_t panel_stride = (size_t)K * NS_NR;
        for (int p = p_start; p < p_end; ++p) {
            int n0 = p * NS_NR;
            int n_rem = N - n0;
            const float* Bp = Bp_base + (size_t)p * panel_stride;
            for (int m0 = 0; m0 < M; m0 += NS_MR) {
                int m_rows = M - m0;
                if (m_rows > NS_MR) m_rows = NS_MR;
#if defined(__AVX512F__)
                kernel_8x32_fp32(t->A + (size_t)m0 * K, Bp, t->C + (size_t)m0 * N + n0, m_rows, n_rem, N, K, K);
#else
                for (int r = 0; r < m_rows; ++r) {
                    int n_lim = n_rem < NS_NR ? n_rem : NS_NR;
                    for (int c = 0; c < n_lim; ++c) {
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) acc += t->A[(size_t)(m0 + r) * K + k] * Bp[(size_t)k * NS_NR + c];
                        t->C[(size_t)(m0 + r) * N + n0 + c] = acc > 0.0f ? acc : 0.0f;
                    }
                }
#endif
            }
        }
    } else if (t->kind == NS_JOB_BF16) {
        const uint16_t* Bp_base = (const uint16_t*)t->B_packed;
        int K_pairs = (K + 1) / 2;
        size_t panel_stride = (size_t)K_pairs * NS_NR * 2;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
        int m_tiles = (M + NS_MR - 1) / NS_MR;
        if (g_a_bf16 != NULL && nt > 1 && m_tiles >= 2) {
            /* Phase A: pack A tiles ONCE in parallel across all threads. */
            for (int mt = tid; mt < m_tiles; mt += nt) {
                int m0 = mt * NS_MR;
                int m_rows = M - m0;
                if (m_rows > NS_MR) m_rows = NS_MR;
                pack_a_bf16_tile(t->A + (size_t)m0 * K, g_a_bf16 + (size_t)mt * K_pairs * 8, m_rows, K, K);
            }
            atomic_fetch_add_explicit(&g_pack_done, 1, memory_order_release);
            while (atomic_load_explicit(&g_pack_done, memory_order_acquire) < nt) {
                _mm_pause();
            }
            /* Phase B: compute assigned N panels with zero redundant A packing. */
            for (int p = p_start; p < p_end; ++p) {
                int n0 = p * NS_NR;
                int n_rem = N - n0;
                const uint16_t* Bp = Bp_base + (size_t)p * panel_stride;
                for (int mt = 0; mt < m_tiles; ++mt) {
                    int m0 = mt * NS_MR;
                    int m_rows = M - m0;
                    if (m_rows > NS_MR) m_rows = NS_MR;
                    kernel_8x32_bf16_packed(
                        g_a_bf16 + (size_t)mt * K_pairs * 8,
                        Bp,
                        t->C + (size_t)m0 * N + n0,
                        m_rows,
                        n_rem,
                        N,
                        K_pairs
                    );
                }
            }
        } else {
            uint32_t stack_a[1024 * 8];
            uint32_t* a_buf = (K_pairs <= 1024) ? stack_a : (uint32_t*)malloc((size_t)K_pairs * 8 * sizeof(uint32_t));
            for (int m0 = 0; m0 < M; m0 += NS_MR) {
                int m_rows = M - m0;
                if (m_rows > NS_MR) m_rows = NS_MR;
                pack_a_bf16_tile(t->A + (size_t)m0 * K, a_buf, m_rows, K, K);
                for (int p = p_start; p < p_end; ++p) {
                    int n0 = p * NS_NR;
                    int n_rem = N - n0;
                    const uint16_t* Bp = Bp_base + (size_t)p * panel_stride;
                    kernel_8x32_bf16_packed(a_buf, Bp, t->C + (size_t)m0 * N + n0, m_rows, n_rem, N, K_pairs);
                }
            }
            if (a_buf != stack_a) free(a_buf);
        }
#else
        for (int p = p_start; p < p_end; ++p) {
            int n0 = p * NS_NR;
            int n_rem = N - n0;
            const uint16_t* Bp = Bp_base + (size_t)p * panel_stride;
            for (int m0 = 0; m0 < M; m0 += NS_MR) {
                int m_rows = M - m0;
                if (m_rows > NS_MR) m_rows = NS_MR;
                for (int r = 0; r < m_rows; ++r) {
                    int n_lim = n_rem < NS_NR ? n_rem : NS_NR;
                    for (int c = 0; c < n_lim; ++c) {
                        float acc = 0.0f;
                        for (int kp = 0; kp < K_pairs; ++kp) {
                            uint32_t u0 = (uint32_t)Bp[(size_t)kp * 64 + c * 2] << 16;
                            uint32_t u1 = (uint32_t)Bp[(size_t)kp * 64 + c * 2 + 1] << 16;
                            float b0, b1;
                            memcpy(&b0, &u0, 4);
                            memcpy(&b1, &u1, 4);
                            int k0 = kp * 2;
                            acc += t->A[(size_t)(m0 + r) * K + k0] * b0;
                            if (k0 + 1 < K) acc += t->A[(size_t)(m0 + r) * K + k0 + 1] * b1;
                        }
                        t->C[(size_t)(m0 + r) * N + n0 + c] = acc > 0.0f ? acc : 0.0f;
                    }
                }
            }
        }
#endif
    } else if (t->kind == NS_JOB_INT8) {
        int n_panels = t->n_panels;
        int K_quads = (K + 3) / 4;
        size_t panel_stride = (size_t)K_quads * NS_NR * 4;
        const int8_t* Bp_base = (const int8_t*)t->B_packed;
        size_t weights_bytes = (size_t)n_panels * panel_stride;
        const float* scale_b = (const float*)(Bp_base + weights_bytes);
        const float* zp_bias = scale_b + N;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
        int m_tiles = (M + NS_MR - 1) / NS_MR;
        if (g_a_u8 != NULL && g_scale_a != NULL && nt > 1 && m_tiles >= 2) {
            for (int mt = tid; mt < m_tiles; mt += nt) {
                int m0 = mt * NS_MR;
                int m_rows = M - m0;
                if (m_rows > NS_MR) m_rows = NS_MR;
                pack_a_u8_tile(
                    t->A + (size_t)m0 * K,
                    g_a_u8 + (size_t)mt * K_quads * 8,
                    g_scale_a + m0,
                    m_rows, K, K
                );
            }
            atomic_fetch_add_explicit(&g_pack_done, 1, memory_order_release);
            while (atomic_load_explicit(&g_pack_done, memory_order_acquire) < nt) {
                _mm_pause();
            }
            for (int p = p_start; p < p_end; ++p) {
                int n0 = p * NS_NR;
                int n_rem = N - n0;
                const int8_t* Bp = Bp_base + (size_t)p * panel_stride;
                for (int mt = 0; mt < m_tiles; ++mt) {
                    int m0 = mt * NS_MR;
                    int m_rows = M - m0;
                    if (m_rows > NS_MR) m_rows = NS_MR;
                    kernel_8x32_int8_vnni(
                        g_a_u8 + (size_t)mt * K_quads * 8,
                        Bp,
                        g_scale_a + m0,
                        scale_b + n0,
                        zp_bias + n0,
                        t->C + (size_t)m0 * N + n0,
                        m_rows, n_rem, N, K_quads
                    );
                }
            }
        } else {
            uint32_t stack_a[512 * 8];
            uint32_t* a_buf = (K_quads <= 512) ? stack_a : (uint32_t*)malloc((size_t)K_quads * 8 * sizeof(uint32_t));
            float sa_buf[8];
            for (int m0 = 0; m0 < M; m0 += NS_MR) {
                int m_rows = M - m0;
                if (m_rows > NS_MR) m_rows = NS_MR;
                pack_a_u8_tile(t->A + (size_t)m0 * K, a_buf, sa_buf, m_rows, K, K);
                for (int p = p_start; p < p_end; ++p) {
                    int n0 = p * NS_NR;
                    int n_rem = N - n0;
                    const int8_t* Bp = Bp_base + (size_t)p * panel_stride;
                    kernel_8x32_int8_vnni(a_buf, Bp, sa_buf, scale_b + n0, zp_bias + n0, t->C + (size_t)m0 * N + n0, m_rows, n_rem, N, K_quads);
                }
            }
            if (a_buf != stack_a) free(a_buf);
        }
#else
        for (int p = p_start; p < p_end; ++p) {
            int n0 = p * NS_NR;
            int n_rem = N - n0;
            int n_lim = n_rem < NS_NR ? n_rem : NS_NR;
            const int8_t* Bp = Bp_base + (size_t)p * panel_stride;
            for (int m0 = 0; m0 < M; ++m0) {
                const float* row = t->A + (size_t)m0 * K;
                float mx = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float a = row[k] < 0.0f ? -row[k] : row[k];
                    if (a > mx) mx = a;
                }
                float sa = mx > 1e-12f ? (mx / 127.0f) : 1.0f;
                float inv = mx > 1e-12f ? (127.0f / mx) : 0.0f;
                for (int c = 0; c < n_lim; ++c) {
                    int32_t acc = 0;
                    for (int kq = 0; kq < K_quads; ++kq) {
                        for (int b = 0; b < 4; ++b) {
                            int kk = kq * 4 + b;
                            int au8 = 128;
                            if (kk < K) {
                                float v = row[kk] * inv;
                                int qi = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
                                if (qi > 127) qi = 127;
                                if (qi < -127) qi = -127;
                                au8 = qi + 128;
                            }
                            acc += au8 * (int32_t)Bp[(size_t)kq * NS_NR * 4 + c * 4 + b];
                        }
                    }
                    float out = ((float)acc + zp_bias[n0 + c]) * (sa * scale_b[n0 + c]);
                    t->C[(size_t)m0 * N + n0 + c] = out > 0.0f ? out : 0.0f;
                }
            }
        }
#endif
    }
}

static void worker_loop(int tid) {
    ns_pin_self(tid, g_num_threads);
    /* Workers start from gen=0 which ns_init resets under lock before spawning. */
    int seen_gen = 0;
    int spin = 0;
    for (;;) {
        int cur = atomic_load_explicit(&g_job_gen, memory_order_acquire);
        if (cur != seen_gen) {
            seen_gen = cur;
            spin = 0;
            if (g_task.kind == NS_JOB_QUIT) {
                atomic_fetch_add_explicit(&g_done_count, 1, memory_order_release);
                break;
            }
            execute_slice(tid, g_num_threads);
            atomic_fetch_add_explicit(&g_done_count, 1, memory_order_release);
        } else {
            if (spin < NS_IDLE_SPIN_LIMIT) {
                _mm_pause();
                ++spin;
            } else {
                ns_yield();
            }
        }
    }
}

#ifdef _WIN32
static DWORD WINAPI worker_entry(LPVOID arg) {
    worker_loop((int)(intptr_t)arg);
    return 0;
}
#else
static void* worker_entry(void* arg) {
    worker_loop((int)(intptr_t)arg);
    return NULL;
}
#endif

/* Only signal and join threads that actually started, including a partial pool.
   Keep g_num_threads stable until the last worker has finished reading it. */
static void stop_workers_locked(int workers) {
    if (workers > 0) {
        g_task.kind = NS_JOB_QUIT;
        atomic_store_explicit(&g_done_count, 0, memory_order_release);
        atomic_fetch_add_explicit(&g_job_gen, 1, memory_order_release);
        while (atomic_load_explicit(&g_done_count, memory_order_acquire) < workers) {
            _mm_pause();
        }
        for (int i = 0; i < workers; ++i) {
#ifdef _WIN32
            WaitForSingleObject(g_handles[i], INFINITE);
            CloseHandle(g_handles[i]);
#else
            pthread_join(g_handles[i], NULL);
#endif
        }
    }
}

static void shutdown_locked(void) {
    if (!g_workers_started) return;
    stop_workers_locked(g_num_threads - 1);
    g_workers_started = 0;
    g_num_threads = 0;
}

NS_API int ns_capabilities(void) {
    int caps = 0;
#if defined(__AVX512F__)
    caps |= 1;
#endif
#if defined(__AVX512BF16__)
    caps |= 2;
#endif
#if defined(__AVX512VNNI__)
    caps |= 4;
#endif
    return caps;
}

NS_API const char* ns_isa_info(void) {
#if defined(__AVX512F__) && defined(__AVX512BF16__) && defined(__AVX512VNNI__)
    return "avx512f+bf16+vnni";
#elif defined(__AVX512F__) && defined(__AVX512BF16__)
    return "avx512f+bf16";
#elif defined(__AVX512F__) && defined(__AVX512VNNI__)
    return "avx512f+vnni";
#elif defined(__AVX512F__)
    return "avx512f";
#else
    return "scalar";
#endif
}

NS_API int ns_init(int num_threads) {
    ns_lock();
    int cores = ns_cpu_count();
    int want = num_threads > 0 ? num_threads : (cores > 16 ? 16 : cores);
    if (want < 1) want = 1;
    if (want > NS_MAX_THREADS) want = NS_MAX_THREADS;

    if (g_workers_started && g_num_threads == want) {
        ns_unlock();
        return want;
    }
    shutdown_locked();
    g_num_threads = want;
    ns_pin_self(0, want);
    g_task.kind = NS_JOB_NONE;
    atomic_store_explicit(&g_job_gen, 0, memory_order_release);
    atomic_store_explicit(&g_done_count, 0, memory_order_release);
    int workers = want - 1;
    for (int i = 0; i < workers; ++i) {
        intptr_t tid = (intptr_t)(i + 1);
#ifdef _WIN32
        g_handles[i] = CreateThread(NULL, 0, worker_entry, (LPVOID)tid, 0, NULL);
        int started = g_handles[i] != NULL;
#else
        int started = pthread_create(&g_handles[i], NULL, worker_entry, (void*)tid) == 0;
#endif
        if (!started) {
            stop_workers_locked(i);
            g_task.kind = NS_JOB_NONE;
            g_num_threads = 1;
            break;
        }
    }
    g_workers_started = 1;
    int actual = g_num_threads;
    ns_unlock();
    return actual;
}

NS_API int ns_get_threads(void) {
    return g_num_threads > 0 ? g_num_threads : 1;
}

NS_API void ns_shutdown(void) {
    ns_lock();
    shutdown_locked();
    ns_unlock();
}

NS_API void ns_pack_b_fp32(const float* B_rowmajor, float* B_packed, int K, int N) {
    int n_panels = (N + NS_NR - 1) / NS_NR;
    for (int p = 0; p < n_panels; ++p) {
        int n0 = p * NS_NR;
        float* dst = B_packed + (size_t)p * K * NS_NR;
        for (int k = 0; k < K; ++k) {
            const float* src = B_rowmajor + (size_t)k * N + n0;
            float* out = dst + (size_t)k * NS_NR;
            int valid = N - n0;
            if (valid >= NS_NR) {
                memcpy(out, src, NS_NR * sizeof(float));
            } else {
                for (int c = 0; c < NS_NR; ++c) out[c] = (c < valid) ? src[c] : 0.0f;
            }
        }
    }
}

NS_API void ns_pack_b_bf16(const float* B_rowmajor, uint16_t* B_bf16_packed, int K, int N) {
    int n_panels = (N + NS_NR - 1) / NS_NR;
    int K_pairs = (K + 1) / 2;
    for (int p = 0; p < n_panels; ++p) {
        int n0 = p * NS_NR;
        uint16_t* dst = B_bf16_packed + (size_t)p * K_pairs * NS_NR * 2;
        for (int kp = 0; kp < K_pairs; ++kp) {
            int k0 = kp * 2;
            int k1 = k0 + 1;
            int has_k1 = (k1 < K);
            uint16_t* out = dst + (size_t)kp * NS_NR * 2;
            for (int c = 0; c < NS_NR; ++c) {
                int col = n0 + c;
                if (col < N) {
                    out[c * 2] = f32_to_bf16_rne(B_rowmajor[(size_t)k0 * N + col]);
                    out[c * 2 + 1] = has_k1 ? f32_to_bf16_rne(B_rowmajor[(size_t)k1 * N + col]) : 0;
                } else {
                    out[c * 2] = 0;
                    out[c * 2 + 1] = 0;
                }
            }
        }
    }
}

static void dispatch_gemm(NsJobKind kind, const float* A, const void* B_packed, float* C, int M, int N, int K) {
    if (!g_workers_started) ns_init(0);
    int n_panels = (N + NS_NR - 1) / NS_NR;
    if (n_panels <= 0 || M <= 0 || K <= 0) return;

    if (kind == NS_JOB_BF16) {
        int m_tiles = (M + NS_MR - 1) / NS_MR;
        int K_pairs = (K + 1) / 2;
        size_t need = (size_t)m_tiles * (size_t)K_pairs * 8;
        if (need > g_a_bf16_cap) {
            free(g_a_bf16);
            g_a_bf16 = (uint32_t*)malloc(need * sizeof(uint32_t));
            g_a_bf16_cap = g_a_bf16 ? need : 0;
        }
        atomic_store_explicit(&g_pack_done, 0, memory_order_release);
    } else if (kind == NS_JOB_INT8) {
        int m_tiles = (M + NS_MR - 1) / NS_MR;
        int K_quads = (K + 3) / 4;
        size_t need_a = (size_t)m_tiles * (size_t)K_quads * 8;
        if (need_a > g_a_u8_cap) {
            free(g_a_u8);
            g_a_u8 = (uint32_t*)malloc(need_a * sizeof(uint32_t));
            g_a_u8_cap = g_a_u8 ? need_a : 0;
        }
        if ((size_t)M > g_scale_a_cap) {
            free(g_scale_a);
            g_scale_a = (float*)malloc((size_t)M * sizeof(float));
            g_scale_a_cap = g_scale_a ? (size_t)M : 0;
        }
        atomic_store_explicit(&g_pack_done, 0, memory_order_release);
    }

    int workers = g_num_threads - 1;
    g_task.A = A;
    g_task.B_packed = B_packed;
    g_task.C = C;
    g_task.M = M;
    g_task.N = N;
    g_task.K = K;
    g_task.n_panels = n_panels;
    g_task.kind = kind;

    if (workers <= 0 || n_panels == 1) {
        execute_slice(0, 1);
        return;
    }

    atomic_store_explicit(&g_done_count, 0, memory_order_release);
    atomic_fetch_add_explicit(&g_job_gen, 1, memory_order_release);
    execute_slice(0, g_num_threads);
    while (atomic_load_explicit(&g_done_count, memory_order_acquire) < workers) {
        _mm_pause();
    }
}

NS_API void ns_gemm_relu_fp32(const float* A, const float* B_packed, float* C, int M, int N, int K) {
    dispatch_gemm(NS_JOB_FP32, A, B_packed, C, M, N, K);
}

NS_API void ns_gemm_relu_bf16(const float* A_fp32, const uint16_t* B_bf16_packed, float* C_fp32, int M, int N, int K) {
    dispatch_gemm(NS_JOB_BF16, A_fp32, B_bf16_packed, C_fp32, M, N, K);
}

NS_API size_t ns_packed_b_int8_bytes(int K, int N) {
    int n_panels = (N + NS_NR - 1) / NS_NR;
    int K_quads = (K + 3) / 4;
    size_t w_bytes = (size_t)n_panels * (size_t)K_quads * NS_NR * 4;
    return w_bytes + (size_t)N * 2 * sizeof(float);
}

NS_API void ns_pack_b_int8(const float* B_rowmajor, int K, int N, void* B_packed_out) {
    int n_panels = (N + NS_NR - 1) / NS_NR;
    int K_quads = (K + 3) / 4;
    size_t w_bytes = (size_t)n_panels * (size_t)K_quads * NS_NR * 4;
    int8_t* W = (int8_t*)B_packed_out;
    float* scale_b = (float*)(W + w_bytes);
    float* zp_bias = scale_b + N;

    for (int col = 0; col < N; ++col) {
        float mx = 0.0f;
        for (int k = 0; k < K; ++k) {
            float v = B_rowmajor[(size_t)k * N + col];
            float a = v < 0.0f ? -v : v;
            if (a > mx) mx = a;
        }
        scale_b[col] = mx > 1e-12f ? (mx / 127.0f) : 1.0f;
    }

    memset(W, 0, w_bytes);
    for (int col = 0; col < N; ++col) {
        float inv = scale_b[col] > 1e-12f ? (1.0f / scale_b[col]) : 0.0f;
        int p = col / NS_NR;
        int c = col % NS_NR;
        int32_t sum_q = 0;
        int8_t* p_dst = W + (size_t)p * (size_t)K_quads * NS_NR * 4;
        for (int k = 0; k < K; ++k) {
            float v = B_rowmajor[(size_t)k * N + col] * inv;
            int qi = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            sum_q += qi;
            int kq = k / 4;
            int kb = k % 4;
            p_dst[(size_t)kq * NS_NR * 4 + c * 4 + kb] = (int8_t)qi;
        }
        zp_bias[col] = -128.0f * (float)sum_q;
    }
}

NS_API void ns_gemm_relu_int8_packed(const float* A_fp32, const void* B_int8_packed, float* C_fp32, int M, int N, int K, int threads) {
    if (threads > 0 && threads != g_num_threads) ns_init(threads);
    dispatch_gemm(NS_JOB_INT8, A_fp32, B_int8_packed, C_fp32, M, N, K);
}

/* ============================================================================
 * ROLM ("Read Once, Loop Many", arXiv:2612.46794) Dense Context-Expert Router
 * Scores N context chunks against query q[dim] and writes exact top-k indices.
 * ============================================================================ */

static void rolm_insert_topk(int idx, float score, int top_k, int* out_idx, float* out_scores, int* filled) {
    int n = *filled;
    if (n < top_k) {
        int pos = n;
        while (pos > 0 && out_scores[pos - 1] < score) {
            out_scores[pos] = out_scores[pos - 1];
            out_idx[pos] = out_idx[pos - 1];
            pos--;
        }
        out_scores[pos] = score;
        out_idx[pos] = idx;
        *filled = n + 1;
    } else if (score > out_scores[top_k - 1]) {
        int pos = top_k - 1;
        while (pos > 0 && out_scores[pos - 1] < score) {
            out_scores[pos] = out_scores[pos - 1];
            out_idx[pos] = out_idx[pos - 1];
            pos--;
        }
        out_scores[pos] = score;
        out_idx[pos] = idx;
    }
}

NS_API void ns_rolm_route_fp32(
    const float* q,
    const float* keys,
    int n_chunks,
    int dim,
    int top_k,
    int* out_idx,
    float* out_scores
) {
    if (!q || !keys || !out_idx || !out_scores || n_chunks <= 0 || dim <= 0 || top_k <= 0) return;
    if (top_k > n_chunks) top_k = n_chunks;
    int filled = 0;

    for (int i = 0; i < n_chunks; ++i) {
        const float* krow = keys + (size_t)i * (size_t)dim;
        float dot = 0.0f;
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        int d = 0;
        for (; d + 64 <= dim; d += 64) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d),      _mm512_loadu_ps(krow + d),      acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d + 16), _mm512_loadu_ps(krow + d + 16), acc1);
            acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d + 32), _mm512_loadu_ps(krow + d + 32), acc2);
            acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d + 48), _mm512_loadu_ps(krow + d + 48), acc3);
        }
        for (; d + 16 <= dim; d += 16) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(krow + d), acc0);
        }
        acc0 = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        dot = _mm512_reduce_add_ps(acc0);
        for (; d < dim; ++d) dot += q[d] * krow[d];
#else
        for (int d = 0; d < dim; ++d) dot += q[d] * krow[d];
#endif
        rolm_insert_topk(i, dot, top_k, out_idx, out_scores, &filled);
    }
}

NS_API void ns_rolm_route_int8(
    const float* q_fp32,
    const int8_t* keys_i8,
    const float* key_scales,
    const int32_t* key_sums,
    int n_chunks,
    int dim,
    int top_k,
    int* out_idx,
    float* out_scores
) {
    if (!q_fp32 || !keys_i8 || !key_scales || !out_idx || !out_scores || n_chunks <= 0 || dim <= 0 || top_k <= 0) return;
    if (top_k > n_chunks) top_k = n_chunks;

    /* Quantize query once to uint8 (offset +128) for unsigned*signed vpdpbusd. */
    float mx = 0.0f;
    for (int d = 0; d < dim; ++d) {
        float a = q_fp32[d] < 0.0f ? -q_fp32[d] : q_fp32[d];
        if (a > mx) mx = a;
    }
    float q_scale = mx > 1e-12f ? (mx / 127.0f) : 1.0f;
    float inv_q = mx > 1e-12f ? (127.0f / mx) : 0.0f;

    uint8_t stack_qu[512];
    uint8_t* qu = (dim <= 512) ? stack_qu : (uint8_t*)malloc((size_t)dim);
    if (!qu) return;
    for (int d = 0; d < dim; ++d) {
        float v = q_fp32[d] * inv_q;
        int qi = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        qu[d] = (uint8_t)(qi + 128);
    }

    int filled = 0;
    for (int i = 0; i < n_chunks; ++i) {
        const int8_t* krow = keys_i8 + (size_t)i * (size_t)dim;
        int32_t acc = 0;
        int32_t ksum = 0;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i vacc = _mm512_setzero_si512();
        __m512i ones_u8 = _mm512_set1_epi8(1);
        __m512i vksum = _mm512_setzero_si512();
        int d = 0;
        for (; d + 64 <= dim; d += 64) {
            __m512i qv = _mm512_loadu_si512((const __m512i*)(qu + d));
            __m512i kv = _mm512_loadu_si512((const __m512i*)(krow + d));
            vacc = _mm512_dpbusd_epi32(vacc, qv, kv);
            if (!key_sums) {
                vksum = _mm512_dpbusd_epi32(vksum, ones_u8, kv);
            }
        }
        acc = _mm512_reduce_add_epi32(vacc);
        if (key_sums) {
            ksum = key_sums[i];
        } else {
            ksum = _mm512_reduce_add_epi32(vksum);
        }
        for (; d < dim; ++d) {
            acc += (int32_t)qu[d] * (int32_t)krow[d];
            if (!key_sums) ksum += (int32_t)krow[d];
        }
#else
        ksum = key_sums ? key_sums[i] : 0;
        for (int d = 0; d < dim; ++d) {
            acc += (int32_t)qu[d] * (int32_t)krow[d];
            if (!key_sums) ksum += (int32_t)krow[d];
        }
#endif
        float score = (float)(acc - 128 * ksum) * (q_scale * key_scales[i]);
        rolm_insert_topk(i, score, top_k, out_idx, out_scores, &filled);
    }

    if (qu != stack_qu) free(qu);
}
