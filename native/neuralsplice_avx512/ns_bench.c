/*
 * Pure-C microbenchmark for NeuralSplice Tier-2 AVX-512 (FP32 / BF16 / INT8 VNNI).
 * Zero Python ctypes overhead. Portable C11 (Windows QueryPerformanceCounter / POSIX clock_gettime).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const char* ns_isa_info(void);
extern int ns_capabilities(void);
extern int ns_init(int num_threads);
extern void ns_shutdown(void);
extern void ns_pack_b_fp32(const float* B_rowmajor, float* B_packed, int K, int N);
extern void ns_pack_b_bf16(const float* B_rowmajor, uint16_t* B_bf16_packed, int K, int N);
extern size_t ns_packed_b_int8_bytes(int K, int N);
extern void ns_pack_b_int8(const float* B_rowmajor, int K, int N, void* B_packed_out);
extern void ns_gemm_relu_fp32(const float* A, const float* B_packed, float* C, int M, int N, int K);
extern void ns_gemm_relu_bf16(const float* A_fp32, const uint16_t* B_bf16_packed, float* C_fp32, int M, int N, int K);
extern void ns_gemm_relu_int8_packed(const float* A_fp32, const void* B_int8_packed, float* C_fp32, int M, int N, int K, int threads);

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_us(void) {
    static LARGE_INTEGER freq;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e6 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
#endif

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static float rand_norm_approx(void) {
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        s += (float)((rng_state >> 40) & 0xFFFFFFu) / (float)0x1000000u;
    }
    return (s - 3.0f) * 1.41421356f;
}

static int cmp_d(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static void accuracy(const float* out, const float* ref, int count, float* max_err, double* cos_sim) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (int i = 0; i < count; ++i) {
        float d = fabsf(out[i] - ref[i]);
        if (d > mx) mx = d;
        dot += (double)out[i] * (double)ref[i];
        na += (double)out[i] * (double)out[i];
        nb += (double)ref[i] * (double)ref[i];
    }
    *max_err = mx;
    *cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
}

int main(void) {
    const int M = 64, K = 1024, N = 1024;
    const int warmup = 100, iters = 500;
    const int threads = 16;
    const int n_panels = (N + 31) / 32;
    const int K_pairs = (K + 1) / 2;

    float* A = (float*)malloc((size_t)M * K * sizeof(float));
    float* B = (float*)malloc((size_t)K * N * sizeof(float));
    float* Ref = (float*)malloc((size_t)M * N * sizeof(float));
    float* C = (float*)malloc((size_t)M * N * sizeof(float));
    float* Bp_fp32 = (float*)malloc((size_t)n_panels * K * 32 * sizeof(float));
    uint16_t* Bp_bf16 = (uint16_t*)malloc((size_t)n_panels * K_pairs * 64 * sizeof(uint16_t));
    size_t i8_bytes = ns_packed_b_int8_bytes(K, N);
    void* Bp_int8 = malloc(i8_bytes);
    double* ts = (double*)malloc((size_t)iters * sizeof(double));

    float scale = 1.0f / sqrtf((float)K);
    for (int i = 0; i < M * K; ++i) A[i] = rand_norm_approx();
    for (int i = 0; i < K * N; ++i) B[i] = rand_norm_approx() * scale;

    /* Exact reference in double */
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double)A[(size_t)i * K + k] * (double)B[(size_t)k * N + j];
            Ref[(size_t)i * N + j] = acc > 0.0 ? (float)acc : 0.0f;
        }
    }

    ns_pack_b_fp32(B, Bp_fp32, K, N);
    ns_pack_b_bf16(B, Bp_bf16, K, N);
    ns_pack_b_int8(B, K, N, Bp_int8);
    ns_init(threads);

    printf("{\n  \"isa\": \"%s\",\n  \"capabilities\": %d,\n  \"shape\": [%d, %d, %d],\n  \"threads\": %d,\n  \"iters\": %d,\n",
           ns_isa_info(), ns_capabilities(), M, K, N, threads, iters);
    printf("  \"apple_ane_p50_us\": 326.5,\n  \"apple_openblas_4t_p50_us\": 859.24,\n  \"results\": [\n");

    const char* names[3] = {"fp32", "bf16", "int8_vnni"};
    for (int m = 0; m < 3; ++m) {
        for (int w = 0; w < warmup; ++w) {
            if (m == 0) ns_gemm_relu_fp32(A, Bp_fp32, C, M, N, K);
            else if (m == 1) ns_gemm_relu_bf16(A, Bp_bf16, C, M, N, K);
            else ns_gemm_relu_int8_packed(A, Bp_int8, C, M, N, K, threads);
        }
        double sum = 0.0;
        for (int it = 0; it < iters; ++it) {
            double t0 = now_us();
            if (m == 0) ns_gemm_relu_fp32(A, Bp_fp32, C, M, N, K);
            else if (m == 1) ns_gemm_relu_bf16(A, Bp_bf16, C, M, N, K);
            else ns_gemm_relu_int8_packed(A, Bp_int8, C, M, N, K, threads);
            double dt = now_us() - t0;
            ts[it] = dt;
            sum += dt;
        }
        qsort(ts, (size_t)iters, sizeof(double), cmp_d);
        float mx_err = 0.0f;
        double cos_s = 0.0;
        accuracy(C, Ref, M * N, &mx_err, &cos_s);
        double p50 = ts[iters / 2];
        double p95 = ts[(iters * 95) / 100];
        printf("    {\"mode\": \"%s\", \"p50_us\": %.2f, \"p95_us\": %.2f, \"mean_us\": %.2f, \"max_abs_err\": %.6f, \"cosine_sim\": %.6f, \"vs_apple_ane\": %.2f}%s\n",
               names[m], p50, p95, sum / iters, mx_err, cos_s, 326.5 / p50, m < 2 ? "," : "");
    }
    printf("  ]\n}\n");
    ns_shutdown();
    free(A); free(B); free(Ref); free(C); free(Bp_fp32); free(Bp_bf16); free(Bp_int8); free(ts);
    return 0;
}
