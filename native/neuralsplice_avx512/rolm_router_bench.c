/*
 * Pure-C microbenchmark for NeuralSplice ROLM Context-Expert Router
 * (ns_rolm_route_fp32 + ns_rolm_route_int8 AVX-512 VNNI vpdpbusd).
 * Portable C11 (Windows QueryPerformanceCounter / POSIX clock_gettime).
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 199309L
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern const char* ns_isa_info(void);
extern void ns_rolm_route_fp32(const float* q, const float* keys, int n_chunks, int dim, int top_k, int* out_idx, float* out_scores);
extern void ns_rolm_route_int8(const float* q_fp32, const int8_t* keys_i8, const float* key_scales, const int32_t* key_sums, int n_chunks, int dim, int top_k, int* out_idx, float* out_scores);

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

static uint64_t rng = 0x517CC1B727220A95ULL;
static float rand_gauss(void) {
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        s += (float)((rng >> 40) & 0xFFFFFFu) / (float)0x1000000u;
    }
    return (s - 3.0f) * 1.41421356f;
}

static int cmp_d(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static double recall_at_k(const int* ref, const int* got, int k) {
    int hit = 0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            if (got[j] == ref[i]) { hit++; break; }
        }
    }
    return (double)hit / (double)k;
}

int main(void) {
    const int dim = 128;
    const int top_k = 4;
    const int sizes[4] = {256, 512, 1024, 2048};
    const int warmup = 200;
    const int iters = 2000;

    printf("{\n  \"isa\": \"%s\",\n  \"dim\": %d,\n  \"top_k\": %d,\n  \"iters\": %d,\n  \"results\": [\n",
           ns_isa_info(), dim, top_k, iters);

    for (int si = 0; si < 4; ++si) {
        int n = sizes[si];
        float* q = (float*)malloc((size_t)dim * sizeof(float));
        float* keys = (float*)malloc((size_t)n * (size_t)dim * sizeof(float));
        int8_t* keys_i8 = (int8_t*)malloc((size_t)n * (size_t)dim);
        float* scales = (float*)malloc((size_t)n * sizeof(float));
        int32_t* ksums = (int32_t*)malloc((size_t)n * sizeof(int32_t));
        double* ts_fp32 = (double*)malloc((size_t)iters * sizeof(double));
        double* ts_i8 = (double*)malloc((size_t)iters * sizeof(double));
        int ref_idx[8], got_fp32[8], got_i8[8];
        float ref_sc[8], sc_fp32[8], sc_i8[8];

        float qn = 0.0f;
        for (int d = 0; d < dim; ++d) { q[d] = rand_gauss(); qn += q[d] * q[d]; }
        qn = sqrtf(qn) + 1e-12f;
        for (int d = 0; d < dim; ++d) q[d] /= qn;

        for (int i = 0; i < n; ++i) {
            float kn = 0.0f;
            float* row = keys + (size_t)i * dim;
            for (int d = 0; d < dim; ++d) { row[d] = rand_gauss(); kn += row[d] * row[d]; }
            kn = sqrtf(kn) + 1e-12f;
            float mx = 0.0f;
            for (int d = 0; d < dim; ++d) {
                row[d] /= kn;
                float a = fabsf(row[d]);
                if (a > mx) mx = a;
            }
            scales[i] = mx > 1e-12f ? (mx / 127.0f) : 1.0f;
            float inv = mx > 1e-12f ? (127.0f / mx) : 0.0f;
            int32_t sm = 0;
            for (int d = 0; d < dim; ++d) {
                float v = row[d] * inv;
                int qi = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                keys_i8[(size_t)i * dim + d] = (int8_t)qi;
                sm += qi;
            }
            ksums[i] = sm;
        }
        /* Plant 4 strong distinct matches so top-4 is unambiguous */
        int planted[4] = {n / 7, n / 3, (2 * n) / 3, n - 5};
        for (int p = 0; p < 4; ++p) {
            int idx = planted[p];
            float* row = keys + (size_t)idx * dim;
            float boost = 0.98f - 0.04f * (float)p;
            float mx = 0.0f;
            for (int d = 0; d < dim; ++d) {
                row[d] = boost * q[d] + (1.0f - boost) * row[d];
                float a = fabsf(row[d]);
                if (a > mx) mx = a;
            }
            scales[idx] = mx / 127.0f;
            int32_t sm = 0;
            for (int d = 0; d < dim; ++d) {
                int qi = (int)(row[d] / scales[idx] + (row[d] >= 0 ? 0.5f : -0.5f));
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                keys_i8[(size_t)idx * dim + d] = (int8_t)qi;
                sm += qi;
            }
            ksums[idx] = sm;
        }

        /* Exact double reference top-k */
        int filled = 0;
        for (int i = 0; i < n; ++i) {
            double dot = 0.0;
            for (int d = 0; d < dim; ++d) dot += (double)q[d] * (double)keys[(size_t)i * dim + d];
            float sd = (float)dot;
            if (filled < top_k) {
                int pos = filled++;
                while (pos > 0 && ref_sc[pos - 1] < sd) { ref_sc[pos] = ref_sc[pos - 1]; ref_idx[pos] = ref_idx[pos - 1]; pos--; }
                ref_sc[pos] = sd; ref_idx[pos] = i;
            } else if (sd > ref_sc[top_k - 1]) {
                int pos = top_k - 1;
                while (pos > 0 && ref_sc[pos - 1] < sd) { ref_sc[pos] = ref_sc[pos - 1]; ref_idx[pos] = ref_idx[pos - 1]; pos--; }
                ref_sc[pos] = sd; ref_idx[pos] = i;
            }
        }

        for (int w = 0; w < warmup; ++w) {
            ns_rolm_route_fp32(q, keys, n, dim, top_k, got_fp32, sc_fp32);
            ns_rolm_route_int8(q, keys_i8, scales, ksums, n, dim, top_k, got_i8, sc_i8);
        }
        double sum_f = 0.0, sum_i = 0.0;
        for (int it = 0; it < iters; ++it) {
            double t0 = now_us();
            ns_rolm_route_fp32(q, keys, n, dim, top_k, got_fp32, sc_fp32);
            double df = now_us() - t0;
            ts_fp32[it] = df; sum_f += df;

            double t1 = now_us();
            ns_rolm_route_int8(q, keys_i8, scales, ksums, n, dim, top_k, got_i8, sc_i8);
            double di = now_us() - t1;
            ts_i8[it] = di; sum_i += di;
        }
        qsort(ts_fp32, (size_t)iters, sizeof(double), cmp_d);
        qsort(ts_i8, (size_t)iters, sizeof(double), cmp_d);
        double rec_f = recall_at_k(ref_idx, got_fp32, top_k);
        double rec_i = recall_at_k(ref_idx, got_i8, top_k);
        printf("    {\"n_chunks\": %d, \"approx_ctx_tokens\": %d, \"fp32_p50_us\": %.2f, \"fp32_p95_us\": %.2f, \"fp32_recall\": %.4f, \"int8_vnni_p50_us\": %.2f, \"int8_vnni_p95_us\": %.2f, \"int8_recall\": %.4f}%s\n",
               n, n * 225, ts_fp32[iters / 2], ts_fp32[(iters * 95) / 100], rec_f,
               ts_i8[iters / 2], ts_i8[(iters * 95) / 100], rec_i, si < 3 ? "," : "");

        free(q); free(keys); free(keys_i8); free(scales); free(ksums); free(ts_fp32); free(ts_i8);
    }
    printf("  ]\n}\n");
    return 0;
}
