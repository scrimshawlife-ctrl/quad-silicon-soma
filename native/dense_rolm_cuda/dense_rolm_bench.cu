/*
 * Quad-Silicon Soma — Standalone static A/B benchmark for dense_rolm_cuda (nvcc vs ftlc-cuda).
 * SPDX-License-Identifier: Apache-2.0
 */
#include "dense_rolm_cuda.cu"
#include "safetensors_bge.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <bge-small-en-v1.5.safetensors> [--iters N] [--dump-cls FILE]\n", argv[0]);
        return 2;
    }
    std::string st_path = argv[1];
    int iters = 60;
    std::string dump_cls;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--dump-cls" && i + 1 < argc) dump_cls = argv[++i];
    }

    auto t_load0 = std::chrono::steady_clock::now();
    drolm_st::BgeWeightsHost wh;
    if (!wh.load_from_safetensors(st_path)) {
        std::fprintf(stderr, "Failed to load safetensors: %s\n", st_path.c_str());
        return 1;
    }
    DenseRolmWeightsDesc desc{};
    wh.fill_desc(desc);
    void* eng = drolm_cuda_create(&desc);
    if (!eng) {
        std::fprintf(stderr, "drolm_cuda_create failed\n");
        return 1;
    }
    double ready_ms = ms_since(t_load0);

    // Deterministic 14-token padded test query: [CLS] what stopped the worker process and which backup took over ? [SEP]
    int32_t sample_ids[128] = {0};
    const int32_t tok14[14] = {101, 2054, 3030, 1996, 7309, 2832, 1998, 2029, 13448, 2165, 2058, 1029, 102, 0};
    for (int i = 0; i < 14; ++i) sample_ids[i] = tok14[i];

    float cls_q1[384] = {0};
    if (drolm_cuda_embed_q1(eng, sample_ids, cls_q1) != 0) return 1;
    if (!dump_cls.empty()) {
        std::FILE* fp = std::fopen(dump_cls.c_str(), "wb");
        if (fp) {
            std::fwrite(cls_q1, sizeof(float), 384, fp);
            std::fclose(fp);
        }
    }

    auto bench_bucket = [&](const char* name, int batch, auto fn) {
        std::vector<int32_t> ids((size_t)batch * 128, 0);
        std::vector<float> out((size_t)batch * 384, 0.0f);
        for (int b = 0; b < batch; ++b) {
            std::memcpy(ids.data() + (size_t)b * 128, sample_ids, 128 * sizeof(int32_t));
        }
        for (int w = 0; w < 10; ++w) fn(eng, ids.data(), out.data());
        std::vector<double> ts;
        ts.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            if (fn(eng, ids.data(), out.data()) != 0) return;
            ts.push_back(ms_since(t0));
        }
        std::sort(ts.begin(), ts.end());
        double p50 = ts[ts.size() / 2];
        double mn = ts.front();
        double p95 = ts[(size_t)(ts.size() * 0.95)];
        std::printf("    \"%s\": {\"batch\": %d, \"p50_ms\": %.3f, \"min_ms\": %.3f, \"p95_ms\": %.3f, \"ms_per_row_p50\": %.3f}%s\n",
                    name, batch, p50, mn, p95, p50 / (double)batch, batch == 64 ? "" : ",");
    };

    std::printf("{\n");
    std::printf("  \"device\": \"%s\",\n", drolm_cuda_device_name());
    std::printf("  \"ready_ms\": %.2f,\n", ready_ms);
    std::printf("  \"cls_head4\": [%.7f, %.7f, %.7f, %.7f],\n", cls_q1[0], cls_q1[1], cls_q1[2], cls_q1[3]);
    std::printf("  \"buckets\": {\n");
    bench_bucket("q1", 1, drolm_cuda_embed_q1);
    bench_bucket("b4", 4, drolm_cuda_embed_b4);
    bench_bucket("b8", 8, drolm_cuda_embed_b8);
    bench_bucket("b16", 16, drolm_cuda_embed_b16);
    bench_bucket("b64", 64, drolm_cuda_embed_b64);
    std::printf("  }\n}\n");

    drolm_cuda_destroy(eng);
    return 0;
}
