// 运行 make test-cuda-small，对照 Zig 标量反量化和双精度点积。
#include "dotq.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" int q35_launch_small_matvec(const unsigned char *, const unsigned char *, float *, int, int, int,
                                       int, cudaStream_t);

#ifdef Q35_TEST_PREFILL
extern "C" int q35_launch_mul_mat_vec_tile(const void *, const void *, float *, int, int, int, int, void *);
#endif

static void check(int code) {
    if (code) {
        std::fprintf(stderr, "CUDA error %d: %s\n", code, cudaGetErrorString((cudaError_t)code));
        std::exit(1);
    }
}

extern "C" double q35_ref_block(unsigned type, const unsigned char *weight, const unsigned char *activation);

static double compare(int type, int blocks, int rows, std::mt19937 &rng) {
    const auto info = q35_quant_info(type);
#ifdef Q35_TEST_PREFILL
    constexpr int max_tokens = 129;
    const int widths[] = {7, 32, 33, 128, 129};
#else
    constexpr int max_tokens = 4;
    const int widths[] = {1, 2, 3, 4};
#endif
    std::vector<unsigned char> weights(rows * blocks * info.block_bytes),
        acts(max_tokens * blocks * info.act_bytes);
    for (auto &v : weights)
        v = static_cast<unsigned char>(rng());
    for (int b = 0; b < rows * blocks; ++b) {
        auto w = weights.data() + b * info.block_bytes;
        int offset = type == Q35_TT_Q2_K ? 80 : type == Q35_TT_Q3_K ? 108 : type == Q35_TT_Q6_K ? 208 : 0;
        // 随机有限半精度缩放值，保留尾数，覆盖不同行和块之间的舍入差。
        uint16_t scale = 0x2800 + (rng() & 0x7ff);
        if (type == Q35_TT_IQ1_M) {
            for (int j = 0; j < 4; ++j)
                w[49 + 2 * j] = (w[49 + 2 * j] & 15) | (((scale >> (4 * j)) & 15) << 4);
        } else std::memcpy(w + offset, &scale, 2);
        if (type == Q35_TT_Q2_K || type == Q35_TT_Q4_K || type == Q35_TT_Q5_K) {
            scale = 0x2800 + (rng() & 0x7ff);
            std::memcpy(w + offset + 2, &scale, 2);
        }
    }
    for (int b = 0; b < blocks * max_tokens; ++b) {
        auto a = acts.data() + b * info.act_bytes;
        float scale = (1 + rng() % 251) / 31337.f;
        std::memcpy(a, &scale, 4);
        for (int g = 0; g < 16; ++g) {
            int16_t sum = 0;
            for (int j = 0; j < 16; ++j) {
                int val = static_cast<int>(rng() % 255) - 127;
                a[4 + 16 * g + j] = static_cast<unsigned char>(val);
                sum += val;
            }
            std::memcpy(a + 260 + 2 * g, &sum, 2);
        }
    }
    unsigned char *w, *a;
    float *dst;
    size_t bytes = rows * max_tokens * sizeof(float);
    check(cudaMalloc(&w, weights.size()));
    check(cudaMalloc(&a, acts.size()));
    check(cudaMalloc(&dst, bytes));
    check(cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(a, acts.data(), acts.size(), cudaMemcpyHostToDevice));
    std::vector<double> ref(rows * max_tokens, 0.0);
    std::vector<float> got(rows * max_tokens);
    for (int t = 0; t < max_tokens; ++t) {
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < blocks; ++b) {
                ref[t * rows + r] += q35_ref_block(type, weights.data() + (r * blocks + b) * info.block_bytes,
                                                   acts.data() + (t * blocks + b) * info.act_bytes);
            }
        }
    }
    double worst = 0;
    for (int k : widths) {
        check(cudaMemset(dst, 0xff, bytes));
#ifdef Q35_TEST_PREFILL
        check(q35_launch_mul_mat_vec_tile(w, a, dst, rows, blocks * 256, k, type, nullptr));
#else
        check(q35_launch_small_matvec(w, a, dst, rows, blocks * 256, k, type, nullptr));
#endif
        check(cudaMemcpy(got.data(), dst, k * rows * sizeof(float), cudaMemcpyDeviceToHost));
        double err = 0, energy = 0;
        for (int i = 0; i < k * rows; ++i) {
            double diff = static_cast<double>(got[i]) - ref[i];
            err += diff * diff;
            energy += static_cast<double>(ref[i]) * ref[i];
        }
        if (!std::isfinite(err) || !std::isfinite(energy) || energy <= 0)
            std::exit(1);
        worst = std::max(worst, err / energy);
    }
    check(cudaFree(w));
    check(cudaFree(a));
    check(cudaFree(dst));
    return worst;
}

int main() {
    check(q35_launch_init_tables(nullptr));
    std::mt19937 rng(1701);
    bool ok = true;
    const int types[] = {
#ifdef Q35_TEST_PREFILL
        Q35_TT_IQ1_M,
#endif
        Q35_TT_Q2_K, Q35_TT_Q3_K, Q35_TT_Q4_K, Q35_TT_Q5_K, Q35_TT_Q6_K, Q35_TT_IQ1_S, Q35_TT_IQ2_XXS,
          Q35_TT_IQ2_XS, Q35_TT_IQ2_S, Q35_TT_IQ3_XXS, Q35_TT_IQ3_S, Q35_TT_IQ4_XS};
    for (int type : types) {
        double worst = 0;
#ifdef Q35_TEST_PREFILL
        for (int rows : {127, 128})
            worst = std::max(worst, compare(type, 3, rows, rng));
#else
        for (int blocks : {1, 20, 68})
            worst = std::max(worst, compare(type, blocks, 127, rng));
#endif
        std::printf("type %2d  maximum NMSE %.3g\n", type, worst);
        ok = ok && worst < 1e-9;
    }
    return ok ? 0 : 1;
}
