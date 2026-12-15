// 逐行对照独立的单 token 执行结果，检查短批次验证的数值与状态。
#include "api.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(int rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(static_cast<cudaError_t>(rc)));
        std::exit(1);
    }
}

struct DeviceFloats {
    float *p;
    explicit DeviceFloats(size_t n) { check(cudaMalloc(&p, n * sizeof(float))); }
    ~DeviceFloats() { cudaFree(p); }
    DeviceFloats(const DeviceFloats &) = delete;
};

static void fill(float *dst, size_t n, std::mt19937 &rng) {
    std::vector<float> host(n);
    for (auto &x : host) x = float(int(rng() % 201) - 100) / 1024.f;
    check(cudaMemcpy(dst, host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
}

static void compare(const char *label, const float *a, const float *b, size_t n) {
    std::vector<float> x(n), y(n);
    check(cudaMemcpy(x.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(x.data(), y.data(), n * sizeof(float)) != 0) {
        std::fprintf(stderr, "%s differs from one-token execution\n", label);
        std::exit(1);
    }
}

static void compareRelative(const char *label, const float *a, const float *b, size_t n) {
    std::vector<float> x(n), y(n);
    check(cudaMemcpy(x.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
    double error = 0, energy = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(x[i]) - y[i];
        error += d * d;
        energy += double(y[i]) * y[i];
    }
    if (!std::isfinite(error) || !std::isfinite(energy) || error > 1e-9 * energy) {
        std::fprintf(stderr, "%s: NMSE %g\n", label, error / energy);
        std::exit(1);
    }
}

static void prefillState(int rows, std::mt19937 &rng) {
    constexpr int h = 6, nk = 2, kd = 128, vd = 128, stride = h * vd, size = h * kd * vd;
    DeviceFloats state(size), ref(size), k(rows * nk * kd), q(rows * nk * kd);
    DeviceFloats v(rows * stride), gamma(rows * h), beta(rows * h);
    DeviceFloats km(rows * stride), delta(rows * stride), out(rows * stride);
    DeviceFloats refKm(rows * stride), refDelta(rows * stride), refOut(rows * stride);
    fill(state.p, size, rng);
    check(cudaMemcpy(ref.p, state.p, size * sizeof(float), cudaMemcpyDeviceToDevice));
    fill(k.p, rows * nk * kd, rng);
    fill(q.p, rows * nk * kd, rng);
    fill(v.p, rows * stride, rng);
    std::vector<float> gates(rows * h);
    for (auto &x : gates) x = 0.90f + (rng() % 100) * 0.001f;
    check(cudaMemcpy(gamma.p, gates.data(), gates.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (auto &x : gates) x = 0.10f + (rng() % 100) * 0.001f;
    check(cudaMemcpy(beta.p, gates.data(), gates.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(wk_launch_gdn_step_wy(state.p, kd * vd, k.p, nk * kd, v.p, stride, q.p, nk * kd,
        km.p, stride, delta.p, stride, out.p, stride, gamma.p, h, beta.p, h, h, nk, kd, vd, rows, nullptr));
    check(wk_launch_gdn_step_rows_chunk(ref.p, kd * vd, k.p, nk * kd, v.p, stride, q.p, nk * kd,
        refKm.p, stride, refDelta.p, stride, refOut.p, stride, gamma.p, h, beta.p, h, h, nk, kd, vd, rows, nullptr));
    compareRelative("prefill state", state.p, ref.p, size);
    compareRelative("prefill memory", km.p, refKm.p, rows * stride);
    compareRelative("prefill delta", delta.p, refDelta.p, rows * stride);
    compareRelative("prefill output", out.p, refOut.p, rows * stride);
}

static void draftConfidence(std::mt19937 &rng) {
    constexpr int max_vocab = 248320, max_words = 1028;
    DeviceFloats logits(max_vocab);
    int *reference, *buffer;
    check(cudaMalloc(&reference, 3 * sizeof(int)));
    check(cudaMalloc(&buffer, (max_words + 1) * sizeof(int)));
    for (int vocab : {1, 2048, 2049, 8193, max_vocab}) {
        for (bool ties : {false, true}) {
            std::vector<float> host(vocab);
            for (float &x : host) x = float(int(rng() % 2001) - 1000) / 16.f;
            if (ties) host.front() = host.back() = 75.f;
            check(cudaMemcpy(logits.p, host.data(), vocab * sizeof(float), cudaMemcpyHostToDevice));
            check(wk_launch_argmax_conf(logits.p, vocab, reference, nullptr));
            int expected[3];
            check(cudaMemcpy(expected, reference, sizeof(expected), cudaMemcpyDeviceToHost));
            for (int words : {3, 8, 35, max_words}) {
                int guard = 0x13579, actual[3], tail;
                check(cudaMemcpy(buffer + words, &guard, sizeof(int), cudaMemcpyHostToDevice));
                check(wk_launch_argmax_conf_buffered(logits.p, vocab, buffer, words, nullptr));
                check(cudaMemcpy(actual, buffer, sizeof(actual), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(&tail, buffer + words, sizeof(int), cudaMemcpyDeviceToHost));
                if (tail != guard || std::memcmp(actual, expected, sizeof(actual))) {
                    std::fprintf(stderr, "draft confidence mismatch: vocab=%d words=%d\n", vocab, words);
                    std::exit(1);
                }
            }
        }
    }
    check(cudaFree(reference));
    check(cudaFree(buffer));
}

static void recurrent(int rows, std::mt19937 &rng) {
    constexpr int h = 6, nk = 2, dim = 128, state_stride = dim * dim;
    constexpr int k_stride = nk * dim + 16, v_stride = h * dim + 32;
    constexpr int size = h * state_stride;
    DeviceFloats state(size), single(size), snap(rows * size), q(rows * k_stride), k(rows * k_stride);
    DeviceFloats v(rows * v_stride), gamma(rows * h), beta(rows * h);
    DeviceFloats out(rows * v_stride), km(rows * v_stride), delta(rows * v_stride);
    DeviceFloats ref_out(v_stride), ref_km(v_stride), ref_delta(v_stride);
    fill(state.p, size, rng);
    check(cudaMemcpy(single.p, state.p, size * sizeof(float), cudaMemcpyDeviceToDevice));
    fill(k.p, rows * k_stride, rng);
    fill(q.p, rows * k_stride, rng);
    fill(v.p, rows * v_stride, rng);
    fill(gamma.p, rows * h, rng);
    fill(beta.p, rows * h, rng);
    check(wk_launch_gdn_step_rows_snap(state.p, state_stride, k.p, k_stride, v.p, v_stride,
        q.p, k_stride, km.p, v_stride, delta.p, v_stride, out.p, v_stride, gamma.p, h,
        beta.p, h, snap.p, rows, h, nk, dim, dim, rows, nullptr));
    // 单 token launcher 现在走列并行、状态常驻寄存器的内核；与 batch 内核的
    // 第 0 行（快照槽 0）逐位比较。
    {
        DeviceFloats state1(size), km1(v_stride), delta1(v_stride), out1(v_stride);
        check(cudaMemcpy(state1.p, single.p, size * sizeof(float), cudaMemcpyDeviceToDevice));
        check(wk_launch_gdn_step_rows(state1.p, state_stride, k.p, k_stride,
            v.p, v_stride, q.p, k_stride, km1.p, delta1.p, out1.p,
            gamma.p, beta.p, h, nk, dim, dim, nullptr));
        compare("GDN single-row state", state1.p, snap.p, size);
        compare("GDN single-row km", km1.p, km.p, h * dim);
        compare("GDN single-row delta", delta1.p, delta.p, h * dim);
        compare("GDN single-row out", out1.p, out.p, h * dim);
    }
    for (int i = 0; i < rows; ++i) {
        check(wk_launch_gdn_step_rows_chunk(single.p, state_stride, k.p + i * k_stride, k_stride,
            v.p + i * v_stride, v_stride, q.p + i * k_stride, k_stride, ref_km.p, v_stride,
            ref_delta.p, v_stride, ref_out.p, v_stride, gamma.p + i * h, h, beta.p + i * h, h,
            h, nk, dim, dim, 1, nullptr));
        compare("GDN snapshot", snap.p + i * size, single.p, size);
        compare("GDN output", out.p + i * v_stride, ref_out.p, h * dim);
        compare("GDN km", km.p + i * v_stride, ref_km.p, h * dim);
        compare("GDN delta", delta.p + i * v_stride, ref_delta.p, h * dim);
    }
    compare("GDN final state", state.p, single.p, size);
}

static void attention(int kind, int rows, int pos, std::mt19937 &rng) {
    constexpr int heads = 4, gqa = 2, hd = 128, width = heads * hd;
    constexpr int kv_dim = width / gqa, splits = 16, max_seq = 8192;
    int blocks = (pos + rows) * kv_dim / 32;
    int stride = kind < 0 ? 128 : kind == 0 ? 64 : kind == 1 ? 34 : 18;
    DeviceFloats key((blocks * stride + 3) / 4), value((blocks * stride + 3) / 4);
    for (float *dst : {key.p, value.p}) {
        if (kind < 0) { fill(dst, blocks * 32, rng); continue; }
        std::vector<unsigned char> bytes(blocks * stride);
        for (auto &b : bytes) b = rng() % 256;
        for (int b = 0; b < blocks; ++b) {
            int count = kind == 0 ? 32 : 1;
            for (int j = 0; j < count; ++j) {
                uint16_t half = uint16_t(0x2400 + rng() % 512 + (rng() % 2 ? 0x8000 : 0));
                std::memcpy(bytes.data() + b * stride + j * 2, &half, 2);
            }
        }
        check(cudaMemcpy(dst, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }
    DeviceFloats q(rows * width), gate(rows * width), out(rows * width), ref(width);
    DeviceFloats prob(rows * heads * max_seq), part(rows * splits * width);
    fill(q.p, rows * width, rng);
    fill(gate.p, rows * width, rng);
    int *slot;
    check(cudaMalloc(&slot, sizeof(int)));
    check(cudaMemcpy(slot, &pos, sizeof(int), cudaMemcpyHostToDevice));
    if (rows >= 32) {
        check(wk_launch_attn_chunk(q.p, gate.p, key.p, value.p, out.p,
            pos, rows, heads, gqa, hd, kv_dim, 0.08838835f, kind, nullptr));
        for (int i = 0; i < rows; ++i) {
            check(wk_launch_attn_chunk(q.p + i * width, gate.p + i * width, key.p, value.p,
                ref.p, pos + i, 1, heads, gqa, hd, kv_dim, 0.08838835f, kind, nullptr));
            compareRelative("prefill attention", out.p + i * width, ref.p, width);
        }
        check(cudaFree(slot));
        return;
    }
    check(wk_launch_attn_rows_split_dyn(q.p, gate.p, key.p, value.p, prob.p, out.p, part.p,
        slot, heads, gqa, hd, kv_dim, 0.08838835f, splits, kind, rows, nullptr));
    for (int i = 0; i < rows; ++i) {
        int at = pos + i;
        check(cudaMemcpy(slot, &at, sizeof(int), cudaMemcpyHostToDevice));
        check(wk_launch_attn_decode_split_dyn(q.p + i * width, gate.p + i * width, key.p, value.p,
            prob.p, ref.p, part.p, slot, heads, gqa, hd, kv_dim, 0.08838835f, splits, kind, nullptr));
        compare("attention output", out.p + i * width, ref.p, width);
    }
    check(cudaFree(slot));
}

// hd=256 / gqa=6 的 prefill GQA 融合内核：与逐 token decode 路径对照。
static void attentionGqaHd256(std::mt19937 &rng) {
    constexpr int heads = 24, gqa = 6, hd = 256, kv_dim = 4 * 256;
    constexpr int rows = 33, pos = 17, width = heads * hd;
    int blocks = (pos + rows) * kv_dim / 32;
    DeviceFloats key((blocks * 64 + 3) / 4), value((blocks * 64 + 3) / 4);
    for (float *dst : {key.p, value.p}) {
        std::vector<unsigned char> bytes(blocks * 64);
        for (auto &b : bytes) b = rng() % 256;
        for (int b = 0; b < blocks; ++b) {
            for (int j = 0; j < 32; ++j) {
                uint16_t half = uint16_t(0x2400 + (rng() % 512) + (rng() % 2 ? 0x8000 : 0));
                std::memcpy(bytes.data() + b * 64 + j * 2, &half, 2);
            }
        }
        check(cudaMemcpy(dst, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }
    DeviceFloats q(rows * width), gate(rows * width), out(rows * width), ref(width);
    DeviceFloats att(pos + rows + 2);
    fill(q.p, rows * width, rng);
    fill(gate.p, rows * width, rng);
    check(wk_launch_attn_chunk(q.p, gate.p, key.p, value.p, out.p, pos, rows, heads, gqa,
        hd, kv_dim, 0.08838835f, 0, nullptr));
    for (int i = 0; i < rows; ++i) {
        check(wk_launch_attn_decode(q.p + i * width, gate.p + i * width, key.p, value.p,
            att.p, ref.p, pos + i, heads, gqa, hd, kv_dim, 0.08838835f, 0, nullptr));
        compareRelative("prefill GQA hd256", out.p + i * width, ref.p, width);
    }
}

// conv 行批处理：与逐 token 的 decode conv（含 silu）逐位对照。
static void convRows(std::mt19937 &rng) {
    constexpr int n = 1024, stride = 1024 + 37;
    std::vector<float> hy, hc(3 * n), hw(4 * n);
    for (int tokens : {1, 2, 7, 8, 9, 17, 33}) {
        hy.assign(size_t(tokens) * stride, 0.f);
        for (auto &x : hy) x = float(int(rng() % 201) - 100) / 128.f;
        for (auto &x : hc) x = float(int(rng() % 201) - 100) / 128.f;
        for (auto &x : hw) x = float(int(rng() % 201) - 100) / 128.f;
        DeviceFloats y(hy.size()), ref(hy.size()), conv(3 * n), cref(3 * n), w(4 * n);
        check(cudaMemcpy(y.p, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(ref.p, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(conv.p, hc.data(), hc.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(cref.p, hc.data(), hc.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(w.p, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(wk_launch_conv_step_rows(conv.p, y.p, w.p, n, tokens, stride, nullptr));
        for (int t = 0; t < tokens; ++t) {
            check(wk_launch_conv_step(cref.p, ref.p + size_t(t) * stride, w.p, n, nullptr));
        }
        compare("conv rows y", y.p, ref.p, hy.size());
        compare("conv rows history", conv.p, cref.p, hc.size());
    }
}

int main() {
    std::mt19937 rng(18739);
    draftConfidence(rng);
    convRows(rng);
    for (int rows : {31, 32, 517}) prefillState(rows, rng);
    for (int kind : {-1, 0, 1, 2}) attention(kind, 33, 17, rng);
    attentionGqaHd256(rng);
    for (int rows = 1; rows <= 4; ++rows) {
        recurrent(rows, rng);
        for (int kind : {-1, 0, 1, 2})
            for (int pos : {0, 17, 517}) attention(kind, rows, pos, rng);
    }
    std::puts("Draft confidence, GDN state, snapshots, intermediates and attention rows match reference execution");
}
