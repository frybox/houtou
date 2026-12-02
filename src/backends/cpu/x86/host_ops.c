#include "kernels_f32.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

void q35_host_rms_norm(float *dst, const float *src, const float *weight, int n, float eps) {
    float inv = 1 / sqrtf(f32_dot_f32(n, src, src) / n + eps);
    for (int i = 0; i < n; i++)
        dst[i] = src[i] * inv * (weight ? weight[i] : 1);
}
void q35_host_softmax_mix(float *dst, const float *const *states, int count, const float *query, int n,
             float *score) {
    float peak = -INFINITY, sum = 0;
    for (int j = 0; j < count; j++) {
        score[j] = f32_dot_f32(n, states[j], query) / sqrtf(n);
        peak = fmaxf(peak, score[j]);
    }
    for (int j = 0; j < count; j++) {
        score[j] = expf(score[j] - peak);
        sum += score[j];
    }
    memset(dst, 0, n * sizeof(float));
    for (int j = 0; j < count; j++)
        for (int i = 0; i < n; i++)
            dst[i] += states[j][i] * (score[j] / sum);
}
void q35_host_tanh_gated_update(float *dst, const float *msg, const float *gain, const float *forget, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = (1 - tanhf(forget[i])) * dst[i] + tanhf(gain[i]) * msg[i];
}
// 静态卷积核最早一项在前，动态卷积核按 lag=0 起算，历史保存卷积前的输入。
void q35_host_residual_short_conv(float *x, float *history, const float *w, const float *dynamic, int n, int taps,
              int heads) {
    float scale = 1 / sqrtf((dynamic ? 2 : 1) * taps + 1);
    for (int i = 0; i < n; i++) {
        float raw = x[i], sum = raw;
        float *h = history + i * (taps - 1);
        for (int j = 0; j < taps; j++) {
            float v = j == taps - 1 ? raw : h[j];
            sum += v * w[i * taps + j];
            if (dynamic)
                sum += v * dynamic[(i / (n / heads)) * taps + (taps - 1 - j)];
        }
        memmove(h, h + 1, (taps - 2) * sizeof(float));
        h[taps - 2] = raw;
        x[i] = sum * scale;
    }
}
void q35_host_clip_head_norm(float *x, const float *weight, int n, int heads, float threshold, float tau) {
    for (int h = 0; h < heads; h++) {
        float *v = x + h * n;
        if (weight)
            for (int j = 0; j < n; j++)
                v[j] *= weight[h * n + j];
        float s = tau * threshold / fmaxf(threshold, sqrtf(f32_dot_f32(n, v, v)));
        for (int j = 0; j < n; j++)
            v[j] *= s;
    }
}
// 距离达到 extent 时偏置为零。分母包含可学习的 sink，其值向量为零。
void q35_host_gated_relative_attention(float *dst, const float *q, const float *keys, const float *values,
                const float *rel, const float *bias, const float *sink, const float *gate, int pos,
                int capacity, int heads, int kvheads, int d, int rd, int extent, float *scores) {
    int first = pos >= capacity ? pos - capacity + 1 : 0;
    for (int h = 0; h < heads; h++) {
        int kh = h / (heads / kvheads);
        float peak = sink[h];
        for (int t = first; t <= pos; t++) {
            int dist = pos - t;
            size_t off = ((size_t)(t % capacity) * kvheads + kh) * d;
            float s = f32_dot_f32(d, q + h * d, keys + off) / sqrtf(d);
            if (dist < extent)
                s += f32_dot_f32(rd, rel + h * rd, bias + dist * rd);
            scores[t - first] = s;
            peak = fmaxf(peak, s);
        }
        float sum = expf(sink[h] - peak);
        float *out = dst + h * d;
        memset(out, 0, d * sizeof(float));
        for (int t = first; t <= pos; t++) {
            float w = expf(scores[t - first] - peak);
            sum += w;
            const float *v = values + ((size_t)(t % capacity) * kvheads + kh) * d;
            for (int j = 0; j < d; j++)
                out[j] += w * v[j];
        }
        for (int j = 0; j < d; j++)
            out[j] /= sum * (1 + expf(-gate[h * d + j]));
    }
}
void q35_host_sigmoid_topk(float *score, const float *bias, int n, int k, int *ids, float *weights,
               float scale) {
    for (int i = 0; i < n; i++)
        score[i] = 1 / (1 + expf(-score[i]));
    float sum = 0;
    for (int j = 0; j < k; j++) {
        int best = 0;
        float peak = -INFINITY;
        for (int i = 0; i < n; i++) {
            float s = score[i] + (bias ? bias[i] : 0);
            if (s > peak) {
                best = i;
                peak = s;
            }
        }
        ids[j] = best;
        weights[j] = score[best];
        sum += weights[j];
        score[best] = -INFINITY;
    }
    for (int j = 0; j < k; j++)
        weights[j] *= scale / fmaxf(sum, 1e-20f);
}
void q35_host_situ(float *pair, int n, float scale, float beta, float lb) {
    for (int i = 0; i < n; i++) {
        float g = pair[i] * scale, u = pair[n + i] * scale;
        pair[i] = beta * tanhf(g / beta) / (1 + expf(-g)) * lb * tanhf(u / lb);
    }
}
void q35_host_axpy(float *dst, const float *src, int n, float scale) {
    for (int i = 0; i < n; i++)
        dst[i] += scale * src[i];
}
void q35_host_softcap(float *x, int n, float cap) {
    if (cap > 0)
        for (int i = 0; i < n; i++)
            x[i] = cap * tanhf(x[i] / cap);
}
