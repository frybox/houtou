#include "kernels_f32.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void wk_host_rms_norm(float *dst, const float *src, const float *weight, int n, float eps) {
    float inv = 1 / sqrtf(f32_dot_f32(n, src, src) / n + eps);
    for (int i = 0; i < n; i++)
        dst[i] = src[i] * inv * (weight ? weight[i] : 1);
}
void wk_host_softmax_mix(float *dst, const float *const *states, int count, const float *query, int n,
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
// 将输入缩小四倍后用 tanh 的 [7/6] Padé 近似，再按二倍角公式还原。
// |x| >= 10 时 tanh 已舍入到 ±1，限幅也防止大数在多项式中溢出。
static inline float gate_tanh(float x) {
    x = (x > 10 ? 10 : x < -10 ? -10 : x) * 0.25f;
    float z = x * x;
    float p = x * (135135 + z * (17325 + z * (378 + z)));
    float q = 135135 + z * (62370 + z * (3150 + 28 * z));
    float t = p / q;
    t = (2 * t) / (1 + t * t);
    return (2 * t) / (1 + t * t);
}
void wk_host_tanh_gated_update(float *dst, const float *msg, const float *gain, const float *forget, int n) {
    for (int i = 0; i < n; i++)
        dst[i] = (1 - gate_tanh(forget[i])) * dst[i] + gate_tanh(gain[i]) * msg[i];
}
// 静态卷积核最早一项在前，动态卷积核按 lag=0 起算，历史保存卷积前的输入。
static inline __attribute__((always_inline)) void residual_short_conv(float *x, float *history, const float *w, const float *dynamic, int n, int taps,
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
void wk_host_residual_short_conv(float *x, float *history, const float *w, const float *dynamic,
                                  int n, int taps, int heads) {
    if (taps == 4) {
        // 每个头共用动态系数，固定四个 tap 使编译器展开历史移位。
        int width = n / heads;
        for (int h = 0; h < heads; ++h) {
            int at = h * width;
            residual_short_conv(x + at, history + 3 * at, w + 4 * at,
                                dynamic ? dynamic + 4 * h : NULL, width, 4, 1);
        }
    } else {
        residual_short_conv(x, history, w, dynamic, n, taps, heads);
    }
}
void wk_host_clip_head_norm(float *x, const float *weight, int n, int heads, float threshold, float tau) {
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
void wk_host_gated_relative_attention(float *dst, const float *q, const float *keys, const float *values,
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
void wk_host_sigmoid_topk(float *score, const float *bias, int n, int k, int *ids, float *weights,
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
void wk_host_situ(const float *pair, float *out, int n, float scale, float beta, float lb) {
    for (int i = 0; i < n; i++) {
        float g = pair[i] * scale, u = pair[n + i] * scale;
        out[i] = beta * tanhf(g / beta) / (1 + expf(-g)) * lb * tanhf(u / lb);
    }
}
void wk_host_axpy(float *dst, const float *src, int n, float scale) {
    for (int i = 0; i < n; i++)
        dst[i] += scale * src[i];
}
void wk_host_softcap(float *x, int n, float cap) {
    if (cap > 0)
        for (int i = 0; i < n; i++)
            x[i] = cap * tanhf(x[i] / cap);
}

// 每个头的两个半区依次配对，对应 ggml 的 NEOX 旋转。
void wk_host_rope_neox(float *x, int heads, int dim, int pos, float base) {
    for (int i = 0; i < dim / 2; ++i) {
        float angle = pos * powf(base, -2.0f * i / dim);
        float c = cosf(angle), s = sinf(angle);
        for (int h = 0; h < heads; ++h) {
            float *v = x + h * dim + i;
            float a = v[0], b = v[dim / 2];
            v[0] = a * c - b * s;
            v[dim / 2] = a * s + b * c;
        }
    }
}

// 已提交上下文与临时双向块共用 softmax 分母，临时行只对本次预测可见。
void wk_host_block_attention(float *out, const float *q, const float *ck, const float *cv,
                              int past, const float *bk, const float *bv, int block, int heads,
                              int kv, int dim, float *scores) {
    int stride = kv * dim;
    for (int h = 0; h < heads; ++h) {
        int off = (h / (heads / kv)) * dim;
        float peak = -INFINITY, sum = 0;
        for (int t = 0; t < past + block; ++t) {
            const float *k = t < past ? ck + t * stride : bk + (t - past) * stride;
            scores[t] = f32_dot_f32(dim, q + h * dim, k + off) / sqrtf(dim);
            peak = fmaxf(peak, scores[t]);
        }
        for (int t = 0; t < past + block; ++t)
            sum += (scores[t] = expf(scores[t] - peak));
        float *row = out + h * dim;
        memset(row, 0, dim * sizeof(float));
        for (int t = 0; t < past + block; ++t) {
            const float *v = t < past ? cv + t * stride : bv + (t - past) * stride;
            wk_host_axpy(row, v + off, dim, scores[t] / sum);
        }
    }
}
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
extern int cpu_has_avx2(void);
extern int cpu_has_fma(void);
__attribute__((target("avx2,fma")))
static inline __m256 host_exp_ps(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-87.0f), x);
    x = _mm256_min_ps(_mm256_set1_ps(88.0f), x);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i bits = _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23);
    bits = _mm256_add_epi32(bits, _mm256_set1_epi32(127 << 23));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(bits));
}
__attribute__((target("avx2,fma")))
static void host_swiglu_avx2(float *gate, const float *up, int n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 e = host_exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), g));
        const __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(s, u));
    }
    for (; i < n; ++i) gate[i] = gate[i] / (1 + expf(-gate[i])) * up[i];
}
#endif
void wk_host_swiglu(float *gate, const float *up, int n) {
#if defined(__x86_64__) || defined(__i386__)
    static int vec = -1;
    if (vec < 0) vec = cpu_has_avx2() && cpu_has_fma();
    if (vec && n >= 8) {
        host_swiglu_avx2(gate, up, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i)
        gate[i] = gate[i] / (1 + expf(-gate[i])) * up[i];
}
void wk_host_gated_state(float *state, float *joint, const float *bias, int n) {
    for (int i = 0; i < n; ++i) {
        float g = 1 / (1 + expf(-(joint[i] + bias[i]))), c = tanhf(joint[n + i] + bias[n + i]);
        state[i] = c + g * (state[i] - c);
        joint[2 * n + i] = tanhf(joint[2 * n + i] + bias[2 * n + i]);
    }
}

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void wk_host_silu_div(float *x, int n, float divisor) {
    for (int i = 0; i < n; ++i) {
        float v = x[i] / divisor;
        x[i] = v * sigmoid(v);
    }
}
void wk_host_sigmoid_weighted_mean(float *y, const float *x, const float *gate, int n, int streams) {
    memset(y, 0, n * sizeof(float));
    for (int s = 0; s < streams; ++s)
        for (int i = 0; i < n; ++i) y[i] += x[s*n+i] * sigmoid(gate[s*n+i]) / streams;
}
void wk_host_decode_e4m3fn(float *y, const uint8_t *x, int n, float scale) {
    for (int i = 0; i < n; ++i) {
        int v = x[i] & 127, e = v >> 3, m = v & 7;
        float a = v == 127 ? NAN : ldexpf(e ? 8+m : m, e ? e-10 : -9);
        y[i] = (x[i] & 128 ? -a : a) * scale;
    }
}
// 历史按时间作环形缓存，最后一个抽头读取当前位置。
static float conv(float *history, const float *w, float cur, int pos, int taps, int dil, int ch, int width) {
    int span = (taps-1)*dil;
    float acc = cur * w[taps-1];
    for (int j = 0; j < taps-1; ++j)
        acc += w[j] * history[((pos+j*dil)%span)*(size_t)width+ch];
    if (span) history[(pos%span)*(size_t)width+ch] = cur;
    return acc * sigmoid(acc);
}
void wk_host_conv_silu(float *out, const float *x, float *history, const float *w,
                        int n, int width, int offset, int pos, int taps, int dilation) {
    for (int i = 0; i < n; ++i)
        out[i] = conv(history, w + (size_t)i * taps, x[i], pos, taps, dilation, offset + i, width);
}
void wk_host_scale_copy(float *dst, const float *src, int n, float scale) {
    for (int i = 0; i < n; ++i) dst[i] = src[i] * scale;
}
void wk_host_delta_step(float *y, float *s, const float *q, const float *k, const float *v,
                         int dim, float gamma, float beta) {
    for (int j = 0; j < dim; ++j) {
        float *col = s + (size_t)j * dim;
        const float delta = beta * (v[j] - gamma * f32_dot_f32(dim, col, k));
        for (int i = 0; i < dim; ++i) col[i] = gamma * col[i] + delta * k[i];
        y[j] = f32_dot_f32(dim, col, q) / sqrtf(dim);
    }
}
void wk_host_mul_sigmoid(float *y, const float *gate, int n) {
    for (int i = 0; i < n; ++i) y[i] *= sigmoid(gate[i]);
}

void wk_host_topk_softmax(float *scores, int n, int *ids, float *weights, int k) {
    float sum = 0, peak = 0;
    for (int j = 0; j < k; ++j) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (scores[i] > scores[best]) best = i;
        ids[j] = best;
        if (j == 0) peak = scores[best];
        weights[j] = expf(scores[best] - peak);
        sum += weights[j];
        scores[best] = -INFINITY;
    }
    for (int j = 0; j < k; ++j) weights[j] /= sum;
}

void wk_host_relu_dot_scores(float *scores, const float *q, const float *pooled, int pools, int heads, int dim) {
    for (int p = 0; p < pools; ++p) {
        float sum = 0;
        for (int h = 0; h < heads; ++h)
            sum += fmaxf(0, f32_dot_f32(dim, q + h * dim, pooled + p * dim));
        scores[p] = sum / sqrtf(dim);
    }
}

// LoRA 低秩旁路：out[t] += scale * (x[t] A) B。
// 规范布局：a 为 [rank][in_dim] 行主序，b 为 [out_dim][rank] 行主序；
// x/out 的跨距由调用方给出，以支持批量 token 的连续行布局。h 是长度为
// rank 的临时缓冲。顺序累加以保持与 Zig 标量参照的一致性。
void wk_host_lora_apply_f32(float *out, const float *x, const float *a, const float *b,
                            int tokens, int in_dim, int out_dim, int rank, float scale,
                            int x_stride, int out_stride, float *h) {
    if (tokens <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0 || x_stride < in_dim || out_stride < out_dim)
        return;
    for (int t = 0; t < tokens; ++t) {
        const float *xt = x + (size_t)t * (size_t)x_stride;
        for (int r = 0; r < rank; ++r) {
            const float *ar = a + (size_t)r * (size_t)in_dim;
            float sum = 0.0f;
            for (int i = 0; i < in_dim; ++i) sum += xt[i] * ar[i];
            h[r] = sum;
        }
        float *ot = out + (size_t)t * (size_t)out_stride;
        for (int o = 0; o < out_dim; ++o) {
            const float *bo = b + (size_t)o * (size_t)rank;
            float acc = 0.0f;
            for (int r = 0; r < rank; ++r) acc += h[r] * bo[r];
            ot[o] += scale * acc;
        }
    }
}

// LoRA 反向（一个 batch 的标量累加参考实现）：
//   y = scale * (x A) B，A 为 [rank][in_dim]，B 为 [out_dim][rank]。
// 输入：x [tokens][x_stride]，dy [tokens][dy_stride]（上游梯度）。
// 输出：dx [tokens][dx_stride] 累加 LoRA 分支对输入的梯度；
//       dA [rank][in_dim] 与 dB [out_dim][rank] 累加参数梯度。
// scratch 至少 2*rank 个 float。
void wk_host_lora_backward_f32(float *dx, float *dA, float *dB,
                               const float *x, const float *dy,
                               const float *a, const float *b,
                               int tokens, int in_dim, int out_dim, int rank, float scale,
                               int x_stride, int dy_stride, int dx_stride, float *scratch) {
    if (tokens <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0) return;
    if (x_stride < in_dim || dy_stride < out_dim || dx_stride < in_dim) return;
    float *h = scratch;
    float *dh = scratch + rank;
    for (int t = 0; t < tokens; ++t) {
        const float *xt = x + (size_t)t * (size_t)x_stride;
        const float *dyt = dy + (size_t)t * (size_t)dy_stride;
        for (int r = 0; r < rank; ++r) {
            const float *ar = a + (size_t)r * (size_t)in_dim;
            float sum = 0.0f;
            for (int i = 0; i < in_dim; ++i) sum += xt[i] * ar[i];
            h[r] = sum;
        }
        for (int r = 0; r < rank; ++r) {
            float sum = 0.0f;
            for (int o = 0; o < out_dim; ++o) sum += dyt[o] * b[(size_t)o * (size_t)rank + r];
            dh[r] = scale * sum;
        }
        for (int o = 0; o < out_dim; ++o) {
            const float g = scale * dyt[o];
            float *dbo = dB + (size_t)o * (size_t)rank;
            for (int r = 0; r < rank; ++r) dbo[r] += g * h[r];
        }
        for (int r = 0; r < rank; ++r) {
            float *dar = dA + (size_t)r * (size_t)in_dim;
            const float dhr = dh[r];
            for (int i = 0; i < in_dim; ++i) dar[i] += xt[i] * dhr;
        }
        float *dxt = dx + (size_t)t * (size_t)dx_stride;
        for (int i = 0; i < in_dim; ++i) {
            float sum = 0.0f;
            for (int r = 0; r < rank; ++r) sum += dh[r] * a[(size_t)r * (size_t)in_dim + i];
            dxt[i] += sum;
        }
    }
}

// AdamW（解耦权重衰减）：w -= lr*wd*w + lr * m_hat/(sqrt(v_hat)+eps)。
// step 从 1 开始；m/v 由调用方按 FP32 保存。
void wk_host_adamw_f32(float *w, const float *g, float *m, float *v, int n,
                       float lr, float beta1, float beta2, float eps,
                       float weight_decay, int step) {
    if (n <= 0 || step <= 0) return;
    const float bc1 = 1.0f - powf(beta1, (float)step);
    const float bc2 = 1.0f - powf(beta2, (float)step);
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    for (int i = 0; i < n; ++i) {
        const float gi = g[i];
        const float mi = beta1 * m[i] + one_m_b1 * gi;
        const float vi = beta2 * v[i] + one_m_b2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const float m_hat = mi / bc1;
        const float v_hat = vi / bc2;
        w[i] = w[i] - lr * weight_decay * w[i] - lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

// 分块 softmax + 交叉熵（前向 loss 与 dlogits 一次算完）：
//   logits/ dlogits 为 [rows][vocab]；targets[rows] 是目标 token；
//   row_losses[r] = logsumexp(logits[r]) - logits[r][target]；
//   dlogits[r][v] = softmax(logits[r])[v] - (v == target)。
// 每个 row 独立计算，便于外部按 token 分块调用，避免物化整段序列 logits。
void wk_host_softmax_ce_chunk_f32(float *dlogits, float *row_losses,
                                  const float *logits, const int *targets,
                                  int rows, int vocab) {
    if (rows <= 0 || vocab <= 0) return;
    for (int r = 0; r < rows; ++r) {
        const float *lr = logits + (size_t)r * (size_t)vocab;
        float *dr = dlogits + (size_t)r * (size_t)vocab;
        float mx = lr[0];
        for (int v = 1; v < vocab; ++v) if (lr[v] > mx) mx = lr[v];
        float sum = 0.0f;
        for (int v = 0; v < vocab; ++v) sum += expf(lr[v] - mx);
        const int target = targets[r];
        const float inv = 1.0f / sum;
        for (int v = 0; v < vocab; ++v) {
            float p = expf(lr[v] - mx) * inv;
            if (v == target) p -= 1.0f;
            dr[v] = p;
        }
        if (row_losses) {
            const float tgt = (target >= 0 && target < vocab) ? lr[target] : mx;
            row_losses[r] = (mx + logf(sum)) - tgt;
        }
    }
}

// RMSNorm 反向（权重冻结，只回传 dx）：
//   forward: y_i = x_i * inv * w_i, inv = 1/sqrt(mean(x^2)+eps)
//   dx_i = inv*w_i*dy_i - (inv^3/n) * x_i * Σ_j(dy_j*w_j*x_j)
void wk_host_rms_norm_backward(float *dx, const float *x, const float *weight,
                               const float *dy, int n, float eps) {
    if (n <= 0) return;
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float dot = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float w = weight ? weight[i] : 1.0f;
        dot += dy[i] * w * x[i];
    }
    const float coef = inv * inv * inv / (float)n * dot;
    for (int i = 0; i < n; ++i) {
        const float w = weight ? weight[i] : 1.0f;
        dx[i] = inv * w * dy[i] - coef * x[i];
    }
}

// L2Norm 反向（eps 在平方和内部，对应 engines/qwen35.zig 的 l2norm）：
//   forward: y_i = x_i * inv, inv = 1/sqrt(Σx^2+eps)
//   dx_i = inv*dy_i - inv^3 * x_i * Σ_j(x_j*dy_j)
void wk_host_l2norm_backward(float *dx, const float *x, const float *dy, int n, float eps) {
    if (n <= 0) return;
    float ss = 0.0f, dot = 0.0f;
    for (int i = 0; i < n; ++i) {
        ss += x[i] * x[i];
        dot += x[i] * dy[i];
    }
    const float inv = 1.0f / sqrtf(ss + eps);
    const float coef = inv * inv * inv * dot;
    for (int i = 0; i < n; ++i) dx[i] = inv * dy[i] - coef * x[i];
}

// SwiGLU 反向（覆写 dgate/dup）：
//   forward: out = silu(gate) * up
//   dgate = dy * up * s * (1 + gate*(1-s)), dup = dy * silu(gate)
void wk_host_swiglu_backward(float *dgate, float *dup,
                             const float *gate, const float *up, const float *dy, int n) {
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        const float s = 1.0f / (1.0f + expf(-g));
        const float silu_g = g * s;
        if (dgate) dgate[i] = dy[i] * up[i] * s * (1.0f + g * (1.0f - s));
        if (dup) dup[i] = dy[i] * silu_g;
    }
}

// NEOX 旋转反向：对梯度左乘旋转矩阵的转置（等价于 -theta 旋转）。
// 旋转前 rotary_dim 维，按 (j, j+half) 配对；每头跨 head_dim。
void wk_host_rope_neox_backward(float *grad, int heads, int head_dim, int rotary_dim,
                                int pos, float base) {
    const int half = rotary_dim / 2;
    if (half <= 0) return;
    for (int i = 0; i < half; ++i) {
        const float angle = (float)pos * powf(base, -2.0f * (float)i / (float)rotary_dim);
        const float c = cosf(angle), s = sinf(angle);
        for (int h = 0; h < heads; ++h) {
            float *v = grad + h * head_dim + i;
            const float a = v[0], b = v[half];
            v[0] = a * c + b * s;
            v[half] = -a * s + b * c;
        }
    }
}

// 因果 GQA 注意力反向（含输出 sigmoid 门控），对应 qwen35 的
//   gout = (softmax(q k^T * scale) v) * sigmoid(gate)
// q/gate/dy/dgate/dq 布局 [rows][heads*hd]；k/v [total_keys][kv_heads*hd]；
// kv_head = head / (heads / kv_heads)。query 行 r 的位置为 pos0+r，
// 只 attend key t <= pos0+r（上限 total_keys）。dq/dk/dv 累加（调用方清零），
// dgate 覆写。scratch 至少 2*total_keys + hd 个 float。
void wk_host_attn_backward_f32(
    float *dq, float *dk, float *dv, float *dgate,
    const float *q, const float *gate, const float *k, const float *v,
    const float *dy,
    int rows, int pos0, int total_keys, int heads, int kv_heads, int hd,
    float scale, float *scratch) {
    if (rows <= 0 || total_keys <= 0 || heads <= 0 || kv_heads <= 0 || hd <= 0) return;
    if (heads % kv_heads != 0) return;
    const int gqa = heads / kv_heads;
    const int q_dim = heads * hd;
    const int kv_dim = kv_heads * hd;
    float *probs = scratch;
    float *dprobs = scratch + total_keys;
    float *pv = scratch + 2 * total_keys;

    for (int r = 0; r < rows; ++r) {
        const int qpos = pos0 + r;
        int limit = qpos + 1;
        if (limit > total_keys) limit = total_keys;
        if (limit <= 0) continue;
        const float *qr_row = q + (size_t)r * (size_t)q_dim;
        const float *gate_row = gate + (size_t)r * (size_t)q_dim;
        const float *dy_row = dy + (size_t)r * (size_t)q_dim;
        float *dq_row = dq + (size_t)r * (size_t)q_dim;
        float *dg_row = dgate + (size_t)r * (size_t)q_dim;

        for (int h = 0; h < heads; ++h) {
            const int kvh = h / gqa;
            const float *qh = qr_row + h * hd;
            float *dqh = dq_row + h * hd;
            float *dgh = dg_row + h * hd;
            const float *dyh = dy_row + h * hd;
            const float *gateh = gate_row + h * hd;

            // scores -> softmax（只在 [0, limit) 上）
            float mx = -INFINITY;
            for (int t = 0; t < limit; ++t) {
                const float *kh = k + (size_t)t * (size_t)kv_dim + kvh * hd;
                float acc = 0.0f;
                for (int i = 0; i < hd; ++i) acc += qh[i] * kh[i];
                probs[t] = acc * scale;
                if (probs[t] > mx) mx = probs[t];
            }
            float sum = 0.0f;
            for (int t = 0; t < limit; ++t) {
                probs[t] = expf(probs[t] - mx);
                sum += probs[t];
            }
            const float inv = 1.0f / sum;
            for (int t = 0; t < limit; ++t) probs[t] *= inv;

            // pv = p * v；门控与 d_pv / d_gate
            for (int j = 0; j < hd; ++j) pv[j] = 0.0f;
            for (int t = 0; t < limit; ++t) {
                const float pt = probs[t];
                const float *vh = v + (size_t)t * (size_t)kv_dim + kvh * hd;
                for (int j = 0; j < hd; ++j) pv[j] += pt * vh[j];
            }
            for (int j = 0; j < hd; ++j) {
                const float s = 1.0f / (1.0f + expf(-gateh[j]));
                const float g = dyh[j];
                dgh[j] = g * pv[j] * s * (1.0f - s);
                pv[j] = g * s; // d_pv 暂存在 pv（pv 已用于 dgate）
            }
            // 将 d_pv 移到 separate buffer? 直接把 pv 当 d_pv，后面不再需要原 pv。
            for (int t = 0; t < limit; ++t) {
                const float *vh = v + (size_t)t * (size_t)kv_dim + kvh * hd;
                float acc = 0.0f;
                for (int j = 0; j < hd; ++j) acc += pv[j] * vh[j];
                dprobs[t] = acc;
            }
            float dot = 0.0f;
            for (int t = 0; t < limit; ++t) dot += probs[t] * dprobs[t];
            for (int t = 0; t < limit; ++t) {
                const float ds = probs[t] * (dprobs[t] - dot) * scale;
                const float *kh = k + (size_t)t * (size_t)kv_dim + kvh * hd;
                float *dkh = dk + (size_t)t * (size_t)kv_dim + kvh * hd;
                float *dvh = dv + (size_t)t * (size_t)kv_dim + kvh * hd;
                const float pt = probs[t];
                for (int i = 0; i < hd; ++i) {
                    dqh[i] += ds * kh[i];
                    dkh[i] += ds * qh[i];
                    dvh[i] += pt * pv[i];
                }
            }
        }
    }
}

// GDN 单头状态递推反向（一个 token 序列、一个 value head）。
// forward（与 elementwise.gdnFused 一致）：
//   S_dec = gamma_t * S_prev
//   km    = S_dec @ k_t
//   delta = beta_t * (v_t - km)
//   S_new = S_dec + k_t (outer) delta
//   out_t = S_new @ q_t
// 本函数先按初始状态 S0 重算每个 token 的状态，然后逆序反传。
// 布局：q/k [tokens][kd]，v/dout [tokens][vd]；beta/gamma/dbeta/dgamma [tokens]。
// dq/dk/dv/dbeta/dgamma 累加（调用方清零）；dS0 覆写为本段对初始状态的梯度。
// scratch 至少 (tokens + 1) * kd * vd + kd * vd + 3 * vd 个 float。
void wk_host_gdn_backward_head_f32(
    float *dS0, float *dq, float *dk, float *dv, float *dbeta, float *dgamma,
    const float *S0, const float *q, const float *k, const float *v,
    const float *beta, const float *gamma, const float *dout,
    int tokens, int kd, int vd, float *scratch) {
    if (tokens <= 0 || kd <= 0 || vd <= 0) return;
    const size_t state_elems = (size_t)kd * (size_t)vd;
    float *states = scratch; // [tokens+1][kd][vd]
    float *dS = scratch + (size_t)(tokens + 1) * state_elems; // [kd][vd]
    float *km = dS + state_elems; // [vd]
    float *delta = km + vd; // [vd]
    float *dd = delta + vd; // [vd]

    // 前向重算状态 S_0..S_T。
    memcpy(states, S0, state_elems * sizeof(float));
    for (int t = 0; t < tokens; ++t) {
        const float *Sp = states + (size_t)t * state_elems;
        float *Sn = states + (size_t)(t + 1) * state_elems;
        const float *kt = k + (size_t)t * kd;
        const float *vt = v + (size_t)t * vd;
        const float gam = gamma[t];
        const float bet = beta[t];
        memset(km, 0, (size_t)vd * sizeof(float));
        for (int i = 0; i < kd; ++i) {
            const float ki = kt[i];
            const float *row = Sp + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) km[j] += gam * row[j] * ki;
        }
        for (int j = 0; j < vd; ++j) delta[j] = bet * (vt[j] - km[j]);
        for (int i = 0; i < kd; ++i) {
            const float ki = kt[i];
            const float *row = Sp + (size_t)i * vd;
            float *dst = Sn + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) dst[j] = gam * row[j] + ki * delta[j];
        }
    }

    memset(dS, 0, state_elems * sizeof(float));
    for (int t = tokens - 1; t >= 0; --t) {
        const float *Sp = states + (size_t)t * state_elems;
        const float *Sn = states + (size_t)(t + 1) * state_elems;
        const float *qt = q + (size_t)t * kd;
        const float *kt = k + (size_t)t * kd;
        const float *vt = v + (size_t)t * vd;
        const float *dot = dout + (size_t)t * vd;
        const float gam = gamma[t];
        const float bet = beta[t];

        // dq_t[i] = Σ_j Sn[i,j] * dout_t[j]
        for (int i = 0; i < kd; ++i) {
            const float *row = Sn + (size_t)i * vd;
            float acc = 0.0f;
            for (int j = 0; j < vd; ++j) acc += row[j] * dot[j];
            dq[(size_t)t * kd + i] += acc;
        }
        // dS += q_t (outer) dout_t
        for (int i = 0; i < kd; ++i) {
            const float qi = qt[i];
            float *row = dS + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) row[j] += qi * dot[j];
        }
        // 重算 km/delta（用于 dbeta/dv 与 S_new = k outer delta 的 k 项）
        memset(km, 0, (size_t)vd * sizeof(float));
        for (int i = 0; i < kd; ++i) {
            const float ki = kt[i];
            const float *row = Sp + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) km[j] += gam * row[j] * ki;
        }
        for (int j = 0; j < vd; ++j) delta[j] = bet * (vt[j] - km[j]);

        // dd[j] = Σ_i k_t[i] * dS[i,j]
        for (int j = 0; j < vd; ++j) dd[j] = 0.0f;
        for (int i = 0; i < kd; ++i) {
            const float ki = kt[i];
            const float *row = dS + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) dd[j] += ki * row[j];
        }
        // dbeta += dot(dd, v - km)、dv += beta*dd、dkm = -beta*dd
        float db = 0.0f;
        for (int j = 0; j < vd; ++j) {
            db += dd[j] * (vt[j] - km[j]);
            dv[(size_t)t * vd + j] += bet * dd[j];
            dd[j] = -bet * dd[j]; // 现在是 dkm
        }
        dbeta[t] += db;
        // dk: 来自 S_new 的 k outer delta 项 + 来自 km = S_dec @ k 的项
        for (int i = 0; i < kd; ++i) {
            const float *row_ds = dS + (size_t)i * vd;
            float acc = 0.0f;
            for (int j = 0; j < vd; ++j) acc += row_ds[j] * delta[j];
            float acc2 = 0.0f;
            const float *row_sp = Sp + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) acc2 += dd[j] * (gam * row_sp[j]);
            dk[(size_t)t * kd + i] += acc + acc2;
        }
        // dS_dec = dS_total + k outer dkm
        for (int i = 0; i < kd; ++i) {
            const float ki = kt[i];
            float *row = dS + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) row[j] += ki * dd[j];
        }
        // dgamma_t = Σ dS_dec * S_prev；再 dS_prev = gamma * dS_dec
        float dg_acc = 0.0f;
        for (int i = 0; i < kd; ++i) {
            float *row = dS + (size_t)i * vd;
            const float *row_sp = Sp + (size_t)i * vd;
            for (int j = 0; j < vd; ++j) {
                dg_acc += row[j] * row_sp[j];
                row[j] *= gam;
            }
        }
        dgamma[t] += dg_acc;
    }
    memcpy(dS0, dS, state_elems * sizeof(float));
}

// GDN beta/gamma 反传：beta = sigmoid(b_raw)，gamma = exp(ssm_a * softplus(a_raw + dt_bias))。
// 输入 dbeta/dgamma 是递推反向得到的梯度；输出 da/db 是对投影输出 a_raw/b_raw 的梯度。
// ssm_a/dt_bias 视为冻结；n 为 head 数。
void wk_host_gdn_gamma_backward_f32(float *da, float *db, const float *beta,
                                    const float *a_raw, const float *ssm_a, const float *dt_bias,
                                    const float *dbeta, const float *dgamma, int n) {
    for (int h = 0; h < n; ++h) {
        const float bet = beta[h];
        const float x = a_raw[h] + dt_bias[h];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        const float gam = expf(ssm_a[h] * sp);
        const float sig = 1.0f / (1.0f + expf(-x));
        db[h] = dbeta[h] * bet * (1.0f - bet);
        da[h] = dgamma[h] * gam * ssm_a[h] * sig;
    }
}

/* -------------------------------------------------------------------------
 * 通用数学算子（DeepSeek V4.1 引擎使用）：名称按运算语义命名，不含模型信息。
 * ------------------------------------------------------------------------- */

// 超连接混合：先行 softmax，再做双随机 Sinkhorn 归一化。
void wk_host_sinkhorn_split(float *out, const float *mix, const float *scale, const float *base,
                            int n_hc, int iters, float eps) {
    const float pre_scale = scale[0], post_scale = scale[1], comb_scale = scale[2];
    for (int i = 0; i < n_hc; i++) {
        float z = mix[i] * pre_scale + base[i];
        out[i] = 1.0f / (1.0f + expf(-z)) + eps;
        z = mix[n_hc + i] * post_scale + base[n_hc + i];
        out[n_hc + i] = 2.0f / (1.0f + expf(-z));
    }
    float c[16 * 16];
    const int n = n_hc;
    if (n <= 0 || n > 16) return;
    for (int i = 0; i < n; i++) {
        float m = -INFINITY;
        for (int j = 0; j < n; j++) {
            const int idx = i * n + j;
            const float v = mix[2 * n + idx] * comb_scale + base[2 * n + idx];
            c[idx] = v;
            if (v > m) m = v;
        }
        float sum = 0;
        for (int j = 0; j < n; j++) {
            const int idx = i * n + j;
            const float v = expf(c[idx] - m);
            c[idx] = v;
            sum += v;
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < n; j++) c[i * n + j] = c[i * n + j] * inv + eps;
    }
    for (int j = 0; j < n; j++) {
        float sum = 0;
        for (int i = 0; i < n; i++) sum += c[i * n + j];
        const float inv = 1.0f / (sum + eps);
        for (int i = 0; i < n; i++) c[i * n + j] *= inv;
    }
    for (int it = 1; it < iters; it++) {
        for (int i = 0; i < n; i++) {
            float sum = 0;
            for (int j = 0; j < n; j++) sum += c[i * n + j];
            const float inv = 1.0f / (sum + eps);
            for (int j = 0; j < n; j++) c[i * n + j] *= inv;
        }
        for (int j = 0; j < n; j++) {
            float sum = 0;
            for (int i = 0; i < n; i++) sum += c[i * n + j];
            const float inv = 1.0f / (sum + eps);
            for (int i = 0; i < n; i++) c[i * n + j] *= inv;
        }
    }
    for (int i = 0; i < n * n; i++) out[2 * n + i] = c[i];
}

void wk_host_hc_pre(float *out, const float *h, const float *weights, int dim, int n_hc) {
    for (int d = 0; d < dim; d++) {
        float acc = 0.0f;
        for (int k = 0; k < n_hc; k++) acc += h[(size_t)k * dim + d] * weights[k];
        out[d] = acc;
    }
}

// out[dst] = post[dst] * block + sum_src comb[src][dst] * res[src]
void wk_host_hc_post(float *out, const float *block_out, const float *res, const float *post,
                     const float *comb, int dim, int n_hc) {
    for (int dst = 0; dst < n_hc; dst++) {
        float *o = out + (size_t)dst * dim;
        const float p = post[dst];
        for (int d = 0; d < dim; d++) o[d] = p * block_out[d];
        for (int src = 0; src < n_hc; src++) {
            const float w = comb[src * n_hc + dst];
            const float *r = res + (size_t)src * dim;
            for (int d = 0; d < dim; d++) o[d] += w * r[d];
        }
    }
}

// 注入门控：h[k] += sigmoid(copysign(sqrt(max(|dot|,1e-6)), dot)) * value
void wk_host_engram_gate(float *h, const float *kv, const float *w, int n_hc, int dim, float eps) {
    const float *value = kv + (size_t)n_hc * dim;
    for (int k = 0; k < n_hc; k++) {
        float *hk = h + (size_t)k * dim;
        const float *key = kv + (size_t)k * dim;
        const float *wk = w + (size_t)k * dim;
        float sh = 0.0f, sk = 0.0f, sd = 0.0f;
        for (int d = 0; d < dim; d++) {
            const float hv = hk[d], kv_ = key[d];
            sh += hv * hv;
            sk += kv_ * kv_;
            sd += hv * wk[d] * kv_;
        }
        const float rstd = (1.0f / sqrtf(sh / (float)dim + eps)) *
                           (1.0f / sqrtf(sk / (float)dim + eps));
        const float dot = sd * rstd * (1.0f / sqrtf((float)dim));
        const float sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        const float gate = 1.0f / (1.0f + expf(-sq));
        for (int d = 0; d < dim; d++) hk[d] += gate * value[d];
    }
}

static inline float host_e4m3_value(uint8_t x) {
    const int v = x & 127, e = v >> 3, m = v & 7;
    const float a = v == 127 ? NAN : ldexpf((float)(e ? 8 + m : m), e ? e - 10 : -9);
    return (x & 128) ? -a : a;
}

// 解码一行表项：layout 0 为 MXFP8（每 32 值一块 [E8M0 缩放][32 个 E4M3]），
// layout 1 为 256 个 E4M3 后接 8 字节 E8M0 缩放的旧布局。
void wk_host_engram_dequant_row(float *out, const uint8_t *row, int hd, int layout, int bf16_round) {
    const int nblocks = hd / 32;
    for (int b = 0; b < nblocks; b++) {
        const uint8_t *codes;
        uint8_t sb;
        if (layout == 0) {
            sb = row[(size_t)b * 33];
            codes = row + (size_t)b * 33 + 1;
        } else {
            sb = row[(size_t)hd + b];
            codes = row + (size_t)b * 32;
        }
        const float s = sb == 0xff ? NAN : ldexpf(1.0f, (int)sb - 127);
        for (int j = 0; j < 32; j++) {
            float v = host_e4m3_value(codes[j]) * s;
            if (bf16_round) {
                uint32_t bits;
                memcpy(&bits, &v, 4);
                const uint32_t lsb = (bits >> 16) & 1u;
                bits += 0x7fffu + lsb;
                bits &= 0xffff0000u;
                memcpy(&v, &bits, 4);
            }
            out[(size_t)b * 32 + j] = v;
        }
    }
}

// 相邻对复数的旋转（每对 (2j, 2j+1) 乘 exp(±i*pos*inv_freq[j])）。
void wk_host_rope_pairs(float *x, int vecs, int vec_len, int rot_off, int rd, int pos,
                        const float *inv_freq, int inverse) {
    const int half = rd / 2;
    if (half <= 0 || half > 128) return;
    float cs[128], sn[128];
    for (int j = 0; j < half; j++) {
        const float angle = (float)pos * inv_freq[j];
        cs[j] = cosf(angle);
        sn[j] = sinf(angle);
    }
    for (int v = 0; v < vecs; v++) {
        float *p = x + (size_t)v * vec_len + rot_off;
        for (int j = 0; j < half; j++) {
            const float a = p[2 * j], b = p[2 * j + 1];
            if (!inverse) {
                p[2 * j] = a * cs[j] - b * sn[j];
                p[2 * j + 1] = a * sn[j] + b * cs[j];
            } else {
                p[2 * j] = a * cs[j] + b * sn[j];
                p[2 * j + 1] = b * cs[j] - a * sn[j];
            }
        }
    }
}

static inline int host_rne_int(float x) {
    int i = (int)floorf(x);
    const float f = x - (float)i;
    if (f > 0.5f || (f == 0.5f && (i & 1))) i++;
    return i;
}

static inline float host_pow2_ceil(float r) {
    if (!(r > 0.0f)) return 0.0f;
    int ex;
    const float m = frexpf(r, &ex);
    return ldexpf(1.0f, m == 0.5f ? ex - 1 : ex);
}

static inline float host_e4m3_round(float v) {
    if (isnan(v)) return v;
    const int neg = signbit(v);
    float a = fabsf(v);
    if (a > 448.0f) a = 448.0f;
    int code = 0;
    if (a >= 0.015625f) {
        int ex;
        const float m = frexpf(a, &ex);
        int e = ex + 6;
        int M = host_rne_int((m * 2.0f - 1.0f) * 8.0f);
        if (M == 8) { M = 0; e++; }
        if (e > 15 || (e == 15 && M > 6)) { e = 15; M = 6; }
        if (e < 1) { e = 1; M = 0; }
        code = (e << 3) | M;
    } else {
        const int m = host_rne_int(a * 512.0f);
        code = m >= 8 ? (1 << 3) : m;
    }
    const float r = host_e4m3_value((uint8_t)code);
    return neg ? -r : r;
}

static inline float host_e2m1_round(float v) {
    static const float grid[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float a = fabsf(v);
    if (a > 6.0f) a = 6.0f;
    int best = 0;
    float bd = fabsf(a - grid[0]);
    for (int i = 1; i < 8; i++) {
        const float d = fabsf(a - grid[i]);
        if (d < bd || (d == bd && (i & 1) == 0)) { bd = d; best = i; }
    }
    return copysignf(grid[best], v);
}

// kind 0：per-block 2 的幂缩放 E4M3（amax 下限 1e-4）；kind 1：per-block E4M3 缩放 E2M1；
// kind 2：per-block 2 的幂缩放 E2M1。
void wk_host_act_round(float *x, int n, int block, int kind) {
    if (block <= 0) return;
    for (int b = 0; b < n; b += block) {
        int end = b + block;
        if (end > n) end = n;
        float amax = 0.0f;
        for (int i = b; i < end; i++) {
            const float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
        if (kind == 0) {
            if (amax < 1e-4f) amax = 1e-4f;
            const float s = host_pow2_ceil(amax / 448.0f);
            for (int i = b; i < end; i++) {
                float v = x[i] / s;
                if (v > 448.0f) v = 448.0f;
                if (v < -448.0f) v = -448.0f;
                x[i] = host_e4m3_round(v) * s;
            }
        } else if (kind == 1) {
            const float floor_ = 6.0f * 0.001953125f; // 6 * 2^-9
            if (amax < floor_) amax = floor_;
            const float s = host_e4m3_round(amax / 6.0f);
            for (int i = b; i < end; i++) {
                float v = x[i] / s;
                if (v > 6.0f) v = 6.0f;
                if (v < -6.0f) v = -6.0f;
                x[i] = host_e2m1_round(v) * s;
            }
        } else {
            const float floor_ = 6.0f * 1.1754943508222875e-38f; // 6 * 2^-126
            if (amax < floor_) amax = floor_;
            const float s = host_pow2_ceil(amax / 6.0f);
            for (int i = b; i < end; i++) {
                float v = x[i] / s;
                if (v > 6.0f) v = 6.0f;
                if (v < -6.0f) v = -6.0f;
                x[i] = host_e2m1_round(v) * s;
            }
        }
    }
}

void wk_host_swiglu_clamped(float *gate, const float *up, int n, float lim_gate, float lim_up) {
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        if (lim_gate > 0.0f && g > lim_gate) g = lim_gate;
        float u = up[i];
        if (lim_up > 0.0f) {
            if (u > lim_up) u = lim_up;
            if (u < -lim_up) u = -lim_up;
        }
        gate[i] = g / (1.0f + expf(-g)) * u;
    }
}

// 多头共享键向量的稀疏注意力，按头的可学习 sink 计分母：
// p = exp(s - m)，m = max(max(s), sink)，den = sum(p) + exp(sink - m)。
void wk_host_sparse_attn_sink(float *out, const float *q, const float *const *keys, int n_keys,
                              const float *sink, int heads, int dim, float scale, float *scores) {
    for (int h = 0; h < heads; h++) {
        const float *qh = q + (size_t)h * dim;
        float peak = sink[h];
        for (int k = 0; k < n_keys; k++) {
            const float s = f32_dot_f32(dim, qh, keys[k]) * scale;
            scores[k] = s;
            if (s > peak) peak = s;
        }
        float sum = expf(sink[h] - peak);
        float *o = out + (size_t)h * dim;
        memset(o, 0, (size_t)dim * sizeof(float));
        for (int k = 0; k < n_keys; k++) {
            const float w = expf(scores[k] - peak);
            sum += w;
            const float *kv = keys[k];
            for (int d = 0; d < dim; d++) o[d] += w * kv[d];
        }
        const float inv = 1.0f / sum;
        for (int d = 0; d < dim; d++) o[d] *= inv;
    }
}

void wk_host_indexer_scores(float *scores, const float *q, const float *ik, int clen,
                            int heads, int dim, const float *w) {
    for (int k = 0; k < clen; k++) {
        const float *kv = ik + (size_t)k * dim;
        float total = 0.0f;
        for (int h = 0; h < heads; h++) {
            const float d = f32_dot_f32(dim, q + (size_t)h * dim, kv);
            if (d > 0.0f) total += d * w[h];
        }
        scores[k] = total;
    }
}

typedef struct { float s; int i; } host_topk_item;

static inline int host_topk_less(host_topk_item a, host_topk_item b) {
    // 堆顶是当前集合里最差的一项：分数更低更差；同分时索引更大的更差。
    return a.s < b.s || (a.s == b.s && a.i > b.i);
}

static void host_topk_sift_down(host_topk_item *h, int n, int i) {
    for (;;) {
        int l = 2 * i + 1, r = l + 1, m = i;
        if (l < n && host_topk_less(h[l], h[m])) m = l;
        if (r < n && host_topk_less(h[r], h[m])) m = r;
        if (m == i) break;
        const host_topk_item t = h[i];
        h[i] = h[m];
        h[m] = t;
        i = m;
    }
}

// 选出分数最高的 k 个下标（mask 非空时 false 的位置按 -inf 处理），并按升序写回 out。
void wk_host_topk_indices(const float *scores, const uint8_t *mask, int n, int k,
                          int *out, int *count) {
    if (k < 0) k = 0;
    if (k > n) k = n;
    *count = k;
    if (k == 0) return;
    host_topk_item *heap = (host_topk_item *)malloc((size_t)k * sizeof(host_topk_item));
    if (!heap) {
        *count = 0;
        return;
    }
    for (int i = 0; i < k; i++) {
        const float s = (mask && !mask[i]) ? -INFINITY : scores[i];
        heap[i] = (host_topk_item){ s, i };
    }
    for (int i = k / 2 - 1; i >= 0; i--) host_topk_sift_down(heap, k, i);
    for (int i = k; i < n; i++) {
        const float s = (mask && !mask[i]) ? -INFINITY : scores[i];
        const host_topk_item cand = (host_topk_item){ s, i };
        if (host_topk_less(heap[0], cand)) {
            heap[0] = cand;
            host_topk_sift_down(heap, k, 0);
        }
    }
    // 按索引升序输出（k 很小，插入排序即可）。
    for (int i = 1; i < k; i++) {
        const host_topk_item t = heap[i];
        int j = i - 1;
        while (j >= 0 && heap[j].i > t.i) { heap[j + 1] = heap[j]; j--; }
        heap[j + 1] = t;
    }
    for (int i = 0; i < k; i++) out[i] = heap[i].i;
    free(heap);
}
