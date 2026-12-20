// 行投影图中的门控、膨胀卷积与按行选择。行维度连续，批次维度在最外层。
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <limits.h>
#include <math_constants.h>

static __device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// 每个输出段从对应输入行复制；有配对行时将它接在广播段之后。
template<bool Paired>
static __global__ void broadcast_rows(float *dst, const float *src, const float *pairs, int width, int repeat) {
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= width) return;
    const size_t row = blockIdx.x;
    const size_t offset = row * width;
    const size_t out = offset * (Paired ? 2 : 1) + j;
    dst[out] = src[(row / repeat) * width + j];
    if constexpr (Paired) dst[out + width] = pairs[offset + j];
}
extern "C" int ht_broadcast_rows(float *dst, const float *src, const float *pairs, int width, int repeat,
                                 int rows, cudaStream_t stream) {
    // 将展开的行放在 x 维以支持超过 grid.y 上限的批次。
    const dim3 grid(rows * repeat, (width + 255) / 256);
    if (pairs) broadcast_rows<true><<<grid, 256, 0, stream>>>(dst, src, pairs, width, repeat);
    else broadcast_rows<false><<<grid, 256, 0, stream>>>(dst, src, pairs, width, repeat);
    return cudaGetLastError();
}

static __global__ void sigmoid_mean(const float *x, const float *gate, float *out, int width, int streams) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width)
        return;
    int base = blockIdx.y * width * streams + j;
    float sum = 0;
    for (int s = 0; s < streams; ++s)
        sum += x[base + s * width] * sigmoid(gate[base + s * width]);
    out[blockIdx.y * width + j] = sum / streams;
}
extern "C" int ht_sigmoid_mean(const float *x, const float *gate, float *out, int width, int streams,
                               int rows, cudaStream_t st) {
    sigmoid_mean<<<dim3((width + 255) / 256, rows), 256, 0, st>>>(x, gate, out, width, streams);
    return cudaGetLastError();
}
static __global__ void gated_add(float *dst, const float *x, const float *gate, int width, int streams,
                                 float factor, float gain) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, t = blockIdx.z;
    if (j < width)
        dst[(t * streams + s) * width + j] +=
            gain * sigmoid(gate[t * streams + s] * factor) * x[t * width + j];
}
// 四个门共享同一行输入。每个线程只读一次连续的四个通道，再更新四行残差。
static __global__ void gated_add_four_streams(float4 *dst, const float4 *x, const float *gate,
                                              int vectors, float factor, float gain) {
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= vectors) return;
    const float4 v = x[(size_t)t * vectors + j];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float a = gain * sigmoid(gate[4*t + s] * factor);
        float4 &target = dst[((size_t)t * 4 + s) * vectors + j];
        const float4 z = target;
        target = make_float4(z.x + a*v.x, z.y + a*v.y, z.z + a*v.z, z.w + a*v.w);
    }
}
extern "C" int ht_gated_add(float *dst, const float *x, const float *gate, int width, int streams, int rows,
                            float factor, float gain, cudaStream_t st) {
    if (streams == 4 && rows >= 128 && width % 4 == 0 &&
        ((reinterpret_cast<size_t>(dst) | reinterpret_cast<size_t>(x)) % 16) == 0) {
        const int vectors = width / 4;
        gated_add_four_streams<<<dim3((vectors + 63) / 64, rows), 64, 0, st>>>(
            reinterpret_cast<float4 *>(dst), reinterpret_cast<const float4 *>(x), gate, vectors, factor, gain);
        return cudaGetLastError();
    }
    gated_add<<<dim3((width + 255) / 256, streams, rows), 256, 0, st>>>(dst, x, gate, width, streams, factor,
                                                                        gain);
    return cudaGetLastError();
}
// 连续通道共用八个槽位的权重。按原顺序做 FMA 后直接更新四条残差流。
template<int Channels>
struct alignas(Channels * sizeof(float)) ChannelGroup { float v[Channels]; };

template<int Channels>
static __global__ void weighted_gated_add_four(ChannelGroup<Channels> *dst, const ChannelGroup<Channels> *values,
                                               const float *weights, const ChannelGroup<Channels> *shared,
                                               const float *shared_gate, const float *gates, int width) {
    const int row = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    ChannelGroup<Channels> mixed = {};
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const size_t i = (size_t)row * 8 + slot;
        const auto x = values[i * width + j];
#pragma unroll
        for (int c = 0; c < Channels; ++c) mixed.v[c] = fmaf(weights[i], x.v[c], mixed.v[c]);
    }
    const float a = sigmoid(shared_gate[row]);
    const auto x = shared[(size_t)row * width + j];
#pragma unroll
    for (int c = 0; c < Channels; ++c) mixed.v[c] = fmaf(a, x.v[c], mixed.v[c]);
#pragma unroll
    for (int stream = 0; stream < 4; ++stream) {
        const size_t s = (size_t)row * 4 + stream;
        const float gain = 2.f * sigmoid(0.25f * gates[s]);
        auto v = dst[s * width + j];
#pragma unroll
        for (int c = 0; c < Channels; ++c) v.v[c] = fmaf(gain, mixed.v[c], v.v[c]);
        dst[s * width + j] = v;
    }
}
extern "C" int ht_weighted_gated_add_four(float *dst, const float *values, const float *weights,
                                         const float *shared, const float *shared_gate, const float *gates,
                                         int width, int rows, cudaStream_t st) {
    if (rows >= 128 && width % 4 == 0 && ((uintptr_t(dst) | uintptr_t(values) | uintptr_t(shared)) % 16 == 0)) {
        using V = ChannelGroup<4>;
        weighted_gated_add_four<<<dim3((width + 255) / 256, rows), 64, 0, st>>>(
            reinterpret_cast<V *>(dst), reinterpret_cast<const V *>(values), weights,
            reinterpret_cast<const V *>(shared), shared_gate, gates, width / 4);
    } else {
        using V = ChannelGroup<1>;
        weighted_gated_add_four<<<dim3((width + 127) / 128, rows), 128, 0, st>>>(
            reinterpret_cast<V *>(dst), reinterpret_cast<const V *>(values), weights,
            reinterpret_cast<const V *>(shared), shared_gate, gates, width);
    }
    return cudaGetLastError();
}
// 任意 top-k 的加权合并：先按专家权重求和并叠加共享专家门控，再按残差流的
// 门控写回。把原先 weighted_rows + 两次 gated_add 三次发射合成一次。
// 长提示流式预填充不经过热缓存路径；在设备端按层累计路由专家直方图，
// 预填充结束后一次性拷回主机，供 fillCache 选择常驻专家（与老逐波路径的
// touchExpert 热度口径一致）。
static __global__ void histogram_ids_kernel(const int *ids, int count, int experts, unsigned int *hist) {
    extern __shared__ unsigned int sh[];
    for (int i = (int)threadIdx.x; i < experts; i += (int)blockDim.x) sh[i] = 0;
    __syncthreads();
    for (int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x; i < count; i += (int)gridDim.x * (int)blockDim.x) {
        const int id = ids[i];
        if ((unsigned)id < (unsigned)experts) atomicAdd(&sh[id], 1u);
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < experts; i += (int)blockDim.x) {
        const unsigned v = sh[i];
        if (v) atomicAdd(&hist[i], v);
    }
}
extern "C" int wk_histogram_ids(const int *ids, int count, int experts, unsigned int *hist, cudaStream_t st) {
    if (count <= 0 || experts <= 0) return 0;
    int blocks = (count + 1023) / 1024;
    if (blocks > 64) blocks = 64;
    if (blocks < 1) blocks = 1;
    histogram_ids_kernel<<<blocks, 256, (size_t)experts * sizeof(unsigned int), st>>>(ids, count, experts, hist);
    return cudaGetLastError();
}
static __global__ void weighted_gated_add_top(float *dst, const float *values, const float *weights, int top,
                                              const float *shared, const float *shared_gate, const float *gates,
                                              int width, int streams) {
    const int row = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    float mixed = 0.0f;
    for (int slot = 0; slot < top; ++slot) {
        const size_t i = (size_t)row * top + slot;
        mixed = fmaf(weights[i], values[i * width + j], mixed);
    }
    mixed = fmaf(sigmoid(shared_gate[row]), shared[(size_t)row * width + j], mixed);
    const float factor = 1.0f / (float)streams;
    for (int s = 0; s < streams; ++s) {
        const size_t idx = (size_t)row * streams + s;
        const float gain = 2.0f * sigmoid(gates[idx] * factor);
        float &target = dst[idx * width + j];
        target = fmaf(gain, mixed, target);
    }
}
extern "C" int ht_weighted_gated_add_top(float *dst, const float *values, const float *weights, int top,
                                         const float *shared, const float *shared_gate, const float *gates,
                                         int width, int rows, int streams, cudaStream_t st) {
    weighted_gated_add_top<<<dim3((width + 255) / 256, rows), 256, 0, st>>>(
        dst, values, weights, top, shared, shared_gate, gates, width, streams);
    return cudaGetLastError();
}
// 升序扫描使相同分数的专家优先选择较小编号。每行只对选中的元素归一化。
static __global__ void topk(const float *x, int *ids, float *w, int width, int count, float scale) {
    int t = blockIdx.x, lane = threadIdx.x;
    x += t * width;
    ids += t * count;
    w += t * count;
    extern __shared__ float scores[];
    for (int i = lane; i < width; i += 32)
        scores[i] = x[i];
    __syncwarp();
    float peak = 0, sum = 0;
    for (int k = 0; k < count; ++k) {
        float best = -CUDART_INF_F;
        int id = INT_MAX;
        for (int i = lane; i < width; i += 32)
            if (scores[i] > best) {
                best = scores[i];
                id = i;
            }
        for (int d = 16; d; d >>= 1) {
            float v = __shfl_xor_sync(~0u, best, d);
            int j = __shfl_xor_sync(~0u, id, d);
            if (v > best || (v == best && j < id)) {
                best = v;
                id = j;
            }
        }
        if (k == 0)
            peak = best;
        float p = expf(best - peak);
        sum += p;
        if (lane == 0) {
            ids[k] = id;
            w[k] = p;
            scores[id] = -CUDART_INF_F;
        }
        __syncwarp();
    }
    for (int i = lane; i < count; i += 32)
        w[i] *= scale / sum;
}
// width==256 的 top-k：单 warp 每 lane 把 8 个分数保存在寄存器里，迭代取
// 全局最大值并只在寄存器内清除命中项。无共享内存和块内屏障；并列取小 id
// 与最终归一化顺序与旧内核一致。
static __global__ void topk256(const float *x, int *ids, float *w, int count, float scale) {
    const int t = blockIdx.x, lane = threadIdx.x;
    x += t * 256;
    ids += t * count;
    w += t * count;
    float loc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) loc[j] = x[lane + j * 32];
    float sum = 0.f, peak = 0.f;
    for (int k = 0; k < count; ++k) {
        float best = -CUDART_INF_F;
        int bid = INT_MAX;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (loc[j] > best) {
                best = loc[j];
                bid = j * 32 + lane;
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bid, d);
            if (ov > best || (ov == best && oi < bid)) {
                best = ov;
                bid = oi;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (bid == j * 32 + lane) loc[j] = -CUDART_INF_F;
        if (lane == 0) {
            if (k == 0) peak = best;
            const float p = expf(best - peak);
            sum += p;
            ids[k] = bid;
            w[k] = p;
        }
    }
    if (lane == 0) {
        for (int i = 0; i < count; ++i) w[i] *= scale / sum;
    }
}
extern "C" int ht_topk_softmax(const float *x, int *ids, float *w, int width, int k, int rows, float scale,
                               cudaStream_t st) {
    if (width == 256 && k <= 256 && k > 0 && rows > 0)
        topk256<<<rows, 32, 0, st>>>(x, ids, w, k, scale);
    else
        topk<<<rows, 32, width * sizeof(float), st>>>(x, ids, w, width, k, scale);
    return cudaGetLastError();
}
// 把 [tokens][rows] 一次性拆成 [tokens][split] 与 [tokens][rows-split]。
// 两个 CUDA Graph memcpy 节点换成一个 kernel 节点，省掉一半节点固定开销。
static __global__ void split_rows(const float *src, float *a, float *b, int rows, int split) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const float v = src[(size_t)t * rows + i];
    if (i < split) a[(size_t)t * split + i] = v;
    else b[(size_t)t * (rows - split) + i - split] = v;
}
// 按 2*n 步长交错抽取前/后两段（attention 的 q 与 gate），一次 kernel 完成。
static __global__ void split_interleaved(const float *src, float *a, float *b, int stride, int n, int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = idx / n, j = idx % n;
    a[idx] = src[(size_t)row * stride + j];
    b[idx] = src[(size_t)row * stride + n + j];
}
extern "C" int ht_split_interleaved(const float *src, float *a, float *b, int stride, int n, int rows,
                                    cudaStream_t st) {
    const int total = rows * n;
    if (total <= 0) return cudaSuccess;
    split_interleaved<<<(total + 255) / 256, 256, 0, st>>>(src, a, b, stride, n, total);
    return cudaGetLastError();
}
extern "C" int ht_split_rows(const float *src, float *a, float *b, int rows, int split, int tokens,
                             cudaStream_t st) {
    split_rows<<<dim3((rows + 255) / 256, tokens), 256, 0, st>>>(src, a, b, rows, split);
    return cudaGetLastError();
}
// verify 多行一次算完：同一个线程持有列 j 的历史槽，行间读写天然有序。
// snap_all 时在每一行（最后一行除外）之后把完整历史写入 before 的第 r 段，
// 供投机验证按接受前缀回滚；否则保持旧行为只保存第 0 行之后的历史。
static __global__ void dilated_conv_verify_kernel(float *x, float *hist, float *before, float *before1,
                                                  const float *w, int width, int taps, int dil, int rows,
                                                  const int *pos, int offset, int snap_all) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    const int span = (taps - 1) * dil;
    w += j * taps;
    const int t0 = *pos + offset;
    const size_t hist_len = (size_t)span * width;
    for (int r = 0; r < rows; ++r) {
        const int t = t0 + r;
        const float cur = x[(size_t)r * width + j];
        float z = cur * w[taps - 1];
        for (int i = 0; i < taps - 1; ++i)
            z += w[i] * hist[(size_t)((t + i * dil) % span) * width + j];
        if (span) hist[(size_t)(t % span) * width + j] = cur;
        x[(size_t)r * width + j] = z * sigmoid(z);
        if (span > 0 && before) {
            const bool keep = snap_all ? (r < rows - 1) : (r == 0);
            if (keep) {
                float *dst = snap_all ? before + (size_t)r * hist_len : before;
                for (int s = 0; s < span; ++s) dst[(size_t)s * width + j] = hist[(size_t)s * width + j];
            }
            if (!snap_all && before1 && r == 1) {
                for (int s = 0; s < span; ++s) before1[(size_t)s * width + j] = hist[(size_t)s * width + j];
            }
        }
    }
}
extern "C" int ht_dilated_conv_verify(float *x, float *hist, float *before, float *before1, const float *w,
                                      int width, int taps, int dil, int rows, const int *pos, int offset,
                                      int snap_all, cudaStream_t st) {
    if (rows <= 0 || (taps > 1 && ((taps - 1) * dil <= 0))) return cudaErrorInvalidValue;
    dilated_conv_verify_kernel<<<(width + 255) / 256, 256, 0, st>>>(x, hist, before, before1, w, width, taps,
                                                                   dil, rows, pos, offset, snap_all);
    return cudaGetLastError();
}
static __global__ void signed_dot_gate(const float *q, const float *k, const float *v, float *out, int width,
                                       int streams) {
    int s = blockIdx.x, t = blockIdx.y, off = (t * streams + s) * width;
    float sum = 0;
    for (int j = threadIdx.x; j < width; j += 32)
        sum += q[off + j] * k[off + j];
    for (int d = 16; d; d >>= 1)
        sum += __shfl_xor_sync(~0u, sum, d);
    float z = sum * rsqrtf(float(width));
    float g = sigmoid(z == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(z), 1e-6f)), z));
    for (int j = threadIdx.x; j < width; j += 32)
        out[off + j] = g * v[t * width + j];
}
extern "C" int ht_signed_dot_gate(const float *q, const float *k, const float *v, float *out, int width,
                                  int streams, int rows, cudaStream_t st) {
    signed_dot_gate<<<dim3(streams, rows), 32, 0, st>>>(q, k, v, out, width, streams);
    return cudaGetLastError();
}
static __global__ void dilated_conv(float *x, float *history, const float *w, int width, int taps, int dil,
                                    int rows, const int *pos, int offset) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width)
        return;
    int span = (taps - 1) * dil;
    w += j * taps;
    for (int r = 0; r < rows; ++r) {
        int t = *pos + offset + r;
        float cur = x[r * width + j], z = cur * w[taps - 1];
        for (int i = 0; i < taps - 1; ++i)
            z += w[i] * history[((t + i * dil) % span) * width + j];
        if (span)
            history[(t % span) * width + j] = cur;
        x[r * width + j] = z * sigmoid(z);
    }
}
// 输入与输出分离后，各行可同时读取批内原值；只有负行号需要进入批前环形历史。
static __global__ void dilated_conv_rows(const float *x, float *out, const float *history, const float *w,
                                        int width, int taps, int dil, const int *pos, int offset) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (j >= width) return;
    const int span = (taps - 1) * dil;
    w += j * taps;
    float z = x[(size_t)r * width + j] * w[taps - 1];
    for (int i = 0; i < taps - 1; ++i) {
        const int row = r - span + i * dil;
        const float value = row >= 0 ? x[(size_t)row * width + j]
            : history[(size_t)((*pos + offset + span + row) % span) * width + j];
        z += w[i] * value;
    }
    out[(size_t)r * width + j] = z * sigmoid(z);
}

static __global__ void dilated_conv_history(const float *x, float *history, int width, int rows,
                                            int span, const int *pos, int offset) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    const int r = rows - gridDim.y + blockIdx.y;
    history[(size_t)((*pos + offset + r) % span) * width + j] = x[(size_t)r * width + j];
}

extern "C" int ht_dilated_conv(float *x, float *out, float *hist, const float *w, int width, int taps, int dil, int rows,
                               const int *pos, int offset, cudaStream_t st) {
    if (out != x) {
        const int blocks = (width + 127) / 128, span = (taps - 1) * dil;
        dilated_conv_rows<<<dim3(blocks, rows), 128, 0, st>>>(x, out, hist, w, width, taps, dil, pos, offset);
        const int rc = cudaGetLastError();
        if (rc || !span) return rc;
        // 最后 min(rows, span) 行各自拥有不同槽位，未覆盖的旧历史保持有效。
        dilated_conv_history<<<dim3(blocks, min(rows, span)), 128, 0, st>>>(x, hist, width, rows, span, pos, offset);
        return cudaGetLastError();
    }
    dilated_conv<<<(width + 255) / 256, 256, 0, st>>>(x, hist, w, width, taps, dil, rows, pos, offset);
    return cudaGetLastError();
}
// 一个 warp 持有状态矩阵的一列，多行按因果顺序依次更新，验证时可在首行后保存状态。
static __global__ void delta_rows(float *state, const float *q, const float *k, const float *v,
                                  const float *gamma, const float *beta, float *out, float *snap, float *snap1,
                                  int snap_all, int dim, int nk, int nv, int rows, int qk_stride, int v_stride) {
    int h = blockIdx.y, j = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (j >= dim)
        return;
    int off = (h * dim + j) * dim;
    const int slots = (dim + 31 - lane) / 32;
    const size_t snap_stride = (size_t)nv * dim * dim;
    for (int r = 0; r < rows; ++r) {
        const size_t ki = (size_t)r * qk_stride + (h % nk) * dim;
        const size_t vi = (size_t)r * v_stride + h * dim;
        float g = gamma[r * nv + h], dot = 0;
        for (int slot = 0; slot < slots; ++slot) {
            const int i = lane + slot * 32;
            const float z = state[off + i];
            dot += z * k[ki + i];
        }
        for (int d = 16; d; d >>= 1)
            dot += __shfl_xor_sync(~0u, dot, d);
        float delta = beta[r * nv + h] * (v[vi + j] - g * dot);
        float y = 0;
        for (int slot = 0; slot < slots; ++slot) {
            const int i = lane + slot * 32;
            float z = g * (state[off + i]) + delta * k[ki + i];
            state[off + i] = z;
            y += z * q[ki + i];
            if (snap && (snap_all ? r < rows - 1 : r == 0)) {
                float *dst = snap_all ? snap + (size_t)r * snap_stride : snap;
                dst[off + i] = z;
            }
            if (snap1 && r == 1)
                snap1[off + i] = z;
        }
        for (int d = 16; d; d >>= 1)
            y += __shfl_xor_sync(~0u, y, d);
        if (!lane)
            out[((size_t)r * nv + h) * dim + j] = y * rsqrtf(float(dim));
    }
}
// 8 个 lane 的部分和归约（lane 宽度 8，先两两合并再加上最后三级）。
static __device__ __forceinline__ float delta_sum8(const float (&parts)[4]) {
    float sum = (parts[0] + parts[2]) + (parts[1] + parts[3]);
    for (int d = 4; d; d >>= 1) sum += __shfl_xor_sync(~0u, sum, d, 8);
    return sum;
}

// 每个 lane 拥有一个值列的 4 段 4 通道（通道 = 4*lane + 32*u）：8 个 lane 合起来一次读写
// 128 个连续字节，正好 4 个 sector 全用满（逐通道标量读要先发 32 条指令才覆盖同样的字节，
// 每 SM 只有 ~13 个 warp 时全卡在 L1TEX 依赖上）。归约仍在 8 个 lane 内完成。
static __global__ void delta_rows128(float *state, const float *query, const float *key, const float *value,
                                     const float *gamma, const float *beta, float *out, float *snap, float *snap1,
                                     int snap_all, int nk, int nv, int rows, int scale_dim, int qk_stride, int v_stride) {
    constexpr int lanes = 8, items = 128 / lanes, chunks = items / 4;
    const int head = blockIdx.y, lane = threadIdx.x % lanes;
    const int j = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    const int off = (head * 128 + j) * 128 + lane * 4;
    const size_t snap_stride = (size_t)nv * 128 * 128;
    float4 c[chunks];
#pragma unroll
    for (int u = 0; u < chunks; ++u) c[u] = reinterpret_cast<const float4 *>(state + off + 32 * u)[0];
    // 整块 128 列共用一行键和查询：共享内存双缓冲装载当前/下一行，
    // 每行只保留一次 __syncthreads，避免 16 个值列各自重复读全局。
    __shared__ float sk[2][128], sq[2][128];
    const int khbase = (head % nk) * 128;
    auto load_row = [&](int r, int buf) {
        sk[buf][threadIdx.x] = key[(size_t)r * qk_stride + khbase + threadIdx.x];
        sq[buf][threadIdx.x] = query[(size_t)r * qk_stride + khbase + threadIdx.x];
    };
    if (rows > 0) load_row(0, 0);
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
        const int cur = r & 1, nxt = cur ^ 1;
        if (r + 1 < rows) load_row(r + 1, nxt);
        const int vh = r * nv + head;
        const float decay = gamma[vh], gain = beta[vh], v = value[(size_t)r * v_stride + head * 128 + j];
        float4 k[chunks], q[chunks];
        float dots[chunks] = {}, outputs[chunks] = {};
#pragma unroll
        for (int u = 0; u < chunks; ++u) {
            k[u] = reinterpret_cast<const float4 *>(sk[cur] + lane * 4 + 32 * u)[0];
            q[u] = reinterpret_cast<const float4 *>(sq[cur] + lane * 4 + 32 * u)[0];
            dots[u] = c[u].x * k[u].x + c[u].y * k[u].y + c[u].z * k[u].z + c[u].w * k[u].w;
        }
        const float delta = gain * (v - decay * delta_sum8(dots));
#pragma unroll
        for (int u = 0; u < chunks; ++u) {
            c[u].x = fmaf(decay, c[u].x, delta * k[u].x);
            c[u].y = fmaf(decay, c[u].y, delta * k[u].y);
            c[u].z = fmaf(decay, c[u].z, delta * k[u].z);
            c[u].w = fmaf(decay, c[u].w, delta * k[u].w);
            outputs[u] = c[u].x * q[u].x + c[u].y * q[u].y + c[u].z * q[u].z + c[u].w * q[u].w;
        }
        const float y = delta_sum8(outputs);
        // 沿用逐行路径的运行期归一化，避免常量折叠改变末位舍入。
        if (!lane) out[vh * 128 + j] = y * rsqrtf(float(scale_dim));
        if (snap && (snap_all ? r < rows - 1 : r == 0)) {
            float *dst = snap_all ? snap + (size_t)r * snap_stride : snap;
#pragma unroll
            for (int u = 0; u < chunks; ++u) reinterpret_cast<float4 *>(dst + off + 32 * u)[0] = c[u];
        }
        if (snap1 && r == 1) {
#pragma unroll
            for (int u = 0; u < chunks; ++u) reinterpret_cast<float4 *>(snap1 + off + 32 * u)[0] = c[u];
        }
        __syncthreads();
    }
#pragma unroll
    for (int u = 0; u < chunks; ++u) reinterpret_cast<float4 *>(state + off + 32 * u)[0] = c[u];
}
// 长提示列并行路径：每块 64 线程（8 列状态）且限制 8 块/SM，不再用共享
// 内存逐行同步；q/k 由同 head 的线程组广播读取并命中 L1。布局与
// delta_rows128 完全一致，只是取消每行 __syncthreads 并提高驻留 warp 数。
static __global__ void __launch_bounds__(64, 8) delta_rows64(
        float *__restrict__ state, const float *__restrict__ query, const float *__restrict__ key,
        const float *__restrict__ value, const float *__restrict__ gamma, const float *__restrict__ beta,
        float *__restrict__ out, int nk, int nv, int rows, int qk_stride, int v_stride) {
    constexpr int lanes = 8, chunks = 128 / lanes / 4;
    const int head = blockIdx.y, lane = threadIdx.x % lanes;
    const int j = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (j >= 128) return;
    const size_t off = (size_t)(head * 128 + j) * 128 + lane * 4;
    float4 c[chunks];
#pragma unroll
    for (int u = 0; u < chunks; ++u) c[u] = reinterpret_cast<const float4 *>(state + off + 32 * u)[0];
    const size_t khbase = (head % nk) * 128;
    for (int r = 0; r < rows; ++r) {
        const int vh = r * nv + head;
        const float decay = gamma[vh], gain = beta[vh];
        const float v = value[(size_t)r * v_stride + head * 128 + j];
        const float *qr = query + (size_t)r * qk_stride + khbase + lane * 4;
        const float *kr = key + (size_t)r * qk_stride + khbase + lane * 4;
        float4 q[chunks], k[chunks];
        float dots[chunks] = {}, outputs[chunks] = {};
#pragma unroll
        for (int u = 0; u < chunks; ++u) {
            k[u] = reinterpret_cast<const float4 *>(kr + 32 * u)[0];
            q[u] = reinterpret_cast<const float4 *>(qr + 32 * u)[0];
            dots[u] = c[u].x * k[u].x + c[u].y * k[u].y + c[u].z * k[u].z + c[u].w * k[u].w;
        }
        const float delta = gain * (v - decay * delta_sum8(dots));
#pragma unroll
        for (int u = 0; u < chunks; ++u) {
            c[u].x = fmaf(decay, c[u].x, delta * k[u].x);
            c[u].y = fmaf(decay, c[u].y, delta * k[u].y);
            c[u].z = fmaf(decay, c[u].z, delta * k[u].z);
            c[u].w = fmaf(decay, c[u].w, delta * k[u].w);
            outputs[u] = c[u].x * q[u].x + c[u].y * q[u].y + c[u].z * q[u].z + c[u].w * q[u].w;
        }
        const float y = delta_sum8(outputs);
        if (!lane) out[(size_t)vh * 128 + j] = y * rsqrtf(128.0f);
    }
#pragma unroll
    for (int u = 0; u < chunks; ++u) reinterpret_cast<float4 *>(state + off + 32 * u)[0] = c[u];
}
extern "C" int ht_delta_rows(float *s, const float *q, const float *k, const float *v, const float *g,
                             const float *b, float *y, float *snap, float *snap1, int snap_all, int dim, int nk, int nv,
                             int rows, int qk_stride, int v_stride, cudaStream_t st) {
    const dim3 grid((dim + 3) / 4, nv);
    if (dim == 128 && rows > 2 && snap == nullptr && snap1 == nullptr)
        delta_rows64<<<dim3((dim + 7) / 8, nv), 64, 0, st>>>(s, q, k, v, g, b, y, nk, nv, rows, qk_stride, v_stride);
    else if (dim == 128 && (rows > 2 || rows == 1))
        delta_rows128<<<dim3((dim + 15) / 16, nv), 128, 0, st>>>(s, q, k, v, g, b, y, snap, snap1, snap_all, nk, nv, rows, dim, qk_stride, v_stride);
    else delta_rows<<<grid, 128, 0, st>>>(s, q, k, v, g, b, y, snap, snap1, snap_all, dim, nk, nv, rows, qk_stride, v_stride);
    return cudaGetLastError();
}
static __global__ void rope_prefix(float *x, int width, int rd, int heads, const int *pos, float base) {
    int j = threadIdx.x;
    float *p = x + (blockIdx.y * heads + blockIdx.x) * width;
    for (; j < rd / 2; j += blockDim.x) {
        float angle = (*pos + int(blockIdx.y)) * powf(base, -2.f * j / rd);
        float c = cosf(angle), s = sinf(angle), a = p[j], b = p[j + rd / 2];
        p[j] = a * c - b * s;
        p[j + rd / 2] = a * s + b * c;
    }
}
extern "C" int ht_rope_prefix(float *x, int width, int rd, int heads, int rows, const int *pos, float base,
                              cudaStream_t st) {
    rope_prefix<<<dim3(heads, rows), 32, 0, st>>>(x, width, rd, heads, pos, base);
    return cudaGetLastError();
}
// 同一批中的各流使用各自的归一化权重，沿流维重复。
static __global__ void stream_norm(float *out, const float *x, const float *w, int width, int streams,
                                   float eps) {
    int row = blockIdx.x, lane = threadIdx.x;
    x += row * width;
    out += row * width;
    w += (row % streams) * width;
    float sum = 0;
    for (int j = lane; j < width; j += 128)
        sum += x[j] * x[j];
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(~0u, sum, d);
    __shared__ float partial[4];
    if (lane % 32 == 0)
        partial[lane / 32] = sum;
    __syncthreads();
    float inv = rsqrtf((partial[0] + partial[1] + partial[2] + partial[3]) / width + eps);
    for (int j = lane; j < width; j += 128)
        out[j] = x[j] * inv * w[j];
}
// 短批的每个流独占一块。用整块协作读写，并沿用原 128 路平方和的累加顺序。
static __global__ void stream_norm_short(float *out, const float *x, const float *w, int streams, float eps) {
    __shared__ float values[2048], partial[4];
    const int row = blockIdx.x, t = threadIdx.x;
    const float4 v = reinterpret_cast<const float4 *>(x + row * 2048)[t];
    reinterpret_cast<float4 *>(values)[t] = v;
    const float4 weights = reinterpret_cast<const float4 *>(w + (row % streams) * 2048)[t];
    __syncthreads();
    if (t < 128) {
        float sum = 0;
#pragma unroll
        for (int i = t; i < 2048; i += 128) sum += values[i] * values[i];
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(~0u, sum, d);
        if (!(t % 32)) partial[t / 32] = sum;
    }
    __syncthreads();
    const float inv = rsqrtf((partial[0] + partial[1] + partial[2] + partial[3]) / 2048 + eps);
    reinterpret_cast<float4 *>(out + row * 2048)[t] = make_float4(v.x * inv * weights.x, v.y * inv * weights.y,
                                                                 v.z * inv * weights.z, v.w * inv * weights.w);
}
// 非 2048 宽度的小批归一化：按 float4 读写，512 线程分摊平方和，避免
// 128 线程在 4 个 block 上串行 20 轮造成 6us 级延迟。
static __global__ void stream_norm_vec(float *out, const float *x, const float *w, int vectors, int streams,
                                       float eps) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float4 *xv = reinterpret_cast<const float4 *>(x + (size_t)row * vectors * 4);
    float4 *ov = reinterpret_cast<float4 *>(out + (size_t)row * vectors * 4);
    const float4 *wv = reinterpret_cast<const float4 *>(w + (size_t)(row % streams) * vectors * 4);
    float sum = 0;
    for (int j = tid; j < vectors; j += 512) {
        const float4 v = xv[j];
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(~0u, sum, d);
    __shared__ float partial[16];
    if ((tid & 31) == 0) partial[tid / 32] = sum;
    __syncthreads();
    float total = 0;
    for (int i = 0; i < 16; ++i) total += partial[i];
    const float inv = rsqrtf(total / (float)(vectors * 4) + eps);
    for (int j = tid; j < vectors; j += 512) {
        const float4 v = xv[j], ww = wv[j];
        ov[j] = make_float4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);
    }
}
extern "C" int ht_stream_norm(float *out, const float *x, const float *w, int width, int streams, int rows,
                              float eps, cudaStream_t st) {
    if (rows <= 8 && width == 2048 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out)) % 16) == 0)
        stream_norm_short<<<rows, 512, 0, st>>>(out, x, w, streams, eps);
    else if (rows <= 8 && width >= 256 && width % 4 == 0 &&
             ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out)) % 16) == 0)
        stream_norm_vec<<<rows, 512, 0, st>>>(out, x, w, width / 4, streams, eps);
    else stream_norm<<<rows, 128, 0, st>>>(out, x, w, width, streams, eps);
    return cudaGetLastError();
}

// 每个已完成的池写一次均值、加权 RMS 和池起始位置的旋转编码。
static __global__ void pool_keys(const float *raw, float *pool, const float *w, int width, int ratio, int raw_cap,
                                 int rd, float eps, float base, const int *pos) {
    int end = *pos + blockIdx.x + 1;
    if (end % ratio)
        return;
    int start = end - ratio;
    float *out = pool + (size_t)(start / ratio) * width;
    float sum = 0;
    for (int j = threadIdx.x; j < width; j += 32) {
        float v = 0;
        for (int r = start; r < end; ++r)
            v += raw[(size_t)(r % raw_cap) * width + j] / ratio;
        out[j] = v;
        sum += v * v;
    }
    for (int d = 16; d; d >>= 1)
        sum += __shfl_xor_sync(~0u, sum, d);
    float inv = rsqrtf(sum / width + eps);
    for (int j = threadIdx.x; j < width; j += 32)
        out[j] *= inv * w[j];
    __syncwarp();
    for (int j = threadIdx.x; j < rd / 2; j += 32) {
        float a = out[j], b = out[j + rd / 2], angle = start * powf(base, -2.f * j / rd);
        out[j] = a * cosf(angle) - b * sinf(angle);
        out[j + rd / 2] = a * sinf(angle) + b * cosf(angle);
    }
}
extern "C" int ht_pool_keys(const float *raw, float *pool, const float *w, int width, int ratio, int raw_cap, int rd,
                            float eps, float base, const int *pos, int n, cudaStream_t st) {
    pool_keys<<<n, 32, 0, st>>>(raw, pool, w, width, ratio, raw_cap, rd, eps, base, pos);
    return cudaGetLastError();
}
static __global__ void pool_scores(const float *q, const float *k, float *scores, int width, int heads,
                                   int ratio, int cap, int keep, const int *pos) {
    int p = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, t = blockIdx.y,
        n = (*pos + t + 1) / ratio;
    if (p >= n || n <= keep)
        return;
    q += (size_t)t * heads * width;
    k += (size_t)p * width;
    float sum = 0;
    for (int h = 0; h < heads; ++h) {
        float acc = 0;
        for (int j = lane; j < width; j += 32)
            acc += q[h * width + j] * k[j];
        for (int d = 16; d; d >>= 1)
            acc += __shfl_xor_sync(~0u, acc, d);
        sum += fmaxf(0.f, acc);
    }
    if (!lane)
        scores[(size_t)t * cap + p] = sum;
}
// 四个头分别点积、截断到非负再求和。每块复用八行查询和 32 个池键，
// 转置后的键让相邻 lane 读取相邻池，同一个查询分量由共享内存广播。
static __global__ void pool_scores_rows(const float *q, const float *k, float *scores, int ratio,
                                        int cap, int keep, const int *pos, int rows) {
    constexpr int width = 128, heads = 4, batch = 8, pools = 32;
    const int first_row = blockIdx.y * batch, first_pool = blockIdx.x * pools;
    const int start = *pos, end = min(first_row + batch, rows);
    const int visible = (start + end) / ratio;
    if (first_pool >= visible || visible <= keep) return;

    __shared__ float queries[batch][heads][width];
    __shared__ float keys[width][pools + 1];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (int i = tid; i < batch * heads * width; i += blockDim.x) {
        const int t = i / (heads * width), offset = i % (heads * width);
        if (first_row + t < end)
            queries[t][offset / width][offset % width] = q[(size_t)first_row * heads * width + i];
    }
    for (int i = tid; i < pools * width; i += blockDim.x) {
        const int p = i / width, j = i % width;
        if (first_pool + p < visible) keys[j][p] = k[(size_t)first_pool * width + i];
    }
    __syncthreads();

    const int t = first_row + warp, p = first_pool + lane;
    const int n = (start + t + 1) / ratio;
    if (t >= end || n <= keep || p >= n) return;
    float acc[heads] = {};
#pragma unroll 8
    for (int j = 0; j < width; ++j) {
        const float key = keys[j][lane];
#pragma unroll
        for (int h = 0; h < heads; ++h) acc[h] += queries[warp][h][j] * key;
    }
    float sum = 0;
    for (int h = 0; h < heads; ++h) sum += fmaxf(0.f, acc[h]);
    scores[(size_t)t * cap + p] = sum;
}
static __global__ void select_pools(float *scores, int *ids, int cap, int keep, int ratio, const int *pos) {
    int t = blockIdx.x, n = (*pos + t + 1) / ratio;
    ids += (size_t)t * keep;
    scores += (size_t)t * cap;
    if (n <= keep) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            ids[i] = i;
        return;
    }
    __shared__ int winners[4];
    for (int j = 0; j < keep; ++j) {
        int best = INT_MAX;
        float peak = -CUDART_INF_F;
        for (int i = threadIdx.x; i < n; i += 128)
            if (scores[i] > peak) {
                peak = scores[i];
                best = i;
            }
        for (int d = 16; d; d >>= 1) {
            int b = __shfl_xor_sync(~0u, best, d);
            float v = __shfl_xor_sync(~0u, peak, d);
            if (v > peak || (v == peak && b < best)) {
                best = b;
                peak = v;
            }
        }
        if (threadIdx.x % 32 == 0)
            winners[threadIdx.x / 32] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            best = winners[0];
            for (int i = 1; i < 4; ++i) {
                int b = winners[i];
                if (b < n &&
                    (best >= n || scores[b] > scores[best] || (scores[b] == scores[best] && b < best)))
                    best = b;
            }
            ids[j] = best;
            scores[best] = -CUDART_INF_F;
        }
        __syncthreads();
    }
}
// 中等上下文的池分数可整行放进一个线程块。稳定排序在同分时保留池的时间顺序。
template<int per_thread>
static __global__ void sort_pools(const float *scores, int *ids, int cap, int keep, int ratio,
                                  const int *pos) {
    using Sort = cub::BlockRadixSort<float, 128, per_thread, int>;
    __shared__ typename Sort::TempStorage scratch;
    const int t = blockIdx.x, n = (*pos + t + 1) / ratio;
    ids += (size_t)t * keep;
    if (n <= keep) {
        for (int j = threadIdx.x; j < n; j += blockDim.x)
            ids[j] = j;
        return;
    }
    float keys[per_thread];
    int indices[per_thread];
    for (int j = 0; j < per_thread; ++j) {
        int p = threadIdx.x * per_thread + j;
        indices[j] = p;
        keys[j] = p < n ? scores[(size_t)t * cap + p] : -CUDART_INF_F;
    }
    Sort(scratch).SortDescending(keys, indices);
    for (int j = 0; j < per_thread; ++j) {
        int p = threadIdx.x * per_thread + j;
        if (p < keep)
            ids[p] = indices[j];
    }
}
// 先按分数的高位找出包含第 keep 名的桶，只有桶过大时才细分下一字节。
// 分数是多个非负值之和，其 FP32 位模式按无符号整数比较即可保持顺序。
static __global__ void select_pool_prefix(const float *scores, int *ids, int cap, int keep,
                                         int ratio, const int *pos) {
    constexpr int threads = 256, items = 4, limit = threads * items;
    using Sort = cub::BlockRadixSort<float, threads, items, int>;
    __shared__ union { unsigned hist[threads]; typename Sort::TempStorage sort; } tmp;
    __shared__ int candidates[limit];
    __shared__ unsigned prefix, mask;
    __shared__ int above, equal, total;
    const int tid = threadIdx.x, row = blockIdx.x, n = (*pos + row + 1) / ratio;
    scores += (size_t)row * cap;
    ids += (size_t)row * keep;
    if (n <= keep) {
        for (int i = tid; i < n; i += threads) ids[i] = i;
        return;
    }
    if (!tid) { prefix = mask = 0; above = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        tmp.hist[tid] = 0;
        __syncthreads();
        const unsigned bits = prefix, filter = mask;
        for (int i = tid; i < n; i += threads) {
            const unsigned key = __float_as_uint(scores[i]);
            if ((key & filter) == bits) atomicAdd(&tmp.hist[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        if (!tid) {
            int bucket = 255;
            while (above + tmp.hist[bucket] < keep) above += tmp.hist[bucket--];
            prefix |= (unsigned)bucket << shift;
            mask |= 255u << shift;
            equal = min((int)tmp.hist[bucket], limit - above);
            total = above + tmp.hist[bucket];
        }
        __syncthreads();
        if (total <= limit) break;
    }
    // 按池编号递增收集；阈值桶全同分时，只保留最早的并列项。
    int written = 0, ties = 0;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage scan;
    for (int first = 0; first < n; first += threads) {
        const int i = first + tid;
        const unsigned key = i < n ? (__float_as_uint(scores[i]) & mask) : 0;
        int take = i < n && key >= prefix;
        if (total > limit) {
            const int tie = i < n && key == prefix;
            int rank, count;
            Scan(scan).ExclusiveSum(tie, rank, count);
            __syncthreads();
            if (tie && ties + rank >= equal) take = 0;
            ties += count;
        }
        int rank, count;
        Scan(scan).ExclusiveSum(take, rank, count);
        __syncthreads();
        if (take) candidates[written + rank] = i;
        written += count;
    }
    __syncthreads();
    float keys[items];
    int index[items];
    for (int j = 0; j < items; ++j) {
        const int i = tid * items + j;
        index[j] = i < written ? candidates[i] : -1;
        keys[j] = i < written ? scores[index[j]] : -CUDART_INF_F;
    }
    Sort(tmp.sort).SortDescending(keys, index);
    for (int j = 0; j < items; ++j) {
        const int i = tid * items + j;
        if (i < keep) ids[i] = index[j];
    }
}
// 对应 llama.cpp 的 ggml_top_k。一个片段以后的候选至少已有 keep 个前驱，
// 可在归并前丢弃。相邻片段始终左片在前，稳定排序保留同分时的时间顺序。
static constexpr int pool_tile = 1024;
extern "C" size_t ht_pool_workspace(int cap, int keep, int rows) {
    if (cap < 2048 || keep > pool_tile / 2) return 0;
    const size_t size = 2 * (size_t)rows * ((cap + pool_tile - 1) / pool_tile) * keep;
    // 单块排序无需暂存；中等长度的预填充最多用 4 MiB 分批计算点积。
    // 用量随 cap 单调增长，使按全容量预留的空间也能容纳任意裁剪前缀。
    if (cap <= 4096) return rows >= 128 ? min(size, (size_t)1024 * 1024) : 0;
    return size;
}

template<bool Merge>
static __global__ void pool_top_tiles(const float *scores, const int *previous, int *out,
                                      int cap, int keep, int ratio, const int *pos, int groups) {
    constexpr int items = pool_tile / 128;
    using Sort = cub::BlockRadixSort<float, 128, items, int>;
    __shared__ typename Sort::TempStorage scratch;
    const int row = blockIdx.y, group = blockIdx.x, n = (*pos + row + 1) / ratio;
    out += ((size_t)row * gridDim.x + group) * keep;
    if (n <= keep) {
        if (gridDim.x == 1) for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = i;
        return;
    }
    scores += (size_t)row * cap;
    float keys[items];
    int ids[items];
    for (int j = 0; j < items; ++j) {
        const int lane = threadIdx.x * items + j;
        int id = group * pool_tile + lane;
        if constexpr (Merge) {
            const int offset = 2 * group * keep + lane;
            id = lane < 2 * keep && offset < groups * keep ? previous[(size_t)row * groups * keep + offset] : -1;
        }
        ids[j] = id >= 0 && id < n ? id : -1;
        keys[j] = ids[j] >= 0 ? scores[id] : -CUDART_INF_F;
    }
    Sort(scratch).SortDescending(keys, ids);
    for (int j = 0; j < items; ++j) {
        const int lane = threadIdx.x * items + j;
        if (lane < keep) out[lane] = ids[j];
    }
}
// 每个头独立完成点积和正部截断；尚未组成完整池的历史由注意力单独处理。
static __global__ void fold_pool_scores(const float *dots, float *scores, const int *pos, int first,
                                        int heads, int ratio, int cap, int keep) {
    const int pool = blockIdx.x * blockDim.x + threadIdx.x, row = first + blockIdx.y;
    const int visible = (*pos + row + 1) / ratio;
    if (pool >= visible || visible <= keep) return;
    float sum = 0;
    for (int h = 0; h < heads; ++h)
        sum += fmaxf(0.f, dots[((size_t)blockIdx.y * heads + h) * cap + pool]);
    scores[(size_t)row * cap + pool] = sum;
}

static int pool_scores_gemm(cublasHandle_t handle, const float *q, const float *k, float *scores,
                            int width, int heads, int ratio, int cap, int keep, const int *pos,
                            int rows, float *scratch, int batch, cudaStream_t stream) {
    // 将查询头展平为矩阵列；严格 FP32 保留原点积精度，防止相近候选受 TF32 舍入影响。
    const float one = 1.f, zero = 0.f;
    for (int first = 0; first < rows; first += batch) {
        const int count = min(batch, rows - first);
        const auto rc = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                     cap, count * heads, width, &one, k, CUDA_R_32F, width,
                                     q + (size_t)first * heads * width, CUDA_R_32F, width,
                                     &zero, scratch, CUDA_R_32F, cap, CUBLAS_COMPUTE_32F_PEDANTIC,
                                     CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) return rc;
        fold_pool_scores<<<dim3((cap + 127) / 128, count), 128, 0, stream>>>(
            scratch, scores, pos, first, heads, ratio, cap, keep);
        const auto err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int ht_select_pools(const float *q, const float *k, float *scores, int *ids, int width, int heads,
                               int ratio, int cap, int keep, const int *pos, int rows, int *work, cublasHandle_t dense, cudaStream_t st) {
    // GEMM 和排序在同一流上依次使用暂存区；小批次继续按行计算。
    const int batch = dense && work && rows >= 128 ?
        min((size_t)rows, ht_pool_workspace(cap, keep, rows) / ((size_t)heads * cap)) : 0;
    if (batch >= 16) {
        const int rc = pool_scores_gemm(dense, q, k, scores, width, heads, ratio, cap, keep, pos,
                                       rows, reinterpret_cast<float *>(work), batch, st);
        if (rc) return rc;
    } else if (width == 128 && heads == 4 && rows >= 8)
        pool_scores_rows<<<dim3((cap + 31) / 32, (rows + 7) / 8), 256, 0, st>>>(
            q, k, scores, ratio, cap, keep, pos, rows);
    else
        pool_scores<<<dim3((cap + 3) / 4, rows), 128, 0, st>>>(q, k, scores, width, heads, ratio, cap, keep, pos);
    int rc = cudaGetLastError();
    if (rc)
        return rc;
    if (rows >= 128 && cap > 2048 && keep <= pool_tile / 2)
        select_pool_prefix<<<rows, 256, 0, st>>>(scores, ids, cap, keep, ratio, pos);
    else if (cap <= 1024)
        sort_pools<8><<<rows, 128, 0, st>>>(scores, ids, cap, keep, ratio, pos);
    else if (cap <= 2048)
        sort_pools<16><<<rows, 128, 0, st>>>(scores, ids, cap, keep, ratio, pos);
    else if (cap <= 4096)
        sort_pools<32><<<rows, 128, 0, st>>>(scores, ids, cap, keep, ratio, pos);
    else if (work) {
        int groups = (cap + pool_tile - 1) / pool_tile;
        int *next = work + (size_t)rows * groups * keep;
        pool_top_tiles<false><<<dim3(groups, rows), 128, 0, st>>>(scores, nullptr, work, cap, keep, ratio, pos, groups);
        while (groups > 1) {
            if ((rc = cudaGetLastError())) return rc;
            const int pairs = (groups + 1) / 2;
            pool_top_tiles<true><<<dim3(pairs, rows), 128, 0, st>>>(scores, work, pairs == 1 ? ids : next,
                                                                     cap, keep, ratio, pos, groups);
            int *swap = work; work = next; next = swap;
            groups = pairs;
        }
    } else
        select_pools<<<rows, 128, 0, st>>>(scores, ids, cap, keep, ratio, pos);
    return cudaGetLastError();
}
