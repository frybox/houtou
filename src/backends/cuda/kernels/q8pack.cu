// q8_0 稠密矩阵的紧凑权重重排与配套点积/门控 kernel。
//
// 原始 GGUF q8_0 行内是 34 字节一块（f16 比例 + 32 个 int8），比例夹在
// 量化字节之间，读取比例时会让 4 个 lane 的 8 字节访问跨越 sector。重排
// 后每行拆成 [qs: cols 字节][scales: 2*blocks 字节]，与图内激活的紧凑布局
// 完全一致：既可以用对齐的 16 字节向量载入权重和激活，也可以在同一个
// kernel 里复用激活布局而不改变任何整数量化值。
#include "common.cuh"

namespace {
__device__ __forceinline__ float pk_f16(const unsigned char *p) {
    unsigned short h;
    memcpy(&h, p, 2);
    return __half2float(__ushort_as_half(h));
}
__device__ __forceinline__ int pk_dp4a(int a, int b, int c) { return wk_dp4a(a, b, c); }
// 一次性重排：每行一个 block，256 线程覆盖该行所有 32 元素块。
__global__ void q8_pack_kernel(const unsigned char *raw, unsigned char *out, int cols, int rows) {
    const int blocks = cols / 32;
    const int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned char *src = raw + (size_t)row * blocks * 34;
    unsigned char *dst = out + (size_t)row * (size_t)(cols + 2 * blocks);
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        // qs 在原始块里从第 2 字节开始，块跨度 34，按 16 位对齐读取再拼成
        // 32 位写入，避免非对齐 4 字节载入。
        const unsigned char *s = src + 34 * b + 2;
        unsigned int *d = reinterpret_cast<unsigned int *>(dst + 32 * b);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned int h = (unsigned int)s[2 * i] | ((unsigned int)s[2 * i + 1] << 8);
            if ((i & 1) == 0) d[i >> 1] = h;
            else d[i >> 1] |= h << 16;
        }
        out[(size_t)row * (cols + 2 * blocks) + (size_t)cols + 2 * b] = src[34 * b];
        out[(size_t)row * (cols + 2 * blocks) + (size_t)cols + 2 * b + 1] = src[34 * b + 1];
    }
}
// 与 mmvq.cu 中 quantize_q8_plane 相同的激活量化与紧凑布局。
__device__ __forceinline__ void quant_plane_pk(const float *x, unsigned char *out, int blocks, int b) {
    const int lane = threadIdx.x % 32;
    if (b >= blocks) return;
    const float v = x[(size_t)b * 32 + lane];
    float peak = fabsf(v);
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float scale = peak > 0 ? peak / 127.f : 1.f;
    const float z = v * (peak > 0 ? 1.f / scale : 0.f);
    out[(size_t)b * 32 + lane] = (unsigned char)max(-128, min(127, (int)(z + (z >= 0 ? 0.5f : -0.5f))));
    if (!lane) wk_store_scale(out + (size_t)blocks * 32 + 2 * b, scale);
}
struct Q8ProjectionP {
    const unsigned char *weights;
    const float *input;
    float *output;
    int rows;
};
struct Q8GroupP {
    Q8ProjectionP matrix[6];
    int first[6], source[6];
    const float *input[6];
};
__global__ void quantize_q8_group_p(Q8GroupP group, unsigned char *q, int stride, int blocks, int tokens) {
    quant_plane_pk(group.input[blockIdx.y / tokens] + (size_t)(blockIdx.y % tokens) * blocks * 32,
                   q + (size_t)blockIdx.y * stride, blocks, blockIdx.x * 4 + threadIdx.x / 32);
}
// 权重与激活都按紧凑布局读取：每块 32 个 int8 由 2 个 lane 各读 16 字节
//（uint4），一个 warp 一次铺 16 个块；块内两个 lane 先用 width=2 归约，
// 再沿 warp 做全宽度归约。整数点积与原始布局逐位一致，仅浮点累加树按块
// 的并行粒度重排。
template<int Tokens, int Warps, int Rows>
__global__ void q8_packed_dot(Q8GroupP group, const unsigned char *q, int cols, int stride, int count) {
    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int local = warp / Warps, sub = warp % Warps;
    int i = count - 1;
    while (i > 0 && blockIdx.x < group.first[i]) --i;
    const Q8ProjectionP &m = group.matrix[i];
    const int block = blockIdx.x - group.first[i];
    const int row = block * Rows + local;
    const bool valid = local < Rows && row < m.rows;
    const int blocks = cols / 32;
    const unsigned char *src = q + ((size_t)group.source[i] * (size_t)gridDim.y + blockIdx.y) * Tokens * stride;
    const unsigned char *wrow = m.weights + (size_t)(valid ? row : 0) * (size_t)(cols + 2 * blocks);
    const int part = lane & 1, lane_blk = lane >> 1;
    float acc[Tokens] = {};
    for (int base = 0; base < blocks; base += 16 * Warps) {
        const int b = base + sub * 16 + lane_blk;
        const bool live = valid && b < blocks;
        int dot[Tokens] = {};
        float sc[Tokens] = {};
        if (live) {
            const float dw = pk_f16(wrow + cols + 2 * b);
            const uint4 wv = reinterpret_cast<const uint4 *>(wrow + 32 * b)[part];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const unsigned char *a = src + (size_t)t * stride;
                sc[t] = dw * pk_f16(a + (size_t)blocks * 32 + 2 * b);
                const uint4 av = reinterpret_cast<const uint4 *>(a + 32 * b)[part];
                int d = pk_dp4a(wv.x, av.x, 0);
                d = pk_dp4a(wv.y, av.y, d);
                d = pk_dp4a(wv.z, av.z, d);
                d = pk_dp4a(wv.w, av.w, d);
                dot[t] = d;
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            int d = dot[t];
            d += __shfl_down_sync(0xffffffffu, d, 1, 2);
            if (live && part == 0) acc[t] = __fadd_rn(acc[t], __fmul_rn(sc[t], (float)d));
        }
    }
    __shared__ float partial[Rows][Warps][Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        for (int d = 16; d; d >>= 1) acc[t] += __shfl_down_sync(0xffffffffu, acc[t], d);
        if (lane == 0 && local < Rows) partial[local][sub][t] = acc[t];
    }
    __syncthreads();
    if (tid < Rows * Tokens) {
        const int r = tid % Rows, t = tid / Rows;
        const int outrow = (blockIdx.x - group.first[i]) * Rows + r;
        if (r < Rows && outrow < m.rows) {
            float sum = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) sum += partial[r][w][t];
            m.output[(size_t)t * m.rows + outrow] = sum;
        }
    }
    (void)tid;
}
template<int Tokens, int Warps, int Rows>
static void launch_packed_dot(const Q8GroupP &group, const unsigned char *q, int cols, int stride, int grid, int batches, int count, cudaStream_t stream) {
    q8_packed_dot<Tokens, Warps, Rows><<<dim3(grid, batches), Rows * Warps * 32, 0, stream>>>(group, q, cols, stride, count);
}
template<int Tokens>
static int dispatch_packed(Q8GroupP &group, int count, int cols, int blocks, unsigned char *q, int stride, int tokens, cudaStream_t stream) {
    int total_rows = 0;
    for (int i = 0; i < count; ++i) total_rows = min(1025, total_rows + min(group.matrix[i].rows, 1025));
    int warps, rows_per_block;
    if (cols >= 8192) { warps = 8; rows_per_block = 1; }
    else if (cols >= 1024) { warps = 4; rows_per_block = 1; }
    else { warps = 1; rows_per_block = 4; }
    (void)total_rows;
    int inputs = 0, grid = 0;
    for (int i = 0; i < count; ++i) {
        const Q8ProjectionP &m = group.matrix[i];
        if (m.rows <= 0) return cudaErrorInvalidValue;
        int src = 0;
        while (src < inputs && group.input[src] != m.input) ++src;
        if (src == inputs) group.input[inputs++] = m.input;
        group.source[i] = src;
        group.matrix[i] = m;
        group.first[i] = grid;
        grid += (m.rows + rows_per_block - 1) / rows_per_block;
    }
    quantize_q8_group_p<<<dim3((blocks + 3) / 4, inputs * tokens), 128, 0, stream>>>(group, q, stride, blocks, tokens);
    int rc = cudaGetLastError();
    if (rc) return rc;
    const int batches = 1;
    if (warps == 8) launch_packed_dot<Tokens, 8, 1>(group, q, cols, stride, grid, batches, count, stream);
    else if (warps == 4) launch_packed_dot<Tokens, 4, 1>(group, q, cols, stride, grid, batches, count, stream);
    else launch_packed_dot<Tokens, 1, 4>(group, q, cols, stride, grid, batches, count, stream);
    return cudaGetLastError();
}
} // namespace

extern "C" int wk_q8_pack(const unsigned char *raw, unsigned char *out, int cols, int rows, cudaStream_t stream) {
    if (!raw || !out || cols <= 0 || cols % 256 != 0 || rows <= 0) return cudaErrorInvalidValue;
    q8_pack_kernel<<<rows, 256, 0, stream>>>(raw, out, cols, rows);
    return cudaGetLastError();
}
extern "C" int wk_graph_q8_packed_group(const Q8ProjectionP *matrices, int count, int cols, unsigned char *q,
                                        int tokens, cudaStream_t stream) {
    if (count < 1 || count > 6 || cols < 256 || cols % 256 != 0 || tokens < 1 || tokens > 2)
        return cudaErrorInvalidValue;
    Q8GroupP group{};
    for (int i = 0; i < count; ++i) group.matrix[i] = matrices[i];
    const int blocks = cols / 32, stride = (blocks * 34 + 7) & ~7;
    if (tokens == 1) return dispatch_packed<1>(group, count, cols, blocks, q, stride, tokens, stream);
    return dispatch_packed<2>(group, count, cols, blocks, q, stride, tokens, stream);
}
extern "C" int wk_graph_q8_packed(const unsigned char *w, const float *x, float *out, int cols, int rows,
                                  unsigned char *q, int tokens, cudaStream_t stream) {
    const Q8ProjectionP m{w, x, out, rows};
    return wk_graph_q8_packed_group(&m, 1, cols, q, tokens, stream);
}
// 激活已经由上游（norm/silu/rmsnorm+swiglu）写进紧凑布局，直接跑点积。
extern "C" int wk_graph_q8_packed_pretok(const unsigned char *w, const unsigned char *q, float *out,
                                         int cols, int rows, int stride, int tokens, cudaStream_t stream) {
    if (!w || !q || !out || cols < 256 || cols % 256 != 0 || rows <= 0 || tokens < 1 || tokens > 2)
        return cudaErrorInvalidValue;
    Q8GroupP group{};
    group.matrix[0] = Q8ProjectionP{w, nullptr, out, rows};
    group.first[0] = 0; group.source[0] = 0; group.input[0] = nullptr;
    const int tokens_dummy = tokens;
    int warps, rows_per_block;
    if (cols >= 8192) { warps = 8; rows_per_block = 1; }
    else if (cols >= 1024) { warps = 4; rows_per_block = 1; }
    else { warps = 1; rows_per_block = 4; }
    const int grid = (rows + rows_per_block - 1) / rows_per_block;
    // 直接复用点积 kernel，但 group.source 偏移需要为 0 且 source 乘 token stride
    // 正确：上面 group.input 为 nullptr、source=0；下面按 tokens 分派。
    if (tokens == 1) {
        if (warps == 8) launch_packed_dot<1, 8, 1>(group, q, cols, stride, grid, 1, 1, stream);
        else if (warps == 4) launch_packed_dot<1, 4, 1>(group, q, cols, stride, grid, 1, 1, stream);
        else launch_packed_dot<1, 1, 4>(group, q, cols, stride, grid, 1, 1, stream);
    } else {
        if (warps == 8) launch_packed_dot<2, 8, 1>(group, q, cols, stride, grid, 1, 1, stream);
        else if (warps == 4) launch_packed_dot<2, 4, 1>(group, q, cols, stride, grid, 1, 1, stream);
        else launch_packed_dot<2, 1, 4>(group, q, cols, stride, grid, 1, 1, stream);
    }
    (void)tokens_dummy;
    return cudaGetLastError();
}
// 紧凑权重版门控投影（cols=256，权重每行 qs 256B + scales 16B）。
template<int Tokens>
static __global__ void q8_gate_mean_packed(const unsigned char *weights, const unsigned char *q,
                                           const float *x, float *out, int width) {
    constexpr int Channels = 2;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int s = warp / Channels, c = warp % Channels, j = blockIdx.x * Channels + c;
    const bool live = j < width;
    const int b = lane / 4, part = lane % 4;
    const unsigned char *wrow = weights + ((size_t)s * width + (live ? j : 0)) * 272;
    const uint2 wv = reinterpret_cast<const uint2 *>(wrow + 32 * b)[part];
    const float dw = pk_f16(wrow + 256 + 2 * b);
    __shared__ float gates[Tokens][4][Channels];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const unsigned char *a = q + 272 * t;
        const uint2 v = reinterpret_cast<const uint2 *>(a)[lane];
        int dot = pk_dp4a(wv.y, v.y, pk_dp4a(wv.x, v.x, 0));
        dot += __shfl_down_sync(~0u, dot, 2, 4);
        dot += __shfl_down_sync(~0u, dot, 1, 4);
        float sum = dw * pk_f16(a + 256 + 2 * b) * dot;
        for (int d = 16; d >= 4; d >>= 1) sum += __shfl_down_sync(~0u, sum, d);
        if (!lane) gates[t][s][c] = 1.f / (1.f + expf(-sum));
    }
    __syncthreads();
    if (threadIdx.x < Channels && blockIdx.x * Channels + threadIdx.x < width) {
        const int channel = blockIdx.x * Channels + threadIdx.x;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sum = fmaf(x[((size_t)t * 4 + i) * width + channel], gates[t][i][threadIdx.x], sum);
            out[t * width + channel] = sum * .25f;
        }
    }
}
extern "C" int wk_project_q8_gate_mean_packed(const unsigned char *w, const unsigned char *q, const float *x,
                                              float *out, int width, int tokens, cudaStream_t stream) {
    if (!w || !q || !x || !out || width <= 0) return cudaErrorInvalidValue;
    const int blocks = (width + 1) / 2;
    if (tokens == 1) q8_gate_mean_packed<1><<<blocks, 256, 0, stream>>>(w, q, x, out, width);
    else if (tokens == 2) q8_gate_mean_packed<2><<<blocks, 256, 0, stream>>>(w, q, x, out, width);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
// stream_norm_short 的融合版本：前 2048 宽归一化输出 f32，同时把结果量化
// 成 q8_0 紧凑布局（qs 834? 实际原行 2048 字节 + 128 字节 scales）。
__global__ void stream_norm_q8_short(float *out, unsigned char *q, const float *x, const float *w,
                                     int streams, int qstride, float eps) {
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
    const float4 o = make_float4(v.x * inv * weights.x, v.y * inv * weights.y,
                                 v.z * inv * weights.z, v.w * inv * weights.w);
    reinterpret_cast<float4 *>(out + row * 2048)[t] = o;
    // 每 8 个线程对应一个 32 元素块；保持归一化浮点结果逐位一致后再量化。
    const int lane = t % 32;
    const int group = lane / 8;             // warp 内第几个 32 元素块
    float peak = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float scale = peak > 0 ? peak / 127.f : 1.f;
    const float inv_s = peak > 0 ? 1.f / scale : 0.f;
    const float vals[4] = {o.x, o.y, o.z, o.w};
    unsigned char qb[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const float z = vals[qi] * inv_s;
        qb[qi] = (unsigned char)max(-128, min(127, (int)(z + (z >= 0 ? 0.5f : -0.5f))));
    }
    const int stream = row % streams, token = row / streams;
    unsigned char *qrow = q + (size_t)token * qstride;
    const int base = stream * 2048 + t * 4;
    qrow[base + 0] = qb[0]; qrow[base + 1] = qb[1]; qrow[base + 2] = qb[2]; qrow[base + 3] = qb[3];
    if ((lane & 7) == 0) {
        const int block = stream * 64 + (t >> 3);
        wk_store_scale(qrow + 8192 + 2 * block, scale);
    }
    (void)group;
}
extern "C" int wk_stream_norm_q8(const float *x, const float *w, float *out, unsigned char *q,
                                 int streams, int qstride, float eps, int rows, cudaStream_t stream) {
    if (streams != 4 || rows <= 0 || rows > 8 || qstride < 8704) return cudaErrorInvalidValue;
    stream_norm_q8_short<<<rows, 512, 0, stream>>>(out, q, x, w, streams, qstride, eps);
    return cudaGetLastError();
}

// 在 4 流 2048 宽 RMSNorm 之前先做一次 gated residual 注入：
// dst += gain * sigmoid(gate * factor) * y，随后归一化并输出 f32 与 q8_0 紧凑激活。
// 与 stream_norm_q8_short 的归约/量化顺序完全一致，只是输入行先就地更新。
__global__ void stream_norm_q8_inject_short(float *out, unsigned char *q, float *res,
                                            const float *y, const float *gate, const float *w,
                                            int streams, int qstride, float eps, float factor, float gain) {
    __shared__ float values[2048], partial[4];
    const int row = blockIdx.x, t = threadIdx.x;
    const int token = row / streams, stream = row % streams;
    float4 v = reinterpret_cast<const float4 *>(res + row * 2048)[t];
    const float4 yv = reinterpret_cast<const float4 *>(y + token * 2048)[t];
    const float sig = 1.f / (1.f + expf(-(gate[token * streams + stream] * factor)));
    const float a = gain * sig;
    v.x += a * yv.x;
    v.y += a * yv.y;
    v.z += a * yv.z;
    v.w += a * yv.w;
    reinterpret_cast<float4 *>(res + row * 2048)[t] = v;
    reinterpret_cast<float4 *>(values)[t] = v;
    const float4 weights = reinterpret_cast<const float4 *>(w + stream * 2048)[t];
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
    const float4 o = make_float4(v.x * inv * weights.x, v.y * inv * weights.y,
                                 v.z * inv * weights.z, v.w * inv * weights.w);
    reinterpret_cast<float4 *>(out + row * 2048)[t] = o;
    const int lane = t % 32;
    float peak = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float scale = peak > 0 ? peak / 127.f : 1.f;
    const float inv_s = peak > 0 ? 1.f / scale : 0.f;
    const float vals[4] = {o.x, o.y, o.z, o.w};
    unsigned char qb[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
        const float z = vals[qi] * inv_s;
        qb[qi] = (unsigned char)max(-128, min(127, (int)(z + (z >= 0 ? 0.5f : -0.5f))));
    }
    unsigned char *qrow = q + (size_t)token * qstride;
    const int base = stream * 2048 + t * 4;
    qrow[base + 0] = qb[0]; qrow[base + 1] = qb[1]; qrow[base + 2] = qb[2]; qrow[base + 3] = qb[3];
    if ((lane & 7) == 0) {
        const int block = stream * 64 + (t >> 3);
        wk_store_scale(qrow + 8192 + 2 * block, scale);
    }
}
extern "C" int wk_stream_norm_q8_inject(float *res, const float *y, const float *gate, const float *w,
                                        float *out, unsigned char *q, int streams, int qstride, float eps,
                                        float factor, float gain, int rows, cudaStream_t stream) {
    if (streams != 4 || rows <= 0 || rows > 8 || qstride < 8704) return cudaErrorInvalidValue;
    stream_norm_q8_inject_short<<<rows, 512, 0, stream>>>(out, q, res, y, gate, w, streams, qstride, eps,
                                                          factor, gain);
    return cudaGetLastError();
}

// SiLU(gate)*up 后直接量化成紧凑 q8_0，供 shared 专家 down 投影消费。
__global__ void swiglu_q8_kernel(const float *gate, const float *up, unsigned char *q, int width, int qstride) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int blocks = width / 32;
    const int rows_per_block = blockDim.x / 32;
    for (int b = warp; b < blocks; b += rows_per_block) {
        const int j = b * 32 + lane;
        const float g = gate[(size_t)row * width + j];
        const float s = __fdiv_rn(g, __fadd_rn(1.f, expf(-g)));
        const float val = __fmul_rn(s, up[(size_t)row * width + j]);
        float peak = fabsf(val);
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
        const float sc = peak > 0 ? peak / 127.f : 1.f;
        const float z = val * (peak > 0 ? 1.f / sc : 0.f);
        q[(size_t)row * qstride + b * 32 + lane] =
            (unsigned char)max(-128, min(127, (int)(z + (z >= 0 ? 0.5f : -0.5f))));
        if (!lane) wk_store_scale(q + (size_t)row * qstride + width + 2 * b, sc);
    }
}
extern "C" int wk_swiglu_q8(const float *gate, const float *up, unsigned char *q, int width, int tokens,
                            int qstride, cudaStream_t stream) {
    if (!gate || !up || !q || width <= 0 || width % 32 || tokens <= 0 || qstride < width + width / 16)
        return cudaErrorInvalidValue;
    swiglu_q8_kernel<<<tokens, 512, 0, stream>>>(gate, up, q, width, qstride);
    return cudaGetLastError();
}

