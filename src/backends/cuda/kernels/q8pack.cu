// q8_0 稠密矩阵的紧凑权重重排与配套点积/门控 kernel。
//
// 原始 GGUF q8_0 行内是 34 字节一块（f16 比例 + 32 个 int8），比例夹在
// 量化字节之间，读取比例时会让 4 个 lane 的 8 字节访问跨越 sector。重排
// 后每行拆成 [qs: cols 字节][scales: 2*blocks 字节]，与图内激活的紧凑布局
// 完全一致：既可以用对齐的 16 字节向量载入权重和激活，也可以在同一个
// kernel 里复用激活布局而不改变任何整数量化值。
#include "common.cuh"
#include "api.h"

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
// cols=256（8 个 32 元素块）专路：每行只要 16 个 lane，一个 warp 同时
// 处理两行并把归约压在半 warp 内完成，避免原 kernel 半 warp 空转。
__global__ void q8_packed_dot_256(const unsigned char *w, const unsigned char *q, float *out, int rows) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int half = lane >> 4, sub = lane & 15;
    const int row = blockIdx.x * (blockDim.x >> 4) + warp * 2 + half;
    if (row >= rows) return;
    const unsigned char *wrow = w + (size_t)row * 272;
    const int block = sub >> 1, part = sub & 1;
    const uint4 wv = reinterpret_cast<const uint4 *>(wrow + 32 * block)[part];
    const uint4 av = reinterpret_cast<const uint4 *>(q + 32 * block)[part];
    int d = pk_dp4a(wv.x, av.x, 0);
    d = pk_dp4a(wv.y, av.y, d);
    d = pk_dp4a(wv.z, av.z, d);
    d = pk_dp4a(wv.w, av.w, d);
    float sum = pk_f16(wrow + 256 + 2 * block) * pk_f16(q + 256 + 2 * block) * (float)d;
    for (int off = 8; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off, 16);
    if (sub == 0) out[row] = sum;
}
// 单 token 专用版：与通用 q8_packed_dot 的归约顺序逐位一致（每行 Warps 个
// warp、sub 循环步长 16*Warps、shared 内按 warp 升序相加），但去掉数组和
// 通用参数路径，寄存器更少、小块并行度更高。
template<int Warps, int Rows>
__global__ void q8_packed_dot_t1_single(const unsigned char *w,
                                        const unsigned char *q,
                                        float *out, int cols, int rows) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int local = warp / Warps, sub = warp % Warps;
    const int row = blockIdx.x * Rows + local;
    const bool valid = local < Rows && row < rows;
    const int blocks = cols / 32;
    const unsigned char *wrow = w + (size_t)(valid ? row : 0) * (size_t)(cols + 2 * blocks);
    const int part = lane & 1, lane_blk = lane >> 1;
    float acc = 0.0f;
    for (int base = 0; base < blocks; base += 16 * Warps) {
        const int b = base + sub * 16 + lane_blk;
        const bool live = valid && b < blocks;
        int dot = 0;
        float sc = 0.0f;
        if (live) {
            const float dw = pk_f16(wrow + cols + 2 * b);
            const uint4 wv = reinterpret_cast<const uint4 *>(wrow + 32 * b)[part];
            const uint4 av = reinterpret_cast<const uint4 *>(q + 32 * b)[part];
            sc = dw * pk_f16(q + (size_t)blocks * 32 + 2 * b);
            int d = pk_dp4a(wv.x, av.x, 0);
            d = pk_dp4a(wv.y, av.y, d);
            d = pk_dp4a(wv.z, av.z, d);
            d = pk_dp4a(wv.w, av.w, d);
            dot = d;
        }
        dot += __shfl_down_sync(0xffffffffu, dot, 1, 2);
        if (live && part == 0) acc = __fadd_rn(acc, __fmul_rn(sc, (float)dot));
    }
    __shared__ float partial[Rows][Warps];
#pragma unroll
    for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (lane == 0 && local < Rows) partial[local][sub] = acc;
    __syncthreads();
    if (tid < Rows) {
        const int outrow = blockIdx.x * Rows + tid;
        if (outrow < rows) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < Warps; ++i) sum += partial[tid][i];
            out[outrow] = sum;
        }
    }
}
// 多矩阵分组单 token 版：每个块仍按原逻辑只算一行，归约顺序不变。
template<int Warps, int Rows>
__global__ void q8_packed_dot_t1_group(Q8GroupP group, const unsigned char *q, int cols, int stride, int count) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int local = warp / Warps, sub = warp % Warps;
    int i = count - 1;
    while (i > 0 && blockIdx.x < group.first[i]) --i;
    const Q8ProjectionP &m = group.matrix[i];
    const int block = blockIdx.x - group.first[i];
    const int row = block * Rows + local;
    const bool valid = local < Rows && row < m.rows;
    const int blocks = cols / 32;
    const unsigned char *src = q + (size_t)group.source[i] * (size_t)stride;
    const unsigned char *wrow = m.weights + (size_t)(valid ? row : 0) * (size_t)(cols + 2 * blocks);
    const int part = lane & 1, lane_blk = lane >> 1;
    float acc = 0.0f;
    for (int base = 0; base < blocks; base += 16 * Warps) {
        const int b = base + sub * 16 + lane_blk;
        const bool live = valid && b < blocks;
        int dot = 0;
        float sc = 0.0f;
        if (live) {
            const float dw = pk_f16(wrow + cols + 2 * b);
            const uint4 wv = reinterpret_cast<const uint4 *>(wrow + 32 * b)[part];
            const uint4 av = reinterpret_cast<const uint4 *>(src + 32 * b)[part];
            sc = dw * pk_f16(src + (size_t)blocks * 32 + 2 * b);
            int d = pk_dp4a(wv.x, av.x, 0);
            d = pk_dp4a(wv.y, av.y, d);
            d = pk_dp4a(wv.z, av.z, d);
            d = pk_dp4a(wv.w, av.w, d);
            dot = d;
        }
        dot += __shfl_down_sync(0xffffffffu, dot, 1, 2);
        if (live && part == 0) acc = __fadd_rn(acc, __fmul_rn(sc, (float)dot));
    }
    __shared__ float partial[Rows][Warps];
#pragma unroll
    for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (lane == 0 && local < Rows) partial[local][sub] = acc;
    __syncthreads();
    if (tid < Rows) {
        const int outrow = block * Rows + tid;
        if (outrow < m.rows) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < Warps; ++j) sum += partial[tid][j];
            m.output[outrow] = sum;
        }
    }
}
template<int Tokens, int Warps, int Rows>
static void launch_packed_dot(const Q8GroupP &group, const unsigned char *q, int cols, int stride, int grid, int batches, int count, cudaStream_t stream) {
    q8_packed_dot<Tokens, Warps, Rows><<<dim3(grid, batches), Rows * Warps * 32, 0, stream>>>(group, q, cols, stride, count);
}
template<int Tokens>
static int dispatch_packed(Q8GroupP &group, int count, int cols, int blocks, unsigned char *q, int stride, int tokens, cudaStream_t stream) {
    int inputs = 0;
    for (int i = 0; i < count; ++i) {
        const Q8ProjectionP &m = group.matrix[i];
        if (m.rows <= 0) return cudaErrorInvalidValue;
        int src = 0;
        while (src < inputs && group.input[src] != m.input) ++src;
        if (src == inputs) group.input[inputs++] = m.input;
        group.source[i] = src;
        group.matrix[i] = m;
    }
    quantize_q8_group_p<<<dim3((blocks + 3) / 4, inputs * tokens), 128, 0, stream>>>(group, q, stride, blocks, tokens);
    int rc = cudaGetLastError();
    if (rc) return rc;
    if (cols == 256 && count == 1 && tokens == 1) {
        const Q8ProjectionP &m = group.matrix[0];
        q8_packed_dot_256<<<(m.rows + 15) / 16, 256, 0, stream>>>(m.weights, q, m.output, m.rows);
        return cudaGetLastError();
    }
    if (tokens == 1) {
        const int warps = cols >= 1024 ? 4 : 1;
        const int rows_per_block = cols >= 1024 ? 1 : 4;
        if (count == 1) {
            const Q8ProjectionP &m = group.matrix[0];
            const int grid = (m.rows + rows_per_block - 1) / rows_per_block;
            if (warps == 4)
                q8_packed_dot_t1_single<4, 1><<<grid, 4 * 32, 0, stream>>>(m.weights, q, m.output, cols, m.rows);
            else
                q8_packed_dot_t1_single<1, 4><<<grid, 4 * 32, 0, stream>>>(m.weights, q, m.output, cols, m.rows);
        } else {
            int grid = 0;
            for (int i = 0; i < count; ++i) {
                group.first[i] = grid;
                grid += (group.matrix[i].rows + rows_per_block - 1) / rows_per_block;
            }
            if (warps == 4)
                q8_packed_dot_t1_group<4, 1><<<grid, 4 * 32, 0, stream>>>(group, q, cols, stride, count);
            else
                q8_packed_dot_t1_group<1, 4><<<grid, 4 * 32, 0, stream>>>(group, q, cols, stride, count);
        }
        return cudaGetLastError();
    }
    int warps, rows_per_block;
    if (cols >= 1024) { warps = 4; rows_per_block = 1; }
    else { warps = 1; rows_per_block = 4; }
    int grid = 0;
    for (int i = 0; i < count; ++i) {
        group.first[i] = grid;
        grid += (group.matrix[i].rows + rows_per_block - 1) / rows_per_block;
    }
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
// 原地重排：原始 q8_0 与紧凑布局每行字节数相同（cols + cols/16），
// 先把整行读到共享内存，再写回紧凑布局，不需要第二份显存。
__global__ void q8_pack_inplace_kernel(unsigned char *data, int cols, int rows) {
    extern __shared__ uint4 raw_vec[];
    unsigned char *raw = reinterpret_cast<unsigned char *>(raw_vec);
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int blocks = cols / 32;
    const int rowbytes = cols + 2 * blocks;
    unsigned char *rp = data + (size_t)row * (size_t)rowbytes;
    // rowbytes = cols + cols/16 = 272 * (cols/256)，总是 16 的倍数；
    // 用 uint4 合并复制整行进共享内存，再按连续字节写回 qs 区（线程
    // 相邻写相邻字节），最后写 scales。
    const uint4 *src = reinterpret_cast<const uint4 *>(rp);
    uint4 *dst = reinterpret_cast<uint4 *>(raw);
    const int nvec = rowbytes / 16;
    for (int i = threadIdx.x; i < nvec; i += blockDim.x) dst[i] = src[i];
    __syncthreads();
    for (int idx = threadIdx.x; idx < cols; idx += blockDim.x) {
        const int b = idx >> 5;
        rp[idx] = raw[(size_t)34 * b + 2 + (idx & 31)];
    }
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        rp[cols + 2 * b] = raw[(size_t)34 * b];
        rp[cols + 2 * b + 1] = raw[(size_t)34 * b + 1];
    }
}
extern "C" int wk_q8_pack_inplace(unsigned char *data, int cols, int rows, cudaStream_t stream) {
    if (!data || cols <= 0 || cols % 256 != 0 || rows <= 0) return cudaErrorInvalidValue;
    const size_t rowbytes = (size_t)cols + (size_t)(cols / 16);
    if (rowbytes > 48u * 1024u) return cudaErrorInvalidValue;
    q8_pack_inplace_kernel<<<rows, 256, rowbytes, stream>>>(data, cols, rows);
    return cudaGetLastError();
}
extern "C" int wk_graph_q8_packed_group(const Q8ProjectionP *matrices, int count, int cols, unsigned char *q,
                                        int tokens, cudaStream_t stream) {
    if (count < 1 || count > 6 || cols < 256 || cols % 256 != 0 || tokens < 1 || tokens > 8)
        return cudaErrorInvalidValue;
    Q8GroupP group{};
    for (int i = 0; i < count; ++i) group.matrix[i] = matrices[i];
    const int blocks = cols / 32, stride = (blocks * 34 + 7) & ~7;
    switch (tokens) {
        case 1: return dispatch_packed<1>(group, count, cols, blocks, q, stride, tokens, stream);
        case 2: return dispatch_packed<2>(group, count, cols, blocks, q, stride, tokens, stream);
        case 3: return dispatch_packed<3>(group, count, cols, blocks, q, stride, tokens, stream);
        case 4: return dispatch_packed<4>(group, count, cols, blocks, q, stride, tokens, stream);
        case 5: return dispatch_packed<5>(group, count, cols, blocks, q, stride, tokens, stream);
        case 6: return dispatch_packed<6>(group, count, cols, blocks, q, stride, tokens, stream);
        case 7: return dispatch_packed<7>(group, count, cols, blocks, q, stride, tokens, stream);
        default: return dispatch_packed<8>(group, count, cols, blocks, q, stride, tokens, stream);
    }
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
    if (cols == 256 && tokens == 1) {
        q8_packed_dot_256<<<(rows + 15) / 16, 256, 0, stream>>>(w, q, out, rows);
        return cudaGetLastError();
    }
    if (tokens == 1) {
        const int warps = cols >= 8192 ? 8 : (cols >= 1024 ? 4 : 1);
        const int rows_per_block = cols >= 1024 ? 1 : 4;
        const int grid = (rows + rows_per_block - 1) / rows_per_block;
        if (warps == 8)
            q8_packed_dot_t1_single<8, 1><<<grid, 8 * 32, 0, stream>>>(w, q, out, cols, rows);
        else if (warps == 4)
            q8_packed_dot_t1_single<4, 1><<<grid, 4 * 32, 0, stream>>>(w, q, out, cols, rows);
        else
            q8_packed_dot_t1_single<1, 4><<<grid, 4 * 32, 0, stream>>>(w, q, out, cols, rows);
        return cudaGetLastError();
    }
    int warps, rows_per_block;
    if (cols >= 8192) { warps = 8; rows_per_block = 1; }
    else if (cols >= 1024) { warps = 4; rows_per_block = 1; }
    else { warps = 1; rows_per_block = 4; }
    const int grid = (rows + rows_per_block - 1) / rows_per_block;
    if (warps == 8) launch_packed_dot<2, 8, 1>(group, q, cols, stride, grid, 1, 1, stream);
    else if (warps == 4) launch_packed_dot<2, 4, 1>(group, q, cols, stride, grid, 1, 1, stream);
    else launch_packed_dot<2, 1, 4>(group, q, cols, stride, grid, 1, 1, stream);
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

// ---------------------------------------------------------------------------
// Q6_K 稠密权重（cols=2048）原地重排为行内 SoA，总字节数不变（1680）。
// 布局按 warp 内 (b, h, which) 的 32-bit 访问做转置，使所有 ql/qh 载入
// 都落在不同 bank（无 bank conflict）：
//   ql:    W = (k4*4 + (h*2+which))*8 + b         words 0..255
//   qh:    W = (k4*2 + h)*8 + b                   words 256..383
//   scales: b*16 + off                            bytes 1536..1663
//   d:      b*2                                    bytes 1664..1679
// 解码 kernel 用持久块把激活转置只做一次，再循环处理多组 8 行。
// ---------------------------------------------------------------------------
__global__ void q6k_soa_pack_kernel(unsigned char *data, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ unsigned char sm[];
    unsigned char *rp = data + (size_t)row * 1680;
    // 原始块跨度 210 字节（非 4 字节对齐），按 uint16 拷进 212 字节对齐槽，
    // 之后重排读取可直接做对齐的 32-bit 共享内存访存。
    const unsigned short *src = reinterpret_cast<const unsigned short *>(rp);
    for (int i = threadIdx.x; i < 840; i += blockDim.x) {
        const int b = i / 105, off = i - b * 105;
        reinterpret_cast<unsigned short *>(sm + b * 212)[off] = src[b * 105 + off];
    }
    __syncthreads();
    const unsigned int *smw = reinterpret_cast<const unsigned int *>(sm);
    unsigned int *dst = reinterpret_cast<unsigned int *>(rp);
    for (int w = threadIdx.x; w < 256; w += blockDim.x) {
        const int b = w & 7, group = (w >> 3) & 3, k4 = w >> 5;
        const int h = group >> 1, which = group & 1;
        const int src_word = h * 16 + which * 8 + k4;
        dst[w] = smw[b * 53 + src_word];
    }
    for (int w = threadIdx.x; w < 128; w += blockDim.x) {
        const int b = w & 7, h = (w >> 3) & 1, k4 = w >> 4;
        const int src_word = 32 + h * 8 + k4;
        dst[256 + w] = smw[b * 53 + src_word];
    }
    for (int w = threadIdx.x; w < 32; w += blockDim.x) {
        const int b = w >> 2, j = w & 3;
        dst[384 + w] = smw[b * 53 + 48 + j];
    }
    if (threadIdx.x < 8) {
        const int b = threadIdx.x;
        rp[1664 + 2 * b] = sm[b * 212 + 208];
        rp[1664 + 2 * b + 1] = sm[b * 212 + 209];
    }
}

static int q6k_grid(int rows) {
    const int batches = (rows + 7) / 8;
    int sms = wk_gpu_sm_count();
    if (sms <= 0) sms = 30;
    const int cap = sms * 6;
    return batches < cap ? batches : cap;
}

template <int WARPS>
__global__ void q6k_soa_dot_kernel(const unsigned char *__restrict__ w,
                                   const unsigned char *__restrict__ xq,
                                   float *__restrict__ out, int rows) {
    constexpr int ACTW = 2080, ROWB = 1680;
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nthreads = WARPS * 32;
    unsigned int *actt = reinterpret_cast<unsigned int *>(smem);
    float *actd = reinterpret_cast<float *>(smem + 2048);
    unsigned char *rows_sm = smem + ACTW;
    // 激活一次转置到按 (ki, part, b) 排布的 qs 视图（对齐、无 bank 冲突）。
    unsigned int *raw = reinterpret_cast<unsigned int *>(rows_sm);
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int i = tid + pass * nthreads;
        if (i < 584) raw[i] = reinterpret_cast<const unsigned int *>(xq)[i];
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * nthreads;
        if (idx < 512) {
            const int b = idx & 7, part = (idx >> 3) & 3, ki = idx >> 5;
            actt[idx] = raw[b * 73 + 1 + part * 16 + ki];
        }
    }
    if (tid < 8) actd[tid] = __uint_as_float(raw[tid * 73]);
    __syncthreads();
    const int batches = (rows + WARPS - 1) / WARPS;
    for (int batch = blockIdx.x; batch < batches; batch += gridDim.x) {
        const int row = batch * WARPS + warp;
        unsigned char *sbuf = rows_sm + warp * ROWB;
        if (row < rows) {
            const uint4 *vs = reinterpret_cast<const uint4 *>(w + (size_t)row * ROWB);
            uint4 *vd = reinterpret_cast<uint4 *>(sbuf);
#pragma unroll
            for (int i = lane; i < 105; i += 32) vd[i] = vs[i];
        }
        __syncwarp();
        if (row >= rows) continue;
        const int part = lane & 3, h = part >> 1, hi = part & 1, ql_shift = hi ? 4 : 0;
        const int b = lane >> 2;
        const unsigned int *ql = reinterpret_cast<const unsigned int *>(sbuf);
        const unsigned int *qh = reinterpret_cast<const unsigned int *>(sbuf + 1024);
        const float dw = pk_f16(sbuf + 1664 + b * 2);
        const int qh_shift = 4 * hi;
        int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
            const unsigned int qh4 = qh[k4 * 16 + h * 8 + b];
            const unsigned int ql4_0 = ql[k4 * 32 + (h * 2) * 8 + b];
            const unsigned int ql4_1 = ql[k4 * 32 + (h * 2 + 1) * 8 + b];
            const unsigned int a4_0 = actt[k4 * 32 + part * 8 + b];
            const unsigned int a4_1 = actt[(k4 + 8) * 32 + part * 8 + b];
            const unsigned int val0 = ((ql4_0 >> ql_shift) & 0x0f0f0f0fu) |
                                      (((qh4 >> qh_shift) & 0x03030303u) << 4);
            const unsigned int val1 = ((ql4_1 >> ql_shift) & 0x0f0f0f0fu) |
                                      (((qh4 >> (qh_shift + 2)) & 0x03030303u) << 4);
            const int wv0 = (int)(((val0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int wv1 = (int)(((val1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            if (k4 < 4) {
                lo0 = wk_dp4a(wv0, (int)a4_0, lo0);
                lo1 = wk_dp4a(wv1, (int)a4_1, lo1);
            } else {
                hi0 = wk_dp4a(wv0, (int)a4_0, hi0);
                hi1 = wk_dp4a(wv1, (int)a4_1, hi1);
            }
        }
        const uint32_t scw = *reinterpret_cast<const uint32_t *>(sbuf + 1536 + b * 16 + 4 * part);
        const signed char *sc = reinterpret_cast<const signed char *>(&scw);
        int isum = lo0 * (int)sc[0] + hi0 * (int)sc[1] + lo1 * (int)sc[2] + hi1 * (int)sc[3];
        isum += __shfl_down_sync(0xffffffffu, isum, 2, 4);
        isum += __shfl_down_sync(0xffffffffu, isum, 1, 4);
        float blk = 0.0f;
        const float dy = actd[b];
        if (part == 0)
            blk = __fmul_rn(__fmul_rn(dw, dy), (float)isum);
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float bi = __shfl_sync(0xffffffffu, blk, 4 * i);
            acc = __fadd_rn(acc, bi);
        }
        if (lane == 0) out[row] = acc;
    }
}

// 两个 token 共用一次权重读取：权重行只搬进共享内存一次，两个激活各自算点积。
// 与单 token 内核逐 token 的累加顺序与归约树完全相同。
template <int WARPS, int TOK>
__global__ void q6k_soa_dot_kernel_toks(const unsigned char *__restrict__ w,
                                        const unsigned char *__restrict__ xq,
                                        float *__restrict__ out, int rows) {
    constexpr int ACTW = 2080, ROWB = 1680;
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nthreads = WARPS * 32;
    unsigned int *actt[TOK];
    float *actd[TOK];
#pragma unroll
    for (int t = 0; t < TOK; ++t) {
        actt[t] = reinterpret_cast<unsigned int *>(smem + t * ACTW);
        actd[t] = reinterpret_cast<float *>(smem + t * ACTW + 2048);
    }
    unsigned char *rows_sm = smem + TOK * ACTW;
    unsigned int *raw = reinterpret_cast<unsigned int *>(rows_sm);
    for (int i = tid; i < TOK * 584; i += nthreads)
        raw[i] = reinterpret_cast<const unsigned int *>(xq)[i];
    __syncthreads();
    for (int idx = tid; idx < TOK * 512; idx += nthreads) {
        const int t = idx >> 9, local = idx & 511;
        const int b = local & 7, part = (local >> 3) & 3, ki = local >> 5;
        actt[t][local] = raw[t * 584 + b * 73 + 1 + part * 16 + ki];
    }
    if (tid < TOK * 8) {
        const int t = tid >> 3, b = tid & 7;
        actd[t][b] = __uint_as_float(raw[t * 584 + b * 73]);
    }
    __syncthreads();
    const int batches = (rows + WARPS - 1) / WARPS;
    for (int batch = blockIdx.x; batch < batches; batch += gridDim.x) {
        const int row = batch * WARPS + warp;
        unsigned char *sbuf = rows_sm + warp * ROWB;
        if (row < rows) {
            const uint4 *vs = reinterpret_cast<const uint4 *>(w + (size_t)row * ROWB);
            uint4 *vd = reinterpret_cast<uint4 *>(sbuf);
#pragma unroll
            for (int i = lane; i < 105; i += 32) vd[i] = vs[i];
        }
        __syncwarp();
        if (row >= rows) continue;
        const int part = lane & 3, h = part >> 1, hi = part & 1, ql_shift = hi ? 4 : 0;
        const int b = lane >> 2;
        const unsigned int *ql = reinterpret_cast<const unsigned int *>(sbuf);
        const unsigned int *qh = reinterpret_cast<const unsigned int *>(sbuf + 1024);
        const float dw = pk_f16(sbuf + 1664 + b * 2);
        const int qh_shift = 4 * hi;
        int lo0[TOK] = {}, hi0[TOK] = {}, lo1[TOK] = {}, hi1[TOK] = {};
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
            const unsigned int qh4 = qh[k4 * 16 + h * 8 + b];
            const unsigned int ql4_0 = ql[k4 * 32 + (h * 2) * 8 + b];
            const unsigned int ql4_1 = ql[k4 * 32 + (h * 2 + 1) * 8 + b];
            const unsigned int val0 = ((ql4_0 >> ql_shift) & 0x0f0f0f0fu) |
                                      (((qh4 >> qh_shift) & 0x03030303u) << 4);
            const unsigned int val1 = ((ql4_1 >> ql_shift) & 0x0f0f0f0fu) |
                                      (((qh4 >> (qh_shift + 2)) & 0x03030303u) << 4);
            const int wv0 = (int)(((val0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int wv1 = (int)(((val1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
#pragma unroll
            for (int t = 0; t < TOK; ++t) {
                const unsigned int a4_0 = actt[t][k4 * 32 + part * 8 + b];
                const unsigned int a4_1 = actt[t][(k4 + 8) * 32 + part * 8 + b];
                if (k4 < 4) {
                    lo0[t] = wk_dp4a(wv0, (int)a4_0, lo0[t]);
                    lo1[t] = wk_dp4a(wv1, (int)a4_1, lo1[t]);
                } else {
                    hi0[t] = wk_dp4a(wv0, (int)a4_0, hi0[t]);
                    hi1[t] = wk_dp4a(wv1, (int)a4_1, hi1[t]);
                }
            }
        }
        const uint32_t scw = *reinterpret_cast<const uint32_t *>(sbuf + 1536 + b * 16 + 4 * part);
        const signed char *sc = reinterpret_cast<const signed char *>(&scw);
        float blk[TOK] = {};
#pragma unroll
        for (int t = 0; t < TOK; ++t) {
            int isum = lo0[t] * (int)sc[0] + hi0[t] * (int)sc[1] + lo1[t] * (int)sc[2] + hi1[t] * (int)sc[3];
            isum += __shfl_down_sync(0xffffffffu, isum, 2, 4);
            isum += __shfl_down_sync(0xffffffffu, isum, 1, 4);
            if (part == 0)
                blk[t] = __fmul_rn(__fmul_rn(dw, actd[t][b]), (float)isum);
        }
        float acc[TOK] = {};
#pragma unroll
        for (int t = 0; t < TOK; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float bi = __shfl_sync(0xffffffffu, blk[t], 4 * i);
                acc[t] = __fadd_rn(acc[t], bi);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < TOK; ++t) out[(size_t)t * rows + row] = acc[t];
        }
    }
}
extern "C" int wk_launch_q6k_soa_f32_tokens(const unsigned char *w, const float *x, float *out,
                                            int rows, int cols, unsigned char *q, int tokens,
                                            cudaStream_t stream) {
    if (!w || !x || !out || !q || cols != 2048 || rows <= 0 || tokens <= 0) return cudaErrorInvalidValue;
    int rc = wk_launch_quantize_q8_K(x, q, tokens * (cols / 256), stream);
    if (rc) return rc;
    const size_t qstride = (size_t)(cols / 256) * 292;
    if (tokens == 1) {
        const size_t shmem = 2080 + 8 * 1680;
        q6k_soa_dot_kernel<8><<<q6k_grid(rows), 256, shmem, stream>>>(w, q, out, rows);
        return cudaGetLastError();
    }
    if (tokens >= 2 && tokens <= 5) {
        const size_t shmem = (size_t)tokens * 2080 + 8 * 1680;
        switch (tokens) {
        case 2: q6k_soa_dot_kernel_toks<8, 2><<<q6k_grid(rows), 256, shmem, stream>>>(w, q, out, rows); break;
        case 3: q6k_soa_dot_kernel_toks<8, 3><<<q6k_grid(rows), 256, shmem, stream>>>(w, q, out, rows); break;
        case 4: q6k_soa_dot_kernel_toks<8, 4><<<q6k_grid(rows), 256, shmem, stream>>>(w, q, out, rows); break;
        default: q6k_soa_dot_kernel_toks<8, 5><<<q6k_grid(rows), 256, shmem, stream>>>(w, q, out, rows); break;
        }
        return cudaGetLastError();
    }
    const size_t shmem = 2080 + 8 * 1680;
    for (int t = 0; t < tokens; ++t) {
        q6k_soa_dot_kernel<8><<<q6k_grid(rows), 256, shmem, stream>>>(
            w, q + (size_t)t * qstride, out + (size_t)t * rows, rows);
        rc = cudaGetLastError();
        if (rc) return rc;
    }
    return cudaGetLastError();
}

extern "C" int wk_q6k_soa_pack_inplace(unsigned char *data, int cols, int rows, cudaStream_t stream) {
    if (!data || cols != 2048 || rows <= 0) return cudaErrorInvalidValue;
    q6k_soa_pack_kernel<<<rows, 128, 8 * 212, stream>>>(data, rows);
    return cudaGetLastError();
}
extern "C" int wk_launch_q6k_soa_f32(const unsigned char *w, const float *x, float *out,
                                     int rows, int cols, unsigned char *q, cudaStream_t stream) {
    if (!w || !x || !out || !q || cols != 2048 || rows <= 0) return cudaErrorInvalidValue;
    int rc = wk_launch_quantize_q8_K(x, q, cols / 256, stream);
    if (rc) return rc;
    const size_t shmem = 2080 + 8 * 1680;
    q6k_soa_dot_kernel<8><<<q6k_grid(rows), 256, shmem, stream>>>(w, q, out, rows);
    return cudaGetLastError();
}
extern "C" int wk_graph_q6k_soa_group(const unsigned char *const *ws, float *const *outs, const int *rows,
                                      int count, int cols, const float *x, unsigned char *q, cudaStream_t stream) {
    if (!ws || !outs || !rows || !x || !q || cols != 2048 || count < 1 || count > 6) return cudaErrorInvalidValue;
    int rc = wk_launch_quantize_q8_K(x, q, cols / 256, stream);
    if (rc) return rc;
    const size_t shmem = 2080 + 8 * 1680;
    for (int i = 0; i < count; ++i) {
        if (rows[i] <= 0) return cudaErrorInvalidValue;
        q6k_soa_dot_kernel<8><<<q6k_grid(rows[i]), 256, shmem, stream>>>(ws[i], q, outs[i], rows[i]);
        rc = cudaGetLastError();
        if (rc) return rc;
    }
    return cudaGetLastError();
}

