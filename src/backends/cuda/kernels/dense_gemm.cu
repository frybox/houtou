#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <mma.h>
#include "api.h"
#include "k_group.cuh"

// 句柄与工作区属于录图会话；显式工作区避免 cuBLAS 在捕获期间分配临时内存。
extern "C" int wk_dense_create(cublasHandle_t *handle, cudaStream_t stream, void *work, size_t bytes) {
    cublasStatus_t rc = cublasCreate(handle);
    if (rc == CUBLAS_STATUS_SUCCESS) rc = cublasSetStream(*handle, stream);
    if (rc == CUBLAS_STATUS_SUCCESS) rc = cublasSetWorkspace(*handle, work, bytes);
    if (rc != CUBLAS_STATUS_SUCCESS) return rc;
    // 预热：首次 cublasGemmEx 会惰性加载库内核（实测 ~230 ms，且发生在
    // 预填充计时窗口内）。在创建句柄时跑一次极小 BF16 GEMM 把加载成本
    // 移到模型装载阶段。失败不影响后续（只跳过预热）。
    void *a = nullptr, *b = nullptr, *d = nullptr;
    const size_t small = 32 * 32 * 2;
    if (cudaMalloc(&a, small) == cudaSuccess && cudaMalloc(&b, small) == cudaSuccess &&
        cudaMalloc(&d, 32 * 32 * 4) == cudaSuccess) {
        const float alpha = 1.f, beta = 0.f;
        cublasGemmEx(*handle, CUBLAS_OP_T, CUBLAS_OP_N, 32, 32, 32, &alpha,
                     a, CUDA_R_16BF, 32, b, CUDA_R_16BF, 32, &beta,
                     d, CUDA_R_32F, 32, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (stream) cudaStreamSynchronize(stream);
    }
    if (a) cudaFree(a);
    if (b) cudaFree(b);
    if (d) cudaFree(d);
    return rc;
}
extern "C" void wk_dense_destroy(cublasHandle_t handle) { cublasDestroy(handle); }

// FP32 投影保留输入尾数；路由分数接近时舍入到 TF32 会影响专家选择。
extern "C" int wk_dense_project_f32(cublasHandle_t handle, const float *weights, const float *input,
                                    float *output, int cols, int rows, int tokens) {
    const float one = 1.f, zero = 0.f;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, cols, &one,
                        weights, CUDA_R_32F, cols, input, CUDA_R_32F, cols, &zero,
                        output, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
}

static __global__ void dense_input(const float *x, __nv_bfloat16 *dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(x[i]);
}

// 每线程读取四个 FP32 通道，以两对 BF16 一次写回；舍入方式与标量路径相同。
struct alignas(8) DenseInput4 { __nv_bfloat162 lo, hi; };
static __global__ void dense_input4(const float4 *x, DenseInput4 *dst, size_t vectors) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    const float4 v = x[i];
    dst[i] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
}

template<int Kind>
static __global__ void dense_weights(const unsigned char *w, __nv_bfloat162 *dst, size_t count, size_t capacity) {
    const size_t pair = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= count / 2) {
        if (pair < capacity / 2) dst[pair] = __float2bfloat162_rn(0.f);
        return;
    }
    constexpr int width = Kind == WK_TT_Q8_0 ? 32 : 256;
    const int j = 2 * (pair % (width / 2));
    constexpr int bytes = Kind == WK_TT_Q8_0 ? 34 : Kind == WK_TT_Q6_K ? 210 : 144;
    const unsigned char *block = w + (pair / (width / 2)) * bytes;
    if constexpr (Kind == WK_TT_Q6_K) {
        // 两个相邻元素共用 16 元素分组比例，解包复用整数 MMA 的规范布局。
        const unsigned word = wk_k_word<WK_TT_Q6_K>(block, j / 32, (j % 32) & ~3) >> (8 * (j % 4));
        const int lo = (signed char)word, hi = (signed char)(word >> 8);
        const float scale = wk_f16_at(block, 208) * wk_k_scale16<WK_TT_Q6_K>(block, j / 16);
        dst[pair] = __floats2bfloat162_rn(lo * scale, hi * scale);
    } else if constexpr (Kind == WK_TT_Q4_K) {
        // 对应 dequantize_row_q4_K，每 32 个值共用比例和最小值。
        unsigned char sc, mn;
        wk_get_scale_min_k4(j / 32, block + 4, &sc, &mn);
        const int shift = 4 * ((j / 32) % 2);
        const auto *q = block + 16 + (j / 64) * 32 + j % 32;
        const float d = wk_f16_at(block, 0) * sc, m = wk_f16_at(block, 2) * mn;
        dst[pair] = __floats2bfloat162_rn(d * ((q[0] >> shift) & 15) - m, d * ((q[1] >> shift) & 15) - m);
    } else {
        const int lo = (signed char)block[2 + j];
        const int hi = (signed char)block[3 + j];
        const float scale = wk_f16_at(block, 0);
        dst[pair] = __floats2bfloat162_rn(lo * scale, hi * scale);
    }
}

#ifndef WK_CUDA_TURING
// 每块计算 64×64 个输出。四个 warp 共用输入和权重的 K 分片，
// 两个操作数各载入一个片段后，可在四次 MMA 中复用。
static __global__ void short_bf16_gemm(const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                                       float *out, int cols, int stride, int rows, int tokens) {
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __nv_bfloat16 xs[64][40], ws[64][40];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * 64, token = blockIdx.y * 64;
    const int tx = (warp / 2) * 32, wr = (warp % 2) * 32;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2][2];
    for (auto &pair : acc) for (auto &f : pair) wm::fill_fragment(f, 0.f);
    for (int k = 0; k < cols; k += 32) {
        for (int i = threadIdx.x; i < 64 * 4; i += blockDim.x) {
            const int r = i / 4, c = (i % 4) * 8;
            *reinterpret_cast<uint4 *>(&xs[r][c]) = token + r < tokens && k + c < cols ?
                *reinterpret_cast<const uint4 *>(input + (size_t)(token + r) * cols + k + c) : uint4{};
            *reinterpret_cast<uint4 *>(&ws[r][c]) = row + r < rows && k + c < cols ?
                *reinterpret_cast<const uint4 *>(weights + (size_t)(row + r) * cols + k + c) : uint4{};
        }
        __syncthreads();
#pragma unroll
        for (int sub = 0; sub < 32; sub += 16) {
            wm::fragment<wm::matrix_b, 16, 16, 16, __nv_bfloat16, wm::col_major> w[2];
            for (int j = 0; j < 2; ++j) wm::load_matrix_sync(w[j], &ws[wr + 16*j][sub], 40);
            for (int i = 0; i < 2; ++i) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __nv_bfloat16, wm::row_major> x;
                wm::load_matrix_sync(x, &xs[tx + 16*i][sub], 40);
                for (int j = 0; j < 2; ++j) wm::mma_sync(acc[i][j], x, w[j], acc[i][j]);
            }
        }
        __syncthreads();
    }
    __shared__ __align__(32) float tail[4][256];
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
        const int t = token + tx + 16*i, r = row + wr + 16*j;
        if (t >= tokens || r >= rows) continue;
        if (t + 16 <= tokens) wm::store_matrix_sync(out + (size_t)t * stride + r, acc[i][j], stride, wm::mem_row_major);
        else {
            wm::store_matrix_sync(tail[warp], acc[i][j], 16, wm::mem_row_major);
            __syncwarp();
            for (int e = lane; e < (tokens-t)*16; e += 32) out[(size_t)(t+e/16)*stride+r+e%16] = tail[warp][e];
            __syncwarp();
        }
    }
}

#endif

// 展开结果与投影的 BF16 输入布局相同，直发批次可在权重只读期间复用。
extern "C" int wk_dense_expand(const unsigned char *w, __nv_bfloat16 *weights, size_t count, size_t capacity,
                                int kind, cudaStream_t stream) {
    const unsigned blocks = (capacity + 511) / 512;
    auto *pairs = reinterpret_cast<__nv_bfloat162 *>(weights);
    switch (kind) {
        case WK_TT_Q6_K: dense_weights<WK_TT_Q6_K><<<blocks, 256, 0, stream>>>(w, pairs, count, capacity); break;
        case WK_TT_Q8_0: dense_weights<WK_TT_Q8_0><<<blocks, 256, 0, stream>>>(w, pairs, count, capacity); break;
        case WK_TT_Q4_K: dense_weights<WK_TT_Q4_K><<<blocks, 256, 0, stream>>>(w, pairs, count, capacity); break;
        default: return -1;
    }
    return cudaGetLastError();
}

extern "C" int wk_dense_project(cublasHandle_t handle, const unsigned char *w, const float *x, float *out,
                                 int cols, int rows, int tokens, int kind, int tile, int split, __nv_bfloat16 *input,
                                 __nv_bfloat16 *weights, cudaStream_t stream) {
#ifdef WK_CUDA_TURING
    return cudaErrorNotSupported;
#else
    const size_t n = (size_t)tokens * cols;
    if (x && n % 4 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(input) % 8 == 0) {
        dense_input4<<<(n + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float4 *>(x),
                                                            reinterpret_cast<DenseInput4 *>(input), n / 4);
    } else if (x) dense_input<<<(n + 255) / 256, 256, 0, stream>>>(x, input, n);
    if (cudaGetLastError() != cudaSuccess) return -1;
    const float alpha = 1, beta = 0;
    for (int r = 0; r < rows;) {
        const int stride = r < split ? split : rows - split;
        const int remaining = (r < split ? split : rows) - r;
        // BF16 矩阵已经完整可读，宽分段无需沿用临时反量化缓冲的大小限制。
        const bool group_wide = handle && kind == WK_TT_BF16 && cols == 2048 && (tokens == 896 || tokens == 1024) &&
                                remaining >= 8192 && remaining % 512 == 0 && stride % 8 == 0 && wk_gpu_cc() == 809;
        const int nr = group_wide ? remaining : min(tile, remaining);
        float *dst = r < split ? out + r : out + (size_t)tokens * split + (r - split);
        const size_t count = (size_t)nr * cols;
        const __nv_bfloat16 *matrix = weights;
        if (kind == WK_TT_BF16) {
            matrix = reinterpret_cast<const __nv_bfloat16 *>(w) + (size_t)r * cols;
        } else {
            const size_t offset = (size_t)r * cols;
            const size_t bytes = kind == WK_TT_Q8_0 ? offset / 32 * 34 :
                                 offset / 256 * (kind == WK_TT_Q6_K ? 210 : 144);
            if (wk_dense_expand(w + bytes, weights, count, count, kind, stream) != 0) return -1;
        }
        // 行主序 Y=XWᵀ 在列主序库中计算为 Yᵀ=WXᵀ；每块写入所属分段的行跨距。
        if (!handle) {
            short_bf16_gemm<<<dim3((nr + 63) / 64, (tokens + 63) / 64), 128, 0, stream>>>(
                input, matrix, dst, cols, stride, nr, tokens);
            if (cudaGetLastError() != cudaSuccess) return -1;
            r += nr;
            continue;
        }
        // 分组复用整批激活，结果直接写入分段的行跨距。512 列投影的小组可提高并行度。
        const int channels = cols == 512 ? 64 : 512;
        cublasStatus_t rc;
        const bool group_short = (cols == 256 && tokens >= 512 && nr >= 4096) ||
                                 (cols == 512 && (tokens == 896 || tokens == 1024) && nr == 2048);
        if (group_wide || (group_short && nr % channels == 0 && stride % 8 == 0 && wk_gpu_cc() == 809)) {
            rc = cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, channels, tokens, cols,
                                            &alpha, matrix, CUDA_R_16BF, cols, channels * cols,
                                            input, CUDA_R_16BF, cols, 0, &beta, dst, CUDA_R_32F,
                                            stride, channels, nr / channels, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        } else {
            rc = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, nr, tokens, cols, &alpha,
                              matrix, CUDA_R_16BF, cols, input, CUDA_R_16BF, cols, &beta,
                              dst, CUDA_R_32F, stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        if (rc != CUBLAS_STATUS_SUCCESS) return rc;
        r += nr;
    }
    return 0;
#endif
}

// 按 mma.m16n8k16 的片段布局存储只读权重；四个流的同一组通道相邻。
static __global__ void pack_gate_weights(const uint32_t *src, uint2 *dst, int width, int cols) {
    const int total = width * cols;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int chunks = cols / 16;
    const int lane = i % 32, stream = i / 32 % 4, k = i / 128 % chunks;
    const int row = stream * width + i / (128 * chunks) * 8 + lane / 4;
    src += (size_t)row * (cols / 2) + k * 8 + lane % 4;
    dst[i] = make_uint2(src[0], src[4]);
}
extern "C" int wk_pack_gate_weights(const void *src, void *dst, int width, int cols, cudaStream_t stream) {
    const int total = width * cols;
    pack_gate_weights<<<(total + 255) / 256, 256, 0, stream>>>(static_cast<const uint32_t *>(src), static_cast<uint2 *>(dst), width, cols);
    return cudaGetLastError();
}

#ifndef WK_CUDA_TURING
static __device__ __forceinline__ unsigned gate_pair(const float *src) {
    const float2 x = *reinterpret_cast<const float2 *>(src);
    const __nv_bfloat162 v = __floats2bfloat162_rn(x.x, x.y);
    return reinterpret_cast<const unsigned *>(&v)[0];
}
static __global__ void pack_gate_input(const float *src, uint4 *dst, int rows, int chunks) {
    const int total = rows * chunks * 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int lane = i % 32, cols = chunks * 16;
    const int row_tile = i / (chunks * 32), chunk = (i / 32) % chunks;
    const int row = row_tile * 16 + lane / 4, col = chunk * 16 + (lane % 4) * 2;
    const float *p = src + (size_t)row * cols + col;
    dst[i] = make_uint4(gate_pair(p), gate_pair(p + 8*cols), gate_pair(p + 8), gate_pair(p + 8*cols + 8));
}

// 每个 warp 计算 64 行、8 个通道的四组门。每次加载的权重用于四个行片段，
// 最终按原顺序乘以各流输入并求和，省去四组 FP32 门的整批写回与重读。
template<bool Normalize, int Chunks, bool Bf16X = false>
static __global__ void projected_sigmoid_mean(const uint4 *input, const uint2 *weights, const float *x,
                                               float *out, int width, const float *norm, const float *inverse) {
    const int lane = threadIdx.x % 32, tile = blockIdx.x * 4 + threadIdx.x / 32;
    float acc[4][4][4] = {};
#pragma unroll
    for (int k = 0; k < Chunks; ++k) {
        uint4 a[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) a[m] = input[(((blockIdx.y * 4 + m)*Chunks + k)*32) + lane];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint2 b = weights[(((tile*Chunks + k)*4 + s)*32) + lane];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                float *v = acc[m][s];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                    : "r"(a[m].x), "r"(a[m].y), "r"(a[m].z), "r"(a[m].w), "r"(b.x), "r"(b.y));
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = blockIdx.y * 64 + m * 16 + lane / 4 + half * 8;
            const int col = tile * 8 + lane % 4 * 2;
            float2 sum = {};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                float2 v;
                if constexpr (Bf16X) {
                    const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(x) + ((size_t)row * 4 + s) * width + col;
                    v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(p));
                } else {
                    v = *reinterpret_cast<const float2 *>(x + ((size_t)row * 4 + s) * width + col);
                    if constexpr (Normalize) {
                        const float2 w = *reinterpret_cast<const float2 *>(norm + s * width + col);
                        const float inv = inverse[row * 4 + s];
                        v.x = v.x * inv * w.x;
                        v.y = v.y * inv * w.y;
                    }
                }
                sum.x += v.x * (1.f / (1.f + expf(-acc[m][s][2*half])));
                sum.y += v.y * (1.f / (1.f + expf(-acc[m][s][2*half + 1])));
            }
            *reinterpret_cast<float2 *>(out + (size_t)row*width + col) = make_float2(sum.x*.25f, sum.y*.25f);
        }
    }
}
#endif

extern "C" int wk_projected_sigmoid_mean(const float *input, const void *weights, const float *x, float *out,
                                         int rows, int width, int cols, void *tmp, const float *norm, const float *inverse, cudaStream_t stream) {
#ifdef WK_CUDA_TURING
    return cudaErrorNotSupported;
#else
    if (cols <= 0 || cols % 16 != 0 || rows % 64 != 0 || width % 32 != 0) return cudaErrorInvalidValue;
    const int chunks = cols / 16;
    auto *a = static_cast<uint4 *>(tmp);
    const int total = rows * chunks * 2;
    pack_gate_input<<<(total + 255) / 256, 256, 0, stream>>>(input, a, rows, chunks);
    const auto rc = cudaGetLastError();
    if (rc) return rc;
    const dim3 grid(width / 32, rows / 64);
    const auto *w = static_cast<const uint2 *>(weights);
#define WK_PSM_CASE(C) \
    case C: \
        if (norm) projected_sigmoid_mean<true, C><<<grid, 128, 0, stream>>>(a, w, x, out, width, norm, inverse); \
        else projected_sigmoid_mean<false, C><<<grid, 128, 0, stream>>>(a, w, x, out, width, nullptr, nullptr); \
        break;
    switch (chunks) {
        WK_PSM_CASE(16)
        WK_PSM_CASE(20)
        WK_PSM_CASE(32)
        default: return cudaErrorInvalidValue;
    }
#undef WK_PSM_CASE
    return cudaGetLastError();
#endif
}

// 与 projectNorm 共用已归一化到 BF16 的宽行输入：避免再读一遍 FP32 残差流。
extern "C" int wk_projected_sigmoid_mean_bf16(const float *input, const void *weights, const void *x, float *out,
                                              int rows, int width, int cols, void *tmp, cudaStream_t stream) {
#ifdef WK_CUDA_TURING
    return cudaErrorNotSupported;
#else
    if (cols <= 0 || cols % 16 != 0 || rows % 64 != 0 || width % 32 != 0) return cudaErrorInvalidValue;
    const int chunks = cols / 16;
    auto *a = static_cast<uint4 *>(tmp);
    const int total = rows * chunks * 2;
    pack_gate_input<<<(total + 255) / 256, 256, 0, stream>>>(input, a, rows, chunks);
    const auto rc = cudaGetLastError();
    if (rc) return rc;
    const dim3 grid(width / 32, rows / 64);
    const auto *w = static_cast<const uint2 *>(weights);
    const auto *xb = static_cast<const float *>(x);
#define WK_PSM_BF16_CASE(C) \
    case C: \
        projected_sigmoid_mean<false, C, true><<<grid, 128, 0, stream>>>(a, w, xb, out, width, nullptr, nullptr); \
        break;
    switch (chunks) {
        WK_PSM_BF16_CASE(16)
        WK_PSM_BF16_CASE(20)
        WK_PSM_BF16_CASE(32)
        default: return cudaErrorInvalidValue;
    }
#undef WK_PSM_BF16_CASE
    return cudaGetLastError();
#endif
}

// 每行 128 个线程的平方和顺序与 stream_norm 相同。保留倒均方根供后续门控使用，
// 同时直接写投影所需的 BF16，避免将宽行的 FP32 归一化结果写回再转换。
template<int Width>
static __global__ void norm_to_bf16_w(const float *x, const float *weight, float *inverse,
                                      __nv_bfloat16 *out, int streams, float eps) {
    constexpr int per = Width / 128;
    const int tid = threadIdx.x, row = blockIdx.x;
    x += (size_t)row * Width;
    out += (size_t)row * Width;
    weight += (row % streams) * Width;
    float values[per], sum = 0.f;
#pragma unroll
    for (int i = 0; i < per; ++i) {
        values[i] = x[i*128 + tid];
        sum += values[i] * values[i];
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(~0u, sum, d);
    __shared__ float partial[4];
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    const float inv = rsqrtf((partial[0] + partial[1] + partial[2] + partial[3]) / (float)Width + eps);
    if (tid == 0) inverse[row] = inv;
#pragma unroll
    for (int i = 0; i < per; ++i) out[i*128 + tid] = __float2bfloat16_rn(values[i] * inv * weight[i*128 + tid]);
}
static __global__ void norm_to_bf16_dyn(const float *x, const float *weight, float *inverse,
                                        __nv_bfloat16 *out, int width, int streams, float eps) {
    const int tid = threadIdx.x, row = blockIdx.x;
    x += (size_t)row * width;
    out += (size_t)row * width;
    weight += (row % streams) * width;
    float sum = 0.f;
    for (int i = tid; i < width; i += 128) sum += x[i] * x[i];
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(~0u, sum, d);
    __shared__ float partial[4];
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    const float inv = rsqrtf((partial[0] + partial[1] + partial[2] + partial[3]) / (float)width + eps);
    if (tid == 0) inverse[row] = inv;
    for (int i = tid; i < width; i += 128) out[i] = __float2bfloat16_rn(x[i] * inv * weight[i]);
}
extern "C" int wk_norm_to_bf16(const float *x, const float *weight, float *inverse, void *out,
                                int rows, int width, int streams, float eps, cudaStream_t stream) {
    auto *dst = static_cast<__nv_bfloat16 *>(out);
    const int blocks = rows * streams;
    if (width == 2048) norm_to_bf16_w<2048><<<blocks, 128, 0, stream>>>(x, weight, inverse, dst, streams, eps);
    else if (width == 2560) norm_to_bf16_w<2560><<<blocks, 128, 0, stream>>>(x, weight, inverse, dst, streams, eps);
    else norm_to_bf16_dyn<<<blocks, 128, 0, stream>>>(x, weight, inverse, dst, width, streams, eps);
    return cudaGetLastError();
}

// 把 FP32 激活一次性转换成 BF16，供多个共享输入的稠密投影复用。
extern "C" int wk_dense_prepare_bf16(const float *x, void *out, size_t n, cudaStream_t stream) {
    if (n % 4 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0) {
        dense_input4<<<(n + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float4 *>(x),
                                                            reinterpret_cast<DenseInput4 *>(out), n / 4);
    } else dense_input<<<(n + 255) / 256, 256, 0, stream>>>(x, reinterpret_cast<__nv_bfloat16 *>(out), n);
    return cudaGetLastError();
}

// HC 注入门控投影与归一化融合：一个 block 处理 4 个 token，共享同一行 F32 注入权重。
// Bf16X=true 时 res 指向已归一化到 BF16 的流输入，省去再次读取 FP32 残差。
template<bool Bf16X>
static __global__ void hc_inject_norm(const float *res, const float *norm, const float *inv, const float *w,
                                      float *out, int rows, int streams, int width, int nout) {
    const int t0 = blockIdx.x * 4, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int total = streams * width;
    float acc[4][4] = {};
    for (int i = tid; i < total; i += blockDim.x) {
        float wn[4] = {0, 0, 0, 0};
#pragma unroll
        for (int r = 0; r < 4; ++r) if (r < nout) wn[r] = w[(size_t)r * total + i];
        const float nrm = Bf16X ? 1.f : norm[i];
        const int stream = i / width;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t0 + t >= rows) break;
            float x;
            if constexpr (Bf16X) {
                x = __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(res)[(size_t)(t0 + t) * total + i]);
            } else {
                x = res[(size_t)(t0 + t) * total + i] * inv[(t0 + t) * streams + stream] * nrm;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) if (r < nout) acc[t][r] = fmaf(x, wn[r], acc[t][r]);
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = acc[t][r];
            for (int d = 16; d; d >>= 1) v += __shfl_down_sync(~0u, v, d);
            if (!lane) acc[t][r] = v;
        }
    __shared__ float partial[4][4][4];
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int r = 0; r < 4; ++r) partial[warp][t][r] = acc[t][r];
    __syncthreads();
    if (tid < 16) {
        const int t = tid / 4, r = tid % 4;
        const int row = t0 + t;
        if (row < rows && r < nout)
            out[(size_t)row * nout + r] = partial[0][t][r] + partial[1][t][r] + partial[2][t][r] + partial[3][t][r];
    }
}
extern "C" int wk_hc_inject_norm(const float *res, const float *norm, const float *inverse, const float *w,
                                 float *out, int rows, int streams, int width, int nout, cudaStream_t stream) {
    if (nout <= 0 || nout > 4 || rows <= 0 || streams <= 0 || width <= 0) return cudaErrorInvalidValue;
    hc_inject_norm<false><<<(rows + 3) / 4, 128, 0, stream>>>(res, norm, inverse, w, out, rows, streams, width, nout);
    return cudaGetLastError();
}
extern "C" int wk_hc_inject_norm_bf16(const void *normed, const float *w, float *out,
                                      int rows, int streams, int width, int nout, cudaStream_t stream) {
    if (nout <= 0 || nout > 4 || rows <= 0 || streams <= 0 || width <= 0) return cudaErrorInvalidValue;
    hc_inject_norm<true><<<(rows + 3) / 4, 128, 0, stream>>>(static_cast<const float *>(normed), nullptr, nullptr, w, out, rows, streams, width, nout);
    return cudaGetLastError();
}

// 窄输出沿 K 切为八份，每份占一段连续 FP32 输出。按切片顺序求和，
// 避免原子累加导致同一输入在不同调度下得到不同的结果。
static __global__ void sum_projection_slices(const float *parts, float *out, int elements) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += parts[(size_t)j * elements + i];
    out[i] = sum;
}
extern "C" int wk_dense_split_project(cublasHandle_t handle, const void *w, const void *x, float *out,
                                      float *parts, int cols, int rows, int tokens, cudaStream_t stream) {
    const int slice = cols / 8, elements = rows * tokens;
    const float one = 1.f, zero = 0.f;
    const auto rc = cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, slice,
        &one, w, CUDA_R_16BF, cols, slice, x, CUDA_R_16BF, cols, slice, &zero, parts, CUDA_R_32F,
        rows, elements, 8, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) return rc;
    sum_projection_slices<<<(elements + 255) / 256, 256, 0, stream>>>(parts, out, elements);
    return cudaGetLastError();
}
