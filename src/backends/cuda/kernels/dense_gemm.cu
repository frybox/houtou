#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <mma.h>
#include "api.h"
#include "k_group.cuh"

// 句柄与工作区属于录图会话；显式工作区避免 cuBLAS 在捕获期间分配临时内存。
extern "C" int q35_dense_create(cublasHandle_t *handle, cudaStream_t stream, void *work, size_t bytes) {
    cublasStatus_t rc = cublasCreate(handle);
    if (rc == CUBLAS_STATUS_SUCCESS) rc = cublasSetStream(*handle, stream);
    if (rc == CUBLAS_STATUS_SUCCESS) rc = cublasSetWorkspace(*handle, work, bytes);
    return rc;
}
extern "C" void q35_dense_destroy(cublasHandle_t handle) { cublasDestroy(handle); }

// FP32 投影保留输入尾数；路由分数接近时舍入到 TF32 会影响专家选择。
extern "C" int q35_dense_project_f32(cublasHandle_t handle, const float *weights, const float *input,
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
    constexpr int width = Kind == Q35_TT_Q8_0 ? 32 : 256;
    const int j = 2 * (pair % (width / 2));
    constexpr int bytes = Kind == Q35_TT_Q8_0 ? 34 : Kind == Q35_TT_Q6_K ? 210 : 144;
    const unsigned char *block = w + (pair / (width / 2)) * bytes;
    if constexpr (Kind == Q35_TT_Q6_K) {
        // 两个相邻元素共用 16 元素分组比例，解包复用整数 MMA 的规范布局。
        const unsigned word = q35_k_word<Q35_TT_Q6_K>(block, j / 32, (j % 32) & ~3) >> (8 * (j % 4));
        const int lo = (signed char)word, hi = (signed char)(word >> 8);
        const float scale = q35_f16_at(block, 208) * q35_k_scale16<Q35_TT_Q6_K>(block, j / 16);
        dst[pair] = __floats2bfloat162_rn(lo * scale, hi * scale);
    } else if constexpr (Kind == Q35_TT_Q4_K) {
        // 对应 dequantize_row_q4_K，每 32 个值共用比例和最小值。
        unsigned char sc, mn;
        q35_get_scale_min_k4(j / 32, block + 4, &sc, &mn);
        const int shift = 4 * ((j / 32) % 2);
        const auto *q = block + 16 + (j / 64) * 32 + j % 32;
        const float d = q35_f16_at(block, 0) * sc, m = q35_f16_at(block, 2) * mn;
        dst[pair] = __floats2bfloat162_rn(d * ((q[0] >> shift) & 15) - m, d * ((q[1] >> shift) & 15) - m);
    } else {
        const int lo = (signed char)block[2 + j];
        const int hi = (signed char)block[3 + j];
        const float scale = q35_f16_at(block, 0);
        dst[pair] = __floats2bfloat162_rn(lo * scale, hi * scale);
    }
}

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

// 展开结果与投影的 BF16 输入布局相同，直发批次可在权重只读期间复用。
extern "C" int q35_dense_expand(const unsigned char *w, __nv_bfloat16 *weights, size_t count, size_t capacity,
                                int kind, cudaStream_t stream) {
    const unsigned blocks = (capacity + 511) / 512;
    auto *pairs = reinterpret_cast<__nv_bfloat162 *>(weights);
    switch (kind) {
        case Q35_TT_Q6_K: dense_weights<Q35_TT_Q6_K><<<blocks, 256, 0, stream>>>(w, pairs, count, capacity); break;
        case Q35_TT_Q8_0: dense_weights<Q35_TT_Q8_0><<<blocks, 256, 0, stream>>>(w, pairs, count, capacity); break;
        case Q35_TT_Q4_K: dense_weights<Q35_TT_Q4_K><<<blocks, 256, 0, stream>>>(w, pairs, count, capacity); break;
        default: return -1;
    }
    return cudaGetLastError();
}

extern "C" int q35_dense_project(cublasHandle_t handle, const unsigned char *w, const float *x, float *out,
                                 int cols, int rows, int tokens, int kind, int tile, int split, __nv_bfloat16 *input,
                                 __nv_bfloat16 *weights, cudaStream_t stream) {
    const size_t n = (size_t)tokens * cols;
    if (n % 4 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(input) % 8 == 0) {
        dense_input4<<<(n + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float4 *>(x),
                                                            reinterpret_cast<DenseInput4 *>(input), n / 4);
    } else dense_input<<<(n + 255) / 256, 256, 0, stream>>>(x, input, n);
    if (cudaGetLastError() != cudaSuccess) return -1;
    const float alpha = 1, beta = 0;
    for (int r = 0; r < rows;) {
        const int stride = r < split ? split : rows - split;
        const int remaining = (r < split ? split : rows) - r;
        // BF16 矩阵已经完整可读，宽分段无需沿用临时反量化缓冲的大小限制。
        const bool group_wide = handle && kind == Q35_TT_BF16 && cols == 2048 && tokens == 1024 &&
                                remaining >= 8192 && remaining % 512 == 0 && stride % 8 == 0 && q35_gpu_cc() == 809;
        const int nr = group_wide ? remaining : min(tile, remaining);
        float *dst = r < split ? out + r : out + (size_t)tokens * split + (r - split);
        const size_t count = (size_t)nr * cols;
        const __nv_bfloat16 *matrix = weights;
        if (kind == Q35_TT_BF16) {
            matrix = reinterpret_cast<const __nv_bfloat16 *>(w) + (size_t)r * cols;
        } else {
            const size_t offset = (size_t)r * cols;
            const size_t bytes = kind == Q35_TT_Q8_0 ? offset / 32 * 34 :
                                 offset / 256 * (kind == Q35_TT_Q6_K ? 210 : 144);
            if (q35_dense_expand(w + bytes, weights, count, count, kind, stream) != 0) return -1;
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
                                 (cols == 512 && tokens == 1024 && nr == 2048);
        if (group_wide || (group_short && nr % channels == 0 && stride % 8 == 0 && q35_gpu_cc() == 809)) {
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
}
