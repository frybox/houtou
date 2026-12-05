#include <cublas_v2.h>
#include <cuda_bf16.h>
#include "k_group.cuh"

// 句柄与工作区属于录图会话；显式工作区避免 cuBLAS 在捕获期间分配临时内存。
extern "C" int q35_dense_create(cublasHandle_t *handle, cudaStream_t stream, void *work, size_t bytes) {
    cublasStatus_t rc = cublasCreate(handle);
    if (rc == CUBLAS_STATUS_SUCCESS) rc = cublasSetStream(*handle, stream);
    if (rc == CUBLAS_STATUS_SUCCESS) rc = cublasSetWorkspace(*handle, work, bytes);
    return rc;
}
extern "C" void q35_dense_destroy(cublasHandle_t handle) { cublasDestroy(handle); }

static __global__ void dense_input(const float *x, __nv_bfloat16 *dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(x[i]);
}

template<bool Q6>
static __global__ void dense_weights(const unsigned char *w, __nv_bfloat162 *dst, size_t count) {
    const size_t pair = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= count / 2) return;
    constexpr int width = Q6 ? 256 : 32;
    const int j = 2 * (pair % (width / 2));
    const unsigned char *block = w + pair / (width / 2) * (Q6 ? 210 : 34);
    int lo, hi;
    float scale;
    if constexpr (Q6) {
        // 两个相邻元素共用 16 元素分组比例，解包复用整数 MMA 的规范布局。
        const unsigned word = q35_k_word<Q35_TT_Q6_K>(block, j / 32, (j % 32) & ~3) >> (8 * (j % 4));
        lo = (signed char)word;
        hi = (signed char)(word >> 8);
        scale = q35_f16_at(block, 208) * q35_k_scale16<Q35_TT_Q6_K>(block, j / 16);
    } else {
        lo = (signed char)block[2 + j];
        hi = (signed char)block[3 + j];
        scale = q35_f16_at(block, 0);
    }
    dst[pair] = __floats2bfloat162_rn(lo * scale, hi * scale);
}

extern "C" int q35_dense_project(cublasHandle_t handle, const unsigned char *w, const float *x, float *out,
                                 int cols, int rows, int tokens, int q6, int tile, __nv_bfloat16 *input,
                                 __nv_bfloat16 *weights, cudaStream_t stream) {
    const size_t n = (size_t)tokens * cols;
    dense_input<<<(n + 255) / 256, 256, 0, stream>>>(x, input, n);
    if (cudaGetLastError() != cudaSuccess) return -1;
    const float alpha = 1, beta = 0;
    for (int r = 0; r < rows; r += tile) {
        const int nr = min(tile, rows - r);
        const size_t count = (size_t)nr * cols;
        const unsigned blocks = (count + 511) / 512;
        auto *pairs = reinterpret_cast<__nv_bfloat162 *>(weights);
        if (q6) dense_weights<true><<<blocks, 256, 0, stream>>>(w + (size_t)r * (cols / 256) * 210, pairs, count);
        else dense_weights<false><<<blocks, 256, 0, stream>>>(w + (size_t)r * (cols / 32) * 34, pairs, count);
        if (cudaGetLastError() != cudaSuccess) return -1;
        // 行主序 Y=XWᵀ 在列主序库中计算为 Yᵀ=WXᵀ；每块使用完整输出行跨距。
        const auto rc = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, nr, tokens, cols, &alpha,
                                     weights, CUDA_R_16BF, cols, input, CUDA_R_16BF, cols, &beta,
                                     out + r, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) return rc;
    }
    return 0;
}
