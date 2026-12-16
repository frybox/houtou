// LoRA 低秩旁路：out[t, o] += scale * Σ_r (Σ_i x[t, i] * A[r, i]) * B[o, r]
//
// A 为 [rank, in_dim] 行主序，B 为 [out_dim, rank] 行主序；x/out 按调用方
// 给定的 stride 排布（批量 token 的多行连续布局）。先算 h = x A 到 scratch
// （每个 token 一行 rank），再乘 B 累加到 base matvec 的输出上。
// 两个 kernel 共用同一条流，因此可以被 CUDA 显式图捕获。

#include <cuda_runtime.h>
#include "api.h"

__global__ void wk_k_lora_proj_a(const float *__restrict__ x,
                                 const float *__restrict__ a,
                                 float *__restrict__ h,
                                 int in_dim, int rank, int x_stride) {
    const int block = blockIdx.x;
    const int t = block / rank;
    const int r = block % rank;
    const float *xt = x + (size_t)t * (size_t)x_stride;
    const float *ar = a + (size_t)r * (size_t)in_dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) acc += xt[i] * ar[i];

    __shared__ float partial[256];
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) partial[threadIdx.x] += partial[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) h[(size_t)t * (size_t)rank + r] = partial[0];
}

__global__ void wk_k_lora_mul_b_add(const float *__restrict__ h,
                                    const float *__restrict__ b,
                                    float *__restrict__ out,
                                    int tokens, int out_dim, int rank,
                                    float scale, int out_stride) {
    const size_t total = (size_t)tokens * (size_t)out_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = (int)(idx / (size_t)out_dim);
    const int o = (int)(idx % (size_t)out_dim);
    const float *hr = h + (size_t)t * (size_t)rank;
    const float *bo = b + (size_t)o * (size_t)rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += hr[r] * bo[r];
    out[(size_t)t * (size_t)out_stride + o] += scale * acc;
}

extern "C" int wk_launch_lora_apply(const float *x, const float *a, const float *b,
                                    float *out, float *scratch,
                                    int tokens, int in_dim, int out_dim, int rank,
                                    float scale, int x_stride, int out_stride,
                                    void *stream) {
    if (tokens <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0) return (int)cudaSuccess;
    if (x_stride < in_dim || out_stride < out_dim) return (int)cudaErrorInvalidValue;
    const int blocks = tokens * rank;
    wk_k_lora_proj_a<<<blocks, 256, 0, (cudaStream_t)stream>>>(x, a, scratch, in_dim, rank, x_stride);
    const int threads = 256;
    const int total = tokens * out_dim;
    const int blocks_out = (total + threads - 1) / threads;
    wk_k_lora_mul_b_add<<<blocks_out, threads, 0, (cudaStream_t)stream>>>(scratch, b, out, tokens, out_dim, rank, scale, out_stride);
    return (int)cudaGetLastError();
}
