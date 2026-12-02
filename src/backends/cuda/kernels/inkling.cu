#include "api.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

enum { INK_TT_NVFP4 = 40 };

// 每个 warp 归约一行。NVFP4 每 16 个值各有一个 UE4M3 比例，两个半字节相隔八列。
__global__ static void ink_packed_mv(const uint8_t *weight, const float *x, float *out, int cols,
                                     int rows, int type) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    float acc = 0;
    for (int c = lane; c < cols; c += 32) {
        float w;
        if (type == INK_TT_NVFP4) {
            const uint8_t *b = weight + ((size_t)row * (cols / 64) + c / 64) * 36;
            int sg = c % 64 / 16, e = b[sg], nib = b[4 + sg * 8 + c % 8];
            nib = c % 16 < 8 ? nib & 15 : nib >> 4;
            const float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
            int exponent = (e >> 3) & 15;
            float scale = exponent ? ldexpf(1 + (e % 8) / 8.f, exponent - 7) : (e % 8) / 512.f;
            if (e == 127)
                scale = 0;
            w = levels[nib & 7] * (nib >= 8 ? -scale : scale);
        } else {
            uint16_t v = ((const uint16_t *)weight)[(size_t)row * cols + c];
            w = type == Q35_TT_BF16 ? __uint_as_float((unsigned)v << 16)
                                    : __half2float(__ushort_as_half(v));
        }
        acc += w * x[c];
    }
    for (int delta = 16; delta; delta /= 2)
        acc += __shfl_down_sync(0xffffffff, acc, delta);
    if (!lane)
        out[row] = acc;
}
extern "C" int ink_gpu_mat(const void *w, const float *host, float *dst, int cols, int rows,
                           int type, float *x, void *q, float *out) {
    cudaError_t rc = cudaMemcpy(x, host, cols * sizeof(float), cudaMemcpyHostToDevice);
    if (rc)
        return rc;
    int code = 0;
    if (type == INK_TT_NVFP4 || type == Q35_TT_F16 || type == Q35_TT_BF16) {
        ink_packed_mv<<<(rows + 3) / 4, 128>>>((const uint8_t *)w, x, out, cols, rows, type);
        code = cudaGetLastError();
    } else if (type == Q35_TT_F32)
        code = q35_launch_mul_mat_vec_f32((const float *)w, x, out, rows, cols, 1, nullptr);
    else {
        int unit = q35_quant_act_block_elems(type);
        if (!unit || cols % unit)
            return cudaErrorInvalidValue;
        code = unit == 32 ? q35_launch_quantize_q8_0(x, q, cols / 32, nullptr)
                          : q35_launch_quantize_q8_K(x, q, cols / 256, nullptr);
        if (!code)
            code = q35_launch_mul_mat_vec(w, q, out, rows, cols, 1, type, nullptr);
    }
    return code ? code : (int)cudaMemcpy(dst, out, rows * sizeof(float), cudaMemcpyDeviceToHost);
}
