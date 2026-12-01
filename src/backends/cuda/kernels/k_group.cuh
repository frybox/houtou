// 解出连续 4 个有符号权重，或读取 K 格式每 16 个权重对应的比例因子。
#pragma once
#include "dotq.cuh"

template <int TYPE>
__device__ __forceinline__ unsigned q35_k_word(const unsigned char *weight, int slice, int off) {
    const int shift = 2 * (slice % 4), half = slice / 4;
    unsigned vals;
    if constexpr (TYPE == Q35_TT_Q6_K) {
        unsigned low = q35_ld_u32(weight + 64 * half + 32 * (slice % 2) + off);
        unsigned high = q35_ld_u32(weight + 128 + 32 * half + off);
        vals = __vsub4(((low >> (4 * ((slice / 2) % 2))) & 0x0f0f0f0f) |
                           (((high >> shift) & 0x03030303) << 4),
                       0x20202020);
    } else {
        vals = (q35_ld_u32(weight + (TYPE == Q35_TT_Q3_K ? 32 : 16) + half * 32 + off) >> shift) &
               0x03030303;
        if constexpr (TYPE == Q35_TT_Q3_K)
            vals = __vsub4(vals, ((~q35_ld_u32(weight + off) >> slice) & 0x01010101) << 2);
    }
    return vals;
}

template <int TYPE>
__device__ __forceinline__ int q35_k_scale16(const unsigned char *weight, int g) {
    int sc;
    if constexpr (TYPE == Q35_TT_Q6_K)
        sc = (signed char)weight[192 + g];
    else if constexpr (TYPE == Q35_TT_Q3_K)
        sc = int(((weight[96 + g % 8] >> (4 * (g / 8))) & 15) |
                 (((weight[104 + g % 4] >> (2 * (g / 4))) & 3) << 4)) -
             32;
    else {
        sc = weight[g] & 15;
    }
    return sc;
}
