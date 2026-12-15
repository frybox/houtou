// convert.cu -- activation quantizers (f32 -> block_q8_0 / block_q8_K) and
// dequantizers (every supported weight type -> f32), plus their C launchers.
//
// Anchors:
//   ggml/src/ggml-cuda/convert.cu            dequantize_block_q8_0
//   ggml/src/ggml-quants.c                   quantize_row_q8_0_ref,
//                                            dequantize_row_*
// Numeric order is anchored to THIS REPO's implementations instead, because the
// point of the exercise is a bit-identical backend:
//   src/backends/cpu/x86/kernels32.c:1033  quantize_q8_0
//   src/backends/cpu/x86/kernels256.c:392  quantize_q8_K
//   src/quant_dequant.zig             dequantQ4_0 / dequantQ4_1 / dequantQ4K /
//                                     dequantQ5K / dequantQ6K / dequantQ3K /
//                                     dequantQ2K / dequantIQ*  (the Zig
//                                     reference the CPU side itself is tested
//                                     against)
//
// Two traps this file deliberately avoids in quantize_q8_0:
//  (1) the retired src/kernel.cu (deleted) k_quantize_q8 divided by the
//      f16-truncated scale via roundf(x/scale); that is a different rounding
//      and is not reused here.
//  (2) The caller passes the *number of blocks*, not elements.
//
// Dequantization has one more requirement: it must be BIT-EXACT with the Zig
// reference, not merely close, because the CUDA backend uses it for the
// embedding / lm_head rows and any 1-ulp drift compounds.  The rules that fall
// out of the Zig sources and are obeyed below:
//   * f16 -> f32 via wk_ld_scale (exact, common.cuh), never `__half2float`.
//   * Expression order copied literally, including the `d*x - min` vs
//     `(d*x) - min` grouping and the `d * 0.5f * (0.5f + s)` triples used by
//     the IQ dequantizers.
//   * IQ sign masks come from ksigns_iq2xs + kmask_iq2xs only (see
//     iq_tables.cuh on why keven_signs_q2xs is not usable here).
#include "common.cuh"
#include "vecdotq.cuh"
#include "mmq-smem.cuh"
#include "api.h"
#include "xd.h"  // XD_CTL_*: the per-step control block

// ---------------------------------------------------------------------------
// device kernels: activation quantizers
// ---------------------------------------------------------------------------

// One thread per 32-element block.
__global__ void wk_k_quantize_q8_0(const float *__restrict__ x,
                                    unsigned char *__restrict__ out,
                                    int nblocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const float *xb = x + (size_t)b * WK_QK8_0;
    unsigned char *ob = out + (size_t)b * WK_Q8_0_BLOCK_BYTES;

    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < WK_QK8_0; ++k) {
        const float a = fabsf(xb[k]);
        if (a > amax) amax = a;  // same comparison chain as the CPU loop
    }
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = amax > 0.0f ? 1.0f / scale : 0.0f;
    wk_store_scale(ob, scale);

    signed char *qs = (signed char *)(ob + 2);
#pragma unroll
    for (int k = 0; k < WK_QK8_0; ++k) {
        // round half away from zero, matching `(int)(v + (v>=0 ? 0.5f : -0.5f))`
        // in kernels32.c:1059.  rintf() would be round-half-to-even -- wrong.
        const float v = xb[k] * inv;
        int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        qs[k] = (signed char)q;
    }
}

// 批量 Q8_0：八个 lane 合作处理一个 32 元素块，每个 lane 连续读四个数。
// 同一子组的最大值经 shuffle 广播，scale 与舍入表达式对应上面的逐块版本。
static __global__ void quantize_q8_0_batch(const float *x, unsigned char *out, int blocks) {
    const int b = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (b >= blocks) return;
    const int lane = threadIdx.x % 8;
    const float *src = x + (size_t)b * 32 + lane * 4;
    float v[4], peak = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = src[i];
        peak = fmaxf(peak, fabsf(v[i]));
    }
    const unsigned mask = 0xffu << (threadIdx.x % 32 & ~7);
#pragma unroll
    for (int d = 4; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, d, 8));
    const float scale = peak > 0 ? peak / 127.f : 1.f;
    const float inv = peak > 0 ? 1.f / scale : 0.f;
    unsigned char *dst = out + (size_t)b * WK_Q8_0_BLOCK_BYTES;
    if (!lane) wk_store_scale(dst, scale);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float z = v[i] * inv;
        int quant = (int)(z + (z >= 0 ? 0.5f : -0.5f));
        dst[2 + lane*4 + i] = (unsigned char)max(-128, min(127, quant));
    }
}

// KV-cache quantizer: f32 rows -> the cache byte layout, ONE thread per
// 32-element block.  `kind` selects the format -- 0 = f16 (64 B/block, no
// header), 1 = block_q8_0 (34 B, d@0 + 32 x int8 @2), 2 = block_q4_0
// (18 B, d@0 + 16 packed-nibble bytes @2).  Every byte is bit-identical to the
// CPU's `wk_kv_quant_*` (src/backends/cpu/x86/kv.c), which is the reference the
// attention dequant below (`wk_kv_block_elem` in attn.cu) decodes:
//   * f16 elements and both scale headers go through wk_st_scale_bits, i.e.
//     k32_f32_to_f16bits (round-to-nearest-even), the SAME function the CPU
//     writes with (kv.c `kv_f32_to_f16bits`);
//   * q8_0 quants reuse `wk_k_quantize_q8_0`'s rounding expression for
//     expression (kernels32.c:1059);
//   * q4_0 quants use the same `(int)(v + (v>=0?0.5f:-0.5f)) + 8` and the
//     byte-k packing (element k low, element 16+k high) that
//     `quant.dequantQ4_0` reads.
__global__ void wk_k_kv_quant(const float *__restrict__ x,
                               unsigned char *__restrict__ out, int nblocks, int kind)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const float *xb = x + (size_t)b * WK_QK8_0;
    if (kind == 0) {
        unsigned char *ob = out + (size_t)b * 64;
#pragma unroll
        for (int k = 0; k < WK_QK8_0; ++k) {
            const unsigned short h = wk_st_scale_bits(xb[k]);
            ob[2 * k] = (unsigned char)(h & 0xffu);
            ob[2 * k + 1] = (unsigned char)(h >> 8);
        }
        return;
    }
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < WK_QK8_0; ++k) {
        const float a = fabsf(xb[k]);
        if (a > amax) amax = a;
    }
    if (kind == 1) {
        // block_q8_0: identical to `wk_k_quantize_q8_0` above.
        const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inv = amax > 0.0f ? 1.0f / scale : 0.0f;
        unsigned char *ob = out + (size_t)b * WK_Q8_0_BLOCK_BYTES;
        wk_store_scale(ob, scale);
        signed char *qs = (signed char *)(ob + 2);
#pragma unroll
        for (int k = 0; k < WK_QK8_0; ++k) {
            const float v = xb[k] * inv;
            int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            qs[k] = (signed char)q;
        }
    } else {
        // kind == 2, block_q4_0: kv.c `wk_kv_quant_q4_0`.
        const float scale = amax > 0.0f ? amax / 8.0f : 1.0f;
        const float inv = amax > 0.0f ? 1.0f / scale : 0.0f;
        unsigned char *ob = out + (size_t)b * 18;
        wk_store_scale(ob, scale);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float v0 = xb[k] * inv;
            const float v1 = xb[16 + k] * inv;
            int q0 = (int)(v0 + (v0 >= 0.0f ? 0.5f : -0.5f)) + 8;
            int q1 = (int)(v1 + (v1 >= 0.0f ? 0.5f : -0.5f)) + 8;
            if (q0 > 15) q0 = 15;
            if (q0 < 0) q0 = 0;
            if (q1 > 15) q1 = 15;
            if (q1 < 0) q1 = 0;
            ob[2 + k] = (unsigned char)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

// ---------------------------------------------------------------------------
// device kernels: dequantizers, one thread per NATIVE block
//
// Each writes exactly `block_elems` floats.  The launchers below convert a
// byte/element range into a block count and rely on cols being a multiple of
// the native block size (validated on the host).
// ---------------------------------------------------------------------------

// --------------------------------------------------------------- 32-elem family

// block_q8_0 -> 32 floats.  quant_dequant.zig has no q8_0 dequant of its own;
// the reference is the CPU dequantRowInto q8_0 bypass, i.e. d * qs[k].
__global__ void wk_k_dequantize_q8_0(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_Q8_0);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * 32;
    const float d = wk_ld_scale(sb);
    const signed char *qs = (const signed char *)(sb + 2);
#pragma unroll
    for (int k = 0; k < 32; ++k) db[k] = __fmul_rn(d, (float)qs[k]);
}

// block_q4_0 -> 32 floats.  quant_dequant.zig:78 dequantQ4_0.
//   y[j]    = ((qs[j] & 0xF) - 8) * d
//   y[16+j] = ((qs[j] >>  4) - 8) * d
__global__ void wk_k_dequantize_q4_0(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_Q4_0);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * 32;
    const float d = wk_ld_scale(sb);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int v = (int)sb[2 + j];
        db[j]      = __fmul_rn((float)((v & 0x0F) - 8), d);
        db[16 + j] = __fmul_rn((float)((v >> 4) - 8), d);
    }
}

// block_q4_1 -> 32 floats.  quant_dequant.zig:92 dequantQ4_1.
//   y = q*d + m   (multiply then add, both rounded)
__global__ void wk_k_dequantize_q4_1(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_Q4_1);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * 32;
    const float d = wk_ld_scale(sb);
    const float m = wk_ld_scale(sb + 2);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int v = (int)sb[4 + j];
        db[j]      = __fadd_rn(__fmul_rn((float)(v & 0x0F), d), m);
        db[16 + j] = __fadd_rn(__fmul_rn((float)(v >> 4), d), m);
    }
}

// block_iq4_nl -> 32 floats.  quant_dequant.zig:347 dequantIQ4NL.
//   y = d * kvalues_iq4nl[nibble]      (no -8 bias; nonlinear table)
__global__ void wk_k_dequantize_iq4_nl(const unsigned char *__restrict__ src,
                                        float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ4_NL);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * 32;
    const float d = wk_ld_scale(sb);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int v = (int)sb[2 + j];
        db[j]      = __fmul_rn(d, (float)(int)kvalues_iq4nl[v & 0x0F]);
        db[16 + j] = __fmul_rn(d, (float)(int)kvalues_iq4nl[v >> 4]);
    }
}

// f16 / bf16 -> 32 floats.  2 B per element, so 64 B per 32-element block.
// bf16 -> f32 is exact (truncated high half of an f32: a pure 16-bit shift,
// kernels32.c:1105 k32_bf16_to_f32).
__global__ void wk_k_dequantize_f16(const unsigned char *__restrict__ src,
                                     float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(64);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * 32;
#pragma unroll
    for (int k = 0; k < 32; ++k) db[k] = wk_f16_at(sb, 2 * k);
}

__global__ void wk_k_dequantize_bf16(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(64);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * 32;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const unsigned int bits = (unsigned int)wk_ld_u16(sb + 2 * k) << 16;
        db[k] = __uint_as_float(bits);
    }
}

// f32 passthrough: keeps the type switch uniform for callers.
__global__ void wk_k_copy_f32(const float *__restrict__ src, float *__restrict__ dst,
                               int nblocks) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t)nblocks * 32;
    if (i < n) dst[i] = src[i];
}

// -------------------------------------------------------------- 256-elem family

// Q2_K -> 256 floats.  quant_dequant.zig:892 dequantQ2K.
//   84 B = scales[16] @0 | qs[64] @16 | d @80 (f16) | dmin @82 (f16)
//   Two 128-element chunks; within a chunk, 4 bit-planes (j -> shift 2j) of
//   16 bytes each; element = dl * 2bit - ml.  NOTE the per-16-element
//   scale/min alternation (sc0 -> bytes 0..15, sc1 -> bytes 16..31) and that
//   the low nibble of scales[] is the scale, the high nibble the min.
__global__ void wk_k_dequantize_q2_k(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_Q2_K);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 80);
    const float min = wk_f16_at(sb, 82);
    const unsigned char *scales = sb;
    size_t y = 0;
    int is = 0;
    for (int chunk = 0; chunk < 2; ++chunk) {
        const unsigned char *q = sb + 16 + 32 * chunk;
        for (int j = 0; j < 4; ++j) {
            const int sh = j * 2;
            const unsigned char sc0 = scales[is++];
            const float dl0 = __fmul_rn(d, (float)(int)(sc0 & 0x0F));
            const float ml0 = __fmul_rn(min, (float)(int)(sc0 >> 4));
            for (int l = 0; l < 16; ++l)
                db[y + l] = __fadd_rn(__fmul_rn(dl0, (float)(int)((q[l] >> sh) & 3)), -ml0);
            const unsigned char sc1 = scales[is++];
            const float dl1 = __fmul_rn(d, (float)(int)(sc1 & 0x0F));
            const float ml1 = __fmul_rn(min, (float)(int)(sc1 >> 4));
            for (int l = 0; l < 16; ++l)
                db[y + 16 + l] = __fadd_rn(__fmul_rn(dl1, (float)(int)((q[l + 16] >> sh) & 3)), -ml1);
            y += 32;
        }
    }
}

// Q3_K -> 256 floats.  quant_dequant.zig:252 dequantQ3K.
//   110 B = hmask[32] @0 | qs[64] @32 | scales[12] @96 | d @108 (f16)
//   `m` walks 1,2,...,128 over the whole block and is NOT reset per 128-chunk
//   (the Zig/C reference comment calls this out); the 6-bit scale is used
//   minus 32, and the 2-bit value becomes `2bit - 4` when the hmask bit is
//   clear, `2bit` when it is set.
__global__ void wk_k_dequantize_q3_k(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_Q3_K);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d_all = wk_f16_at(sb, 108);
    const unsigned char *q = sb + 32;
    const unsigned char *hm = sb;
    signed char scales[16];
    wk_q3k_unpack_scales(sb + 96, scales);

    int is = 0;
    size_t y = 0;
    unsigned int m = 1;  // NOT reset per 128-chunk (matches the reference)
    size_t q_off = 0;
    for (int n = 0; n < WK_QK_K; n += 128) {
        for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            const int sval = (int)scales[is++] - 32;
            const float dl = __fmul_rn(d_all, (float)sval);
            for (int l = 0; l < 16; ++l) {
                const int raw = (int)((q[q_off + l] >> shift) & 3);
                const int vi = (hm[l] & (unsigned char)m) ? raw : raw - 4;
                db[y + l] = __fmul_rn(dl, (float)vi);
            }
            m <<= 1;
            for (int l = 0; l < 16; ++l) {
                const int raw = (int)((q[q_off + 16 + l] >> shift) & 3);
                const int vi = (hm[16 + l] & (unsigned char)m) ? raw : raw - 4;
                db[y + 16 + l] = __fmul_rn(dl, (float)vi);
            }
            m <<= 1;
            y += 32;
        }
        q_off += 32;
    }
}

// Q4_K -> 256 floats.  quant_dequant.zig:54 dequantQ4K +
// get_scale_min_k4 (quant_dequant.zig:42).
//   144 B = d @0 (f16) | dmin @2 (f16) | scales[12] @4 | qs[128] @16
//   y = d1*q4 - m1 (low nibble), d2*q4 - m2 (high nibble), 4 chunks of 64.
__global__ void wk_k_dequantize_q4_k(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_Q4_K);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    const float min = wk_f16_at(sb, 2);
    const unsigned char *scales = sb + 4;
    const unsigned char *q = sb + 16;
    size_t y = 0;
    int is = 0;
    for (int c = 0; c < 4; ++c) {
        unsigned char sc0, m0, sc1, m1;
        wk_get_scale_min_k4(is + 0, scales, &sc0, &m0);
        wk_get_scale_min_k4(is + 1, scales, &sc1, &m1);
        const float d1 = __fmul_rn(d, (float)(int)sc0);
        const float mm1 = __fmul_rn(min, (float)(int)m0);
        const float d2 = __fmul_rn(d, (float)(int)sc1);
        const float mm2 = __fmul_rn(min, (float)(int)m1);
        for (int l = 0; l < 32; ++l)
            db[y + l] = __fadd_rn(__fmul_rn(d1, (float)(int)(q[l] & 0x0F)), -mm1);
        for (int l = 0; l < 32; ++l)
            db[y + 32 + l] = __fadd_rn(__fmul_rn(d2, (float)(int)(q[l] >> 4)), -mm2);
        y += 64;
        q += 32;
        is += 2;
    }
}

// Q5_K -> 256 floats.  quant_dequant.zig:188 dequantQ5K.
//   176 B = d @0 | dmin @2 | scales[12] @4 | qh[32] @16 | ql[128] @48
//   bm1 starts at 1 and bm2 at 2, both <<= 2 per chunk (bit pairs per 64-elem
//   group), so the 5th bit came from qh[l] & {1,2,4,8} then {16,32,64,128}.
__global__ void wk_k_dequantize_q5_k(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_Q5_K);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    const float min = wk_f16_at(sb, 2);
    const unsigned char *scales = sb + 4;
    const unsigned char *qh = sb + 16;
    const unsigned char *ql = sb + 48;
    size_t y = 0;
    int is = 0;
    unsigned short bm1 = 1, bm2 = 2;
    for (int c = 0; c < 4; ++c) {
        unsigned char sc0, m0, sc1, m1;
        wk_get_scale_min_k4(is + 0, scales, &sc0, &m0);
        wk_get_scale_min_k4(is + 1, scales, &sc1, &m1);
        const float d1 = __fmul_rn(d, (float)(int)sc0);
        const float mm1 = __fmul_rn(min, (float)(int)m0);
        const float d2 = __fmul_rn(d, (float)(int)sc1);
        const float mm2 = __fmul_rn(min, (float)(int)m1);
        for (int l = 0; l < 32; ++l) {
            const int hi = (qh[l] & bm1) ? 16 : 0;
            db[y + l] = __fadd_rn(__fmul_rn(d1, (float)(int)((ql[l] & 0x0F) | hi)), -mm1);
        }
        for (int l = 0; l < 32; ++l) {
            const int hi = (qh[l] & bm2) ? 16 : 0;
            db[y + 32 + l] = __fadd_rn(__fmul_rn(d2, (float)(int)((ql[l] >> 4) | hi)), -mm2);
        }
        y += 64;
        ql += 32;
        is += 2;
        bm1 = (unsigned short)(bm1 << 2);
        bm2 = (unsigned short)(bm2 << 2);
    }
}

// Q6_K -> 256 floats.  quant_dequant.zig:222 dequantQ6K.
//   210 B = ql[128] @0 | qh[64] @128 | scales[16] i8 @192 | d @208 (f16)
//   Six-bit values are (4 low bits from ql) | (2 high bits from qh) - 32, and
//   the per-16-element scale index is scb + is + {0,2,4,6}.
__global__ void wk_k_dequantize_q6_k(const unsigned char *__restrict__ src,
                                      float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_Q6_K);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 208);
    const unsigned char *ql = sb;
    const unsigned char *qh = sb + 128;
    signed char sc[16];
    for (int i = 0; i < 16; ++i) sc[i] = (signed char)sb[192 + i];

    for (int n = 0; n < WK_QK_K; n += 128) {
        const int qlb = n / 2;   // 0 or 64
        const int qhb = n / 4;   // 0 or 32
        const int scb = n / 16;  // 0 or 8
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;  // 0 or 1
            const int q1 = (int)((ql[qlb + l] & 0x0F) | (((qh[qhb + l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql[qlb + l + 32] & 0x0F) | (((qh[qhb + l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql[qlb + l] >> 4) | (((qh[qhb + l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql[qlb + l + 32] >> 4) | (((qh[qhb + l] >> 6) & 3) << 4)) - 32;
            // d * sc * q, left to right (two roundings)
            db[n + l]      = __fmul_rn(__fmul_rn(d, (float)(int)sc[scb + is + 0]), (float)q1);
            db[n + l + 32] = __fmul_rn(__fmul_rn(d, (float)(int)sc[scb + is + 2]), (float)q2);
            db[n + l + 64] = __fmul_rn(__fmul_rn(d, (float)(int)sc[scb + is + 4]), (float)q3);
            db[n + l + 96] = __fmul_rn(__fmul_rn(d, (float)(int)sc[scb + is + 6]), (float)q4);
        }
    }
}

// IQ4_XS -> 256 floats.  quant_dequant.zig:324 dequantIQ4XS.
//   136 B = d @0 (f16) | scales_h @2 (u16) | scales_l[4] @4 | qs[128] @8
//   ls = 4 low bits of scales_l[ib/2] (shifted by 4*(ib%2)) | 2 bits of
//   scales_h (shifted by 2*ib) << 4, then (ls - 32) scales d.
__global__ void wk_k_dequantize_iq4_xs(const unsigned char *__restrict__ src,
                                        float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ4_XS);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    const unsigned int sh = (unsigned int)wk_ld_u16(sb + 2);
    const unsigned char *sl = sb + 4;
    const unsigned char *qs = sb + 8;
    size_t y = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const unsigned int sl4 = (unsigned int)sl[ib / 2] >> (4 * (ib % 2));
        const unsigned int sh4 = sh >> (2 * ib);
        const unsigned int ls = (sl4 & 0x0Fu) | ((sh4 & 3u) << 4);
        const float dl = __fmul_rn(d, (float)((int)ls - 32));
        for (int j = 0; j < 16; ++j) {
            const int q = (int)qs[16 * ib + j];
            db[y + j]      = __fmul_rn(dl, (float)(int)kvalues_iq4nl[q & 0x0F]);
            db[y + 16 + j] = __fmul_rn(dl, (float)(int)kvalues_iq4nl[q >> 4]);
        }
        y += 32;
    }
}

// IQ3_XXS -> 256 floats.  quant_dequant.zig:423 dequantIQ3XXS.
//   98 B = d @0 (f16) | qs[64] @2 | scales_and_signs[32] @66
//   db    = d * (0.5 + (aux32 >> 28)) * 0.5
//   signs = ksigns_iq2xs[(aux32 >> 7*l) & 127]; grid = iq3xxs_grid[qs[...]]
// Byte j of the packed u32 is value j (little-endian, hence the >> 8*j below).
__global__ void wk_k_dequantize_iq3_xxs(const unsigned char *__restrict__ src,
                                         float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ3_XXS);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    const unsigned char *qs = sb + 2;
    const unsigned char *ss = sb + 66;
    size_t y = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const unsigned int aux32 = wk_ld_u32(ss + 4 * ib32);
        const float dbk = __fmul_rn(__fmul_rn(d, 0.5f + (float)(aux32 >> 28)), 0.5f);
        for (int l = 0; l < 4; ++l) {
            const unsigned char signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const unsigned int g1 = iq3xxs_grid[qs[8 * ib32 + 2 * l + 0]];
            const unsigned int g2 = iq3xxs_grid[qs[8 * ib32 + 2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                const int v1 = (int)((g1 >> (8 * j)) & 0xFF);
                const int v2 = (int)((g2 >> (8 * j)) & 0xFF);
                const float s1 = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                const float s2 = (signs & kmask_iq2xs[4 + j]) ? -1.0f : 1.0f;
                db[y + j]     = __fmul_rn(__fmul_rn(dbk, (float)v1), s1);
                db[y + 4 + j] = __fmul_rn(__fmul_rn(dbk, (float)v2), s2);
            }
            y += 8;
        }
    }
}

// IQ3_S -> 256 floats.  quant_dequant.zig:362 dequantIQ3S.
//   110 B = d @0 | qs[64] @2 | qh[8] @66 | signs[32] @74 | scales[4] @106
//   qh bit 0x100 selects the grid high bit; db1 from the low nibble of
//   scales, db2 from the high nibble; each p covers 64 elements.
__global__ void wk_k_dequantize_iq3_s(const unsigned char *__restrict__ src,
                                       float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ3_S);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    const unsigned char *qs = sb + 2;
    const unsigned char *qh = sb + 66;
    const unsigned char *signs = sb + 74;
    const unsigned char *scales = sb + 106;
    size_t y = 0;
    for (int p = 0; p < 4; ++p) {
        const unsigned char sbyte = scales[p];
        const float db1 = __fmul_rn(d, (float)(1 + 2 * (int)(sbyte & 0x0F)));
        const float db2 = __fmul_rn(d, (float)(1 + 2 * (int)(sbyte >> 4)));
        for (int half = 0; half < 2; ++half) {
            const unsigned int qhv = (unsigned int)qh[2 * p + half];
            const float dh = half == 0 ? db1 : db2;
            for (int l = 0; l < 4; ++l) {
                const unsigned int bit1 = (qhv << (8 - 2 * l)) & 0x100u;
                const unsigned int bit2 = (qhv << (7 - 2 * l)) & 0x100u;
                const unsigned int g1 = iq3s_grid[qs[16 * p + 8 * half + 2 * l + 0] | bit1];
                const unsigned int g2 = iq3s_grid[qs[16 * p + 8 * half + 2 * l + 1] | bit2];
                const unsigned char sg = signs[8 * p + 4 * half + l];
                for (int j = 0; j < 4; ++j) {
                    const int v1 = (int)((g1 >> (8 * j)) & 0xFF);
                    const int v2 = (int)((g2 >> (8 * j)) & 0xFF);
                    const float s1 = (sg & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    const float s2 = (sg & kmask_iq2xs[4 + j]) ? -1.0f : 1.0f;
                    db[y + l * 8 + j]     = __fmul_rn(__fmul_rn(dh, (float)v1), s1);
                    db[y + l * 8 + 4 + j] = __fmul_rn(__fmul_rn(dh, (float)v2), s2);
                }
            }
        }
        y += 64;
    }
}

// IQ2_XXS -> 256 floats.  quant_dequant.zig:751 dequantIQ2XXS.
//   66 B = d @0 (f16) | qs[32] (as u16) @2
//   db = d * (0.5 + (aux1>>28)) * 0.25 ; 8 bytes per grid entry.
__global__ void wk_k_dequantize_iq2_xxs(const unsigned char *__restrict__ src,
                                         float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ2_XXS);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    const unsigned char *qs = sb + 2;
    size_t y = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const unsigned char *a = qs + 8 * ib32;
        const unsigned int aux1 = wk_ld_u32(a + 4);
        const float dbk = __fmul_rn(__fmul_rn(d, 0.5f + (float)(aux1 >> 28)), 0.25f);
        for (int l = 0; l < 4; ++l) {
            const unsigned long long g = iq2xxs_grid[a[l]];
            const unsigned char signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j) {
                const int v = (int)((g >> (8 * j)) & 0xFF);
                const float s = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                db[y + j] = __fmul_rn(__fmul_rn(dbk, (float)v), s);
            }
            y += 8;
        }
    }
}

// IQ2_XS -> 256 floats.  quant_dequant.zig:793 dequantIQ2XS.
//   74 B = d @0 (f16) | qs[32] as u16 @2 | scales[8] @66
//   db0 from the low nibble of scales[ib32], db1 from the high nibble.
//   NOTE this uses f16 d * (0.5+nibble) * 0.25 -- the *dequant* form -- not the
//   integer `2*nibble+1` form the dot product uses (both are equal in exact
//   arithmetic; the dequant reference is the float one, so we match that here).
__global__ void wk_k_dequantize_iq2_xs(const unsigned char *__restrict__ src,
                                        float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ2_XS);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    const unsigned char *qs16 = sb + 2;
    const unsigned char *scales = sb + 66;
    size_t y = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const unsigned char sc = scales[ib32];
        const float db0 = __fmul_rn(__fmul_rn(d, 0.5f + (float)(int)(sc & 0x0F)), 0.25f);
        const float db1 = __fmul_rn(__fmul_rn(d, 0.5f + (float)(int)(sc >> 4)), 0.25f);
        for (int l = 0; l < 4; ++l) {
            const unsigned int q16 = (unsigned int)wk_ld_u16(qs16 + (4 * ib32 + l) * 2);
            const unsigned long long g = iq2xs_grid[q16 & 511u];
            const unsigned char signs = ksigns_iq2xs[q16 >> 9];
            const float dl = (l / 2 == 0) ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                const int v = (int)((g >> (8 * j)) & 0xFF);
                const float s = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                db[y + j] = __fmul_rn(__fmul_rn(dl, (float)v), s);
            }
            y += 8;
        }
    }
}

// IQ2_S -> 256 floats.  quant_dequant.zig:842 dequantIQ2S.
//   82 B = d @0 | qs[64] @2 | qh[8] @66 | scales[8] @74
//   Signs live inside qs at +32 (row[34..66]); the grid index takes 2 bits of
//   qh[ib32] at 8-2*l (mask 0x300, so a 10-bit index into iq2s_grid[1024]).
__global__ void wk_k_dequantize_iq2_s(const unsigned char *__restrict__ src,
                                       float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ2_S);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    size_t y = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const unsigned char sc = sb[74 + ib32];
        const float db0 = __fmul_rn(__fmul_rn(d, 0.5f + (float)(int)(sc & 0x0F)), 0.25f);
        const float db1 = __fmul_rn(__fmul_rn(d, 0.5f + (float)(int)(sc >> 4)), 0.25f);
        const unsigned int qhv = (unsigned int)sb[66 + ib32];
        for (int l = 0; l < 4; ++l) {
            const float dl = (l / 2 == 0) ? db0 : db1;
            const unsigned int qsv = (unsigned int)sb[2 + 4 * ib32 + l];
            const unsigned int idx = qsv | ((qhv << (8 - 2 * l)) & 0x300u);
            const unsigned long long g = iq2s_grid[idx];
            const unsigned char sign_byte = sb[34 + 4 * ib32 + l];
            for (int j = 0; j < 8; ++j) {
                const int v = (int)((g >> (8 * j)) & 0xFF);
                const float s = (sign_byte & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                db[y + j] = __fmul_rn(__fmul_rn(dl, (float)v), s);
            }
            y += 8;
        }
    }
}

// IQ1_S -> 256 floats.  quant_dequant.zig:954 dequantIQ1S.
//   50 B = d @0 (f16) | qs[32] @2 | qh[8] as u16 @34
//   y = dl * (grid + delta), dl = d*(2*((qh>>12)&7)+1), delta = +-0.125.
//   The grid entry is SIGNED (int8 +-1-packed), hence the signed char cast.
__global__ void wk_k_dequantize_iq1_s(const unsigned char *__restrict__ src,
                                       float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ1_S);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const float d = wk_f16_at(sb, 0);
    const unsigned char *qs = sb + 2;
    size_t y = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const unsigned int qh16 = (unsigned int)wk_ld_u16(sb + 34 + 2 * ib);
        const float dl = __fmul_rn(d, (float)(2 * (int)((qh16 >> 12) & 7) + 1));
        const float delta = (qh16 & 0x8000u) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const unsigned int idx = (unsigned int)qs[4 * ib + l] |
                                     (((qh16 >> (3 * l)) & 7u) << 8);
            const unsigned long long g = iq1s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                const int gv = (int)(signed char)((g >> (8 * j)) & 0xFF);
                db[y + j] = __fmul_rn(dl, __fadd_rn((float)gv, delta));
            }
            y += 8;
        }
    }
}

// IQ1_M -> 256 floats.  quant_dequant.zig:998 dequantIQ1M.
//   56 B = qs[32] @0 | qh[16] @32 | scales[8] @48
//   d is an f16 assembled from the top bits of the four 16-bit scale words
//   (iq1m_scale_t); per-32 scales are 3-bit at 6*(ib%2)+{0,3}; deltas come from
//   qh bits 0x08/0x80.
__global__ void wk_k_dequantize_iq1_m(const unsigned char *__restrict__ src,
                                       float *__restrict__ dst, int nblocks,
                                      const int *__restrict__ d_blk_off) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const size_t blk_off = d_blk_off ? (size_t)d_blk_off[b] : (size_t)b * (size_t)(WK_BYTES_IQ1_M);
    const unsigned char *sb = src + blk_off;
    float *db = dst + (size_t)b * WK_QK_K;
    const unsigned int s0 = (unsigned int)wk_ld_u16(sb + 48);
    const unsigned int s1 = (unsigned int)wk_ld_u16(sb + 50);
    const unsigned int s2 = (unsigned int)wk_ld_u16(sb + 52);
    const unsigned int s3 = (unsigned int)wk_ld_u16(sb + 54);
    const unsigned int scale_u16 = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                   ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
    const unsigned char bits[2] = {(unsigned char)(scale_u16 & 0xFFu),
                                   (unsigned char)(scale_u16 >> 8)};
    const float d = wk_f16_at(bits, 0);
    const unsigned int sc_u16[4] = {s0, s1, s2, s3};
    const unsigned char *qs = sb;
    const unsigned char *qh = sb + 32;
    size_t y = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const unsigned int sh = sc_u16[ib / 2];
        const float dl1 = __fmul_rn(d, (float)(2 * (int)((sh >> (6 * (ib % 2) + 0)) & 7) + 1));
        const float dl2 = __fmul_rn(d, (float)(2 * (int)((sh >> (6 * (ib % 2) + 3)) & 7) + 1));
        const unsigned int qh0 = (unsigned int)qh[2 * ib];
        const unsigned int qh1 = (unsigned int)qh[2 * ib + 1];
        const unsigned int idx0 = (unsigned int)qs[4 * ib + 0] | ((qh0 << 8) & 0x700u);
        const unsigned int idx1 = (unsigned int)qs[4 * ib + 1] | ((qh0 << 4) & 0x700u);
        const unsigned int idx2 = (unsigned int)qs[4 * ib + 2] | ((qh1 << 8) & 0x700u);
        const unsigned int idx3 = (unsigned int)qs[4 * ib + 3] | ((qh1 << 4) & 0x700u);
        const float d0 = (qh0 & 0x08u) ? -0.125f : 0.125f;
        const float d1 = (qh0 & 0x80u) ? -0.125f : 0.125f;
        const float d2 = (qh1 & 0x08u) ? -0.125f : 0.125f;
        const float d3 = (qh1 & 0x80u) ? -0.125f : 0.125f;
        const unsigned long long g0 = iq1s_grid[idx0];
        const unsigned long long g1 = iq1s_grid[idx1];
        const unsigned long long g2 = iq1s_grid[idx2];
        const unsigned long long g3 = iq1s_grid[idx3];
        for (int j = 0; j < 8; ++j) {
            const int v0 = (int)(signed char)((g0 >> (8 * j)) & 0xFF);
            const int v1 = (int)(signed char)((g1 >> (8 * j)) & 0xFF);
            const int v2 = (int)(signed char)((g2 >> (8 * j)) & 0xFF);
            const int v3 = (int)(signed char)((g3 >> (8 * j)) & 0xFF);
            db[y + j]      = __fmul_rn(dl1, __fadd_rn((float)v0, d0));
            db[y + 8 + j]  = __fmul_rn(dl1, __fadd_rn((float)v1, d1));
            db[y + 16 + j] = __fmul_rn(dl2, __fadd_rn((float)v2, d2));
            db[y + 24 + j] = __fmul_rn(dl2, __fadd_rn((float)v3, d3));
        }
        y += 32;
    }
}

// ---------------------------------------------------------------------------
// launchers
//
// Grid sizing lives here because Zig cannot express `<<< >>>`.  Errors are
// returned as the numeric cudaError_t (0 == cudaSuccess).
// ---------------------------------------------------------------------------

extern "C" int wk_launch_quantize_q8_0(const float *d_x, void *d_out_v,
                                        int nblocks, void *stream_v) {
    unsigned char *d_out = (unsigned char *)d_out_v;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (nblocks <= 0) return (int)cudaSuccess;
    const int threads = 128;
    if (nblocks >= 1024) {
        quantize_q8_0_batch<<<(nblocks - 1) / (threads / 8) + 1, threads, 0, stream>>>(d_x, d_out, nblocks);
        return (int)cudaGetLastError();
    }
    const int blocks = (nblocks + threads - 1) / threads;
    wk_k_quantize_q8_0<<<blocks, threads, 0, stream>>>(d_x, d_out, nblocks);
    return (int)cudaGetLastError();
}

// Host-stub address of the KV quantizer; the decode-graph path matches its
// captured nodes on this value (see `wk_func_copy_range`).
extern "C" void *wk_func_kv_quant(void) { return (void *)&wk_k_kv_quant; }

// 变体：目标行号从 DEVICE 读（`d_slot`，一个 int），行基址固定。
//
// 为什么（CUDA graph）：decode 的 KV 写入点每 token 前进一行。原 launcher 把
// `d_out + slot*row_bytes` 算在 host 上，graph 捕获后那个地址就被冻住了，
// 重放会把每个 token 的 k/v 都写回捕获时的行——数字全错且没有任何报错。
// 把 slot 放进设备内存后，指针和形状在捕获和重放之间完全一致，graph 无需
// 任何节点重定向（llama.cpp 就是这么做的：KV 视图固定、位置经设备张量传，
// 见 `ggml-cuda.cu:4706` 的 `properties_changed` 判据）。
//
// 只实现 `kind == 0`（f16，本仓库 decode 的默认 KV 类型）。其它类型由调用方
// 回退到 host-slot 的 `wk_launch_kv_quant`，那条路本来就带 graph 重定向。
__device__ void write_kv_slot(const float *__restrict__ x,
                                     unsigned char *__restrict__ out_base,
                                     const int *__restrict__ d_slot,
                                     int nblocks_per_row, int rows_this,
                                     int row_bytes, int kind, int cap)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = nblocks_per_row * rows_this;
    if (b >= total) return;
    const int row = b / nblocks_per_row;
    const int bi = b - row * nblocks_per_row;
    // `d_slot` 指向每步控制块（xd.h），读到的是本步的 KV 起始行。
    const int slot = cap ? (*d_slot + row) % cap : d_slot[XD_CTL_KV_SLOT] + row;
    const float *xb = x + (size_t)b * WK_QK8_0;
    // 块字节数随 kind 变（f16 64 / q8_0 34 / q4_0 18），所以先按 `bi` 定位
    // 块内偏移，再按 kind 决定块的写法；算术逐字照抄 `wk_k_kv_quant`。
    const int blk_bytes = (kind == 0) ? 64 : (kind == 1) ? 34 : 18;
    unsigned char *ob = out_base + (size_t)slot * row_bytes + (size_t)bi * blk_bytes;
    if (kind == 0) {
#pragma unroll
        for (int k = 0; k < WK_QK8_0; ++k) {
            const unsigned short h = wk_st_scale_bits(xb[k]);
            ob[2 * k] = (unsigned char)(h & 0xffu);
            ob[2 * k + 1] = (unsigned char)(h >> 8);
        }
        return;
    }
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < WK_QK8_0; ++k) {
        const float a = fabsf(xb[k]);
        if (a > amax) amax = a;
    }
    if (kind == 1) {
        const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inv = amax > 0.0f ? 1.0f / scale : 0.0f;
        wk_store_scale(ob, scale);
        signed char *qs = (signed char *)(ob + 2);
#pragma unroll
        for (int k = 0; k < WK_QK8_0; ++k) {
            const float v = xb[k] * inv;
            int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            qs[k] = (signed char)q;
        }
        return;
    }
    // kind == 2, block_q4_0.
    {
        const float scale = amax > 0.0f ? amax / 8.0f : 1.0f;
        const float inv = amax > 0.0f ? 1.0f / scale : 0.0f;
        wk_store_scale(ob, scale);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float v0 = xb[k] * inv;
            const float v1 = xb[16 + k] * inv;
            int q0 = (int)(v0 + (v0 >= 0.0f ? 0.5f : -0.5f)) + 8;
            int q1 = (int)(v1 + (v1 >= 0.0f ? 0.5f : -0.5f)) + 8;
            if (q0 > 15) q0 = 15;
            if (q0 < 0) q0 = 0;
            if (q1 > 15) q1 = 15;
            if (q1 < 0) q1 = 0;
            ob[2 + k] = (unsigned char)(q0 | (q1 << 4));
        }
    }
}

extern "C" __global__ void wk_k_kv_quant_dslot(const float *x,unsigned char *out,const int *ctl,int nb,int rows,int bytes,int kind){
    write_kv_slot(x,out,ctl,nb,rows,bytes,kind,0);
}
static __global__ void ring_store(const float *x,unsigned char *out,const int *pos,int nb,int bytes,int kind,int cap,int tokens){
    write_kv_slot(x,out,pos,nb,tokens,bytes,kind,cap);
}
static __global__ void ring_plain(const float *x,unsigned char *out,const int *pos,int n,int kind,int cap){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    size_t index=(size_t)((*pos+int(blockIdx.y))%cap)*n+i;
    x+=blockIdx.y*n;
    if(kind<0)((float *)out)[index]=x[i];else ((unsigned short *)out)[index]=wk_st_scale_bits(x[i]);
}
extern "C" int wk_graph_store(const float *x,unsigned char *out,const int *pos,int n,int bytes,int kind,int cap,int tokens,cudaStream_t s){
    if(kind<=0) ring_plain<<<dim3((n+255)/256,tokens),256,0,s>>>(x,out,pos,n,kind,cap);
    else ring_store<<<(tokens*(n/32)+127)/128,128,0,s>>>(x,out,pos,n/32,bytes,kind,cap,tokens);
    return cudaGetLastError();
}
extern "C" int wk_launch_kv_quant_dslot(const float *d_x, void *d_out_base,
                                         const int *d_slot, int nblocks_per_row,
                                         int rows_this, int row_bytes, int kind,
                                         void *stream_v)
{
    if (nblocks_per_row <= 0 || rows_this <= 0) return (int)cudaSuccess;
    const int total = nblocks_per_row * rows_this;
    const int threads = 128;
    const int blocks = (total + threads - 1) / threads;
    wk_k_kv_quant_dslot<<<blocks, threads, 0, (cudaStream_t)stream_v>>>(
        d_x, (unsigned char *)d_out_base, d_slot, nblocks_per_row, rows_this,
        row_bytes, kind);
    return (int)cudaGetLastError();
}

extern "C" void *wk_func_kv_quant_dslot(void) { return (void *)&wk_k_kv_quant_dslot; }

// `nblocks` = number of 32-element blocks in the rows being written.
extern "C" int wk_launch_kv_quant(const float *d_x, void *d_out_v, int nblocks,
                                   int kind, void *stream_v)
{
    unsigned char *d_out = (unsigned char *)d_out_v;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (nblocks <= 0) return (int)cudaSuccess;
    const int threads = 128;
    const int blocks = (nblocks + threads - 1) / threads;
    wk_k_kv_quant<<<blocks, threads, 0, stream>>>(d_x, d_out, nblocks, kind);
    return (int)cudaGetLastError();
}

// Type dispatch for dequantization.  `ttype` is the WK_TT_* id from api.h,
// which mirrors src/gguf.zig's TensorType enumeration.  Native block sizes are
// the ones in vecdotq.cuh (WK_BYTES_*), not the 256-element GGUF row framing.
//
// The switch is factored into wk_launch_dequantize() so the row entry point
// below shares it: both differ only in how they compute `nblocks`.
static int wk_launch_dequantize_impl(int ttype, const void *d_src_v, float *d_dst,
                                      int nblocks, void *stream_v) {
    const unsigned char *d_src = (const unsigned char *)d_src_v;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (nblocks <= 0) return (int)cudaSuccess;
    const int threads = 128;
    const int blocks = (nblocks + threads - 1) / threads;
    switch (ttype) {
        case WK_TT_Q8_0:
            wk_k_dequantize_q8_0<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_Q4_0:
            wk_k_dequantize_q4_0<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_Q4_1:
            wk_k_dequantize_q4_1<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ4_NL:
            wk_k_dequantize_iq4_nl<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_F16:
            wk_k_dequantize_f16<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_BF16:
            wk_k_dequantize_bf16<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_F32:
            wk_k_copy_f32<<<blocks, threads, 0, stream>>>((const float *)d_src_v, d_dst,
                                                           nblocks);
            break;
        case WK_TT_Q2_K:
            wk_k_dequantize_q2_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_Q3_K:
            wk_k_dequantize_q3_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_Q4_K:
            wk_k_dequantize_q4_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_Q5_K:
            wk_k_dequantize_q5_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_Q6_K:
            wk_k_dequantize_q6_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ4_XS:
            wk_k_dequantize_iq4_xs<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ3_XXS:
            wk_k_dequantize_iq3_xxs<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ3_S:
            wk_k_dequantize_iq3_s<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ2_XXS:
            wk_k_dequantize_iq2_xxs<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ2_XS:
            wk_k_dequantize_iq2_xs<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ2_S:
            wk_k_dequantize_iq2_s<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ1_S:
            wk_k_dequantize_iq1_s<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        case WK_TT_IQ1_M:
            wk_k_dequantize_iq1_m<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, nullptr);
            break;
        default:
            return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

// Native block geometry for a type, for the Zig caller's row-offset math.
// Returns 0 on an unknown type; otherwise *block_elems / *block_bytes are set.
// Lives in convert.cu rather than mmvq.cu because both files need it and each
// .cu is a separate translation unit.
extern "C" int wk_quant_geom(int ttype, int *block_elems, int *block_bytes) {
    switch (ttype) {
        case WK_TT_Q8_0:    if (block_elems) *block_elems = 32;  if (block_bytes) *block_bytes = WK_BYTES_Q8_0;    return 1;
        case WK_TT_Q4_0:    if (block_elems) *block_elems = 32;  if (block_bytes) *block_bytes = WK_BYTES_Q4_0;    return 1;
        case WK_TT_Q4_1:    if (block_elems) *block_elems = 32;  if (block_bytes) *block_bytes = WK_BYTES_Q4_1;    return 1;
        case WK_TT_Q5_0:    if (block_elems) *block_elems = 32;  if (block_bytes) *block_bytes = WK_BYTES_Q5_0;    return 1;
        case WK_TT_Q5_1:    if (block_elems) *block_elems = 32;  if (block_bytes) *block_bytes = WK_BYTES_Q5_1;    return 1;
        case WK_TT_IQ4_NL:  if (block_elems) *block_elems = 32;  if (block_bytes) *block_bytes = WK_BYTES_IQ4_NL;  return 1;
        case WK_TT_F16:
        case WK_TT_BF16:    if (block_elems) *block_elems = 32;  if (block_bytes) *block_bytes = 64;               return 1;
        case WK_TT_F32:     if (block_elems) *block_elems = 32;  if (block_bytes) *block_bytes = 128;              return 1;
        case WK_TT_Q2_K:    if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_Q2_K;    return 1;
        case WK_TT_Q3_K:    if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_Q3_K;    return 1;
        case WK_TT_Q4_K:    if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_Q4_K;    return 1;
        case WK_TT_Q5_K:    if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_Q5_K;    return 1;
        case WK_TT_Q6_K:    if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_Q6_K;    return 1;
        case WK_TT_IQ1_S:   if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_IQ1_S;   return 1;
        case WK_TT_IQ1_M:   if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_IQ1_M;   return 1;
        case WK_TT_IQ2_XXS: if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_IQ2_XXS; return 1;
        case WK_TT_IQ2_XS:  if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_IQ2_XS;  return 1;
        case WK_TT_IQ2_S:   if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_IQ2_S;   return 1;
        case WK_TT_IQ3_XXS: if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_IQ3_XXS; return 1;
        case WK_TT_IQ3_S:   if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_IQ3_S;   return 1;
        case WK_TT_IQ4_XS:  if (block_elems) *block_elems = 256; if (block_bytes) *block_bytes = WK_BYTES_IQ4_XS;  return 1;
        default:             return 0;  // type has no CUDA implementation
    }
}

// 同 `wk_launch_dequantize_impl`，但每块的源偏移来自设备表 `d_blk_off`
// （由 `wk_k_row_block_off` 展开）。`nblocks` 这里是 total = rows * 该行块数。
static int wk_launch_dequantize_impl_off(int ttype, const unsigned char *d_src,
                                          float *d_dst, int nblocks,
                                          const int *d_blk_off, void *stream_v) {
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (nblocks <= 0) return (int)cudaSuccess;
    const int threads = 128;
    const int blocks = (nblocks + threads - 1) / threads;
    switch (ttype) {
        case WK_TT_Q8_0:    wk_k_dequantize_q8_0<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_Q4_0:    wk_k_dequantize_q4_0<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_Q4_1:    wk_k_dequantize_q4_1<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ4_NL:  wk_k_dequantize_iq4_nl<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_F16:     wk_k_dequantize_f16<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_BF16:    wk_k_dequantize_bf16<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_Q2_K:    wk_k_dequantize_q2_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_Q3_K:    wk_k_dequantize_q3_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_Q4_K:    wk_k_dequantize_q4_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_Q5_K:    wk_k_dequantize_q5_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_Q6_K:    wk_k_dequantize_q6_k<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ4_XS:  wk_k_dequantize_iq4_xs<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ3_XXS: wk_k_dequantize_iq3_xxs<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ3_S:   wk_k_dequantize_iq3_s<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ2_XXS: wk_k_dequantize_iq2_xxs<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ2_XS:  wk_k_dequantize_iq2_xs<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ2_S:   wk_k_dequantize_iq2_s<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ1_S:   wk_k_dequantize_iq1_s<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        case WK_TT_IQ1_M:   wk_k_dequantize_iq1_m<<<blocks, threads, 0, stream>>>(d_src, d_dst, nblocks, d_blk_off); break;
        default:             return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_dequantize(int ttype, const void *d_src, float *d_dst,
                                     int nblocks, void *stream) {
    return wk_launch_dequantize_impl(ttype, d_src, d_dst, nblocks, stream);
}

// Row entry point: dequantize `cols` floats starting at d_src_row.  Mirrors
// src/backends/cpu/backend.zig dequantRowInto, which walks the row in row-block units
// and never allocates.  `cols` must be a multiple of the type's native block
// size (for the 32-element family -- q4_0, q4_1, q5_0, q5_1, iq4_nl, q8_0 --
// the byte offset of a row is still cols/block_elems*block_bytes, so any
// natural GGUF width works; we do NOT require cols % 256 == 0).
extern "C" int wk_launch_dequantize_row(int ttype, const void *d_src_row,
                                         float *d_dst, int cols, void *stream) {
    if (cols <= 0) return (int)cudaSuccess;
    int block_elems = 0, block_bytes = 0;
    if (!wk_quant_geom(ttype, &block_elems, &block_bytes)) return (int)cudaErrorInvalidValue;
    (void)block_bytes;
    if (cols % block_elems != 0) return (int)cudaErrorInvalidValue;
    return wk_launch_dequantize_impl(ttype, d_src_row, d_dst, cols / block_elems,
                                      stream);
}

// 把 `ctl[XD_CTL_TOK + r]` 展开成"第 r 行、第 b 块的源字节偏移"表。
//
// 为什么要有这个 kernel：`d_ctl` 是**设备**指针，主机侧解引用它直接段错误
// （这条路径此前从未真正跑过 —— 调用点被 `graphDirect` 绕过）。行号只能在
// GPU 上读，所以先在这里展开成一张表，再交给各类型的解码 kernel。
//
// 表布局：`out[r * nblocks + b] = tok[r] * row_bytes + b * block_bytes`。
__global__ void wk_k_row_block_off(const int *__restrict__ d_ctl, int rows,
                                    int nblocks, int row_bytes, int block_bytes,
                                    int *__restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * nblocks;
    if (i >= total) return;
    const int r = i / nblocks;
    const int b = i - r * nblocks;
    out[i] = d_ctl[XD_CTL_TOK + r] * row_bytes + b * block_bytes;
}

// 与 `wk_k_row_block_off` 相同，但行号直接来自调用方上传的 token 列表，
// 不受控制块 `XD_CTL_TOKENS`（16）行上限约束，用于直通 prefill 的整块嵌入。
__global__ void wk_k_row_block_off_list(const int *__restrict__ d_tok, int rows,
                                         int nblocks, int row_bytes, int block_bytes,
                                         int *__restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * nblocks;
    if (i >= total) return;
    const int r = i / nblocks;
    const int b = i - r * nblocks;
    out[i] = d_tok[r] * row_bytes + b * block_bytes;
}

// 行反量化，行号来自设备控制块（第 r 行是 `ctl[XD_CTL_TOK + r]`）。
//
// `d_dst` 是连续排布的 `rows` 行，每行 `cols` 个 float。三个参数
// （`d_src_base`/`row_bytes`/`cols`/`d_ctl`/`rows`）全是模型常量，所以整条
// 路径可以录进图 —— 这是 embedding 能留在 capture 区间里的前提。
//
// `*scratch` 是调用方常驻的设备缓冲（至少 `rows * nblocks` 个 int），用来放
// 展开出来的偏移表；由后端在 `allocScratch` 时按上界分配，capture 内不分配。
extern "C" int wk_launch_dequantize_rows_ctl(int ttype, const void *d_src_base,
                                              float *d_dst, int cols, int row_bytes,
                                              const int *d_ctl, int rows,
                                              int *scratch, int scratch_ints,
                                              void *stream_v) {
    if (cols <= 0 || rows <= 0) return (int)cudaSuccess;
    if (d_ctl == nullptr || row_bytes <= 0 || d_dst == nullptr || d_src_base == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (rows > XD_CTL_TOKENS) return (int)cudaErrorInvalidValue;
    int block_elems = 0, block_bytes = 0;
    if (!wk_quant_geom(ttype, &block_elems, &block_bytes)) return (int)cudaErrorInvalidValue;
    if (cols % block_elems != 0) return (int)cudaErrorInvalidValue;
    const int nblocks = cols / block_elems;
    const int total = rows * nblocks;
    if (scratch == nullptr || scratch_ints < total) return (int)cudaErrorInvalidValue;
    // f32 embedding 表在 GGUF 里基本不存在（`token_embd` 总是量化的），
    // `wk_quant_geom` 对它的 block_bytes 是 128，偏移表照样成立，
    // 但 F32 走的是拷贝 kernel 不是解量化，这里直接拒绝让上层退 CPU。
    if (ttype == WK_TT_F32) return (int)cudaErrorInvalidValue;
    {
        const int threads = 128;
        const int blocks = (total + threads - 1) / threads;
        wk_k_row_block_off<<<blocks, threads, 0, (cudaStream_t)stream_v>>>(
            d_ctl, rows, nblocks, row_bytes, block_bytes, scratch);
        const cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return (int)rc;
    }
    return wk_launch_dequantize_impl_off(ttype, (const unsigned char *)d_src_base, d_dst,
                                          total, scratch, stream_v);
}

// 批量行反量化：行号来自设备端 token 列表（长度不受 16 行控制块限制）。
extern "C" int wk_launch_dequantize_rows_tok(int ttype, const void *d_src_base,
                                              float *d_dst, int cols, int row_bytes,
                                              const int *d_tok, int rows,
                                              int *scratch, int scratch_ints,
                                              void *stream_v) {
    if (cols <= 0 || rows <= 0) return (int)cudaSuccess;
    if (d_tok == nullptr || row_bytes <= 0 || d_dst == nullptr || d_src_base == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    int block_elems = 0, block_bytes = 0;
    if (!wk_quant_geom(ttype, &block_elems, &block_bytes)) return (int)cudaErrorInvalidValue;
    if (cols % block_elems != 0) return (int)cudaErrorInvalidValue;
    const int nblocks = cols / block_elems;
    const int total = rows * nblocks;
    if (scratch == nullptr || scratch_ints < total) return (int)cudaErrorInvalidValue;
    if (ttype == WK_TT_F32) return (int)cudaErrorInvalidValue;
    {
        const int threads = 128;
        const int blocks = (total + threads - 1) / threads;
        wk_k_row_block_off_list<<<blocks, threads, 0, (cudaStream_t)stream_v>>>(
            d_tok, rows, nblocks, row_bytes, block_bytes, scratch);
        const cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return (int)rc;
    }
    return wk_launch_dequantize_impl_off(ttype, (const unsigned char *)d_src_base, d_dst,
                                          total, scratch, stream_v);
}
// ---------------------------------------------------------------------------
// device kernel: MMQ activation quantizer (block_q8_1_mmq)
// ---------------------------------------------------------------------------
// PORT of ggml-cuda/quantize.cu:456 quantize_mmq_q8_1 with ds_layout = D4 and
// scatter = false.
//
// The point of this kernel is that it does the TRANSPOSE, not the matvec:
//   1. the row is cut into 128-value blocks (4 groups of 32);
//   2. each group of 32 is quantized against ITS OWN absmax (so one scale per
//      32 values, exactly like block_q8_1), and the 4 int8 pack into one char4
//      written as a single 32-bit store;
//   3. the 4 scales go into d4[0..3].
// Because the destination is already grouped by 128 and 4-value-packed, the
// matvec kernel can copy a whole block into smem with plain int moves -- no
// shuffling, no per-element arithmetic.  That is what lets the tile kernel
// bring its activation tile down to J*40 B and stop keeping a separate int8
// staging array.
//
// Layout of the OUTPUT (per token row, `cols` values):
//   for k_block in cols/128:
//     wk_block_q8_1_mmq = { float d4[4]; int8 qs[128]; }
//   The qs order within a block is the natural element order (group g holds
//   values 32g..32g+31), NOT a strided sub-lane order -- the transpose
//   upstream refers to is the 128-grouping itself.
//
// One thread handles 4 consecutive values; 8 threads cooperate on one group of
// 32 (vals_per_scale/4 == 8) via __shfl_xor.  Threads are laid out so that
// lane == (i0/4) % 32, which is what makes the shuffles land inside a group.
__global__ void wk_k_quantize_q8_1_mmq(const float *__restrict__ x,
                                        wk_block_q8_1_mmq *__restrict__ y,
                                        int nblocks_k,   // 128-value blocks per row
                                        int nrows) {
    // i0 = 4 * global thread index; blockIdx.y is the token row.
    const int i0 = (int)(blockDim.x * blockIdx.x + threadIdx.x) * 4;
    const int row = blockIdx.y;
    if (row >= nrows) return;
    if (i0 >= nblocks_k * WK_QK8_1_MMQ) return;

    const float4 *x4 = (const float4 *)(x + (size_t)row * (size_t)nblocks_k * WK_QK8_1_MMQ);
    wk_block_q8_1_mmq *yr = y + (size_t)row * (size_t)nblocks_k;

    const int k_block = i0 / WK_QK8_1_MMQ;   // which 128-value block
    const int iqs     = i0 % WK_QK8_1_MMQ;   // element index inside the block

    const float4 xi = x4[i0 / 4];

    // absmax over these 4 values, then across the 8 threads of this 32-group.
    // vals_per_scale/8 == 4 -> offsets 4,2,1 (llama.cpp quantize.cu:497).
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = WK_QK8_1 / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset, 32));
    }

    // D4 layout: no partial sum is needed, so `sum` is never computed.
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = (char)roundf(xi.x * d_inv);
    q.y = (char)roundf(xi.y * d_inv);
    q.z = (char)roundf(xi.z * d_inv);
    q.w = (char)roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;

    // One 32-bit store for the 4 int8 (upstream: "for better memory bandwidth").
    char4 *yqs4 = (char4 *)yr[k_block].qs;
    yqs4[iqs / 4] = q;

    // One scale per 32 values, written by the first thread of each group.
    if (iqs % 32 == 0) {
        yr[k_block].d4[iqs / 32] = d;
    }
}

// Host launcher.  `nblocks_k` is the number of 128-VALUE blocks per row (so
// `cols / 128`), and `nrows` the token count.  Both rows and blocks are
// flattened into one 2-D grid, matching the upstream num_blocks(block_num_x,
// ne1, ...) shape.
extern "C" int wk_launch_quantize_q8_1_mmq(const float *d_x, void *d_y_v,
                                            int nblocks_k, int nrows,
                                            void *stream_v) {
    wk_block_q8_1_mmq *d_y = (wk_block_q8_1_mmq *)d_y_v;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (nblocks_k <= 0 || nrows <= 0) return (int)cudaSuccess;
    // 4 values per thread: blockDim covers whole 128-value blocks.
    const int vals = nblocks_k * WK_QK8_1_MMQ;
    const int threads = 256;
    const int blocks = (vals / 4 + threads - 1) / threads;
    dim3 grid((unsigned)blocks, (unsigned)nrows);
    wk_k_quantize_q8_1_mmq<<<grid, threads, 0, stream>>>(d_x, d_y, nblocks_k, nrows);
    return (int)cudaGetLastError();
}

static __global__ void gather_plain(const void *w,float *out,const int *id,int n,int type,int stride){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    size_t j=(size_t)id[blockIdx.y*stride]*n+i;
    out += (size_t)blockIdx.y*n;
    if(type==WK_TT_F32)out[i]=((const float*)w)[j];
    else {unsigned u=((const unsigned short*)w)[j];out[i]=type==WK_TT_F16?__half2float(__ushort_as_half(u)):__uint_as_float(u<<16);}
}
extern "C" int wk_graph_gather(int type,const void *w,float *out,int n,int bytes,const int *ctl,int *scratch,cudaStream_t s){
    if(type==WK_TT_F32||type==WK_TT_F16||type==WK_TT_BF16){gather_plain<<<(n+255)/256,256,0,s>>>(w,out,ctl+XD_CTL_TOK,n,type,0);return cudaGetLastError();}
    return wk_launch_dequantize_rows_ctl(type,w,out,n,bytes,ctl,1,scratch,n,s);
}

// 图重放时从设备端起点取词元。逐行控制块供后续草稿上下文使用，
// 量化嵌入沿用同一张原始 GGUF 表，偏移单位与逐行反量化相同。
static __global__ void prompt_offsets(const int *ids, const int *base, int *controls, int blocks,
                                      int row_bytes, int block_bytes, int *offsets) {
    const int row = blockIdx.x, pos = *base + row, id = ids[pos];
    if (!threadIdx.x) {
        controls[row*XD_CTL_INTS + XD_CTL_POS] = pos;
        controls[row*XD_CTL_INTS + XD_CTL_TOK] = id;
    }
    for (int i = threadIdx.x; i < blocks; i += blockDim.x)
        offsets[row*blocks+i] = id*row_bytes + i*block_bytes;
}

extern "C" int wk_graph_gather_prompt(int type, const void *w, float *out, int cols, int row_bytes,
                                       const int *ids, const int *base, int *controls, int rows,
                                       int *offsets, cudaStream_t stream) {
    const bool plain = type == WK_TT_F32 || type == WK_TT_F16 || type == WK_TT_BF16;
    int elems = 1, bytes = 0;
    if (!plain && (!wk_quant_geom(type, &elems, &bytes) || cols % elems)) return cudaErrorInvalidValue;
    const int blocks = plain ? 0 : cols / elems;
    prompt_offsets<<<rows,32,0,stream>>>(ids,base,controls,blocks,row_bytes,bytes,offsets);
    cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    if (plain) {
        gather_plain<<<dim3((cols+255)/256,rows),256,0,stream>>>(w,out,controls+XD_CTL_TOK,cols,type,XD_CTL_INTS);
        return cudaGetLastError();
    }
    return wk_launch_dequantize_impl_off(type, (const unsigned char *)w, out, rows*blocks, offsets, stream);
}
