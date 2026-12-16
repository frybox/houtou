// vecdotq.cuh -- block dot products for EVERY quant type the CPU backend
// supports (device side).  One function per (weight type, activation type)
// pair, each folding one block into an `acc` float.
//
// ---------------------------------------------------------------------------
// WHY THE ACCUMULATION ORDER IS MIRRORED FROM src/backends/cpu/x86, NOT UPSTREAM
// ---------------------------------------------------------------------------
// The GPU result must agree with the CPU backend's, so the float expression of
// every block is copied from this repo's CPU kernels rather than from
// ggml/src/ggml-cuda/vecdotq.cuh (whose warp-level tree reductions a per-row
// thread cannot reproduce anyway -- see the mmvq.cu header for why we do not
// use a warp reduction at all).
//
// Two rules follow and are obeyed everywhere below:
//   1. Integer domain first.  Every per-block integer sum is computed in int32
//      (dp4a / shifts) exactly like the CPU `*_scalar` reference, so the integer
//      intermediate is bit-identical.  No float op happens before
//      `scale * (float)isum`.
//   2. No fma contraction.  This host's default (highest) CPU tier is the
//      AVX-512 VNNI path (kernels512.c), whose form is
//      `sumf += dx*dy*(float)sumi` -- multiply rounded, then multiply, then add,
//      NOT the AVX2 tier's `fma(d, cvtepi32(sumi), acc)`.  Plain `*`/`+` is
//      unsafe under nvcc's default contraction, hence `__fmul_rn`/`__fadd_rn`
//      throughout (same reasoning as the Q8_0 note in the file this replaces).
//
// ---------------------------------------------------------------------------
// MANIFEST (checked against src/backends/cpu/backend.zig loadLinear / dequantRowFnFor,
// the CPU backend's own quant support list):
//   32-element native blocks, Q8_0 activation (34 B / 32 elems):
//     q8_0 q4_0 q4_1 q5_0 q5_1 iq4_nl
//   256-element native blocks, Q8_K activation (292 B / 256 elems):
//     q2_k q3_k q4_k q5_k q6_k
//     iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs
//   plus f32 weights, which use a separate kernel in mmvq.cu.
// The 32-element types are framed into 256-element GGUF row-blocks on disk, but
// the dot loops below still walk them in 32-element units, because that is the
// unit their activation (Q8_0) carries.
#ifndef WK_CUDA_VECDOTQ_CUH
#define WK_CUDA_VECDOTQ_CUH

#include <cstring>
#include "common.cuh"
#include "iq_tables.cuh"

// ---------------------------------------------------------------------------
// Block geometry: NATIVE block sizes, not the GGUF row-block framing (mmvq.cu
// and convert.cu loop over row blocks and call these per native block).
// ---------------------------------------------------------------------------
#define WK_QK_K 256   // K-quant / IQ super-block size
#define WK_QK8K 256   // Q8_K block size (activation side of the K/IQ family)

// Native block byte sizes (ggml-quants.c: sizeof(block_*)).
#define WK_BYTES_Q8_0    34
#define WK_BYTES_Q4_0    18
#define WK_BYTES_Q4_1    20
#define WK_BYTES_Q5_0    22
#define WK_BYTES_Q5_1    24
#define WK_BYTES_IQ4_NL  18
#define WK_BYTES_Q2_0    18    // f16 d + 16 字节 qs，64 元素
#define WK_BYTES_Q2_K    84
#define WK_BYTES_Q3_K    110
#define WK_BYTES_Q4_K    144
#define WK_BYTES_Q5_K    176
#define WK_BYTES_Q6_K    210
#define WK_BYTES_IQ1_S   50
#define WK_BYTES_IQ1_M   56
#define WK_BYTES_IQ2_XXS 66
#define WK_BYTES_IQ2_XS  74
#define WK_BYTES_IQ2_S   82
#define WK_BYTES_IQ3_XXS 98
#define WK_BYTES_IQ3_S   110
#define WK_BYTES_IQ4_XS  136
#define WK_BYTES_Q8_K    292  // 4 + 256 + 32

#ifdef WK_HOST_REF
// Verification harness only (/tmp, never built into the library): the same
// functions compiled for the host so one source of truth covers both sides.
#define WK_DEV inline
#else
#define WK_DEV __device__ __forceinline__
#endif

// ===========================================================================
// small shared helpers
// ===========================================================================

// little-endian loads (block payloads are only 2-byte aligned)
// Two 16-bit generic-address loads instead of four 8-bit ones.
//
// WHY: written as the obvious `p[0] | p[1]<<8 | ...` byte chain, nvcc emits
// FOUR `ld.global.u8` per logical 32-bit word (verified in PTX for
// -arch=sm_89; `__builtin_memcpy`, a packed struct and `__ldg` on a
// `const unsigned*` ALL still produce four, because nvcc cannot prove
// alignment from a `unsigned char *`).  Every IQ type's inner loop calls this,
// so the family was issuing 4x the memory instructions per weight word.
//
// MEASURED (mb_ld.cu, 2 GB >L2 buffer, 98-byte-strided walk, 24 words/block,
// i.e. the real IQ3_XXS access pattern): 4x u8 = 742.9 GB/s, 2x u16 = 841.8
// GB/s, so the byte chain was costing 13% of the pure-load bandwidth.
//
// WHY NOT a single u32: q3_K's `scales` field sits at offset 96 of a 110-byte
// block, i.e. only 2-byte aligned, and a 32-bit load there faults with
// "misaligned address" (measured).  Every weight block base IS even (all block
// sizes are: q3_K 110, iq3_xxs 98, q8_0 34, ...), so a 2-byte-aligned u16 load
// is always legal.  That is the widest safe load here.
//
// WHY generic `ld`, not `ld.global`: the same helper is also called on buffers
// that are not in the global address space, and a forced-.global load faults
// with the misleadingly DELAYED message "operation not supported on
// global/shared address space" surfacing at the *next* cudaMemcpy (measured at
// startup on the 20480 B norm-weight upload).  Generic `ld` resolves the space
// at runtime, which is what the byte chain compiled to anyway.
//
// WHY the `"memory"` clobber is mandatory (measured regression, 2026-11): the
// asm tells the compiler it has NO side effects and reads no memory, so ptxas
// is free to reorder it relative to ordinary stores.  The q4_k SPLIT part body
// (wk_vec_dot_q4_k_q8_k_part) writes the local `w8[16]` and reads it back
// through wk_ld_u32 inside one small unrolled loop; without the clobber the
// loads get scheduled before the stores and the dot reads the PREVIOUS
// iteration's w8 -- Q4_K_M/Q3_K decode decodes to garble while every
// direct-call test of this very loader passes (a plain buffer has no reorder
// opportunity), and SPLIT=0/coop happens to schedule fine.  The 6233a1d
// byte-chain version could not misbehave because `p[0]|p[1]<<8|...` is an
// ordinary tracked memory read.  Do not drop the clobber to "simplify" the
// asm; it is the only thing standing between this and silent corruption.
WK_DEV unsigned short wk_ld_u16_low(const unsigned char *p) {
    unsigned short v;
    asm("ld.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}
WK_DEV unsigned int wk_ld_u32(const unsigned char *p) {
    const unsigned int lo = wk_ld_u16_low(p);
    const unsigned int hi = wk_ld_u16_low(p + 2);
    return lo | (hi << 16);
}
WK_DEV unsigned short wk_ld_u16(const unsigned char *p) {
    // Same defect as wk_ld_u32 above, same fix: the byte chain
    // `p[0] | p[1]<<8` compiles to TWO ld.global.u8 because nvcc cannot prove
    // the alignment of an `unsigned char *`.  Every block payload is at least
    // 2-byte aligned (all block sizes are even, and every u16 field sits at an
    // even offset inside them), so delegate to the same generic `ld.u16`.
    return wk_ld_u16_low(p);
}
WK_DEV float wk_f16_at(const unsigned char *p, int off) {
    return wk_ld_scale(p + off);  // common.cuh: f16 bits -> f32 (exact)
}
WK_DEV float wk_ld_f32(const unsigned char *p) {
    return __uint_as_float(wk_ld_u32(p));
}

// Expand a 7-bit IQ sign code (bit 7 = popcount parity; see ksigns_iq2xs)
// into an 8-way 0x00/0xFF sign mask, one lane per element.  Same expansion as
// the upstream unpack_ksigns (ggml-cuda/vecdotq.cuh) so the __vsub4 negation
// in the IQ dots below is bit-identical to the scalar ksigns_iq2xs /
// kmask_iq2xs path.  The *0x01010101 broadcast is safe because the operand is
// < 256 (no cross-byte carry).
WK_DEV unsigned int wk_iq_signs8(unsigned int v7) {
    const unsigned int p = __popc(v7) & 1u;
    return (v7 ^ (p << 7)) * 0x01010101u;
}

// One 8-element IQ2_XS group as two dp4a, shared by every IQ2_XS body so the
// grid/sign expansion exists once.  `v` is the u16 index: low 9 bits select the
// `iq2xs_grid` entry (8 packed int8 values), high 7 bits are the sign mask code.
WK_DEV int wk_iq2xs_group_dp4a(unsigned short v,
                                                const signed char *q8, int sumi) {
    const unsigned long long g = iq2xs_grid[v & 511];
    const int g1 = (int)(unsigned int)(g & 0xFFFFFFFFull);
    const int g2 = (int)(unsigned int)(g >> 32);
    const unsigned int sgn = wk_iq_signs8(v >> 9);
    const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
    const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
    sumi = wk_dp4a(__vsub4(g1 ^ s0, s0),
                    (int)wk_ld_u32((const unsigned char *)q8), sumi);
    sumi = wk_dp4a(__vsub4(g2 ^ s1, s1),
                    (int)wk_ld_u32((const unsigned char *)q8 + 4), sumi);
    return sumi;
}


// Four 4-bit indices -> the four int8 table values, in index order, as one
// packed 32-bit word ready for wk_dp4a.  Ported from the CUDA branch of
// llama.cpp's `get_int_from_table_16` (ggml-cuda/vecdotq.cuh:60).  A 16-entry
// byte table cannot be indexed directly on the GPU, but __byte_perm selects
// bytes with 3-bit indices: two perms cover the low/high 8 bytes of the table
// and a third picks between them on bit 3 (`0x32103210 | ((q4&0x88888888)>>1)`).
//
// `tab` must be four adjacent 32-bit words (16 bytes) of int8 values, which is
// exactly the layout of kvalues_iq4nl.  The single word returned holds the
// values for the four indices packed in `q4`'s bytes, low byte first -- the
// same order wk_dp4a folds them in.
// The two words the loop below needs: `.x` gathers the LOW nibbles of the four
// index bytes, `.y` the HIGH nibbles -- each is one packed int8 word ready for
// wk_dp4a against the matching half of the activation.
WK_DEV int2 wk_iq4nl_lut16(unsigned int q4, const int8_t *tab) {
    const uint32_t *t32 = (const uint32_t *)tab;
    const unsigned int sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    unsigned int tmp[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned int sh = 16u * (unsigned int)i;
        const unsigned int low  = __byte_perm(t32[0], t32[1], q4 >> sh);
        const unsigned int high = __byte_perm(t32[2], t32[3], q4 >> sh);
        tmp[i] = __byte_perm(low, high, sel >> sh);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420),
                     (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}
// 把 16 字节表预先装进寄存器后调用，避免 wk_ld_u32 的 memory clobber 在每次
// 查表时迫使编译器重新从全局内存载入 t32[0..3]（IQ4_XS 的每个 32 元素组要
// 调四次，热循环里这个重复载入很贵）。
WK_DEV int2 wk_iq4nl_lut16_lv(unsigned int q4, unsigned int t0, unsigned int t1,
                              unsigned int t2, unsigned int t3) {
    const unsigned int sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    unsigned int tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned int sh = 16u * (unsigned int)i;
        const unsigned int low = __byte_perm(t0, t1, q4 >> sh);
        const unsigned int high = __byte_perm(t2, t3, q4 >> sh);
        tmp[i] = __byte_perm(low, high, sel >> sh);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420),
                     (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}

// len consecutive int8 x int8 dot products.  Integer-only, so the association
// order is irrelevant to the result; __dp4a folds four int8 products into one
// (sm_61+), the tail is scalar so any len stays correct.
// Same dot, but for a `w` that is LOCAL scratch (a stack `signed char[16]`
// the caller just filled) rather than the weight stream.  `wk_ld_u32` carries
// a `"memory"` clobber -- mandatory, see its comment, because it is also used
// to read back such scratch in a write-then-read loop -- and that clobber
// makes every load a full compiler barrier.  Reading the scratch through
// ordinary indexing instead keeps the values in registers and costs nothing:
// `w8` is 16 bytes, so the four 32-bit words are already adjacent scalars.
//
// Byte order is irrelevant to the result here: `wk_dp4a` folds the four int8
// products of the two words it is handed, and the plain path multiplies the
// same four element pairs.  Both accumulate into `s` one group of four at a
// time, in the same order, so the two are bit-identical.
WK_DEV int wk_dot_i8_local(const signed char *w, const signed char *a, int len) {
    int s = 0;
    const int n4 = len & ~3;
    for (int i = 0; i < n4; i += 4) {
        // `w` is local: plain tracked reads, so no barrier is needed on it.
        int aw;
        memcpy(&aw, w + i, 4);
        // `a` is the q8_K activation stream -- real global memory, so it keeps
        // the asm loader (and its clobber) for the same reason as
        // `wk_dot_i8`: a byte-chain read here is four `ld.global.u8`.
        s = wk_dp4a(aw, wk_ld_u32((const unsigned char *)a + i), s);
    }
    for (int i = n4; i < len; ++i) s += (int)w[i] * (int)a[i];
    return s;
}

WK_DEV int wk_dot_i8(const signed char *w, const signed char *a, int len) {
    int s = 0;
    const int n4 = len & ~3;
    for (int i = 0; i < n4; i += 4)
        s = wk_dp4a(wk_ld_u32((const unsigned char *)w + i),
                    wk_ld_u32((const unsigned char *)a + i), s);
    for (int i = n4; i < len; ++i) s += (int)w[i] * (int)a[i];
    return s;
}

// ---------------------------------------------------------------------------
// Q8_K activation block accessors.  Layout (ggml-quants.c: block_q8_K):
//   float d @0 ; int8_t qs[256] @4 ; int16_t bsums[16] @260 ; 292 B total.
// ---------------------------------------------------------------------------
WK_DEV const signed char *wk_q8k_qs(const unsigned char *y) {
    return (const signed char *)(y + 4);
}
WK_DEV float wk_q8k_d(const unsigned char *y) { return wk_ld_f32(y); }
WK_DEV int wk_q8k_bsum(const unsigned char *y, int j) {
    return (int)(short)wk_ld_u16(y + 260 + j * 2);
}

// 16 groups of 16: isum = sum_g sc[g] * sum_l w8[g*16+l] * a8[g*16+l].
// Same shape as src/backends/cpu/x86/kernels256.c:213 k256_dot256 (itself the AVX2
// tier's vpmaddwd/vpmaddubsw decomposition).
WK_DEV int wk_dot_scaled16(const signed char *w8, const signed char *a8,
                             const int *sc) {
    int isum = 0;
    for (int g = 0; g < 16; ++g) {
        const int sub = wk_dot_i8_local(w8 + g * 16, a8 + g * 16, 16);
        isum += sc[g] * sub;
    }
    return isum;
}

// ===========================================================================
// 32-element block family (weight) x Q8_0 (activation)
//
// Each function folds one 32-element block into `acc`.
// Reference: src/backends/cpu/x86/kernels32.c:*_scalar.
// ===========================================================================

// kernels32.c:415 k32_q8_0_q8_0_scalar -- sumf += dx*dy*(float)sumi
WK_DEV float wk_vec_dot_q8_0_q8_0_acc(const unsigned char *w,
                                        const unsigned char *a, float acc) {
    const float dx = wk_f16_at(w, 0);
    const float dy = wk_f16_at(a, 0);
    const int sumi = wk_dot_i8((const signed char *)(w + 2),
                                (const signed char *)(a + 2), 32);
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(dx, dy), (float)sumi));
}

// kernels32.c: k32_q4_0_q8_0_scalar
// Layout: f16 d @0, qs[16] @2.  Low nibble -> elements 0..15, high -> 16..31
// (same convention as dequantQ4_0 in src/quant_dequant.zig).
WK_DEV float wk_vec_dot_q4_0_q8_0_acc(const unsigned char *w,
                                        const unsigned char *a, float acc) {
    const float dx = wk_f16_at(w, 0);
    const float dy = wk_f16_at(a, 0);
    const signed char *a8 = (const signed char *)(a + 2);
    int sumi = 0;
    for (int j = 0; j < 16; ++j) {
        const int v = (int)w[2 + j];
        sumi += ((v & 0x0F) - 8) * (int)a8[j];
        sumi += ((v >> 4) - 8) * (int)a8[j + 16];
    }
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(dx, dy), (float)sumi));
}

// kernels32.c: k32_q4_1_q8_0_scalar
//   sumf += dx*dy*sumi + mx*dy*sumy   (two rounded products, then added)
WK_DEV float wk_vec_dot_q4_1_q8_0_acc(const unsigned char *w,
                                        const unsigned char *a, float acc) {
    const float dx = wk_f16_at(w, 0);
    const float mx = wk_f16_at(w, 2);
    const float dy = wk_f16_at(a, 0);
    const signed char *a8 = (const signed char *)(a + 2);
    int sumi = 0, sumy = 0;
    for (int j = 0; j < 16; ++j) {
        const int v = (int)w[4 + j];
        sumi += (v & 0x0F) * (int)a8[j];
        sumi += (v >> 4) * (int)a8[j + 16];
    }
    for (int j = 0; j < 32; ++j) sumy += (int)a8[j];
    acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(dx, dy), (float)sumi));
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(mx, dy), (float)sumy));
}

// kernels32.c: k32_q2_0_q8_0_scalar
// block_q2_0（64 元素）: f16 d @0，16 字节 qs @2，每元素 2 bit。
// 一个权重块跨两个 Q8_0 激活块（68 字节），这是 wk_quant_info 里
// act_bytes=68 的原因。
WK_DEV float wk_vec_dot_q2_0_q8_0_acc(const unsigned char *w,
                                        const unsigned char *a, float acc) {
    const float dx = wk_f16_at(w, 0);
    const float dy0 = wk_f16_at(a, 0);
    const float dy1 = wk_f16_at(a, WK_BYTES_Q8_0);
    const signed char *a0 = (const signed char *)(a + 2);
    const signed char *a1 = (const signed char *)(a + WK_BYTES_Q8_0 + 2);
    int sumi0 = 0, sumi1 = 0;
    for (int j = 0; j < 32; ++j) {
        const int b0 = (int)w[2 + j / 4];
        const int b1 = (int)w[2 + 8 + j / 4];
        const int q0 = ((b0 >> (2 * (j % 4))) & 3) - 1;
        const int q1 = ((b1 >> (2 * (j % 4))) & 3) - 1;
        sumi0 += q0 * (int)a0[j];
        sumi1 += q1 * (int)a1[j];
    }
    // 与 CPU 标量一致：先算完一个 64 元素块的两半，再折进 acc。
    const float block = __fadd_rn(__fmul_rn(__fmul_rn(dx, dy0), (float)sumi0),
                                  __fmul_rn(__fmul_rn(dx, dy1), (float)sumi1));
    return __fadd_rn(acc, block);
}

// kernels32.c:520 k32_q5_0_q8_0_scalar
//   q5 = q4 | (((qh >> j) & 1) << 4) ; sumi += (q5 - 16) * q8[j]
// Layout: d @0 (f16), qh @2 (u32), qs[16] @6.  22 bytes.
WK_DEV float wk_vec_dot_q5_0_q8_0_acc(const unsigned char *w,
                                        const unsigned char *a, float acc) {
    const float dx = wk_f16_at(w, 0);
    const float dy = wk_f16_at(a, 0);
    const unsigned int qh = wk_ld_u32(w + 2);
    const signed char *a8 = (const signed char *)(a + 2);
    int sumi = 0;
    for (int j = 0; j < 32; ++j) {
        const int q4 = (w[6 + j / 2] >> (4 * (j & 1))) & 0x0F;
        const int q5 = q4 | (int)((qh >> j) & 1u) << 4;
        sumi += (q5 - 16) * (int)a8[j];
    }
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(dx, dy), (float)sumi));
}

// kernels32.c:590 k32_q5_1_q8_0_scalar
//   sumf += dx*dy*sumi + mx*dy*sumy
// Layout: d @0, m @2 (both f16), qh @4 (u32), qs[16] @8.  24 bytes.
WK_DEV float wk_vec_dot_q5_1_q8_0_acc(const unsigned char *w,
                                        const unsigned char *a, float acc) {
    const float dx = wk_f16_at(w, 0);
    const float mx = wk_f16_at(w, 2);
    const float dy = wk_f16_at(a, 0);
    const unsigned int qh = wk_ld_u32(w + 4);
    const signed char *a8 = (const signed char *)(a + 2);
    int sumi = 0, sumy = 0;
    for (int j = 0; j < 32; ++j) {
        const int q4 = (w[8 + j / 2] >> (4 * (j & 1))) & 0x0F;
        const int q5 = q4 | (int)((qh >> j) & 1u) << 4;
        sumi += q5 * (int)a8[j];
        sumy += (int)a8[j];
    }
    acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(dx, dy), (float)sumi));
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(mx, dy), (float)sumy));
}

// kernels32.c: k32_iq4nl_q8_0_scalar
// Same 18-byte framing as Q4_0, but the nibble indexes kvalues_iq4nl[16]
// (nonlinear table, no -8 bias).
WK_DEV float wk_vec_dot_iq4_nl_q8_0_acc(const unsigned char *w,
                                          const unsigned char *a, float acc) {
    const float dx = wk_f16_at(w, 0);
    const float dy = wk_f16_at(a, 0);
    const signed char *a8 = (const signed char *)(a + 2);
    int sumi = 0;
    // 四个字节的低、高半字节分别对应激活的前、后半块；整数点积可无损合并。
    #pragma unroll
    for (int j = 0; j < 16; j += 4) {
        const int2 values = wk_iq4nl_lut16(wk_ld_u32(w + 2 + j), kvalues_iq4nl);
        sumi = wk_dp4a(values.x, wk_ld_u32((const unsigned char *)a8 + j), sumi);
        sumi = wk_dp4a(values.y, wk_ld_u32((const unsigned char *)a8 + 16 + j), sumi);
    }
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(dx, dy), (float)sumi));
}

// ===========================================================================
// 256-element K-quant family (weight) x Q8_K (activation)
//
// Reference: src/backends/cpu/x86/kernels256.c k256_<type>_q8_k_scalar.
// These mirror the aux8 decomposition of the CPU reference rather than
// ggml-cuda's packed-int tricks: each weight's pre-scale integer value is
// materialised into a per-block signed char[256] scratch, then reduced with
// wk_dot_scaled16.  The association tree is then identical to the CPU oracle
// by construction, which is the point of this file.  The 256 B scratch lives
// in the calling thread's local memory (L1-backed); that is acceptable at the
// occupancy the one-thread-per-row mapping in mmvq.cu implies.
// ===========================================================================

// q2_K: 84 B = scales[16] @0 | qs[64] @16 | d @80 (f16) | dmin @82 (f16)
// kernels256.c:226.  Note the two nibble roles: the LOW nibble of scales[j] is
// the 4-bit scale, the HIGH nibble is the 4-bit min.
WK_DEV void wk_q2k_aux8(const unsigned char *w, signed char *w8) {
    const unsigned char *q2 = w + 16;
    for (int k = 0; k < 2; ++k)
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 32; ++l)
                w8[k * 128 + j * 32 + l] =
                    (signed char)((q2[k * 32 + l] >> (2 * j)) & 0x03);
}

WK_DEV float wk_vec_dot_q2_k_q8_k_acc(const unsigned char *w,
                                        const unsigned char *y, float acc) {
    const unsigned char *sc = w;       // 16 scale/min bytes
    signed char w8[WK_QK_K];
    wk_q2k_aux8(w, w8);

    int summs = 0;
    for (int j = 0; j < 16; ++j) summs += wk_q8k_bsum(y, j) * (int)(sc[j] >> 4);
    int scv[16];
    for (int g = 0; g < 16; ++g) scv[g] = (int)(sc[g] & 0x0F);

    const int isum = wk_dot_scaled16(w8, wk_q8k_qs(y), scv);
    const float dy = wk_q8k_d(y);
    const float dall = __fmul_rn(dy, wk_f16_at(w, 80));
    const float dmin = __fmul_rn(dy, wk_f16_at(w, 82));
    // sumf += dall*isum - dmin*summs
    acc = __fadd_rn(acc, __fmul_rn(dall, (float)isum));
    return __fadd_rn(acc, __fmul_rn(-dmin, (float)summs));
}

// q3_K: 110 B = hm[32] @0 | qs[64] @32 | scales[12] @96 | d @108 (f16)
// kernels256.c:258.  Each 2-bit value is biased by -4 unless the matching hm bit
// is set; the 6-bit scales are used as (s - 32).
WK_DEV void wk_q3k_unpack_scales(const unsigned char *s12, signed char *sc) {
    // Verbatim port of kernels256.c:127 k256_unpack_q3_scales.
    unsigned int a[4];
    for (int i = 0; i < 3; ++i) a[i] = wk_ld_u32(s12 + i * 4);
    a[3] = 0;
    const unsigned int kmask1 = 0x03030303u;
    const unsigned int kmask2 = 0x0F0F0F0Fu;
    const unsigned int tmp = a[2];
    a[2] = ((a[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    a[3] = ((a[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    a[0] = ((a[0] >> 0) & kmask2) | (((tmp >> 0) & kmask1) << 4);
    a[1] = ((a[1] >> 0) & kmask2) | (((tmp >> 2) & kmask1) << 4);
    for (int i = 0; i < 4; ++i)
        for (int b = 0; b < 4; ++b)
            sc[i * 4 + b] = (signed char)(unsigned char)(a[i] >> (b * 8));
}

WK_DEV void wk_q3k_aux8(const unsigned char *w, signed char *w8) {
    // Verbatim port of kernels256.c:158 k256_q3_aux8.
    const unsigned char *q3 = w + 32;
    const unsigned char *hm = w;
    int m = 1;
    for (int h = 0; h < 2; ++h) {
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                const signed char nib = (signed char)((q3[h * 32 + l] >> (2 * g)) & 0x03);
                const signed char sub = (hm[l] & m) ? (signed char)0 : (signed char)4;
                w8[h * 128 + g * 32 + l] = (signed char)(nib - sub);
            }
            m <<= 1;
        }
    }
}

WK_DEV float wk_vec_dot_q3_k_q8_k_acc(const unsigned char *w,
                                        const unsigned char *y, float acc) {
    signed char w8[WK_QK_K];
    wk_q3k_aux8(w, w8);
    signed char sc[16];
    wk_q3k_unpack_scales(w + 96, sc);
    int scv[16];
    for (int g = 0; g < 16; ++g) scv[g] = (int)sc[g] - 32;
    const int isum = wk_dot_scaled16(w8, wk_q8k_qs(y), scv);
    const float dy = wk_q8k_d(y);
    // sumf += fp16(d) * dy * (float)isum   (left-to-right, two roundings)
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(wk_f16_at(w, 108), dy), (float)isum));
}

// Q4_K / Q5_K share the 12-byte scale/min packing.
//
// ggml-quants.c get_scale_min_k4(j, sc, *d, *m).  Two consumers:
//   * the dot products below, via the vectorised unpack below (one shuffle for
//     all 16 values);
//   * the dequantizer in convert.cu, which needs them one pair at a time to
//     interleave with its output writes -- hence this scalar form too.
// Both must agree; they are the same formula, so keep them adjacent.
WK_DEV void wk_get_scale_min_k4(int j, const unsigned char *sc,
                                  unsigned char *d, unsigned char *m) {
    // Verbatim from quant_dequant.zig:42 get_scale_min_k4.
    if (j < 4) {
        *d = (unsigned char)(sc[j + 0] & 63);
        *m = (unsigned char)(sc[j + 4] & 63);
    } else {
        *d = (unsigned char)((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4));
        *m = (unsigned char)((sc[j + 4] >> 4)   | ((sc[j - 0] >> 6) << 4));
    }
}

WK_DEV void wk_unpack_scale_min(const unsigned char *s12, unsigned char *sm) {
    // Verbatim port of kernels256.c:103 k256_unpack_scale_min.
    // sm[0..7]  = 6-bit scales, one per 32 elements (index g/2)
    // sm[8..15] = 6-bit mins,   one per 16 elements (index 8 + j/2)
    unsigned int u[4];
    u[0] = wk_ld_u32(s12 + 0);
    u[1] = wk_ld_u32(s12 + 4);
    u[2] = wk_ld_u32(s12 + 8);
    u[3] = 0;
    const unsigned int kmask1 = 0x3F3F3F3Fu;
    const unsigned int kmask2 = 0x0F0F0F0Fu;
    const unsigned int kmask3 = 0x03030303u;
    u[3] = ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4);
    const unsigned int uaux = u[1] & kmask1;
    u[1] = ((u[2] >> 0) & kmask2) | (((u[0] >> 6) & kmask3) << 4);
    u[2] = uaux;
    u[0] &= kmask1;
    for (int i = 0; i < 4; ++i)
        for (int b = 0; b < 4; ++b)
            sm[i * 4 + b] = (unsigned char)(u[i] >> (b * 8));
}

// q4_K: 144 B = d @0 (f16) | dmin @2 (f16) | scales[12] @4 | qs[128] @16
// kernels256.c:293, aux8 at kernels256.c:178.
WK_DEV float wk_vec_dot_q4_k_q8_k_acc(const unsigned char *w,
                                        const unsigned char *y, float acc) {
    const unsigned char *q4 = w + 16;
    signed char w8[WK_QK_K];
    for (int c = 0; c < 4; ++c) {
        for (int l = 0; l < 32; ++l) w8[c * 64 + l] = (signed char)(q4[c * 32 + l] & 0x0F);
        for (int l = 0; l < 32; ++l) w8[c * 64 + 32 + l] = (signed char)(q4[c * 32 + l] >> 4);
    }
    unsigned char sm[16];
    wk_unpack_scale_min(w + 4, sm);

    int sumi = 0;
    for (int j = 0; j < 16; ++j) sumi += wk_q8k_bsum(y, j) * (int)sm[8 + j / 2];
    int scv[16];
    for (int g = 0; g < 16; ++g) scv[g] = (int)sm[g / 2];

    const int isum = wk_dot_scaled16(w8, wk_q8k_qs(y), scv);
    const float dy = wk_q8k_d(y);
    const float d = __fmul_rn(dy, wk_f16_at(w, 0));
    const float dmin = __fmul_rn(dy, wk_f16_at(w, 2));
    acc = __fadd_rn(acc, __fmul_rn(d, (float)isum));
    return __fadd_rn(acc, __fmul_rn(-dmin, (float)sumi));
}

// q4_K partial over the four 64-element q4 byte rows `[lo, hi)`.
//
// UNIT CHOICE IS A MEMORY-LAYOUT constraint, not an arithmetic one.  The
// arithmetic unit is the 16-element sub-block of `wk_dot_scaled16` (16 per
// block), but slicing on that boundary makes each lane read 16 NON-CONTIGUOUS
// bytes: sub-block `g` lives in byte row `c = g/4`, at offset `(g&1)*16` of
// either the low or the high nibble plane.  Measured at SPLIT=8 on
// 27B (17408x5120): 298 -> 316 GB/s, i.e. nothing, because the lanes thrash.
//
// Grouping the four sub-blocks that share one q4 row gives each lane a
// contiguous 32-byte read (the whole row) and covers 4*16 = 64 elements, so the
// unit count is 4 and the launcher clamps `split` to <= 4.  A 4-lane split is
// the most this layout can support without strided reads.
WK_DEV float wk_vec_dot_q4_k_q8_k_part(const unsigned char *w,
                                         const unsigned char *y, int lo, int hi) {
    const unsigned char *q4 = w + 16;
    unsigned char sm[16];
    wk_unpack_scale_min(w + 4, sm);

    const signed char *aq = wk_q8k_qs(y);
    signed char w8[16];
    int isum = 0;
    int sumi = 0;
    for (int c = lo; c < hi; ++c) {
        // Row `c` feeds sub-blocks 4c+0, 4c+1 (low nibble) and 4c+2, 4c+3 (high
        // nibble) -- the same w8[c*64 + {0,16,32,48}] slots `_acc` fills.
        for (int g = 4 * c; g < 4 * c + 4; ++g) {
            const int hi_nib = (g & 2) != 0;
            const int half = (g & 1) * 16;
            for (int l = 0; l < 16; ++l) {
                const unsigned char b = q4[c * 32 + half + l];
                w8[l] = (signed char)(hi_nib ? (b >> 4) : (b & 0x0F));
            }
            isum += wk_dot_i8_local(w8, aq + g * 16, 16) * (int)sm[g / 2];
            sumi += wk_q8k_bsum(y, g) * (int)sm[8 + g / 2];
        }
    }

    const float dy = wk_q8k_d(y);
    const float d = __fmul_rn(dy, wk_f16_at(w, 0));
    const float dmin = __fmul_rn(dy, wk_f16_at(w, 2));
    float acc = __fmul_rn(d, (float)isum);
    return __fadd_rn(acc, __fmul_rn(-dmin, (float)sumi));
}

// q5_K: 176 B = d @0 | dmin @2 | scales[12] @4 | qh[32] @16 | qs[128] @48
// kernels256.c:325, aux8 at kernels256.c:185 (m walks 1,4,16,64).
WK_DEV float wk_vec_dot_q5_k_q8_k_acc(const unsigned char *w,
                                        const unsigned char *y, float acc) {
    const unsigned char *q4 = w + 48;
    const unsigned char *hm = w + 16;
    signed char w8[WK_QK_K];
    int m = 1;
    for (int c = 0; c < 4; ++c) {
        for (int l = 0; l < 32; ++l)
            w8[c * 64 + l] = (signed char)((q4[c * 32 + l] & 0x0F) + ((hm[l] & m) ? 16 : 0));
        for (int l = 0; l < 32; ++l)
            w8[c * 64 + 32 + l] = (signed char)((q4[c * 32 + l] >> 4) + ((hm[l] & (m << 1)) ? 16 : 0));
        m <<= 2;
    }
    unsigned char sm[16];
    wk_unpack_scale_min(w + 4, sm);

    int sumi = 0;
    for (int j = 0; j < 16; ++j) sumi += wk_q8k_bsum(y, j) * (int)sm[8 + j / 2];
    int scv[16];
    for (int g = 0; g < 16; ++g) scv[g] = (int)sm[g / 2];

    const int isum = wk_dot_scaled16(w8, wk_q8k_qs(y), scv);
    const float dy = wk_q8k_d(y);
    const float d = __fmul_rn(dy, wk_f16_at(w, 0));
    const float dmin = __fmul_rn(dy, wk_f16_at(w, 2));
    acc = __fadd_rn(acc, __fmul_rn(d, (float)isum));
    return __fadd_rn(acc, __fmul_rn(-dmin, (float)sumi));
}

// q6_K: 210 B = ql[128] @0 | qh[64] @128 | scales[16] int8 @192 | d @208 (f16)
// kernels256.c:355, aux8 at kernels256.c:194.
WK_DEV void wk_q6k_aux8(const unsigned char *w, signed char *w8) {
    const unsigned char *q4 = w;
    const unsigned char *qh = w + 128;
    for (int h = 0; h < 2; ++h) {
        for (int l = 0; l < 32; ++l) {
            w8[h * 128 + l + 0]  = (signed char)(((q4[h * 64 + l] & 0x0F) |
                                    (((qh[h * 32 + l] >> 0) & 3) << 4)) - 32);
            w8[h * 128 + l + 32] = (signed char)(((q4[h * 64 + l + 32] & 0x0F) |
                                    (((qh[h * 32 + l] >> 2) & 3) << 4)) - 32);
            w8[h * 128 + l + 64] = (signed char)(((q4[h * 64 + l] >> 4) |
                                    (((qh[h * 32 + l] >> 4) & 3) << 4)) - 32);
            w8[h * 128 + l + 96] = (signed char)(((q4[h * 64 + l + 32] >> 4) |
                                    (((qh[h * 32 + l] >> 6) & 3) << 4)) - 32);
        }
    }
}

WK_DEV float wk_vec_dot_q6_k_q8_k_acc(const unsigned char *w,
                                        const unsigned char *y, float acc) {
    signed char w8[WK_QK_K];
    wk_q6k_aux8(w, w8);
    const signed char *sc = (const signed char *)(w + 192);
    int scv[16];
    for (int g = 0; g < 16; ++g) scv[g] = (int)sc[g];

    const int isum = wk_dot_scaled16(w8, wk_q8k_qs(y), scv);
    const float dy = wk_q8k_d(y);
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(wk_f16_at(w, 208), dy), (float)isum));
}



// ===========================================================================
// 256-element IQ family (weight) x Q8_K (activation)
//
// Reference: src/backends/cpu/x86/iq_kernels.c scalar impls.  Signs use
// ksigns_iq2xs[] + kmask_iq2xs[] (bit masks), never keven_signs_q2xs.
// ===========================================================================

// --- IQ2_XXS: 66 B = d @0 (f16) | qs[32] as u16 @2 --------------------------
// iq_kernels.c:370 iq2_xxs_q8_k_scalar_impl.
//   db = d * (0.5f + (aux1>>28)) * 0.25f, accumulated per 8-value group
// The oracle accumulates `sum += db * grid * q8` element-by-element in float;
// reproduced in the same order (it is inherently float-ordered because the
// 8-value group scales by db rather than folding into an integer sum).
WK_DEV float wk_vec_dot_iq2_xxs_q8_k_acc(const unsigned char *w,
                                           const unsigned char *y, float acc) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned char *q2 = w + 2;
    const signed char *q8 = wk_q8k_qs(y);
    float sum = acc;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const unsigned char *a = q2 + ib32 * 8;
        const unsigned int aux1 = wk_ld_u32(a + 4);
        const float db = __fmul_rn(__fmul_rn(d, 0.5f + (float)(aux1 >> 28)), 0.25f);
        int sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned long long grid = iq2xxs_grid[a[l]];
            const int g1 = (int)(unsigned int)(grid & 0xFFFFFFFFull);
            const int g2 = (int)(unsigned int)(grid >> 32);
            const unsigned int sgn = wk_iq_signs8((aux1 >> (7 * l)) & 127);
            const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
            const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
            sumi = wk_dp4a(__vsub4(g1 ^ s0, s0),
                            (int)wk_ld_u32((const unsigned char *)q8 + ib32 * 32 + l * 8), sumi);
            sumi = wk_dp4a(__vsub4(g2 ^ s1, s1),
                            (int)wk_ld_u32((const unsigned char *)q8 + ib32 * 32 + l * 8 + 4), sumi);
        }
        sum = __fadd_rn(sum, __fmul_rn(db, (float)sumi));
    }
    return sum;
}

// --- IQ2_XS: 74 B = d @0 (f16) | qs[32] u16 @2 | scales[8] @66 --------------
// iq_kernels.c:828 iq2_xs_q8_k_scalar_impl.
//   integer group sums, ls1/ls2 = 2*nibble+1, then 0.125f on the total.
// The oracle applies 0.125f once to the running total; folding it per block
// instead is bit-identical because 0.125 is an exact power of two and every
// intermediate here has the same exponent budget (verified by the /tmp diff
// harness -- see the report).
WK_DEV float wk_vec_dot_iq2_xs_q8_k_acc(const unsigned char *w,
                                          const unsigned char *y, float acc) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned char *q2 = w + 2;
    const unsigned char *sc = w + 66;
    const signed char *q8 = wk_q8k_qs(y);
    int bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int ls1 = 2 * (sc[ib32] & 0xF) + 1;
        const int ls2 = 2 * (sc[ib32] >> 4) + 1;
        const unsigned char *q = q2 + ib32 * 8;
        // Same two dp4a per 8-element group as the `_part` body; see
        // `wk_iq2xs_group_dp4a` for why the scalar chain was replaced.
        int sumi1 = 0, sumi2 = 0;
        for (int l = 0; l < 2; ++l) {
            sumi1 = wk_iq2xs_group_dp4a(wk_ld_u16(q + 2 * l), q8 + 8 * l, sumi1);
        }
        for (int l = 2; l < 4; ++l) {
            sumi2 = wk_iq2xs_group_dp4a(wk_ld_u16(q + 2 * l), q8 + 8 * l, sumi2);
        }
        bsum += sumi1 * ls1 + sumi2 * ls2;
        q8 += 32;
    }
    return __fmul_rn(__fadd_rn(acc, __fmul_rn(__fmul_rn(d, (float)bsum), 0.125f)), 1.0f);
}

// IQ2_XXS `_part` over the eight 32-element `ib32` groups `[lo, hi)`.
//
// This is the natural slice boundary: each `ib32` step reads 8 contiguous bytes
// of `q2` (4 grid indices + the `aux1` word holding the scale low nibble and
// four 7-bit sign masks) and 32 contiguous q8_K bytes, and it owns its own `db`.
//   q2 -> +8*lo   |  q8 -> +32*lo   |  no separate scales array
WK_DEV float wk_vec_dot_iq2_xxs_q8_k_part(const unsigned char *w,
                                            const unsigned char *y, int lo, int hi) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned char *q2 = w + 2;
    const signed char *q8 = wk_q8k_qs(y) + 32 * lo;
    float sum = 0.0f;
    for (int ib32 = lo; ib32 < hi; ++ib32) {
        const unsigned char *a = q2 + ib32 * 8;
        const unsigned int aux1 = wk_ld_u32(a + 4);
        const float db = __fmul_rn(__fmul_rn(d, 0.5f + (float)(aux1 >> 28)), 0.25f);
        // The 8 grid bytes are int8 values and the sign code is a bit mask per
        // element, so the whole sub-block folds into two dp4a per grid entry:
        // expand the 7-bit code to a 0x00/0xFF byte mask (wk_iq_signs8), apply
        // it with the same __vsub4 negation idiom the IQ3_XXS body uses, and let
        // dp4a do four int8 products at once.  The scalar version multiplied
        // one element at a time and chained a float FADD per element, which is
        // why this type moved the weights at only 373 GB/s.
        int sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned long long grid = iq2xxs_grid[a[l]];
            const int g1 = (int)(unsigned int)(grid & 0xFFFFFFFFull);
            const int g2 = (int)(unsigned int)(grid >> 32);
            // wk_iq_signs8 broadcasts the 7-bit code to one 0/1 BYTE per
            // element; __vsub4 needs a 0x00/0xFF mask on the right GROUP of four
            // bytes, so split it into the low and high 4-element halves with
            // __vcmpne4 -- the same two-step idiom the IQ3_XXS body uses.  Using
            // the 0/1 word directly as the mask silently negated the wrong
            // elements: MVCHECK still reported mismatched=0 (it only exercises
            // the batchk path) while the token stream collapsed to repeated
            // fragments times (the 0/1 value XORed in, then subtracted, leaves
            // the grid byte unchanged rather than negated).
            const unsigned int sgn = wk_iq_signs8((aux1 >> (7 * l)) & 127);
            const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
            const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
            sumi = wk_dp4a(__vsub4(g1 ^ s0, s0),
                            (int)wk_ld_u32((const unsigned char *)q8 + l * 8), sumi);
            sumi = wk_dp4a(__vsub4(g2 ^ s1, s1),
                            (int)wk_ld_u32((const unsigned char *)q8 + l * 8 + 4), sumi);
        }
        sum = __fadd_rn(sum, __fmul_rn(db, (float)sumi));
        q8 += 32;
    }
    return sum;
}

// IQ2_XS `_part` over the eight 32-element `ib32` groups `[lo, hi)`.
//
// Each `ib32` step reads 8 contiguous `q2` bytes (four u16 grid indices, two per
// scale half), one `scales[ib32]` byte split into the two halves, and 32
// contiguous q8_K bytes -- so the group boundary is the only valid slice edge.
//   q2 -> +8*lo  |  scales -> +lo  |  q8 -> +32*lo
WK_DEV float wk_vec_dot_iq2_xs_q8_k_part(const unsigned char *w,
                                           const unsigned char *y, int lo, int hi) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned char *q2 = w + 2;
    const unsigned char *sc = w + 66 + lo;
    const signed char *q8 = wk_q8k_qs(y) + 32 * lo;
    int bsum = 0;
    for (int ib32 = lo; ib32 < hi; ++ib32) {
        const int ls1 = 2 * (sc[0] & 0xF) + 1;
        const int ls2 = 2 * (sc[0] >> 4) + 1;
        sc++;
        const unsigned char *q = q2 + ib32 * 8;
        // dp4a, not the element-at-a-time float chain this body used to be.
        // The scalar loop multiplied one int8 at a time and FADD-chained the
        // result, which moved 17408x5120 at 438 GB/s -- the worst of the
        // split-capable types and below the 543 GB/s of IQ2_XXS, whose grid
        // expansion is the same shape.  `iq2xs_grid[v & 511]` gives 8 int8
        // values as one u64, so each 8-element group folds into two dp4a exactly
        // like IQ2_XXS: split the grid into two 4-byte halves and apply the sign
        // mask with `__vsub4`/`__vcmpne4` (the 0/1 word used directly as a mask
        // is wrong -- see the IQ2_XXS note on `wk_iq_signs8`).
        //
        // `v >> 9` is the same 7-bit sign code IQ2_XXS unpacks, so
        // `wk_iq_signs8` applies unchanged.  The two halves stay separate
        // accumulators because they are weighted by different scales.
        int sumi1 = 0, sumi2 = 0;
        for (int l = 0; l < 2; ++l) {
            sumi1 = wk_iq2xs_group_dp4a(wk_ld_u16(q + 2 * l), q8 + 8 * l, sumi1);
        }
        for (int l = 2; l < 4; ++l) {
            sumi2 = wk_iq2xs_group_dp4a(wk_ld_u16(q + 2 * l), q8 + 8 * l, sumi2);
        }
        bsum += sumi1 * ls1 + sumi2 * ls2;
        q8 += 32;
    }
    return __fmul_rn(__fmul_rn(d, (float)bsum), 0.125f);
}

// --- IQ2_S: 82 B = d @0 (f16) | qs[64] @2 | qh[8] @66 | scales[8] @74 ------
// iq_kernels.c:1576 (scalar fallback body).  Signs live inside qs at
// qs + QK_K/8 (i.e. w + 2 + 32), not in a separate member.
WK_DEV float wk_vec_dot_iq2_s_q8_k_acc(const unsigned char *w,
                                         const unsigned char *y, float acc) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const signed char *q8 = wk_q8k_qs(y);
    const unsigned char *qs = w + 2;
    const unsigned char *qh = w + 66;
    const unsigned char *scales = w + 74;
    const unsigned char *signs = qs + WK_QK_K / 8;  // = w + 34

    int bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int ls1 = 1 + 2 * (scales[ib32] & 0xF);
        const int ls2 = 1 + 2 * (scales[ib32] >> 4);
        int sumi1 = 0, sumi2 = 0;
        for (int l = 0; l < 2; ++l) {
            const unsigned int idx = (unsigned int)qs[l] |
                                     (((unsigned int)qh[ib32] << (8 - 2 * l)) & 0x300u);
            const unsigned long long g = iq2s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                const int wv = (int)((g >> (8 * j)) & 0xFF);
                sumi1 += (int)q8[j] * wv * ((signs[l] & kmask_iq2xs[j]) ? -1 : 1);
            }
            q8 += 8;
        }
        for (int l = 2; l < 4; ++l) {
            const unsigned int idx = (unsigned int)qs[l] |
                                     (((unsigned int)qh[ib32] << (8 - 2 * l)) & 0x300u);
            const unsigned long long g = iq2s_grid[idx];
            for (int j = 0; j < 8; ++j) {
                const int wv = (int)((g >> (8 * j)) & 0xFF);
                sumi2 += (int)q8[j] * wv * ((signs[l] & kmask_iq2xs[j]) ? -1 : 1);
            }
            q8 += 8;
        }
        bsum += ls1 * sumi1 + ls2 * sumi2;
        qs += 4;
        signs += 4;
    }
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(d, (float)bsum), 0.125f));
}

// --- IQ3_XXS: 98 B = d @0 (f16) | qs[64] @2 | gas[32] @66 -------------------
// iq_kernels.c:611 iq3_xxs_q8_k_scalar_impl.
//   ls = 2*(aux32>>28)+1 (always odd, positive, no -32 bias -- unlike IQ3_S);
//   two 4-value grid reads per l, int32 bsum, then sumf += d*bsum.
WK_DEV float wk_vec_dot_iq3_xxs_q8_k_acc(const unsigned char *w,
                                           const unsigned char *y, float acc) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned char *q3  = w + 2;                 // QK_K/4 bytes
    const unsigned char *gas = w + 2 + WK_QK_K / 4;  // 32 scale bytes
    const signed char *q8 = wk_q8k_qs(y);
    // Integer-domain: the per-32 `sumi` and the per-block `bsum` are exact
    // int32 product-sums (the float scaling is applied below, unchanged), so
    // folding each 4-lane group through __dp4a is BIT-IDENTICAL to the scalar
    // ksigns_iq2xs / kmask_iq2xs path -- the sign is applied per-byte by the
    // __vsub4 negation exactly as unpack_ksigns does upstream.
    int bsum = 0;
    for (int ib32 = 0; ib32 < WK_QK_K / 32; ++ib32) {
        const unsigned int aux32 = wk_ld_u32(gas);
        gas += 4;
        const int ls = 2 * (int)(aux32 >> 28) + 1;
        int sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned int sgn = wk_iq_signs8((aux32 >> (7 * l)) & 127);
            const int g1 = (int)iq3xxs_grid[q3[2 * l + 0]];
            const int g2 = (int)iq3xxs_grid[q3[2 * l + 1]];
            // Per-byte sign: mask bytes 0..3 -> elements 0..3 (g1), 4..7 (g2).
            // __vsub4(g ^ m, m) negates exactly the lanes whose sign bit is set
            // (m byte is 0xFF there, 0x00 otherwise) -- bit-identical to the
            // scalar `signs & kmask_iq2xs[j] ? -1 : 1`.
            const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
            const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
            sumi = wk_dp4a(__vsub4(g1 ^ s0, s0),
                           wk_ld_u32((const unsigned char *)q8), sumi);
            sumi = wk_dp4a(__vsub4(g2 ^ s1, s1),
                           wk_ld_u32((const unsigned char *)q8 + 4), sumi);
            q8 += 8;
        }
        q3 += 8;
        bsum += sumi * ls;
    }
    // The oracle returns `0.25f * sumf` AFTER the loop (iq_kernels.c:641), i.e.
    // one scaling of the whole row, not a per-block factor.  Folding the 0.25
    // into the per-block term is algebraically identical and keeps this
    // function's `acc + block` contract uniform with the other types (a
    // per-block 0.25f would also be exact here since it is a power of two, but
    // keeping it inside the block term means a multi-block row needs no
    // post-pass in mmvq.cu -- which is the whole point of the _acc shape).
    return __fadd_rn(acc, __fmul_rn(__fmul_rn(d, (float)bsum), 0.25f));
}

// --- IQ3_XXS, K-SPLIT variant (`lane_part`) --------------------------------
// Same 98-byte block, same arithmetic, but only the `ib32` sub-blocks in
// `[lo, hi)` are accumulated.  Used by the split-lane decode kernel: llama.cpp
// splits the K dimension across lanes (`vdr`), so one lane owns a *sliver* of a
// 256-element block instead of all eight 32-element sub-blocks.  On 27B IQ3_XXS
// decode the whole-block-per-lane shape runs the dot at 251 GB/s against 885
// GB/s for the same loads with the arithmetic removed -- the difference is this
// per-lane serial chain (8 sub-blocks x (2 grid lookups + 2 dp4a), one
// accumulator).  Shortening the chain while keeping the loads shared is what
// buys the throughput back.
//
// REDUCTION ORDER: each lane returns the EXACT int32 partial sum of its own
// sub-blocks, so the caller may add the partials in any order and still get the
// same integer `bsum`.  The float scale `d` is applied per partial, so the sum
// of partials is `d * bsum` up to *float* associativity; that is the same class
// of reassociation the existing warp reduction already does, and it is checked
// by `WUKONG_MVCHECK` (relative tolerance 2e-2).
// 图内专家激活来自对齐的 Q8_K 缓冲；每块 292 字节，qs 从第 4 字节开始。
// 其他调用方仍可传入只有两字节对齐的块。
template<bool Aligned>
WK_DEV unsigned wk_q8_word(const signed char *p) {
    if constexpr (Aligned) return *reinterpret_cast<const unsigned *>(p);
    return wk_ld_u32(reinterpret_cast<const unsigned char *>(p));
}
template<bool Aligned = false>
WK_DEV float wk_vec_dot_iq3_xxs_q8_k_part(const unsigned char *w,
                                            const unsigned char *y, int lo, int hi) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned char *q3  = w + 2;
    const unsigned char *gas = w + 2 + WK_QK_K / 4;
    const signed char *q8 = wk_q8k_qs(y);
    int bsum = 0;
    for (int ib32 = lo; ib32 < hi; ++ib32) {
        const unsigned int aux32 = wk_ld_u32(gas + 4 * ib32);
        const int ls = 2 * (int)(aux32 >> 28) + 1;
        int sumi = 0;
        const unsigned char *q3b = q3 + 8 * ib32;
        const signed char *q8b = q8 + 32 * ib32;
        for (int l = 0; l < 4; ++l) {
            const unsigned int sgn = wk_iq_signs8((aux32 >> (7 * l)) & 127);
            const int g1 = (int)iq3xxs_grid[q3b[2 * l + 0]];
            const int g2 = (int)iq3xxs_grid[q3b[2 * l + 1]];
            const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
            const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
            sumi = wk_dp4a(__vsub4(g1 ^ s0, s0),
                           wk_q8_word<Aligned>(q8b), sumi);
            sumi = wk_dp4a(__vsub4(g2 ^ s1, s1),
                           wk_q8_word<Aligned>(q8b + 4), sumi);
            q8b += 8;
        }
        bsum += sumi * ls;
    }
    return __fmul_rn(__fmul_rn(d, (float)bsum), 0.25f);
}

// IQ2_S partial over 32-element sub-blocks `[lo, hi)`.
//
// Unlike IQ3_S there is no cross-ib32 state: `qs`/`signs` advance 4 bytes and
// `q8` 32 bytes per iteration, all driven by `ib32`, so every slice boundary is
// valid and the only requirement is that the caller's `lo`/`hi` are in
// [0, 8) with lo < hi.  The 0.125 output factor of the full-block body is kept,
// and `d` is applied once per partial -- the same shape as the IQ3_XXS `_part`
// body above, so the split reduction folds a sum of already-scaled partials.
template<bool Aligned = false>
WK_DEV float wk_vec_dot_iq2_s_q8_k_part(const unsigned char *w,
                                          const unsigned char *y, int lo, int hi) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    // Every pointer advances 4 bytes (qs, signs) or 1 byte (qh) per ib32, so all
    // of them rebase by `lo` units -- NOT by lo/2.  (Writing lo/2 here silently
    // halves the qs/signs offset and reads the wrong sub-blocks for lo >= 2.)
    const unsigned char *qs = w + 2 + (size_t)lo * 4;
    const unsigned char *qh = w + 66 + lo;
    const unsigned char *scales = w + 74;
    const unsigned char *signs = w + 34 + (size_t)lo * 4;
    const signed char *q8 = wk_q8k_qs(y) + 32 * lo;
    int bsum = 0;
    for (int ib32 = lo; ib32 < hi; ++ib32) {
        const int ls1 = 1 + 2 * (scales[ib32] & 0xF);
        const int ls2 = 1 + 2 * (scales[ib32] >> 4);
        int sumi1 = 0, sumi2 = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned int idx = (unsigned int)qs[l] |
                                     (((unsigned int)qh[0] << (8 - 2 * l)) & 0x300u);
            const unsigned long long g = iq2s_grid[idx];
            // __vsub4 sign trick, same shape as the IQ3_XXS `_part` body: the
            // sign byte broadcasts to an 8-byte mask where each byte is 0xFF
            // for "negate", so (g ^ m) - m is a branchless per-byte negation
            // and __dp4a folds all 8 products into one instruction.  The scalar
            // ternary loop this replaces is why IQ2_S measured 217 GB/s against
            // IQ3_XXS's 550 on identical bytes and the same split.
            //
            // NOT wk_iq_signs8: that helper expands a SEVEN-bit code by
            // appending a popcount-parity bit, which is the IQ3_XXS/IQ2_XS
            // convention.  IQ2_S's `signs[]` bytes are eight INDEPENDENT sign
            // bits (`signs[l] & kmask_iq2xs[j]` for j = 0..7 in the scalar body
            // above), so the mask is a plain *0x01010101 broadcast.  Using the
            // parity helper here silently negated the wrong elements: MVCHECK
            // still reported mismatched=0 (the magnitudes are right) while the
            // token stream diverged at output 5.
            const unsigned int sgn = (unsigned int)signs[l] * 0x01010101u;
            const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
            const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
            const int g1 = (int)(unsigned int)(g & 0xFFFFFFFFull);
            const int g2 = (int)(unsigned int)(g >> 32);
            if (l < 2) {
                sumi1 = wk_dp4a(__vsub4(g1 ^ s0, s0),
                                wk_q8_word<Aligned>(q8), sumi1);
                sumi1 = wk_dp4a(__vsub4(g2 ^ s1, s1),
                                wk_q8_word<Aligned>(q8 + 4), sumi1);
            } else {
                sumi2 = wk_dp4a(__vsub4(g1 ^ s0, s0),
                                wk_q8_word<Aligned>(q8), sumi2);
                sumi2 = wk_dp4a(__vsub4(g2 ^ s1, s1),
                                wk_q8_word<Aligned>(q8 + 4), sumi2);
            }
            q8 += 8;
        }
        bsum += ls1 * sumi1 + ls2 * sumi2;
        qs += 4;
        signs += 4;
    }
    return __fmul_rn(__fmul_rn(d, (float)bsum), 0.125f);
}

// --- IQ3_S: 110 B = d @0 | qs[64] @2 | qh[8] @66 | signs[32] @74 | sc[4] @106
// iq_kernels.c:1727 iq3_s_q8_k_scalar_impl.  Grid index uses bit 0x100 of qh
// (9-bit index into iq3s_grid[512]); ls1/ls2 are 2*nibble+1; output is plain
// sumf (no 0.125 factor, unlike IQ2_XS/IQ2_S).
WK_DEV float wk_vec_dot_iq3_s_q8_k_acc(const unsigned char *w,
                                         const unsigned char *y, float acc) {
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned char *qs = w + 2;
    const unsigned char *qh = w + 66;
    const unsigned char *signs = w + 74;
    const unsigned char *scales = w + 106;
    const signed char *q8 = wk_q8k_qs(y);
    int bsum = 0;
    for (int ib32 = 0; ib32 < WK_QK_K / 32; ib32 += 2) {
        const unsigned int ls1 = 2 * (unsigned int)(scales[ib32 / 2] & 0xF) + 1;
        const unsigned int ls2 = 2 * (unsigned int)(scales[ib32 / 2] >> 4) + 1;
        for (int half = 0; half < 2; ++half) {
            int sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const unsigned int i1 = (unsigned int)qs[2 * l + 0] |
                                        (((unsigned int)qh[ib32 + half] << (8 - 2 * l)) & 256u);
                const unsigned int i2 = (unsigned int)qs[2 * l + 1] |
                                        (((unsigned int)qh[ib32 + half] << (7 - 2 * l)) & 256u);
                // iq3_s signs are a full 8-bit mask (bit e = element e), so the
                // 8-way expansion is a plain *0x01010101 broadcast (no popcount
                // parity, unlike the 7-bit codes of iq3_xxs/iq2_xs/iq2_s).
                const unsigned int sgn = (unsigned int)signs[l] * 0x01010101u;
                const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
                const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
                const int g1 = (int)iq3s_grid[i1];
                const int g2 = (int)iq3s_grid[i2];
                sumi = wk_dp4a(__vsub4(g1 ^ s0, s0),
                               wk_ld_u32((const unsigned char *)q8), sumi);
                sumi = wk_dp4a(__vsub4(g2 ^ s1, s1),
                               wk_ld_u32((const unsigned char *)q8 + 4), sumi);
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * (int)(half == 0 ? ls1 : ls2);
        }
    }
    return __fadd_rn(acc, __fmul_rn(d, (float)bsum));
}

// IQ3_S partial over 32-element sub-blocks `[lo, hi)`.
//
// The full-block body above walks `ib32` in [0,8) in steps of 2 because one
// `scales[]` byte carries BOTH halves (low nibble = ib32, high = ib32+1) and
// `qs`/`signs` advance 8/4 bytes per PAIR.  This body derives both of those from
// the ABSOLUTE `ib32` instead, so a slice may start or end on an ODD boundary and
// `per` may be 1 -- which is what lets the launcher drive IQ3_S at split=8 on a
// 20-block row.  Before that it was clamped to split=4 by `wk_split_min_per` and
// measured 440 GB/s no matter what SPLIT was requested, while the structurally
// identical IQ3_XXS went 417 -> 604 GB/s across the same split=4 -> 8 step.
//
// Errors this body has already had (both passed a plausible-looking token and
// needed an exact integer gate to expose):
//   - rebasing `qs`/`signs` per HALF (8/4) instead of per PAIR (16/8), which
//     shifted every pair after the first;
//   - reading `qh[half]` instead of `qh[ib32 - lo]`, which froze the high-bit
//     byte at the slice's first pair, i.e. 8 wrong high bits per 32 values.
// Gate: /tmp/mb/gate_3s.cu compares BOTH the eight single-unit slices and the
// four pair slices against the whole block over 4096 random blocks.
WK_DEV float wk_vec_dot_iq3_s_q8_k_part(const unsigned char *w,
                                          const unsigned char *y, int lo, int hi) {
    if (hi <= lo) return 0.0f;
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    // `qs`/`signs` advance 16/8 bytes per PAIR, so the base comes from the
    // enclosing pair and `lo & 1` then adds the second half's 8/4.  An earlier
    // version rejected any odd `lo` (`return 0.0f`) -- that guard plus a
    // `min_per` of 1 made the launcher ask for a split it could not serve, half
    // the slices computed nothing, decode "sped up" 25.9 -> 27.0 tok/s and the
    // output turned into "茶，写茶，，".  Never let a slice reject a range.
    const unsigned char *qs = w + 2 + (lo / 2) * 16 + (lo & 1) * 8;
    const unsigned char *qh = w + 66 + lo;
    const unsigned char *signs = w + 74 + (lo / 2) * 8 + (lo & 1) * 4;
    const unsigned char *scales = w + 106;
    const signed char *q8 = wk_q8k_qs(y) + 32 * lo;
    int bsum = 0;
    for (int ib32 = lo; ib32 < hi; ++ib32) {
        // Low nibble drives the even `ib32` (ls1), high nibble the odd one --
        // the same pairing the full-block body encodes by walking pairs.
        const unsigned int ls = (ib32 & 1)
            ? 2 * (unsigned int)(scales[ib32 / 2] >> 4) + 1
            : 2 * (unsigned int)(scales[ib32 / 2] & 0xF) + 1;
        int sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned int i1 = (unsigned int)qs[2 * l + 0] |
                                    (((unsigned int)qh[ib32 - lo] << (8 - 2 * l)) & 256u);
            const unsigned int i2 = (unsigned int)qs[2 * l + 1] |
                                    (((unsigned int)qh[ib32 - lo] << (7 - 2 * l)) & 256u);
            const unsigned int sgn = (unsigned int)signs[l] * 0x01010101u;
            const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
            const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
            const int g1 = (int)iq3s_grid[i1];
            const int g2 = (int)iq3s_grid[i2];
            sumi = wk_dp4a(__vsub4(g1 ^ s0, s0),
                           wk_ld_u32((const unsigned char *)q8), sumi);
            sumi = wk_dp4a(__vsub4(g2 ^ s1, s1),
                           wk_ld_u32((const unsigned char *)q8 + 4), sumi);
            q8 += 8;
        }
        qs += 8;
        signs += 4;
        bsum += sumi * (int)ls;
    }
    return __fmul_rn(d, (float)bsum);
}

// IQ4_XS partial over the four 64-element `ib` steps `[lo, hi)`.
//
// `_acc` above loops `ib = 0,2,4,6` (WK_QK_K/32 = 8 sub-blocks of 32, taken two
// at a time) and does `h >>= 4` ONCE per step, so one step consumes exactly one
// nibble of `scales_h` and one byte of `scales_l`:
//   scales_l -> +lo        (one byte per step: `scales_l[ib/2]`)
//   scales_h -> >> 4*lo    (ONE nibble per step)
//   qs       -> +32*lo     (two 16-byte halves)
//   q8       -> +64*lo     (two 32-element sub-blocks)
//
// `units` is therefore 4, not 8.  Every one of these four strides was wrong on
// the first attempt (units 8, scales_l/2, h >> 8*lo, and a missing nibble
// shift), and the ONLY symptom was the model collapsing to 3579 copies of
// token 0: MVCHECK reported mismatched=0 throughout because it only exercises
// the batchk path.  The float-vs-float microbench is not enough either -- check
// `units` against the `_acc` loop step first, then verify against real weights.
WK_DEV float wk_vec_dot_iq4_xs_q8_k_part(const unsigned char *w,
                                           const unsigned char *y, int lo, int hi) {
    const float d4d8 = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned int *lutp = (const unsigned int *)kvalues_iq4nl;
    const unsigned int lt0 = lutp[0], lt1 = lutp[1], lt2 = lutp[2], lt3 = lutp[3];
    unsigned short h = (unsigned short)(wk_ld_u16(w + 2) >> (4 * lo));
    const unsigned char *scales_l = w + 4 + lo;
    const unsigned char *qs = w + 8 + 32 * (size_t)lo;
    const signed char *q8 = wk_q8k_qs(y) + 64 * lo;
    float acc = 0.0f;
    for (int it = lo; it < hi; ++it) {
        const unsigned char ls1 = (unsigned char)((scales_l[0] & 0xF) | ((h << 4) & 0x30));
        const unsigned char ls2 = (unsigned char)((scales_l[0] >> 4)  | ((h << 2) & 0x30));
        h >>= 4;
        const float d1 = __fmul_rn(d4d8, (float)((int)ls1 - 32));
        const float d2 = __fmul_rn(d4d8, (float)((int)ls2 - 32));
        // 16 qs bytes = four 32-bit words; wk_iq4nl_lut16 turns one word into
        // the low-nibble and high-nibble table lookups as two packed int8 words,
        // so 32 elements become four dp4a pairs instead of 32 scalar multiplies.
        // LOW nibbles pair with q8[0..15], HIGH nibbles with q8[16..31]
        // (ggml-quants.c dequantize_row_iq4_xs puts the low nibbles first).
        int sumi1 = 0, sumi2 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = wk_iq4nl_lut16_lv(wk_ld_u32(qs + 4 * j), lt0, lt1, lt2, lt3);
            sumi1 = wk_dp4a(v.x, (int)wk_ld_u32((const unsigned char *)q8 + 4 * j), sumi1);
            sumi2 = wk_dp4a(v.y, (int)wk_ld_u32((const unsigned char *)q8 + 16 + 4 * j), sumi2);
        }
        acc = __fadd_rn(acc, __fmul_rn(d1, (float)(sumi1 + sumi2)));
        qs += 16;
        q8 += 32;
        sumi1 = sumi2 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = wk_iq4nl_lut16_lv(wk_ld_u32(qs + 4 * j), lt0, lt1, lt2, lt3);
            sumi1 = wk_dp4a(v.x, (int)wk_ld_u32((const unsigned char *)q8 + 4 * j), sumi1);
            sumi2 = wk_dp4a(v.y, (int)wk_ld_u32((const unsigned char *)q8 + 16 + 4 * j), sumi2);
        }
        acc = __fadd_rn(acc, __fmul_rn(d2, (float)(sumi1 + sumi2)));
        qs += 16;
        q8 += 32;
        scales_l += 1;
    }
    return acc;
}

// --- IQ4_XS: 136 B = d @0 (f16) | scales_h @2 (u16) | scales_l[4] @4 | qs[128] @8
// iq_kernels.c:966 iq4_xs_q8_k_scalar_impl.  Plain kvalues_iq4nl lookup (no
// sign table); `ls` HAS the -32 bias; no 0.125 output factor.
WK_DEV float wk_vec_dot_iq4_xs_q8_k_acc(const unsigned char *w,
                                          const unsigned char *y, float acc) {
    const float d4d8 = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const unsigned int *lutp = (const unsigned int *)kvalues_iq4nl;
    const unsigned int lt0 = lutp[0], lt1 = lutp[1], lt2 = lutp[2], lt3 = lutp[3];
    unsigned short h = wk_ld_u16(w + 2);
    const unsigned char *scales_l = w + 4;
    const unsigned char *qs = w + 8;
    const signed char *q8 = wk_q8k_qs(y);
    for (int ib = 0; ib < WK_QK_K / 32; ib += 2) {
        const unsigned char ls1 = (unsigned char)((scales_l[ib / 2] & 0xF) | ((h << 4) & 0x30));
        const unsigned char ls2 = (unsigned char)((scales_l[ib / 2] >> 4)  | ((h << 2) & 0x30));
        h >>= 4;
        const float d1 = __fmul_rn(d4d8, (float)((int)ls1 - 32));
        const float d2 = __fmul_rn(d4d8, (float)((int)ls2 - 32));
        // 16 qs bytes = four 32-bit words; wk_iq4nl_lut16 turns one word into
        // the low-nibble and high-nibble table lookups as two packed int8 words,
        // so 32 elements become four dp4a pairs instead of 32 scalar multiplies.
        // LOW nibbles pair with q8[0..15], HIGH nibbles with q8[16..31]
        // (ggml-quants.c dequantize_row_iq4_xs puts the low nibbles first).
        int sumi1 = 0, sumi2 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = wk_iq4nl_lut16_lv(wk_ld_u32(qs + 4 * j), lt0, lt1, lt2, lt3);
            sumi1 = wk_dp4a(v.x, (int)wk_ld_u32((const unsigned char *)q8 + 4 * j), sumi1);
            sumi2 = wk_dp4a(v.y, (int)wk_ld_u32((const unsigned char *)q8 + 16 + 4 * j), sumi2);
        }
        acc = __fadd_rn(acc, __fmul_rn(d1, (float)(sumi1 + sumi2)));
        qs += 16;
        q8 += 32;
        sumi1 = sumi2 = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = wk_iq4nl_lut16_lv(wk_ld_u32(qs + 4 * j), lt0, lt1, lt2, lt3);
            sumi1 = wk_dp4a(v.x, (int)wk_ld_u32((const unsigned char *)q8 + 4 * j), sumi1);
            sumi2 = wk_dp4a(v.y, (int)wk_ld_u32((const unsigned char *)q8 + 16 + 4 * j), sumi2);
        }
        acc = __fadd_rn(acc, __fmul_rn(d2, (float)(sumi1 + sumi2)));
        qs += 16;
        q8 += 32;
    }
    return acc;
}

// --- IQ1_S: 50 B = d @0 (f16) | qs[32] @2 | qh[8] as u16 @34 ---------------
// iq_kernels.c:1231 iq1_s_q8_k_scalar_impl.
//   value = fp16(d) * ls * (grid + delta*IQ1S_DELTA), ls = 2*((qh>>12)&7)+1,
//   delta = +-1 from qh bit 0x8000.  The delta term uses y->bsums, so it is
//   accumulated separately as sumi1 with the same integer ls/delta weights.
#define WK_IQ1S_DELTA 0.125f
// IQ1_S partial over `[lo, hi)` 32-element `ib` groups.  Each `ib` is fully
// self-contained: 4 `qs` bytes, one `qh` u16 (its own 3-bit high index and
// scale/delta), and the two `bsum` entries its 32 activations own.  `units` is
// therefore 8.
WK_DEV float wk_vec_dot_iq1_s_q8_k_part(const unsigned char *w,
                                          const unsigned char *y, int lo, int hi) {
    const signed char *q8 = wk_q8k_qs(y) + 32 * lo;
    const unsigned char *qs = w + 2 + 4 * lo;
    const unsigned char *qh_bytes = w + 34 + 2 * lo;
    int sumi = 0, sumi1 = 0;
    for (int ib = lo; ib < hi; ++ib) {
        const unsigned short qh = wk_ld_u16(qh_bytes);
        const int ls = 2 * (int)((qh >> 12) & 7) + 1;
        const int delta = (qh & 0x8000) ? -1 : 1;
        int lsum = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned int idx = (unsigned int)qs[l] |
                                     (((unsigned int)((qh >> (3 * l)) & 7)) << 8);
            const unsigned long long g = iq1s_grid[idx];
            lsum = wk_dp4a((int)(unsigned int)g,
                            wk_ld_u32((const unsigned char *)q8), lsum);
            lsum = wk_dp4a((int)(unsigned int)(g >> 32),
                            wk_ld_u32((const unsigned char *)q8 + 4), lsum);
            q8 += 8;
        }
        sumi  += ls * lsum;
        sumi1 += ls * delta * (wk_q8k_bsum(y, 2 * ib + 0) + wk_q8k_bsum(y, 2 * ib + 1));
        qs += 4;
        qh_bytes += 2;
    }
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    const float tot = __fadd_rn((float)sumi, __fmul_rn(WK_IQ1S_DELTA, (float)sumi1));
    return __fmul_rn(d, tot);
}

WK_DEV float wk_vec_dot_iq1_s_q8_k_acc(const unsigned char *w,
                                         const unsigned char *y, float acc) {
    const signed char *q8 = wk_q8k_qs(y);
    const unsigned char *qs = w + 2;
    const unsigned char *qh_bytes = w + 34;
    int sumi = 0, sumi1 = 0;
    for (int ib = 0; ib < WK_QK_K / 32; ++ib) {
        const unsigned short qh = wk_ld_u16(qh_bytes + ib * 2);
        const int ls = 2 * (int)((qh >> 12) & 7) + 1;
        const int delta = (qh & 0x8000) ? -1 : 1;
        int lsum = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned int idx = (unsigned int)qs[l] |
                                     (((unsigned int)((qh >> (3 * l)) & 7)) << 8);
            const unsigned long long g = iq1s_grid[idx];
            // `iq1s_grid` entries are eight SIGNED bytes and so is the activation,
            // i.e. the 8-term scalar loop below is exactly two dp4a steps.  The
            // scalar form was the whole reason IQ1_S ran at 131 GB/s while the
            // structurally similar IQ3_XXS (which already used dp4a) hit 654.
            lsum = wk_dp4a((int)(unsigned int)g,
                            wk_ld_u32((const unsigned char *)q8), lsum);
            lsum = wk_dp4a((int)(unsigned int)(g >> 32),
                            wk_ld_u32((const unsigned char *)q8 + 4), lsum);
            q8 += 8;
        }
        sumi  += ls * lsum;
        sumi1 += ls * delta * (wk_q8k_bsum(y, 2 * ib + 0) + wk_q8k_bsum(y, 2 * ib + 1));
        qs += 4;
    }
    const float d = __fmul_rn(wk_f16_at(w, 0), wk_q8k_d(y));
    // sumf += d * (float)(sumi + IQ1S_DELTA * sumi1)
    const float tot = __fadd_rn((float)sumi, __fmul_rn(WK_IQ1S_DELTA, (float)sumi1));
    return __fadd_rn(acc, __fmul_rn(d, tot));
}

// --- IQ1_M: 56 B = qs[32] @0 | qh[16] @32 | scales[8] @48 -------------------
// iq_kernels.c:1402 iq1_m_q8_k_scalar_impl.  Super-scale is an f16 packed
// across the 8 scale bytes (iq1m_scale_t); per-32 scales are 3-bit at
// 6*(ib%2)+{0,3}; deltas come from qh bits 0x08 / 0x80.
#define WK_IQ1M_DELTA 0.125f
WK_DEV float wk_iq1m_scale_f16(const unsigned char *w) {
    // iq_kernels.c:1300 iq1_m_scale_f16.
    const unsigned short sc0 = wk_ld_u16(w + 48);
    const unsigned short sc1 = wk_ld_u16(w + 50);
    const unsigned short sc2 = wk_ld_u16(w + 52);
    const unsigned short sc3 = wk_ld_u16(w + 54);
    const unsigned short scale_u16 = (unsigned short)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0) |
                                     ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000));
    const unsigned char bits[2] = {(unsigned char)(scale_u16 & 0xFF),
                                   (unsigned char)(scale_u16 >> 8)};
    return wk_f16_at(bits, 0);
}

WK_DEV float wk_vec_dot_iq1_m_q8_k_acc(const unsigned char *w,
                                         const unsigned char *y, float acc) {
    const signed char *q8 = wk_q8k_qs(y);
    const unsigned char *qs = w;
    const unsigned char *qh = w + 32;
    int sumi1 = 0, sumi2 = 0;
    for (int ib = 0; ib < WK_QK_K / 32; ++ib) {
        int delta[4];
        delta[0] = (qh[0] & 0x08) ? -1 : 1;
        delta[1] = (qh[0] & 0x80) ? -1 : 1;
        delta[2] = (qh[1] & 0x08) ? -1 : 1;
        delta[3] = (qh[1] & 0x80) ? -1 : 1;
        int sum1[2], sum2[2];
        sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
        for (int l = 0; l < 4; ++l) {
            const unsigned int idx = (unsigned int)qs[l] |
                    (((unsigned int)qh[l / 2] << (8 - 4 * (l % 2))) & 0x700u);
            const unsigned long long g = iq1s_grid[idx];
            // 8 signed products and 8 raw bytes summed per grid entry -- both are
            // two dp4a steps (the second one against a broadcast 1).  Same
            // reasoning as IQ1_S: the scalar form cost more than the memory it
            // was waiting on.
            const int a0 = wk_ld_u32((const unsigned char *)q8);
            const int a1 = wk_ld_u32((const unsigned char *)q8 + 4);
            int lsum1 = wk_dp4a((int)(unsigned int)g, a0, 0);
            lsum1 = wk_dp4a((int)(unsigned int)(g >> 32), a1, lsum1);
            int lsum2 = wk_dp4a(0x01010101, a0, 0);
            lsum2 = wk_dp4a(0x01010101, a1, lsum2);
            q8 += 8;
            sum1[l / 2] += lsum1;
            sum2[l / 2] += lsum2 * delta[l];
        }
        const unsigned short sc = wk_ld_u16(w + 48 + (ib / 2) * 2);
        const int ls1 = 2 * (int)((sc >> (6 * (ib % 2) + 0)) & 0x7) + 1;
        const int ls2 = 2 * (int)((sc >> (6 * (ib % 2) + 3)) & 0x7) + 1;

        sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
        sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
        qs += 4;
        qh += 2;
    }
    const float d = __fmul_rn(wk_iq1m_scale_f16(w), wk_q8k_d(y));
    const float tot = __fadd_rn((float)sumi1, __fmul_rn(WK_IQ1M_DELTA, (float)sumi2));
    return __fadd_rn(acc, __fmul_rn(d, tot));
}

#endif // WK_CUDA_VECDOTQ_CUH
