// dotq.cuh -- the per-type dot dispatch (`Q35QuantInfo` + `q35_dot_1blk` +
// `q35_dot_row`) factored out of mmvq.cu so a second .cu can call it.
//
// The bodies moved here VERBATIM from mmvq.cu (2026-11, when mmq.cu needed the
// same table); mmvq.cu now just includes this header.  They live in a header
// rather than a .cu because `q35_dot_1blk` is `__forceinline__ device` and its
// whole point is that the caller's per-type loop unrolls -- going through a
// real function would put the block bodies behind a call and the per-type
// switch would no longer be resolved at compile time (the mmvq.cu header
// explains that design).
//
// Anchor for the numerics: vecdotq.cuh (per-type block bodies, ported from
// ggml-quants.c) and mmvq.cu (the reduction-order contract).
#ifndef Q35_CUDA_DOTQ_CUH
#define Q35_CUDA_DOTQ_CUH

#include "common.cuh"
#include "vecdotq.cuh"
#include "api.h"
#include <cstdio>
#include <cstdlib>

// ---------------------------------------------------------------------------
// per-type geometry.  MUST agree with src/gguf.zig blockElems/blockBytes for
// the *native* block (not the 256-element GGUF row-block framing).
// ---------------------------------------------------------------------------
struct Q35QuantInfo {
    int block_elems;    // elements per native block (32 or 256)
    int block_bytes;    // bytes per native WEIGHT block (18 for q4_0 ...)
    int act_bytes;      // bytes per ACTIVATION block: 34 (Q8_0) or 292 (Q8_K)
    int wants_q8k;      // 1 -> Q8_K activation, 0 -> Q8_0 activation
};

// __host__ __device__ on purpose: the host launchers validate `ttype` and
// `cols` with the same table the kernel uses, so a mismatch between the two
// cannot happen.
__host__ __device__ __forceinline__ Q35QuantInfo q35_quant_info(int ttype) {
    Q35QuantInfo info;
    info.block_elems = 0;
    info.block_bytes = 0;
    // The activation block is a SEPARATE layout from the weight block and has
    // its own stride.  For the 32-element family the weight block is 18-24 B
    // but the activation is always a 34 B block_q8_0; for the 256-element
    // family it is always a 292 B block_q8_K.  Walking both with the weight
    // stride (the obvious bug) silently desynchronises the activation after
    // the first block -- and q8_0 is the one type where the two strides
    // coincide, so it passes while every other type is wrong.
    info.act_bytes = Q35_Q8_0_BLOCK_BYTES;
    info.wants_q8k = 0;
    switch (ttype) {
        case Q35_TT_Q8_0:    info.block_elems = 32;  info.block_bytes = Q35_BYTES_Q8_0;    break;
        case Q35_TT_Q4_0:    info.block_elems = 32;  info.block_bytes = Q35_BYTES_Q4_0;    break;
        case Q35_TT_Q4_1:    info.block_elems = 32;  info.block_bytes = Q35_BYTES_Q4_1;    break;
        case Q35_TT_Q5_0:    info.block_elems = 32;  info.block_bytes = Q35_BYTES_Q5_0;    break;
        case Q35_TT_Q5_1:    info.block_elems = 32;  info.block_bytes = Q35_BYTES_Q5_1;    break;
        case Q35_TT_IQ4_NL:  info.block_elems = 32;  info.block_bytes = Q35_BYTES_IQ4_NL;  break;
        // Q2_0 的原生块是 64 元素，配两个连续的 Q8_0 激活块。
        case Q35_TT_Q2_0:    info.block_elems = 64;  info.block_bytes = Q35_BYTES_Q2_0;
                             info.act_bytes = 2 * Q35_BYTES_Q8_0; break;
        case Q35_TT_Q2_K:    info.block_elems = 256; info.block_bytes = Q35_BYTES_Q2_K;    info.wants_q8k = 1; break;
        case Q35_TT_Q3_K:    info.block_elems = 256; info.block_bytes = Q35_BYTES_Q3_K;    info.wants_q8k = 1; break;
        case Q35_TT_Q4_K:    info.block_elems = 256; info.block_bytes = Q35_BYTES_Q4_K;    info.wants_q8k = 1; break;
        case Q35_TT_Q5_K:    info.block_elems = 256; info.block_bytes = Q35_BYTES_Q5_K;    info.wants_q8k = 1; break;
        case Q35_TT_Q6_K:    info.block_elems = 256; info.block_bytes = Q35_BYTES_Q6_K;    info.wants_q8k = 1; break;
        case Q35_TT_IQ1_S:   info.block_elems = 256; info.block_bytes = Q35_BYTES_IQ1_S;   info.wants_q8k = 1; break;
        case Q35_TT_IQ1_M:   info.block_elems = 256; info.block_bytes = Q35_BYTES_IQ1_M;   info.wants_q8k = 1; break;
        case Q35_TT_IQ2_XXS: info.block_elems = 256; info.block_bytes = Q35_BYTES_IQ2_XXS; info.wants_q8k = 1; break;
        case Q35_TT_IQ2_XS:  info.block_elems = 256; info.block_bytes = Q35_BYTES_IQ2_XS;  info.wants_q8k = 1; break;
        case Q35_TT_IQ2_S:   info.block_elems = 256; info.block_bytes = Q35_BYTES_IQ2_S;   info.wants_q8k = 1; break;
        case Q35_TT_IQ3_XXS: info.block_elems = 256; info.block_bytes = Q35_BYTES_IQ3_XXS; info.wants_q8k = 1; break;
        case Q35_TT_IQ3_S:   info.block_elems = 256; info.block_bytes = Q35_BYTES_IQ3_S;   info.wants_q8k = 1; break;
        case Q35_TT_IQ4_XS:  info.block_elems = 256; info.block_bytes = Q35_BYTES_IQ4_XS;  info.wants_q8k = 1; break;
        default:                                                                          break;
    }
    if (info.block_elems != 0 && info.wants_q8k) info.act_bytes = Q35_BYTES_Q8_K;
    return info;
}

// Sub-block count of a 256-element block for `ttype`, and whether the split-lane
// decode kernel has a partial-dot implementation for it.  The split kernel
// subdivides a block into `SPLIT` pieces of equal sub-block count, which is why
// only types whose 256 elements factor evenly AND that have a `_part` body are
// accepted.  Everything else keeps the whole-block path (`q35_dot_1blk`).
//
// MUST stay a pure constant table: this is `__device__ __host__` and the device
// side (`q35_dot_blk_part` inside the split kernel) calls it too.  Putting a
// `getenv` debug switch in here compiles fine, runs on the host, and silently
// corrupts the device-side answer -- the model output turned into 3579 tokens of
// gibberish with `mismatched=0` everywhere, and both `_part` bodies matched
// `_acc` in a standalone gate.  A/B switches belong in the launcher, which is
// host-only; this table must not read the environment.
__device__ __host__ __forceinline__ int q35_split_units(int ttype) {
    // The unit is the native per-32 scale group, so a 256-element block is
    // always 8 units.  IQ3_XXS is the first type with a `_part` body; add to
    // this switch as each one is implemented and verified with MVCHECK.
    switch (ttype) {
        case Q35_TT_IQ3_XXS: return 8;
        case Q35_TT_IQ2_S:   return 8;
        // IQ3_S packs two 32-element sub-blocks per `scales[]` byte, so its
        // `_part` body can only start on a PAIR boundary; `q35_split_min_per`
        // reports that constraint and the launcher clamps `split` to respect it.
        case Q35_TT_IQ3_S:   return 8;
        // Q4_K splits on its four 64-element q4 BYTE ROWS, not on the sixteen
        // 16-element sub-blocks `q35_dot_scaled16` uses: only the row boundary
        // keeps each lane's 32-byte read contiguous.  Slicing on the arithmetic
        // sub-block boundary instead measured 298 -> 316 GB/s (nothing) on
        // 27B 17408x5120 because every lane read 16 strided bytes, while row
        // slicing gives 298 -> 553 GB/s.  See `q35_vec_dot_q4_k_q8_k_part`.
        case Q35_TT_Q4_K:    return 4;
        // IQ4_XS above walks four 64-element `ib` steps (`h >>= 4` once per
        // step), each touching 32 contiguous qs bytes, so all four boundaries
        // are valid.  See `q35_vec_dot_iq4_xs_q8_k_part`.
        case Q35_TT_IQ4_XS:  return 4;
        // IQ2_XXS / IQ2_XS: eight 32-element `ib32` groups, each read as 8
        // contiguous weight bytes plus 32 contiguous activation bytes and
        // owning its own scale.  See the `_part` bodies.
        case Q35_TT_IQ2_XXS: return 8;
        case Q35_TT_IQ2_XS:  return 8;
        // IQ1_S: eight 32-element `ib` groups, each owning 4 qs bytes, one qh
        // u16 (its high index + its own scale/delta) and its two bsum entries.
        // Without a split this type ran at 131 GB/s -- the slowest in the 27B
        // IQ3_XXS mix -- because a single warp per 256-element block leaves the
        // grid-shaped `iq1s_grid` fetches exposed.
        case Q35_TT_IQ1_S:   return 8;
        default:             return 0;   // no split path: caller uses 1blk
    }
}

// Smallest valid slice width (in 32-element units) for `ttype`'s `_part` body.
// Most bodies are fine with any width; IQ3_S packs two sub-blocks per scale byte
// and therefore needs an even, non-zero slice.  The launcher clamps `split` down
// until `units / split >= min_per`, so a body can never be handed a range it
// would have to reject.
__device__ __host__ __forceinline__ int q35_split_min_per(int ttype) {
    switch (ttype) {
        case Q35_TT_IQ3_S: return 1;
        default:           return 1;
    }
}

// ---------------------------------------------------------------------------
// WEIGHT-DECODE REUSE ACROSS TOKENS (`q35_dot_blk_part_tok`).
//
// `q35_dot_blk_part` decodes the WEIGHT every time it is called, and its
// callers call it once per token.  For IQ3_XXS that means the token loop
// re-runs the `iq3xxs_grid` lookups, the `q35_iq_signs8` expansion and the
// `__vcmpne4`/`__vsub4` sign application once per token, even though none of
// them depend on the activation.  Measured on 27B IQ3_XXS (5120x17408, k=4):
// the kernel is COMPUTE bound (sm__throughput 69%, dram 18%) and a k=4 call
// costs 3.3x a k=1 call, while llama.cpp's equivalent costs 1.27x -- it
// decodes the weight once for the whole batch.
//
// Decoding once and keeping the packed int8 groups in registers removes that
// duplication.  Measured (probe, 17408x5120, us/call):
//     k=1:  42.6 -> 39.2      k=2:  77.6 -> 59.7      k=4: 149.6 -> 99.9
// i.e. 1.08x / 1.30x / 1.50x, bit-identical results (checked per element).
//
// Only IQ3_XXS has this path; every other type keeps `q35_dot_blk_part`.  A
// type is added by giving it a `W<type>` struct plus a `decode_<type>_32`
// that returns the packed groups and then extending the switch.

// One decoded 32-element IQ3_XXS sub-block: 8 int8 groups (4 elements each)
// with the sign already applied, plus the pre-scaled `ls`.
struct Q35W32 {
    int v[8];
    int ls;
};

__device__ __forceinline__ Q35W32 q35_decode_iq3_xxs_32(const unsigned char *w,
                                                         int ib32) {
    const unsigned int aux32 = q35_ld_u32(w + 2 + Q35_QK_K / 4 + 4 * ib32);
    Q35W32 r;
    r.ls = 2 * (int)(aux32 >> 28) + 1;
    const unsigned char *q3b = w + 2 + 8 * ib32;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int sgn = q35_iq_signs8((aux32 >> (7 * l)) & 127);
        const int g1 = (int)iq3xxs_grid[q3b[2 * l + 0]];
        const int g2 = (int)iq3xxs_grid[q3b[2 * l + 1]];
        const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
        const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
        r.v[2 * l + 0] = __vsub4(g1 ^ s0, s0);
        r.v[2 * l + 1] = __vsub4(g2 ^ s1, s1);
    }
    return r;
}

// Whether `q35_dot_blk_part_tok` has a decode-reuse body for this type.
__device__ __host__ __forceinline__ int q35_has_tok_reuse(int ttype) {
    return ttype == Q35_TT_IQ3_XXS;
}

// Same value as `q35_dot_blk_part(ttype, w, a, part, split)`, but takes the
// weight decode from `wd`, which the caller computed ONCE for all tokens.
// `wd` holds the `per` sub-blocks of this lane's slice, in `lo..hi` order.
// IQ3_XXS only (see `q35_has_tok_reuse`).
template <int PER>
__device__ __forceinline__ float q35_dot_blk_part_tok_iq3_xxs(const Q35W32 *wd,
                                                              const unsigned char *w,
                                                              const unsigned char *a,
                                                              const unsigned char *a_lo) {
    const float d = __fmul_rn(q35_f16_at(w, 0), q35_q8k_d(a));
    // `a_lo` is `a` advanced to this lane's first sub-block (`32 * lo` int8).
    const signed char *q8 = (const signed char *)a_lo;
    int bsum = 0;
    #pragma unroll
    for (int k = 0; k < PER; ++k) {
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 8; ++l)
            sumi = q35_dp4a(wd[k].v[l],
                            q35_ld_u32((const unsigned char *)q8 + 4 * l), sumi);
        bsum += sumi * wd[k].ls;
        q8 += 32;
    }
    return __fmul_rn(__fmul_rn(d, (float)bsum), 0.25f);
}

// The `i`-th slice `[lo, hi)` of the `units` sub-blocks of one 256-element block.
__device__ __forceinline__ float q35_dot_blk_part(int ttype, const unsigned char *w,
                                                  const unsigned char *a, int part, int split) {
    const int units = q35_split_units(ttype);
    const int per = units / split;          // units must be a multiple of split
    const int lo = part * per;
    const int hi = lo + per;
    // `split > units` would make `per == 0`: an EMPTY range, i.e. the block
    // would silently contribute nothing.  That is rejected here rather than
    // clamped, because a silent all-zeros dot looks like a fast kernel
    // (measured: SPLIT=16 on IQ3_XXS "ran" at 20 tok/s with mismatched=0
    // because it computed zero blocks).  The launcher already clamps `split`
    // down to a divisor of `units`; this is the second line of defence.
    if (per <= 0) return 0.0f;
    switch (ttype) {
        case Q35_TT_IQ3_XXS: return q35_vec_dot_iq3_xxs_q8_k_part(w, a, lo, hi);
        case Q35_TT_IQ2_S:   return q35_vec_dot_iq2_s_q8_k_part(w, a, lo, hi);
        case Q35_TT_IQ3_S:   return q35_vec_dot_iq3_s_q8_k_part(w, a, lo, hi);
        case Q35_TT_Q4_K:    return q35_vec_dot_q4_k_q8_k_part(w, a, lo, hi);
        case Q35_TT_IQ4_XS:  return q35_vec_dot_iq4_xs_q8_k_part(w, a, lo, hi);
        case Q35_TT_IQ2_XXS: return q35_vec_dot_iq2_xxs_q8_k_part(w, a, lo, hi);
        case Q35_TT_IQ2_XS:  return q35_vec_dot_iq2_xs_q8_k_part(w, a, lo, hi);
        case Q35_TT_IQ1_S:   return q35_vec_dot_iq1_s_q8_k_part(w, a, lo, hi);
        default:             return 0.0f;
    }
}

// One activation block, folded into `acc` for weight type `ttype`.
// `a` points at ONE activation block (34 B for Q8_0, 292 B for Q8_K); the
// per-type reference is named in vecdotq.cuh next to each function.
__device__ __forceinline__ float q35_dot_1blk(int ttype, const unsigned char *w,
                                              const unsigned char *a, float acc) {
    switch (ttype) {
        case Q35_TT_Q8_0:    return q35_vec_dot_q8_0_q8_0_acc(w, a, acc);
        case Q35_TT_Q4_0:    return q35_vec_dot_q4_0_q8_0_acc(w, a, acc);
        case Q35_TT_Q4_1:    return q35_vec_dot_q4_1_q8_0_acc(w, a, acc);
        case Q35_TT_Q5_0:    return q35_vec_dot_q5_0_q8_0_acc(w, a, acc);
        case Q35_TT_Q5_1:    return q35_vec_dot_q5_1_q8_0_acc(w, a, acc);
        case Q35_TT_IQ4_NL:  return q35_vec_dot_iq4_nl_q8_0_acc(w, a, acc);
        case Q35_TT_Q2_0:    return q35_vec_dot_q2_0_q8_0_acc(w, a, acc);
        case Q35_TT_Q2_K:    return q35_vec_dot_q2_k_q8_k_acc(w, a, acc);
        case Q35_TT_Q3_K:    return q35_vec_dot_q3_k_q8_k_acc(w, a, acc);
        case Q35_TT_Q4_K:    return q35_vec_dot_q4_k_q8_k_acc(w, a, acc);
        case Q35_TT_Q5_K:    return q35_vec_dot_q5_k_q8_k_acc(w, a, acc);
        case Q35_TT_Q6_K:    return q35_vec_dot_q6_k_q8_k_acc(w, a, acc);
        case Q35_TT_IQ1_S:   return q35_vec_dot_iq1_s_q8_k_acc(w, a, acc);
        case Q35_TT_IQ1_M:   return q35_vec_dot_iq1_m_q8_k_acc(w, a, acc);
        case Q35_TT_IQ2_XXS: return q35_vec_dot_iq2_xxs_q8_k_acc(w, a, acc);
        case Q35_TT_IQ2_XS:  return q35_vec_dot_iq2_xs_q8_k_acc(w, a, acc);
        case Q35_TT_IQ2_S:   return q35_vec_dot_iq2_s_q8_k_acc(w, a, acc);
        case Q35_TT_IQ3_XXS: return q35_vec_dot_iq3_xxs_q8_k_acc(w, a, acc);
        case Q35_TT_IQ3_S:   return q35_vec_dot_iq3_s_q8_k_acc(w, a, acc);
        case Q35_TT_IQ4_XS:  return q35_vec_dot_iq4_xs_q8_k_acc(w, a, acc);
        default:             return acc;  // unreachable: host validates ttype
    }
}

// f16 / bf16 weights (2 bytes per element, no block metadata) against the
// engine's f32 activation, left to right.  The widening is EXACT for both
// types, so the products are the same f32 values the materialized-f32 kernel
// multiplied; the loop order here is the same `c = 0..cols-1` fold that
// `q35_k_mul_mat_vec_f32` uses, INCLUDING its `fmaf` (fused multiply-add, one
// rounding).  A `__fmul_rn`+`__fadd_rn` pair would round twice per term and
// drift ~1 ulp per block, enough to flip an argmax -- see the w16 header in
// mmvq.cu for the measured consequence on the BF16 model.
__device__ __forceinline__ float q35_dot_row_w16(int ttype, const unsigned char *wrow,
                                                 const float *xrow, int cols) {
    float acc = 0.0f;
    const uint16_t *w = (const uint16_t *)wrow;
    if (ttype == Q35_TT_BF16) {
        // bf16 is the top half of an f32: shift the raw bits into the exponent
        // field.  Exact, no rounding.
        for (int c = 0; c < cols; ++c) {
            acc = fmaf(__uint_as_float((uint32_t)w[c] << 16), xrow[c], acc);
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            acc = fmaf(__half2float(__ushort_as_half(w[c])), xrow[c], acc);
        }
    }
    return acc;
}

// Whole-row dot: walk `nblk` native blocks of one weight row against one
// activation row, strictly left to right (see the header on reduction order).
__device__ __forceinline__ float q35_dot_row(int ttype, const unsigned char *wrow,
                                             const unsigned char *arow,
                                             int weight_bytes, int act_bytes, int nblk) {
    // Two independent strides on purpose: weight block != activation block.
    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        acc = q35_dot_1blk(ttype, wrow + (size_t)b * (size_t)weight_bytes,
                           arow + (size_t)b * (size_t)act_bytes, acc);
    }
    return acc;
}

// A warp is 32 lanes; the coalescing width of both kernels below.
#define Q35_WARP 32

#endif // Q35_CUDA_DOTQ_CUH
