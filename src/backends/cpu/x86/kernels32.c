/*
 * kernels32.c — 32-element dot-product kernels: 4-bit weight x Q8_0 activation.
 *
 * Ported from the Zig references (the ORACLE this file must match exactly):
 *   src/simd/kern32.zig : q4_0_q8_0_ref (L410) / q4_1_q8_0_ref (L455) /
 *                         iq4_nl_q8_0_ref (L680)
 *   src/simd/kerniq.zig : kvalues_iq4nl (L32)
 *   src/simd/act.zig    : quantizeQ8_0 (L23)
 *
 * Contract (n is a multiple of 32):
 *   vx = weight row, 32 elements per block
 *   vy = Q8_0 activation row, 34 bytes per 32-element block:
 *         f16 scale d @0, 32 x int8 qs @2
 *   X_q8_0(n, vx, vy) returns the dot product of the dequantized rows.
 *
 * Public API (exactly these — NOT static, no prefix):
 *   float q4_0_q8_0(int n, const void* vx, const void* vy);
 *   float q4_1_q8_0(int n, const void* vx, const void* vy);
 *   float iq4_nl_q8_0(int n, const void* vx, const void* vy);
 *   void  quantize_q8_0(int n, const float* x, uint8_t* out);
 *
 * Every internal symbol is static and prefixed k32_ (sibling C files in this
 * directory are concatenated; collisions break the build).
 *
 * The AVX2 kernels compute each block's integer sums EXACTLY (i16 x i16 ->
 * i32 pair products via vpmaddw, no saturation), then apply the same float
 * arithmetic as the scalar path in the same order — scalar and AVX2 results
 * are bit-identical.
 */
#include <stdint.h>
#include "iq_tables.h"
#include <string.h>
#include <immintrin.h>
#include "cpu_caps.h"

/* ------------------------------------------------------------------ */
/* runtime dispatch: cpu_has_avx2() is the shared probe in cpu_caps.c, */
/* probed once at load time. Do NOT re-implement cpuid/xgetbv here.    */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */
/* f16 <-> f32 bit conversions (exact; matches zig f16At / f32ToF16)  */
/* ------------------------------------------------------------------ */

static inline float k32_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)(h & 0x3FFu);
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) return 0.0f;
        /* f16 subnormal: value = mant * 2^-24; normalize mant into [512,1024) */
        uint32_t m = mant;
        uint32_t lz = 0;
        while (m < 0x200u) { m <<= 1; lz++; }
        /* value = (1 + (m-512)/512) * 2^(-15-lz) */
        out = sign | ((112u - lz) << 23) | ((m & 0x1FFu) << 14);
    } else if (exp == 31) {
        /* inf / nan */
        out = sign | 0x7F800000u | ((mant << 14) & 0x7FFFFFu);
    } else {
        /* normal: f32 exponent = f16 exponent + 112 */
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return *(const float *)&out;
}
static inline uint16_t k32_f32_to_f16bits(float x) {
    const uint32_t u = *(const uint32_t *)&x;
    const uint32_t sign = (uint32_t)((u & 0x80000000u) >> 16);
    const uint32_t e = (u >> 23) & 0xFFu;
    const uint32_t m = u & 0x7FFFFFu;
    if (e == 255u) return (uint16_t)(0x7C00u | sign);     /* inf / nan -> inf */
    if (e >= 143u) return (uint16_t)(0x7C00u | sign);     /* > 65504 -> inf   */
    if (e >= 113u) {
        /* normal f16: round 23-bit mantissa to 10 bits, round-to-nearest-even */
        uint32_t keep = m >> 13;
        const uint32_t drop = m & 0x1FFFu;
        const uint32_t up = (drop > 0x1000u) || (drop == 0x1000u && (keep & 1u));
        keep += up;
        uint32_t e16 = e - 112u;
        if (keep >= 0x400u) { keep = 0; e16 += 1; }
        if (e16 > 30u) return (uint16_t)(0x7C00u | sign); /* overflow -> inf */
        return (uint16_t)(sign | (e16 << 10) | keep);
    }
    /* e in [0,112]: f16 subnormal or zero.  k = RN((2^23+m) * 2^(e-126)) */
    {
        const uint32_t t = m | 0x800000u;
        const int s = (int)(126u - e);
        if (s >= 25) return (uint16_t)sign;               /* rounds to 0 */
        uint32_t keep = t >> s;
        const uint32_t drop = t & ((1u << s) - 1u);
        const uint32_t mid = 1u << (s - 1);
        const uint32_t up = (drop > mid) || (drop == mid && (keep & 1u));
        keep += up;
        if (keep >= 0x400u) return (uint16_t)(0x0380u | sign); /* rounds to 2^-14 */
        return (uint16_t)(sign | keep);
    }
}

/* ------------------------------------------------------------------ */
/* safe little-endian 32-bit load (block payloads are only 2-byte       */
/* aligned, so a raw uint32_t dereference is UB / a sanitizer crash)    */
/* ------------------------------------------------------------------ */

static inline uint32_t k32_ld32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

/*
 * iq4_nl / mxfp4 / nvfp4 value tables are declared extern in iq_tables.h and
 * defined once in src/iq_tables.zig (k32_iq4nl_tab is the int32 mirror of
 * kvalues_iq4nl, generated at comptime; kvalues_fp4 is the int8 mxfp4 table,
 * which upstream aliases as kvalues_mxfp4 at ggml-common.h:1129; k32_nvfp4_values
 * is its f32 view).  The local copies and their _Static_assert guards are gone:
 * the guard moved to iq_table_check.c, which compares the tables the kernels
 * actually see against the upstream anchors.
 */

#if defined(__AVX2__)

/* ------------------------------------------------------------------ */
/* exact integer helpers (AVX2)                                      */
/* ------------------------------------------------------------------ */

/* exact sum of the 8 i32 lanes of v -> int (|total| << 2^31 here).
 *
 * NOTE: this must collapse BOTH 128-bit lanes.  _mm256_alignr_epi8 shifts
 * within a 128-bit lane only (it never crosses the lane boundary), so an
 * alignr-based butterfly loses the upper lane entirely and double-counts the
 * lower one.  Fold the lanes together first, then reduce inside one xmm.
 */
static inline int k32_sum8i32(const __m256i v) {
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));   /* +[2,3,0,1] */
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));   /* +[1,0,3,2] */
    return (int)_mm_cvtsi128_si32(t);
}

/*
 * exact dot product of 32 signed bytes x 32 signed bytes -> int.
 * i16 x i16 -> i32 pair products (vpmaddw), no saturation; |dot| < 2^31.
 */
static inline int k32_dot32_i8_i8(const __m256i x32, const __m256i y32) {
    /* lo 16 bytes: x[0..15] x y[0..15] -> 16 pair products in 8 i32 lanes */
    const __m256i pa = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(x32)),
                                         _mm256_cvtepi8_epi16(_mm256_castsi256_si128(y32)));
    /* hi 16 bytes: x[16..31] x y[16..31] */
    const __m256i pb = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extractf128_si256(x32, 1)),
                                         _mm256_cvtepi8_epi16(_mm256_extractf128_si256(y32, 1)));
    return k32_sum8i32(_mm256_add_epi32(pa, pb));
}

/* ------------------------------------------------------------------ */
/* q4_0 x q8_0   block: 18 bytes = f16 d @0 + 16 x u8 @2 (2 nib/byte) */
/*   sumi = Σ_j [(lo_nib-8) * y[j]  +  (hi_nib-8) * y[j+16]]         */
/* ------------------------------------------------------------------ */

static float k32_q4_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    const __m128i eight = _mm_set1_epi8(8);
    const __m128i fivemask = _mm_set1_epi8(15);
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 18;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const __m128i q = _mm_loadu_si128((const __m128i*)(xb + 2));
        const __m128i lo8 = _mm_sub_epi8(_mm_and_si128(q, fivemask), eight);
        const __m128i hi8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), fivemask), eight);
        __m256i x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo8), hi8, 1);
        const __m256i y32 = _mm256_loadu_si256((const __m256i*)(yb + 2));
        const int sumi = k32_dot32_i8_i8(x32, y32);
        sumf += dx * dy * (float)sumi;
    }
    return sumf;
}

/* ------------------------------------------------------------------ */
/* q4_1 x q8_0   block: 20 bytes = f16 d @0, f16 m @2, 16 x u8 @4     */
/*   (nibbles NOT centered; Q8_0 activation -> Q8_1 min term dropped) */
/*   sumi = Σ_j [lo_nib*y[j] + hi_nib*y[j+16]], sumy = Σ_32 y[j]     */
/* ------------------------------------------------------------------ */

static float k32_q4_1_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    const __m128i fivemask = _mm_set1_epi8(15);
    const __m256i ones = _mm256_set1_epi8(1);
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 20;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float mx = k32_f16_to_f32((uint16_t)(xb[2] | ((uint32_t)xb[3] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const __m128i q = _mm_loadu_si128((const __m128i*)(xb + 4));
        const __m128i lo = _mm_and_si128(q, fivemask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), fivemask);
        __m256i x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        const __m256i y32 = _mm256_loadu_si256((const __m256i*)(yb + 2));
        const int sumi = k32_dot32_i8_i8(x32, y32);
        const int sumy = k32_dot32_i8_i8(y32, ones);
        sumf += dx * dy * (float)sumi + mx * dy * (float)sumy;
    }
    return sumf;
}

/* ------------------------------------------------------------------ */
/* iq4_nl x q8_0  block: 18 bytes = f16 d @0 + 16 x u8 @2             */
/*   nibble indices into kvalues_iq4nl[16]                            */
/* ------------------------------------------------------------------ */

// 对应 ggml-quants.c 的 dequantize_row_iq4_nl。按 32 元素物理块读取，支持窄行及非对齐行首。
void dequant_iq4_nl_avx2(float *dst, const uint8_t *src, size_t blocks) {
    const __m128i lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i mask = _mm_set1_epi8(15);
    for (size_t b = 0; b < blocks; ++b, src += 18, dst += 32) {
        uint16_t bits;
        memcpy(&bits, src, sizeof(bits));
        const __m256 scale = _mm256_set1_ps(_cvtsh_ss(bits));
        const __m128i packed = _mm_loadu_si128((const __m128i *)(src + 2));
        const __m128i halves[2] = {packed, _mm_srli_epi16(packed, 4)};
        for (int h = 0; h < 2; ++h) {
            const __m128i values = _mm_shuffle_epi8(lut, _mm_and_si128(halves[h], mask));
            const __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
            const __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(values, 8)));
            _mm256_storeu_ps(dst + 16*h, _mm256_mul_ps(scale, lo));
            _mm256_storeu_ps(dst + 16*h + 8, _mm256_mul_ps(scale, hi));
        }
    }
}

/* The 16 IQ4_NL values are an IRREGULAR table (-127,-104,-83,-65,-49,-35,
 * -22,-10,1,13,25,38,53,69,89,113), so they cannot be reconstructed
 * arithmetically from the nibble -- a lookup is unavoidable.  The scalar loop
 * does 16 table lookups per 32-element block and writes the result to a stack
 * array `xv[32]` that is then loaded straight back; that store-forwarding round
 * trip plus 16 dependent loads is why IQ4_NL measured ~2.4x slower than IQ4_XS
 * (3.45 vs 8.33 tok/s single-thread).
 *
 * `_mm256_shuffle_epi8` (vpshufb) does all 16 lookups in ONE instruction, but
 * only within each 128-bit lane.  Both lanes get the same 16-byte table
 * (`_mm256_broadcastsi128_si256`), so a single shuffle resolves the full 32
 * nibbles -- this is exactly llama.cpp's `bytes_from_nibbles_32` +
 * `mul_sum_us8_pairs_float` combination (ggml-cpu/arch/x86/quants.c:90 and
 * :197).
 *
 * vpshufb semantics that matter here: the index is the low 4 bits of each byte
 * and bit 7 forces a zero result.  Our indices are already 0..15, and no entry
 * of kvalues_iq4nl is zero, so the LUT is exact with no masking needed.
 *
 * Layout check: the scalar path puts the LOW nibbles at xv[0..15] and the HIGH
 * nibbles at xv[16..31].  `bytes_from_nibbles_32` builds
 * { qb (masked) in low lane, qb>>4 (masked) in high lane } which is the same
 * order, so the resulting y32 lines up element-for-element. */
static float k32_iq4_nl_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;

    /* both 128-bit lanes get the same 16-byte value table */
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i lowMask = _mm256_set1_epi8(0x0F);

    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 18;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));

        /* 16 packed nibble pairs -> 32 byte indices, low lane = low nibbles,
         * high lane = high nibbles (no stack round trip). */
        const __m128i tmp = _mm_loadu_si128((const __m128i*)(xb + 2));
        const __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
        const __m256i idx = _mm256_and_si256(lowMask, bytes);

        /* one vpshufb resolves all 32 weights */
        const __m256i x32 = _mm256_shuffle_epi8(lut, idx);
        const __m256i y32 = _mm256_loadu_si256((const __m256i*)(yb + 2));
        const int sumi = k32_dot32_i8_i8(x32, y32);
        sumf += dx * dy * (float)sumi;
    }
    return sumf;
}

/* AVX512 VNNI 版本一次处理两个 IQ4_NL 块：低 256 位块用 vpshufb 查表得到
 * 有符号权重，u8×s8 的 dpbusd 直接做整数点积，省去 AVX2 的符号扩展和
 * 中间 i16 加法。精确整数和与 AVX2 相同，再按各自块比例转 float 累加。 */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))
static inline float k32_hsum512_ps(__m512 x) {
    __m256 a = _mm512_castps512_ps256(x);
    __m256 b = _mm512_extractf32x8_ps(x, 1);
    __m256 c = _mm256_add_ps(a, b);
    __m128 d = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
    d = _mm_add_ps(d, _mm_movehl_ps(d, d));
    d = _mm_add_ss(d, _mm_movehdup_ps(d));
    return _mm_cvtss_f32(d);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))
static float k32_iq4_nl_q8_0_avx512(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m512i lut512 = _mm512_broadcast_i64x4(lut);
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc = _mm512_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const uint8_t* xb0 = x + ib * 18;
        const uint8_t* xb1 = xb0 + 18;
        const uint8_t* yb0 = y + ib * 34;
        const uint8_t* yb1 = yb0 + 34;
        const float dx0 = k32_f16_to_f32((uint16_t)(xb0[0] | ((uint32_t)xb0[1] << 8)));
        const float dx1 = k32_f16_to_f32((uint16_t)(xb1[0] | ((uint32_t)xb1[1] << 8)));
        const float dy0 = k32_f16_to_f32((uint16_t)(yb0[0] | ((uint32_t)yb0[1] << 8)));
        const float dy1 = k32_f16_to_f32((uint16_t)(yb1[0] | ((uint32_t)yb1[1] << 8)));
        const __m128i t0 = _mm_loadu_si128((const __m128i*)(xb0 + 2));
        const __m128i t1 = _mm_loadu_si128((const __m128i*)(xb1 + 2));
        const __m256i b0 = _mm256_and_si256(lowMask, _mm256_set_m128i(_mm_srli_epi16(t0, 4), t0));
        const __m256i b1 = _mm256_and_si256(lowMask, _mm256_set_m128i(_mm_srli_epi16(t1, 4), t1));
        const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(b0), b1, 1);
        const __m512i w = _mm512_shuffle_epi8(lut512, idx);
        const __m256i y0 = _mm256_loadu_si256((const __m256i*)(yb0 + 2));
        const __m256i y1 = _mm256_loadu_si256((const __m256i*)(yb1 + 2));
        const __m512i yy = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
        const __m512i aw = _mm512_abs_epi8(w);
        const __mmask64 neg = _mm512_cmpgt_epi8_mask(zero, w);
        const __m512i sy = _mm512_mask_sub_epi8(yy, neg, zero, yy);
        const __m512i prod = _mm512_dpbusd_epi32(zero, aw, sy);
        const __m512 sc = _mm512_insertf32x8(
            _mm512_castps256_ps512(_mm256_set1_ps(dx0 * dy0)),
            _mm256_set1_ps(dx1 * dy1), 1);
        acc = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(prod), acc);
    }
    float sumf = k32_hsum512_ps(acc);
    if (nb & 1) {
        const uint8_t* xb = x + ib * 18;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const __m128i tmp = _mm_loadu_si128((const __m128i*)(xb + 2));
        const __m256i idx = _mm256_and_si256(lowMask, _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp));
        const __m256i w = _mm256_shuffle_epi8(lut, idx);
        const __m256i y32 = _mm256_loadu_si256((const __m256i*)(yb + 2));
        sumf += dx * dy * (float)k32_dot32_i8_i8(w, y32);
    }
    return sumf;
}

#else /* !__AVX2__ : thin scalar wrappers (see scalar impls below) */

/* forward decls so the wrappers compile before the scalar bodies */
static float k32_q4_0_q8_0_scalar(int n, const void* vx, const void* vy);
static float k32_q4_1_q8_0_scalar(int n, const void* vx, const void* vy);
static float k32_iq4_nl_q8_0_scalar(int n, const void* vx, const void* vy);

static float k32_q4_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_q4_0_q8_0_scalar(n, vx, vy);
}
static float k32_q4_1_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_q4_1_q8_0_scalar(n, vx, vy);
}
static float k32_iq4_nl_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_iq4_nl_q8_0_scalar(n, vx, vy);
}

#endif /* __AVX2__ */

/* ------------------------------------------------------------------ */
/* scalar kernels (ports of the zig *_ref oracles)                   */
/* ------------------------------------------------------------------ */

static float k32_q4_0_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 18;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        int sumi = 0;
        for (int j = 0; j < 16; j++) {
            const uint8_t b = xb[2 + j];
            sumi += ((int)(b & 0x0F) - 8) * (int)(int8_t)yb[2 + j];
            sumi += ((int)(b >> 4) - 8) * (int)(int8_t)yb[2 + 16 + j];
        }
        sumf += dx * dy * (float)sumi;
    }
    return sumf;
}

static float k32_q4_1_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 20;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float mx = k32_f16_to_f32((uint16_t)(xb[2] | ((uint32_t)xb[3] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        int sumi = 0;
        int sumy = 0;
        for (int j = 0; j < 16; j++) {
            const uint8_t b = xb[4 + j];
            sumi += (int)(b & 0x0F) * (int)(int8_t)yb[2 + j];
            sumi += (int)(b >> 4) * (int)(int8_t)yb[2 + 16 + j];
        }
        for (int j = 0; j < 32; j++) sumy += (int)(int8_t)yb[2 + j];
        sumf += dx * dy * (float)sumi + mx * dy * (float)sumy;
    }
    return sumf;
}

static float k32_iq4_nl_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 18;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        int sumi = 0;
        for (int j = 0; j < 16; j++) {
            const uint8_t b = xb[2 + j];
            sumi += (int)k32_iq4nl_tab[b & 0x0F] * (int)(int8_t)yb[2 + j];
            sumi += (int)k32_iq4nl_tab[b >> 4] * (int)(int8_t)yb[2 + 16 + j];
        }
        sumf += dx * dy * (float)sumi;
    }
    return sumf;
}

/* ------------------------------------------------------------------ */
/* public API                                                         */
/* ------------------------------------------------------------------ */

float q4_0_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_q4_0_q8_0_avx2(n, vx, vy) : k32_q4_0_q8_0_scalar(n, vx, vy);
}

float q4_1_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_q4_1_q8_0_avx2(n, vx, vy) : k32_q4_1_q8_0_scalar(n, vx, vy);
}

float iq4_nl_q8_0(int n, const void* vx, const void* vy) {
#if defined(__AVX2__)
    static int cached_avx512 = -1;
    if (cached_avx512 < 0)
        cached_avx512 = cpu_has_avx512f() && cpu_has_avx512bw() && cpu_has_avx512vl() &&
                        cpu_has_avx512dq() && cpu_has_avx512_vnni();
    if (cached_avx512) return k32_iq4_nl_q8_0_avx512(n, vx, vy);
    if (cpu_has_avx2()) return k32_iq4_nl_q8_0_avx2(n, vx, vy);
    return k32_iq4_nl_q8_0_scalar(n, vx, vy);
#else
    return k32_iq4_nl_q8_0_scalar(n, vx, vy);
#endif
}

/*
 * quantize_q8_0 — replicates src/simd/act.zig quantizeQ8_0 exactly:
 *   amax  = max|x[i..i+31]|
 *   scale = amax > 0 ? amax/127 : 1        (f32, stored as f16)
 *   inv   = amax > 0 ? 1/scale : 0
 *   q     = clamp(round(x*inv), -128, 127)  (round half away from zero)
 */

/* ------------------------------------------------------------------ */
/* q8_0 x q8_0 — both sides are Q8_0 quantized                        */
/* block_q8_0: f16 d @0, 32 x int8 qs @2 (34 bytes)                 */
/* ------------------------------------------------------------------ */

/* Defined below, outside the __AVX2__ block.  Declared up here because the
 * non-AVX2 build's k32_q8_0_q8_0_avx2() stub below calls it, and a build
 * without -mavx2 must still compile (that is the whole point of building
 * for a baseline CPU).  Implicit declaration is an error in C99 and later. */
static float k32_q8_0_q8_0_scalar(int n, const void* vx, const void* vy);

#if defined(__AVX2__)

static inline float k32_hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static float k32_q8_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 34;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const __m256 d = _mm256_set1_ps(dx * dy);
        
        const __m256i x32 = _mm256_loadu_si256((const __m256i*)(xb + 2));
        const __m256i y32 = _mm256_loadu_si256((const __m256i*)(yb + 2));
        
        // i8 x i8 -> i16 pair products -> i32 sum
        const __m256i xl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x32));
        const __m256i xh = _mm256_cvtepi8_epi16(_mm256_extractf128_si256(x32, 1));
        const __m256i yl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(y32));
        const __m256i yh = _mm256_cvtepi8_epi16(_mm256_extractf128_si256(y32, 1));
        
        const __m256i pl = _mm256_madd_epi16(xl, yl);
        const __m256i ph = _mm256_madd_epi16(xh, yh);
        const __m256i sumi = _mm256_add_epi32(pl, ph);
        
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi), acc);
    }
    return k32_hsum_float_8(acc);
}

#else

static float k32_q8_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_q8_0_q8_0_scalar(n, vx, vy);
}

#endif

static float k32_q8_0_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 34;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        int sumi = 0;
        for (int j = 0; j < 32; j++) {
            sumi += (int)(int8_t)xb[2 + j] * (int)(int8_t)yb[2 + j];
        }
        sumf += dx * dy * (float)sumi;
    }
    return sumf;
}

/* VNNI kernel lives in kernels512.c (its own -mavx512vnni compile unit);
 * kernels32.c is compiled with AVX2 flags only, so declare it extern. */
float k512_q8_0_q8_0_vnni(int n, const void* vx, const void* vy);

float q8_0_q8_0(int n, const void* vx, const void* vy) {
    if (cpu_has_avx512_vnni())
        return k512_q8_0_q8_0_vnni(n, vx, vy);
    return cpu_has_avx2() ? k32_q8_0_q8_0_avx2(n, vx, vy) : k32_q8_0_q8_0_scalar(n, vx, vy);
}

/* ------------------------------------------------------------------ */
/* q5_0 x q8_0 — 5-bit weight x Q8_0 activation                      */
/* block_q5_0: f16 d @0, 4 bytes qh @2, 16 bytes qs @6 (22 bytes)   */
/* ------------------------------------------------------------------ */

#if defined(__AVX2__)

// Unpack 32 5-bit fields: 4 bytes qh (high bit) + 16 bytes qs (low 4 bits)
// Returns 32 bytes in [0..31] range
static inline __m256i k32_bytes_from_q5_0(const uint8_t* qs, const uint8_t* qh) {
    // Load 16 nibbles (32 x 4bit)
    const __m128i tmp = _mm_loadu_si128((const __m128i*)qs);
    const __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    const __m256i low4 = _mm256_and_si256(bytes, _mm256_set1_epi8(0x0F));
    
    // qh has 32 bits, one per element (bit 4).  qh is only 2-byte aligned
    // (block offset 2 inside a 22-byte block), so a raw uint32_t load is a
    // misaligned access (UB, and SIGSEGV under -fsanitize=alignment).
    const uint32_t qh32 = k32_ld32(qh);
    const __m256i shuf_mask = _mm256_set_epi64x(
        0x0303030303030303, 0x0202020202020202,
        0x0101010101010101, 0x0000000000000000);
    __m256i qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh32), shuf_mask);
    /* low-bit-clear mask: per byte bit0 of each replicated source byte is kept,
     * all other bits are set.  Must be 0x7fbfdfeff7fbfdfe, exactly as
     * ggml-cpu/arch/x86/quants.c:bytes_from_bits_32 (a transposed copy here
     * silently corrupted the q5 high bits). */
    const __m256i bit_mask = _mm256_set1_epi64x(0x7FBFDFEFF7FBFDFE);
    qh_bytes = _mm256_or_si256(qh_bytes, bit_mask);
    const __m256i qh_bits = _mm256_cmpeq_epi8(qh_bytes, _mm256_set1_epi64x(-1));
    const __m256i high1 = _mm256_and_si256(_mm256_set1_epi8(0x10), qh_bits);
    
    return _mm256_add_epi8(low4, high1);
}

static float k32_q5_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    const __m256i off = _mm256_set1_epi8(16);  // offset to [-16, +15]
    
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 22;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const __m256 d = _mm256_set1_ps(dx * dy);
        
        __m256i x32 = k32_bytes_from_q5_0(xb + 6, xb + 2);
        x32 = _mm256_sub_epi8(x32, off);  // center: [0,31] -> [-16,+15]
        const __m256i y32 = _mm256_loadu_si256((const __m256i*)(yb + 2));
        
        const int sumi = k32_dot32_i8_i8(x32, y32);
        acc = _mm256_fmadd_ps(d, _mm256_setr_ps((float)sumi, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), acc);
    }
    return k32_hsum_float_8(acc);
}

#else

static float k32_q5_0_q8_0_avx2(int n, const void* vx, const void* vy);
static float k32_q5_0_q8_0_scalar(int n, const void* vx, const void* vy);

static float k32_q5_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_q5_0_q8_0_scalar(n, vx, vy);
}

#endif

static float k32_q5_0_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 22;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        int sumi = 0;
        const uint32_t qh = k32_ld32(xb + 2);
        for (int j = 0; j < 32; j++) {
            const uint8_t q4 = (xb[6 + j/2] >> (4 * (j & 1))) & 0x0F;
            const uint8_t q5 = q4 | (((qh >> j) & 1) << 4);
            sumi += ((int)q5 - 16) * (int)(int8_t)yb[2 + j];
        }
        sumf += dx * dy * (float)sumi;
    }
    return sumf;
}

float q5_0_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_q5_0_q8_0_avx2(n, vx, vy) : k32_q5_0_q8_0_scalar(n, vx, vy);
}

/* ------------------------------------------------------------------ */
/* q5_1 x q8_0 — 5-bit weight with min x Q8_0 activation             */
/* block_q5_1: f16 d @0, f16 m @2, 4 bytes qh @4, 16 bytes qs @8 (24 bytes) */
/* ------------------------------------------------------------------ */

#if defined(__AVX2__)

static float k32_q5_1_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    __m256 sumy_acc = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi8(1);
    
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 24;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float mx = k32_f16_to_f32((uint16_t)(xb[2] | ((uint32_t)xb[3] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const __m256 d = _mm256_set1_ps(dx * dy);
        const __m256 m = _mm256_set1_ps(mx * dy);
        
        __m256i x32 = k32_bytes_from_q5_0(xb + 8, xb + 4);  // reuse q5_0 unpack
        const __m256i y32 = _mm256_loadu_si256((const __m256i*)(yb + 2));
        
        const int sumi = k32_dot32_i8_i8(x32, y32);
        const int sumy = k32_dot32_i8_i8(y32, ones);
        
        acc = _mm256_fmadd_ps(d, _mm256_setr_ps((float)sumi, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), acc);
        sumy_acc = _mm256_fmadd_ps(m, _mm256_setr_ps((float)sumy, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), sumy_acc);
    }
    return k32_hsum_float_8(_mm256_add_ps(acc, sumy_acc));
}

#else

static float k32_q5_1_q8_0_avx2(int n, const void* vx, const void* vy);
static float k32_q5_1_q8_0_scalar(int n, const void* vx, const void* vy);

static float k32_q5_1_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_q5_1_q8_0_scalar(n, vx, vy);
}

#endif

static float k32_q5_1_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 24;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float mx = k32_f16_to_f32((uint16_t)(xb[2] | ((uint32_t)xb[3] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        int sumi = 0;
        int sumy = 0;
        const uint32_t qh = k32_ld32(xb + 4);
        for (int j = 0; j < 32; j++) {
            const uint8_t q4 = (xb[8 + j/2] >> (4 * (j & 1))) & 0x0F;
            const uint8_t q5 = q4 | (((qh >> j) & 1) << 4);
            sumi += (int)q5 * (int)(int8_t)yb[2 + j];
            sumy += (int)(int8_t)yb[2 + j];
        }
        sumf += dx * dy * (float)sumi + mx * dy * (float)sumy;
    }
    return sumf;
}

float q5_1_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_q5_1_q8_0_avx2(n, vx, vy) : k32_q5_1_q8_0_scalar(n, vx, vy);
}

/* ------------------------------------------------------------------ */
/* q1_0 x q8_0 — 1-bit weight x Q8_0 activation                      */
/* block_q1_0: f16 d @0, 4 bytes qs @2 (6 bytes for 32 elements)    */
/* Note: QK1_0 = 256 in llama.cpp, but we handle 32-element blocks */
/* ------------------------------------------------------------------ */

#if defined(__AVX2__)

// Spread 32 bits to 32 bytes {0x00, 0xFF}
static inline __m256i k32_bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(
        0x0303030303030303, 0x0202020202020202,
        0x0101010101010101, 0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(x32), shuf_mask);
    /* bit_mask must be 0x7fbfdfeff7fbfdfe (see ggml bytes_from_bits_32); the
     * transposed 0x7FBFDFF7FBFDFF7F dropped bit0 of byte 6/7 in every lane. */
    const __m256i bit_mask = _mm256_set1_epi64x(0x7FBFDFEFF7FBFDFE);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}

static float k32_q1_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    /* QK1_0 = 128: block_q1_0 = f16 d + uint8 qs[16] = 18 bytes, covering 128
     * elements = 4 x 32-element Q8_0 chunks.  The previous code treated it as
     * n/32 blocks of 6 bytes, so it only ever read the first 32 elements of
     * each row (and mis-strided past the first block).  Matches ggml
     * ggml_vec_dot_q1_0_q8_0 (arch/x86/quants.c). */
    const int nb = n / 128;
    __m256 acc = _mm256_setzero_ps();
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i zero = _mm256_setzero_si256();

    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 18;
        const uint8_t* yb = y + ib * 4 * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));

        __m256 acc_block = _mm256_setzero_ps();
        for (int k = 0; k < 4; k++) {
            const uint8_t* xq = xb + 2 + k * 4;
            const uint8_t* yq = yb + k * 34;
            const float dy = k32_f16_to_f32((uint16_t)(yq[0] | ((uint32_t)yq[1] << 8)));
            const __m256i x_bits = k32_bytes_from_bits_32(xq);
            /* x_bits is 0xFF (bit set -> +1) / 0x00 (bit clear -> -1); xor/sub
             * by the 0x00 mask is the ggml_q1_0 formulation (the old
             * _mm256_slli_epi16(x_bits, 1) shifted WORDS, not bytes). */
            const __m256i smask = _mm256_cmpeq_epi8(x_bits, zero);
            const __m256i y32 = _mm256_loadu_si256((const __m256i*)(yq + 2));
            const __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(y32, smask), smask);
            const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), sy), ones);
            acc_block = _mm256_fmadd_ps(_mm256_set1_ps(dy), _mm256_cvtepi32_ps(s32), acc_block);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dx), acc_block, acc);
    }
    return k32_hsum_float_8(acc);
}

#else

static float k32_q1_0_q8_0_avx2(int n, const void* vx, const void* vy);
static float k32_q1_0_q8_0_scalar(int n, const void* vx, const void* vy);

static float k32_q1_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_q1_0_q8_0_scalar(n, vx, vy);
}

#endif

static float k32_q1_0_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 6;
        const uint8_t* yb = y + ib * 34;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        int sumi = 0;
        const uint32_t qs = k32_ld32(xb + 2);
        for (int j = 0; j < 32; j++) {
            const int q1 = ((qs >> j) & 1) ? 1 : -1;
            sumi += q1 * (int)(int8_t)yb[2 + j];
        }
        sumf += dx * dy * (float)sumi;
    }
    return sumf;
}

float q1_0_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_q1_0_q8_0_avx2(n, vx, vy) : k32_q1_0_q8_0_scalar(n, vx, vy);
}

/* ------------------------------------------------------------------ */
/* q2_0 x q8_0 — 2-bit weight x Q8_0 activation                      */
/* block_q2_0: f16 d @0, 16 字节 qs @2（18 字节 / 64 元素）          */
/* QK2_0 = 64，一个权重块对应两个 Q8_0 激活块（68 字节）              */
/* ------------------------------------------------------------------ */

#if defined(__AVX2__)

// Unpack 32 2-bit values from 8 bytes.
// Element j (0..31) -> qs[j/4], code = (qs[j/4] >> ((j%4)*2)) & 3, exactly the
// indexing of ggml dequantize_row_q2_0 (values are 00=-1, 01=0, 10=+1, 11=+2).
// The previous version did cvtepu8_epi32 + slli_epi32(v,12)/slli_epi32(v,6),
// which pushes each byte's fields into the NEIGHBOURING 32-bit word: lanes
// 16..31 then read bytes 4..7 at the wrong field offset, so every second half
// of a block was garbage (q2_0 came out 8x off).
static inline __m256i k32_q2_0_unpack_32(const uint8_t* qs) {
    const __m128i src = _mm_loadl_epi64((const __m128i*)qs);   // 8 bytes
    const __m128i lo_reps = _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m128i hi_reps = _mm_setr_epi8(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m256i v = _mm256_set_m128i(_mm_shuffle_epi8(src, hi_reps), _mm_shuffle_epi8(src, lo_reps));
    // per-lane shift 0,2,4,6 repeated per group of 4 lanes
    const __m256i sel = _mm256_setr_epi8(
        0,2,4,6, 0,2,4,6, 0,2,4,6, 0,2,4,6,
        0,2,4,6, 0,2,4,6, 0,2,4,6, 0,2,4,6);
    const __m256i s2 = _mm256_srli_epi16(v, 2);
    const __m256i s4 = _mm256_srli_epi16(v, 4);
    const __m256i s6 = _mm256_srli_epi16(v, 6);
    __m256i r = _mm256_blendv_epi8(v,  s2, _mm256_cmpeq_epi8(sel, _mm256_set1_epi8(2)));
    r = _mm256_blendv_epi8(r, s4, _mm256_cmpeq_epi8(sel, _mm256_set1_epi8(4)));
    r = _mm256_blendv_epi8(r, s6, _mm256_cmpeq_epi8(sel, _mm256_set1_epi8(6)));
    return _mm256_and_si256(r, _mm256_set1_epi8(3));
}

static float k32_q2_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 64;  // QK2_0 = 64
    __m256 acc0 = _mm256_setzero_ps();
    
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 18;  // block_q2_0 = f16 d + 16 字节 qs
        const uint8_t* yb = y + ib * 68;  // 2 Q8_0 blocks (2*34=68)
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy0 = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const float dy1 = k32_f16_to_f32((uint16_t)(yb[34] | ((uint32_t)yb[35] << 8)));
        
        const __m256 d0 = _mm256_set1_ps(dx * dy0);
        const __m256 d1 = _mm256_set1_ps(dx * dy1);
        
        // First 32 elements
        const __m256i x32_0 = k32_q2_0_unpack_32(xb + 2);
        const __m256i y32_0 = _mm256_loadu_si256((const __m256i*)(yb + 2));
        // x in [0,3], convert to [-1, 2] by subtracting 1
        const __m256i x0_off = _mm256_sub_epi8(x32_0, _mm256_set1_epi8(1));
        const int sumi0 = k32_dot32_i8_i8(x0_off, y32_0);
        
        // Second 32 elements: element j -> qs[j/4], so elems 32..63 use qs[8..15]
        const __m256i x32_1 = k32_q2_0_unpack_32(xb + 2 + 8);
        const __m256i y32_1 = _mm256_loadu_si256((const __m256i*)(yb + 34 + 2));
        const __m256i x1_off = _mm256_sub_epi8(x32_1, _mm256_set1_epi8(1));
        const int sumi1 = k32_dot32_i8_i8(x1_off, y32_1);
        // Fold both halves into ONE scalar before the FMA.  Broadcasting each
        // half into its own __m256 acc and hsumming (acc0+acc1) counts every
        // scalar 8 times, i.e. 8x the true dot product (the old q2_0 bug).
        acc0 = _mm256_fmadd_ps(d0, _mm256_setr_ps((float)sumi0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), acc0);
        acc0 = _mm256_fmadd_ps(d1, _mm256_setr_ps((float)sumi1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), acc0);
    }
    // Only lane 0 of acc0 carries data (see above); use lane 0, not an 8-lane sum.
    return _mm256_cvtss_f32(acc0);
}

#else

static float k32_q2_0_q8_0_avx2(int n, const void* vx, const void* vy);
static float k32_q2_0_q8_0_scalar(int n, const void* vx, const void* vy);

static float k32_q2_0_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_q2_0_q8_0_scalar(n, vx, vy);
}

#endif

static float k32_q2_0_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 64;  // QK2_0 = 64
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 18;  // block_q2_0 = f16 d + 16 字节 qs
        const uint8_t* yb = y + ib * 68;
        const float dx = k32_f16_to_f32((uint16_t)(xb[0] | ((uint32_t)xb[1] << 8)));
        const float dy0 = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const float dy1 = k32_f16_to_f32((uint16_t)(yb[34] | ((uint32_t)yb[35] << 8)));

        int sumi0 = 0, sumi1 = 0;
        for (int j = 0; j < 32; j++) {
            const uint8_t b0 = xb[2 + j/4];
            const uint8_t b1 = xb[2 + 8 + j/4];
            const int q0 = ((b0 >> (2 * (j % 4))) & 3) - 1;
            const int q1 = ((b1 >> (2 * (j % 4))) & 3) - 1;
            sumi0 += q0 * (int)(int8_t)yb[2 + j];
            sumi1 += q1 * (int)(int8_t)yb[34 + 2 + j];
        }
        sumf += dx * dy0 * (float)sumi0 + dx * dy1 * (float)sumi1;
    }
    return sumf;
}

float q2_0_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_q2_0_q8_0_avx2(n, vx, vy) : k32_q2_0_q8_0_scalar(n, vx, vy);
}

/* ------------------------------------------------------------------ */
/* mxfp4 x q8_0 — MXFP4 weight x Q8_0 activation                     */
/* block_mxfp4: uint8 e (E8M0) @0, 16 bytes qs @1 (17 bytes)       */
/* ------------------------------------------------------------------ */

// E8M0 (biassed power-of-two exponent) -> f32.  Uses ggml's bit-construction
// form; the former `1 << ((e & 0x7F) - 127)` had a *negative* shift for every
// e < 127, which is undefined behaviour (UBSan misaligned/shift ABRT).
static inline float k32_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    uint32_t bits = (uint32_t)(e - 1) << 23;
    float r;
    memcpy(&r, &bits, sizeof(float));
    return r;
}

/* UE4M3 (nvfp4 per-group scale): 1 sign bit (always 0 here), 4 exp, 3 mantissa,
 * bias 7, plus the 0.5 factor ggml's kvalues_nvfp4/grid applies.  Matches
 * src/tests/simd_ref.zig:ue4m3ToHalf and ggml-impl.h:e4m3_to_fp32. */
static inline float k32_ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t exp = (uint32_t)(x >> 3) & 0x0Fu;
    const uint32_t man = (uint32_t)x & 0x7u;
    float raw;
    if (exp == 0) {
        raw = (float)man * (1.0f / 512.0f);              /* 2^-9 */
    } else {
        const uint32_t bits = ((exp - 7u) + 127u) << 23;
        float p;
        memcpy(&p, &bits, sizeof(float));
        raw = (1.0f + (float)man * 0.125f) * p;
    }
    return raw * 0.5f;
}

#if defined(__AVX2__)

static float k32_mxfp4_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i mone = _mm256_set1_epi16(1);
    
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 17;
        const uint8_t* yb = y + ib * 34;
        const float de = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const float scale = de * k32_e8m0_to_f32(xb[0]);
        const __m256 d = _mm256_set1_ps(scale);
        
        // Load 16 nibbles, expand to 32 bytes using lookup
        const __m128i q4bits = _mm_loadu_si128((const __m128i*)(xb + 1));
        const __m256i q4b_lo = _mm256_and_si256(_mm256_cvtepu8_epi16(q4bits), m4b);
        const __m256i q4b_hi = _mm256_and_si256(_mm256_srli_epi16(_mm256_cvtepu8_epi16(q4bits), 4), m4b);
        (void)q4b_lo; (void)q4b_hi; (void)m4b; (void)mone;

        // Integer accumulation, exactly like the scalar reference: kvalues are
        // integers, so no float->int truncation (the old code truncated each
        // product, losing accuracy vs. the reference).
        int sumi = 0;
        for (int j = 0; j < 16; j++) {
            const uint8_t b = xb[1 + j];
            sumi += (int)kvalues_fp4[b & 0x0F] * (int)(int8_t)yb[2 + j];
            sumi += (int)kvalues_fp4[b >> 4]   * (int)(int8_t)yb[2 + 16 + j];
        }
        acc = _mm256_fmadd_ps(d, _mm256_setr_ps((float)sumi, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f), acc);
    }
    return k32_hsum_float_8(acc);
}

#else

static float k32_mxfp4_q8_0_avx2(int n, const void* vx, const void* vy);
static float k32_mxfp4_q8_0_scalar(int n, const void* vx, const void* vy);

static float k32_mxfp4_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_mxfp4_q8_0_scalar(n, vx, vy);
}

#endif

static float k32_mxfp4_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 17;
        const uint8_t* yb = y + ib * 34;
        const float dy = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const float scale = dy * k32_e8m0_to_f32(xb[0]);
        int sumi = 0;
        for (int j = 0; j < 16; j++) {
            const uint8_t b = xb[1 + j];
            sumi += (int)kvalues_fp4[b & 0x0F] * (int)(int8_t)yb[2 + j];
            sumi += (int)kvalues_fp4[b >> 4]   * (int)(int8_t)yb[2 + 16 + j];
        }
        sumf += scale * (float)sumi;
    }
    return sumf;
}

float mxfp4_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_mxfp4_q8_0_avx2(n, vx, vy) : k32_mxfp4_q8_0_scalar(n, vx, vy);
}

/* ------------------------------------------------------------------ */
/* nvfp4 x q8_0 — NVFP4 weight x Q8_0 activation                     */
/* block_nvfp4: 4 bytes d (UE4M3 scales) @0, 32 bytes qs @4 (36 bytes) */
/* Note: QK_NVFP4 = 64, so each block has 64 elements                 */
/* ------------------------------------------------------------------ */

/* k32_nvfp4_values comes from iq_tables.zig, declared extern in iq_tables.h (the
 * f32 view of kvalues_fp4).  The old local copy was halved, which is why nvfp4
 * came out exactly 2x low; the upstream table is the integer E2M1 code domain
 * with the 0.5 folded into the ue4m3 group scale. */

#if defined(__AVX2__)

static float k32_nvfp4_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 64;  // QK_NVFP4 = 64
    __m256 acc = _mm256_setzero_ps();
    
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 36;
        const uint8_t* yb = y + ib * 68;  // 2 Q8_0 blocks
        
        const float s0 = k32_ue4m3_to_f32(xb[0]);
        const float s1 = k32_ue4m3_to_f32(xb[1]);
        const float s2 = k32_ue4m3_to_f32(xb[2]);
        const float s3 = k32_ue4m3_to_f32(xb[3]);
        
        const float dy0 = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const float dy1 = k32_f16_to_f32((uint16_t)(yb[34] | ((uint32_t)yb[35] << 8)));
        
        // Process 64 elements in 4 sub-blocks of 16
        float sumi = 0.0f;
        for (int sg = 0; sg < 4; sg++) {
            const float scale = ((float[]){s0, s1, s2, s3})[sg] * ((sg < 2) ? dy0 : dy1);
            /* ggml/simd_ref layout: byte j holds element j in its LOW nibble
             * and element 8+j in its HIGH nibble -- the two halves are NOT
             * interleaved.  The old j/2 + (j&1) walk paired low nibbles with
             * y[j] and high nibbles with y[j+1], i.e. a different (wrong)
             * element order. */
            const int yoff = (sg < 2) ? 0 : 34;
            const int ybase = yoff + 2 + (sg & 1) * 16;
            for (int j = 0; j < 8; j++) {
                const uint8_t b = xb[4 + sg * 8 + j];
                sumi += scale * k32_nvfp4_values[b & 0x0F] * (float)(int8_t)yb[ybase + j];
                sumi += scale * k32_nvfp4_values[b >> 4]   * (float)(int8_t)yb[ybase + 8 + j];
            }
        }
        acc = _mm256_add_ps(acc, _mm256_setr_ps(sumi, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f));
    }
    return k32_hsum_float_8(acc);
}

#else

static float k32_nvfp4_q8_0_avx2(int n, const void* vx, const void* vy);
static float k32_nvfp4_q8_0_scalar(int n, const void* vx, const void* vy);

static float k32_nvfp4_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_nvfp4_q8_0_scalar(n, vx, vy);
}

#endif

static float k32_nvfp4_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 64;  // QK_NVFP4 = 64
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 36;
        const uint8_t* yb = y + ib * 68;
        
        const float s0 = k32_ue4m3_to_f32(xb[0]);
        const float s1 = k32_ue4m3_to_f32(xb[1]);
        const float s2 = k32_ue4m3_to_f32(xb[2]);
        const float s3 = k32_ue4m3_to_f32(xb[3]);
        
        const float dy0 = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        const float dy1 = k32_f16_to_f32((uint16_t)(yb[34] | ((uint32_t)yb[35] << 8)));
        
        for (int sg = 0; sg < 4; sg++) {
            const float scale = ((float[]){s0, s1, s2, s3})[sg] * ((sg < 2) ? dy0 : dy1);
            for (int j = 0; j < 16; j++) {
                const uint8_t b = xb[4 + sg * 8 + j/2];
                const int idx = (j & 1) ? (b >> 4) : (b & 0x0F);
                const int yoff = (sg < 2) ? 0 : 34;
                const int yj = (sg & 1) * 16 + j;
                sumf += scale * k32_nvfp4_values[idx] * (float)(int8_t)yb[yoff + 2 + yj];
            }
        }
    }
    return sumf;
}

float nvfp4_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_nvfp4_q8_0_avx2(n, vx, vy) : k32_nvfp4_q8_0_scalar(n, vx, vy);
}

void quantize_q8_0(int n, const float* x, uint8_t* out) {
    const int nb = n / 32;
    for (int ib = 0; ib < nb; ib++) {
        const float* xb = x + ib * 32;
        uint8_t* yb = out + ib * 34;
        float amax = 0.0f;
        for (int k = 0; k < 32; k++) {
            const float a = xb[k] < 0.0f ? -xb[k] : xb[k];
            if (a > amax) amax = a;
        }
        const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inv = amax > 0.0f ? 1.0f / scale : 0.0f;
        const uint16_t sbits = k32_f32_to_f16bits(scale);
        yb[0] = (uint8_t)(sbits & 0xFF);
        yb[1] = (uint8_t)(sbits >> 8);
        for (int k = 0; k < 32; k++) {
            const float v = xb[k] * inv;
            int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            yb[2 + k] = (uint8_t)(int8_t)q;
        }
    }
}

/* ------------------------------------------------------------------ */
/* f16 / bf16 weights x Q8_0 activation                                */
/*                                                                     */
/* Same Q8_0 activation framing as the 4-bit kernels above: quantize    */
/* the activation ONCE to Q8_0, then per 32-element block:              */
/*     sum_k w[k] * d_a * q[k]  =  d_a * sum_k w[k]*q[k]                */
/* with w[k] widened exactly (f16 -> f32, bf16 -> f32 is a pure shift).  */
/* The accumulation order matches the scalar rowDot fallback             */
/* (quant.rowDotF16 / rowDotBF16): per 32-element float-accumulator      */
/* chunk, then added into the row sum. That keeps this kernel            */
/* bit-identical to the scalar path it replaces.                         */
/*                                                                     */
/* Public API:                                                          */
/*   float f16_q8_0(int n, const void* vx, const void* vy);              */
/*   float bf16_q8_0(int n, const void* vx, const void* vy);             */
/* ------------------------------------------------------------------ */

static inline float k32_f16_to_f32(uint16_t h);

/* bf16 -> f32 is exact: bf16 is the truncated high half of an f32, so the
 * conversion is a pure 16-bit left shift.  (Fills in a definition that the
 * in-flight bf16_q8_0 work referenced but never provided; without it the
 * whole kernels32.c translation unit fails to compile.) */
static inline float k32_bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    return *(const float *)&bits;
}

static float k32_f16_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx; /* f16, 2 B/elem */
    const uint8_t* y = (const uint8_t*)vy; /* Q8_0, 34 B / 32 elems */
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint16_t* xb = (const uint16_t*)(x + ib * 64);
        const uint8_t* yb = y + ib * 34;
        const float d = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        float acc = 0.0f;
        for (int k = 0; k < 32; k++) {
            acc += k32_f16_to_f32(xb[k]) * (float)(int)(int8_t)yb[2 + k];
        }
        sumf += d * acc;
    }
    return sumf;
}

static float k32_bf16_q8_0_scalar(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx; /* bf16: high 16 bits of f32 */
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint16_t* xb = (const uint16_t*)(x + ib * 64);
        const uint8_t* yb = y + ib * 34;
        const float d = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        float acc = 0.0f;
        for (int k = 0; k < 32; k++) {
            const float w = k32_bf16_to_f32(xb[k]);
            acc += w * (float)(int)(int8_t)yb[2 + k];
        }
        sumf += d * acc;
    }
    return sumf;
}

#if defined(__AVX2__)
/* f16/bf16 -> f32 conversions, and the 32-element dot against Q8_0.
 *
 * THE LANE-WIDTH TRAP (this is what garbled the whole BF16 model):
 * `vcvtph2ps ymm, xmm/m64` reads the LOW 64 BITS of its source -> 8 f32 from 8
 * halves.  `vpmovzxwd ymm, xmm/m64` also reads the LOW 64 BITS -> only 4 f32
 * from 4 bf16.  So one 128-bit register can feed 8 f16 (16 bytes) for f16, but
 * only 4 bf16 (8 bytes) for bf16 -- the two types need DIFFERENT group widths.
 * The first version of these kernels paired a weight group with an activation
 * slice using the *weight* stride, so the bf16 kernel multiplied elements 0..3
 * against activation elements 0..7, elements 4..7 against 8..15, and so on: 16
 * of every 32 products were paired with the wrong activation element.  The
 * synthetic row test caught it (relative error 0.77 on one block); the
 * whole-model symptom is fluent garbage output.
 *
 * Element i of a Q8_0 block is at byte `2 + i` (1 byte per element); element i
 * of an f16/bf16 block is at byte `2*i` (2 bytes per element).  Every group
 * below pairs a weight slice with an activation slice covering the SAME element
 * range, derived from that element index.  Group order is k = 0,4,8,...,28,
 * matching the scalar oracle's k = 0..31. */

/* 8 f16 halves (16 bytes) -> 8 f32, exactly (vcvtph2ps, F16C). */
static inline __m256 k32_f16x8_to_f32x8(__m128i v) {
    return _mm256_cvtph_ps(v);
}

/* 4 bf16 (8 bytes) -> 4 f32 by shifting each 16-bit lane into the f32 exponent
 * field.  Exact: bf16 is the truncated high half of an f32. */
static inline __m256 k32_bf16x4_to_f32x4(__m128i v) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}

/* 8 int8 (8 bytes) -> 8 f32. */
static inline __m256 k32_i8x8_to_f32x8(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
}

/* 4 int8 (4 bytes) -> 4 f32, in the 128-bit domain. */
static inline __m128 k32_i8x4_to_f32x4(__m128i v) {
    return _mm_cvtepi32_ps(_mm_cvtepi8_epi32(v));
}

static inline float k32_hsum_float_4(const __m128 x) {
    __m128 s = _mm_add_ps(x, _mm_movehl_ps(x, x));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* 32 f16 weights x 32 int8 activation: 4 groups of 8 elements. */
static float k32_f16_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 64;
        const uint8_t* yb = y + ib * 34;
        const float d = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < 32; k += 8) {
            const __m256 w = k32_f16x8_to_f32x8(_mm_loadu_si128((const __m128i*)(xb + 2 * k)));
            const __m256 q = k32_i8x8_to_f32x8(_mm_loadl_epi64((const __m128i*)(yb + 2 + k)));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(w, q));
        }
        sumf += d * k32_hsum_float_8(acc);
    }
    return sumf;
}

/* 32 bf16 weights x 32 int8 activation: 8 groups of 4 elements. */
static float k32_bf16_q8_0_avx2(int n, const void* vx, const void* vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        const uint8_t* xb = x + ib * 64;
        const uint8_t* yb = y + ib * 34;
        const float d = k32_f16_to_f32((uint16_t)(yb[0] | ((uint32_t)yb[1] << 8)));
        __m128 acc = _mm_setzero_ps();
        for (int k = 0; k < 32; k += 4) {
            const __m128 w = _mm256_castps256_ps128(k32_bf16x4_to_f32x4(_mm_loadl_epi64((const __m128i*)(xb + 2 * k))));
            const __m128 q = k32_i8x4_to_f32x4(_mm_loadl_epi64((const __m128i*)(yb + 2 + k)));
            acc = _mm_add_ps(acc, _mm_mul_ps(w, q));
        }
        sumf += d * k32_hsum_float_4(acc);
    }
    return sumf;
}

#else  /* no AVX2/F16C: use the exact scalar path */
static float k32_f16_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_f16_q8_0_scalar(n, vx, vy);
}
static float k32_bf16_q8_0_avx2(int n, const void* vx, const void* vy) {
    return k32_bf16_q8_0_scalar(n, vx, vy);
}
#endif

float f16_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_f16_q8_0_avx2(n, vx, vy)
                          : k32_f16_q8_0_scalar(n, vx, vy);
}

float bf16_q8_0(int n, const void* vx, const void* vy) {
    return cpu_has_avx2() ? k32_bf16_q8_0_avx2(n, vx, vy)
                          : k32_bf16_q8_0_scalar(n, vx, vy);
}
