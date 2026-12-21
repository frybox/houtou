// Full-attention decode for one token, in ONE launch: scores(q, K) -> softmax
// -> P.V -> sigmoid gate.  The KV cache lives on the device, so this is the
// slot that makes device-resident KV worthwhile -- the alternative is shipping
// (slot+1)*kv_dim floats across PCIe per layer per token.
//
// NUMERIC CONTRACT vs src/backends/cpu/elementwise.zig `attnDecodeKernel`
// ----------------------------------------------------------
// That function is the reference and this kernel follows its structure exactly:
//
//   for h in heads:                       (this kernel: blockIdx.x == h)
//     kvh = h / gqa
//     scores[t] = (sum_j q[h*hd+j] * kcache[t*kv_dim + kvh*hd + j]) * scale
//     softmax(scores[0..slot])            (in place, CPU `softmax`)
//     accv[j] = sum_t scores[t] * vcache[t*kv_dim + kvh*hd + j]
//     gout[h*hd+j] = accv[j]
//   gout[i] *= sigmoid(gate[i])           (ONE pass over all heads, after)
//
// The three things that decide the result:
//
//   1. The dot product over j.  CPU is a serial `for (qs, ks) |a,b| acc += a*b`,
//      i.e. strictly increasing j.  Here that is a block-wide sum over j; using
//      a shared-memory/warp tree would reassociate and change the last ULPs.
//      hd is 128 for every Qwen3.5 variant, so ONE warp per head with a
//      shuffle-free approach is not possible without reassociation.  Instead:
//      thread t handles time step t (t = slot index), and the j-sum inside it is
//      serial in increasing j -- exactly the CPU order, no tree anywhere.
//   2. The softmax.  `elementwise.softmax` is: max, then exp, then sum in index
//      order, then divide.  Reproduced per the same "thread per element, reduce
//      serially" pattern below.
//   3. The gate multiply, on every head's output, AFTER all heads are written
//      (the CPU does it in `mulSigmoidVec` on the whole gout slice).  Keeping
//      that as a separate kernel preserves it.
//
// BIT-EXACTNESS: not claimed, and not needed -- nothing here is carried
// across tokens (gout is re-derived each token from the current scores), so an
// ULP cannot accumulate.  Measurement (RTX 4090 D sm_89, harness
// /tmp/slot_harness.cu vs an independent C transcription of
// `elementwise.attnDecodeKernel`):
//
//   attn probs  n=6   (slot=5,  heads=4, gqa=2, hd=8)   max_abs=0        0 ULP
//   attn gout   n=32  (slot=5,  heads=4, gqa=2, hd=8)   max_abs=5.96e-08 2 ULP
//   attn probs  n=64  (slot=63, heads=8, gqa=4, hd=16)  max_abs=1.86e-09 1 ULP
//   attn gout   n=128 (slot=63, heads=8, gqa=4, hd=16)  max_abs=2.24e-08 3 ULP
//
// A SHARED-MEMORY TRAP worth remembering (this harness caught it): static
// `__shared__` scalars and the dynamic `extern __shared__` block share one
// region, statics first.  A separate `__shared__ float s_max` therefore
// aliases `s_scores[0]` and silently destroys row 0's score -- the
// probabilities came out near-uniform with no error reported.  The max/sum are
// carved out of the dynamic block below; keep them there.
//
// LAYOUT ASSUMPTION (checked host-side): kcache/vcache rows are CONTIGUOUS,
// `slot+1` rows of kv_dim, i.e. `Buf.span(0, (slot+1)*kv_dim)` of the layer's
// cache.  `d_att` is (slot+1) floats of scratch reused by each head.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>
#include <cstring>
#include "xd.h"  // XD_CTL_*: the per-step control block

// Upper bound for the dynamic shared-memory scratch (`scores`, 1 float per
// written row).  Qwen3.5 max_seq is well under this; a longer sequence would
// exceed the 48 KB default smem budget, so the launcher checks and refuses
// rather than silently truncating the attention window.
#define WK_ATTN_MAX_ROWS 8192

// Chunk-wide causal attention for PREFILL: one launch for a whole chunk instead
// of one launch per token.
//
// The decode kernel is `<<<heads, 128>>>` and handles exactly one token, so a
// 525-token prefill issues 16 layers x 525 = 8400 launches (`PROF-GPU` on 27B:
// 15.1 ms, 19 us each).  This merges them into 16 launches.
//
// THE PARALLELISM PROBLEM, measured twice
// ---------------------------------------
// The first version of this kernel was `<<<heads, 256>>>` with token r handled
// inside the block in a serial r-loop.  It was SLOWER than the per-token form:
//
//   attn_chunk  calls/tok=2   dev_us/tok=31455   avg_us/call=20970   (6.8%)
//   vs  attn_decode  8400 calls x 19 us = 15070 us
//
// i.e. 40 us per (head, row) instead of 19.  Reason: 24 blocks cannot fill 114
// SMs.  The per-token form had the same 24-block shape, but it got 525
// INDEPENDENT launches, so a launch's tail overlapped the next launch's head and
// the r-loop's six `__syncthreads()` per row were hidden.  Serialising the r-loop
// inside one launch put those barriers on the critical path with nothing to
// overlap them.
//
// So the rows must be PARALLEL, not serial: `<<<dim3(rows, heads), 128>>>`, one
// block per (token, head).  525 x 24 = 12600 blocks -- the GPU is saturated and
// each block does exactly the work the per-token launch did.  Total arithmetic
// is unchanged (both forms compute the full causal prefix per row, so both are
// O(n^2) in the chunk); only the launch/fill pattern changes.
//
// WHY THIS IS STILL SAFE WITHOUT A CACHE-FILL BARRIER between rows: the caller
// writes EVERY row's k/v to the cache before calling (see `forwardFullChunk`),
// and row r reads `[0, slot0+r]` -- a prefix of what is already there.  No block
// reads a row another block writes, so blocks are independent.
//
// NUMERIC CONTRACT: identical to the per-token kernel, term for term -- thread t
// owns history row t and its j-sum runs in increasing j (the CPU order), the
// softmax reduces in increasing t, V is reduced in increasing t.  Gated against
// the per-row launches in `/tmp/gate_attn_chunk.cu`: bit-identical.

// The largest `rows` that `wk_launch_attn_chunk` will accept at this `slot0`.
// `s_scores` must hold the longest prefix any row sees, i.e. slot0+rows floats,
// so this is bounded by the 48 KB dynamic shared budget.
#define WK_ATTN_CHUNK_SMEM_MAX (48 * 1024 / (int)sizeof(float))

// Extra bytes the chunk kernel needs in its dynamic block beyond the scores and
// the two scalars: the q8_0 copy of Q (`hd/4` int) plus two floats plus one
// per-32-element-block Q sum (`hd/32` int) for q4_0's offset correction.
// f32 and f16 request the plain size.
static inline size_t wk_attn_chunk_extra_smem(int hd, int kv_kind)
{
    if (kv_kind != 1 && kv_kind != 2) return 0;
    return (size_t)(hd / 4) * sizeof(int) + 2 * sizeof(float) + (size_t)(hd / 32) * sizeof(int);
}

// ---------------------------------------------------------------------------
// Quantized-KV dequant, on read.  When the cache is not f32 the K/V rows are
// the byte-packed layouts the CPU writes (`wk_kv_quant_*`, kv.c) and every
// kernel below decodes an element as it reads it.  `kv_kind` is -1 for f32
// (the original code path, unchanged) and 0/1/2 for f16/q8_0/q4_0, matching
// the `kind` the quantizer was launched with.
//
// `wk_kv_f16_to_f32` mirrors the CPU's `kv_f16_to_f32` (kv.c) bit for bit --
// the SAME manual subnormal/normal/inf decode, so a quantized element decoded
// here equals the CPU's dequant of the same byte.  `wk_kv_block_elem`
// decodes element `k` (0..31) of one 32-element block, expression-for-
// expression with `wk_kv_dequant_q8_0` / `wk_kv_dequant_q4_0` /
// `wk_kv_dequant_f16`.
__device__ __forceinline__ float wk_kv_f16_to_f32(unsigned short h)
{
    const unsigned sign = (unsigned)(h & 0x8000u) << 16;
    const unsigned exp = (unsigned)(h >> 10) & 0x1Fu;
    const unsigned mant = (unsigned)(h & 0x3FFu);
    unsigned out;
    if (exp == 0) {
        if (mant == 0) return 0.0f;
        unsigned m = mant;
        unsigned lz = 0;
        while (m < 0x200u) { m <<= 1; lz++; }
        out = sign | ((112u - lz) << 23) | ((m & 0x1FFu) << 14);
    } else if (exp == 31) {
        out = sign | 0x7F800000u | ((mant << 14) & 0x7FFFFFu);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return __uint_as_float(out);
}

// Byte stride of one 32-element KV block in `kind`.
__device__ __forceinline__ int wk_kv_stride(int kind)
{
    return (kind == 0) ? 64 : (kind == 1) ? 34 : 18;
}

// Scalar decode of element `k` (0..31) of one 32-element block.  This is the
// REFERENCE: expression-for-expression with `wk_kv_dequant_q8_0` /
// `wk_kv_dequant_q4_0` / `wk_kv_dequant_f16` in src/backends/cpu/x86/kv.c, which
// `kv_tests.zig` pins against the Zig oracle.  The kernels below keep using it
// wherever a single element is what they need; the block-level fast paths are
// separate and must produce the same bits.
__device__ __forceinline__ float wk_kv_block_elem(const unsigned char *block, int k, int kind)
{
    if (kind == 0) {
        const unsigned short h = (unsigned short)block[2 * k] |
                                 ((unsigned short)block[2 * k + 1] << 8);
        return wk_kv_f16_to_f32(h);
    }
    const unsigned short h = (unsigned short)block[0] |
                             ((unsigned short)block[1] << 8);
    const float d = wk_kv_f16_to_f32(h);
    if (kind == 1) {
        return __fmul_rn(d, (float)(signed char)block[2 + k]);
    }
    const unsigned char q = (k < 16) ? (block[2 + k] & 0x0Fu)
                                      : ((block[2 + (k - 16)] >> 4) & 0x0Fu);
    return __fmul_rn(d, (float)((int)q - 8));
}

// The scalar per-element decode above is the reference (it is what the CPU
// dequant computes, and `kv_tests.zig` pins the two together).  It is NOT the
// fast path: one bit-extract + branch + `__uint_as_float` per element cost
// 4.4x the f32 attention in prefill (measured 2026-11, q8_0, 1309 tokens:
// 1275 ms vs 289 ms), because the chunk kernel walks j serially in one thread
// and cannot amortise anything.
//
// Two block-level fast paths sit on top of it, both shaped after
// llama.cpp's CUDA flash attention (ggml/src/ggml-cuda/fattn-common.cuh):
//
//   * `wk_kv_dot32_q8` -- one 32-element block against a q8_0-quantized Q,
//     as an integer dot product: q8_0 K is int8 x int8, q4_0 K is nibble x
//     int8.  `dp4a` is 4 MACs per instruction, so the arithmetic that used to
//     be 32 float mul+add plus 32 decodes becomes 8 integer ops plus one
//     scale.  This is `vec_dot_fattn_vec_KQ_q[48]_0` (fattn-common.cuh:149,
//     :304).  The q4_0 `-8` offset needs the sum of the 32 Q quants, which is
//     the `Q_s` side channel the caller accumulates once per Q row.
//
//   * `wk_kv_dequant4` -- four CONSECUTIVE elements of one block, decoded
//     together.  The V side multiplies each block by a single probability, so
//     the cost there is per-element decode plus one float op, not a dot
//     product; this is llama.cpp's `dequantize_V_q4_0<T, 4>` (dequantize_V_*
//     in fattn-common.cuh, `ne == 2 || ne == 4`).  Loading 4 bytes at once and
//     turning them into four floats with one int->float4 conversion keeps the
//     value bit-identical to the scalar path.
//
// f16 is handled by `wk_kv_ld4` alone: `half2`->float2 IS the decode.

// 4 CONSECUTIVE elements starting at `elem` of the block at `blk` (elem%4==0).
// Writes to `out[0..4]`.  Exactly the arithmetic of `wk_kv_block_elem` on
// each of the four, including the f16 scale round-trip.
__device__ __forceinline__ void wk_kv_dequant4(const unsigned char *blk, int elem,
                                                int kind, float *out)
{
    if (kind == 0) {
        // 4 halves = 8 B at byte `2*elem` of the block.  Not assumed aligned
        // (the block stride is 64 B, so the base IS aligned, but `elem` +2
        // offsets it by 2 B); `memcpy` keeps the same codegen without the UB.
        unsigned short h4[4];
        memcpy(h4, blk + 2 * elem, sizeof(h4));
        const float2 a = __half22float2(*(const half2 *)&h4[0]);
        const float2 b = __half22float2(*(const half2 *)&h4[2]);
        out[0] = a.x;
        out[1] = a.y;
        out[2] = b.x;
        out[3] = b.y;
        return;
    }
    const half hs = __ushort_as_half((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    const float d = __half2float(hs);
    if (kind == 1) {
        // 4 int8 at a time: one 32-bit load, then four signed byte -> float.
        int v;
        memcpy(&v, blk + 2 + elem, sizeof(v));
        const char *c = (const char *)&v;
        out[0] = __fmul_rn(d, (float)c[0]);
        out[1] = __fmul_rn(d, (float)c[1]);
        out[2] = __fmul_rn(d, (float)c[2]);
        out[3] = __fmul_rn(d, (float)c[3]);
        return;
    }
    // q4_0: elements 0..15 are the low nibbles of bytes 2..17, 16..31 the high
    // ones.  Four consecutive elements therefore live in 4 bytes of the SAME
    // half; `elem/2` is the byte and the half selects low or high.
    const int half_sel = elem / 16;
    const int base = 2 + (elem % 16);
    unsigned v;
    memcpy(&v, blk + base, 4);
    v = (v >> (4 * half_sel)) & 0x0F0F0F0Fu;
    out[0] = __fmul_rn(d, (float)((int)(v & 0xFFu) - 8));
    out[1] = __fmul_rn(d, (float)((int)((v >> 8) & 0xFFu) - 8));
    out[2] = __fmul_rn(d, (float)((int)((v >> 16) & 0xFFu) - 8));
    out[3] = __fmul_rn(d, (float)((int)((v >> 24) & 0xFFu) - 8));
}

// `dp4a`: 4 signed int8 MACs in one instruction (`__dp4a` on sm_61+; every
// target this project builds for has it).
__device__ __forceinline__ int wk_dp4a(int a, int b, int c)
{
    return __dp4a(a, b, c);
}

// Integer dot product of one 32-element K block against 8 packed Q words
// (`q8_0`-quantized, 4 int8 each).  `qsum` is the sum of the 32 Q quants,
// needed only by q4_0's `-8` offset.  Returns the dot of the QUANTIZED values
// times K's block scale; the caller multiplies by Q's scale (a constant per Q
// row, so folding it outside the t loop is exact).
//
// Corresponds to vec_dot_fattn_vec_KQ_q4_0 / _q8_0 (f2...:149 / :304), with
// the same algebra:
//   q8_0: sum_i Kq[i]*Qq[i]
//   q4_0: sum_i (n[i]) * Qq[i]  where element = (n - 8) * d  ->  sum_i n*Q - 8*sum_i Q
__device__ __forceinline__ int wk_kv_dot32_q8(const unsigned char *blk, const int *q8, int qsum,
                                               int kind)
{
    int sumi = 0;
    if (kind == 1) {
        // The 32 quants start at byte 2 of the block, which is NOT 4-byte
        // aligned (block stride is 34 B), so the words are loaded with
        // `__builtin_memcpy` -- a plain `(const int *)` dereference here is what
        // produced "misaligned address" for every q8_0 run (2026-11).
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int u;
            memcpy(&u, blk + 2 + 4 * i, sizeof(u));
            sumi = wk_dp4a(u, q8[i], sumi);
        }
        return sumi;
    }
    // q4_0: the 16 packed bytes are 8 words.  Byte k holds element k in its low
    // nibble and element 16+k in its high nibble, so word i covers elements
    // 4i..4i+3 (low) and 16+4i..16+4i+3 (high) -- Q words i and 4+i, because
    // the q8_0 Q buffer is laid out as consecutive 4-element groups.
    // Byte 2 is likewise unaligned; same `memcpy` load.
    int sumi4 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int w;
        memcpy(&w, blk + 2 + 4 * i, sizeof(w));
        const int lo = w & 0x0F0F0F0F;
        const int hi = (w >> 4) & 0x0F0F0F0F;
        sumi4 = wk_dp4a(hi, q8[4 + i], wk_dp4a(lo, q8[i], sumi4));
    }
    return sumi4 - 8 * qsum;
}

// Quantize one head's Q into q8_0 words and accumulate each 32-element block's
// quant sum.  Inlined: it runs once per (row, head) by thread 0, and the call
// overhead of `noinline` cost the packed formats 18% (2026-11).
__device__ __forceinline__ void wk_kv_prep_q(const float *__restrict__ qs, int hd,
                                              int *__restrict__ s_q8, int *__restrict__ s_qblk,
                                              float *__restrict__ s_qpar)
{
    float amax = 0.0f;
    for (int j = 0; j < hd; ++j) amax = fmaxf(amax, fabsf(qs[j]));
    const float d = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = amax > 0.0f ? 1.0f / d : 0.0f;
    for (int w = 0; w < hd / 4; ++w) s_q8[w] = 0;
    for (int j = 0; j < hd; ++j) {
        const float v = qs[j] * inv;
        int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
        q = q > 127 ? 127 : (q < -128 ? -128 : q);
        s_q8[j >> 2] |= (q & 0xFF) << ((j & 3) * 8);
    }
    // q4_0's offset correction subtracts 8 * (sum of the 32 Q quants IN THAT
    // BLOCK), so the sum is kept PER BLOCK.  A whole-row sum is wrong: measured
    // 2026-11, it put every q4_0 K dot off by 8*(row_sum - block_sum) and the
    // model diverged on the first token while q8_0 (no correction) stayed exact.
    for (int b = 0; b < hd / 32; ++b) {
        int s = 0;
        for (int w = 0; w < 8; ++w) {
            const signed char *c = (const signed char *)&s_q8[b * 8 + w];
            s += c[0] + c[1] + c[2] + c[3];
        }
        s_qblk[b] = s;
    }
    s_qpar[0] = d;
}

// One block per (row, head).  `d_q`/`d_gate`/`d_gout` are indexed by
// (token, head): row r at `r * heads * hd + h * hd`, matching the chunk buffers
// `qK`/`gateK`/`goutK` that engine.zig fills.
template <int KIND>
__global__ void wk_attn_chunk_kernel(
    const float *__restrict__ d_q,
    const float *__restrict__ d_gate,
    const float *__restrict__ d_kcache,
    const float *__restrict__ d_vcache,
    float *__restrict__ d_gout,
    int slot0, const int *__restrict__ d_slot0,
    int heads, int gqa, int hd, int kv_dim, float scale)
{
    // `d_slot0` != null 时从设备读起始行，供 CUDA graph 重放使用（捕获时那个
    // 标量会被固化）。它现在指向**每步控制块**（xd.h），因此重放时读到的永远
    // 是本步的值；指针与形状不变，graph 节点无需重定向。
    if (d_slot0 != nullptr) slot0 = d_slot0[XD_CTL_KV_SLOT];
    const int r = blockIdx.x;               // token within the chunk
    const int h = blockIdx.y;               // head
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    if (h >= heads) return;

    const int kvh = h / gqa;
    const int n = slot0 + r + 1;            // causal prefix, inclusive
    const int row_len = heads * hd;
    const float *__restrict__ qs = d_q + (size_t)r * row_len + (size_t)h * hd;

    // Quantized-cache geometry: row `row_b` bytes, 32-elem block `stride` bytes.
    // `KIND` is a compile-time parameter, so every `if (kv_kind ...)` below is
    // pruned per instantiation.
    constexpr int kv_kind = KIND;
    const unsigned char *kcache_b = (const unsigned char *)d_kcache;
    const unsigned char *vcache_b = (const unsigned char *)d_vcache;
    const size_t stride = wk_kv_stride(kv_kind);
    const size_t row_b = (size_t)(kv_dim / 32) * stride;

    extern __shared__ float s_scores[];
    float *const s_max = &s_scores[n];
    float *const s_sum = &s_scores[n + 1];

    // Q in the K cache's integer domain, computed ONCE per (row, head) and
    // reused by all n scores -- this is llama.cpp's `quantize_q8_1_to_shared`
    // (fattn-vec.cuh:180) hoisted out of the t loop.
    //
    // Only the block formats need it: f16 multiplies `half2` directly and f32
    // needs nothing.  The words live in the SAME dynamic block as the scores
    // (static and dynamic `__shared__` share one region -- see the aliasing
    // note at the top of this file), placed after the two scalars.
    constexpr bool int_dot = KIND == 1 || KIND == 2;
    int *const s_q8 = (int *)(s_sum + 1);
    float *const s_qpar = (float *)(s_q8 + hd / 4);
    int *const s_qblk = (int *)(s_qpar + 2);
    // f32 runs none of this and must not pay for it: measured 2026-11, an
    // unconditional barrier here cost f32 prefill 9% (1.49 -> 1.63 s on
    // 1309 tokens) for code it never runs.
    // ALL 128 threads run this, so the quantization itself is confined to
    // thread 0: `amax` would otherwise be a per-thread partial (every thread
    // needs the block-wide maximum) and the `s_q8[w] |= ...` read-modify-write
    // would race.  Measured 2026-11: with the racy version q8_0 matched the
    // reference but q4_0 diverged -- its `-8 * sum(Q)` correction amplifies the
    // half-written words.
    if (int_dot) {
        if (gridDim.x < 32) {
            if (tid == 0) wk_kv_prep_q(qs, hd, s_q8, s_qblk, s_qpar);
        } else {
            if (tid < 32) {
                float peak = 0;
                for (int j = tid; j < hd; j += 32) peak = fmaxf(peak, fabsf(qs[j]));
                for (int step = 16; step; step /= 2)
                    peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, step));
                if (tid == 0) {
                    s_qpar[0] = peak > 0 ? peak / 127.0f : 1.0f;
                    s_qpar[1] = peak > 0 ? 1.0f / s_qpar[0] : 0.0f;
                }
            }
            __syncthreads();
            for (int w = tid; w < hd / 4; w += nt) {
                unsigned packed = 0;
                for (int j = 0; j < 4; ++j) {
                    float x = qs[w * 4 + j] * s_qpar[1];
                    int v = min(127, max(-128, int(x + (x >= 0 ? 0.5f : -0.5f))));
                    packed |= (unsigned(v) & 255u) << (8 * j);
                }
                s_q8[w] = packed;
            }
            __syncthreads();
            for (int b = tid; b < hd / 32; b += nt) {
                int sum = 0;
                for (int w = 0; w < 8; ++w) sum = __dp4a(s_q8[b * 8 + w], 0x01010101, sum);
                s_qblk[b] = sum;
            }
        }
        __syncthreads();
    }

    // 长提示有足够多的独立点积。相邻线程合并读取同一个键向量，减少显存事务。
    if (gridDim.x >= 32 && hd % 8 == 0) {
        constexpr int lanes = 8;
        const int lane = tid % lanes;
        const unsigned mask = 0xffu << ((tid % 32) & ~7);
        for (int t = tid / lanes; t < n; t += nt / lanes) {
            const size_t base = (size_t)t * kv_dim + kvh * hd;
            float acc = 0;
            if constexpr (int_dot) {
                for (int b = lane; b < hd / 32; b += lanes) {
                    const unsigned char *blk = kcache_b + (base / 32 + b) * stride;
                    const float d = wk_kv_f16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
                    const int dot = wk_kv_dot32_q8(blk, s_q8 + b * 8, s_qblk[b], KIND);
                    acc = __fadd_rn(acc, __fmul_rn(d * s_qpar[0], float(dot)));
                }
            } else {
                for (int j = lane; j < hd; j += lanes) {
                    const float key = KIND < 0 ? d_kcache[base + j]
                        : __half2float(((const half *)d_kcache)[base + j]);
                    acc = __fadd_rn(acc, __fmul_rn(qs[j], key));
                }
            }
#pragma unroll
            for (int shift = 1; shift < lanes; shift *= 2)
                acc = __fadd_rn(acc, __shfl_down_sync(mask, acc, shift, lanes));
            if (lane == 0) s_scores[t] = acc * scale;
        }
    } else
    for (int t = tid; t < n; t += nt) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ ks = d_kcache + (size_t)t * kv_dim + (size_t)kvh * hd;
            for (int j = 0; j < hd; ++j) acc = __fadd_rn(acc, __fmul_rn(qs[j], ks[j]));
        } else {
            // `kvh * hd` is a multiple of 32 (hd is), so block `b` of this head
            // starts at block `bbase + b` of the row.
            const unsigned char *krow = kcache_b + (size_t)t * row_b +
                                        (size_t)(kvh * hd / 32) * stride;
            if (int_dot) {
                const float qd = s_qpar[0];
                for (int b = 0; b < hd / 32; ++b) {
                    const unsigned char *blk = krow + (size_t)b * stride;
                    // K's block scale, decoded exactly as the scalar path does.
                    const float d = wk_kv_f16_to_f32((unsigned short)blk[0] |
                                                      ((unsigned short)blk[1] << 8));
                    const int isum = wk_kv_dot32_q8(blk, s_q8 + b * 8, s_qblk[b], kv_kind);
                    acc = __fadd_rn(acc, __fmul_rn(d * qd, (float)isum));
                }
            } else {
                // f16 cache: the bytes ARE the values, so an 8-half read feeds
                // 8 MACs with no scale to apply.
                //
                // EIGHT accumulators: the dot is a LATENCY chain, not a
                // throughput problem.  With 4 chains (and 64 steps each) f16
                // measured 0.046 s against f32's 0.023 s for the same 517-token
                // prefill, even though f16 issues fewer instructions -- every
                // step waited on the previous `__fadd_rn`.
                float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                // Walk the row with a POINTER, and read through `half2*`: with
                // `__builtin_memcpy` from a `const unsigned char *` ptxas could
                // not prove the 8-byte alignment and emitted 32 separate
                // `LDG.E.U8` per block (measured in SASS).  A block is 64 B of
                // contiguous halves starting at a `stride`-aligned address, so
                // every 2-half piece here is 4-byte aligned.
                const half2 *kp = (const half2 *)krow;
                for (int j = 0; j < hd; j += 8) {
                    const int off = (j & 31) >> 1; // half2 index inside the block
                    const half2 *h2 = kp + off;
                    const float2 f0 = __half22float2(h2[0]);
                    const float2 f1 = __half22float2(h2[1]);
                    const float2 f2 = __half22float2(h2[2]);
                    const float2 f3 = __half22float2(h2[3]);
                    if (off == 12) kp += (stride >> 2); // 32 halves = 16 half2
                    a[0] = __fadd_rn(a[0], __fmul_rn(qs[j + 0], f0.x));
                    a[1] = __fadd_rn(a[1], __fmul_rn(qs[j + 1], f0.y));
                    a[2] = __fadd_rn(a[2], __fmul_rn(qs[j + 2], f1.x));
                    a[3] = __fadd_rn(a[3], __fmul_rn(qs[j + 3], f1.y));
                    a[4] = __fadd_rn(a[4], __fmul_rn(qs[j + 4], f2.x));
                    a[5] = __fadd_rn(a[5], __fmul_rn(qs[j + 5], f2.y));
                    a[6] = __fadd_rn(a[6], __fmul_rn(qs[j + 6], f3.x));
                    a[7] = __fadd_rn(a[7], __fmul_rn(qs[j + 7], f3.y));
                }
                acc = __fadd_rn(
                    __fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])),
                    __fadd_rn(__fadd_rn(a[4], a[5]), __fadd_rn(a[6], a[7])));
            }
        }
        s_scores[t] = __fmul_rn(acc, scale);
    }
    __syncthreads();

    if (tid == 0) {
        float m = -CUDART_INF_F;
        for (int t = 0; t < n; ++t) m = fmaxf(m, s_scores[t]);
        *s_max = m;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = expf(s_scores[t] - *s_max);
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int t = 0; t < n; ++t) s += s_scores[t];
        *s_sum = s;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = s_scores[t] / *s_sum;
    __syncthreads();

    float *__restrict__ gout = d_gout + (size_t)r * row_len + (size_t)h * hd;
    const float *__restrict__ gt = d_gate + (size_t)r * row_len + (size_t)h * hd;
    // f32 keeps its own loop, untouched by the quantized variants.  Sharing one
    // loop body measurably slowed it (2026-11: 1309-token prefill 1.49 -> 1.63 s
    // with the packed cases folded in), and it gains nothing from them.
    if (kv_kind < 0) {
        for (int j = tid; j < hd; j += nt) {
            float acc = 0.0f;
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const float vv = d_vcache[(size_t)t * kv_dim + (size_t)kvh * hd + j];
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
            const float g = gt[j];
            gout[j] = acc * (1.0f / (1.0f + expf(-g)));
        }
    } else {
        // Four CONSECUTIVE j per thread, so one `wk_kv_dequant4` feeds four
        // accumulators instead of being decoded and then 3/4 discarded.  That
        // is llama.cpp's V layout (`dequantize_V<T, 4>`, fattn-common.cuh).
        //
        // ORDER: each of the four lanes keeps its own `t`-increasing sum, so
        // every output element sees exactly the CPU's accumulation order --
        // grouping by j changes which thread owns an element, never the order
        // of its adds.
        //
        // MEASURED: the first version kept one element per thread and decoded
        // the group anyway; f16 prefill attention then cost 0.056 s against
        // f32's 0.028 s on a 517-token prompt, i.e. the cache that halves the
        // bytes ran at half speed.
        const int j0 = kvh * hd + tid * 4;
        const int jstep = nt * 4;
        const int jend = kvh * hd + hd;
        for (int base = j0; base < jend; base += jstep) {
            // Recompute from `base` every step: `jstep` is a multiple of 32 in
            // every configuration used (nt=128 -> 512), but deriving the byte
            // offsets from the absolute index keeps this right even if it is
            // not.
            const int b = base / 32;
            const int go = (base % 32) & ~3;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const unsigned char *vrow = vcache_b + (size_t)t * row_b;
                float v4[4];
                wk_kv_dequant4(vrow + (size_t)b * stride, go, kv_kind, v4);
                a0 = __fadd_rn(a0, __fmul_rn(w, v4[0]));
                a1 = __fadd_rn(a1, __fmul_rn(w, v4[1]));
                a2 = __fadd_rn(a2, __fmul_rn(w, v4[2]));
                a3 = __fadd_rn(a3, __fmul_rn(w, v4[3]));
            }
            const int jj = base - kvh * hd;
            gout[jj] = a0 * (1.0f / (1.0f + expf(-gt[jj])));
            gout[jj + 1] = a1 * (1.0f / (1.0f + expf(-gt[jj + 1])));
            gout[jj + 2] = a2 * (1.0f / (1.0f + expf(-gt[jj + 2])));
            gout[jj + 3] = a3 * (1.0f / (1.0f + expf(-gt[jj + 3])));
        }
    }
}

// f16 KV 的 prefill GQA 融合块：一个 block 处理同一 query row 的一个 kv head
// 下的全部 GQA 个 query 头。K/V 每个键只读一次并喂给所有 query 头（旧 kernel
// 每个 query 头一个 block，KV 读放大 gqa 倍）；q 的 8 个元素常驻寄存器，
// PV 阶段 128 线程各负责 2 个输出列，只用一次 half2 读 V。
template <int GQA>
__global__ void wk_attn_chunk_gqa_f16_kernel(
    const float *__restrict__ d_q,
    const float *__restrict__ d_gate,
    const float *__restrict__ d_kcache,
    const float *__restrict__ d_vcache,
    float *__restrict__ d_gout,
    int slot0, const int *__restrict__ d_slot0,
    int heads, int gqa_chk, int hd, int kv_dim, float scale)
{
    (void)gqa_chk;
    if (d_slot0 != nullptr) slot0 = d_slot0[XD_CTL_KV_SLOT];
    const int r = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n = slot0 + r + 1;
    const int nmax = slot0 + gridDim.x;
    const int row_len = heads * 256;
    const int qbase = kvh * GQA * 256;
    const float *qs = d_q + (size_t)r * row_len + qbase;

    extern __shared__ float s_scores[];
    float *s_warp = s_scores + (size_t)GQA * nmax;

    // 每 lane 固定 8 个连续列（hd=256 / 32 lanes），q 常驻寄存器。
    float qreg[GQA][8];
#pragma unroll
    for (int qh = 0; qh < GQA; ++qh) {
        const float *qp = qs + qh * 256 + lane * 8;
        const float4 a = *(const float4 *)(qp);
        const float4 b = *(const float4 *)(qp + 4);
        qreg[qh][0] = a.x; qreg[qh][1] = a.y; qreg[qh][2] = a.z; qreg[qh][3] = a.w;
        qreg[qh][4] = b.x; qreg[qh][5] = b.y; qreg[qh][6] = b.z; qreg[qh][7] = b.w;
    }

    // Score: 每个 warp 依次处理 t = warp, warp+4, ...
    const half *kbase = (const half *)d_kcache;
    for (int t = warp; t < n; t += 4) {
        const half2 *kp = (const half2 *)(kbase + (size_t)t * kv_dim + kvh * 256) + lane * 4;
        const float2 h0 = __half22float2(kp[0]);
        const float2 h1 = __half22float2(kp[1]);
        const float2 h2 = __half22float2(kp[2]);
        const float2 h3 = __half22float2(kp[3]);
        const float kv[8] = {h0.x, h0.y, h1.x, h1.y, h2.x, h2.y, h3.x, h3.y};
#pragma unroll
        for (int qh = 0; qh < GQA; ++qh) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = __fadd_rn(acc, __fmul_rn(qreg[qh][j], kv[j]));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
            if (lane == 0) s_scores[(size_t)qh * nmax + t] = __fmul_rn(acc, scale);
        }
    }
    __syncthreads();

    // Softmax：max / sum 改为全 block 并行归约（warp shuffle + 4 个 warp 部分和）。
    // 旧版 tid0 串行扫 n 个元素，n≈517 时 6 个头共约 12k 条 warp 指令，
    // 占整个 kernel 指令数的三分之一以上。
#pragma unroll
    for (int qh = 0; qh < GQA; ++qh) {
        float *sc = s_scores + (size_t)qh * nmax;
        float m = -CUDART_INF_F;
        for (int t = tid; t < n; t += nt) m = fmaxf(m, sc[t]);
        for (int off = 16; off > 0; off >>= 1)
            m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (lane == 0) s_warp[warp] = m;
        __syncthreads();
        m = fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3]));
        float sm = 0.0f;
        for (int t = tid; t < n; t += nt) {
            sc[t] = expf(sc[t] - m);
            sm = __fadd_rn(sm, sc[t]);
        }
        for (int off = 16; off > 0; off >>= 1)
            sm = __fadd_rn(sm, __shfl_down_sync(0xffffffffu, sm, off));
        __syncthreads();
        if (lane == 0) s_warp[warp] = sm;
        __syncthreads();
        sm = __fadd_rn(__fadd_rn(s_warp[0], s_warp[1]), __fadd_rn(s_warp[2], s_warp[3]));
        for (int t = tid; t < n; t += nt) sc[t] = sc[t] / sm;
        __syncthreads();
    }

    // PV + gate：每线程负责 2 个连续输出列；每个键的 V 只 load 一次供 GQA 头复用。
    const int j0 = tid * 2;
    float a0[GQA], a1[GQA];
#pragma unroll
    for (int qh = 0; qh < GQA; ++qh) { a0[qh] = 0.0f; a1[qh] = 0.0f; }
    const half *vbase = (const half *)d_vcache;
    for (int t = 0; t < n; ++t) {
        const half2 *vp = (const half2 *)(vbase + (size_t)t * kv_dim + kvh * 256) + tid;
        const float2 vv = __half22float2(*vp);
#pragma unroll
        for (int qh = 0; qh < GQA; ++qh) {
            const float w = s_scores[(size_t)qh * nmax + t];
            a0[qh] = __fadd_rn(a0[qh], __fmul_rn(w, vv.x));
            a1[qh] = __fadd_rn(a1[qh], __fmul_rn(w, vv.y));
        }
    }
    const float *gbase = d_gate + (size_t)r * row_len + qbase + j0;
    float *obase = d_gout + (size_t)r * row_len + qbase + j0;
#pragma unroll
    for (int qh = 0; qh < GQA; ++qh) {
        const float g0 = gbase[qh * 256 + 0];
        const float g1 = gbase[qh * 256 + 1];
        obase[qh * 256 + 0] = a0[qh] * (1.0f / (1.0f + expf(-g0)));
        obase[qh * 256 + 1] = a1[qh] * (1.0f / (1.0f + expf(-g1)));
    }
}

extern "C" int wk_launch_attn_chunk(const float *d_q, const float *d_gate,
                                     const float *d_kcache, const float *d_vcache,
                                     float *d_gout, int slot0, int rows, int heads,
                                     int gqa, int hd, int kv_dim, float scale,
                                     int kv_kind, void *stream)
{
    if (rows <= 0 || heads <= 0 || hd <= 0) return (int)cudaSuccess;
    if (slot0 < 0 || slot0 + rows > WK_ATTN_MAX_ROWS) return cudaErrorInvalidValue;
    if (slot0 + rows > WK_ATTN_CHUNK_SMEM_MAX) return cudaErrorInvalidValue;
    // Scores + the two scalars + (block formats) the q8_0 copy of Q.  Reserved
    // unconditionally would overstate the f32/f16 requirement, so it follows
    // `kv_kind`.
    const size_t smem = (size_t)(slot0 + rows + 2) * sizeof(float) +
                        wk_attn_chunk_extra_smem(hd, kv_kind);
    // f16 + hd=256 的 GQA 融合路径：一个 block 处理同 kv head 的全部 query 头。
    // 共享内存预算沿用 48 KiB；超出时退回按 query 头的旧 kernel。
    if (kv_kind == 0 && hd == 256 && gqa > 1 && heads % gqa == 0) {
        const size_t gqa_smem = (size_t)gqa * (size_t)(slot0 + rows) * sizeof(float) + 4 * sizeof(float);
        if (gqa_smem <= 48u * 1024u) {
            const dim3 ggrid((unsigned)rows, (unsigned)(heads / gqa));
            const float *dk = d_kcache, *dv = d_vcache;
            int rc = cudaErrorInvalidValue;
            switch (gqa) {
                case 2: wk_attn_chunk_gqa_f16_kernel<2><<<ggrid, 128, gqa_smem, (cudaStream_t)stream>>>(d_q, d_gate, dk, dv, d_gout, slot0, nullptr, heads, gqa, hd, kv_dim, scale); rc = (int)cudaGetLastError(); break;
                case 4: wk_attn_chunk_gqa_f16_kernel<4><<<ggrid, 128, gqa_smem, (cudaStream_t)stream>>>(d_q, d_gate, dk, dv, d_gout, slot0, nullptr, heads, gqa, hd, kv_dim, scale); rc = (int)cudaGetLastError(); break;
                case 6: wk_attn_chunk_gqa_f16_kernel<6><<<ggrid, 128, gqa_smem, (cudaStream_t)stream>>>(d_q, d_gate, dk, dv, d_gout, slot0, nullptr, heads, gqa, hd, kv_dim, scale); rc = (int)cudaGetLastError(); break;
                case 8: wk_attn_chunk_gqa_f16_kernel<8><<<ggrid, 128, gqa_smem, (cudaStream_t)stream>>>(d_q, d_gate, dk, dv, d_gout, slot0, nullptr, heads, gqa, hd, kv_dim, scale); rc = (int)cudaGetLastError(); break;
                default: break;
            }
            if (rc == (int)cudaSuccess) return rc;
        }
    }
    // One instantiation per KV family.  Templating on the kind is what keeps the
    // f32 and f16 paths free of the quantized formats' shared-memory prep: with
    // a run-time `kv_kind` the dead `int_dot` block still changed how the f32
    // score loop loaded `qs` and cost it 54% of its attention time (measured
    // 2026-11), while forcing the prep out of line cost the packed formats 18%.
    dim3 grid((unsigned)rows, (unsigned)heads);
    switch (kv_kind) {
        case 0:
            wk_attn_chunk_kernel<0><<<grid, 128, smem, (cudaStream_t)stream>>>(
                d_q, d_gate, d_kcache, d_vcache, d_gout, slot0, nullptr, heads, gqa, hd, kv_dim, scale);
            break;
        case 1:
            wk_attn_chunk_kernel<1><<<grid, 128, smem, (cudaStream_t)stream>>>(
                d_q, d_gate, d_kcache, d_vcache, d_gout, slot0, nullptr, heads, gqa, hd, kv_dim, scale);
            break;
        case 2:
            wk_attn_chunk_kernel<2><<<grid, 128, smem, (cudaStream_t)stream>>>(
                d_q, d_gate, d_kcache, d_vcache, d_gout, slot0, nullptr, heads, gqa, hd, kv_dim, scale);
            break;
        default:
            wk_attn_chunk_kernel<-1><<<grid, 128, smem, (cudaStream_t)stream>>>(
                d_q, d_gate, d_kcache, d_vcache, d_gout, slot0, nullptr, heads, gqa, hd, kv_dim, scale);
            break;
    }
    return (int)cudaGetLastError();
}

// CUDA-graph 变体：起始行从设备读、dynamic shared 固定为最大值。
//
// 捕获时 `slot0` 会被固化，`smem` 也会固化。重放时两者都必须保持不变，否则
// 每个 token 都要重新捕获（等于没捕获）。把 slot 放进设备内存 + 固定 smem
// 交给 `cudaFuncSetAttribute` 之后，graph 节点就彻底静态了 —— 与
// `wk_launch_attn_decode_dyn` 同一个思路。
extern "C" int wk_launch_attn_chunk_dyn(const float *d_q, const float *d_gate,
                                         const float *d_kcache, const float *d_vcache,
                                         float *d_gout, const int *d_slot0, int rows,
                                         int heads, int gqa, int hd, int kv_dim,
                                         float scale, int kv_kind, void *stream)
{
    if (rows <= 0 || heads <= 0 || hd <= 0) return (int)cudaSuccess;
    // 固定最大值：`slot0 + rows` 最多到 `WK_ATTN_CHUNK_SMEM_MAX`。
    const size_t smem = (size_t)(WK_ATTN_MAX_ROWS + 2) * sizeof(float) +
                        wk_attn_chunk_extra_smem(hd, kv_kind);
    dim3 grid((unsigned)rows, (unsigned)heads);
    #define WK_CHUNK_DYN_LAUNCH(K) \
        wk_attn_chunk_kernel<K><<<grid, 128, smem, (cudaStream_t)stream>>>( \
            d_q, d_gate, d_kcache, d_vcache, d_gout, 0, d_slot0, heads, gqa, hd, kv_dim, scale)
    switch (kv_kind) {
        case 0:  WK_CHUNK_DYN_LAUNCH(0); break;
        case 1:  WK_CHUNK_DYN_LAUNCH(1); break;
        case 2:  WK_CHUNK_DYN_LAUNCH(2); break;
        default: WK_CHUNK_DYN_LAUNCH(-1); break;
    }
    #undef WK_CHUNK_DYN_LAUNCH
    return (int)cudaGetLastError();
}

/// 上面那个 launcher 需要的 dynamic shared 字节数，用于
/// `cudaFuncSetAttribute`。与 `wk_attn_chunk_extra_smem` 同源。
extern "C" unsigned long long wk_attn_chunk_dyn_smem(int hd, int kv_kind)
{
    return (unsigned long long)((size_t)(WK_ATTN_MAX_ROWS + 2) * sizeof(float) +
                                wk_attn_chunk_extra_smem(hd, kv_kind));
}

extern "C" int wk_attn_chunk_max_rows(int slot0, int hd, int kv_kind){
    if (slot0 < 0 || slot0 >= WK_ATTN_CHUNK_SMEM_MAX) return 0;
    if (hd <= 0) return 0;
    // Room left for scores once the fixed part (2 scalars + the q8_0 copy of Q
    // for the block formats) is paid.  The caller passes the same `hd`/
    // `kv_kind` it will hand to the launcher, so the two agree.
    const size_t fixed = 2 * sizeof(float) + wk_attn_chunk_extra_smem(hd, kv_kind);
    const size_t budget = (size_t)48 * 1024;
    if (fixed >= budget) return 0;
    const int room = (int)((budget - fixed) / sizeof(float)) - slot0;
    const int max_rows = WK_ATTN_CHUNK_SMEM_MAX - slot0;
    return room < max_rows ? room : max_rows;
}


// One block per head.  Threads cooperate differently in the three phases, but
// every sum keeps the CPU's index order.
__global__ void wk_attn_decode_kernel(
    const float *__restrict__ d_q,
    const float *__restrict__ d_gate,
    const float *__restrict__ d_kcache,
    const float *__restrict__ d_vcache,
    float *__restrict__ d_att,
    float *__restrict__ d_gout,
    int slot, int heads, int gqa, int hd, int kv_dim, float scale, int kv_kind)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    if (h >= heads) return;
    const int n = slot + 1;             // rows written so far
    const int kvh = h / gqa;
    const float *__restrict__ qs = d_q + (size_t)h * hd;
    const unsigned char *kcache_b = (const unsigned char *)d_kcache;
    const unsigned char *vcache_b = (const unsigned char *)d_vcache;
    const size_t stride = (kv_kind == 0) ? 64 : (kv_kind == 1) ? 34 : 18;
    const size_t row_b = (size_t)(kv_dim / 32) * stride;

    // Dynamic: `n` score floats plus two scalars, ONE allocation.
    //
    // The scalars MUST be carved out of the dynamic block rather than declared
    // `__shared__` on their own: static and dynamic shared memory occupy the
    // same region, with the statics placed first, so a separate
    // `__shared__ float s_max` aliases `s_scores[0]` and the max overwrites
    // row 0's score.  (This harness caught it: at slot=63/hd=16 the device
    // probabilities came out near-uniform instead of matching the CPU --
    // every score's max was being clobbered.  Smells like UB; it is not, it is
    // the documented layout, but it is silent.)
    //
    // Layout: [0, n) scores, [n] max, [n+1] sum.
    extern __shared__ float s_scores[];
    float *const s_max = &s_scores[n];
    float *const s_sum = &s_scores[n + 1];

    // ---- scores[t] = dot(q, kcache[t]) * scale -----------------------------
    // Thread t owns row t; the j-sum is SERIAL and increasing, like the CPU.
    // A thread must not spin past `n`; rows beyond it are simply not touched.
    for (int t = tid; t < n; t += nt) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ ks = d_kcache + (size_t)t * kv_dim + (size_t)kvh * hd;
            for (int j = 0; j < hd; ++j) acc = __fadd_rn(acc, __fmul_rn(qs[j], ks[j]));
        } else {
            const unsigned char *krow = kcache_b + (size_t)t * row_b;
            const int base = kvh * hd;
            for (int j = 0; j < hd; ++j) {
                const unsigned char *blk = krow + ((size_t)((base + j) / 32)) * stride;
                acc = __fadd_rn(acc, __fmul_rn(qs[j], wk_kv_block_elem(blk, (base + j) % 32, kv_kind)));
            }
        }
        s_scores[t] = __fmul_rn(acc, scale);
    }
    __syncthreads();

    // ---- softmax over scores[0..n) in place --------------------------------
    // `elementwise.softmax` order: find max (first occurrence wins on ties via
    // strict >), exp, sum in index order, divide.
    // CPU: `var max = -inf; for (x) |v| max = @max(max, v);` -- @max keeps the
    // larger operand, so on a NaN-free input this is the same as a running max.
    if (tid == 0) {
        float m = -CUDART_INF_F;
        for (int t = 0; t < n; ++t) m = fmaxf(m, s_scores[t]);
        *s_max = m;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = expf(s_scores[t] - *s_max);
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int t = 0; t < n; ++t) s += s_scores[t];
        *s_sum = s;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = s_scores[t] / *s_sum;
    __syncthreads();

    // Publish this head's probabilities into the caller's scratch, matching the
    // CPU reference (which leaves them in `att`).
    for (int t = tid; t < n; t += nt) d_att[t] = s_scores[t];
    __syncthreads();

    // ---- accv[j] = sum_t scores[t] * vcache[t][j] --------------------------
    // Thread j owns output element j; the t-sum is SERIAL and increasing, which
    // is the CPU's order (its outer loop is over t, accumulating into accv[j]).
    float *__restrict__ gout = d_gout + (size_t)h * hd;
    for (int j = tid; j < hd; j += nt) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const float vv = d_vcache[(size_t)t * kv_dim + (size_t)kvh * hd + j];
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
        } else {
            const int base = kvh * hd + j;
            const int blk = base / 32;
            const int off = base % 32;
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const unsigned char *vrow = vcache_b + (size_t)t * row_b;
                const float vv = wk_kv_block_elem(vrow + (size_t)blk * stride, off, kv_kind);
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
        }
        gout[j] = acc;
    }
}


#ifndef WK_ATTN_SMEM_DYNSLOT
#define WK_ATTN_SMEM_DYNSLOT ((WK_ATTN_MAX_ROWS + 2) * (int)sizeof(float))
#endif

// Device-slot variant of the kernel above: `n` comes from DEVICE memory and the
// dynamic shared block is always `WK_ATTN_SMEM_DYNSLOT` bytes.
//
// WHY THIS EXISTS -- it is a CUDA-graph fix, not a kernel change.
// The score/softmax/PV kernel was the one node whose retarget needed
// `cudaGraphExecKernelNodeSetParams` on EVERY layer for EVERY token, because
// BOTH of its per-token inputs change:
//   * `slot` (the KV prefix length), and
//   * `shared_mem_bytes` (`(n+2)*sizeof(float)`), which the graph exec
//     snapshots at SetParams time and cannot be updated any other way.
// Measured on the 27B IQ3_XXS: with the graph enabled, ablating `attn_decode`
// took the token from 33.8 to 19.4 ms -- 14.3 ms, 43% of decode -- while the
// same kernel measured ALONE is 0.058 ms at n=300 (x24 layers = 1.4 ms).
// With `WUKONG_CUDA_GRAPH=0` the same ablation saves only 2.2 ms.  So the cost
// was never the kernel: it was ~24 `GraphExecKernelNodeSetParams` calls per
// token, each of which forces the graph exec to re-apply its node list.
//
// Fix: make `n` a pointer argument and keep `shared_mem_bytes` CONSTANT, so the
// decode graph never retargets this node at all.  The block is sized for the
// maximum window; shared memory does not limit occupancy here (the limit is 24
// blocks x 128 threads on 114 SMs).
//
// The arithmetic is the scalar-`slot` kernel's, term for term: same phase order,
// same increasing CPU index order in every reduction, same `-inf` start.
__global__ void wk_attn_decode_kernel_dyn(
    const float *__restrict__ d_q,
    const float *__restrict__ d_gate,
    const float *__restrict__ d_kcache,
    const float *__restrict__ d_vcache,
    float *__restrict__ d_att,
    float *__restrict__ d_gout,
    const int *__restrict__ d_slot,
    int heads, int gqa, int hd, int kv_dim, float scale, int kv_kind)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    if (h >= heads) return;
    // `d_slot` 指向每步控制块（xd.h）；读的是本步的 `attn_slot`。
    const int n = d_slot[XD_CTL_ATTN_SLOT] + 1;

    const int kvh = h / gqa;
    const float *__restrict__ qs = d_q + (size_t)h * hd;
    const unsigned char *kcache_b = (const unsigned char *)d_kcache;
    const unsigned char *vcache_b = (const unsigned char *)d_vcache;
    const size_t stride = (kv_kind == 0) ? 64 : (kv_kind == 1) ? 34 : 18;
    const size_t row_b = (size_t)(kv_dim / 32) * stride;

    extern __shared__ float s_scores[];
    float *const s_max = &s_scores[n];
    float *const s_sum = &s_scores[n + 1];

    for (int t = tid; t < n; t += nt) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ ks = d_kcache + (size_t)t * kv_dim + (size_t)kvh * hd;
            for (int j = 0; j < hd; ++j) acc = __fadd_rn(acc, __fmul_rn(qs[j], ks[j]));
        } else {
            const unsigned char *krow = kcache_b + (size_t)t * row_b;
            const int base = kvh * hd;
            for (int j = 0; j < hd; ++j) {
                const unsigned char *blk = krow + ((size_t)((base + j) / 32)) * stride;
                acc = __fadd_rn(acc, __fmul_rn(qs[j], wk_kv_block_elem(blk, (base + j) % 32, kv_kind)));
            }
        }
        s_scores[t] = __fmul_rn(acc, scale);
    }
    __syncthreads();

    if (tid == 0) {
        float m = -CUDART_INF_F;
        for (int t = 0; t < n; ++t) m = fmaxf(m, s_scores[t]);
        *s_max = m;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = expf(s_scores[t] - *s_max);
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int t = 0; t < n; ++t) s += s_scores[t];
        *s_sum = s;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = s_scores[t] / *s_sum;
    __syncthreads();

    for (int t = tid; t < n; t += nt) d_att[t] = s_scores[t];
    __syncthreads();

    float *__restrict__ gout = d_gout + (size_t)h * hd;
    for (int j = tid; j < hd; j += nt) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const float vv = d_vcache[(size_t)t * kv_dim + (size_t)kvh * hd + j];
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
        } else {
            const int base = kvh * hd + j;
            const int blk = base / 32;
            const int off = base % 32;
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const unsigned char *vrow = vcache_b + (size_t)t * row_b;
                const float vv = wk_kv_block_elem(vrow + (size_t)blk * stride, off, kv_kind);
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
        }
        gout[j] = acc;
    }
}

// Gate multiply, applied to the WHOLE gout after every head is written -- the
// CPU does this as one `mulSigmoidVec(gout, gate)` call.
__global__ void wk_attn_gate_kernel(float *__restrict__ d_gout,
                                     const float *__restrict__ d_gate, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = d_gate[i];
    d_gout[i] = d_gout[i] * (1.0f / (1.0f + expf(-g)));
}

// Host-stub address of the decode-attention kernel; see `wk_func_rope64` in
// rope.cu for why the graph path needs it.  Only the score/softmax/PV kernel is
// reported: its per-token variable is `slot`.  The gate kernel that follows it
// in the same launcher has no per-token argument, so it is never retargeted.
extern "C" void *wk_func_attn_decode(void) { return (void *)&wk_attn_decode_kernel; }

extern "C" int wk_launch_attn_decode(const float *d_q, const float *d_gate,
                                      const float *d_kcache,
                                      const float *d_vcache, float *d_att,
                                      float *d_gout, int slot, int heads,
                                      int gqa, int hd, int kv_dim, float scale,
                                      int kv_kind, void *stream)
{
    if (heads <= 0 || hd <= 0) return (int)cudaSuccess;
    const int n = slot + 1;
    if (n > WK_ATTN_MAX_ROWS) return cudaErrorInvalidValue;
    // 128 threads: enough to cover hd (128) in one pass for the per-element
    // phases, and 128 rows in flight for the per-row phases.
    // +2 floats: the two shared scalars that share the dynamic block.
    wk_attn_decode_kernel<<<heads, 128, (size_t)(n + 2) * sizeof(float), (cudaStream_t)stream>>>(
        d_q, d_gate, d_kcache, d_vcache, d_att, d_gout, slot, heads, gqa, hd,
        kv_dim, scale, kv_kind);
    int rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    const int total = heads * hd;
    const int threads = 128;
    const int blocks = (total + threads - 1) / threads;
    wk_attn_gate_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(d_gout, d_gate, total);
    return (int)cudaGetLastError();
}


// ---------------------------------------------------------------------------
// 滑动窗口注意力（Muse-Glimmer 等的 sliding_attention 层）
//
// 只观看 cache 的最近 `window` 行：`first = (window==0 || window>=total) ? 0 :
// total-window`，`total = slot+1`（decode）或 `slot0+r+1`（chunk 的行 r）。
// 算法与上面的 `wk_attn_decode_kernel` / `wk_attn_chunk_kernel` 逐项一致，只是
// 遍历范围从 `[0, n)` 换成 `[first, total)`，scores 在共享内存里的下标减掉
// `first`。`window==0` 时结果与旧核逐位相同。
// ---------------------------------------------------------------------------
__global__ void wk_attn_decode_window_kernel(
    const float *__restrict__ d_q,
    const float *__restrict__ d_gate,
    const float *__restrict__ d_kcache,
    const float *__restrict__ d_vcache,
    float *__restrict__ d_att,
    float *__restrict__ d_gout,
    int slot, int window, int heads, int gqa, int hd, int kv_dim, float scale, int kv_kind)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    if (h >= heads) return;
    const int total = slot + 1;
    const int first = (window == 0 || window >= total) ? 0 : (total - window);
    const int n = total - first;
    const int kvh = h / gqa;
    const float *__restrict__ qs = d_q + (size_t)h * hd;
    const unsigned char *kcache_b = (const unsigned char *)d_kcache;
    const unsigned char *vcache_b = (const unsigned char *)d_vcache;
    const size_t stride = (size_t)wk_kv_stride(kv_kind);
    const size_t row_b = (size_t)(kv_dim / 32) * stride;

    extern __shared__ float s_scores[];
    float *const s_max = &s_scores[n];
    float *const s_sum = &s_scores[n + 1];

    for (int t = tid; t < n; t += nt) {
        const int row = first + t;
        float acc = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ ks = d_kcache + (size_t)row * kv_dim + (size_t)kvh * hd;
            for (int j = 0; j < hd; ++j) acc = __fadd_rn(acc, __fmul_rn(qs[j], ks[j]));
        } else {
            const unsigned char *krow = kcache_b + (size_t)row * row_b;
            const int base = kvh * hd;
            for (int j = 0; j < hd; ++j) {
                const unsigned char *blk = krow + ((size_t)((base + j) / 32)) * stride;
                acc = __fadd_rn(acc, __fmul_rn(qs[j], wk_kv_block_elem(blk, (base + j) % 32, kv_kind)));
            }
        }
        s_scores[t] = __fmul_rn(acc, scale);
    }
    __syncthreads();

    if (tid == 0) {
        float m = -CUDART_INF_F;
        for (int t = 0; t < n; ++t) m = fmaxf(m, s_scores[t]);
        *s_max = m;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = expf(s_scores[t] - *s_max);
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int t = 0; t < n; ++t) s += s_scores[t];
        *s_sum = s;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = s_scores[t] / *s_sum;
    __syncthreads();

    for (int t = tid; t < n; t += nt) d_att[t] = s_scores[t];
    __syncthreads();

    float *__restrict__ gout = d_gout + (size_t)h * hd;
    for (int j = tid; j < hd; j += nt) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const float vv = d_vcache[(size_t)(first + t) * kv_dim + (size_t)kvh * hd + j];
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
        } else {
            const int base = kvh * hd + j;
            const int blk = base / 32;
            const int off = base % 32;
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const unsigned char *vrow = vcache_b + (size_t)(first + t) * row_b;
                const float vv = wk_kv_block_elem(vrow + (size_t)blk * stride, off, kv_kind);
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
        }
        gout[j] = acc;
    }
}

extern "C" int wk_launch_attn_decode_window(const float *d_q, const float *d_gate,
                                            const float *d_kcache, const float *d_vcache,
                                            float *d_att, float *d_gout, int slot, int window,
                                            int heads, int gqa, int hd, int kv_dim, float scale,
                                            int kv_kind, void *stream)
{
    if (heads <= 0 || hd <= 0) return (int)cudaSuccess;
    const int total = slot + 1;
    const int first = (window == 0 || window >= total) ? 0 : (total - window);
    const int n = total - first;
    if (n <= 0 || n > WK_ATTN_MAX_ROWS) return cudaErrorInvalidValue;
    wk_attn_decode_window_kernel<<<heads, 128, (size_t)(n + 2) * sizeof(float), (cudaStream_t)stream>>>(
        d_q, d_gate, d_kcache, d_vcache, d_att, d_gout, slot, window, heads, gqa, hd,
        kv_dim, scale, kv_kind);
    int rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    const int total_el = heads * hd;
    const int threads = 128;
    const int blocks = (total_el + threads - 1) / threads;
    wk_attn_gate_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(d_gout, d_gate, total_el);
    return (int)cudaGetLastError();
}

// Chunk（prefill）版的滑动窗口注意力：grid=(rows, heads)，每 block 一行一个头。
// 最大可见行数 = min(slot0+rows, window)（window==0 时为 slot0+rows），动态
// 共享内存按它分配。
__global__ void wk_attn_chunk_window_kernel(
    const float *__restrict__ d_q,
    const float *__restrict__ d_gate,
    const float *__restrict__ d_kcache,
    const float *__restrict__ d_vcache,
    float *__restrict__ d_gout,
    int slot0, int window, int heads, int gqa, int hd, int kv_dim, float scale, int kv_kind)
{
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    if (h >= heads) return;
    const int kvh = h / gqa;
    const int total = slot0 + r + 1;
    const int first = (window == 0 || window >= total) ? 0 : (total - window);
    const int n = total - first;
    const int row_len = heads * hd;
    const float *__restrict__ qs = d_q + (size_t)r * row_len + (size_t)h * hd;
    const unsigned char *kcache_b = (const unsigned char *)d_kcache;
    const unsigned char *vcache_b = (const unsigned char *)d_vcache;
    const size_t stride = (size_t)wk_kv_stride(kv_kind);
    const size_t row_b = (size_t)(kv_dim / 32) * stride;

    extern __shared__ float s_scores[];
    float *const s_max = &s_scores[n];
    float *const s_sum = &s_scores[n + 1];

    for (int t = tid; t < n; t += nt) {
        const int row = first + t;
        float acc = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ ks = d_kcache + (size_t)row * kv_dim + (size_t)kvh * hd;
            for (int j = 0; j < hd; ++j) acc = __fadd_rn(acc, __fmul_rn(qs[j], ks[j]));
        } else {
            const unsigned char *krow = kcache_b + (size_t)row * row_b;
            const int base = kvh * hd;
            for (int j = 0; j < hd; ++j) {
                const unsigned char *blk = krow + ((size_t)((base + j) / 32)) * stride;
                acc = __fadd_rn(acc, __fmul_rn(qs[j], wk_kv_block_elem(blk, (base + j) % 32, kv_kind)));
            }
        }
        s_scores[t] = __fmul_rn(acc, scale);
    }
    __syncthreads();

    if (tid == 0) {
        float m = -CUDART_INF_F;
        for (int t = 0; t < n; ++t) m = fmaxf(m, s_scores[t]);
        *s_max = m;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = expf(s_scores[t] - *s_max);
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int t = 0; t < n; ++t) s += s_scores[t];
        *s_sum = s;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = s_scores[t] / *s_sum;
    __syncthreads();

    float *__restrict__ gout = d_gout + (size_t)r * row_len + (size_t)h * hd;
    const float *__restrict__ gt = d_gate + (size_t)r * row_len + (size_t)h * hd;
    for (int j = tid; j < hd; j += nt) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const float vv = d_vcache[(size_t)(first + t) * kv_dim + (size_t)kvh * hd + j];
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
        } else {
            const int base = kvh * hd + j;
            const int blk = base / 32;
            const int off = base % 32;
            for (int t = 0; t < n; ++t) {
                const float w = s_scores[t];
                const unsigned char *vrow = vcache_b + (size_t)(first + t) * row_b;
                const float vv = wk_kv_block_elem(vrow + (size_t)blk * stride, off, kv_kind);
                acc = __fadd_rn(acc, __fmul_rn(w, vv));
            }
        }
        // chunk kernel 在块内做 gate：gout = acc * sigmoid(gate)（与
        // `wk_attn_chunk_kernel` 的收尾一致）。
        gout[j] = acc * (1.0f / (1.0f + expf(-gt[j])));
    }
}

extern "C" int wk_launch_attn_chunk_window(const float *d_q, const float *d_gate,
                                           const float *d_kcache, const float *d_vcache,
                                           float *d_gout, int slot0, int rows, int window,
                                           int heads, int gqa, int hd, int kv_dim, float scale,
                                           int kv_kind, void *stream)
{
    if (rows <= 0 || heads <= 0 || hd <= 0) return (int)cudaSuccess;
    const int max_total = slot0 + rows;
    const int first = (window == 0 || window >= max_total) ? 0 : (max_total - window);
    const int max_n = max_total - first;
    if (max_n <= 0) return (int)cudaSuccess;
    const size_t smem = (size_t)(max_n + 2) * sizeof(float);
    if (smem > 48u * 1024u) return cudaErrorInvalidValue;
    dim3 grid((unsigned)rows, (unsigned)heads);
    wk_attn_chunk_window_kernel<<<grid, 128, smem, (cudaStream_t)stream>>>(
        d_q, d_gate, d_kcache, d_vcache, d_gout, slot0, window, heads, gqa, hd, kv_dim, scale, kv_kind);
    return (int)cudaGetLastError();
}

// Address of the device-slot kernel for the graph-capture path.
extern "C" void *wk_func_attn_decode_dyn(void) { return (void *)&wk_attn_decode_kernel_dyn; }

// Launch the device-slot variant: `slot` is read from DEVICE memory (`d_slot`,
// one int) and the dynamic shared block is the fixed maximum, so neither the
// argument block nor `shared_mem_bytes` changes between tokens and a captured
// node never needs retargeting.  The caller publishes `d_slot` (see
// `wk_launch_set_int1`).
extern "C" int wk_launch_attn_decode_dyn(const float *d_q, const float *d_gate,
                                          const float *d_kcache,
                                          const float *d_vcache, float *d_att,
                                          float *d_gout, const int *d_slot,
                                          int heads, int gqa, int hd, int kv_dim,
                                          float scale, int kv_kind, void *stream)
{
    if (heads <= 0 || hd <= 0) return (int)cudaSuccess;
    if (d_slot == nullptr) return (int)cudaErrorInvalidValue;
    wk_attn_decode_kernel_dyn<<<heads, 128, (size_t)WK_ATTN_SMEM_DYNSLOT, (cudaStream_t)stream>>>(
        d_q, d_gate, d_kcache, d_vcache, d_att, d_gout, d_slot, heads, gqa, hd,
        kv_dim, scale, kv_kind);
    int rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    const int total = heads * hd;
    const int threads = 128;
    const int blocks = (total + threads - 1) / threads;
    wk_attn_gate_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(d_gout, d_gate, total);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// TUNED decode attention (block = one head, but the row loops are WARP-TILED).
//
// WHY: the naive kernel above assigns row `t` to thread `t`, so consecutive
// threads read `d_kcache + t*kv_dim + ...`, i.e. 4 KB apart.  Every 32-thread
// warp then touches 32 distinct cache lines per j-step and uses only `hd` of the
// `kv_dim` floats in each row: the read is uncoalesced AND over-fetched by
// `kv_dim/hd` (= 4x for the 27B, where kv_dim=1024 but hd=256).
//
// MEASURED (`/tmp/mb/mb_attn2.cu`, 24 layers with DISTINCT KV caches so the
// working set is 102-180 MB and cannot hide in the 72 MB L2): the naive kernel
// does 33-37 GB/s, i.e. 3.0 ms/token at slot=518 and 5.0 ms at slot=917.
// (A first measurement of 0.058 ms at n=300 was an L2 artifact -- the same trap
// documented for the matvec microbenches.)
//
// FIX: one warp per (row group, j-tile).  Lane `l` handles j = jt + l, so a warp
// reads ONE contiguous 128-byte segment per iteration, and rows are processed
// `warps_per_block` at a time.  The j-sum for a score is then a warp reduction;
// to keep the CPU's strict increasing-index order the reduction uses
// `__shfl_down_sync` on a tree -- which is NOT the serial order, so the scores
// differ from the reference in the last bits.
//
// This variant is therefore OPT-IN and NOT the default.  The default keeps the
// serial order because the project's gate for a non-split change is bit-exact
// token equality; it is kept here with its measurement so the trade-off is
// visible rather than rediscovered.
__global__ void wk_attn_decode_kernel_coal(
    const float *__restrict__ d_q,
    const float *__restrict__ d_gate,
    const float *__restrict__ d_kcache,
    const float *__restrict__ d_vcache,
    float *__restrict__ d_att,
    float *__restrict__ d_gout,
    int slot, int heads, int gqa, int hd, int kv_dim, float scale, int kv_kind)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = nt >> 5;
    if (h >= heads) return;
    const int n = slot + 1;
    const int kvh = h / gqa;
    const float *__restrict__ qs = d_q + (size_t)h * hd;
    const unsigned char *kcache_b = (const unsigned char *)d_kcache;
    const unsigned char *vcache_b = (const unsigned char *)d_vcache;
    const size_t stride = (kv_kind == 0) ? 64 : (kv_kind == 1) ? 34 : 18;
    const size_t row_b = (size_t)(kv_dim / 32) * stride;

    extern __shared__ float s_scores[];
    float *const s_max = &s_scores[n];
    float *const s_sum = &s_scores[n + 1];

    // ---- scores: one warp per row, lanes tile j ----------------------------
    for (int t = warp; t < n; t += nwarps) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ ks = d_kcache + (size_t)t * kv_dim + (size_t)kvh * hd;
            for (int j = lane; j < hd; j += 32) acc = __fadd_rn(acc, __fmul_rn(qs[j], ks[j]));
        } else {
            const unsigned char *krow = kcache_b + (size_t)t * row_b;
            const int base = kvh * hd;
            for (int j = lane; j < hd; j += 32) {
                const unsigned char *blk = krow + ((size_t)((base + j) / 32)) * stride;
                acc = __fadd_rn(acc, __fmul_rn(qs[j], wk_kv_block_elem(blk, (base + j) % 32, kv_kind)));
            }
        }
        for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
        if (lane == 0) s_scores[t] = __fmul_rn(acc, scale);
    }
    __syncthreads();

    if (tid == 0) {
        float m = -CUDART_INF_F;
        for (int t = 0; t < n; ++t) m = fmaxf(m, s_scores[t]);
        *s_max = m;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = expf(s_scores[t] - *s_max);
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int t = 0; t < n; ++t) s += s_scores[t];
        *s_sum = s;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) s_scores[t] = s_scores[t] / *s_sum;
    __syncthreads();
    for (int t = tid; t < n; t += nt) d_att[t] = s_scores[t];
    __syncthreads();

    // ---- PV: warp per j-tile, rows t walked in order -----------------------
    // Lane `l` holds j = jt + l, so the warp reads one contiguous 128-byte run of
    // `vcache[t]` per row.  Every lane walks `t` in the SAME increasing order, so
    // each output element keeps the CPU's accumulation order exactly (this is
    // why the t-loop is outside the shuffle: unlike the score reduction, no
    // reassociation happens here).
    float *__restrict__ gout = d_gout + (size_t)h * hd;
    int j = warp * 32 + lane;
    const int jstep = nwarps * 32;
    for (; j < hd; j += jstep) {
        float a = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ vcol = d_vcache + (size_t)kvh * hd + j;
            for (int t = 0; t < n; ++t)
                a = __fadd_rn(a, __fmul_rn(s_scores[t], vcol[(size_t)t * kv_dim]));
        } else {
            const int base = kvh * hd + j;
            const int blk = base / 32;
            const int off = base % 32;
            for (int t = 0; t < n; ++t) {
                const unsigned char *vrow = vcache_b + (size_t)t * row_b;
                const float vv = wk_kv_block_elem(vrow + (size_t)blk * stride, off, kv_kind);
                a = __fadd_rn(a, __fmul_rn(s_scores[t], vv));
            }
        }
        gout[j] = a;
    }
}

extern "C" void *wk_func_attn_decode_coal(void) { return (void *)&wk_attn_decode_kernel_coal; }

// Launch the warp-tiled variant.  Uses 256 threads (8 warps) per block so a
// block covers 8 rows at once instead of 4 with 128 -- the score phase is the
// uncoalesced one and this is where the width pays.
extern "C" int wk_launch_attn_decode_coal(const float *d_q, const float *d_gate,
                                           const float *d_kcache,
                                           const float *d_vcache, float *d_att,
                                           float *d_gout, int slot, int heads,
                                           int gqa, int hd, int kv_dim, float scale,
                                           int kv_kind, void *stream)
{
    if (heads <= 0 || hd <= 0) return (int)cudaSuccess;
    const int n = slot + 1;
    if (n > WK_ATTN_MAX_ROWS) return cudaErrorInvalidValue;
    wk_attn_decode_kernel_coal<<<heads, 256, (size_t)(n + 2) * sizeof(float), (cudaStream_t)stream>>>(
        d_q, d_gate, d_kcache, d_vcache, d_att, d_gout, slot, heads, gqa, hd,
        kv_dim, scale, kv_kind);
    int rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    const int total = heads * hd;
    const int threads = 128;
    const int blocks = (total + threads - 1) / threads;
    wk_attn_gate_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(d_gout, d_gate, total);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// SPLIT variant: the row walk is divided across `SPLIT` blocks per head.
//
// The warp-tiled kernel above is still only 68-73 GB/s because ONE block per head
// gives 24 blocks x 256 threads = 6144 threads on 114 SMs (21% occupancy) and
// every lane then walks all `n` rows serially.  This variant launches
// `heads * SPLIT` blocks; block `s` handles rows `t % SPLIT == s`... no: it
// handles the contiguous slice [s*n/SPLIT, (s+1)*n/SPLIT), and the PV partials
// are summed in slice order by a second kernel.
//
// CONSEQUENCE: the score for row t is still the serial j-sum (bit-exact), but the
// PV sum is now a 2-level tree instead of one serial walk, so `gout` differs from
// the reference in the last bits.  That is the SAME trade the decode matvec split
// path already makes (`mmvq.cu`), and it is gated the same way: integer-exact
// token IDs plus zero MVCHECK mismatches, not bit equality.
#define WK_ATTN_SPLIT_MAX 16

__global__ void wk_attn_decode_kernel_split(
    const float *__restrict__ d_q,
    const float *__restrict__ d_gate,
    const float *__restrict__ d_kcache,
    const float *__restrict__ d_vcache,
    float *__restrict__ d_att,
    float *__restrict__ d_gout,
    float *__restrict__ d_part,   // [heads][SPLIT][hd]
    const float *__restrict__ d_prob,  // [n] probabilities from the score kernel
    int slot, int heads, int gqa, int hd, int kv_dim, float scale, int split,
    int kv_kind)
{
    const int h = blockIdx.x / split;
    const int s = blockIdx.x % split;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = nt >> 5;
    if (h >= heads) return;
    const int n = slot + 1;
    const int kvh = h / gqa;
    const unsigned char *vcache_b = (const unsigned char *)d_vcache;
    const size_t stride = (kv_kind == 0) ? 64 : (kv_kind == 1) ? 34 : 18;
    const size_t row_b = (size_t)(kv_dim / 32) * stride;

    // Contiguous slice of rows for this block (last block takes the remainder).
    const int per = (n + split - 1) / split;
    const int t0 = s * per;
    const int t1 = min(n, t0 + per);
    const int cnt = t1 > t0 ? t1 - t0 : 0;

    // NOTE the softmax is NOT computed here.  Each block used to normalise by
    // its OWN slice's max/sum, which is wrong: the softmax is over the whole row.
    // The first version did exactly that and was caught by the microbench
    // (`mismatched=6144`, worst error 0.35 = the scale of the output itself).
    // So probabilities come from `d_prob`, written by the score kernel.
    const float *__restrict__ prob = d_prob + (size_t)h * (size_t)WK_ATTN_MAX_ROWS + (size_t)t0;

    // PV over this block's slice -> d_part[h][s][j].
    float *__restrict__ part = d_part + ((size_t)h * split + s) * (size_t)hd;
    for (int j = warp * 32 + lane; j < hd; j += nwarps * 32) {
        float a = 0.0f;
        // 每轮预取 4 行 V，再按 i 递增顺序做 fadd/fmul：浮点运算顺序不变，
        // 只是把 4 次访存的延迟重叠起来（cnt 最多 ~2K，逐行串行 load→fma
        // 时 PV 的 33us/kernel 全花在等待上）。
        if (kv_kind < 0) {
            const float *__restrict__ vcol = d_vcache + (size_t)kvh * hd + j;
            int i = 0;
            for (; i + 3 < cnt; i += 4) {
                const float v0 = vcol[(size_t)(t0 + i + 0) * kv_dim];
                const float v1 = vcol[(size_t)(t0 + i + 1) * kv_dim];
                const float v2 = vcol[(size_t)(t0 + i + 2) * kv_dim];
                const float v3 = vcol[(size_t)(t0 + i + 3) * kv_dim];
                a = __fadd_rn(a, __fmul_rn(prob[i + 0], v0));
                a = __fadd_rn(a, __fmul_rn(prob[i + 1], v1));
                a = __fadd_rn(a, __fmul_rn(prob[i + 2], v2));
                a = __fadd_rn(a, __fmul_rn(prob[i + 3], v3));
            }
            for (; i < cnt; ++i)
                a = __fadd_rn(a, __fmul_rn(prob[i], vcol[(size_t)(t0 + i) * kv_dim]));
        } else if (kv_kind == 0) {
            const unsigned short *__restrict__ vcol =
                (const unsigned short *)vcache_b + (size_t)kvh * hd + j;
            int i = 0;
            for (; i + 3 < cnt; i += 4) {
                const float v0 = __half2float(__ushort_as_half(vcol[(size_t)(t0 + i + 0) * kv_dim]));
                const float v1 = __half2float(__ushort_as_half(vcol[(size_t)(t0 + i + 1) * kv_dim]));
                const float v2 = __half2float(__ushort_as_half(vcol[(size_t)(t0 + i + 2) * kv_dim]));
                const float v3 = __half2float(__ushort_as_half(vcol[(size_t)(t0 + i + 3) * kv_dim]));
                a = __fadd_rn(a, __fmul_rn(prob[i + 0], v0));
                a = __fadd_rn(a, __fmul_rn(prob[i + 1], v1));
                a = __fadd_rn(a, __fmul_rn(prob[i + 2], v2));
                a = __fadd_rn(a, __fmul_rn(prob[i + 3], v3));
            }
            for (; i < cnt; ++i)
                a = __fadd_rn(a, __fmul_rn(prob[i],
                    __half2float(__ushort_as_half(vcol[(size_t)(t0 + i) * kv_dim]))));
        } else {
            const int base = kvh * hd + j;
            const int blk = base / 32;
            const int off = base % 32;
            int i = 0;
            for (; i + 3 < cnt; i += 4) {
                const float v0 = wk_kv_block_elem(vcache_b + (size_t)(t0 + i + 0) * row_b + (size_t)blk * stride, off, kv_kind);
                const float v1 = wk_kv_block_elem(vcache_b + (size_t)(t0 + i + 1) * row_b + (size_t)blk * stride, off, kv_kind);
                const float v2 = wk_kv_block_elem(vcache_b + (size_t)(t0 + i + 2) * row_b + (size_t)blk * stride, off, kv_kind);
                const float v3 = wk_kv_block_elem(vcache_b + (size_t)(t0 + i + 3) * row_b + (size_t)blk * stride, off, kv_kind);
                a = __fadd_rn(a, __fmul_rn(prob[i + 0], v0));
                a = __fadd_rn(a, __fmul_rn(prob[i + 1], v1));
                a = __fadd_rn(a, __fmul_rn(prob[i + 2], v2));
                a = __fadd_rn(a, __fmul_rn(prob[i + 3], v3));
            }
            for (; i < cnt; ++i) {
                const unsigned char *vrow = vcache_b + (size_t)(t0 + i) * row_b;
                const float vv = wk_kv_block_elem(vrow + (size_t)blk * stride, off, kv_kind);
                a = __fadd_rn(a, __fmul_rn(prob[i], vv));
            }
        }
        part[j] = a;
    }
}

// Reduce the per-block PV partials in slice order, apply the gate.
__global__ void wk_attn_reduce_kernel(const float *__restrict__ d_part,
                                       const float *__restrict__ d_gate,
                                       float *__restrict__ d_gout, int heads,
                                       int hd, int split)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * hd) return;
    const int h = idx / hd, j = idx % hd;
    const float *__restrict__ p = d_part + ((size_t)h * split) * (size_t)hd + j;
    float a = 0.0f;
    for (int s = 0; s < split; ++s) a = __fadd_rn(a, p[(size_t)s * hd]);
    const float g = d_gate[idx];
    d_gout[idx] = a * (1.0f / (1.0f + expf(-g)));
}


// ---------------------------------------------------------------------------
// FULL split: BOTH passes divide the row walk across `split` blocks per head.
//
// Pass 1 writes raw scores (no softmax) into `d_att`, so block boundaries cannot
// change the result.  A host-visible global max/sum is then computed by
// `wk_attn_softmax_kernel` (one block per head, so it sees every row), and the
// probabilities are written back in place.  Pass 2 (the PV walk above) consumes
// them.
//
// Split over the SCORE walk is safe for exactness: each score is still its own
// serial j-sum, and the softmax that follows is the CPU's order over the full
// row.  The only re-associated sum is the PV one, which is why the split path is
// gated on integer-exact token IDs.


// Softmax over the full row of `d_att[0..n)` for every head, in place.




// ---------------------------------------------------------------------------
// Device-slot form of the split path, so a CUDA-graph node never retargets.
//
// Same three phases as `wk_launch_attn_decode_split2`, but `slot` comes from
// DEVICE memory and `split` is a constant, so the argument blocks are frozen for
// the whole run.  The dynamic shared block is sized for the MAXIMUM window --
// the split kernels use no shared memory (their partials live in `d_part`), so
// this costs nothing.
__global__ void wk_attn_score_split_kernel_dyn(
    const float *__restrict__ d_q,
    const float *__restrict__ d_kcache,
    float *__restrict__ d_att,
    const int *__restrict__ d_slot,
    int heads, int gqa, int hd, int kv_dim, float scale, int split, int kv_kind)
{
    const int h = blockIdx.x / split;
    const int s = blockIdx.x % split;
    const int tid = threadIdx.x;
    if (h >= heads) return;
    const int n = *d_slot + blockIdx.y + 1;
    const int kvh = h / gqa;
    const float *__restrict__ qs = d_q + ((size_t)blockIdx.y * heads + h) * hd;
    const unsigned char *kcache_b = (const unsigned char *)d_kcache;
    const size_t stride = (kv_kind == 0) ? 64 : (kv_kind == 1) ? 34 : 18;
    const size_t row_b = (size_t)(kv_dim / 32) * stride;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int per = (n + split - 1) / split;
    const int t0 = s * per, t1 = min(n, t0 + per);
    float *__restrict__ mine = d_att + ((size_t)blockIdx.y * heads + h) * WK_ATTN_MAX_ROWS;
    for (int t = t0 + warp; t < t1; t += nwarps) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ ks = d_kcache + (size_t)t * kv_dim + (size_t)kvh * hd;
            for (int j = lane; j < hd; j += 32) acc = __fadd_rn(acc, __fmul_rn(qs[j], ks[j]));
        } else {
            const unsigned char *krow = kcache_b + (size_t)t * row_b;
            const int base = kvh * hd;
            for (int j = lane; j < hd; j += 32) {
                const unsigned char *blk = krow + ((size_t)((base + j) / 32)) * stride;
                acc = __fadd_rn(acc, __fmul_rn(qs[j], wk_kv_block_elem(blk, (base + j) % 32, kv_kind)));
            }
        }
        for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
        if (lane == 0) mine[t] = __fmul_rn(acc, scale);
    }
}

// f16 KV 的专用 fast path（hd==256）：q 的 8 个分量提到 key 循环外，K 直接
// 按 half 读并转 f32。实测 score kernel 31.8 → 8.9us（同形状/同 split）；
// 必须单独成 kernel：通用版本同时编译 f32/q8/q4 三条路径时寄存器 104，
// 占用率只有 2 block/SM；这里只要 32 个寄存器、算术顺序与原版逐位一致。
__global__ void wk_attn_score_split_kernel_dyn_f16(
    const float *__restrict__ d_q,
    const float *__restrict__ d_kcache,
    float *__restrict__ d_att,
    const int *__restrict__ d_slot,
    int heads, int gqa, int hd, int kv_dim, float scale, int split, int kv_kind)
{
    (void)kv_kind;
    const int h = blockIdx.x / split;
    const int s = blockIdx.x % split;
    const int tid = threadIdx.x;
    if (h >= heads) return;
    const int n = *d_slot + blockIdx.y + 1;
    const int kvh = h / gqa;
    const float *__restrict__ qs = d_q + ((size_t)blockIdx.y * heads + h) * hd;
    const unsigned short *__restrict__ kcache = (const unsigned short *)d_kcache;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int per = (n + split - 1) / split;
    const int t0 = s * per, t1 = min(n, t0 + per);
    float *__restrict__ mine = d_att + ((size_t)blockIdx.y * heads + h) * WK_ATTN_MAX_ROWS;
    float qv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = qs[lane + 32 * k];
#pragma unroll 1
    for (int t = t0 + warp; t < t1; t += nwarps) {
        const unsigned short *__restrict__ kr = kcache + (size_t)t * kv_dim + (size_t)kvh * 256;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float kv = __half2float(__ushort_as_half(kr[lane + 32 * k]));
            acc = __fadd_rn(acc, __fmul_rn(qv[k], kv));
        }
        for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
        if (lane == 0) mine[t] = __fmul_rn(acc, scale);
    }
}

__global__ void wk_attn_softmax_kernel_dyn(float *__restrict__ d_att,
                                            const int *__restrict__ d_slot,
                                            int heads)
{
    const int h = blockIdx.x;
    if (h >= heads) return;
    const int n = *d_slot + blockIdx.y + 1;
    float *__restrict__ a = d_att + ((size_t)blockIdx.y * heads + h) * WK_ATTN_MAX_ROWS;
    const int tid = threadIdx.x, nt = blockDim.x;
    __shared__ float s_max, s_sum;
    __shared__ float s_w[256];
    float m = -CUDART_INF_F;
    for (int t = tid; t < n; t += nt) m = fmaxf(m, a[t]);
    s_w[tid] = m;
    __syncthreads();
    for (int st = nt / 2; st > 0; st >>= 1) {
        if (tid < st) s_w[tid] = fmaxf(s_w[tid], s_w[tid + st]);
        __syncthreads();
    }
    if (tid == 0) s_max = s_w[0];
    __syncthreads();
    for (int t = tid; t < n; t += nt) a[t] = expf(a[t] - s_max);
    __syncthreads();
    // Serial sum, CPU order -- see the note in `wk_attn_softmax_kernel`.
    if (tid == 0) {
        float sm = 0.0f;
        for (int t = 0; t < n; ++t) sm += a[t];
        s_sum = sm;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) a[t] = a[t] / s_sum;
}

__global__ void wk_attn_pv_split_kernel_dyn(
    const float *__restrict__ d_vcache,
    float *__restrict__ d_part,
    const float *__restrict__ d_prob,
    const int *__restrict__ d_slot,
    int heads, int gqa, int hd, int kv_dim, int split, int kv_kind)
{
    const int h = blockIdx.x / split;
    const int s = blockIdx.x % split;
    const int tid = threadIdx.x;
    if (h >= heads) return;
    const int n = *d_slot + blockIdx.y + 1;
    const int kvh = h / gqa;
    const unsigned char *vcache_b = (const unsigned char *)d_vcache;
    const size_t stride = (kv_kind == 0) ? 64 : (kv_kind == 1) ? 34 : 18;
    const size_t row_b = (size_t)(kv_dim / 32) * stride;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int per = (n + split - 1) / split;
    const int t0 = s * per, t1 = min(n, t0 + per);
    const int cnt = t1 > t0 ? t1 - t0 : 0;
    const float *__restrict__ prob = d_prob + ((size_t)blockIdx.y * heads + h) * WK_ATTN_MAX_ROWS + (size_t)t0;
    float *__restrict__ part = d_part + (((size_t)blockIdx.y * heads + h) * split + s) * (size_t)hd;
    for (int j = warp * 32 + lane; j < hd; j += nwarps * 32) {
        float a = 0.0f;
        // 预取 4 行 V 再按 i 递增顺序累加，浮点顺序不变，重叠访存延迟。
        // f16 缓存直接按 half 读再 cvt；q8_0/q4_0 仍走块解码。
        if (kv_kind < 0) {
            const float *__restrict__ vcol = d_vcache + (size_t)kvh * hd + j;
            int i = 0;
            for (; i + 3 < cnt; i += 4) {
                const float v0 = vcol[(size_t)(t0 + i + 0) * kv_dim];
                const float v1 = vcol[(size_t)(t0 + i + 1) * kv_dim];
                const float v2 = vcol[(size_t)(t0 + i + 2) * kv_dim];
                const float v3 = vcol[(size_t)(t0 + i + 3) * kv_dim];
                a = __fadd_rn(a, __fmul_rn(prob[i + 0], v0));
                a = __fadd_rn(a, __fmul_rn(prob[i + 1], v1));
                a = __fadd_rn(a, __fmul_rn(prob[i + 2], v2));
                a = __fadd_rn(a, __fmul_rn(prob[i + 3], v3));
            }
            for (; i < cnt; ++i)
                a = __fadd_rn(a, __fmul_rn(prob[i], vcol[(size_t)(t0 + i) * kv_dim]));
        } else if (kv_kind == 0) {
            // f16 缓存直接按 half 读并转 f32；实测单步（不做 4 路预取）比
            // 原标量块解码快 2.9x（微基准 27.35 → 9.48us），预取版反而更慢，
            // 交给 ptxas 排程即可。累加顺序保持 i 递增。
            const unsigned short *__restrict__ vcol =
                (const unsigned short *)vcache_b + (size_t)kvh * hd + j;
            for (int i = 0; i < cnt; ++i) {
                const float vv = __half2float(__ushort_as_half(vcol[(size_t)(t0 + i) * kv_dim]));
                a = __fadd_rn(a, __fmul_rn(prob[i], vv));
            }
        } else {
            const int base = kvh * hd + j;
            const int blk = base / 32;
            const int off = base % 32;
            int i = 0;
            for (; i + 3 < cnt; i += 4) {
                const float v0 = wk_kv_block_elem(vcache_b + (size_t)(t0 + i + 0) * row_b + (size_t)blk * stride, off, kv_kind);
                const float v1 = wk_kv_block_elem(vcache_b + (size_t)(t0 + i + 1) * row_b + (size_t)blk * stride, off, kv_kind);
                const float v2 = wk_kv_block_elem(vcache_b + (size_t)(t0 + i + 2) * row_b + (size_t)blk * stride, off, kv_kind);
                const float v3 = wk_kv_block_elem(vcache_b + (size_t)(t0 + i + 3) * row_b + (size_t)blk * stride, off, kv_kind);
                a = __fadd_rn(a, __fmul_rn(prob[i + 0], v0));
                a = __fadd_rn(a, __fmul_rn(prob[i + 1], v1));
                a = __fadd_rn(a, __fmul_rn(prob[i + 2], v2));
                a = __fadd_rn(a, __fmul_rn(prob[i + 3], v3));
            }
            for (; i < cnt; ++i) {
                const unsigned char *vrow = vcache_b + (size_t)(t0 + i) * row_b;
                const float vv = wk_kv_block_elem(vrow + (size_t)blk * stride, off, kv_kind);
                a = __fadd_rn(a, __fmul_rn(prob[i], vv));
            }
        }
        part[j] = a;
    }
}

extern "C" void *wk_func_attn_score_split_dyn(void) { return (void *)&wk_attn_score_split_kernel_dyn; }
extern "C" void *wk_func_attn_pv_split_dyn(void) { return (void *)&wk_attn_pv_split_kernel_dyn; }
extern "C" void *wk_func_attn_softmax_dyn(void) { return (void *)&wk_attn_softmax_kernel_dyn; }
extern "C" void *wk_func_attn_reduce(void) { return (void *)&wk_attn_reduce_kernel; }

// Four nodes, all with constant arguments: score-split, softmax, PV-split,
// reduce+gate.  `split` is a constant so the grid is fixed too.
extern "C" int wk_launch_attn_rows_split_dyn(
    const float *d_q, const float *d_gate, const float *d_kcache,
    const float *d_vcache, float *d_att, float *d_gout, float *d_part,
    const int *d_slot, int heads, int gqa, int hd, int kv_dim, float scale,
    int split, int kv_kind, int rows, void *stream)
{
    if (heads <= 0 || hd <= 0) return (int)cudaSuccess;
    if (d_slot == nullptr || d_part == nullptr) return (int)cudaErrorInvalidValue;
    if (split < 2) split = 2;
    if (split > WK_ATTN_SPLIT_MAX) split = WK_ATTN_SPLIT_MAX;
    if (kv_kind == 0 && hd == 256) {
        wk_attn_score_split_kernel_dyn_f16<<<dim3(heads * split, rows), 256, 0, (cudaStream_t)stream>>>(
            d_q, d_kcache, d_att, d_slot, heads, gqa, hd, kv_dim, scale, split, kv_kind);
    } else {
        wk_attn_score_split_kernel_dyn<<<dim3(heads * split, rows), 256, 0, (cudaStream_t)stream>>>(
            d_q, d_kcache, d_att, d_slot, heads, gqa, hd, kv_dim, scale, split, kv_kind);
    }
    int rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    wk_attn_softmax_kernel_dyn<<<dim3(heads, rows), 256, 0, (cudaStream_t)stream>>>(d_att, d_slot, heads);
    rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    wk_attn_pv_split_kernel_dyn<<<dim3(heads * split, rows), 256, 0, (cudaStream_t)stream>>>(
        d_vcache, d_part, d_att, d_slot, heads, gqa, hd, kv_dim, split, kv_kind);
    rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    const int total = rows * heads * hd;
    wk_attn_reduce_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        d_part, d_gate, d_gout, rows * heads, hd, split);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_attn_decode_split_dyn(
    const float *d_q, const float *d_gate, const float *d_kcache,
    const float *d_vcache, float *d_att, float *d_gout, float *d_part,
    const int *d_slot, int heads, int gqa, int hd, int kv_dim, float scale,
    int split, int kv_kind, void *stream)
{
    return wk_launch_attn_rows_split_dyn(d_q, d_gate, d_kcache, d_vcache, d_att, d_gout, d_part,
                                         d_slot, heads, gqa, hd, kv_dim, scale, split, kv_kind, 1, stream);
}

__global__ void wk_attn_score_split_kernel(
    const float *__restrict__ d_q,
    const float *__restrict__ d_kcache,
    float *__restrict__ d_att,
    int slot, int heads, int gqa, int hd, int kv_dim, float scale, int split, int kv_kind)
{
    const int h = blockIdx.x / split;
    const int s = blockIdx.x % split;
    const int tid = threadIdx.x;
    if (h >= heads) return;
    const int n = slot + 1;
    const int kvh = h / gqa;
    const float *__restrict__ qs = d_q + (size_t)h * hd;
    const unsigned char *kcache_b = (const unsigned char *)d_kcache;
    const size_t stride = (kv_kind == 0) ? 64 : (kv_kind == 1) ? 34 : 18;
    const size_t row_b = (size_t)(kv_dim / 32) * stride;
    const int warp = tid >> 5, lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int per = (n + split - 1) / split;
    const int t0 = s * per, t1 = min(n, t0 + per);
    float *__restrict__ mine = d_att + (size_t)h * (size_t)WK_ATTN_MAX_ROWS;
    for (int t = t0 + warp; t < t1; t += nwarps) {
        float acc = 0.0f;
        if (kv_kind < 0) {
            const float *__restrict__ ks = d_kcache + (size_t)t * kv_dim + (size_t)kvh * hd;
            for (int j = lane; j < hd; j += 32) acc = __fadd_rn(acc, __fmul_rn(qs[j], ks[j]));
        } else {
            const unsigned char *krow = kcache_b + (size_t)t * row_b;
            const int base = kvh * hd;
            for (int j = lane; j < hd; j += 32) {
                const unsigned char *blk = krow + ((size_t)((base + j) / 32)) * stride;
                acc = __fadd_rn(acc, __fmul_rn(qs[j], wk_kv_block_elem(blk, (base + j) % 32, kv_kind)));
            }
        }
        for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
        if (lane == 0) mine[t] = __fmul_rn(acc, scale);
    }
}
__global__ void wk_attn_softmax_kernel(float *__restrict__ d_att, int slot, int heads)
{
    const int h = blockIdx.x;
    if (h >= heads) return;
    const int n = slot + 1;
    float *__restrict__ a = d_att + (size_t)h * (size_t)WK_ATTN_MAX_ROWS;
    const int tid = threadIdx.x, nt = blockDim.x;
    __shared__ float s_max, s_sum;
    __shared__ float s_w[256];
    // Parallel max with the CPU's strict-> tie-free order: max is associative and
    // commutative on the max operation's operand choice here, so a tree is exact.
    float m = -CUDART_INF_F;
    for (int t = tid; t < n; t += nt) m = fmaxf(m, a[t]);
    s_w[tid] = m;
    __syncthreads();
    for (int st = nt / 2; st > 0; st >>= 1) {
        if (tid < st) s_w[tid] = fmaxf(s_w[tid], s_w[tid + st]);
        __syncthreads();
    }
    if (tid == 0) s_max = s_w[0];
    __syncthreads();
    for (int t = tid; t < n; t += nt) a[t] = expf(a[t] - s_max);
    __syncthreads();
    // The SUM must keep the CPU's serial index order -- a tree would re-associate
    // it and move the last bits of every probability.  Thread 0 walks the row;
    // `n` is a few hundred, so this is a few microseconds, not a bottleneck.
    if (tid == 0) {
        float sm = 0.0f;
        for (int t = 0; t < n; ++t) sm += a[t];
        s_sum = sm;
    }
    __syncthreads();
    for (int t = tid; t < n; t += nt) a[t] = a[t] / s_sum;
}
extern "C" void *wk_func_attn_score_split(void) { return (void *)&wk_attn_score_split_kernel; }

extern "C" int wk_launch_attn_decode_split2(const float *d_q, const float *d_gate,
                                             const float *d_kcache,
                                             const float *d_vcache, float *d_att,
                                             float *d_gout, float *d_part, int slot,
                                             int heads, int gqa, int hd, int kv_dim,
                                             float scale, int split, int kv_kind,
                                             void *stream)
{
    if (heads <= 0 || hd <= 0) return (int)cudaSuccess;
    const int n = slot + 1;
    if (n > WK_ATTN_MAX_ROWS) return cudaErrorInvalidValue;
    if (split < 1) split = 1;
    if (split > WK_ATTN_SPLIT_MAX) split = WK_ATTN_SPLIT_MAX;
    if (split > n) split = n;
    if (split == 1 || d_part == nullptr)
        return wk_launch_attn_decode_coal(d_q, d_gate, d_kcache, d_vcache, d_att,
                                           d_gout, slot, heads, gqa, hd, kv_dim,
                                           scale, kv_kind, stream);
    wk_attn_score_split_kernel<<<heads * split, 256, 0, (cudaStream_t)stream>>>(
        d_q, d_kcache, d_att, slot, heads, gqa, hd, kv_dim, scale, split, kv_kind);
    int rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    wk_attn_softmax_kernel<<<heads, 256, 0, (cudaStream_t)stream>>>(d_att, slot, heads);
    rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    wk_attn_decode_kernel_split<<<heads * split, 256, 0, (cudaStream_t)stream>>>(
        d_q, d_gate, d_kcache, d_vcache, d_att, d_gout, d_part, d_att, slot, heads,
        gqa, hd, kv_dim, scale, split, kv_kind);
    rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    const int total = heads * hd;
    wk_attn_reduce_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        d_part, d_gate, d_gout, heads, hd, split);
    return (int)cudaGetLastError();
}

// 每个头独立计算环形 KV 的相对偏置、带零值 sink 的 softmax 以及输出门。
__device__ static float relative_cache_value(const unsigned char *p, int i, int kind) {
    if (kind < 0)
        return ((const float *)p)[i];
    return wk_kv_block_elem(p + (i / 32) * wk_kv_stride(kind), i % 32, kind);
}
// 图中四个投影各自连续；旧的连续输入接口按同一行跨距引用四个字段。
struct RelativeInputs {
    const float *q, *rel, *sink, *gate;
    int q_stride, rel_stride, sink_stride;
};
// 按历史位置切块；每片保存局部最大值、指数和与未归一化的 V 加权和。
template<bool SPLIT>
__global__ static void relative_attention(const unsigned char *keys, const unsigned char *values,
                                          RelativeInputs inputs, const float *bias, float *dst,
                                          int base, int cap, int heads, int kv, int hd, int rd,
                                          int extent, int kind, const int *position = nullptr, int slots = 0) {
    extern __shared__ float scores[];
    const int h = blockIdx.x, kh = h / (heads / kv), warp = threadIdx.x / 32,
              lane = threadIdx.x % 32, row = blockIdx.z, pos = (position ? *position : base) + row;
    if (!slots) slots = cap;
    const float *q = inputs.q + (size_t)row * inputs.q_stride + h * hd;
    const float *rel = inputs.rel + (size_t)row * inputs.rel_stride + h * rd;
    const float *sink = inputs.sink + (size_t)row * inputs.sink_stride;
    const float *gate = inputs.gate + (size_t)row * inputs.q_stride + h * hd;
    const int history = min(pos + 1, cap), offset_t = SPLIT ? 32 * blockIdx.y : 0;
    const int used = SPLIT ? min(32, history - offset_t) : history;
    const int first = pos + 1 - history + offset_t;
    for (int t = warp; t < used; t += blockDim.x / 32) {
        const int distance = history - 1 - offset_t - t, offset = (((first + t) % slots) * kv + kh) * hd;
        float dot = 0, relative = 0;
        for (int j = lane; j < hd; j += 32)
            dot += q[j] * relative_cache_value(keys, offset + j, kind);
        if (distance < extent)
            for (int j = lane; j < rd; j += 32)
                relative += rel[j] * bias[distance * rd + j];
        for (int d = 16; d; d /= 2) {
            dot += __shfl_down_sync(0xffffffff, dot, d);
            relative += __shfl_down_sync(0xffffffff, relative, d);
        }
        if (!lane)
            scores[t] = dot * rsqrtf((float)hd) + relative;
    }
    __syncthreads();
    __shared__ float denom, peak;
    if (threadIdx.x == 0) {
        peak = blockIdx.y == 0 ? sink[h] : -CUDART_INF_F;
        for (int t = 0; t < used; ++t)
            peak = fmaxf(peak, scores[t]);
        denom = blockIdx.y == 0 ? expf(sink[h] - peak) : 0;
        for (int t = 0; t < used; ++t)
            denom += (scores[t] = expf(scores[t] - peak));
    }
    __syncthreads();
    if (SPLIT) {
        dst += ((row * heads + h) * gridDim.y + blockIdx.y) * (hd + 2);
        if (!threadIdx.x) { dst[hd] = peak; dst[hd+1] = denom; }
    } else dst += (row * heads + h) * hd;
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float sum = 0;
        for (int t = 0; t < used; ++t)
            sum += scores[t] *
                   relative_cache_value(values, (((first + t) % slots) * kv + kh) * hd + j, kind);
        dst[j] = SPLIT ? sum : sum / (denom * (1 + expf(-gate[j])));
    }
}
// 每个 warp 负责片内八个位置。各 lane 连读一个头的四个通道，
// 对 V 先在寄存器累加，再把四个 warp 的部分和写为一个分片。
static __global__ void relative_decode_f16(const __half *keys, const __half *values, RelativeInputs inputs,
        const float *bias, float *partial, const int *position, int cap, int heads, int kv, int extent, int slots) {
    const int h = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.z;
    inputs.q += (size_t)row * inputs.q_stride;
    inputs.rel += (size_t)row * inputs.rel_stride;
    inputs.sink += (size_t)row * inputs.sink_stride;
    const int pos = *position + row, history = min(pos + 1, cap), offset = 32 * blockIdx.y;
    const int used = min(32, history - offset);
    if (used <= 0) return;
    const int first = (pos + 1 - history + offset) % slots;
    const int kh = h / (heads / kv);
    const float *q = inputs.q + 128 * h;
    float query[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) query[j] = q[lane + 32 * j];
    const float rel = lane < 16 ? inputs.rel[h * 16 + lane] : 0;
    __shared__ float scores[32], mass, peak;
    __shared__ __align__(16) float parts[4][128];
    const __half *v = values + kh * 128;
    for (int t = warp; t < used; t += 4) {
        const int index = first + t, slot = index < slots ? index : index - slots;
        const __half *k = keys + ((size_t)slot * kv + kh) * 128;
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot += query[j] * __half2float(k[lane + 32 * j]);
        const int distance = history - offset - t - 1;
        float r = lane < 16 && distance < extent ? rel * bias[distance * 16 + lane] : 0;
        for (int d = 16; d; d >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, d);
            r += __shfl_down_sync(0xffffffff, r, d);
        }
        if (!lane) scores[t] = dot * rsqrtf(128.f) + r;
    }
    __syncthreads();
    if (!warp) {
        float score = lane < used ? scores[lane] : -CUDART_INF_F;
        float m = offset == 0 ? fmaxf(score, inputs.sink[h]) : score;
        for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        float w = expf(score - m);
        scores[lane] = w;
        for (int d = 16; d; d >>= 1) w += __shfl_down_sync(0xffffffff, w, d);
        if (!lane) { peak = m; mass = w + (offset == 0 ? expf(inputs.sink[h] - m) : 0); }
    }
    __syncthreads();
    float acc[4] = {};
    for (int t = warp; t < used; t += 4) {
        const int index = first + t, slot = index < slots ? index : index - slots;
        const uint2 bits = reinterpret_cast<const uint2 *>(v + (size_t)slot * kv * 128)[lane];
        const float w = scores[t];
        acc[0] += w * __half2float(__ushort_as_half(bits.x));
        acc[1] += w * __half2float(__ushort_as_half(bits.x >> 16));
        acc[2] += w * __half2float(__ushort_as_half(bits.y));
        acc[3] += w * __half2float(__ushort_as_half(bits.y >> 16));
    }
    reinterpret_cast<float4 *>(parts[warp])[lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    partial += (((size_t)row * heads + h) * gridDim.y + blockIdx.y) * 130;
    const int j = threadIdx.x;
    partial[j] = (parts[0][j] + parts[1][j]) + (parts[2][j] + parts[3][j]);
    if (!j) { partial[128] = peak; partial[129] = mass; }
}
template<bool Tiled, int TileRows = 16>
__global__ static void relative_attention_merge(const float *partial, RelativeInputs inputs,
                                                 float *dst, int heads, int hd, int splits,
                                                 const int *position = nullptr, int cap = 0) {
    const int h = blockIdx.x, row = blockIdx.y;
    partial += (row * heads + h) * splits * (hd + 2);
    const float *gate = inputs.gate + (size_t)row * inputs.q_stride + h * hd;
    if constexpr (Tiled) {
        // 每组 16 行共用首片起点；每行在自身位置截止。行跨距仍取完整的 splits。
        const int tile = row / TileRows * TileRows;
        const int start = max(0, *position + tile - cap + 1);
        splits = (*position + row - start) / 32 + 1;
        if (splits <= 32) {
            const int lane = threadIdx.x % 32;
            __shared__ float weights[32], normalizer;
            if (threadIdx.x < 32) {
                float local = -CUDART_INF_F, mass = 0;
                if (lane < splits) {
                    const float *slice = partial + lane * (hd + 2);
                    local = slice[hd];
                    mass = slice[hd + 1];
                }
                float peak = local;
                for (int delta = 16; delta; delta >>= 1)
                    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta));
                const float w = expf(local - peak);
                weights[lane] = w;
                float sum = w * mass;
                for (int delta = 16; delta; delta >>= 1)
                    sum += __shfl_down_sync(0xffffffff, sum, delta);
                if (lane == 0) normalizer = sum;
            }
            __syncthreads();
            const int j = threadIdx.x;
            float sum = 0;
            for (int t = 0; t < splits; ++t) sum += weights[t] * partial[t * (hd + 2) + j];
            dst[(row * heads + h) * hd + j] = sum / (normalizer * (1 + expf(-gate[j])));
            return;
        }
    }
    __shared__ float peak, denom;
    __shared__ float factors[128];
    if (threadIdx.x == 0) {
        peak = -CUDART_INF_F;
        for (int i = 0; i < splits; ++i)
            peak = fmaxf(peak, partial[i * (hd + 2) + hd]);
        denom = 0;
    }
    __syncthreads();
    // 分批暂存缩放系数，合并所需的共享内存与上下文长度无关。
    for (int base = 0; base < hd; base += blockDim.x) {
        const int j = base + threadIdx.x;
        float sum = 0;
        for (int first = 0; first < splits; first += blockDim.x) {
            const int i = first + threadIdx.x;
            if (i < splits)
                factors[threadIdx.x] = expf(partial[i * (hd + 2) + hd] - peak);
            __syncthreads();
            const int count = min((int)blockDim.x, splits - first);
            for (int t = 0; t < count; ++t) {
                const float *slice = partial + (first + t) * (hd + 2);
                if (j < hd) sum += factors[t] * slice[j];
                if (j == 0) denom += factors[t] * slice[hd + 1];
            }
            __syncthreads();
        }
        if (j < hd) dst[(row * heads + h) * hd + j] = sum / (denom * (1 + expf(-gate[j])));
    }
}
extern "C" int wk_relative_attention(const unsigned char *k, const unsigned char *v,
                                      const float *x, const float *bias, float *dst, float *partial,
                                      int pos, int rows, int cap, int heads, int kv, int hd, int rd,
                                      int extent, int kind) {
    const int stride = heads * (2 * hd + rd + 1);
    const RelativeInputs inputs{x, x + heads * hd, x + heads * (hd + rd),
                                x + heads * (hd + rd + 1), stride, stride, stride};
    const int used = min(pos + rows, cap);
    if (used <= 64) {
        relative_attention<false><<<dim3(heads,1,rows),128,used*sizeof(float)>>>(
            k,v,inputs,bias,dst,pos,cap,heads,kv,hd,rd,extent,kind);
    } else {
        const int splits = (used + 31) / 32;
        relative_attention<true><<<dim3(heads,splits,rows),128,32*sizeof(float)>>>(
            k,v,inputs,bias,partial,pos,cap,heads,kv,hd,rd,extent,kind);
        int rc = cudaGetLastError();
        if (rc) return rc;
        relative_attention_merge<false><<<dim3(heads,rows),128>>>(partial,inputs,dst,heads,hd,splits);
    }
    return cudaGetLastError();
}

#ifndef WK_CUDA_TURING
// 每个 warp 搬一行 128 维 KV，每个 lane 连读四个半精度值。
// 环形下标从当前片的起始槽递增，避免为每一行重复计算取模。
static __device__ __forceinline__ void load_relative_kv(const __half *src, float (*cache)[136],
        int first_slot, int slots, int valid, int kv, int head) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int t = warp; t < 32; t += 4) {
        float4 v = {};
        if (t < valid) {
            const int slot = first_slot + t;
            const size_t row = (size_t)(slot >= slots ? slot - slots : slot) * kv + head;
            const uint2 bits = reinterpret_cast<const uint2 *>(src + row * 128)[lane];
            const float2 lo = __half22float2(__half2(__ushort_as_half(bits.x), __ushort_as_half(bits.x >> 16)));
            const float2 hi = __half22float2(__half2(__ushort_as_half(bits.y), __ushort_as_half(bits.y >> 16)));
            v = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        reinterpret_cast<float4 *>(cache[t])[lane] = v;
    }
}

// 16 个相邻查询共享 32 个历史位置的 K、V。每行保存局部 softmax 的
// 最大值、分母与加权和，沿用逐行版本的跨片合并，并独立裁剪因果窗口。
static __global__ void relative_attention_tile(const __half *keys, const __half *values,
        RelativeInputs inputs, const float *bias, float *partial, const int *position,
        int cap, int heads, int kv, int extent, int slots, int tokens) {
    namespace wm = nvcuda::wmma;
    constexpr int D = 128, R = 16, Q = 16, K = 32, pitch = D + 8;
    __shared__ __align__(32) float qs[Q][pitch], cache[K][pitch], scores[Q][K];
    __shared__ float rel[Q][R], peak[Q], denom[Q];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int h = blockIdx.x, kh = h / (heads / kv), tile = blockIdx.z * Q;
    const int pos = *position + tile, start = max(0, pos - cap + 1) + blockIdx.y * K;
    const int count = min(Q, tokens - tile), latest = pos + count - 1;
    float *dst = partial + ((size_t)(tile * heads + h) * gridDim.y + blockIdx.y) * (D+2);
    const size_t dst_stride = (size_t)heads * gridDim.y * (D+2);
    // 归并按每行的因果终点取片，整片位于未来时无需写临时区。
    if (start > latest) return;
    for (int r = warp; r < Q; r += 4) {
        const size_t row = tile + min(r, count-1);
#pragma unroll
        for (int j = lane; j < D; j += 32) qs[r][j] = wm::__float_to_tf32(inputs.q[row * inputs.q_stride + h*D + j]);
        if (lane < R) rel[r][lane] = inputs.rel[row * inputs.rel_stride + h*R + lane];
    }
    const int first_slot = start % slots, valid = min(K, latest - start + 1);
    load_relative_kv(keys, cache, first_slot, slots, valid, kv, kh);
    __syncthreads();
    using A = wm::fragment<wm::matrix_a, 16, 16, 8, wm::precision::tf32, wm::row_major>;
    using B = wm::fragment<wm::matrix_b, 16, 16, 8, wm::precision::tf32, wm::col_major>;
    using Acc = wm::fragment<wm::accumulator, 16, 16, 8, float>;
    if (warp < 2) {
        Acc dot;
        wm::fill_fragment(dot, 0.f);
        for (int j = 0; j < D; j += 8) {
            A a; B b;
            wm::load_matrix_sync(a, &qs[0][j], pitch);
            wm::load_matrix_sync(b, &cache[warp*16][j], pitch);
            wm::mma_sync(dot, a, b, dot);
        }
        wm::store_matrix_sync(&scores[0][warp*16], dot, K, wm::mem_row_major);
    }
    __syncthreads();
    for (int r = warp; r < Q; r += 4) {
        const int dist = pos+r-start-lane;
        const bool live = r < count && dist >= 0 && dist < cap;
        float score = -CUDART_INF_F;
        if (live) {
            float delta = 0;
            if (dist < extent) {
#pragma unroll
                for (int j = 0; j < R; ++j) delta += rel[r][j] * bias[dist*R+j];
            }
            score = scores[r][lane] * rsqrtf(float(D)) + delta;
        }
        float sink = -CUDART_INF_F;
        if (blockIdx.y == 0 && r < count) sink = inputs.sink[(size_t)(tile+r)*inputs.sink_stride+h];
        float m = fmaxf(sink, score);
        for (int d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff,m,d));
        const float w = live ? expf(score-m) : 0;
        float sum = w;
        for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffff,sum,d);
        if (lane == 0) {
            peak[r] = m;
            denom[r] = sum + (blockIdx.y == 0 && r < count ? expf(sink-m) : 0);
        }
        scores[r][lane] = wm::__float_to_tf32(w);
    }
    load_relative_kv(values, cache, first_slot, slots, valid, kv, kh);
    __syncthreads();
    for (int j = warp*16; j < D; j += 64) {
        Acc weighted;
        wm::fill_fragment(weighted, 0.f);
        for (int t = 0; t < K; t += 8) {
            A a;
            wm::fragment<wm::matrix_b, 16, 16, 8, wm::precision::tf32, wm::row_major> b;
            wm::load_matrix_sync(a, &scores[0][t], K);
            wm::load_matrix_sync(b, &cache[t][j], pitch);
            wm::mma_sync(weighted, a, b, weighted);
        }
        wm::store_matrix_sync(&qs[0][j], weighted, pitch, wm::mem_row_major);
    }
    __syncthreads();
    for (int r = 0; r < count; ++r) {
        dst[r * dst_stride + tid] = qs[r][tid];
        if (tid < 2) dst[r * dst_stride + D + tid] = tid ? denom[r] : peak[r];
    }
}

#endif

extern "C" int wk_graph_relative(const unsigned char *k,const unsigned char *v,
        const float *q,const float *rel,const float *sink,const float *gate,
        const float *bias,float *out,float *partial,const int *pos,int cap,int h,int kv,int hd,int rd,int extent,int kind,int slots,int tokens,cudaStream_t s){
    const RelativeInputs inputs{q, rel, sink, gate, h * hd, h * rd, h};
    int splits=(cap+31)/32;
#ifndef WK_CUDA_TURING
    if (kind == 0 && hd == 128 && rd == 16 && tokens >= 16) {
        splits = (cap + 15 + 31) / 32;
        relative_attention_tile<<<dim3(h,splits,(tokens+15)/16),128,0,s>>>(
            (const __half *)k,(const __half *)v,inputs,bias,partial,pos,cap,h,kv,extent,slots,tokens);
        int rc = cudaGetLastError();
        if (rc) return rc;
        relative_attention_merge<true><<<dim3(h,tokens),128,0,s>>>(partial,inputs,out,h,hd,splits,pos,cap);
    } else
#endif
    {
        if (kind == 0 && hd == 128 && rd == 16) {
            relative_decode_f16<<<dim3(h,splits,tokens),128,0,s>>>((const __half *)k,(const __half *)v,inputs,bias,partial,pos,cap,h,kv,extent,slots);
            int rc = cudaGetLastError();
            if (rc) return rc;
            relative_attention_merge<true,1><<<dim3(h,tokens),128,0,s>>>(partial,inputs,out,h,hd,splits,pos,cap);
        } else {
            relative_attention<true><<<dim3(h,splits,tokens),128,32*sizeof(float),s>>>(k,v,inputs,bias,partial,0,cap,h,kv,hd,rd,extent,kind,pos,slots);
            relative_attention_merge<false><<<dim3(h,tokens),128,0,s>>>(partial,inputs,out,h,hd,splits);
        }
    }
    return cudaGetLastError();
}

// 双向块的每行共同读取已提交前缀和整块临时 KV，对应 dflash.cpp 的块掩码。
static __global__ void block_scores(const float *q,const float *k,const float *ck,float *scores,
        const int *pos,int cap,int window,int rows,int h,int kv,int hd){
    int r=blockIdx.z,head=blockIdx.y,start=max(0,*pos-window+1),past=*pos-start;
    int lane=threadIdx.x%32,t=blockIdx.x*4+threadIdx.x/32;
    if(t>=past+rows)return;
    const float *key=(t<past?ck+(size_t)(start+t)*kv*hd:k+(size_t)(t-past)*kv*hd)+(head/(h/kv))*hd;
    q+=(r*h+head)*hd;float sum=0;for(int j=lane;j<hd;j+=32)sum+=q[j]*key[j];
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane)scores[(size_t)(r*h+head)*(cap+rows)+t]=sum*rsqrtf(float(hd));
}
static __global__ void block_values(const float *v,const float *cv,float *out,float *scores,const int *pos,
        int cap,int window,int rows,int h,int kv,int hd){
    int r=blockIdx.y,head=blockIdx.x,start=max(0,*pos-window+1),past=*pos-start;
    scores += (size_t)(r * h + head) * (cap + rows);
    __shared__ float partial[128];
    const int lane = threadIdx.x;
    float peak = -CUDART_INF_F;
    for (int t = lane; t < past + rows; t += blockDim.x) peak = fmaxf(peak, scores[t]);
    partial[lane] = peak;
    for (int step = blockDim.x / 2; step; step >>= 1) {
        __syncthreads();
        if (lane < step) partial[lane] = fmaxf(partial[lane], partial[lane + step]);
    }
    __syncthreads();
    peak = partial[0];
    float mass = 0;
    for (int t = lane; t < past + rows; t += blockDim.x) {
        const float w = expf(scores[t] - peak);
        scores[t] = w;
        mass += w;
    }
    __syncthreads();
    partial[lane] = mass;
    for (int step = blockDim.x / 2; step; step >>= 1) {
        __syncthreads();
        if (lane < step) partial[lane] += partial[lane + step];
    }
    __syncthreads();for(int j=threadIdx.x;j<hd;j+=blockDim.x){float acc=0;for(int t=0;t<past+rows;++t){
        const float *value=t<past?cv+(size_t)(start+t)*kv*hd:v+(size_t)(t-past)*kv*hd;
        acc+=scores[t]*value[head/(h/kv)*hd+j];}out[(r*h+head)*hd+j]=acc/partial[0];}
}
extern "C" int wk_graph_block_attn(const float *q,const float *k,const float *v,const float *ck,const float *cv,
        float *out,float *scores,const int *pos,int cap,int window,int rows,int h,int kv,int hd,cudaStream_t s){
    block_scores<<<dim3((min(cap,window)+rows+3)/4,h,rows),128,0,s>>>(q,k,ck,scores,pos,cap,window,rows,h,kv,hd);
    block_values<<<dim3(h,rows),128,0,s>>>(v,cv,out,scores,pos,cap,window,rows,h,kv,hd);return cudaGetLastError();
}

// 已选完整池之后接当前未满池的可见前缀。K/V 的物理行布局与普通注意力相同。
static __device__ float indexed_kv(const float *p, size_t i, int kind) {
    if (kind < 0)
        return p[i];
    if (!kind)
        return __half2float(((const half *)p)[i]);
    return wk_kv_block_elem((const unsigned char *)p + i / 32 * wk_kv_stride(kind), i % 32, kind);
}
static __device__ int pool_row(int j, const int *ids, int pools, int keep, int ratio) {
    if (!ids)
        return j;
    return j < keep * ratio ? ids[j / ratio] * ratio + j % ratio : pools * ratio + j - keep * ratio;
}
template<bool Split>
static __global__ void indexed_causal(const float *q, const float *gate, const float *k, const float *v,
                                      float *out, const int *ids, const int *pos, int h, int kv, int dim,
                                      int ratio, int budget, int kind) {
    int t = blockIdx.z, head = blockIdx.x, n = *pos + t + 1, pools = n / ratio,
        keep = min(budget / ratio, pools), visible = keep * ratio + n % ratio;
    q += ((size_t)t * h + head) * dim;
    gate += ((size_t)t * h + head) * dim;
    if constexpr (Split) out += (((size_t)t * h + head) * gridDim.y + blockIdx.y) * (dim + 2);
    else out += ((size_t)t * h + head) * dim;
    if (ids)
        ids += (size_t)t * (budget / ratio);
    // 按可见位置等分，最后的未满池仍使用同一个逻辑行号映射。
    const int first = visible * blockIdx.y / gridDim.y;
    const int used = visible * (blockIdx.y + 1) / gridDim.y - first;
    extern __shared__ float prob[];
    int lane = threadIdx.x % 32, kh = head / (h / kv);
    for (int j = threadIdx.x / 32; j < used; j += 4) {
        size_t off = ((size_t)pool_row(first + j, ids, pools, keep, ratio) * kv + kh) * dim;
        float sum = 0;
        for (int i = lane; i < dim; i += 32)
            sum += q[i] * indexed_kv(k, off + i, kind);
        for (int d = 16; d; d >>= 1)
            sum += __shfl_down_sync(~0u, sum, d);
        if (!lane)
            prob[j] = sum * rsqrtf(float(dim));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float peak = -CUDART_INF_F, sum = 0;
        for (int j = 0; j < used; ++j)
            peak = fmaxf(peak, prob[j]);
        for (int j = 0; j < used; ++j)
            sum += prob[j] = expf(prob[j] - peak);
        if constexpr (Split) {
            out[dim] = peak;
            out[dim + 1] = sum;
        } else prob[used] = 1.f / sum;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += 128) {
        float sum = 0;
        for (int j = 0; j < used; ++j) {
            size_t off = ((size_t)pool_row(first + j, ids, pools, keep, ratio) * kv + kh) * dim;
            sum += prob[j] * indexed_kv(v, off + i, kind);
        }
        if constexpr (Split) out[i] = sum;
        else out[i] = sum * prob[used] / (1.f + expf(-gate[i]));
    }
}
// 256 通道的半精度缓存按相邻通道成对读取，每个分片共享一次池索引转换。
template<int Heads, int Slice = 64>
static __global__ void indexed_half256(const float *q, const half2 *k, const half2 *v, float *out,
                                      const int *ids, const int *pos, int h, int kv, int budget) {
    const int t = blockIdx.z, head = blockIdx.x * Heads, n = *pos + t + 1;
    const int pools = n / 4, keep = min(budget / 4, pools), visible = keep * 4 + n % 4;
    const int first = visible * blockIdx.y / gridDim.y;
    const int used = visible * (blockIdx.y + 1) / gridDim.y - first;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int kh = head / (h / kv);
    __shared__ int physical[Slice];
    __shared__ float prob[Heads][Slice];
    q += ((size_t)t * h + head) * 256;
    out += (((size_t)t * h + head) * gridDim.y + blockIdx.y) * 258;
    const int stride = gridDim.y * 258;
    for (int j = tid; j < used; j += blockDim.x)
        physical[j] = pool_row(first + j, ids + (size_t)t * (budget / 4), pools, keep, 4);
    __syncthreads();
    float2 query[Heads][4];
    for (int r = 0; r < Heads; ++r) for (int i = 0; i < 4; ++i)
        query[r][i] = reinterpret_cast<const float2 *>(q)[r * 128 + lane + i * 32];
    for (int j = warp; j < used; j += 4) {
        const half2 *key = k + ((size_t)physical[j] * kv + kh) * 128;
        float sum[Heads] = {};
        for (int i = 0; i < 4; ++i) {
            const float2 val = __half22float2(key[lane + i * 32]);
            for (int r = 0; r < Heads; ++r) {
                sum[r] = fmaf(query[r][i].x, val.x, sum[r]);
                sum[r] = fmaf(query[r][i].y, val.y, sum[r]);
            }
        }
        for (int r = 0; r < Heads; ++r) {
            for (int d = 16; d; d >>= 1) sum[r] += __shfl_down_sync(~0u, sum[r], d);
            if (!lane) prob[r][j] = sum[r] / 16.f;
        }
    }
    __syncthreads();
    if (warp < Heads) {
        float peak = -CUDART_INF_F;
        for (int j = lane; j < used; j += 32) peak = fmaxf(peak, prob[warp][j]);
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
        float mass = 0;
        for (int j = lane; j < used; j += 32) mass += prob[warp][j] = expf(prob[warp][j] - peak);
        for (int d = 16; d; d >>= 1) mass += __shfl_down_sync(~0u, mass, d);
        if (!lane) { out[warp * stride + 256] = peak; out[warp * stride + 257] = mass; }
    }
    __syncthreads();
    float2 sum[Heads] = {};
    for (int j = 0; j < used; ++j) {
        const float2 val = __half22float2(v[((size_t)physical[j] * kv + kh) * 128 + tid]);
        for (int r = 0; r < Heads; ++r) {
            sum[r].x = fmaf(prob[r][j], val.x, sum[r].x);
            sum[r].y = fmaf(prob[r][j], val.y, sum[r].y);
        }
    }
    for (int r = 0; r < Heads; ++r) reinterpret_cast<float2 *>(out + r * stride)[tid] = sum[r];
}
#ifndef WK_CUDA_TURING
// ---- 稀疏注意力的 tensor-core 版本（h = 16 个查询头、kv = 2、dim = 256、fp16 KV）----
// 一个 block 处理 1 个查询行 × 16 个头 × 一个分片内的连续一段位置，按 PT 个位置一个 tile 做在线 softmax
// （flash-attention 形式），QK 与 PV 都用 mma.sync.m16n8k16.f16：
//   QK：S[pos][head] = Σ_dim K[pos][dim] · Q[head][dim]   （m = 位置，n = 头，k = 通道）
//   PV：O^T[dim][head] = Σ_pos V^T[dim][pos] · P^T[pos][head]
// K/V 按池索引搬进共享内存，Q 转成 fp16 放共享内存，P（softmax 概率）以 fp16 经共享内存转置给 PV。
// 行内 16 字节块按行号 XOR 扰动，避免 ldmatrix 的 8 行落在同一组存储体。
// 分片输出布局与 indexed_half256 相同：[((t*h + head)*splits + split)*258] = 256 个值 + peak + mass。
// 精度：Q 与 P 是 fp16（与 llama.cpp 的 fattn-mma-f16 同级），K/V 本来就是 fp16，累加全部在 f32。
// ldmatrix 的地址用 64 位通用指针（与本目录 mma.cuh 的 load_ldmatrix 一致）：CUDA 13 / sm_89 下
// 把 __cvta_generic_to_shared 截成 32 位传入会报 illegal memory access（最小探针实证）。
__device__ __forceinline__ void attn_mma16816(float *d, const unsigned int *a, unsigned int b0, unsigned int b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 8x8 矩阵 × 4：寄存器顺序 = (行 0-7, 块 c) (行 8-15, c) (行 0-7, c+8) (行 8-15, c+8)，TRANS 时每个矩阵转置。
template <bool TRANS>
__device__ __forceinline__ void attn_ldsm4(const half *p, unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3) {
    if constexpr (TRANS)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(p) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(p) : "memory");
}
__device__ __forceinline__ void attn_ldsm2(const half *p, unsigned int &r0, unsigned int &r1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "l"(p) : "memory");
}
// 一个 warp 完成一个 KV 头及其八个查询头的整片 QK、在线 softmax 和 PV。
// 大批次的查询行本身即可提供并行度，峰值、质量与输出片段均可留在寄存器中。
// KVKIND = 0 直接搬 fp16；KVKIND = 1 把 q8_0 块解成 fp16 后填入同一 swizzle
// 共享瓦片，让 q8 KV 复用 tensor-core 路径而不是走逐元素标量内核。
template <int KVKIND>
static __device__ __forceinline__ void stage_kv_row(half *tile, const void *src, int row, int kv,
                                                    int kv_head, int p, int lane) {
    uint4 val;
    if constexpr (KVKIND == 0) {
        const auto *in = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const half2 *>(src) + ((size_t)row * kv + kv_head) * 128);
        val = in[lane];
    } else {
        const unsigned char *base = reinterpret_cast<const unsigned char *>(src) +
                                    ((size_t)row * kv + kv_head) * 8 * 34;
        const unsigned char *blk = base + (lane >> 2) * 34;
        const float d = wk_kv_f16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const unsigned char *qs = blk + 2 + (lane & 3) * 8;
        unsigned w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half2 h = __floats2half2_rn(d * (float)(signed char)qs[2 * j],
                                              d * (float)(signed char)qs[2 * j + 1]);
            w[j] = *reinterpret_cast<const unsigned *>(&h);
        }
        val = make_uint4(w[0], w[1], w[2], w[3]);
    }
    reinterpret_cast<uint4 *>(tile + p * 256)[lane ^ (p % 8)] = val;
}

template <int KVKIND>
static __device__ __forceinline__ void stage_indexed_rows(half *tile, const void *src,
                                                          int physical, int kv, int kv_head, int lane) {
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int row = __shfl_sync(~0u, physical, p);
        stage_kv_row<KVKIND>(tile, src, row, kv, kv_head, p, lane);
    }
    __syncwarp();
}

template <int KVKIND>
static __global__ void indexed_mma_warp(const float *q, const void *k, const void *v, float *out,
                                        const int *ids, const int *pos, int h, int kv, int budget) {
    const int t = blockIdx.z, n = *pos + t + 1;
    const int pools = n / 4, keep = min(budget / 4, pools), visible = ids ? 4 * keep + n % 4 : n;
    const int first = visible * blockIdx.y / gridDim.y, end = visible * (blockIdx.y + 1) / gridDim.y;
    const int heads_per_kv = h / kv, tiles_per_kv = (heads_per_kv + 7) / 8;
    const int kh = blockIdx.x / tiles_per_kv, base = kh * heads_per_kv + (blockIdx.x % tiles_per_kv) * 8;
    const int valid = min(8, heads_per_kv - (blockIdx.x % tiles_per_kv) * 8);
    const int lane = threadIdx.x, group = lane / 4, col = lane % 4;
    __shared__ __align__(16) half tile[16 * 256], prob[8][16];
    if (ids) ids += (size_t)t * (budget / 4);
    q += ((size_t)t * h + base + (group < valid ? group : 0)) * 256;
    unsigned query[16][2];
#pragma unroll
    for (int z = 0; z < 16; ++z) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 pair = *reinterpret_cast<const float2 *>(q + z * 16 + i * 8 + col * 2);
            const half2 packed = __floats2half2_rn(pair.x, pair.y);
            query[z][i] = *reinterpret_cast<const unsigned *>(&packed);
        }
    }
    float acc[16][4] = {}, peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, mass[2] = {};
    for (int j = first; j < end; j += 16) {
        const int count = min(16, end - j);
        const int physical = lane < count ? (ids ? pool_row(j + lane, ids, pools, keep, 4) : j + lane) : 0;
        stage_indexed_rows<KVKIND>(tile, k, physical, kv, kh, lane);
        float score[4] = {};
        const int p = lane % 16;
#pragma unroll
        for (int z = 0; z < 16; ++z) {
            unsigned a[4];
            const int chunk = (2 * z + lane / 16) ^ (p % 8);
            attn_ldsm4<false>(tile + p * 256 + chunk * 8, a[0], a[1], a[2], a[3]);
            attn_mma16816(score, a, query[z][0], query[z][1]);
        }
        __syncwarp();
        stage_indexed_rows<KVKIND>(tile, v, physical, kv, kh, lane);
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float lo = group < count ? score[h] * 0.0625f : -CUDART_INF_F;
            const float hi = group + 8 < count ? score[h + 2] * 0.0625f : -CUDART_INF_F;
            float pk = fmaxf(peak[h], fmaxf(lo, hi));
#pragma unroll
            for (int d = 4; d < 32; d *= 2) pk = fmaxf(pk, __shfl_xor_sync(~0u, pk, d));
            alpha[h] = pk == -CUDART_INF_F ? 0.f : __expf(peak[h] - pk);
            const float a = pk == -CUDART_INF_F ? 0.f : __expf(lo - pk);
            const float b = pk == -CUDART_INF_F ? 0.f : __expf(hi - pk);
            float sum = a + b;
#pragma unroll
            for (int d = 4; d < 32; d *= 2) sum += __shfl_xor_sync(~0u, sum, d);
            mass[h] = mass[h] * alpha[h] + sum;
            peak[h] = pk;
            // QK 的片段按位置排，PV 的右操作数需要按头排。
            prob[2 * col + h][group] = __float2half_rn(a);
            prob[2 * col + h][group + 8] = __float2half_rn(b);
        }
        __syncwarp();
        const auto *b = reinterpret_cast<const unsigned *>(prob[group]);
        const unsigned b0 = b[col], b1 = b[col + 4];
#pragma unroll
        for (int z = 0; z < 16; ++z) {
            unsigned a[4];
            const int chunk = (2 * z + lane / 16) ^ (p % 8);
            attn_ldsm4<true>(tile + p * 256 + chunk * 8, a[0], a[2], a[1], a[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[z][i] *= alpha[i % 2];
            attn_mma16816(acc[z], a, b0, b1);
        }
        __syncwarp();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (2 * col + j >= valid) continue;
        const int head = base + 2 * col + j;
        float *dst = out + ((((size_t)t * h + head) * gridDim.y + blockIdx.y) * 258);
#pragma unroll
        for (int z = 0; z < 16; ++z) {
            dst[z * 16 + group] = acc[z][j];
            dst[z * 16 + group + 8] = acc[z][j + 2];
        }
        if (group == 0) { dst[256] = peak[j]; dst[257] = mass[j]; }
    }
}

// 同一 KV 头的两个 8 头查询块放在同一 CTA（64 线程）里：共享同一份 K/V 共享内存
// 瓦片，K/V 全局读取减半，块占用从单 warp 共享限制的 11 warp/SM 提升到约 22。
// 两个 warp 必须一起经过每个 __syncthreads()，因此即使某个尾块有效头数为 0
// 也照常参与搬运，只在写回时屏蔽。
template <int KVKIND>
static __global__ void indexed_mma_pair(const float *q, const void *k, const void *v, float *out,
                                        const int *ids, const int *pos, int h, int kv, int budget) {
    const int t = blockIdx.z, n = *pos + t + 1;
    const int pools = n / 4, keep = min(budget / 4, pools), visible = ids ? 4 * keep + n % 4 : n;
    const int first = visible * blockIdx.y / gridDim.y, end = visible * (blockIdx.y + 1) / gridDim.y;
    const int heads_per_kv = h / kv, tiles_per_kv = (heads_per_kv + 7) / 8;
    const int pairs = (tiles_per_kv + 1) / 2;
    const int kh = blockIdx.x / pairs;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane / 4, col = lane % 4;
    const int tile_in_kv = (blockIdx.x % pairs) * 2 + warp;
    const int valid = tile_in_kv < tiles_per_kv ? min(8, heads_per_kv - tile_in_kv * 8) : 0;
    const int base = tile_in_kv < tiles_per_kv ? kh * heads_per_kv + tile_in_kv * 8 : kh * heads_per_kv;
    __shared__ __align__(16) half tile_k[16 * 256], tile_v[16 * 256], prob[2][8][16];
    if (ids) ids += (size_t)t * (budget / 4);
    q += ((size_t)t * h + base + (group < valid ? group : 0)) * 256;
    unsigned query[16][2];
#pragma unroll
    for (int z = 0; z < 16; ++z) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 pair = *reinterpret_cast<const float2 *>(q + z * 16 + i * 8 + col * 2);
            const half2 packed = __floats2half2_rn(pair.x, pair.y);
            query[z][i] = *reinterpret_cast<const unsigned *>(&packed);
        }
    }
    float acc[16][4] = {}, peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, mass[2] = {};
    for (int j = first; j < end; j += 16) {
        const int count = min(16, end - j);
        int phys_lane = 0;
        if (lane < 16 && lane < count)
            phys_lane = ids ? pool_row(j + lane, ids, pools, keep, 4) : j + lane;
        // 两个 warp 各搬 8 行，lane 负责该行 32 个 uint4 中的一个；K/V 分开放进
        // 两块共享瓦片后可以一次搬完、整轮只保留两次块屏障。
        auto stage = [&](const void *src, half *tile) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int p = warp * 8 + r;
                const int row = __shfl_sync(~0u, phys_lane, p);
                stage_kv_row<KVKIND>(tile, src, row, kv, kh, p, lane);
            }
        };
        stage(k, tile_k);
        stage(v, tile_v);
        __syncthreads();
        float score[4] = {};
        const int p = lane % 16;
#pragma unroll
        for (int z = 0; z < 16; ++z) {
            unsigned a[4];
            const int chunk = (2 * z + lane / 16) ^ (p % 8);
            attn_ldsm4<false>(tile_k + p * 256 + chunk * 8, a[0], a[1], a[2], a[3]);
            attn_mma16816(score, a, query[z][0], query[z][1]);
        }
        float alpha[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const float lo = group < count ? score[hh] * 0.0625f : -CUDART_INF_F;
            const float hi = group + 8 < count ? score[hh + 2] * 0.0625f : -CUDART_INF_F;
            float pk = fmaxf(peak[hh], fmaxf(lo, hi));
#pragma unroll
            for (int d = 4; d < 32; d *= 2) pk = fmaxf(pk, __shfl_xor_sync(~0u, pk, d));
            alpha[hh] = pk == -CUDART_INF_F ? 0.f : __expf(peak[hh] - pk);
            const float a = pk == -CUDART_INF_F ? 0.f : __expf(lo - pk);
            const float b = pk == -CUDART_INF_F ? 0.f : __expf(hi - pk);
            float sum = a + b;
#pragma unroll
            for (int d = 4; d < 32; d *= 2) sum += __shfl_xor_sync(~0u, sum, d);
            mass[hh] = mass[hh] * alpha[hh] + sum;
            peak[hh] = pk;
            prob[warp][2 * col + hh][group] = __float2half_rn(a);
            prob[warp][2 * col + hh][group + 8] = __float2half_rn(b);
        }
        __syncwarp();
        const auto *b = reinterpret_cast<const unsigned *>(prob[warp][group]);
        const unsigned b0 = b[col], b1 = b[col + 4];
#pragma unroll
        for (int z = 0; z < 16; ++z) {
            unsigned a[4];
            const int chunk = (2 * z + lane / 16) ^ (p % 8);
            attn_ldsm4<true>(tile_v + p * 256 + chunk * 8, a[0], a[2], a[1], a[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[z][i] *= alpha[i % 2];
            attn_mma16816(acc[z], a, b0, b1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (2 * col + j >= valid) continue;
        const int head = base + 2 * col + j;
        float *dst = out + ((((size_t)t * h + head) * gridDim.y + blockIdx.y) * 258);
#pragma unroll
        for (int z = 0; z < 16; ++z) {
            dst[z * 16 + group] = acc[z][j];
            dst[z * 16 + group + 8] = acc[z][j + 2];
        }
        if (group == 0) { dst[256] = peak[j]; dst[257] = mass[j]; }
    }
}

template <int PT>
static __global__ void __launch_bounds__(256) indexed_mma(const float *q, const half2 *k, const half2 *v, float *out,
                                                          const int *ids, const int *pos, int h, int kv, int budget) {
    constexpr int PROW = 64; // sP 每头 64 个位置（PT ≤ 32 时按 8 位置一行做 XOR 扰动）
    static_assert(PT == 16 || PT == 32, "PT 只支持 16 / 32");
    const int t = blockIdx.z, n = *pos + t + 1;
    const int pools = n / 4, keep = min(budget / 4, pools), visible = keep * 4 + n % 4;
    const int first = visible * blockIdx.y / gridDim.y;
    const int used = visible * (blockIdx.y + 1) / gridDim.y - first;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, g = lane / 4, c = lane % 4;
    extern __shared__ __align__(16) unsigned char smem[];
    half *sK = reinterpret_cast<half *>(smem), *sV = sK + PT * 512, *sQ = sV + PT * 512, *sP = sQ + 16 * 256;
    int *sPhys = reinterpret_cast<int *>(sP + 16 * PROW);
    float *sMax = reinterpret_cast<float *>(sPhys + PT), *sSum = sMax + 32,
          *sAlpha = sSum + 32, *sPeak = sAlpha + 16, *sMass = sPeak + 16;
    q += (size_t)t * h * 256;
    out += ((size_t)t * h) * gridDim.y * 258 + blockIdx.y * 258;
    const int stride = gridDim.y * 258;
    ids += (size_t)t * (budget / 4);
    // Q → sQ（fp16）：每线程 2 个 16 字节块。
    for (int i = tid; i < 512; i += 256) {
        const int head = i / 32, d8 = i % 32;
        const float4 *src = reinterpret_cast<const float4 *>(q + head * 256 + d8 * 8);
        const float4 a = src[0], b = src[1];
        const __half2 x = __floats2half2_rn(a.x, a.y), y = __floats2half2_rn(a.z, a.w),
                      z = __floats2half2_rn(b.x, b.y), w = __floats2half2_rn(b.z, b.w);
        *reinterpret_cast<uint4 *>(&sQ[head * 256 + (d8 ^ (head & 7)) * 8]) =
            make_uint4(*(const unsigned int *)&x, *(const unsigned int *)&y, *(const unsigned int *)&z, *(const unsigned int *)&w);
    }
    if (tid < 16) { sPeak[tid] = -CUDART_INF_F; sMass[tid] = 0.f; }
    __syncthreads();
    float o[4][4] = {}, s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    // PV：8 个 warp，每个负责 (KV 组, 64 个通道 = 4 个 16 维 mma tile)
    const int grp = warp / 4, db = (warp % 4) * 64;
    for (int j0 = 0; j0 < used; j0 += PT) {
        const int cnt = min(PT, used - j0);
        __syncthreads(); // 上一 tile 的 K/V 读完才能覆盖
        if (tid < PT) sPhys[tid] = tid < cnt ? pool_row(first + j0 + tid, ids, pools, keep, 4) : 0;
        __syncthreads();
        for (int i = tid; i < PT * 64; i += 256) {
            const int p = i / 64, kh = (i / 32) % 2, d8 = i % 32;
            const int row = sPhys[p], chunk = (d8 ^ (p & 7)) * 8;
            *reinterpret_cast<uint4 *>(&sK[(p * 2 + kh) * 256 + chunk]) =
                *reinterpret_cast<const uint4 *>(k + ((size_t)row * kv + kh) * 128 + d8 * 4);
            *reinterpret_cast<uint4 *>(&sV[(p * 2 + kh) * 256 + chunk]) =
                *reinterpret_cast<const uint4 *>(v + ((size_t)row * kv + kh) * 128 + d8 * 4);
        }
        __syncthreads();
        // ---- QK：warp 0 / 1 各做一个 (KV 组, 16 位置) 块；PT=32 时 warp 2 / 3 做后 16 个位置 ----
        if (warp < 2 * (PT / 16)) {
            const int kg = warp % 2, p0 = (warp / 2) * 16;
            const int p = p0 + lane % 16;
            float ss[4] = {};
#pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                unsigned int a[4], b[2];
                attn_ldsm4<false>(&sK[(p * 2 + kg) * 256 + ((kk / 8 + lane / 16) ^ (p & 7)) * 8], a[0], a[1], a[2], a[3]);
                const int head = kg * 8 + lane % 8;
                attn_ldsm2(&sQ[head * 256 + ((kk / 8 + lane / 8) ^ (head & 7)) * 8], b[0], b[1]);
                attn_mma16816(ss, a, b[0], b[1]);
            }
            // ss = S[pos][head]：s0 = S[p0+g][2c]，s1 = S[p0+g][2c+1]，s2 = S[p0+g+8][2c]，s3 = S[p0+g+8][2c+1]
            s0 = p0 + g < cnt ? ss[0] * 0.0625f : -CUDART_INF_F;
            s1 = p0 + g < cnt ? ss[1] * 0.0625f : -CUDART_INF_F;
            s2 = p0 + g + 8 < cnt ? ss[2] * 0.0625f : -CUDART_INF_F;
            s3 = p0 + g + 8 < cnt ? ss[3] * 0.0625f : -CUDART_INF_F;
            float m0 = fmaxf(s0, s2), m1 = fmaxf(s1, s3);
            m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 4)); m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 8));
            m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, 16));
            m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 4)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 8));
            m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, 16));
            if (!g) { sMax[(warp / 2) * 16 + kg * 8 + 2 * c] = m0; sMax[(warp / 2) * 16 + kg * 8 + 2 * c + 1] = m1; }
        }
        __syncthreads();
        if (warp < 2 * (PT / 16)) {
            const int kg = warp % 2, sub = warp / 2, p0 = sub * 16;
            float pk0 = sPeak[kg * 8 + 2 * c], pk1 = sPeak[kg * 8 + 2 * c + 1];
#pragma unroll
            for (int u = 0; u < PT / 16; ++u) {
                pk0 = fmaxf(pk0, sMax[u * 16 + kg * 8 + 2 * c]);
                pk1 = fmaxf(pk1, sMax[u * 16 + kg * 8 + 2 * c + 1]);
            }
            // 新峰值为 -inf（本 tile 没有可见位置且之前也没有）时取 0，避免 inf-inf。
            const float al0 = pk0 == -CUDART_INF_F ? 0.f : __expf(sPeak[kg * 8 + 2 * c] - pk0);
            const float al1 = pk1 == -CUDART_INF_F ? 0.f : __expf(sPeak[kg * 8 + 2 * c + 1] - pk1);
            const float e0 = pk0 == -CUDART_INF_F ? 0.f : __expf(s0 - pk0);
            const float e1 = pk1 == -CUDART_INF_F ? 0.f : __expf(s1 - pk1);
            const float e2 = pk0 == -CUDART_INF_F ? 0.f : __expf(s2 - pk0);
            const float e3 = pk1 == -CUDART_INF_F ? 0.f : __expf(s3 - pk1);
            const int h0 = kg * 8 + 2 * c, h1 = h0 + 1, pa = p0 + g, pb = pa + 8;
            sP[h0 * PROW + ((pa >> 3) ^ (h0 & 7)) * 8 + (pa & 7)] = __float2half(e0);
            sP[h1 * PROW + ((pa >> 3) ^ (h1 & 7)) * 8 + (pa & 7)] = __float2half(e1);
            sP[h0 * PROW + ((pb >> 3) ^ (h0 & 7)) * 8 + (pb & 7)] = __float2half(e2);
            sP[h1 * PROW + ((pb >> 3) ^ (h1 & 7)) * 8 + (pb & 7)] = __float2half(e3);
            float r0 = e0 + e2, r1 = e1 + e3;
            r0 += __shfl_xor_sync(~0u, r0, 4); r0 += __shfl_xor_sync(~0u, r0, 8); r0 += __shfl_xor_sync(~0u, r0, 16);
            r1 += __shfl_xor_sync(~0u, r1, 4); r1 += __shfl_xor_sync(~0u, r1, 8); r1 += __shfl_xor_sync(~0u, r1, 16);
            if (!g) {
                sSum[sub * 16 + kg * 8 + 2 * c] = r0; sSum[sub * 16 + kg * 8 + 2 * c + 1] = r1;
                sAlpha[kg * 8 + 2 * c] = al0; sAlpha[kg * 8 + 2 * c + 1] = al1;
            }
        }
        __syncthreads();
        if (tid < 16) {
            float pk = sPeak[tid], ms = 0.f;
#pragma unroll
            for (int u = 0; u < PT / 16; ++u) { pk = fmaxf(pk, sMax[u * 16 + tid]); ms += sSum[u * 16 + tid]; }
            sPeak[tid] = pk;
            sMass[tid] = sMass[tid] * sAlpha[tid] + ms;
        }
        // ---- PV：A = V^T（ldmatrix.trans），B = P^T（sP 按头存放，按 [pos][head] 列主序读出） ----
        const float al0 = sAlpha[grp * 8 + 2 * c], al1 = sAlpha[grp * 8 + 2 * c + 1];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al1; o[dt][2] *= al0; o[dt][3] *= al1;
        }
#pragma unroll
        for (int kk = 0; kk < PT; kk += 16) {
            unsigned int b[2];
            const int head = grp * 8 + lane % 8;
            attn_ldsm2(&sP[head * PROW + (((kk >> 3) + lane / 8) ^ (head & 7)) * 8], b[0], b[1]);
            const int p = kk + lane % 16;
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                unsigned int a[4];
                const int d8 = db / 8 + dt * 2 + lane / 16;
                attn_ldsm4<true>(&sV[(p * 2 + grp) * 256 + ((d8 ^ (p & 7)) * 8)], a[0], a[2], a[1], a[3]);
                attn_mma16816(o[dt], a, b[0], b[1]);
            }
        }
    }
    // o[dt] = O^T[dim][head]：o0 = O[head 2c][dim g]，o1 = O[head 2c+1][dim g]，o2/o3 = dim g+8。
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int h0 = grp * 8 + 2 * c, d = db + dt * 16 + g;
        out[h0 * stride + d] = o[dt][0];
        out[(h0 + 1) * stride + d] = o[dt][1];
        out[h0 * stride + d + 8] = o[dt][2];
        out[(h0 + 1) * stride + d + 8] = o[dt][3];
    }
    __syncthreads();
    if (tid < 16) { out[tid * stride + 256] = sPeak[tid]; out[tid * stride + 257] = sMass[tid]; }
}
// 动态共享内存：K/V 各 PT*2*256 个 half，Q 16*256，P 16*64，再加 PT 个物理行号、
// sMax/sSum 各 32 个 float（PT=32 时两个位置子块）、sAlpha/sPeak/sMass 各 16 个 float。
template <int PT>
static int launch_indexed_mma(const float *q, const half2 *k, const half2 *v, float *partial, const int *ids, const int *pos,
                              int h, int kv, int budget, int splits, int rows, cudaStream_t st) {
    const size_t bytes = (size_t)(PT * 1024 + 16 * 256 + 16 * 64) * 2 + (PT + 112) * 4 + 64;
    static bool done = false;
    if (!done) {
        cudaError_t rc = cudaFuncSetAttribute(indexed_mma<PT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
        if (rc) return rc;
        done = true;
    }
    indexed_mma<PT><<<dim3(1, splits, rows), 256, bytes, st>>>(q, k, v, partial, ids, pos, h, kv, budget);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 长上下文全注意力（window==0 且可见行数超过 WK_ATTN_MAX_ROWS / 共享内存预算）
// 的 tensor-core flash 内核。
//
// 与 `indexed_mma_pair` 同一套 mma 分片结构，但去掉池索引（dense 前缀）、
// 维度特化为 `DIM`（128），并按行支持因果前缀 + 窗口与分片合并。
// 每个 block 64 线程（2 warp）处理一个 kv head 下最多 16 个 query head，
// 一个 split 段内的 key；部分结果写 `partial[t][head][split][DIM+2]`
// （DIM 个未归一化和 + peak + mass），由 `relative_attention_merge` 合并并乘
// sigmoid gate（与 `attnDecodeWindow` / `attnChunkWindow` 的输出契约一致）。
// ---------------------------------------------------------------------------
template <int DIM>
static __device__ __forceinline__ void stage_kv_row_d(half *tile, const void *src, int row, int kv,
                                                      int kv_head, int p, int lane) {
    // 每行 DIM 个 half = DIM/8 个 16 字节块；只有前 DIM/8 个 lane 参与搬运。
    if (lane >= DIM / 8) return;
    const auto *in = reinterpret_cast<const uint4 *>(
        reinterpret_cast<const half2 *>(src) + ((size_t)row * kv + kv_head) * (DIM / 2));
    const uint4 val = in[lane];
    reinterpret_cast<uint4 *>(tile + (size_t)p * DIM)[lane ^ (p & 7)] = val;
}

template <int DIM>
static __global__ void __launch_bounds__(64) attn_flash_pair_kernel(
    const float *__restrict__ q, const void *__restrict__ k, const void *__restrict__ v,
    float *__restrict__ partial, int pos0, int rows, int window,
    int heads, int kv, float scale)
{
    const int t = blockIdx.z;
    const int total = pos0 + t + 1;
    const int vis_start = (window > 0 && total > window) ? total - window : 0;
    const int len = total - vis_start;
    const int splits = gridDim.y;
    const int per = (((len + splits - 1) / splits) + 15) / 16 * 16;
    const int begin = vis_start + (int)blockIdx.y * per;
    const int end = min(total, begin + per);
    const int heads_per_kv = heads / kv, tiles_per_kv = (heads_per_kv + 7) / 8;
    const int pairs = (tiles_per_kv + 1) / 2;
    const int kh = blockIdx.x / pairs;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31,
              group = lane >> 2, col = lane & 3;
    const int tile_in_kv = (blockIdx.x % pairs) * 2 + warp;
    const int valid = tile_in_kv < tiles_per_kv ? min(8, heads_per_kv - tile_in_kv * 8) : 0;
    const int base = tile_in_kv < tiles_per_kv ? kh * heads_per_kv + tile_in_kv * 8 : kh * heads_per_kv;
    const int out_stride = DIM + 2;

    if (begin >= end) {
        for (int jj = 0; jj < 2; ++jj) {
            const int hloc = 2 * col + jj;
            if (hloc >= valid) continue;
            float *dst = partial + (((size_t)t * heads + base + hloc) * splits + blockIdx.y) * out_stride;
#pragma unroll
            for (int z = 0; z < DIM / 16; ++z) {
                dst[z * 16 + group] = 0.f;
                dst[z * 16 + group + 8] = 0.f;
            }
            if (group == 0) { dst[DIM] = -CUDART_INF_F; dst[DIM + 1] = 0.f; }
        }
        return;
    }

    __shared__ __align__(16) half tile_k[16 * DIM], tile_v[16 * DIM];
    __shared__ half prob[2][8][16];
    q += ((size_t)t * heads + base + (group < valid ? group : 0)) * DIM;
    unsigned query[DIM / 16][2];
#pragma unroll
    for (int z = 0; z < DIM / 16; ++z) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 pair = *reinterpret_cast<const float2 *>(q + z * 16 + i * 8 + col * 2);
            const half2 packed = __floats2half2_rn(pair.x, pair.y);
            query[z][i] = *reinterpret_cast<const unsigned *>(&packed);
        }
    }
    float acc[DIM / 16][4] = {};
    float peak[2] = { -CUDART_INF_F, -CUDART_INF_F }, mass[2] = { 0.f, 0.f };
    for (int j = begin; j < end; j += 16) {
        const int count = min(16, end - j);
        int phys_lane = 0;
        if (lane < 16 && lane < count) phys_lane = j + lane;
        auto stage = [&](const void *src, half *tile) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int p = warp * 8 + r;
                const int row = __shfl_sync(~0u, phys_lane, p);
                stage_kv_row_d<DIM>(tile, src, row, kv, kh, p, lane);
            }
        };
        stage(k, tile_k);
        stage(v, tile_v);
        __syncthreads();
        float score[4] = {};
        const int p = lane % 16;
#pragma unroll
        for (int z = 0; z < DIM / 16; ++z) {
            unsigned a[4];
            const int chunk = (2 * z + lane / 16) ^ (p % 8);
            attn_ldsm4<false>(tile_k + p * DIM + chunk * 8, a[0], a[1], a[2], a[3]);
            attn_mma16816(score, a, query[z][0], query[z][1]);
        }
        float alpha[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const float lo = group < count ? score[hh] * scale : -CUDART_INF_F;
            const float hi = group + 8 < count ? score[hh + 2] * scale : -CUDART_INF_F;
            float pk = fmaxf(peak[hh], fmaxf(lo, hi));
#pragma unroll
            for (int d = 4; d < 32; d *= 2) pk = fmaxf(pk, __shfl_xor_sync(~0u, pk, d));
            alpha[hh] = pk == -CUDART_INF_F ? 0.f : __expf(peak[hh] - pk);
            const float a = pk == -CUDART_INF_F ? 0.f : __expf(lo - pk);
            const float b = pk == -CUDART_INF_F ? 0.f : __expf(hi - pk);
            float sum = a + b;
#pragma unroll
            for (int d = 4; d < 32; d *= 2) sum += __shfl_xor_sync(~0u, sum, d);
            mass[hh] = mass[hh] * alpha[hh] + sum;
            peak[hh] = pk;
            prob[warp][2 * col + hh][group] = __float2half_rn(a);
            prob[warp][2 * col + hh][group + 8] = __float2half_rn(b);
        }
        __syncwarp();
        const auto *b = reinterpret_cast<const unsigned *>(prob[warp][group]);
        const unsigned b0 = b[col], b1 = b[col + 4];
#pragma unroll
        for (int z = 0; z < DIM / 16; ++z) {
            unsigned a[4];
            const int chunk = (2 * z + lane / 16) ^ (p % 8);
            attn_ldsm4<true>(tile_v + p * DIM + chunk * 8, a[0], a[2], a[1], a[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[z][i] *= alpha[i & 1];
            attn_mma16816(acc[z], a, b0, b1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        if (2 * col + jj >= valid) continue;
        const int head = base + 2 * col + jj;
        float *dst = partial + (((size_t)t * heads + head) * splits + blockIdx.y) * out_stride;
#pragma unroll
        for (int z = 0; z < DIM / 16; ++z) {
            dst[z * 16 + group] = acc[z][jj];
            dst[z * 16 + group + 8] = acc[z][jj + 2];
        }
        if (group == 0) { dst[DIM] = peak[jj]; dst[DIM + 1] = mass[jj]; }
    }
}

extern "C" int wk_launch_attn_flash_full(
    const float *d_q, const float *d_gate, const float *d_kcache, const float *d_vcache,
    float *d_gout, float *d_partial, int pos0, int rows, int window,
    int heads, int kv, int hd, int kv_dim, float scale, int splits, void *stream)
{
    if (rows <= 0 || heads <= 0 || hd <= 0) return (int)cudaSuccess;
    if (d_q == nullptr || d_gate == nullptr || d_kcache == nullptr || d_vcache == nullptr ||
        d_gout == nullptr || d_partial == nullptr)
        return (int)cudaErrorInvalidValue;
    if (hd != 128 || kv <= 0 || heads % kv != 0 || ((heads / kv) % 8) != 0) return (int)cudaErrorInvalidValue;
    if (kv_dim != kv * hd) return (int)cudaErrorInvalidValue;
    if (splits < 1) splits = 1;
    const int tiles_per_kv = (heads / kv + 7) / 8;
    const int pairs = (tiles_per_kv + 1) / 2;
    dim3 grid((unsigned)(kv * pairs), (unsigned)splits, (unsigned)rows);
    attn_flash_pair_kernel<128><<<grid, 64, 0, (cudaStream_t)stream>>>(
        d_q, d_kcache, d_vcache, d_partial, pos0, rows, window, heads, kv, scale);
    int rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    RelativeInputs inputs = { nullptr, nullptr, nullptr, d_gate, heads * hd, 0, 0 };
    relative_attention_merge<false><<<dim3((unsigned)heads, (unsigned)rows), 128, 0, (cudaStream_t)stream>>>(
        d_partial, inputs, d_gout, heads, hd, splits);
    return (int)cudaGetLastError();
}
// ---------------------------------------------------------------------------
// 块内非因果滑动窗口注意力（DFlash2 草稿模型）：f32 KV、可选环形缓存、无 gate。
// 行 t（位置 p1 = pos0+t）可见 key 位置 [max(0,p1+1-window), pos0+rows)：
// 包含同批后续块位置（非因果）与环内最近窗口内的已提交位置。K/V 按
// `pos % ring_cap`（ring_cap==0 时按 pos）取行，staging 时转成 half 复用同一
// mma 路径；部分和按 `[rows][heads][splits][DIM+2]` 写出，由专用 merge 合并
// （不做 sigmoid gate）。
// ---------------------------------------------------------------------------
template <int DIM>
static __device__ __forceinline__ void stage_kv_row_f32_d(half *tile, const float *src, int row, int kv,
                                                          int kv_head, int p, int lane) {
    if (lane >= DIM / 8) return;
    const float *in = src + ((size_t)row * kv + kv_head) * DIM + lane * 8;
    const half2 h0 = __floats2half2_rn(in[0], in[1]);
    const half2 h1 = __floats2half2_rn(in[2], in[3]);
    const half2 h2 = __floats2half2_rn(in[4], in[5]);
    const half2 h3 = __floats2half2_rn(in[6], in[7]);
    uint4 val;
    val.x = *reinterpret_cast<const unsigned *>(&h0);
    val.y = *reinterpret_cast<const unsigned *>(&h1);
    val.z = *reinterpret_cast<const unsigned *>(&h2);
    val.w = *reinterpret_cast<const unsigned *>(&h3);
    reinterpret_cast<uint4 *>(tile + (size_t)p * DIM)[lane ^ (p & 7)] = val;
}

template <int DIM>
static __global__ void __launch_bounds__(64) attn_block_flash_pair_kernel(
    const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v,
    float *__restrict__ partial, int pos0, int rows, int window, int ring_cap,
    int heads, int kv, float scale)
{
    const int t = blockIdx.z;
    const int p1 = pos0 + t;
    const int vis_start = (window > 0 && p1 + 1 > window) ? p1 + 1 - window : 0;
    const int vis_end = pos0 + rows;
    const int len = vis_end - vis_start;
    const int splits = gridDim.y;
    const int per = (((len + splits - 1) / splits) + 15) / 16 * 16;
    const int begin = vis_start + (int)blockIdx.y * per;
    const int end = min(vis_end, begin + per);
    const int heads_per_kv = heads / kv, tiles_per_kv = (heads_per_kv + 7) / 8;
    const int pairs = (tiles_per_kv + 1) / 2;
    const int kh = blockIdx.x / pairs;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31,
              group = lane >> 2, col = lane & 3;
    const int tile_in_kv = (blockIdx.x % pairs) * 2 + warp;
    const int valid = tile_in_kv < tiles_per_kv ? min(8, heads_per_kv - tile_in_kv * 8) : 0;
    const int base = tile_in_kv < tiles_per_kv ? kh * heads_per_kv + tile_in_kv * 8 : kh * heads_per_kv;
    const int out_stride = DIM + 2;
    if (begin >= end) {
        for (int jj = 0; jj < 2; ++jj) {
            const int hloc = 2 * col + jj;
            if (hloc >= valid) continue;
            float *dst = partial + (((size_t)t * heads + base + hloc) * splits + blockIdx.y) * out_stride;
#pragma unroll
            for (int z = 0; z < DIM / 16; ++z) {
                dst[z * 16 + group] = 0.f;
                dst[z * 16 + group + 8] = 0.f;
            }
            if (group == 0) { dst[DIM] = -CUDART_INF_F; dst[DIM + 1] = 0.f; }
        }
        return;
    }
    __shared__ __align__(16) half tile_k[16 * DIM], tile_v[16 * DIM];
    __shared__ half prob[2][8][16];
    q += ((size_t)t * heads + base + (group < valid ? group : 0)) * DIM;
    unsigned query[DIM / 16][2];
#pragma unroll
    for (int z = 0; z < DIM / 16; ++z) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 pair = *reinterpret_cast<const float2 *>(q + z * 16 + i * 8 + col * 2);
            const half2 packed = __floats2half2_rn(pair.x, pair.y);
            query[z][i] = *reinterpret_cast<const unsigned *>(&packed);
        }
    }
    float acc[DIM / 16][4] = {};
    float peak[2] = { -CUDART_INF_F, -CUDART_INF_F }, mass[2] = { 0.f, 0.f };
    for (int j = begin; j < end; j += 16) {
        const int count = min(16, end - j);
        int phys_lane = 0;
        if (lane < 16 && lane < count) {
            const int key = j + lane;
            phys_lane = ring_cap > 0 ? (key % ring_cap) : key;
        }
        auto stage = [&](const float *src, half *tile) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int p = warp * 8 + r;
                const int row = __shfl_sync(~0u, phys_lane, p);
                stage_kv_row_f32_d<DIM>(tile, src, row, kv, kh, p, lane);
            }
        };
        stage(k, tile_k);
        stage(v, tile_v);
        __syncthreads();
        float score[4] = {};
        const int p = lane % 16;
#pragma unroll
        for (int z = 0; z < DIM / 16; ++z) {
            unsigned a[4];
            const int chunk = (2 * z + lane / 16) ^ (p % 8);
            attn_ldsm4<false>(tile_k + p * DIM + chunk * 8, a[0], a[1], a[2], a[3]);
            attn_mma16816(score, a, query[z][0], query[z][1]);
        }
        float alpha[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const float lo = group < count ? score[hh] * scale : -CUDART_INF_F;
            const float hi = group + 8 < count ? score[hh + 2] * scale : -CUDART_INF_F;
            float pk = fmaxf(peak[hh], fmaxf(lo, hi));
#pragma unroll
            for (int d = 4; d < 32; d *= 2) pk = fmaxf(pk, __shfl_xor_sync(~0u, pk, d));
            alpha[hh] = pk == -CUDART_INF_F ? 0.f : __expf(peak[hh] - pk);
            const float a = pk == -CUDART_INF_F ? 0.f : __expf(lo - pk);
            const float b = pk == -CUDART_INF_F ? 0.f : __expf(hi - pk);
            float sum = a + b;
#pragma unroll
            for (int d = 4; d < 32; d *= 2) sum += __shfl_xor_sync(~0u, sum, d);
            mass[hh] = mass[hh] * alpha[hh] + sum;
            peak[hh] = pk;
            prob[warp][2 * col + hh][group] = __float2half_rn(a);
            prob[warp][2 * col + hh][group + 8] = __float2half_rn(b);
        }
        __syncwarp();
        const auto *b = reinterpret_cast<const unsigned *>(prob[warp][group]);
        const unsigned b0 = b[col], b1 = b[col + 4];
#pragma unroll
        for (int z = 0; z < DIM / 16; ++z) {
            unsigned a[4];
            const int chunk = (2 * z + lane / 16) ^ (p % 8);
            attn_ldsm4<true>(tile_v + p * DIM + chunk * 8, a[0], a[2], a[1], a[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[z][i] *= alpha[i & 1];
            attn_mma16816(acc[z], a, b0, b1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
        if (2 * col + jj >= valid) continue;
        const int head = base + 2 * col + jj;
        float *dst = partial + (((size_t)t * heads + head) * splits + blockIdx.y) * out_stride;
#pragma unroll
        for (int z = 0; z < DIM / 16; ++z) {
            dst[z * 16 + group] = acc[z][jj];
            dst[z * 16 + group + 8] = acc[z][jj + 2];
        }
        if (group == 0) { dst[DIM] = peak[jj]; dst[DIM + 1] = mass[jj]; }
    }
}

static __global__ void attn_block_merge_kernel(const float *__restrict__ partial, float *__restrict__ out,
                                               int heads, int hd, int splits) {
    const int h = blockIdx.x, row = blockIdx.y;
    const int tid = threadIdx.x;
    const int stride = hd + 2;
    const float *base = partial + ((size_t)row * heads + h) * splits * stride;
    __shared__ float s_peak;
    if (tid == 0) {
        float pk = -CUDART_INF_F;
        for (int s = 0; s < splits; ++s) pk = fmaxf(pk, base[s * stride + hd]);
        s_peak = pk;
    }
    __syncthreads();
    const float pk = s_peak;
    if (tid < hd) {
        float sum = 0.f, mass = 0.f;
        for (int s = 0; s < splits; ++s) {
            const float w = expf(base[s * stride + hd] - pk);
            sum += w * base[s * stride + tid];
            mass += w * base[s * stride + hd + 1];
        }
        out[((size_t)row * heads + h) * hd + tid] = sum / mass;
    }
}

extern "C" int wk_launch_attn_block_flash(
    const float *d_q, const float *d_k, const float *d_v, float *d_out, float *d_partial,
    int pos0, int rows, int window, int ring_cap, int heads, int kv, int hd, int kv_dim,
    float scale, int splits, void *stream)
{
    if (rows <= 0 || heads <= 0 || hd <= 0) return (int)cudaSuccess;
    if (d_q == nullptr || d_k == nullptr || d_v == nullptr || d_out == nullptr || d_partial == nullptr)
        return (int)cudaErrorInvalidValue;
    // 每 block 2 warp 各管最多 8 个 query head；heads/kv 可小于 8（如草稿的 4），
    // 尾部无效头只参与同步与 staging、不写回。
    if (hd != 128 || kv <= 0 || heads % kv != 0) return (int)cudaErrorInvalidValue;
    if (kv_dim != kv * hd) return (int)cudaErrorInvalidValue;
    if (splits < 1) splits = 1;
    const int tiles_per_kv = (heads / kv + 7) / 8;
    const int pairs = (tiles_per_kv + 1) / 2;
    dim3 grid((unsigned)(kv * pairs), (unsigned)splits, (unsigned)rows);
    attn_block_flash_pair_kernel<128><<<grid, 64, 0, (cudaStream_t)stream>>>(
        d_q, d_k, d_v, d_partial, pos0, rows, window, ring_cap, heads, kv, scale);
    int rc = (int)cudaGetLastError();
    if (rc != (int)cudaSuccess) return rc;
    attn_block_merge_kernel<<<dim3((unsigned)heads, (unsigned)rows), 128, 0, (cudaStream_t)stream>>>(
        d_partial, d_out, heads, hd, splits);
    return (int)cudaGetLastError();
}
#else
extern "C" int wk_launch_attn_block_flash(
    const float *d_q, const float *d_k, const float *d_v, float *d_out, float *d_partial,
    int pos0, int rows, int window, int ring_cap, int heads, int kv, int hd, int kv_dim,
    float scale, int splits, void *stream)
{
    (void)d_q; (void)d_k; (void)d_v; (void)d_out; (void)d_partial;
    (void)pos0; (void)rows; (void)window; (void)ring_cap; (void)heads; (void)kv; (void)hd;
    (void)kv_dim; (void)scale; (void)splits; (void)stream;
    return (int)cudaErrorNotSupported;
}
extern "C" int wk_launch_attn_flash_full(
    const float *d_q, const float *d_gate, const float *d_kcache, const float *d_vcache,
    float *d_gout, float *d_partial, int pos0, int rows, int window,
    int heads, int kv, int hd, int kv_dim, float scale, int splits, void *stream)
{
    (void)d_q; (void)d_gate; (void)d_kcache; (void)d_vcache; (void)d_gout; (void)d_partial;
    (void)pos0; (void)rows; (void)window; (void)heads; (void)kv; (void)hd; (void)kv_dim;
    (void)scale; (void)splits; (void)stream;
    return (int)cudaErrorNotSupported;
}
#endif

extern "C" int ht_indexed_causal(const float *q, const float *gate, const float *k, const float *v,
                                 float *out, const int *ids, const int *pos, int h, int kv, int dim,
                                 int ratio, int budget, int kind, int rows, float *partial, int splits,
                                 cudaStream_t st) {
    if (splits > 1) {
        const int slice = (budget + ratio - 1 + splits - 1) / splits;
        // f16 的 indexed_half256 只接受 fp16 指针；q8 改走 tensor-core 路径（stage 时解码）。
        const bool half256 = kind == 0 && dim == 256 && ratio == 4 && ids;
        const bool mma256 = (kind == 0 || kind == 1) && dim == 256 && ratio == 4 && ids;
        const bool grouped = rows > 1 && h % kv == 0 && (h / kv) % 4 == 0;
#ifndef WK_CUDA_TURING
        // 16 个查询头 × 2 个 KV 头：走 tensor-core 内核（分片数由 Zig 侧按行数选定，与这里无关）。
        // 完整因果前缀按物理行读取，可复用同一组 Tensor Core 分片和归并。
        const bool dense256 = kind == 0 && dim == 256 && ratio == 1 && !ids;
        if ((dense256 || (mma256 && rows >= 128)) && kv > 0 && h % kv == 0) {
            const int tiles_per_kv = (h / kv + 7) / 8;
            if ((tiles_per_kv & 1) == 0 && tiles_per_kv >= 2) {
                const dim3 grid(kv * (tiles_per_kv / 2), splits, rows);
                if (kind == 0)
                    indexed_mma_pair<0><<<grid, 64, 0, st>>>(q, k, v, partial, ids, pos, h, kv, budget);
                else
                    indexed_mma_pair<1><<<grid, 64, 0, st>>>(q, k, v, partial, ids, pos, h, kv, budget);
            } else {
                const dim3 grid(kv * tiles_per_kv, splits, rows);
                if (kind == 0)
                    indexed_mma_warp<0><<<grid, 32, 0, st>>>(q, k, v, partial, ids, pos, h, kv, budget);
                else
                    indexed_mma_warp<1><<<grid, 32, 0, st>>>(q, k, v, partial, ids, pos, h, kv, budget);
            }
        } else if (false) {
            int rc = launch_indexed_mma<16>(q, (const half2 *)k, (const half2 *)v, partial, ids, pos, h, kv, budget, splits, rows, st);
            if (rc) return rc;
        } else
#endif
        if (half256 && grouped && slice > 64 && slice <= 512) {
            indexed_half256<4, 512><<<dim3(h / 4, splits, rows), 128, 0, st>>>(
                q, (const half2 *)k, (const half2 *)v, partial, ids, pos, h, kv, budget);
        } else if (half256 && slice <= 64) {
            // 同组查询头共用物理 KV 行；每个头仍独立归一化。
            if (grouped)
                indexed_half256<4><<<dim3(h / 4, splits, rows), 128, 0, st>>>(q, (const half2 *)k, (const half2 *)v, partial, ids, pos, h, kv, budget);
            else indexed_half256<1><<<dim3(h, splits, rows), 128, 0, st>>>(q, (const half2 *)k, (const half2 *)v, partial, ids, pos, h, kv, budget);
        } else indexed_causal<true><<<dim3(h, splits, rows), 128, slice * sizeof(float), st>>>(
            q, gate, k, v, partial, ids, pos, h, kv, dim, ratio, budget, kind);
        int rc = cudaGetLastError();
        if (rc) return rc;
        RelativeInputs inputs = {q, nullptr, nullptr, gate, h * dim, 0, 0};
        relative_attention_merge<false><<<dim3(h, rows), 128, 0, st>>>(partial, inputs, out, h, dim, splits);
        return cudaGetLastError();
    }
    indexed_causal<false><<<dim3(h, 1, rows), 128, (budget + ratio + 1) * sizeof(float), st>>>(
        q, gate, k, v, out, ids, pos, h, kv, dim, ratio, budget, kind);
    return cudaGetLastError();
}
