// mmq.cu -- prefill (tokens > 1) quantized mat-mul with K-dimension reuse and
// coalesced weight loads.
//
// ---------------------------------------------------------------------------
// WHY A THIRD KERNEL NEXT TO wk_k_mul_mat_vec_q / _coop (mmvq.cu)
// ---------------------------------------------------------------------------
// Both existing mappings waste the batchK path, for opposite reasons:
//
//   wk_k_mul_mat_vec_q  (thread -> (token, row))
//       Zero K-dimension reuse: each of the `tokens` threads owning row r
//       re-reads the whole weight row, so the weights are fetched `tokens`
//       times per chunk.  Also uncoalesced: neighbours in a warp own *different*
//       rows, which sit `nblk * block_bytes` apart (2200 B for IQ3_XXS at
//       cols=5120), so every load lands in its own 128 B sector.  Measured in
//       mmvq.cu: ~80 GB/s of the 4090D's ~1008 GB/s.
//
//   wk_k_mul_mat_vec_q_coop  (warp -> row, loop over tokens)
//       Coalesced, but serialised over tokens (one row's 32 lanes work through
//       token 0, then token 1, ...), needs a `__syncwarp` + lane-0 fold per
//       token, and bails out entirely when nblk > 32 -- so it cannot run the
//       27B model's FFN layers (cols = 17408 -> nblk = 68).  Measured in
//       mmvq.cu: switching it on for prefill made 11.3 -> 10.1 t/s.
//
// The mapping below removes both problems at once:
//
//   lane l covers the contiguous weight-block run [l*BLK, (l+1)*BLK) of one
//          row, so the 32 lanes of a warp read one contiguous
//          32 * BLK * block_bytes stretch of ONE weight row -- fully
//          coalesced, and the whole row in a single unrolled pass;
//   warp   owns one (weight row, token); a block is `wpt` rows x
//          `tokens_per_pass` tokens.  Every row of the tile is therefore
//          resident while all `tokens_per_pass` tokens are accumulated, so the
//          weight bytes are fetched once per chunk instead of once per token
//          (that is the K-dimension reuse).
//
// `blk` (blocks per lane) is a runtime parameter, `ceil(nblk / 32)`, so a warp
// covers the whole row in one pass.  That is what makes nblk > 32 work:
// cols = 17408 (nblk = 68) runs with blk = 3, no loop over the row and no tail
// branch.  It used to be a template parameter and was demoted because the
// compile cost scaled with its number of values -- see the kernel's own comment.
//
// ---------------------------------------------------------------------------
// REDUCTION ORDER IS UNCHANGED (hard requirement: mmvq.cu header, AGENTS.md)
// ---------------------------------------------------------------------------
// Each output element is still assembled strictly left to right over
// b = 0 .. nblk-1.  A lane keeps ONE accumulator per token and walks its own
// increasing contiguous run through `wk_dot_1blk(..., acc)`, i.e. exactly the
// sequence of float operations `wk_dot_row` performs for those b's -- the split
// is an inline expansion of that loop, not a different summation.  Compare
// `_coop`, which must gather partial sums from 32 lanes and fold them
// b-ascending to preserve the order; here a lane's terms are already in b order
// and no cross-lane arithmetic happens at all.
// Verified two ways: `$WUKONG_MVCHECK` (device vs CPU reference, per row over
// real model weights) and the `$WUKONG_CUDA_MMQ` token-id A/B.
//
// ---------------------------------------------------------------------------
// SHARED MEMORY / OCCUPANCY / MEASURED RESULT
// ---------------------------------------------------------------------------
// The only shared memory is the cross-lane fold buffer, `part[8][TPERPASS][32]`
// (see the fold commentary in the kernel body) -- it has to exist because the
// partials are produced by different lanes than the one that folds them.
// Everything else stays in registers: a warp reads its own row and warps never
// share one, so staging weight would only add a round trip.
//
// The binding constraint is register pressure from the `acc[TPERPASS]` array.
// Measured on this file with `-Xptxas -v`:
//     TPERPASS = 16 -> 127 registers/thread -> 2 blocks/SM (25% occupancy)
//     TPERPASS =  8 ->  fewer, fits more blocks
// and that difference IS the performance: 354-token prefill, 27B IQ3_XXS on the
// 4090D, thread-per-row baseline 30.4-30.9 s:
//     TPERPASS = 16   38.7 s   (9.1 tok/s)   <- occupancy dominates
//     TPERPASS =  8   30.4 s  (11.6 tok/s)   <- parity with the baseline
//
// So the K-reuse this kernel buys (one weight block dotted into TPERPASS tokens
// instead of re-read for each) is REAL but currently cancelled by two costs:
// the fold -- some lane must sum 32 partials serially per (row, token) while the
// other 31 idle, and the reduction order may not be changed (mmvq.cu header,
// AGENTS.md), so a tree/warp-shuffle fold is not available -- and the occupancy
// below.  Hence mmvq.cu leaves this kernel OFF by default.
//
// TODO(next attempt): the fold is the thing to kill, not the reuse.  Two shapes
// look viable and both keep b ascending: (a) split the row across fewer lanes
// (blk larger, fewer partials to fold) so TPERPASS can stay small; (b) write
// per-lane partials to a per-row global scratch and fold them in a second,
// trivially-parallel kernel -- order still ascending, but the fold leaves the
// critical path.  Re-measure both before flipping the default.
//
// 常规 tile 沿用预填充批宽上限；Q4_K 的大批宽投影按独立的 64 行 tile 发射。
#include <cuda_pipeline.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <type_traits>
#include "k_group.cuh"
#include "mma.cuh"

#define WK_MMQ_THREADS 256
#define WK_MMQ_WARPS (WK_MMQ_THREADS / WK_WARP)
// engine.zig nbatch: must be >= the engine's chunk size K, or the launcher
// declines the shape and prefill silently drops to the thread-per-row kernel.
// Lifting this from 128 to 1024 is what lets a whole 525-token prompt run as
// ONE chunk: the weight slice is hoisted over the token loop, so weight traffic
// is (n_prompt/K) x model_bytes, and 5 chunks was 5 full passes over 10.3 GB.
// The cost is `acc[MAX_TILES][TILE_TOKENS/2]` -- MAX_TILES has to cover K/tile
// and the accumulator lands in local memory, see the TILE_BATCH note.
//
// MAX_TILES is deliberately SMALL and the launcher raises njsplit instead of
// letting it grow with the chunk size.
// History: it used to be WK_MMQ_MAX_TOKENS/8 == 128 to cover the whole chunk
// in one block, which ptxas turned into a `2048 bytes stack frame` per thread.
// That frame is the accumulator living in local memory (spill stores/loads read
// 0 because the array is user-declared, not ptxas-spilled), and it is why the
// IQ tensor-core kernel measured 37 TFLOPS where llama.cpp measures 127 on the
// equivalent ggml shape (m=4096 n=512 k=14336, test-backend-ops).  MAX_TILES=16
// -> 128 B frame, and grid.y (=njsplit) supplies the parallelism instead; the
// duplicated weight traffic is absorbed by L2 (a 27B ffn slice is 34 MB against
// 72 MB of L2).  Measured 256.0 -> 264.3 tok/s on 27B IQ3_XXS prefill.
// Keep this in sync with the kernel's acc[] declaration.
//
// MAX_TILES x TILE_TOKENS is the tokens per block, and that PRODUCT is what the
// 16-tile note above is about, so shrinking one lets the other grow.  Measured
// on IQ3_XXS ffn 17408x5120 at 525 tokens (ms / TFLOPS):
//   TILE_TOKENS \ MAX_TILES:  2          4          8         16         32
//        8                   -          -        1.297      1.231      1.354
//       16                2.207      1.506      1.142      1.181        -
// 8 x 16 and 16 x 8 are both 128 tokens/block; 16 tokens per tile wins because
// one B-tile load then feeds TWO mma against the same hoisted A fragment.
// TILE_TOKENS=32 does not fit: sB would need 32 x 272 B on top of a 34 KB sA.
#ifndef WK_MMQ_MAX_TILES
#define WK_MMQ_MAX_TILES 8
#endif
// Tokens covered by one tile.  mma.sync is m16n8k32, so one instruction always
// covers 8 tokens; TILE_TOKENS > 8 means TILE_TOKENS/8 mma per (group, tile)
// against the SAME A fragment (Af[]/Af16[] are per row, not per token, so they
// are reused for free).  Must be a multiple of 8 and at most 16 (shared memory).
#ifndef WK_MMQ_TILE_TOKENS
#define WK_MMQ_TILE_TOKENS 16
#endif
// How many acc-tiles share ONE sB activation staging.  1 is the old behaviour:
// stage 16 tokens, two barriers, repeat 8x per 128-token J slab = 16 barriers
// per super-block, against llama.cpp's 4.  Raising it cuts barriers linearly
// and costs only sB space (STAGE_TILES*16 rows), never registers -- acc[] stays
// MAX_TILES x NACC because the mma tile is still TILE_TOKENS.
#ifndef WK_MMQ_STAGE_TILES
#define WK_MMQ_STAGE_TILES 2
#endif
#define WK_MMQ_MAX_TOKENS 1024

// ---------------------------------------------------------------------------
// One warp = one (weight row, token).  Lane l folds the block run
// [l*BLK, (l+1)*BLK) and writes the output element itself.
//
// `tokens_per_pass` consecutive tokens are served by `wpt * tokens_per_pass`
// warps of the block, so a block covers `wpt` rows x `tokens_per_pass` tokens.
// ---------------------------------------------------------------------------
//
// `blk` is a RUNTIME parameter, not a template one.  It was `template <int BLK,
// int TPERPASS>` and that made this file take >4 minutes to compile: every
// instantiation inlines the 19-branch `wk_dot_1blk` switch (it is
// `__forceinline__` by design, see dotq.cuh), so cost is
// (#BLK values) x (#TPERPASS values) x 19, and five BLK values were enough to
// push a single nvcc invocation past the point of usability (measured: 11 s per
// instantiation of a one-instance test translation unit).  `blk` only sizes the
// lane's block range -- `bend = min(b0 + blk, nblk)` is already a runtime
// expression -- so making it a parameter costs one integer multiply and buys a
// 5x shorter compile.  `TPERPASS` stays a template parameter because it drives
// `float acc[TPERPASS]`, i.e. a register array whose size must be static.
template <int TPERPASS>
__global__ void wk_k_mul_mat_vec_q_mmq(const unsigned char *__restrict__ w,
                                        const unsigned char *__restrict__ xq,
                                        float *__restrict__ out,
                                        int rows, int cols, int tokens, int ttype,
                                        int wpt, int blk) {
    const WKQuantInfo info = wk_quant_info(ttype);
    const int nblk = cols / info.block_elems;
    const int lane = threadIdx.x & (WK_WARP - 1);
    const int warp = threadIdx.x / WK_WARP;
    // `tpp` warps cooperate on one row's token pass, `wpt` rows share the block:
    // tpp * wpt == number of warps in the block.  `wpt` comes from the launcher.
    const int tpp = WK_MMQ_WARPS / wpt;
    const int t0 = blockIdx.y * (tpp * TPERPASS) + (warp / wpt) * TPERPASS;
    const int r = blockIdx.x * wpt + (warp - (warp / wpt) * wpt);
    if (r >= rows) return;

    // Lane-local, contiguous, increasing run of blocks.  Runs that fall past
    // `nblk` (the padding when BLK > nblk/32) are not entered, so an
    // accumulator sees exactly b = 0 .. nblk-1 and no filler terms.
    const int b0 = lane * blk;
    const int bend = min(b0 + blk, nblk);
    const unsigned char *wrow = w + (size_t)r * (size_t)nblk * (size_t)info.block_bytes;
    // How many lanes actually cover the row: the fold below must stop there.
    // Computed by every lane (not just lane 0) and clamped, because the
    // `__syncwarp()` further down is a convergence point -- a lane that
    // returned early here would deadlock the fold.
    const int wl = (nblk + blk - 1) / blk;

    float acc[TPERPASS];
#pragma unroll
    for (int j = 0; j < TPERPASS; ++j) acc[j] = 0.0f;

    // The weight block pointer advances once per b and is dotted into every
    // token of the pass: that is the reuse.  `wk_dot_1blk` receives the SAME
    // `wb` for each j, and `acc[j]` keeps b ascending, which is the whole
    // order-preservation argument.
    for (int b = b0; b < bend; ++b) {
        const unsigned char *wb = wrow + (size_t)b * (size_t)info.block_bytes;
#pragma unroll
        for (int j = 0; j < TPERPASS; ++j) {
            const int t = t0 + j;
            if (t >= tokens) continue;
            const unsigned char *ab =
                xq + ((size_t)t * (size_t)nblk + (size_t)b) * (size_t)info.act_bytes;
            acc[j] = wk_dot_1blk(ttype, wb, ab, acc[j]);
        }
    }

    // Cross-lane fold.  Each lane accumulated only its own contiguous run
    // [lane*blk, (lane+1)*blk), so the row's sum is the lanes' partials folded
    // in ASCENDING LANE ORDER -- lane L's run starts at L*blk, so folding
    // 0 .. WK_WARP-1 walks b = 0 .. nblk-1 with no reordering.  This is the
    // step the first version of this kernel was missing: it wrote `acc[j]`
    // straight to `out`, so 32 lanes raced on the same address and the result
    // was whichever lane won (measured: every element mismatched).
    //
    // `__syncwarp()` before the reads (not after the writes alone) because the
    // partials are produced by different lanes than the one folding them.
    __shared__ float part[WK_MMQ_WARPS][TPERPASS][WK_WARP];
#pragma unroll
    for (int j = 0; j < TPERPASS; ++j) part[warp][j][lane] = acc[j];
    __syncwarp();

    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < TPERPASS; ++j) {
            const int t = t0 + j;
            if (t >= tokens) continue;
            // Only `W` lanes of the warp touched the row: the tail lanes
            // (b0 >= nblk) returned early and their partials stay at the
            // `acc` init value of 0.0f only if we zero them here.  `wl` is the
            // count of lanes that actually ran, so the fold stops there.
            float sum = part[warp][j][0];
            for (int l = 1; l < wl; ++l) sum = __fadd_rn(sum, part[warp][j][l]);
            out[(size_t)t * (size_t)rows + (size_t)r] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// launcher
// ---------------------------------------------------------------------------

template <int TPERPASS>
static cudaError_t mmq_launch(const unsigned char *d_w, const unsigned char *d_xq,
                              float *d_out, int rows, int cols, int tokens,
                              int ttype, int blk, cudaStream_t stream) {
    // A block spends its warps on `wpt` rows x `tpp` token-passes.  The token
    // dimension is a grid axis (blockIdx.y), NOT folded into the row count: with
    // a fixed 8-warps-per-block there are only `tpp` passes available per block,
    // so `tokens` larger than `tpp * TPERPASS` needs more blocks, not a bigger
    // index expression.  (The first version derived t0 from (warp / wpt) only
    // and silently dropped every token past the first pass -- caught by MVCHECK
    // at k=16: half the rows mismatched.)
    int tpp = WK_MMQ_WARPS / TPERPASS;      // warps working on one row
    if (tpp < 1) tpp = 1;
    const int wpt = WK_MMQ_WARPS / tpp;     // rows per block
    const int tokens_per_block = tpp * TPERPASS;
    const dim3 grid((unsigned)((rows + wpt - 1) / wpt),
                    (unsigned)((tokens + tokens_per_block - 1) / tokens_per_block));
    wk_k_mul_mat_vec_q_mmq<TPERPASS><<<grid, WK_MMQ_THREADS, 0, stream>>>(
        d_w, d_xq, d_out, rows, cols, tokens, ttype, wpt, blk);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Tensor-core (mma.sync) prefill kernel, 32-element weight family
// (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL).
//
// Replaces the dp4a inner dot with mma.sync m16n8k32 s32.s8.s8.s32.  Every
// type in this family is: dequant the weight block to int8 w8[32] (every value
// lands in the int8 range -- IQ4_NL table spans -127..113, the widest), let
// mma give the EXACT int32 dot sumi = sum_k w8[k]*a8[k], then apply the SAME
// per-block float scale in the SAME ascending block order as the dp4a path
// (dotq.cuh wk_vec_dot_*_q8_0_acc): Q4_1/Q5_1 add a sumy = sum a8 term.
// The integer dot is exact (no overflow: |sumi| <= 127*127*32 = 517760 <<
// 2^31) and the float ops are the same expressions in the same order, so the
// result is BIT-IDENTICAL to the dp4a tile kernel and the CPU reference.
// Verified standalone for Q8_0 (/tmp/mma_q8_0_test.cu): 0/2048 mismatched.
//
// All six use Q8_0 activation (act_bytes 34, f16 d @0 + int8 a8 @2..33), so
// the activation staging is shared; only the weight dequant (wk_mma_w8) and
// the optional sumy term differ.
//
// Tiling: one block = 8 warps = 128 weight rows (16/warp) x 8 tokens.  Each
// warp covers 16 consecutive rows for the same 8-token tile, so the mma A
// fragment is 16 rows x 32 k and B is 8 tokens x 32 k (one k32 mma per
// block b).  grid.x over 128-row groups, grid.y over 8-token tiles.
// ---------------------------------------------------------------------------

// Dequantize weight element `k` of native block at `wb` to its int8 form
// (the value mma multiplies by the activation int8).  Mirrors the per-type
// nibble layouts in vecdotq.cuh wk_vec_dot_*_q8_0_acc:
//   Q4_0/Q4_1/IQ4_NL: byte j -> element j (low nibble) and j+16 (high nibble);
//   Q5_0/Q5_1:        byte j/2 -> elements 2j, 2j+1 (q4 | high qh bit).
__device__ __forceinline__ int wk_mma_w8(int ttype, const unsigned char *wb, int k) {
    switch (ttype) {
    case WK_TT_Q8_0:
        return (int)(int8_t)wb[2 + k];
    case WK_TT_Q4_0:
        return (k < 16) ? (wb[2 + k] & 0x0F) - 8 : (int)(wb[2 + (k - 16)] >> 4) - 8;
    case WK_TT_Q4_1:
        return (k < 16) ? (wb[4 + k] & 0x0F) : (int)(wb[4 + (k - 16)] >> 4);
    case WK_TT_Q5_0: {
        const unsigned int qh = wk_ld_u32(wb + 2);
        const int q4 = (wb[6 + k / 2] >> (4 * (k & 1))) & 0x0F;
        return (q4 | (int)((qh >> k) & 1u) << 4) - 16;
    }
    case WK_TT_Q5_1: {
        const unsigned int qh = wk_ld_u32(wb + 4);
        const int q4 = (wb[8 + k / 2] >> (4 * (k & 1))) & 0x0F;
        return q4 | (int)((qh >> k) & 1u) << 4;
    }
    case WK_TT_IQ4_NL:
        return (k < 16) ? (int)kvalues_iq4nl[wb[2 + k] & 0x0F]
                        : (int)kvalues_iq4nl[wb[2 + (k - 16)] >> 4];
    default:
        return 0;  // unreachable: host validates ttype
    }
}

template<int Width> struct ExpertSlots {
    int expert;
    int slots[Width];
};
using ExpertTile = ExpertSlots<8>;
static_assert(sizeof(ExpertTile) == 9 * sizeof(int));

// 每个 CTA 算 16 行权重 × 8 行激活。四个 warp 分担 K 块；每块各自应用两侧比例。
// 寄存器坐标对应 PTX mma.m16n8k32 的 A/B fragment。34 字节块仅保证 2 字节对齐。
template<bool IndexedIQ4, int NT = 1, bool Tail = false>
static __global__ void wk_mmq_q32_wide(const unsigned char *w, const unsigned char *x,
                                       float *out, int rows, int blocks, int tokens,
                                       size_t stride, int repeat, const int *tile_count, const ExpertTile *tiles,
                                       const int *dst_pos = nullptr) {
    if constexpr (IndexedIQ4) {
        if (blockIdx.y >= *tile_count) return;
        w += tiles[blockIdx.y].expert * stride;
    }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * 16 + lane / 4;
    int token = blockIdx.y * (8 * NT) + lane / 4;
    if constexpr (IndexedIQ4) {
        const int slot = tiles[blockIdx.y].slots[lane / 4];
        token = slot >= 0 ? slot / repeat : tokens;
    }
    const int col = 4 * (lane % 4);
    float acc[NT][4] = {};
    for (int b = warp; b < blocks; b += 4) {
        wk_tile<16, 8, int> a;
        float dw[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // 末块的无效行复用最后一条有效行；整个 warp 一起执行 MMA，写回时屏蔽尾行。
            const int weight_row = Tail ? min(row + 8*i, rows - 1) : row + 8*i;
            const unsigned char *wb = w + ((size_t)weight_row * blocks + b) * (IndexedIQ4 ? 18 : 34);
            dw[i] = wk_f16_at(wb, 0);
            if constexpr (IndexedIQ4) {
                // 低、高半字节分别对应当前 32 列块的前、后 16 列。
                const int2 packed = wk_iq4nl_lut16(wk_ld_u32(wb + 2 + col), kvalues_iq4nl);
                a.x[i] = packed.x;
                a.x[i+2] = packed.y;
            } else {
                a.x[i] = wk_ld_u32(wb + 2 + col);
                a.x[i+2] = wk_ld_u32(wb + 18 + col);
            }
        }
        // 多个八行激活小块复用同一份权重寄存器，K 块与浮点归约次序保持一致。
#pragma unroll
        for (int t8 = 0; t8 < NT; ++t8) {
            wk_tile<16, 8, int> dot;
            wk_tile<8, 8, int> bfrag;
            float dx = 0;
            if (token + t8*8 < tokens) {
                const unsigned char *xb = x + ((size_t)(token + t8*8) * blocks + b) * 34;
                dx = wk_f16_at(xb, 0);
                bfrag.x[0] = wk_ld_u32(xb + 2 + col);
                bfrag.x[1] = wk_ld_u32(xb + 18 + col);
            }
            wk_mma::mma(dot, a, bfrag);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = 2 * (lane % 4) + i % 2;
                float scale = dw[i/2] * __shfl_sync(0xffffffff, dx, 4*t);
                acc[t8][i] += scale * dot.x[i];
            }
        }
    }
    __shared__ float partial[NT][4][4][32];
#pragma unroll
    for (int t8 = 0; t8 < NT; ++t8)
#pragma unroll
        for (int i = 0; i < 4; ++i) partial[t8][warp][i][lane] = acc[t8][i];
    __syncthreads();
    const int col_out = 2 * (lane % 4) + warp % 2;
#pragma unroll
    for (int t8 = 0; t8 < NT; ++t8) {
        const int t = IndexedIQ4 ? tiles[blockIdx.y].slots[col_out] : (int)blockIdx.y * (8*NT) + t8*8 + col_out;
        const int out_row = row + 8 * (warp/2);
        if ((!Tail || out_row < rows) && (IndexedIQ4 ? t >= 0 : t < tokens)) {
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) sum += partial[t8][j][warp][lane];
            const int od = dst_pos ? dst_pos[t] : t;
            out[(size_t)od * rows + out_row] = sum;
        }
    }
}

__global__ void wk_k_mmq_mma_q32(const unsigned char *__restrict__ w,
                                  const unsigned char *__restrict__ xq,
                                  float *__restrict__ out,
                                  int rows, int cols, int tokens, int ttype) {
    const WKQuantInfo info = wk_quant_info(ttype);
    const int block_bytes = info.block_bytes;
    const int nblk = cols / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int t0 = blockIdx.y * 8;
    if (r0 >= rows) return;

    const bool need_sumy = (ttype == WK_TT_Q4_1 || ttype == WK_TT_Q5_1);

    __shared__ int8_t sA[8 * 16 * 32];   // per-warp weight int8 (16 rows x 32 k)
    __shared__ int8_t sB[8 * 8 * 32];    // per-warp activation int8 (8 tok x 32 k)
    __shared__ int sSumy[8 * 8];         // per-warp per-token sum a8 (Q4_1/Q5_1 only)
    int8_t *sAw = sA + warp * 16 * 32;
    int8_t *sBw = sB + warp * 8 * 32;
    int *sumy = sSumy + warp * 8;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nblk; ++b) {
        // Weight int8: per-type dequant (wk_mma_w8), 16 rows x 32 k.
        for (int idx = lane; idx < 16 * 32; idx += 32) {
            int mp = idx / 32, k = idx % 32;
            const unsigned char *wb =
                w + (size_t)(r0 + mp) * (size_t)nblk * block_bytes + (size_t)b * block_bytes;
            sAw[mp * 32 + k] = (int8_t)wk_mma_w8(ttype, wb, k);
        }
        // Activation int8 (Q8_0 layout for all six types).
        for (int idx = lane; idx < 8 * 32; idx += 32) {
            int np = idx / 32, k = idx % 32;
            sBw[np * 32 + k] = (t0 + np < tokens)
                ? (int8_t)xq[(size_t)(t0 + np) * (size_t)nblk * 34 + (size_t)b * 34 + 2 + k] : 0;
        }
        __syncwarp();
        // Per-token sumy = sum a8, only for the _1 types.  Lanes 0..7 each sum
        // one token's 32 int8; the scale loop below reads all eight.
        if (need_sumy) {
            if (lane < 8) {
                int s = 0;
                for (int k = 0; k < 32; ++k) s += (int)(int8_t)sBw[lane * 32 + k];
                sumy[lane] = s;
            }
            __syncwarp();
        }
        wk_tile<16, 8, int> A_frag, D;
        wk_tile<8, 8, int> B_frag;
        wk_mma::load_ldmatrix(A_frag, (const int *)sAw, 8);
        wk_mma::load_ldmatrix(B_frag, (const int *)sBw, 8);
        wk_mma::mma(D, A_frag, B_frag);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int mp = wk_tile<16, 8, int>::get_i(l);
            const int np = wk_tile<16, 8, int>::get_j(l);
            const unsigned char *wb =
                w + (size_t)(r0 + mp) * (size_t)nblk * block_bytes + (size_t)b * block_bytes;
            const float dx = wk_f16_at(wb, 0);
            const float dy = wk_f16_at(xq + (size_t)(t0 + np) * (size_t)nblk * 34 + (size_t)b * 34, 0);
            acc[l] = __fadd_rn(acc[l], __fmul_rn(__fmul_rn(dx, dy), (float)D.x[l]));
            if (need_sumy) {
                const float mx = wk_f16_at(wb, 2);
                acc[l] = __fadd_rn(acc[l], __fmul_rn(__fmul_rn(mx, dy), (float)sumy[np]));
            }
        }
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int mp = wk_tile<16, 8, int>::get_i(l);
        const int np = wk_tile<16, 8, int>::get_j(l);
        if (t0 + np < tokens)
            out[(size_t)(t0 + np) * (size_t)rows + (size_t)(r0 + mp)] = acc[l];
    }
}

// ---------------------------------------------------------------------------
// Tensor-core (mma.sync) prefill kernel, 256-element K-family weight
// (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K).
//
// 每个线程块复用 64 行权重，计算 64 个提示位置。8 个线程并行解开一行的 256 个权重。
// Q2_K/Q3_K/Q6_K 每 16 个元素换比例，用 k16 MMA；Q4_K/Q5_K 每 32 个元素换比例，用 k32 MMA。
// 整数点积和 Q8_K 的分组和保持精确，最后按超块缩放并校正最小值。
// 把两个整数打包成 half2 的 32 位位型。min 校正的 f16 MMA 输入都是精确整数
// （min 0..63、q8_K 每 16 元素和 -2048..2032），f16 可无损表示。
static __device__ __forceinline__ unsigned wk_h2_from_i(int a, int b) {
    return (unsigned)__half_as_ushort(__int2half_rn(a)) |
           ((unsigned)__half_as_ushort(__int2half_rn(b)) << 16);
}

// f16 张量核 mma（m16n8k16），用于把 K 系的 min 校正一次算完。
// 输出/输入全部按标量引用传递，避免数组取地址导致局部内存 spill。
static __device__ __forceinline__ void wk_mma_f16_min(float &d0, float &d1, float &d2, float &d3,
                                                       unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                       unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template<int ttype>
__global__ void wk_k_mmq_mma_k256(const unsigned char *__restrict__ w,
                                   const unsigned char *__restrict__ xq,
                                   float *__restrict__ out,
                                   int rows, int cols, int tokens) {
    const WKQuantInfo info = wk_quant_info(ttype);
    const int block_bytes = info.block_bytes;
    const int nblk = cols / 256;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int warps = 4, token_tile = 64;
    const int r0 = blockIdx.x * (warps * 16) + warp * 16;
    const int tile_begin = blockIdx.y * token_tile;
    const bool need_bsum = (ttype == WK_TT_Q2_K || ttype == WK_TT_Q4_K || ttype == WK_TT_Q5_K);

    constexpr int SA_STRIDE = 256 + 16;
    __shared__ int8_t sA[warps * 16 * SA_STRIDE];
    constexpr int SB_STRIDE = 256 + 16;
    __shared__ int8_t sB[token_tile * SB_STRIDE];
    __shared__ int sScv[warps * 16 * 16];
    // 按超块一次写入共享，避免每个输出元素重复从全局读激活 d/bsum 与权重
    // d/min（旧实现对每个输出×每个超块都做这些全局读）。
    __shared__ float sDy[token_tile];
    __shared__ short sBsum[token_tile][16];
    __shared__ float sWd[warps * 16];
    __shared__ float sWdmin[warps * 16];
    __shared__ unsigned char sQ2Min[warps * 16 * 16];
    int8_t *sAw = sA + warp * 16 * SA_STRIDE;
    int *scv_w = sScv + warp * 16 * 16;
    float *sWd_w = sWd + warp * 16;
    float *sWdmin_w = sWdmin + warp * 16;
    unsigned char *sQ2Min_w = sQ2Min + warp * 16 * 16;

    float sums[token_tile / 8][4] = {};
    // fragment 行映射：l0/l1 属于 row_lo，l2/l3 属于 row_hi；l0/l2 是同
    // 一 token 列（np0），l1/l3 是下一列（np0+1）。
    const int row_lo = lane >> 2;
    const int row_hi = row_lo + 8;
    const int np0 = (lane & 3) * 2;

    for (int b = 0; b < nblk; ++b) {
        const unsigned char *wb0 =
            w + (size_t)r0 * (size_t)nblk * block_bytes + (size_t)b * block_bytes;
#pragma unroll
        for (int row = lane / 8; row < 16; row += 4) {
            if (r0 + row >= rows) continue;
            const unsigned char *wb = wb0 + (size_t)row * nblk * block_bytes;
            const int group = lane % 8;
            unsigned *dst = (unsigned *)(sAw + row * SA_STRIDE + group * 32);
            if constexpr (ttype == WK_TT_Q4_K || ttype == WK_TT_Q5_K) {
                unsigned char sc, mn;
                wk_get_scale_min_k4(group, wb + 4, &sc, &mn);
                scv_w[row * 16 + group * 2] = sc;
                scv_w[row * 16 + group * 2 + 1] = mn;
                if (group == 0) {
                    sWd_w[row] = wk_f16_at(wb, 0);
                    sWdmin_w[row] = wk_f16_at(wb, 2);
                }
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    constexpr int off = ttype == WK_TT_Q5_K ? 48 : 16;
                    unsigned value = (wk_ld_u32(wb + off + (group / 2) * 32 + w * 4) >> (4 * (group % 2))) & 0x0f0f0f0f;
                    if constexpr (ttype == WK_TT_Q5_K)
                        value |= ((wk_ld_u32(wb + 16 + w * 4) >> group) & 0x01010101) << 4;
                    dst[w] = value;
                }
            } else {
                for (int half = 0; half < 2; ++half) {
                    const int gi = group * 2 + half;
                    scv_w[row * 16 + gi] = wk_k_scale16<ttype>(wb, gi);
                    if constexpr (ttype == WK_TT_Q2_K)
                        sQ2Min_w[row * 16 + gi] = (unsigned char)(wb[gi] >> 4);
                }
                if (group == 0) {
                    if constexpr (ttype == WK_TT_Q2_K) {
                        sWd_w[row] = wk_f16_at(wb, 80);
                        sWdmin_w[row] = wk_f16_at(wb, 82);
                    } else if constexpr (ttype == WK_TT_Q3_K) {
                        sWd_w[row] = wk_f16_at(wb, 108);
                    } else if constexpr (ttype == WK_TT_Q6_K) {
                        sWd_w[row] = wk_f16_at(wb, 208);
                    }
                }
#pragma unroll
                for (int w = 0; w < 8; ++w) dst[w] = wk_k_word<ttype>(wb, group, w * 4);
            }
        }
        for (int t = (int)threadIdx.x; t < token_tile; t += (int)blockDim.x) {
            if (tile_begin + t < tokens) {
                const unsigned char *yb = xq + ((size_t)(tile_begin + t) * nblk + b) * 292;
                sDy[t] = wk_q8k_d(yb);
                if (need_bsum) {
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        sBsum[t][j] = (short)wk_ld_u16(yb + 260 + 2 * j);
                }
            } else {
                sDy[t] = 0.0f;
                if (need_bsum) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) sBsum[t][j] = 0;
                }
            }
        }
        for (int word = (int)threadIdx.x; word < token_tile * 64; word += (int)blockDim.x) {
            const int t = word / 64, col = word % 64;
            int *dst = (int *)(sB + t * SB_STRIDE);
            if (tile_begin + t < tokens) {
                const unsigned char *yb = xq + ((size_t)(tile_begin + t) * nblk + b) * 292;
                dst[col] = ((const int *)(yb + 4))[col];
            } else dst[col] = 0;
        }
        __syncthreads();

        // 每 lane 只用到 row_lo / row_hi 两行的比例与 min；按超块装进寄存器，
        // 面板循环里的 isum 累加和 min 校正不用再读共享内存。
        constexpr bool has_min = (ttype == WK_TT_Q2_K || ttype == WK_TT_Q4_K ||
                                  ttype == WK_TT_Q5_K);
        constexpr int ng = (ttype == WK_TT_Q4_K || ttype == WK_TT_Q5_K) ? 8 : 16;
        int sc_lo[ng], sc_hi[ng];
        if constexpr (ttype == WK_TT_Q4_K || ttype == WK_TT_Q5_K) {
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                sc_lo[g] = scv_w[row_lo * 16 + 2 * g];
                sc_hi[g] = scv_w[row_hi * 16 + 2 * g];
            }
        } else {
#pragma unroll
            for (int g = 0; g < 16; ++g) {
                sc_lo[g] = scv_w[row_lo * 16 + g];
                sc_hi[g] = scv_w[row_hi * 16 + g];
            }
        }
        const float wd_lo = sWd_w[row_lo], wd_hi = sWd_w[row_hi];
        float wdmin_lo = 0.0f, wdmin_hi = 0.0f;
        if constexpr (has_min) {
            wdmin_lo = sWdmin_w[row_lo];
            wdmin_hi = sWdmin_w[row_hi];
        }
        // min 校正的 A 片段只依赖权重（每超块一次）：16 行 × 16 个半组。
        // 直接从共享内存按 lane 选的组号读，不建 mn 数组（运行时下标会逼出
        // 局部内存，Q2_K 曾因此 REG 255 + 240B stack）。
        // Q4_K/Q5_K 的 min 以 32 元素为组，两个 16 元素半组重复同一个值。
        unsigned amin0 = 0, amin1 = 0, amin2 = 0, amin3 = 0;
        if constexpr (has_min) {
            const int t = lane & 3;
            if constexpr (ttype == WK_TT_Q2_K) {
                const int q2off_lo = row_lo * 16 + 2 * t;
                const int q2off_hi = row_hi * 16 + 2 * t;
                amin0 = wk_h2_from_i(sQ2Min_w[q2off_lo], sQ2Min_w[q2off_lo + 1]);
                amin1 = wk_h2_from_i(sQ2Min_w[q2off_hi], sQ2Min_w[q2off_hi + 1]);
                amin2 = wk_h2_from_i(sQ2Min_w[q2off_lo + 8], sQ2Min_w[q2off_lo + 9]);
                amin3 = wk_h2_from_i(sQ2Min_w[q2off_hi + 8], sQ2Min_w[q2off_hi + 9]);
            } else if constexpr (ttype == WK_TT_Q4_K || ttype == WK_TT_Q5_K) {
                const int m0 = (int)scv_w[row_lo * 16 + 2 * t + 1];
                const int m1 = (int)scv_w[row_hi * 16 + 2 * t + 1];
                const int m2 = (int)scv_w[row_lo * 16 + 2 * (4 + t) + 1];
                const int m3 = (int)scv_w[row_hi * 16 + 2 * (4 + t) + 1];
                amin0 = wk_h2_from_i(m0, m0);
                amin1 = wk_h2_from_i(m1, m1);
                amin2 = wk_h2_from_i(m2, m2);
                amin3 = wk_h2_from_i(m3, m3);
            }
        }

        wk_tile<16, 8, int> Af8[8];
        wk_tile<16, 4, int> Af16[16];
        if constexpr (ttype == WK_TT_Q4_K || ttype == WK_TT_Q5_K) {
#pragma unroll
            for (int g = 0; g < 8; ++g)
                wk_mma::load_ldmatrix(Af8[g], (const int *)(sAw + g * 32), SA_STRIDE / 4);
        } else {
            for (int g = 0; g < 16; ++g)
                wk_mma::load_ldmatrix(Af16[g], (const int *)(sAw + g * 16), SA_STRIDE / 4);
        }

#pragma unroll
        for (int panel = 0; panel < token_tile / 8; ++panel) {
            const int t0 = tile_begin + 8 * panel;
            float *acc = sums[panel];
            int isum[4] = {0, 0, 0, 0};
            if constexpr (ttype == WK_TT_Q4_K || ttype == WK_TT_Q5_K) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    wk_tile<16, 8, int> D;
                    wk_tile<8, 8, int> B;
                    wk_mma::load_ldmatrix(B, (const int *)(sB + panel * 8 * SB_STRIDE + g * 32), SB_STRIDE / 4);
                    wk_mma::mma(D, Af8[g], B);
                    isum[0] += sc_lo[g] * D.x[0];
                    isum[1] += sc_lo[g] * D.x[1];
                    isum[2] += sc_hi[g] * D.x[2];
                    isum[3] += sc_hi[g] * D.x[3];
                }
            } else {
                for (int g = 0; g < 16; ++g) {
                    wk_tile<8, 4, int> B_frag;
                    wk_tile<16, 8, int> D;
                    wk_mma::load_generic(B_frag, (const int *)(sB + panel * 8 * SB_STRIDE + g * 16), SB_STRIDE / 4);
                    wk_mma::mma(D, Af16[g], B_frag);
                    isum[0] += sc_lo[g] * D.x[0];
                    isum[1] += sc_lo[g] * D.x[1];
                    isum[2] += sc_hi[g] * D.x[2];
                    isum[3] += sc_hi[g] * D.x[3];
                }
            }

            // 当前 panel 只需要两列 token：tok_local0 (np0) 与 tok_local1 (np0+1)。
            const int tok0 = panel * 8 + np0;
            const int tok1 = tok0 + 1;
            const float dy0 = sDy[tok0], dy1 = sDy[tok1];
            float sms[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (has_min) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
                // Turing 没有 m16n8k16 f16，退回逐项整数乘加。
                int sum[4] = {0, 0, 0, 0};
                if constexpr (ttype == WK_TT_Q4_K || ttype == WK_TT_Q5_K) {
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int bs0 = (int)sBsum[tok0][2 * g] + (int)sBsum[tok0][2 * g + 1];
                        const int bs1 = (int)sBsum[tok1][2 * g] + (int)sBsum[tok1][2 * g + 1];
                        const int mlo = (int)scv_w[row_lo * 16 + 2 * g + 1];
                        const int mhi = (int)scv_w[row_hi * 16 + 2 * g + 1];
                        sum[0] += mlo * bs0;
                        sum[1] += mlo * bs1;
                        sum[2] += mhi * bs0;
                        sum[3] += mhi * bs1;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int bs0 = (int)sBsum[tok0][j], bs1 = (int)sBsum[tok1][j];
                        const int mlo = (int)sQ2Min_w[row_lo * 16 + j];
                        const int mhi = (int)sQ2Min_w[row_hi * 16 + j];
                        sum[0] += mlo * bs0;
                        sum[1] += mlo * bs1;
                        sum[2] += mhi * bs0;
                        sum[3] += mhi * bs1;
                    }
                }
                sms[0] = (float)sum[0];
                sms[1] = (float)sum[1];
                sms[2] = (float)sum[2];
                sms[3] = (float)sum[3];
#else
                // f16 MMA 一次算出 16 行 × 8 token 的 min 校正和：B 的列是
                // panel 内 8 个 token，lane 需取 token (lane>>2) 的四个 bsum。
                const int bt = lane & 3;
                const int btok = panel * 8 + (lane >> 2);
                const short *bs = sBsum[btok];
                const unsigned b0 = wk_h2_from_i((int)bs[2 * bt], (int)bs[2 * bt + 1]);
                const unsigned b1 = wk_h2_from_i((int)bs[8 + 2 * bt], (int)bs[8 + 2 * bt + 1]);
                wk_mma_f16_min(sms[0], sms[1], sms[2], sms[3],
                               amin0, amin1, amin2, amin3, b0, b1);
#endif
            }
            const int tkn0 = t0 + np0, tkn1 = tkn0 + 1;
            const bool ok0 = tkn0 < tokens, ok1 = tkn1 < tokens;
            const bool ok_lo = r0 + row_lo < rows, ok_hi = r0 + row_hi < rows;
            if constexpr (ttype == WK_TT_Q2_K) {
                if (ok0 && ok_lo) {
                    const float dall = __fmul_rn(dy0, wd_lo), dmin = __fmul_rn(dy0, wdmin_lo);
                    acc[0] = __fadd_rn(acc[0], __fmul_rn(dall, (float)isum[0]));
                    acc[0] = __fadd_rn(acc[0], __fmul_rn(-dmin, sms[0]));
                }
                if (ok1 && ok_lo) {
                    const float dall = __fmul_rn(dy1, wd_lo), dmin = __fmul_rn(dy1, wdmin_lo);
                    acc[1] = __fadd_rn(acc[1], __fmul_rn(dall, (float)isum[1]));
                    acc[1] = __fadd_rn(acc[1], __fmul_rn(-dmin, sms[1]));
                }
                if (ok0 && ok_hi) {
                    const float dall = __fmul_rn(dy0, wd_hi), dmin = __fmul_rn(dy0, wdmin_hi);
                    acc[2] = __fadd_rn(acc[2], __fmul_rn(dall, (float)isum[2]));
                    acc[2] = __fadd_rn(acc[2], __fmul_rn(-dmin, sms[2]));
                }
                if (ok1 && ok_hi) {
                    const float dall = __fmul_rn(dy1, wd_hi), dmin = __fmul_rn(dy1, wdmin_hi);
                    acc[3] = __fadd_rn(acc[3], __fmul_rn(dall, (float)isum[3]));
                    acc[3] = __fadd_rn(acc[3], __fmul_rn(-dmin, sms[3]));
                }
            } else if constexpr (ttype == WK_TT_Q3_K || ttype == WK_TT_Q6_K) {
                if (ok0 && ok_lo) acc[0] = __fadd_rn(acc[0], __fmul_rn(__fmul_rn(wd_lo, dy0), (float)isum[0]));
                if (ok1 && ok_lo) acc[1] = __fadd_rn(acc[1], __fmul_rn(__fmul_rn(wd_lo, dy1), (float)isum[1]));
                if (ok0 && ok_hi) acc[2] = __fadd_rn(acc[2], __fmul_rn(__fmul_rn(wd_hi, dy0), (float)isum[2]));
                if (ok1 && ok_hi) acc[3] = __fadd_rn(acc[3], __fmul_rn(__fmul_rn(wd_hi, dy1), (float)isum[3]));
            } else {
                if (ok0 && ok_lo) {
                    const float d = __fmul_rn(dy0, wd_lo), dmin = __fmul_rn(dy0, wdmin_lo);
                    acc[0] = __fadd_rn(acc[0], __fmul_rn(d, (float)isum[0]));
                    acc[0] = __fadd_rn(acc[0], __fmul_rn(-dmin, sms[0]));
                }
                if (ok1 && ok_lo) {
                    const float d = __fmul_rn(dy1, wd_lo), dmin = __fmul_rn(dy1, wdmin_lo);
                    acc[1] = __fadd_rn(acc[1], __fmul_rn(d, (float)isum[1]));
                    acc[1] = __fadd_rn(acc[1], __fmul_rn(-dmin, sms[1]));
                }
                if (ok0 && ok_hi) {
                    const float d = __fmul_rn(dy0, wd_hi), dmin = __fmul_rn(dy0, wdmin_hi);
                    acc[2] = __fadd_rn(acc[2], __fmul_rn(d, (float)isum[2]));
                    acc[2] = __fadd_rn(acc[2], __fmul_rn(-dmin, sms[2]));
                }
                if (ok1 && ok_hi) {
                    const float d = __fmul_rn(dy1, wd_hi), dmin = __fmul_rn(dy1, wdmin_hi);
                    acc[3] = __fadd_rn(acc[3], __fmul_rn(d, (float)isum[3]));
                    acc[3] = __fadd_rn(acc[3], __fmul_rn(-dmin, sms[3]));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int panel = 0; panel < token_tile / 8; ++panel) {
        const int t0 = tile_begin + 8 * panel;
        const float *acc = sums[panel];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int mp = wk_tile<16, 8, int>::get_i(l);
            const int np = wk_tile<16, 8, int>::get_j(l);
            if (t0 + np < tokens && r0 + mp < rows)
                out[(size_t)(t0 + np) * (size_t)rows + (size_t)(r0 + mp)] = acc[l];
        }
    }
}

static cudaError_t mmq_mma_launch(const unsigned char *d_w, const unsigned char *d_xq,
                                  float *d_out, int rows, int cols, int tokens, int ttype,
                                  cudaStream_t stream) {
    const dim3 grid((unsigned)((rows + 127) / 128), (unsigned)((tokens + 7) / 8));
    wk_k_mmq_mma_q32<<<grid, WK_MMQ_THREADS, 0, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype);
    return cudaGetLastError();
}

static cudaError_t mmq_mma_k_launch(const unsigned char *d_w, const unsigned char *d_xq,
                                    float *d_out, int rows, int cols, int tokens, int ttype,
                                    cudaStream_t stream) {
    const dim3 grid((rows + 63) / 64, (tokens + 63) / 64);
    #define LAUNCH_K(type) case type: wk_k_mmq_mma_k256<type><<<grid, 128, 0, stream>>>(d_w, d_xq, d_out, rows, cols, tokens); break
    switch (ttype) {
        LAUNCH_K(WK_TT_Q2_K);
        LAUNCH_K(WK_TT_Q3_K);
        LAUNCH_K(WK_TT_Q4_K);
        LAUNCH_K(WK_TT_Q5_K);
        LAUNCH_K(WK_TT_Q6_K);
        default: return cudaErrorInvalidValue;
    }
    #undef LAUNCH_K
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Tensor-core (mma.sync) prefill kernel, IQ family (256-element super-block).
//
// WHY THIS EXISTS
// ---------------
// The IQ types had no mma kernel: wk_launch_mul_mat_vec_tile returned -1 for
// them, so prefill fell back to the caller's thread-per-row kernel -- 35.8
// tok/s on 27B IQ3_XXS (66-token prefill, measured).  The dp4a *tile* kernel
// was measured slower still (19.3 tok/s) because it carries a 32-lane serial
// fold (`__shared__ float part[WARPS][TPERPASS][32]` + a lane-0 loop of 32
// `__fadd_rn`) whose only justification was reproducing wk_dot_row's exact
// b-ascending float association.
//
// That constraint is lifted (docs/cuda-elementwise-ulp.md: "bit-exact
// reproduction of CPU token ids is NOT the acceptance criterion"; kernel-level
// acceptance is MVCHECK's relative tolerance 2e-2).  With free association the
// reduction folds into the mma D fragment: mma.sync already yields the int32
// dot of a whole 32-element group in D.x[0..3] -- four int32 per lane, no
// cross-lane step at all.  There is no serial fold here to remove.
//
// SHAPE / ASSOCIATION
// -------------------
// One block = 8 warps = 128 weight rows (16 per warp) x 8 tokens.  Each warp
// stages 16 rows x 256 int8 of dequantized weight, the block shares one
// 8-token x 256 int8 activation tile.  IQ3_XXS carries one scale per 32
// elements (8 per super-block) and the k32 mma gives exactly the int32 dot of
// one 32-element group, so `isum[row] += ls[g] * D.x[l]` accumulates the 8
// groups in the integer domain (exact), and the float scaling is applied once
// at the end -- the same association wk_vec_dot_iq3_xxs_q8_k_acc uses
// (`0.25f * d * bsum`).
//
// DEQUANT IS THE REAL COST, SO IT IS DONE ONCE
// --------------------------------------------
// IQ3_XXS dequant is a grid lookup (iq3xxs_grid: uint32 -> 4 int8) plus a 7-bit
// sign expansion per 4-lane group.  Doing that per mma (16 groups per
// super-block, per row) would dominate.  Instead each lane unpacks a WHOLE row
// (16 lanes = 16 rows) into shared memory using the same __vsub4(g ^ m, m)
// byte-negation the dp4a path uses, and ldmatrix feeds mma from the staged
// int8: one __syncthreads() per super-block.
// ---------------------------------------------------------------------------

// Unpack one 32-element IQ3_XXS group from q3[0..7] and the 28-bit sign field
// into out[0..7], each holding 4 int8 (elements 0..3, 4..7, ... 28..31).
// Byte-identical to the dp4a path's __vsub4(iq3xxs_grid[..] ^ s, s).
__device__ __forceinline__ void wk_iq3xxs_group32(const unsigned char *q3,
                                                   unsigned int aux7, int out[8], const uint32_t *grid) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int sgn = wk_iq_signs8((aux7 >> (7 * l)) & 127u);
        const int g1 = (int)grid[q3[2 * l + 0]];
        const int g2 = (int)grid[q3[2 * l + 1]];
        const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
        const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
        out[2 * l + 0] = __vsub4(g1 ^ s0, s0);
        out[2 * l + 1] = __vsub4(g2 ^ s1, s1);
    }
}

// Per-32-element scale of IQ3_XXS: ls = 2*(aux32>>28) + 1 (always positive).
__device__ __forceinline__ int wk_iq3xxs_ls(const unsigned char *gas, int g) {
    return 2 * (int)(wk_ld_u32(gas + 4 * g) >> 28) + 1;
}

// Trait structs for the generic IQ kernel: plain constants plus a
// __device__-callable unpacker.  `group` is a plain (non-template) static
// function, which keeps nvcc's template substitution happy.
struct WKIq3Xxs {
    static constexpr int block_bytes = 98;
    // One scale per 32 elements, so both halves of a super-block group share it
    // and the k32 mma (which spans a whole 32-element group) applies it once.
    static constexpr bool scale16 = false;
    static constexpr int out_scale_q = 1;
    static constexpr int out_scale_den = 4;   // 0.25f
    __device__ static void group(const unsigned char *wb, int g, int p[8], int ls[2], const uint32_t *grid = iq3xxs_grid);
    /// The super-block's f16 `d`; overridden only by IQ1_M.
    __device__ static float d_of(const unsigned char *wb) { return wk_f16_at(wb, 0); }
};
struct WKIq3S {
    static constexpr int block_bytes = 110;
    static constexpr bool scale16 = false;
    static constexpr int out_scale_q = 1;
    static constexpr int out_scale_den = 1;   // 1.0f
    __device__ static void group(const unsigned char *wb, int g, int p[8], int ls[2], const uint32_t *grid = iq3s_grid);
    /// The super-block's f16 `d`; overridden only by IQ1_M.
    __device__ static float d_of(const unsigned char *wb) { return wk_f16_at(wb, 0); }
};
struct WKIq2S {
    static constexpr int block_bytes = 82;
    // IQ2_S 每半组各有一个比例，两个 16 元素点积必须分别缩放。
    static constexpr bool scale16 = true;
    static constexpr int out_scale_q = 1;
    static constexpr int out_scale_den = 8;   // 0.125f
    __device__ static void group(const unsigned char *wb, int g, int p[8], int ls[2]);
    /// The super-block's f16 `d`; overridden only by IQ1_M.
    __device__ static float d_of(const unsigned char *wb) { return wk_f16_at(wb, 0); }
};
// IQ4_XS: 136 B = d@0 (f16) | scales_h@2 (u16) | scales_l[4]@4 | qs[128]@8.
// A plain 4-bit codebook lookup (kvalues_iq4nl, i.e. the iq4nl alias) with NO
// sign table, ONE scale per 32 elements (so ls[0] == ls[1] here), and -- unlike
// IQ3_XXS -- a NEGATIVE-capable ls (the -32 bias), which is why the integer
// domain is the only sane place to accumulate it.
// Source of truth: ggml-quants.c dequantize_row_iq4_xs (line 2744) and
// ggml-common.h block_iq4_xs (line 454).  dp4a twin in this repo is
// vecdotq.cuh:710 wk_vec_dot_iq4_xs_q8_k_acc.
struct WKIq4Xs {
    static constexpr int block_bytes = 136;
    // ggml-quants.c 的 dequantize_row_iq4_xs 对每个 32 元素组只解一个比例。
    static constexpr bool scale16 = false;
    static constexpr int out_scale_q = 1;
    static constexpr int out_scale_den = 1;   // 1.0f
    __device__ static void group(const unsigned char *wb, int g, int p[8], int ls[2]);
    /// The super-block's f16 `d`; overridden only by IQ1_M.
    __device__ static float d_of(const unsigned char *wb) { return wk_f16_at(wb, 0); }
};
// IQ2_XXS: 66 B = d@0 (f16) | qs[32] @2, read as 8 x { a[0..3] (4 grid indices)
// + aux1 (u32) }.  iq2xxs_grid is u64 (8 uint8 magnitudes), the sign table is
// ksigns_iq2xs (7-bit codes -- NOT keven_signs), and the scale is ONE per 32
// elements from the top nibble of aux1, so -- like IQ3_XXS -- both halves of
// the group share ls[0] == ls[1] and the kernel runs k16 mma with 0.25f.
// Source of truth: ggml-quants.c dequantize_row_iq2_xxs (line 2500) and
// ggml-common.h block_iq2_xxs (line 240).  dp4a twin in this repo is
// vecdotq.cuh:498 wk_vec_dot_iq2_xxs_q8_k_acc.
struct WKIq2Xxs {
    static constexpr int block_bytes = 66;
    static constexpr bool scale16 = false;
    static constexpr int out_scale_q = 1;
    // 1/8, NOT IQ3_XXS's 1/4 -- see the derivation in group() below:
    //   db = d * (0.5f + hi) * 0.25f  and  ls = 2*hi + 1
    //   => db = d * ls * 0.125f, because 0.25*(0.5+hi) == 0.125*(2*hi+1).
    // The `2*hi` inside ls already absorbs a factor of two, so reusing
    // out_scale_den = 4 here doubles every output (MVCHECK: dev == 2 * cpu on
    // every row, mismatched=163839).
    static constexpr int out_scale_den = 8;   // 0.125f
    __device__ static void group(const unsigned char *wb, int g, int p[8], int ls[2]);
    /// The super-block's f16 `d`; overridden only by IQ1_M.
    __device__ static float d_of(const unsigned char *wb) { return wk_f16_at(wb, 0); }
};
// IQ2_XS: 74 B = d@0 (f16) | qs[32] @2, read as 16 uint16 | scales[8] @66.
// The uint16 at qs[2*ib32+l] is NOT two nibbles: bits 0..8 index iq2xs_grid
// (512 entries, u64 of 8 uint8 magnitudes), bits 9..15 are the 7-bit sign code.
// That is why this cannot share IQ2_XXS's unpacker even though the grid and the
// sign table are the same ones.
//
// Scale granularity is 16, NOT 32: dequantize_row_iq2_xs (ggml-quants.c:2528)
// builds db[0] from the low nibble of scales[ib32] and db[1] from the high
// nibble, and `l/2` selects between them, so elements 0..15 and 16..31 of a
// 32-element group carry DIFFERENT floats.  A k32 mma would mix them -- the
// same trap WKIq2S documents.  Hence scale16 = true.
//
// Source of truth: ggml-quants.c dequantize_row_iq2_xs (line 2517) and
// ggml-common.h block_iq2_xs (line 389).
struct WKIq2Xs {
    static constexpr int block_bytes = 74;
    static constexpr bool scale16 = true;
    static constexpr int out_scale_q = 1;
    // db = d * (0.5f + nib) * 0.25f, with ls = 2*nib + 1 the odd scale the
    // integer domain carries: 0.25*(0.5+nib) == 0.125*(2*nib+1), so the float
    // tail is 0.125f exactly (same identity as IQ2_XXS, so the same denominator).
    static constexpr int out_scale_den = 8;   // 0.125f
    __device__ static void group(const unsigned char *wb, int g, int p[8], int ls[2]);
    /// The super-block's f16 `d`; overridden only by IQ1_M.
    __device__ static float d_of(const unsigned char *wb) { return wk_f16_at(wb, 0); }
};

// IQ1_S: 50 B = d@0 (f16) | qs[32] @2 | qh[16] @34 (u16 x 16).
// Each group of 32 elements owns 4 `qs` bytes and one `qh` u16:
//   grid index = qs[l] | (((qh >> 3l) & 7) << 8)     -> iq1s_grid, 2048 entries
//   scale      = 2*((qh >> 12) & 7) + 1              -> ONE per 32 elements
//   delta      = (qh & 0x8000) ? -0.125 : +0.125
//
// Two things make this the awkward one:
//  * `iq1s_grid` holds SIGNED int8 (-1/0/+1), unlike the unsigned magnitude
//    tables the other traits expand.  It therefore needs no sign fold at all --
//    the u64's two halves drop straight into p[] as four int8 lanes each, which
//    is exactly what vecdotq.cuh:1200 does with dp4a.
//  * the +-0.125 delta is NOT an integer multiple of the scale.  The obvious
//    route is a separate float term built from q8_K's per-16 sums (that is what
//    wk_vec_dot_iq1_s_q8_k_part does, and what this kernel used to do).  The
//    cheaper route, and the one taken here, is to scale the whole grid by EIGHT
//    inside group(): 8*grid is +-8, so 8*grid +- 1 stays inside int8, the mma
//    computes an exact integer dot of the delta-included value, and
//    out_scale_den = 8 divides it back out (a power of two, so exact).  The
//    float tail is then a plain `d * isum`, and the bsum walk disappears.
//
// Source of truth: ggml-quants.c dequantize_row_iq1_s (line 2651) and
// ggml-common.h block_iq1_s (line 425).
struct WKIq1S {
    static constexpr int block_bytes = 50;
    static constexpr bool scale16 = false;
    static constexpr int out_scale_q = 1;
    // 8: group() folded delta into p[] at 1/8 scale (see the comment there), so
    // the integer dot comes out eight times too large.  8 is a power of two, so
    // this division is exact.
    static constexpr int out_scale_den = 8;
    __device__ static void group(const unsigned char *wb, int g, int p[8], int ls[2]);
    __device__ static float d_of(const unsigned char *wb) { return wk_f16_at(wb, 0); }
};

// IQ1_M: 56 B = qs[32] @0 | qh[16] @32 | scales[8] @48.
//   d          = an f16 whose bits are spread over the four u16s' nibbles
//                (dequantize_row_iq1_m:2686) -- the ONE type whose `d` is not
//                a stored f16, hence the `d_of` override.
//   grid index = qs[4g+l] | 0x700 bits from qh[2g + (l>>1)], shifted 8 for
//                even l and 4 for odd l
//   scale      = TWO 6-bit values per group: scales[g>>1] bits
//                (g&1)*6+0..2 for l=0,1 and (g&1)*6+3..5 for l=2,3
//   delta      = +-0.125 per EIGHT elements: qh[2g+(l>>1)] bit 0x08 for even l,
//                0x80 for odd l
//
// The l -> qh group mapping is `l >> 1`, NOT `l & 1`: l=0,1 read qh[2g] and
// l=2,3 read qh[2g+1], while the SHIFT alternates within each pair
// (`8 - 4*(l%2)`, i.e. 8 for even l).  Swapping the two turns the grid index
// into a rotation of the real one, which still looks like a plausible int8
// operand and still passes every single-component probe.  That confusion, plus
// an oracle that repeated it, is what cost this trait several rounds: both
// sides agreed with each other and both disagreed with ggml.
//
// delta is per EIGHT elements here, but it costs nothing extra: all eight bytes
// of one 8-element chunk share a sign, so the same x8 trick IQ1_S uses applies l
// by l.  (An earlier version built per-8 activation sums in shared memory to add
// delta as a separate term -- q8_K's bsums are per-16 and cannot express a per-8
// sum -- and it read the wrong token row.  Folding delta into p[] removes the
// need for that array entirely, and with it the whole class of bug.)
struct WKIq1M {
    static constexpr int block_bytes = 56;
    static constexpr bool scale16 = true;
    static constexpr int out_scale_q = 1;
    // 8: group() folded delta into p[] at 1/8 scale, exactly as IQ1_S does.
    static constexpr int out_scale_den = 8;
    __device__ static void group(const unsigned char *wb, int g, int p[8], int ls[2]);
    __device__ static float d_of(const unsigned char *wb);
};


/// Pack four int8 values into one int32 (little-endian byte order: a is byte 0).
/// Only used where the integer operand is NOT the raw table entry -- IQ1_S and
/// IQ1_M scale their grids by 8 to fold the +-0.125 delta in, which has to be
/// done per element.  Every other trait gets its p[] from the table directly,
/// via the sign tricks documented on each of them.
__device__ __forceinline__ int wk_iq_pack8(int a, int b, int c, int d) {
    return (int)(((unsigned int)(a) & 0xFFu) | (((unsigned int)(b) & 0xFFu) << 8) |
                 (((unsigned int)(c) & 0xFFu) << 16) | (((unsigned int)(d) & 0xFFu) << 24));
}

// Per-type unpacker for the generic IQ tensor-core kernel below: decompose one
// 32-element group of a 256-element super-block into 8 int32 of int8 and
// return that group's integer scale `ls`.
__device__ void WKIq3Xxs::group(const unsigned char *wb, int g, int p[8], int ls[2], const uint32_t *grid) {
    // gas[4g] packs four 7-bit sign codes plus the 4-bit group scale.
    // IQ3_XXS has ONE scale per 32 elements, so both halves share it.
    const unsigned int aux32 = wk_ld_u32(wb + 66 + 4 * g);
    wk_iq3xxs_group32(wb + 2 + 8 * g, aux32 & 0x0FFFFFFFu, p, grid);
    ls[0] = ls[1] = 2 * (int)(aux32 >> 28) + 1;
}

__device__ void WKIq3S::group(const unsigned char *wb, int g, int p[8], int ls[2], const uint32_t *grid) {
    // IQ3_S differs from IQ3_XXS in three ways, all handled here: the grid
    // index needs a 9th bit from qh[g], the sign field is a plain 8-bit mask
    // per 4-lane chunk (signs[4g+l] * 0x01010101, no 7-bit expansion), and the
    // group scale is a nibble of scales[g>>1] rather than the top of gas.
    const unsigned char *qs = wb + 2 + 8 * g;
    const unsigned int qh = wb[66 + g];
    const unsigned char *signs = wb + 74 + 4 * g;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int i1 = (unsigned int)qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256u);
        const unsigned int i2 = (unsigned int)qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
        const unsigned int sgn = (unsigned int)signs[l] * 0x01010101u;
        const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
        const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
        p[2 * l + 0] = __vsub4((int)grid[i1] ^ s0, s0);
        p[2 * l + 1] = __vsub4((int)grid[i2] ^ s1, s1);
    }
    // One scale per 32 elements, so both halves share it.
    const unsigned char sc = wb[106 + (g >> 1)];
    const unsigned int nib = (g & 1) ? (unsigned int)(sc >> 4) : (unsigned int)(sc & 0xF);
    ls[0] = ls[1] = 2 * (int)nib + 1;
}

// BLOCK_BYTES: weight block size of the type; GROUP(i) -> wk_iq_group_*.

__device__ void WKIq2S::group(const unsigned char *wb, int g, int p[8], int ls[2]) {
    // 82 B = d@0 | qs[32]@2 | qh[8]@66 | scales[8]@74 | signs[32]@34
    // (`signs` is NOT a separate field: the reference reads it at qs+32, i.e.
    // the block's byte 34, and each of its bytes packs 8 sign bits.)
    // iq2s_grid is u64: 8 uint8 of magnitude per entry, so one 8-value chunk
    // needs no packing tricks -- just two uint32 halves.
    const unsigned char *qs = wb + 2 + 4 * g;
    const unsigned int qh = wb[66 + g];
    const unsigned char *signs = wb + 34 + 4 * g;
    for (int l = 0; l < 4; ++l) {
        const unsigned int idx = (unsigned int)qs[l] | ((qh << (8 - 2 * l)) & 0x300u);
        const unsigned long long gv = iq2s_grid[idx];
        const int g1 = (int)(gv & 0xFFFFFFFFull);
        const int g2 = (int)(gv >> 32);
        const unsigned int sgn = (unsigned int)signs[l] * 0x01010101u;
        const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
        const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
        p[2 * l + 0] = __vsub4(g1 ^ s0, s0);
        p[2 * l + 1] = __vsub4(g2 ^ s1, s1);
    }
    // IQ2_S is the one IQ type with 16-element scale granularity: scales[g]
    // holds ls1 in its low nibble (elements 0..15 of the group) and ls2 in its
    // high nibble (elements 16..31).  That is exactly why this kernel uses k16
    // mma: a k32 D fragment would span both scales and could only apply one.
    const unsigned char sc = wb[74 + g];
    ls[0] = 2 * (int)(sc & 0xF) + 1;
    ls[1] = 2 * (int)(sc >> 4) + 1;
}

__device__ void WKIq4Xs::group(const unsigned char *wb, int g, int p[8], int ls[2]) {
    // 与 dequantize_row_iq4_xs 的低、高半字节顺序一致，查表保留有符号字节。
    const unsigned short h = wk_ld_u16(wb + 2);
    const unsigned char *sc_l = wb + 4;
    const unsigned char *qs = wb + 8 + 16 * g;
    const unsigned char sc = sc_l[g >> 1];
    const unsigned int nib = (g & 1) ? (unsigned int)(sc >> 4) : (unsigned int)(sc & 0xF);
    const int l = (int)nib | (int)(((unsigned int)h >> (2 * g)) & 3u) << 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int2 decoded = wk_iq4nl_lut16(wk_ld_u32(qs + 4 * q), kvalues_iq4nl);
        p[q] = decoded.x;
        p[4 + q] = decoded.y;
    }
    ls[0] = ls[1] = l - 32;
}

__device__ void WKIq2Xxs::group(const unsigned char *wb, int g, int p[8], int ls[2]) {
    // 66 B = d@0 (f16) | qs[32]@2.  Group g owns the 8 bytes at qs + 8*g:
    //   a[0..3] = four iq2xxs_grid indices, +4 = aux1
    //     aux1 bits 7*l+0..7*l+6 -> 7-bit sign code for the l-th chunk of 8
    //     aux1 bits 28..31       -> (db/d factor) - 1, i.e. ls = 2*hi + 1
    // Element order is l*8 + j (dequantize_row_iq2_xxs:2500), i.e. the grid's
    // 8 magnitude bytes are CONSECUTIVE elements, whereas p[q] holds elements
    // 4q..4q+3.  So each 8-byte grid straddles two p[] ints: the low uint32
    // (bytes j=0..3) lands in p[2l], the high uint32 (j=4..7) in p[2l+1].
    // Signs: exactly the IQ3_XXS trick -- wk_iq_signs8 expands the 7-bit code
    // into one 0xFF/0x00 byte per element, __vcmpne4 turns the byte selection
    // into a 0xFFFFFFFF/0 int, and __vsub4(g ^ m, m) negates the marked bytes
    // (bit-identical to the scalar `signs & kmask_iq2xs[j] ? -1 : 1`, and free
    // of the branch loop).  iq2xxs_grid bytes are unsigned 0..255 magnitudes,
    // so they are taken with & 0xFF and fed to __vcmpne4/__vsub4 as unsigned
    // byte lanes -- no int8 sign extension to pollute neighbouring bytes (the
    // IQ4_XS bug was the opposite: a genuinely signed int8 table).
    const unsigned int aux1 = wk_ld_u32(wb + 2 + 8 * g + 4);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int sgn = wk_iq_signs8((aux1 >> (7 * l)) & 127u);
        const unsigned long long grid = iq2xxs_grid[wb[2 + 8 * g + l]];
        const int g1 = (int)(unsigned int)(grid & 0xFFFFFFFFull);
        const int g2 = (int)(unsigned int)(grid >> 32);
        const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
        const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
        p[2 * l + 0] = __vsub4(g1 ^ s0, s0);
        p[2 * l + 1] = __vsub4(g2 ^ s1, s1);
    }
    // ONE (always positive, odd) scale per 32 elements, so both halves share
    // it.  ls = 2*(aux1>>28) + 1.  With db = d*(0.5f + hi)*0.25f that leaves
    // a float factor of 0.125f (out_scale_den = 8), NOT IQ3_XXS's 0.25f:
    // 0.25*(0.5+hi) == 0.125*(2*hi+1) exactly (both are powers of two times an
    // odd integer, so the identity is bit-exact in f32).
    ls[0] = ls[1] = 2 * (int)(aux1 >> 28) + 1;
}

__device__ void WKIq2Xs::group(const unsigned char *wb, int g, int p[8], int ls[2]) {
    // Group g owns the four uint16 at qs + 8*g (2 bytes each).  Element order is
    // l*8 + j (dequantize_row_iq2_xs:2530), so each 8-byte grid straddles two
    // p[] ints exactly like IQ2_XXS: low four magnitude bytes -> p[2l], high
    // four -> p[2l+1].
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int q = (unsigned int)wb[2 + 8 * g + 2 * l]
                             | ((unsigned int)wb[2 + 8 * g + 2 * l + 1] << 8);
        const unsigned int sgn = wk_iq_signs8((q >> 9) & 127u);
        const unsigned long long grid = iq2xs_grid[q & 511u];
        const int g1 = (int)(unsigned int)(grid & 0xFFFFFFFFull);
        const int g2 = (int)(unsigned int)(grid >> 32);
        const int s0 = __vcmpne4(sgn & 0x08040201u, 0u);
        const int s1 = __vcmpne4(sgn & 0x80402010u, 0u);
        p[2 * l + 0] = __vsub4(g1 ^ s0, s0);
        p[2 * l + 1] = __vsub4(g2 ^ s1, s1);
    }
    // 16-element granularity: scales[g] low nibble -> elements 0..15, high
    // nibble -> 16..31.  ls must be the same odd integer the float side divides
    // out (2*nib + 1), and the kernel applies ls[0] to the first group of 16 and
    // ls[1] to the second when scale16 is set.
    const unsigned char sc = wb[66 + g];
    ls[0] = 2 * (int)(sc & 0x0F) + 1;
    ls[1] = 2 * (int)(sc >> 4) + 1;
}

__device__ float WKIq1M::d_of(const unsigned char *wb) {
    // dequantize_row_iq1_m:2686 -- iq1m_scale_t.u16 is assembled from four
    // nibbles: sc[0]'s HIGH nibble is bits 12..15, sc[1]'s high nibble 8..11,
    // sc[2]'s high nibble 4..7, and sc[3]'s LOW nibble 0..3.
    const unsigned int sc0 = wk_ld_u16(wb + 48), sc1 = wk_ld_u16(wb + 50);
    const unsigned int sc2 = wk_ld_u16(wb + 52), sc3 = wk_ld_u16(wb + 54);
    const unsigned int u = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                           ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    const unsigned char b[2] = { (unsigned char)(u & 0xFFu), (unsigned char)(u >> 8) };
    return wk_ld_scale(b);
}

__device__ void WKIq1M::group(const unsigned char *wb, int g, int p[8], int ls[2]) {
    // Group g owns qs + 4*g and the TWO qh bytes at 32 + 2 * g (one per 16
    // elements).  Element order is l*8 + j, so the grid's low uint32 is p[2l]
    // and its high uint32 p[2l+1] -- the same shape as IQ1_S.
    // delta is +-0.125 PER EIGHT ELEMENTS here (one sign per l), so all eight
    // bytes of p[2l], p[2l+1] carry the SAME sign -- which is exactly the shape
    // IQ1_S's x8 trick handles, one l at a time.  That is why this trait needs
    // no per-8 activation sums: the delta rides in the integer operand.
    const unsigned int qh0 = wb[32 + 2 * g + 0];
    const unsigned int qh1 = wb[32 + 2 * g + 1];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        // l = 0,1 take the 9th..11th index bits from qh0, l = 2,3 from qh1, and
        // within each pair the even l shifts by 8, the odd by 4
        // (dequantize_row_iq1_m:2694-2697).
        // l = 0,1 come from qh[0]; l = 2,3 from qh[1] -- `l >> 1`, NOT `l & 1`.
        // The shift alternates within each PAIR: even l by 8, odd l by 4
        // (ggml's `8 - 4*(l%2)`).  Confusing the two groups reads the other
        // qh byte and yields a plausible-looking but rotated grid, which is
        // why every single-block probe "passed" while the engine did not.
        const unsigned int hi = ((l < 2) ? qh0 : qh1) << ((l & 1) ? 4 : 8);
        const unsigned int idx = (unsigned int)wb[4 * g + l] | (hi & 0x700u);
        const unsigned long long grid = iq1s_grid[idx & 2047u];
        // sign bits: qh[2g]&0x08 (l=0), &0x80 (l=1), qh[2g+1]&0x08 (l=2),
        // &0x80 (l=3) -- dequantize_row_iq1_m:2699.
        const int dsign = (((l < 2) ? qh0 : qh1) & ((l & 1) ? 0x80u : 0x08u)) ? -1 : 1;
        p[2 * l + 0] = wk_iq_pack8((int)(int8_t)(grid & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 8) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 16) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 24) & 0xFFull) * 8 + dsign);
        p[2 * l + 1] = wk_iq_pack8((int)(int8_t)((grid >> 32) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 40) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 48) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 56) & 0xFFull) * 8 + dsign);
    }
    // TWO 6-bit scales per group (dequantize_row_iq1_m:2690).  The integer
    // domain carries (2*hi + 1), the same odd-scale convention as IQ1_S.
    const unsigned int scw = wk_ld_u16(wb + 48 + 2 * (g >> 1));
    const unsigned int base = (g & 1) ? 6u : 0u;
    ls[0] = 2 * (int)((scw >> (base + 0)) & 7u) + 1;
    ls[1] = 2 * (int)((scw >> (base + 3)) & 7u) + 1;
}

__device__ void WKIq1S::group(const unsigned char *wb, int g, int p[8], int ls[2]) {
    // 50 B = d@0 (f16) | qs[32]@2 | qh[16]@34.  Group g owns qs + 4*g and the
    // u16 at qh + 2 * g.  Element order is l*8 + j, so the grid's two uint32
    // halves land in p[2l] and p[2l+1] -- same shape as IQ2_XXS, except the
    // table is already int8 so there is no sign expansion to do.
    const unsigned int qh = (unsigned int)wb[34 + 2 * g]
                          | ((unsigned int)wb[34 + 2 * g + 1] << 8);
    // The quantized value is ls*(grid + delta) with delta = +-0.125, and 0.125
    // is not an integer, so the naive route is a separate float term.  Instead
    // scale the whole grid by EIGHT and carry delta as +-1 in the integer
    // domain:  8*grid + 8*delta = 8*grid +- 1, exact, and out_scale_den = 8
    // gives the factor back at the end.  8*grid is +-8 so 8*grid +- 1 stays
    // inside int8's range -- the mma needs int8, and +-9 fits.
    //
    // This removes the delta from the float tail entirely: no bsum walk, no
    // per-8 partial sums, no separate code path.  It also means the operand is
    // no longer the raw table entry, so the eight bytes are packed here instead
    // of copying the u64's two halves.
    const int dsign = (qh & 0x8000u) ? -1 : 1;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned int idx = (unsigned int)wb[2 + 4 * g + l]
                               | (((qh >> (3 * l)) & 7u) << 8);
        const unsigned long long grid = iq1s_grid[idx & 2047u];
        p[2 * l + 0] = wk_iq_pack8((int)(int8_t)(grid & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 8) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 16) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 24) & 0xFFull) * 8 + dsign);
        p[2 * l + 1] = wk_iq_pack8((int)(int8_t)((grid >> 32) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 40) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 48) & 0xFFull) * 8 + dsign,
                                    (int)(int8_t)((grid >> 56) & 0xFFull) * 8 + dsign);
    }
    // ONE scale per 32 elements, so both halves share it.
    ls[0] = ls[1] = 2 * (int)((qh >> 12) & 7u) + 1;
}

// 对应 ggml-cuda/mmid.cu 的 ids_dst：每个分块记录同一专家的原输出槽。
// 同一专家内按原槽位递增排列。各 warp 扫描连续区间，块内前缀和给出其写入起点。
template<int Width>
static __global__ void group_expert_slots(const int *ids, int count, int *tile_count, ExpertSlots<Width> *tiles) {
    constexpr int Warps = 8;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, expert = blockIdx.x;
    const int chunks = (count + 31) / 32;
    const int begin = 32 * (chunks * warp / Warps), end = 32 * (chunks * (warp + 1) / Warps);
    int matches = 0;
    for (int base = begin; base < end; base += 32) {
        const int i = base + lane;
        matches += __popc(__ballot_sync(0xffffffff, i < count && ids[i] == expert));
    }
    __shared__ int starts[Warps], first, total;
    if (!lane) starts[warp] = matches;
    __syncthreads();
    if (!tid) {
        int sum = 0;
        for (int w = 0; w < Warps; ++w) {
            int n = starts[w];
            starts[w] = sum;
            sum += n;
        }
        total = sum;
        first = sum ? atomicAdd(tile_count, (sum + Width - 1) / Width) : 0;
    }
    __syncthreads();
    if (!total) return;
    int offset = starts[warp];
    for (int base = begin; base < end; base += 32) {
        const int i = base + lane;
        const bool hit = i < count && ids[i] == expert;
        const unsigned mask = __ballot_sync(0xffffffff, hit);
        if (hit) {
            const int j = offset + __popc(mask & ((1u << lane) - 1));
            auto &tile = tiles[first + j / Width];
            if (!(j % Width)) tile.expert = expert;
            tile.slots[j % Width] = i;
        }
        offset += __popc(mask);
    }
    if (total % Width && tid >= total % Width && tid < Width) tiles[first + total / Width].slots[tid] = -1;
}

#ifndef WK_CUDA_TURING
// NVFP4 权重在 TF32 中可精确表示；激活保留 FP32 指数，按 TF32 精度舍入。
// 一个 warp 计算 16 个权重行 × 8 个路由槽，分组后解码的权重由这八列共用。
static __device__ void grouped_nvfp4_tf32(const unsigned char *weights, size_t stride, const float *x,
                                     float *out, int rows, int cols, int repeat,
                                     int expert, const int *slots) {
    const int lane = threadIdx.x % 32, group = lane / 4, col = lane % 4;
    const int row = blockIdx.x * 16 + group;
    const int slot = slots[group];
    const unsigned char *w = weights + expert * stride + (size_t)row * (cols / 64) * 36;
    const float *v = x + (size_t)(max(slot, 0) / repeat) * cols;
    float acc[4] = {};
    for (int b = 0; b < cols / 64; ++b) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            unsigned packed[2];
            float scale[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned char *wb = w + (size_t)r * 8 * (cols / 64) * 36 + b * 36;
                const unsigned e = wb[sub], exp = (e >> 3) & 15;
                scale[r] = e == 127 ? 0 : (exp ? __uint_as_float(((exp + 119) << 23) | ((e & 7) << 20)) : (e & 7) / 1024.f);
                packed[r] = wb[4 + sub * 8 + col] | (wb[8 + sub * 8 + col] << 8);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned a[4], act[2];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q = (packed[i % 2] >> ((i / 2) * 8 + h * 4)) & 15;
                    int n = (0xc8643210u >> (4 * (q & 7))) & 15;
                    a[i] = __float_as_uint((q & 8 ? -n : n) * scale[i % 2]);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float value = v[b * 64 + sub * 16 + h * 8 + i * 4 + col];
                    asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(act[i]) : "f"(value));
                }
                asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(act[0]), "r"(act[1]));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int dst = slots[col * 2 + i % 2];
        if (dst >= 0) out[(size_t)dst * rows + row + i / 2 * 8] = acc[i];
    }
}
// 每个输入行只转换一次。按二次幂平移指数，使该行的正规数在 F16 中
// 保留 10 位尾数。跨度过宽、极端指数或非有限值交回原 TF32 路径。
static __global__ void pack_scaled_half(const float *x, __half *packed, float *restore, int cols) {
    const int row = blockIdx.x, tid = threadIdx.x;
    x += (size_t)row * cols;
    packed += (size_t)row * cols;
    int lo = 255, hi = 0;
    for (int c = tid; c < cols; c += blockDim.x) {
        const unsigned bits = __float_as_uint(x[c]) & 0x7fffffff;
        if (bits) {
            int e = bits >> 23;
            lo = min(lo, e);
            hi = max(hi, e);
        }
    }
    __shared__ int lows[4], highs[4];
    for (int d = 16; d; d >>= 1) {
        lo = min(lo, __shfl_down_sync(0xffffffff, lo, d));
        hi = max(hi, __shfl_down_sync(0xffffffff, hi, d));
    }
    if (!(tid % 32)) { lows[tid / 32] = lo; highs[tid / 32] = hi; }
    __syncthreads();
    lo = min(min(lows[0], lows[1]), min(lows[2], lows[3]));
    hi = max(max(highs[0], highs[1]), max(highs[2], highs[3]));
    bool safe = lo == 255 && hi == 0;
    safe |= lo >= 40 && hi <= 216 && hi - lo <= 28;
    const int shift = hi ? 141 - hi : 0;
    if (!tid) restore[row] = safe ? __uint_as_float((127 - shift) * 0x800000u) : 0.f;
    if (safe) {
        const float scale = __uint_as_float((127 + shift) * 0x800000u);
        for (int c = tid; c < cols; c += blockDim.x) packed[c] = __float2half_rn(x[c] * scale);
    }
}

// 两个相邻 E2M1 半字节解码值均可精确表示为 F16，其低字节恒为零。
static __device__ unsigned nvfp4_pair(unsigned q, __half2 scale) {
    unsigned a = q & 7, b = (q >> 8) & 7;
    unsigned high = __byte_perm(0x3e3c3800, 0x46444240, a | (b << 4));
    unsigned bits = ((high & 255) << 8) | ((high & 0xff00) << 16)
                  | ((q & 8) << 12) | ((q & 0x800) << 20);
    unsigned out;
    asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(out) : "r"(bits), "r"(__half_as_ushort(__low2half(scale)) * 0x10001u));
    return out;
}

template<int Groups>
static __global__ void grouped_nvfp4(const unsigned char *weights, size_t stride, const float *x,
        float *out, int rows, int cols, int repeat, const int *tile_count, const ExpertSlots<8 * Groups> *tiles,
        const __half *packed, const float *restore) {
    if (blockIdx.y >= *tile_count) return;
    const auto &tile = tiles[blockIdx.y];
    const int lane = threadIdx.x % 32, group = lane / 4, col = lane % 4;
    const unsigned *v[Groups];
    float factor[Groups];
    bool live[Groups];
    int fallback = 0;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int slot = tile.slots[8 * g + group];
        const int token = max(slot, 0) / repeat;
        live[g] = slot >= 0;
        factor[g] = restore[token];
        if (__any_sync(0xffffffff, slot >= 0 && factor[g] == 0.f)) {
            fallback |= 1 << g;
            if (threadIdx.x < 32) grouped_nvfp4_tf32(weights, stride, x, out, rows, cols, repeat,
                                                      tile.expert, tile.slots + 8 * g);
        }
        v[g] = reinterpret_cast<const unsigned *>(packed + (size_t)token * cols);
    }
    if (fallback == (1 << Groups) - 1) return;
    const int row = blockIdx.x * 16 + group;
    const int blocks = cols / 64;
    const unsigned char *w = weights + tile.expert * stride + (size_t)row * blocks * 36;
    float acc[Groups][4] = {};
    for (int b = threadIdx.x / 32; b < blocks; b += 4) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            unsigned a[4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned char *wb = w + ((size_t)r * 8 * blocks + b) * 36;
                const unsigned e = wb[sub], exp = (e >> 3) & 15;
                float d = e == 127 ? 0.f : (exp ? __uint_as_float(((exp + 120) << 23) | ((e & 7) << 20)) : (e & 7) / 512.f);
                __half2 scale = __float2half2_rn(d);
                unsigned q = wk_ld_u16(wb + 4 + sub*8 + col*2);
                a[r] = nvfp4_pair(q, scale);
                a[r+2] = nvfp4_pair(q >> 4, scale);
            }
            // 解包一次供两个八槽小块复用；指数超出 F16 范围的小块已单独写回。
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                if (Groups > 1 && (fallback & (1 << g))) continue;
                unsigned x0 = live[g] ? v[g][b*32 + sub*8 + col] : 0;
                unsigned x1 = live[g] ? v[g][b*32 + sub*8 + col+4] : 0;
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(acc[g][0]), "+f"(acc[g][1]), "+f"(acc[g][2]), "+f"(acc[g][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x0), "r"(x1));
            }
        }
    }
    // 四个 warp 沿 64 列块分担 K，固定顺序合并四份 FP32 部分和。
    const int warp = threadIdx.x / 32;
    __shared__ float partial[Groups][4][4][32];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) partial[g][warp][i][lane] = acc[g][i];
    }
    __syncthreads();
    const int t = col * 2 + warp % 2;
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        if (Groups > 1 && (fallback & (1 << g))) continue;
        const float scale = __shfl_sync(0xffffffff, factor[g], t * 4);
        const int dst = tile.slots[8 * g + t];
        if (dst >= 0) {
            float sum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) sum += partial[g][i][warp][lane];
            out[(size_t)dst * rows + row + warp / 2 * 8] = sum * scale;
        }
    }
}
#endif

// ggml-quants.c 的 dequantize_row_q4_K：每组 32 个值共享 scale 和 min。
struct WKGroupedQ4K {
    static constexpr int block_bytes = 144, out_scale_den = 1;
    static constexpr bool scale16 = false;
    __device__ static float d_of(const unsigned char *wb) { return wk_f16_at(wb, 0); }
    __device__ static void group(const unsigned char *wb, int g, int words[8], int factors[2]) {
        unsigned char scale, minimum;
        wk_get_scale_min_k4(g, wb + 4, &scale, &minimum);
        factors[0] = scale;
        factors[1] = minimum;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            words[k] = (wk_ld_u32(wb + 16 + (g / 2) * 32 + k * 4) >> (4 * (g % 2))) & 0x0f0f0f0f;
    }
};
// 四个 warp 按固定次序合并部分和；无效的尾槽不写输出。
template<int Groups>
static __device__ __forceinline__ void store_grouped_tile(const float (&acc)[Groups][4],
        float (&partial)[Groups][4][4][32], const ExpertSlots<8*Groups> &tile,
        float *out, int first_row, int rows, const int *dst_pos = nullptr, bool swiglu = false) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, col = lane % 4, group = lane / 4;
#pragma unroll
    for (int t = 0; t < Groups; ++t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) partial[t][warp][i][lane] = acc[t][i];
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < Groups; ++t) {
        const int dst = tile.slots[8*t + 2*col + warp%2];
        if (dst >= 0) {
            float total = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) total += partial[t][w][warp][lane];
            const int od = dst_pos ? dst_pos[dst] : dst;
            float *cell = &out[(size_t)od * rows + first_row + group + 8*(warp/2)];
            if (swiglu) {
                const float gate = *cell;
                *cell = __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, expf(-gate))), total);
            } else *cell = total;
        }
    }
}

// 一个 warp 处理相邻的两个 32 元素组。每个线程直接从四位权重装配
// mma.m16n8k32 对应的四字节片段，四组八槽激活共用这两个片段。
template<class Format, int Blocks>
static __global__ void grouped_four_bit(const unsigned char *weights, size_t stride, const unsigned char *q,
                                       float *out, int rows, int repeat, const int *tile_count,
                                       const ExpertSlots<32> *tiles) {
    if (blockIdx.y >= *tile_count) return;
    const auto &tile = tiles[blockIdx.y];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group = lane / 4, col = lane % 4, first_row = blockIdx.x * 16;
    constexpr bool has_min = std::is_same_v<Format, WKGroupedQ4K>;
    constexpr bool stage = Blocks == 8;
    const unsigned char *weight = weights + tile.expert * stride + (size_t)first_row * Blocks * Format::block_bytes;
    __shared__ union {
        alignas(16) unsigned char raw[stage ? 16 * Blocks * Format::block_bytes : 1];
        float partial[4][4][4][32];
    } scratch;
    // 长行一次合并搬运 16 行权重；短行直接读取可省去整块同步。
    if constexpr (stage) {
        for (unsigned i = threadIdx.x * 16; i < sizeof(scratch.raw); i += blockDim.x * 16)
            __pipeline_memcpy_async(scratch.raw + i, weight + i, 16);
        __pipeline_commit();
    }
    const unsigned char *input[4];
#pragma unroll
    for (int t = 0; t < 4; ++t)
        input[t] = q + (size_t)(max(tile.slots[8*t + group], 0) / repeat) * Blocks * 292;
    if constexpr (stage) {
        __pipeline_wait_prior(0);
        __syncthreads();
        weight = scratch.raw;
    }
    // IQ4_XS 的尾组可整组跳过；带最小值修正的 Q4_K 保留无分支循环。
    unsigned empty_groups = 0;
    if constexpr (!has_min) {
#pragma unroll
        for (int t = 1; t < 4; ++t) if (tile.slots[8*t] < 0) empty_groups |= 1u << t;
    }
    float acc[4][4] = {};
    for (int b = 0; b < Blocks; ++b) {
        wk_tile<16,8,int> a[2];
        int scales[2][2], minima[2][2];
        float dw[2], dm[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const unsigned char *wb = weight + ((group + 8*r) * Blocks + b) * Format::block_bytes;
            dw[r] = Format::d_of(wb);
            if constexpr (has_min) dm[r] = wk_f16_at(wb, 2);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int g = 2*warp + sub;
                if constexpr (has_min) {
                    // dequantize_row_q4_K：相邻两组分别占同一行字节的低、高半字节。
                    unsigned char scale, minimum;
                    wk_get_scale_min_k4(g, wb + 4, &scale, &minimum);
                    scales[sub][r] = scale;
                    minima[sub][r] = minimum;
                    const auto *bits = reinterpret_cast<const uint32_t *>(wb + 16 + 32*warp);
                    a[sub].x[r] = (bits[col] >> (4*sub)) & 0x0f0f0f0f;
                    a[sub].x[2+r] = (bits[col+4] >> (4*sub)) & 0x0f0f0f0f;
                } else {
                    // dequantize_row_iq4_xs：同一个字的低、高半字节分属 K 片段的两半。
                    const int lo = (wb[4 + warp] >> (4*sub)) & 15;
                    const int hi = (*reinterpret_cast<const uint16_t *>(wb + 2) >> (2*g)) & 3;
                    scales[sub][r] = (lo | (hi << 4)) - 32;
                    const auto *bits = reinterpret_cast<const uint32_t *>(wb + 8 + 16*g);
                    const int2 values = wk_iq4nl_lut16(bits[col], kvalues_iq4nl);
                    a[sub].x[r] = values.x;
                    a[sub].x[2+r] = values.y;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (empty_groups & (1u << t)) continue;
            const unsigned char *yb = input[t] + b * 292;
            float token_scale[2];
            if constexpr (!has_min) {
                const float dy = *reinterpret_cast<const float *>(yb);
#pragma unroll
                for (int j = 0; j < 2; ++j) token_scale[j] = __shfl_sync(0xffffffff, dy, 4*(2*col + j));
            }
            const auto *activation = reinterpret_cast<const int *>(yb + 4);
            int sum[4] = {}, correction[4] = {};
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int g = 2*warp + sub;
                wk_tile<8,8,int> y;
                y.x[0] = activation[g*8 + col];
                y.x[1] = activation[g*8 + col + 4];
                wk_tile<16,8,int> dot;
                wk_mma::mma(dot, a[sub], y);
                int bsum = 0;
                if constexpr (has_min) {
                    // Q8_K 的两个有符号半组和相邻且按四字节对齐。
                    const unsigned halves = reinterpret_cast<const uint32_t *>(yb + 260)[g];
                    bsum = (int16_t)halves + (int16_t)(halves >> 16);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[i] += dot.x[i] * scales[sub][i/2];
                    if constexpr (has_min)
                        correction[i] += __shfl_sync(0xffffffff, bsum, 4*(2*col + i%2)) * minima[sub][i/2];
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float dx = has_min ? __shfl_sync(0xffffffff, *reinterpret_cast<const float *>(yb), 4*(2*col + i%2)) : token_scale[i%2];
                if constexpr (has_min) acc[t][i] += dx * (dw[i/2] * sum[i] - dm[i/2] * correction[i]);
                else acc[t][i] += dx * dw[i/2] * sum[i];
            }
        }
    }
    if constexpr (stage) __syncthreads();
    store_grouped_tile<4>(acc, scratch.partial, tile, out, first_row, rows);
}

// 解包阶段结束后，四个 warp 可复用同一段共享内存归约部分和。
// 两个阶段之间的块同步保证所有读取都先于下一阶段的写入。
template<class IQ, int Groups, int Blocks>
struct GroupedIqScratch {
    union {
        struct {
            alignas(16) unsigned char raw[16 * Blocks * IQ::block_bytes];
            uint32_t grid[std::is_same_v<IQ, WKIq3Xxs> ? 256 : 512];
        } tile;
        float partial[Groups][4][4][32];
    };
};

template<class IQ, int Groups>
struct GroupedIqScratch<IQ, Groups, 0> {
    struct { int packed[4][2][16][9]; } tile;
    float partial[Groups][4][4][32];
};

// IQ3 每 32 个权重共用一个整数比例。一个 warp 的两段权重由所有八槽小块复用，
// 先按 mma 的寄存器布局读出片段和比例，避免每组激活都重新读共享内存、交换比例。
template<class IQ, int Groups, bool Packed>
static __device__ __forceinline__ void accumulate_iq3_tiles(float (&acc)[Groups][4],
        const unsigned char *weight_rows, int blocks, const uint32_t *grid,
        const unsigned char *const (&input)[Groups], int block, unsigned empty_groups) {
    const int lane = threadIdx.x % 32, group = lane / 4, col = lane % 4, warp = threadIdx.x / 32;
    wk_tile<16,8,int> weight[2];
    int scales[2][2];
    float dw[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const auto *wb = weight_rows + ((group + 8*r) * blocks + block) * IQ::block_bytes;
        dw[r] = IQ::d_of(wb);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int g = 2*warp + sub;
            unsigned aux = 0, high = 0;
            if constexpr (std::is_same_v<IQ, WKIq3Xxs>) {
                aux = wk_ld_u32(wb + 66 + 4*g);
                scales[sub][r] = 2 * int(aux >> 28) + 1;
            } else {
                aux = wk_ld_u32(wb + 74 + 4*g);
                high = wb[66 + g];
                scales[sub][r] = 2 * ((wb[106 + g/2] >> (4*(g%2))) & 15) + 1;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int word = col + 4*k;
                unsigned index = wb[2 + 8*g + word];
                unsigned signs;
                if constexpr (std::is_same_v<IQ, WKIq3Xxs>) signs = wk_iq_signs8((aux >> (7*(word/2))) & 127);
                else {
                    index |= ((high >> word) & 1) << 8;
                    signs = ((aux >> (8*(word/2))) & 255) * 0x01010101u;
                }
                const int mask = __vcmpne4(signs & ((word & 1) ? 0x80402010u : 0x08040201u), 0u);
                weight[sub].x[2*k + r] = __vsub4(int(grid[index]) ^ mask, mask);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Groups; ++t) {
        if (empty_groups & (1u << t)) continue;
        const unsigned char *yb = input[t] + block * (Packed ? 2080 * sizeof(int) : 292);
        const int *activation = reinterpret_cast<const int *>(yb + (Packed ? 32 * sizeof(int) : 4));
        const float dy = reinterpret_cast<const float *>(yb)[Packed ? 8*t + group : 0];
        float dx[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) dx[j] = __shfl_sync(0xffffffff, dy, 4*(2*col + j));
        int sum[4] = {};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            wk_tile<8,8,int> y;
            wk_tile<16,8,int> dot;
#pragma unroll
            for (int k = 0; k < 2; ++k) y.x[k] = activation[Packed ? (((2*warp + sub)*2 + k)*Groups + t)*32 + lane : (2*warp + sub)*8 + col + 4*k];
            wk_mma::mma(dot, weight[sub], y);
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[i] += dot.x[i] * scales[sub][i/2];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] += dx[i%2] * dw[i/2] * (1.f / IQ::out_scale_den) * sum[i];
    }
}

// 每个 warp 处理同一专家的 16×8 小块。保持原 IQ 解包与 Q8_K 比例，
// IQ2_S 每 16 列应用一次子比例，IQ3_XXS 每 32 列应用一次。
template<class IQ, int Groups = 1, int Blocks = 0, bool Packed = false>
static __global__ void grouped_iq(const unsigned char *weights, size_t stride, const unsigned char *q,
                                  float *out, int rows, int cols, int repeat,
                                  const int *tile_count, const ExpertSlots<8 * Groups> *tiles,
                                  const int *tok_map = nullptr, const int *dst_pos = nullptr, bool swiglu = false) {
    if (blockIdx.y >= *tile_count) return;
    const auto &tile = tiles[blockIdx.y];
    const int lane = threadIdx.x % 32, col = lane % 4;
    const int warp = threadIdx.x / 32, group = lane / 4;
    const int first_row = blockIdx.x * 16, blocks = Blocks ? Blocks : cols / 256;
    const unsigned char *weight = weights + tile.expert * stride + (size_t)first_row * blocks * IQ::block_bytes;
    __shared__ GroupedIqScratch<IQ, Groups, Blocks> scratch;
    auto &partial = scratch.partial;
    if constexpr (Blocks != 0) {
        const uint32_t *grid = std::is_same_v<IQ, WKIq3Xxs> ? iq3xxs_grid : iq3s_grid;
        // iq_tables.cu 按表长紧密排列码本，只依赖 uint32_t 元素本身的对齐。
        for (unsigned i = threadIdx.x; i < sizeof(scratch.tile.grid) / sizeof(uint32_t); i += blockDim.x)
            __pipeline_memcpy_async(scratch.tile.grid + i, grid + i, sizeof(uint32_t));
        for (unsigned i = threadIdx.x * 16; i < sizeof(scratch.tile.raw); i += blockDim.x * 16)
            __pipeline_memcpy_async(scratch.tile.raw + i, weight + i, 16);
        __pipeline_commit();
    }
    // 槽按路由次序连续写入，首槽为空即整组为空；同块判断一致，warp 内操作保持收敛。
    unsigned empty_groups = 0;
    if constexpr (Groups == 2 || Blocks != 0) {
#pragma unroll
        for (int t = 1; t < Groups; ++t)
            if (tile.slots[8*t] < 0) empty_groups |= 1u << t;
    }
    const unsigned char *input[Groups];
#pragma unroll
    for (int t = 0; t < Groups; ++t) {
        const int slot = max(tile.slots[8*t + group], 0);
        const int row = tok_map ? tok_map[slot] : slot / repeat;
        input[t] = Packed ? q + (size_t)blockIdx.y * blocks * 2080 * sizeof(int) :
                         q + (size_t)row * blocks * 292;
    }
    // 每个 warp 解包 16 行的两个子组，也消费这两个子组。共享区按 warp
    // 划分，各 K 块之间只需 warp 内同步；比例和 d 通过 shuffle 传递。
    if constexpr (Blocks != 0) {
        __pipeline_wait_prior(0);
        __syncthreads();
        weight = scratch.tile.raw;
    }
    float acc[Groups][4] = {};
    for (int b = 0; b < blocks; ++b) {
        if constexpr (Blocks != 0) {
            accumulate_iq3_tiles<IQ, Groups, Packed>(acc, weight, blocks, scratch.tile.grid, input, b, empty_groups);
        } else {
            auto &packed = scratch.tile.packed;
            const int wr = lane / 2, wg = 2 * warp + lane % 2;
            const unsigned char *wb = weight + ((size_t)wr * blocks + b) * IQ::block_bytes;
            int words[8], factors[2];
            IQ::group(wb, wg, words, factors);
#pragma unroll
            for (int k = 0; k < 8; ++k) packed[warp][lane%2][wr][k] = words[k];
            const float d = IQ::d_of(wb);
            __syncwarp();
            // 通用布局按类型选择 16 或 32 元素片段。
#pragma unroll
            for (int t = 0; t < Groups; ++t) {
                if (empty_groups & (1u << t)) continue;
                const unsigned char *yb = input[t] + b * 292;
                // Q8_K 块跨距为 292 字节，比例和量化值起点均为四字节对齐。
                const int *activation = reinterpret_cast<const int *>(yb + 4);
                int sum[4] = {}, correction[4] = {};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int g = warp * 2 + sub;
                    if constexpr (std::is_same_v<IQ, WKGroupedQ4K>) {
                        // 两个连续 16 元素的激活和对应同一组 min；保持两项独立累加至超块末尾。
                        const int bsum = wk_q8k_bsum(yb, 2*g) + wk_q8k_bsum(yb, 2*g+1);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int activation = __shfl_sync(0xffffffff, bsum, 4*(2*col + i%2));
                            const int minimum = __shfl_sync(0xffffffff, factors[1], 2*(group + 8*(i/2))+sub);
                            correction[i] += activation * minimum;
                        }
                    }
#pragma unroll
                    for (int h = 0; h < (IQ::scale16 ? 2 : 1); ++h) {
                        wk_tile<16,8,int> dot;
                        if constexpr (IQ::scale16) {
                            wk_tile<16,4,int> a;
                            wk_tile<8,4,int> y;
                            a.x[0] = packed[warp][sub][group][col + 4*h]; a.x[1] = packed[warp][sub][group+8][col + 4*h];
                            y.x[0] = activation[g*8 + h*4 + col];
                            wk_mma::mma(dot, a, y);
                        } else {
                            wk_tile<16,8,int> a;
                            wk_tile<8,8,int> y;
#pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                a.x[2*k] = packed[warp][sub][group][col + 4*k]; a.x[2*k+1] = packed[warp][sub][group+8][col + 4*k];
                                y.x[k] = activation[g*8 + k*4 + col];
                            }
                            wk_mma::mma(dot, a, y);
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i) sum[i] += dot.x[i] * __shfl_sync(0xffffffff, factors[h], 2*(group + 8*(i/2))+sub);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float dx = __shfl_sync(0xffffffff, *reinterpret_cast<const float *>(yb), 4*(2*col + i%2));
                    const float dw = __shfl_sync(0xffffffff, d, 2*(group + 8*(i/2)));
                    if constexpr (std::is_same_v<IQ, WKGroupedQ4K>) {
                        const float dm = __shfl_sync(0xffffffff, wk_f16_at(wb, 2), 2*(group + 8*(i/2)));
                        acc[t][i] += dx * (dw * sum[i] - dm * correction[i]);
                    } else acc[t][i] += dx * dw * (1.f / IQ::out_scale_den) * sum[i];
                }
            }
        }
        __syncwarp();
    }
    if constexpr (Blocks != 0) __syncthreads();
    store_grouped_tile<Groups>(acc, partial, tile, out, first_row, rows, dst_pos, swiglu);
}
static int expert_tile_width(int count, int experts, int type) {
    // 32 槽实现会跳过整组空槽；半满的末批也可复用已解包的权重片段。
    if (count / experts >= 16 && (type == WK_TT_IQ3_XXS || type == WK_TT_IQ3_S ||
                                  type == WK_TT_IQ4_XS || type == WK_TT_Q4_K)) return 32;
    return (type == WK_TT_NVFP4 || type == WK_TT_IQ2_S) && count / experts >= 16 ? 16 : 8;
}
extern "C" int wk_expert_tile_ints(int count, int experts, int type) {
    const int width = expert_tile_width(count, experts, type);
    return 1 + min(count, count / width + experts) * (width + 1);
}
static int make_expert_tiles(const int *ids, int count, int experts, int width, int *scratch, cudaStream_t stream) {
    cudaError_t err = cudaMemsetAsync(scratch, 0, sizeof(int), stream);
    if (err != cudaSuccess) return err;
    if (width == 32) group_expert_slots<<<experts, 256, 0, stream>>>(ids, count, scratch, reinterpret_cast<ExpertSlots<32> *>(scratch + 1));
    else if (width == 16) group_expert_slots<<<experts, 256, 0, stream>>>(ids, count, scratch, reinterpret_cast<ExpertSlots<16> *>(scratch + 1));
    else group_expert_slots<<<experts, 256, 0, stream>>>(ids, count, scratch, reinterpret_cast<ExpertTile *>(scratch + 1));
    return cudaGetLastError();
}

template<typename Format, int Groups>
static int launch_expert_tile(dim3 grid, const unsigned char *w, size_t stride, const unsigned char *q,
                              float *out, int cols, int rows, int repeat, int *scratch, cudaStream_t stream) {
    auto *tiles = reinterpret_cast<ExpertSlots<8 * Groups> *>(scratch + 1);
    if constexpr (Groups == 4) {
        // 每块读取连续的 16 行；专家基址和跨距均对齐时，整块可按 16 字节搬入。
        if (((reinterpret_cast<uintptr_t>(w) | stride) % 16) == 0 && (cols == 512 || cols == 2048)) {
            if constexpr (std::is_same_v<Format, WKIq4Xs> || std::is_same_v<Format, WKGroupedQ4K>) {
                if (cols == 512) grouped_four_bit<Format, 2><<<grid, 128, 0, stream>>>(w, stride, q, out, rows, repeat, scratch, tiles);
                else grouped_four_bit<Format, 8><<<grid, 128, 0, stream>>>(w, stride, q, out, rows, repeat, scratch, tiles);
            } else {
                if (cols == 512) grouped_iq<Format, Groups, 2><<<grid, 128, 0, stream>>>(w, stride, q, out, rows, cols, repeat, scratch, tiles, nullptr, nullptr, false);
                else grouped_iq<Format, Groups, 8><<<grid, 128, 0, stream>>>(w, stride, q, out, rows, cols, repeat, scratch, tiles, nullptr, nullptr, false);
            }
            return cudaGetLastError();
        }
    }
    grouped_iq<Format, Groups><<<grid, 128, 0, stream>>>(w, stride, q, out, rows, cols, repeat, scratch, tiles, nullptr, nullptr, false);
    return cudaGetLastError();
}

template<typename Format, int MaxGroups>
static int launch_expert_width(int width, dim3 grid, const unsigned char *w, size_t stride, const unsigned char *q,
                               float *out, int cols, int rows, int repeat, int *scratch, cudaStream_t stream) {
    if constexpr (MaxGroups >= 4) {
        if (width == 32) return launch_expert_tile<Format, 4>(grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    }
    if constexpr (MaxGroups >= 2) {
        if (width == 16) return launch_expert_tile<Format, 2>(grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    }
    return launch_expert_tile<Format, 1>(grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
}

static int launch_grouped_iq(const unsigned char *w, size_t stride, const unsigned char *q, float *out,
                             int cols, int rows, int count, int repeat, int experts, int type,
                             int width, int *scratch, cudaStream_t stream) {
    const dim3 grid(rows / 16, min(count, count / width + experts));
    switch (type) {
    case WK_TT_IQ3_XXS: return launch_expert_width<WKIq3Xxs, 4>(width, grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    case WK_TT_IQ3_S: return launch_expert_width<WKIq3S, 4>(width, grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    case WK_TT_IQ4_XS: return launch_expert_width<WKIq4Xs, 4>(width, grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    case WK_TT_Q4_K: return launch_expert_width<WKGroupedQ4K, 4>(width, grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    case WK_TT_IQ2_S: return launch_expert_width<WKIq2S, 2>(width, grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    case WK_TT_IQ2_XXS: return launch_expert_width<WKIq2Xxs, 1>(width, grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    case WK_TT_IQ2_XS: return launch_expert_width<WKIq2Xs, 1>(width, grid, w, stride, q, out, cols, rows, repeat, scratch, stream);
    default: return cudaErrorInvalidValue;
    }
}

extern "C" int wk_quantize_swiglu_q8k(const float *, const float *, void *, int, void *);

// 同一专家的八个激活行原先分散在不同词元。按 MMA 的 lane 顺序连续放置它们，
// 每个 256 元素块先放 32 个比例，再放八组、每组两半的整数片段。
static __global__ void pack_iq3_activation(const unsigned char *q, int *out, const int *count,
                                           const ExpertSlots<32> *tiles) {
    const int tile = blockIdx.x, b = blockIdx.y;
    if (tile >= *count) return;
    out += ((size_t)tile * 2 + b) * 2080;
    const auto &slots = tiles[tile].slots;
    if (threadIdx.x < 32) {
        const int slot = max(0, slots[threadIdx.x]);
        out[threadIdx.x] = *reinterpret_cast<const int *>(q + ((size_t)slot * 2 + b) * 292);
    }
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        const int lane = i % 32, t = (i / 32) % 4, half = (i / 128) % 2, sub = i / 256;
        const int slot = max(0, slots[8*t + lane/4]);
        const int *words = reinterpret_cast<const int *>(q + ((size_t)slot * 2 + b) * 292 + 4);
        out[32 + i] = words[8*sub + 4*half + lane%4];
    }
}

// 三个投影共享路由槽；gate/up 共享同一份量化输入。down 的输入在 SwiGLU 收尾时量化。
extern "C" int wk_grouped_swiglu(const unsigned char *gate_w, const unsigned char *up_w,
                                  const unsigned char *down_w, size_t gu_stride, size_t down_stride,
                                  const float *x, float *out, int cols, int hidden, int rows,
                                  const int *ids, int count, int repeat, int experts, int gu_type, int down_type,
                                  float *gate, float *up, unsigned char *q, int *scratch, cudaStream_t stream) {
    const int width = expert_tile_width(count, experts, gu_type);
    int rc = make_expert_tiles(ids, count, experts, width, scratch, stream);
    if (rc) return rc;
    rc = wk_launch_quantize_q8_K(x, q, (count / repeat) * (cols / 256), stream);
    if (rc) return rc;
    rc = launch_grouped_iq(gate_w, gu_stride, q, gate, cols, hidden, count, repeat, experts, gu_type, width, scratch, stream);
    if (rc) return rc;
    rc = launch_grouped_iq(up_w, gu_stride, q, up, cols, hidden, count, repeat, experts, gu_type, width, scratch, stream);
    if (rc) return rc;
    rc = wk_quantize_swiglu_q8k(gate, up, q, count * (hidden / 256), stream);
    if (rc) return rc;
    const int tiles_max = min(count, count / width + experts);
    // SwiGLU 量化已读完 gate；只有整块能放进原缓冲时才复用它。
    if (down_type == WK_TT_IQ3_S && hidden == 512 && width == 32 &&
        ((reinterpret_cast<uintptr_t>(down_w) | down_stride) % 16) == 0 &&
        (size_t)tiles_max * 2 * 2080 <= (size_t)count * hidden) {
        const auto *tiles = reinterpret_cast<const ExpertSlots<32> *>(scratch + 1);
        pack_iq3_activation<<<dim3(tiles_max, 2), 256, 0, stream>>>(q, reinterpret_cast<int *>(gate), scratch, tiles);
        if ((rc = cudaGetLastError())) return rc;
        grouped_iq<WKIq3S, 4, 2, true><<<dim3(rows / 16, tiles_max), 128, 0, stream>>>(down_w, down_stride,
            reinterpret_cast<const unsigned char *>(gate), out, rows, hidden, 1, scratch, tiles, nullptr, nullptr, false);
        return cudaGetLastError();
    }
    return launch_grouped_iq(down_w, down_stride, q, out, hidden, rows, count, 1, experts, down_type, width, scratch, stream);
}

extern "C" int wk_grouped_experts(const unsigned char *w, size_t stride, const float *x, float *out,
                                 int cols, int rows, const int *ids, int count, int repeat,
                                 int experts, int type, unsigned char *q, int *scratch, cudaStream_t stream) {
    auto *tiles = reinterpret_cast<ExpertTile *>(scratch + 1);
    const int width = expert_tile_width(count, experts, type);
    int err = make_expert_tiles(ids, count, experts, width, scratch, stream);
    if (err) return err;
    const dim3 grid(rows / 16, min(count, count / width + experts));
    if (type == WK_TT_NVFP4) {
#ifdef WK_CUDA_TURING
        return cudaErrorNotSupported;
#else
        auto *wide_tiles = reinterpret_cast<ExpertSlots<16> *>(scratch + 1);
        const int tokens = count / repeat;
        auto packed = reinterpret_cast<__half *>(q);
        auto restore = reinterpret_cast<float *>(packed + (size_t)tokens * cols);
        pack_scaled_half<<<tokens, 128, 0, stream>>>(x, packed, restore, cols);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        if (width == 16)
            grouped_nvfp4<2><<<grid, 128, 0, stream>>>(w, stride, x, out, rows, cols, repeat, scratch, wide_tiles, packed, restore);
        else
            grouped_nvfp4<1><<<grid, 128, 0, stream>>>(w, stride, x, out, rows, cols, repeat, scratch, tiles, packed, restore);
#endif
    } else if (type == WK_TT_IQ4_NL) {
        const int tokens = count / repeat;
        int rc = wk_launch_quantize_q8_0(x, q, tokens * (cols / 32), stream);
        if (rc) return rc;
        wk_mmq_q32_wide<true><<<grid, 128, 0, stream>>>(w, q, out, rows, cols / 32, tokens,
                                                        stride, repeat, scratch, tiles, nullptr);
    } else {
        // 同一输入若被多个专家选中，只做一次 Q8_K 量化。
        int rc = wk_launch_quantize_q8_K(x, q, (count / repeat) * (cols / 256), stream);
        if (rc) return rc;
        return launch_grouped_iq(w, stride, q, out, cols, rows, count, repeat, experts, type, width, scratch, stream);
    }
    return cudaGetLastError();
}

static constexpr int kPrefillTileWidth = 64;

template<typename Format>
static int launch_prefill_g8(dim3 grid, const unsigned char *w, size_t stride,
                             const unsigned char *q, float *out, int cols, int rows, int count,
                             int experts, int *scratch, const int *tok_map, const int *dst_pos,
                             bool swiglu, cudaStream_t stream) {
    grouped_iq<Format, 8><<<grid, 128, 0, stream>>>(w, stride, q, out, rows, cols, 1, scratch,
        reinterpret_cast<const ExpertSlots<64> *>(scratch + 1), tok_map, dst_pos, swiglu);
    return cudaGetLastError();
}

static int make_prefill_tiles(const int *ids, int count, int experts, int *scratch, cudaStream_t stream) {
    cudaError_t err = cudaMemsetAsync(scratch, 0, sizeof(int), stream);
    if (err != cudaSuccess) return err;
    group_expert_slots<kPrefillTileWidth><<<experts, 256, 0, stream>>>(
        ids, count, scratch, reinterpret_cast<ExpertSlots<kPrefillTileWidth> *>(scratch + 1));
    return cudaGetLastError();
}

static int launch_grouped_gate_up_panel(const unsigned char *gate_w, const unsigned char *up_w,
        size_t gu_stride, const unsigned char *q_act, float *swiglu, int cols, int hidden,
        const int *tok_map, int count, int experts, int gu_type, int *scratch, cudaStream_t stream);

template<class T>
static int launch_grouped_down_panel_one(dim3 grid, const unsigned char *w, size_t stride, const unsigned char *q,
        float *out, int cols, int rows, const int *tok_map, const int *dst_pos, const ExpertSlots<64> *tiles,
        const int *tile_count, int ttype, cudaStream_t stream);

// 大批预填充的 gate/up 分组执行：64 路由槽一组按专家复用权重，激活按 token 行经
// tok_map 间接读取；第一遍写 gate，第二遍在 epilogue 里做 SwiGLU 并写回同一缓冲。
extern "C" int wk_grouped_gate_up_swiglu(const unsigned char *gate_w, const unsigned char *up_w,
        size_t gu_stride, const float *x, unsigned char *q_act, float *swiglu,
        int cols, int hidden, const int *ids, const int *tok_map,
        int count, int experts, int n_tokens, int gu_type, int *scratch, int q_ready, cudaStream_t stream) {
    if (count <= 0 || hidden <= 0) return 0;
    if (cols % 256 || hidden % 16) return cudaErrorInvalidValue;
    int rc = make_prefill_tiles(ids, count, experts, scratch, stream);
    if (rc) return rc;
    if (!q_ready) {
        rc = wk_launch_quantize_q8_K(x, q_act, n_tokens * (cols / 256), stream);
        if (rc) return rc;
    }
    if (gu_type != WK_TT_Q4_K)
        return launch_grouped_gate_up_panel(gate_w, up_w, gu_stride, q_act, swiglu, cols, hidden,
                                            tok_map, count, experts, gu_type, scratch, stream);
    const dim3 grid(hidden / 16, min(count, count / kPrefillTileWidth + experts));
    for (int pass = 0; pass < 2; ++pass) {
        const unsigned char *w = pass == 0 ? gate_w : up_w;
        const bool fuse = pass == 1;
        switch (gu_type) {
        case WK_TT_IQ3_XXS: rc = launch_prefill_g8<WKIq3Xxs>(grid, w, gu_stride, q_act, swiglu, cols, hidden, count, experts, scratch, tok_map, nullptr, fuse, stream); break;
        case WK_TT_IQ3_S: rc = launch_prefill_g8<WKIq3S>(grid, w, gu_stride, q_act, swiglu, cols, hidden, count, experts, scratch, tok_map, nullptr, fuse, stream); break;
        case WK_TT_IQ4_XS: rc = launch_prefill_g8<WKIq4Xs>(grid, w, gu_stride, q_act, swiglu, cols, hidden, count, experts, scratch, tok_map, nullptr, fuse, stream); break;
        case WK_TT_Q4_K: rc = launch_prefill_g8<WKGroupedQ4K>(grid, w, gu_stride, q_act, swiglu, cols, hidden, count, experts, scratch, tok_map, nullptr, fuse, stream); break;
        case WK_TT_IQ2_S: rc = launch_prefill_g8<WKIq2S>(grid, w, gu_stride, q_act, swiglu, cols, hidden, count, experts, scratch, tok_map, nullptr, fuse, stream); break;
        case WK_TT_IQ2_XXS: rc = launch_prefill_g8<WKIq2Xxs>(grid, w, gu_stride, q_act, swiglu, cols, hidden, count, experts, scratch, tok_map, nullptr, fuse, stream); break;
        case WK_TT_IQ2_XS: rc = launch_prefill_g8<WKIq2Xs>(grid, w, gu_stride, q_act, swiglu, cols, hidden, count, experts, scratch, tok_map, nullptr, fuse, stream); break;
        default: return cudaErrorInvalidValue;
        }
        if (rc) return rc;
    }
    return cudaSuccess;
}

// Q2_0（64 元素块，18 字节）的专家分组点积：每个 CTA 16 权重行 × (8*NG) 路由行。
// 权重片段在每个 64 元素块只解一次，被 NG 个路由组复用。
template<int NG>
static __global__ void wk_mmq_q64_q2_0(const unsigned char *w, const unsigned char *x,
        float *out, int rows, int blocks, int tokens, size_t stride, int repeat,
        const int *tile_count, const ExpertSlots<8 * NG> *tiles, const int *dst_pos) {
    if (blockIdx.y >= *tile_count) return;
    const auto &tile = tiles[blockIdx.y];
    w += tile.expert * stride;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * 16 + lane / 4;
    const int tid = lane % 4;
    const int blocks32 = blocks * 2;
    auto pack4 = [](unsigned b) -> int {
        const int q0 = (int)(b & 3) - 1, q1 = (int)((b >> 2) & 3) - 1;
        const int q2 = (int)((b >> 4) & 3) - 1, q3 = (int)((b >> 6) & 3) - 1;
        return (int)((uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                     ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24));
    };
    float acc[NG][4] = {};
    int valid_groups = 0;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (tile.slots[8 * g] >= 0) valid_groups = g + 1;
    }
    for (int b = warp; b < blocks; b += 4) {
        const unsigned char *wb0 = w + ((size_t)row * blocks + b) * 18;
        const unsigned char *wb1 = w + ((size_t)(row + 8) * blocks + b) * 18;
        const float dw0 = wk_f16_at(wb0, 0), dw1 = wk_f16_at(wb1, 0);
        wk_tile<16, 8, int> a0, a1;
        a0.x[0] = pack4(wb0[2 + tid]);
        a0.x[1] = pack4(wb1[2 + tid]);
        a0.x[2] = pack4(wb0[2 + 4 + tid]);
        a0.x[3] = pack4(wb1[2 + 4 + tid]);
        a1.x[0] = pack4(wb0[2 + 8 + tid]);
        a1.x[1] = pack4(wb1[2 + 8 + tid]);
        a1.x[2] = pack4(wb0[2 + 12 + tid]);
        a1.x[3] = pack4(wb1[2 + 12 + tid]);
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g >= valid_groups) break;
            const int route = tile.slots[8 * g + lane / 4];
            const unsigned char *ab0 = x + ((size_t)max(route, 0) * blocks32 + 2 * b) * 34;
            const unsigned char *ab1 = ab0 + 34;
            const float dy0 = route >= 0 ? wk_f16_at(ab0, 0) : 0.f;
            const float dy1 = route >= 0 ? wk_f16_at(ab1, 0) : 0.f;
            wk_tile<8, 8, int> b0, b1;
            if (route >= 0) {
                b0.x[0] = wk_ld_u32(ab0 + 2 + 4 * tid);
                b0.x[1] = wk_ld_u32(ab0 + 18 + 4 * tid);
                b1.x[0] = wk_ld_u32(ab1 + 2 + 4 * tid);
                b1.x[1] = wk_ld_u32(ab1 + 18 + 4 * tid);
            }
            wk_tile<16, 8, int> d0, d1;
            wk_mma::mma(d0, a0, b0);
            wk_mma::mma(d1, a1, b1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = 2 * tid + (i & 1);
                const float wscale = i < 2 ? dw0 : dw1;
                const float s0 = __shfl_sync(0xffffffff, dy0, 4 * t);
                const float s1 = __shfl_sync(0xffffffff, dy1, 4 * t);
                acc[g][i] += wscale * (s0 * (float)d0.x[i] + s1 * (float)d1.x[i]);
            }
        }
    }
    __shared__ float partial[NG][4][4][32];
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) partial[g][warp][i][lane] = acc[g][i];
    __syncthreads();
    const int col_out = 2 * tid + warp % 2;
    const int out_row = blockIdx.x * 16 + lane / 4 + 8 * (warp / 2);
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int t = tile.slots[8 * g + col_out];
        if (t >= 0 && out_row < rows) {
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) sum += partial[g][j][warp][lane];
            const int od = dst_pos ? dst_pos[t] : t;
            out[(size_t)od * rows + out_row] = sum;
        }
    }
}

// 64 路由槽的 IQ4_NL 分组点积：权重片段在 NG 个 8 路由组间复用，结果直接散射。
template<int NG>
static __global__ void wk_mmq_q32_iq4_indexed(const unsigned char *w, const unsigned char *x,
        float *out, int rows, int blocks, int tokens, size_t stride,
        const int *tile_count, const ExpertSlots<8 * NG> *tiles, const int *dst_pos) {
    if (blockIdx.y >= *tile_count) return;
    const auto &tile = tiles[blockIdx.y];
    w += tile.expert * stride;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x * 16 + lane / 4;
    const int col = 4 * (lane % 4);
    float acc[NG][4] = {};
    int valid_groups = 0;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (tile.slots[8 * g] >= 0) valid_groups = g + 1;
    }
    for (int b = warp; b < blocks; b += 4) {
        wk_tile<16, 8, int> a;
        float dw[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned char *wb = w + ((size_t)(row + 8 * i) * blocks + b) * 18;
            dw[i] = wk_f16_at(wb, 0);
            const int2 packed = wk_iq4nl_lut16(wk_ld_u32(wb + 2 + col), kvalues_iq4nl);
            a.x[i] = packed.x;
            a.x[i + 2] = packed.y;
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g >= valid_groups) break;
            const int slot = tile.slots[8 * g + lane / 4];
            const unsigned char *xb = slot >= 0 ? x + ((size_t)slot * blocks + b) * 34 : nullptr;
            wk_tile<8, 8, int> bfrag;
            float dx = 0;
            if (xb) {
                dx = wk_f16_at(xb, 0);
                bfrag.x[0] = wk_ld_u32(xb + 2 + col);
                bfrag.x[1] = wk_ld_u32(xb + 18 + col);
            }
            wk_tile<16, 8, int> dot;
            wk_mma::mma(dot, a, bfrag);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = 2 * (lane % 4) + (i & 1);
                const float scale = dw[i / 2] * __shfl_sync(0xffffffff, dx, 4 * t);
                acc[g][i] += scale * (float)dot.x[i];
            }
        }
    }
    __shared__ float partial[NG][4][4][32];
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) partial[g][warp][i][lane] = acc[g][i];
    __syncthreads();
    const int col_out = 2 * (lane % 4) + warp % 2;
    const int out_row = row + 8 * (warp / 2);
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int t = tile.slots[8 * g + col_out];
        if (t >= 0 && out_row < rows) {
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) sum += partial[g][j][warp][lane];
            const int od = dst_pos ? dst_pos[t] : t;
            out[(size_t)od * rows + out_row] = sum;
        }
    }
}

// 大批预填充的 IQ4_NL down：每个 warp 独立负责 16 行输出和完整 K，
// 去掉跨 warp 的共享归约与块同步；一个 CTA 覆盖 64 行输出。
template<int NG>
static __global__ void wk_mmq_q32_iq4_rows(const unsigned char *w, const unsigned char *x,
        float *out, int rows, int blocks, int tokens, size_t stride,
        const int *tile_count, const ExpertSlots<8 * NG> *tiles, const int *dst_pos) {
    if (blockIdx.y >= *tile_count) return;
    const auto &tile = tiles[blockIdx.y];
    w += tile.expert * stride;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row_base = blockIdx.x * 64 + warp * 16 + lane / 4;
    const int col = 4 * (lane % 4);
    float acc[NG][4] = {};
    int valid_groups = 0;
#pragma unroll
    for (int g = 0; g < NG; ++g) if (tile.slots[8 * g] >= 0) valid_groups = g + 1;
    for (int b = 0; b < blocks; ++b) {
        wk_tile<16, 8, int> a;
        float dw[2];
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const unsigned char *wb = w + ((size_t)(row_base + 8 * ii) * blocks + b) * 18;
            dw[ii] = wk_f16_at(wb, 0);
            const int2 packed = wk_iq4nl_lut16(wk_ld_u32(wb + 2 + col), kvalues_iq4nl);
            a.x[ii] = packed.x;
            a.x[ii + 2] = packed.y;
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g >= valid_groups) break;
            const int slot = tile.slots[8 * g + lane / 4];
            const unsigned char *xb = slot >= 0 ? x + ((size_t)slot * blocks + b) * 34 : nullptr;
            wk_tile<8, 8, int> bfrag;
            float dx = 0;
            if (xb) {
                dx = wk_f16_at(xb, 0);
                bfrag.x[0] = wk_ld_u32(xb + 2 + col);
                bfrag.x[1] = wk_ld_u32(xb + 18 + col);
            }
            wk_tile<16, 8, int> dot;
            wk_mma::mma(dot, a, bfrag);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = 2 * (lane % 4) + (i & 1);
                const float scale = dw[i / 2] * __shfl_sync(0xffffffff, dx, 4 * t);
                acc[g][i] += scale * (float)dot.x[i];
            }
        }
    }
#pragma unroll
    for (int g = 0; g < NG; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = tile.slots[8 * g + 2 * (lane % 4) + (i & 1)];
            const int out_row = row_base + 8 * (i >> 1);
            if (slot >= 0 && out_row < rows) {
                const int od = dst_pos ? dst_pos[slot] : slot;
                out[(size_t)od * rows + out_row] = acc[g][i];
            }
        }
    }
}
// 大批预填充的 IQ4_NL down 分组面板：8 warp 覆盖 128 个输出行、64 路由槽。
// 与原逐行内核相比，激活按 K 块在共享内存里只搬一次（双缓冲 + 寄存器预取），
// 权重查表也先预取到寄存器、使用常驻寄存器里的 16 字节 LUT，避免每块重复加载；
// 块内 8 个 warp 共享这份激活，mma 的 B 片段用 ldmatrix 读出。
template<int NG>
static __global__ void __launch_bounds__(256, 2) wk_mmq_q32_iq4_panel(
        const unsigned char *__restrict__ w, const unsigned char *__restrict__ x,
        float *__restrict__ out, int rows, int blocks, int tokens, size_t stride,
        const int *tile_count, const ExpertSlots<8 * NG> *tiles, const int *dst_pos) {
    if (blockIdx.y >= *tile_count) return;
    const auto &tile = tiles[blockIdx.y];
    w += (size_t)tile.expert * stride;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int row_base = (int)blockIdx.x * (8 * 16) + warp * 16 + lane / 4;
    const int col = 4 * (lane % 4);
    int valid_groups = 0;
#pragma unroll
    for (int g = 0; g < NG; ++g) if (tile.slots[8 * g] >= 0) valid_groups = g + 1;

    // 激活双缓冲：每路由行 48 字节（32 int8 + 16 字节填充，保证 ldmatrix 无 bank 冲突）。
    constexpr int BSTRIDE = 48;
    constexpr int ROUTES = 8 * NG;
    __shared__ __align__(16) int8_t sB[2][ROUTES * BSTRIDE];
    __shared__ float sBd[2][ROUTES];

    // 16 字节 IQ4_NL 码本常驻寄存器，避免 wk_ld_u32 的 memory clobber 反复重载。
    const uint32_t *t32 = (const uint32_t *)kvalues_iq4nl;
    const unsigned int t0 = t32[0], t1 = t32[1], t2 = t32[2], t3 = t32[3];

    const int route = tid >> 2;       // 每 4 个线程搬一条路由的 32 个 int8
    const int sub = tid & 3;
    const int slot_route = tile.slots[route];

    auto load_act = [&](int b, unsigned int &w0, unsigned int &w1, float &dx) {
        if (slot_route >= 0) {
            const unsigned char *xb = x + ((size_t)slot_route * blocks + b) * 34;
            const unsigned short *sp = (const unsigned short *)(xb + 2 + sub * 8);
            w0 = (unsigned int)sp[0] | ((unsigned int)sp[1] << 16);
            w1 = (unsigned int)sp[2] | ((unsigned int)sp[3] << 16);
            if (sub == 0) {
                const unsigned short sd = *(const unsigned short *)xb;
                dx = __half2float(__ushort_as_half(sd));
            }
        } else {
            w0 = w1 = 0u;
            if (sub == 0) dx = 0.f;
        }
    };
    auto store_act = [&](int buf, unsigned int w0, unsigned int w1, float dx) {
        int *dst = (int *)(sB[buf] + (size_t)route * BSTRIDE + sub * 8);
        dst[0] = (int)w0;
        dst[1] = (int)w1;
        if (sub == 0) sBd[buf][route] = dx;
    };
    auto load_w = [&](int b, unsigned int q[2], float dw[2]) {
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const unsigned char *wb = w + ((size_t)(row_base + 8 * ii) * blocks + b) * 18;
            const unsigned short *sp = (const unsigned short *)(wb + 2 + col);
            q[ii] = (unsigned int)sp[0] | ((unsigned int)sp[1] << 16);
            const unsigned short sd = *(const unsigned short *)wb;
            dw[ii] = __half2float(__ushort_as_half(sd));
        }
    };

    unsigned int cq[2], nq[2];
    float cdw[2], ndw[2];
    unsigned int cw0 = 0, cw1 = 0, nw0 = 0, nw1 = 0;
    float cdx = 0.f, ndx = 0.f;
    load_w(0, cq, cdw);
    load_act(0, cw0, cw1, cdx);
    store_act(0, cw0, cw1, cdx);
    __syncthreads();

    float acc[NG][4] = {};
    for (int b = 0; b < blocks; ++b) {
        const int cur = b & 1, nxt = cur ^ 1;
        if (b + 1 < blocks) {
            // 先发下一块的全局读取，再算当前块，用计算掩盖访存延迟。
            load_w(b + 1, nq, ndw);
            load_act(b + 1, nw0, nw1, ndx);
        }
        wk_tile<16, 8, int> a;
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            const int2 packed = wk_iq4nl_lut16_lv(cq[ii], t0, t1, t2, t3);
            a.x[ii] = packed.x;
            a.x[ii + 2] = packed.y;
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g >= valid_groups) break;
            wk_tile<8, 8, int> bfrag;
            wk_mma::load_ldmatrix(bfrag,
                (const int *)(sB[cur] + (size_t)(8 * g) * BSTRIDE), BSTRIDE / 4);
            wk_tile<16, 8, int> dot;
            wk_mma::mma(dot, a, bfrag);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = 2 * (lane % 4) + (i & 1);
                acc[g][i] += cdw[i / 2] * sBd[cur][8 * g + t] * (float)dot.x[i];
            }
        }
        if (b + 1 < blocks) {
            store_act(nxt, nw0, nw1, ndx);
            __syncthreads();
            cq[0] = nq[0]; cq[1] = nq[1];
            cdw[0] = ndw[0]; cdw[1] = ndw[1];
        }
    }
#pragma unroll
    for (int g = 0; g < NG; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int slot = tile.slots[8 * g + 2 * (lane % 4) + (i & 1)];
            const int out_row = row_base + 8 * (i >> 1);
            if (slot >= 0 && out_row < rows) {
                const int od = dst_pos ? dst_pos[slot] : slot;
                out[(size_t)od * rows + out_row] = acc[g][i];
            }
        }
    }
}

// 大批预填充的 down 分组执行：swiglu 输入按路由行排列，结果散射到原始路由位置。
extern "C" int wk_grouped_down_prefill(const unsigned char *w, size_t stride, const float *x, float *out,
        int cols, int rows, const int *ids, const int *pos, int count, int experts, int type,
        unsigned char *q, int *scratch, cudaStream_t stream) {
    if (count <= 0 || rows <= 0) return 0;
    if (rows % 16) return cudaErrorInvalidValue;
    int rc = make_prefill_tiles(ids, count, experts, scratch, stream);
    if (rc) return rc;
    const dim3 grid(rows / 16, min(count, count / kPrefillTileWidth + experts));
    if (type == WK_TT_IQ4_NL) {
        rc = wk_launch_quantize_q8_0(x, q, count * (cols / 32), stream);
        if (rc) return rc;
        const int tiles_y = (int)min(count, count / kPrefillTileWidth + experts);
        if (rows % 128 == 0) {
            const dim3 panel_grid(rows / 128, tiles_y);
            wk_mmq_q32_iq4_panel<kPrefillTileWidth / 8><<<panel_grid, 256, 0, stream>>>(w, q, out, rows, cols / 32, count,
                stride, scratch, reinterpret_cast<const ExpertSlots<kPrefillTileWidth> *>(scratch + 1), pos);
        } else if (rows % 64 == 0) {
            const dim3 row_grid(rows / 64, tiles_y);
            wk_mmq_q32_iq4_rows<kPrefillTileWidth / 8><<<row_grid, 128, 0, stream>>>(w, q, out, rows, cols / 32, count,
                stride, scratch, reinterpret_cast<const ExpertSlots<kPrefillTileWidth> *>(scratch + 1), pos);
        } else {
            wk_mmq_q32_iq4_indexed<kPrefillTileWidth / 8><<<grid, 128, 0, stream>>>(w, q, out, rows, cols / 32, count,
                stride, scratch, reinterpret_cast<const ExpertSlots<kPrefillTileWidth> *>(scratch + 1), pos);
        }
        return cudaGetLastError();
    }
    if (type == WK_TT_Q2_0) {
        if (cols % 64) return cudaErrorInvalidValue;
        rc = wk_launch_quantize_q8_0(x, q, count * (cols / 32), stream);
        if (rc) return rc;
        wk_mmq_q64_q2_0<kPrefillTileWidth / 8><<<grid, 128, 0, stream>>>(w, q, out, rows, cols / 64, count,
            stride, 1, scratch, reinterpret_cast<const ExpertSlots<kPrefillTileWidth> *>(scratch + 1), pos);
        return cudaGetLastError();
    }
    if (cols % 256) return cudaErrorInvalidValue;
    rc = wk_launch_quantize_q8_K(x, q, count * (cols / 256), stream);
    if (rc) return rc;
    const auto *tiles = reinterpret_cast<const ExpertSlots<kPrefillTileWidth> *>(scratch + 1);
    const int tiles_y = (int)min(count, count / kPrefillTileWidth + experts);
    if (type != WK_TT_Q4_K) {
        // IQ 家族走 64 路由槽面板 kernel；pos 为空时保持路由行顺序。
        const dim3 panel_grid((rows + 127) / 128, tiles_y);
        switch (type) {
        case WK_TT_IQ3_XXS: return launch_grouped_down_panel_one<WKIq3Xxs>(panel_grid, w, stride, q, out, cols, rows, nullptr, pos, tiles, scratch, type, stream);
        case WK_TT_IQ3_S: return launch_grouped_down_panel_one<WKIq3S>(panel_grid, w, stride, q, out, cols, rows, nullptr, pos, tiles, scratch, type, stream);
        case WK_TT_IQ4_XS: return launch_grouped_down_panel_one<WKIq4Xs>(panel_grid, w, stride, q, out, cols, rows, nullptr, pos, tiles, scratch, type, stream);
        case WK_TT_IQ2_S: return launch_grouped_down_panel_one<WKIq2S>(panel_grid, w, stride, q, out, cols, rows, nullptr, pos, tiles, scratch, type, stream);
        case WK_TT_IQ2_XXS: return launch_grouped_down_panel_one<WKIq2Xxs>(panel_grid, w, stride, q, out, cols, rows, nullptr, pos, tiles, scratch, type, stream);
        case WK_TT_IQ2_XS: return launch_grouped_down_panel_one<WKIq2Xs>(panel_grid, w, stride, q, out, cols, rows, nullptr, pos, tiles, scratch, type, stream);
        default: return cudaErrorInvalidValue;
        }
    }
    // Q4_K 暂无面板特化，复用 64 槽 grouped_iq 预填充分支。
    return launch_prefill_g8<WKGroupedQ4K>(dim3(rows / 16, tiles_y), w, stride, q, out, cols, rows, count, experts,
                                           scratch, nullptr, pos, false, stream);
}

// NWARPS is a template argument, not a constant, so the launch shape can be
// shrunk to buy OCCUPANCY.  The tile is 16 rows per warp, so the row tile per
// block is NWARPS*16: 8 warps -> 128 rows (the original shape) gives the 27B
// ffn (rows=5120) only (5120+127)/128 = 40 blocks for 114 SMs, i.e. 35% of the
// device idle.  Halving the warps doubles the block count and halves the shared
// memory (`sA` is NWARPS*16*256 int8), so the small-row matrices finally fill
// the GPU.  Crucially this needs no atomics and no extra reduction: every block
// still owns whole rows and the whole K range, so the store path stays a plain
// assignment and the result is deterministic.  (An earlier attempt split the K
// range across grid.y and accumulated with atomicAdd; it measured fine but
// reordered the float sums, so the token stream diverged from the --MMQ=0
// reference even though MVCHECK passed.  Warp count is the lever that does not
// touch the summation order.)
// IQ3_XXS/IQ3_S 查表缓存进共享内存（1/2 KiB）。
template <class T> struct WKIqGridCache {
    static constexpr bool enabled = false;
    static constexpr int count = 0;
};
template <> struct WKIqGridCache<WKIq3Xxs> {
    static constexpr bool enabled = true;
    static constexpr int count = 256;
    __device__ static const uint32_t *src() { return iq3xxs_grid; }
};
template <> struct WKIqGridCache<WKIq3S> {
    static constexpr bool enabled = true;
    static constexpr int count = 512;
    __device__ static const uint32_t *src() { return iq3s_grid; }
};
static int wk_iq_grid_bytes(int ttype) {
    if (ttype == WK_TT_IQ3_XXS) return 256 * 4;
    if (ttype == WK_TT_IQ3_S) return 512 * 4;
    return 0;
}

template <class T, int NWARPS, bool full_panel, bool Grouped = false, int MT = WK_MMQ_MAX_TILES, bool Scatter = false>
__device__ __forceinline__ void wk_iq_panel(const unsigned char *w, const unsigned char *xq, float *out,
                                             int rows, int cols, int tokens, int tpt,
                                             size_t stride = 0, const int *tok_map = nullptr,
                                             const ExpertSlots<64> *tiles = nullptr, const int *tile_count = nullptr,
                                             int swiglu_mode = 0, const int *dst_pos = nullptr) {
    constexpr int block_bytes = T::block_bytes;
    constexpr int OUT_SCALE_Q = T::out_scale_q;
    constexpr int OUT_SCALE_DEN = T::out_scale_den;
    const int nblk = cols / 256;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r0 = blockIdx.x * (NWARPS * 16) + warp * 16;
    const int b_lo = 0;
    const int b_hi = nblk;
    // No early return: this kernel uses __syncthreads() (sB is shared by all
    // warps), so every thread must reach the barrier.  Out-of-range rows are
    // skipped at the dequant and at the store.
    const bool row_live = (r0 < rows);
    const ExpertSlots<64> *gtile = nullptr;
    if constexpr (Grouped) {
        if (blockIdx.y >= *tile_count) return;
        static_assert(MT * WK_MMQ_TILE_TOKENS == 64, "grouped panel width must match ExpertSlots<64>");
        gtile = &tiles[blockIdx.y];
        w += (size_t)gtile->expert * stride;
    }

    // 16 rows x 256 int8 = 4 KB per warp (32 KB/block) + one shared 8x256
    // activation tile (2 KB) + per-row group scales.
    //
    // BANK CONFLICTS: every stride here was a power of two, which is the worst
    // possible case on a 32-bank / 4-byte-wide shared memory:
    //   * sA rows were 256 int8 == 64 int, and 64 % 32 == 0, so ALL 16 rows of a
    //     warp started on bank 0.  The producer writes `dst[g*8+i]` with
    //     dst = row*64 int, so lanes 0..31 (16 rows x 2 group-pairs) all touched
    //     the same bank at the same instruction -- a full 32-way conflict on
    //     every one of the 32 int stores per lane.
    //   * the same 64-int stride is what load_ldmatrix reads with, so the
    //     consumer hit it again, 16 times per super-block.
    //   * sLs rows were 16 int, and 16 % 32 == 0, so the 16 lsum lanes collided too.
    // Padding by 4 int (16 B) makes consecutive rows start 4 banks apart, which
    // is a coprime-ish rotation over the 16 rows of a warp: 16*4 = 64 == 0 mod
    // 32 only every 8 rows, so at most 2 rows share a bank instead of 16.
    // (llama.cpp solves the same problem with its `sram_stride` "+4" padding,
    // mmq.cuh:131 -- `static_assert(stride % 8 == 4)` in every layout.)
    constexpr int SA_STRIDE = 256 + 16;       // int8 per row, padded
    // 18, not 20: with 16 token rows in sB the 48 KiB static budget (0xc000)
    // leaves only 0xd00 for sLs at NWARPS=8, and 20 int/row would need 10240 B.
    // 18 still rotates consecutive rows 2 ints (8 B) apart, which is what
    // breaks the all-rows-on-one-bank alias.
    constexpr int LS_STRIDE = 16 + 2;         // int per row, padded
    // DYNAMIC, not static: the 48 KiB static cap (0xc000) is what pins
    // WK_MMQ_TILE_TOKENS at 16 and forces a re-staging of sB every 16 tokens
    // -- 16 barriers per super-block against llama.cpp's 4 (see the barrier
    // ledger in the launch function).  sm_89 allows ~100 KB per SM of dynamic
    // shared, so sizing these three at launch is what lets TT grow.
    extern __shared__ int8_t smem_dyn[];
    int8_t *sA = smem_dyn;
    // sB holds STAGE_TILES*TILE_TOKENS token rows now that staging is batched;
    // before, at NWARPS=8, the 48 KiB static budget (0xc000) was exactly full
    // and LS_STRIDE had to go 20 -> 18 to make room for it.  Dynamic shared
    // removes that squeeze, but LS_STRIDE stays 18: it measures the same or
    // better and changing it only re-litigates a settled bank-conflict result.
    // Dropping the sB padding is NOT an option and is not a small effect --
    // measured 1.635 ms with stride 256 against 1.181 ms with stride 272 on the
    // IQ3_XXS ffn shape, a 38% penalty for all 16 rows landing on one bank.
    constexpr int SB_PAD = 16;
    constexpr int SBT_STRIDE = 256 + SB_PAD;
    constexpr int SA_BYTES = NWARPS * 16 * SA_STRIDE;
    constexpr int SB_BYTES = WK_MMQ_STAGE_TILES * WK_MMQ_TILE_TOKENS * SBT_STRIDE;
    int8_t *sB = sA + SA_BYTES;
    int8_t *sAw = sA + warp * 16 * SA_STRIDE;
    // ls 值域只到 ±32（IQ4_XS 的 -32 bias 是下限），用 short 存：每块省 4.6 KiB
    // 共享内存，为两 block/SM 留出空间。
    short *sLs = (short *)(sB + SB_BYTES);
    short *ls_w = sLs + warp * 16 * LS_STRIDE;
    using GridCache = WKIqGridCache<T>;
    uint32_t *sGrid = (uint32_t *)(sLs + NWARPS * 16 * LS_STRIDE);
    if constexpr (GridCache::enabled) {
        const uint32_t *gsrc = GridCache::src();
        for (int i = (int)threadIdx.x; i < GridCache::count; i += (int)blockDim.x)
            sGrid[i] = gsrc[i];
        __syncthreads();
    }

    // One accumulator per token-tile.  With grid.y == 1 the whole token range
    // is handled inside the kernel, so the 128-row weight slice is dequantized
    // from HBM ONCE per super-block b and hoisted over the token-tile loop
    // below.  (Previously grid.y == tokens/8 re-read the same 128-row weight
    // once per 8-token tile -- the prefill bandwidth cliff.)  acc[t] holds the
    // (16 rows x TT tokens) D-fragment sum for token-tile t, accumulated across
    // all super-blocks b.
    constexpr int TT = WK_MMQ_TILE_TOKENS;
    constexpr int NSTG = WK_MMQ_STAGE_TILES;     // acc-tiles per sB staging
    constexpr int NT = TT / 8;                    // mma instructions per tile
    constexpr int NACC = 4 * NT;                  // D registers per tile
    constexpr int MAX_TILES = MT;
    const int ntiles = (tokens + TT - 1) / TT;
    const int t_lo = Grouped ? 0 : (int)blockIdx.y * tpt;
    const int t_hi = Grouped ? ntiles : min(ntiles, t_lo + tpt);
    // The launcher guarantees tpt <= MAX_TILES (it raises njsplit until it is),
    // so a violation means that contract broke.  Clamp instead of trapping: the
    // kernel still has to reach its __syncthreads() unconditionally, and a trap
    // here would turn a wrong-but-running shape into a dead device.
    const int t_end = min(t_hi, t_lo + MAX_TILES);
    float acc[MAX_TILES][NACC];
#pragma unroll
    for (int t = 0; t < MAX_TILES; ++t)
#pragma unroll
        for (int l = 0; l < NACC; ++l) acc[t][l] = 0.0f;
    // acc[] is indexed by LOCAL tile (0..t_hi-t_lo-1): the global tile index is
    // t_lo+ti.

    for (int b = b_lo; b < b_hi; ++b) {
        const unsigned char *wb0 =
            w + (size_t)r0 * (size_t)nblk * block_bytes + (size_t)b * block_bytes;

        // Weight dequant, spread over the WHOLE warp so all 32 lanes unpack:
        // 16 rows x 2 group-pairs = 32 lanes, each taking 4 of the block's 8
        // groups.  Unpacking a whole row on one lane left 31 of 32 lanes idle
        // and was the kernel's real cost.
        //
        // Staged ONCE per b (hoisted over the token-tile loop below).
        //
        // NOTE on the row spread: this makes a warp touch 16 rows, whose HBM
        // addresses are 16*nblk*block_bytes apart (~104 KB for the 27B ffn,
        // where nblk*98 = 6664 B).  Narrowing it to 4 rows per warp (8 lanes
        // per row, which is what llama.cpp's loader does) was measured and made
        // NO difference (170.25 vs 170.29 tok/s), so the L2/coalescer already
        // absorbs the row stride and the address spread is not the bottleneck.
        // Do not "fix" it again without a measurement.
        // Lane assignment: 4 lanes per row (llama.cpp's threads_per_row for
        // IQ3_XXS), so one warp covers 8 rows and needs TWO passes for the
        // 16-row warp tile.  Lane -> (row, group pair) is unchanged in meaning:
        // row = lane>>2 + pass*8, gp = lane&3 picks one of the 8 groups.
        // Each lane therefore unpacks 2 groups instead of 4 -- the whole point:
        // the per-lane IQ3_XXS unpack (~4 grid lookups + 2 sign expansions) is
        // cut in half and the row's K is spread over 4 lanes rather than 2.
        for (int pass = 0; pass < 2; ++pass) {
            const int row = ((lane >> 2) + 8 * pass);          // 0..15
            const int gp = lane & 3;                           // 0..3
            const bool live = full_panel || (row_live && r0 + row < rows);
            if (live) {
                const unsigned char *wb = wb0 + (size_t)row * (size_t)nblk * block_bytes;
                int *dst = (int *)(sAw + row * SA_STRIDE);
                // 权重行末已有对齐填充，借用这 4 个字节存比例因子。
                if (gp == 0) *(float *)(sAw + row * SA_STRIDE + 256) = T::d_of(wb);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    // 4 lanes x 2 groups = groups 0..7 with NO gaps: 2 * gp+k.
                    // (4*gp+k with only k<2 covers 0,1,4,5 and silently drops
                    // the other half -- MVCHECK caught exactly that.)
                    const int g = 2 * gp + k;
                    int p[8];
                    int ls[2];
                    if constexpr (GridCache::enabled) T::group(wb, g, p, ls, sGrid);
                    else T::group(wb, g, p, ls);
                    ls_w[row * LS_STRIDE + g * 2 + 0] = ls[0];
                    ls_w[row * LS_STRIDE + g * 2 + 1] = ls[1];
                    for (int i = 0; i < 8; ++i) dst[g * 8 + i] = p[i];
                }
            } else {
                for (int k = 0; k < 2; ++k) {
                    const int g = 2 * gp + k;
                    ls_w[row * LS_STRIDE + g * 2 + 0] = 1;
                    ls_w[row * LS_STRIDE + g * 2 + 1] = 1;
                }
            }
        }

        // A-fragment REGISTERS, hoisted over the token-tile loop exactly like
        // sAw: the weight is the same for every token, so re-running
        // `load_ldmatrix` inside the token loop was pure waste -- 8 ldmatrix per
        // super-block per token tile, against llama.cpp doing it once
        // (mmq-vec-dot.cuh:226 `tile_A A[ntx][MMQ_TILE_NE_K/QI8_0]` filled
        // before the j loop).  With ntx == 1 our warp tile is a single 16-row
        // mini-tile, so the whole A tile is 8 fragments (k32 path) or 16 (k16).
        //
        // Registers: 8 * tile<16,8,int> == 8 * 4 int = 32 registers for k32,
        // 64 for the k16 path.  Both fit -- and they are the same registers the
        // per-tile loads were already occupying, just live across the loop.
        wk_tile<16, 8, int> Af[8];    // k32 path (scale16 == false)
        wk_tile<16, 4, int> Af16[16]; // k16 path (scale16 == true)
        if constexpr (!T::scale16) {
#pragma unroll
            for (int g = 0; g < 8; ++g)
                wk_mma::load_ldmatrix(Af[g], (const int *)sAw + g * 8, SA_STRIDE / 4);
        } else {
#pragma unroll
            for (int h = 0; h < 16; ++h)
                wk_mma::load_ldmatrix(Af16[h], (const int *)sAw + h * 4, SA_STRIDE / 4);
        }

        // Token tiles: sAw/ls_w are staged above and hoisted over this loop;
        // only the 8-token activation tile is re-staged per tile.
        // Constant-bounded (MAX_TILES) so the compiler keeps acc[t][l] in
        // REGISTERS, not local memory: a runtime-bounded loop would spill the
        // 16x4 float accumulator to local memory and the prefill matvec becomes
        // local-memory bound (measured: that is why the grid.y==1 hoist alone
        // gave only ~1.6x -- the weight-bandwidth win was eaten by the spill).
        // `tb >= tokens` guards the partial last tile; tokens is launch-uniform
        // (not thread-dependent), so the __syncthreads() below stay uniform.
        // sB staging depth: NSTG acc-tiles share ONE activation staging, which
        // is what cuts the barrier count.  Previously NSTG == 1 (stage 16
        // tokens, 2 barriers, repeat 8x for the 128-token J slab) = 16 barriers
        // per super-block against llama.cpp's 4.  Registers do NOT grow with
        // NSTG: acc[] stays MAX_TILES x NACC because the mma tile is still TT
        // tokens; only the sB buffer gets deeper (NSTG*TT rows).
#pragma unroll
        for (int ts = 0; ts < MAX_TILES; ts += NSTG) {
            if (!full_panel && t_lo + ts >= t_end) break;
            const int tb_s = (t_lo + ts) * TT;
            // Activation tile: Q8_K qs[256] at byte 4 (292-byte block).
            // Byte copies, not int4: 292 % 16 == 4, so neither a token row nor a
            // block start is 16-byte aligned.
            //
            // Previously `warp == 0 && lane < 8` with a 256-iteration inner
            // loop: 8 lanes copied 256 bytes each while the other 248 threads
            // sat at the barrier.  That serial loop runs once per (super-block,
            // token-tile), so its cost scales EXACTLY linearly with `tokens` --
            // which is the shape of the measured prefill cliff (tokens 8 -> 128
            // went 222 us -> 1799 us, 8.1x for 16x tokens).  Spread the same
            // 8x256 bytes over the whole block instead: `threadIdx.x` picks one
            // of the 8 token rows and one of the 32 byte-columns, so all 256
            // threads copy 8 bytes each and the barrier wait is one loop
            // iteration.
            // 2048 bytes over whatever the block actually has: stride by
            // blockDim.x so this is correct for ANY warp count (NWARPS is a
            // template parameter, so it is 128..256 threads here).  Binding one
            // row per warp -- `trow = threadIdx.x / 32` -- silently left rows 4..7
            // unwritten at 4 warps, which is exactly the bug this loop had.
            {
                // 16 bytes per thread as four 4-byte words, not 8 single bytes.
                //
                // Where the width came from: with the unpack AND the mma removed
                // entirely the kernel still took 1.276 of its 1.334 ms, so this
                // copy -- not HBM -- was the bottleneck.  (A temporary
                // memory-only branch was used to establish that and has been
                // removed; the numbers are IQ3_XXS ffn 17408x5120 at 525
                // tokens.)
                //
                // 4-byte words, not int2/int4: a q8_K block is 292 = 4*73 bytes,
                // so `b*292 + 4` is only 4-byte aligned for odd b and anything
                // wider faults with `misaligned address` (measured, both int4 and
                // int2).  4 B is the widest alignment the format guarantees and
                // it is already 4x the old per-instruction width.
                //
                // Staging the whole block's activation once per super-block b
                // (a 34 KB sB, one copy instead of nblk * MAX_TILES) was tried
                // and is WORSE -- it pushes shared past 48 KiB, halves
                // occupancy and lands at 1.247 ms against 1.231.  Per-tile sB
                // stays the optimum.
                const int tid = (int)threadIdx.x;
                const int nt  = (int)blockDim.x;
                constexpr int CHUNK = 16;
                for (int i = tid * CHUNK; i < NSTG * TT * 256; i += nt * CHUNK) {
                    const int trow = i >> 8;               // which of the 8 tokens
                    const int tcol = i & 255;              // byte offset in the row
                    int *dst = (int *)(sB + trow * SBT_STRIDE + tcol);
                    bool valid = full_panel || tb_s + trow < tokens;
                    int src_row = tb_s + trow;
                    if constexpr (Grouped) {
                        const int slot = gtile->slots[tb_s + trow];
                        valid = slot >= 0;
                        src_row = tok_map ? tok_map[max(slot, 0)] : max(slot, 0);
                    }
                    if (valid) {
                        const unsigned char *row =
                            xq + (size_t)src_row * (size_t)nblk * 292 + (size_t)b * 292 + 4;
                        // 把激活的比例因子放在行尾，供所有输出行复用。
                        if (tcol == 0) *(float *)(sB + trow * SBT_STRIDE + 256) = wk_q8k_d(row - 4);
                        const int *src = (const int *)(row + tcol);
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[2] = src[2];
                        dst[3] = src[3];
                    } else {
                        dst[0] = dst[1] = dst[2] = dst[3] = 0;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int su = 0; su < NSTG; ++su) {
                const int ti = ts + su;
                if (!full_panel && ti >= t_end - t_lo) break;
                const int tb = (t_lo + ti) * TT;
                // Row offset into the deeper sB: sub-tile su starts at su*TT rows.
                int8_t *sBs = sB + (size_t)(su * TT) * SBT_STRIDE;
                // 比例覆盖 32 个元素时一次 k32 MMA 即可；每 16 元素独立缩放时分两次 k16。
                // 每个超块在整数域完成加权累加，之后统一乘权重和激活的浮点比例。
                int isum[NACC];
    #pragma unroll
                for (int l = 0; l < NACC; ++l) isum[l] = 0;
                if constexpr (!T::scale16) {
    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
    #pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            wk_tile<8, 8, int> B_frag;
                            wk_tile<16, 8, int> D;
                            // 1 ldmatrix instead of 8 scalar LDS: SASS showed the
                            // generic loader emitting 8 x `LDS Rx, [Ry.X4]` per B
                            // fragment, i.e. 35 LDS against 8 IMMA in the hot loop.
                            // The 8x8 int overload exists and SBT_STRIDE (272) is
                            // 16B aligned, so it is legal here.
                            wk_mma::load_ldmatrix(B_frag,
                                (const int *)(sBs + ((size_t)n * 8) * SBT_STRIDE) + g * 8,
                                SBT_STRIDE / 4);
                            wk_mma::mma(D, Af[g], B_frag);
    #pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                const int mp = wk_tile<16, 8, int>::get_i(l);
                                isum[n * 4 + l] += ls_w[mp * LS_STRIDE + g * 2] * D.x[l];
                            }
                        }
                    }
                } else {
    #pragma unroll
                    for (int h = 0; h < 16; ++h) {
    #pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            wk_tile<8, 4, int> B_frag;
                            wk_tile<16, 8, int> D;
                            // A_frag comes from the hoisted Af16[] above; only B (the
                            // activation tile) is re-read per token tile.
                            wk_mma::load_generic(B_frag,
                                (const int *)(sBs + ((size_t)n * 8) * SBT_STRIDE) + h * 4,
                                SBT_STRIDE / 4);
                            wk_mma::mma(D, Af16[h], B_frag);
                            const int g = h >> 1;               // 32-element group
                            const int half = h & 1;
    #pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                const int mp = wk_tile<16, 8, int>::get_i(l);
                                // ls2 holds the second half's scale when the type has 16-element
                                // granularity; for 32-element types both entries are equal.
                                isum[n * 4 + l] += (half ? ls_w[mp * LS_STRIDE + g * 2 + 1]
                                                         : ls_w[mp * LS_STRIDE + g * 2]) * D.x[l];
                            }
                        }
                    }
                }
    #pragma unroll
                for (int n = 0; n < NT; ++n)
    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int mp = wk_tile<16, 8, int>::get_i(l);
                        const int np = wk_tile<16, 8, int>::get_j(l);
                        const int tkn = n * 8 + np;
                        if (!full_panel && (tb + tkn >= tokens || r0 + mp >= rows)) continue;
                        const float dx = *(const float *)(sAw + mp * SA_STRIDE + 256);
                        const float dy = *(const float *)(sBs + tkn * SBT_STRIDE + 256);
                        const float d = __fmul_rn(dx, dy);
                        // T::out_scale_q * OUT_SCALE_DEN: an integer template argument
                        // times a power-of-two denominator, because C++ forbids a
                        // floating-point template parameter.  Both factors are exact.
                        acc[ti][n * 4 + l] = __fadd_rn(acc[ti][n * 4 + l], __fmul_rn(
                            __fmul_rn(d, (float)isum[n * 4 + l]), (float)OUT_SCALE_Q / (float)OUT_SCALE_DEN));
                    }
                }   // su: sub-tiles sharing one sB staging
            // sB is re-staged for the next NSTG group; this barrier must be
            // reached by every thread even when the inner loop broke early, so
            // it sits outside it and is unconditional.
            __syncthreads();
        }   // ts: sB staging groups
    }

#pragma unroll
    for (int ti = 0; ti < MAX_TILES; ++ti) {
        const int t = t_lo + ti;
        if (!full_panel && t >= t_end) break;
        const int tb = t * TT;
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int mp = wk_tile<16, 8, int>::get_i(l);
                const int np = wk_tile<16, 8, int>::get_j(l);
                const int route = tb + n * 8 + np;
                if constexpr (Grouped) {
                    const int slot = route < tokens ? gtile->slots[route] : -1;
                    if (slot >= 0 && r0 + mp < rows) {
                        int dest = slot;
                        if constexpr (Scatter) dest = dst_pos ? dst_pos[slot] : slot;
                        float *cell = &out[(size_t)dest * (size_t)rows + (size_t)(r0 + mp)];
                        if (swiglu_mode) {
                            const float gate = *cell;
                            *cell = __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, expf(-gate))), acc[ti][n * 4 + l]);
                        } else *cell = acc[ti][n * 4 + l];
                    }
                } else if (full_panel || (route < tokens && r0 + mp < rows)) {
                    out[(size_t)route * (size_t)rows + (size_t)(r0 + mp)] = acc[ti][n * 4 + l];
                }
            }
    }
}

template <class T, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 2) wk_k_mmq_mma_iq(const unsigned char *__restrict__ w, const unsigned char *__restrict__ xq,
                                 float *__restrict__ out, int rows, int cols, int tokens, int tiles_per_cta) {
    constexpr int max_tiles = WK_MMQ_MAX_TILES;
    constexpr int panel_width = max_tiles * WK_MMQ_TILE_TOKENS;
    if constexpr (NWARPS == 8) {
        if (tiles_per_cta == max_tiles && (blockIdx.y + 1) * panel_width <= tokens &&
            (blockIdx.x + 1) * NWARPS * 16 <= rows) {
            wk_iq_panel<T, NWARPS, true>(w, xq, out, rows, cols, tokens, max_tiles);
            return;
        }
    }
    wk_iq_panel<T, NWARPS, false>(w, xq, out, rows, cols, tokens, tiles_per_cta);
}

// 分组预填充版本：每个 blockIdx.y 是一个 64 路由槽的专家分块，权重按 128 行
// 面板复用；tl 用 4 个 16 行 token 块（64 槽）以消除寄存器溢出。
template <class T, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 2) wk_k_mmq_mma_iq_grouped(
        const unsigned char *__restrict__ w, size_t stride, const unsigned char *__restrict__ xq,
        float *__restrict__ out, int rows, int cols, int tokens, int swiglu_mode,
        const int *tok_map, const ExpertSlots<64> *tiles, const int *tile_count) {
    wk_iq_panel<T, NWARPS, false, true, 4>(w, xq, out, rows, cols, tokens, 4, stride, tok_map, tiles, tile_count, swiglu_mode);
}

template<class T>
static int launch_grouped_panel_one(dim3 grid, const unsigned char *w, size_t stride, const unsigned char *q,
        float *out, int cols, int rows, int swiglu_mode, const int *tok_map, const ExpertSlots<64> *tiles,
        const int *tile_count, int ttype, cudaStream_t stream) {
    const int shmem = (8 * 16 * 272) + (WK_MMQ_STAGE_TILES * WK_MMQ_TILE_TOKENS * 272) + (8 * 16 * 18 * 2) + wk_iq_grid_bytes(ttype);
    static bool attr = false;
    if (!attr) {
        attr = true;
        cudaError_t rc = cudaFuncSetAttribute(wk_k_mmq_mma_iq_grouped<T, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, shmem);
        if (rc != cudaSuccess) return (int)rc;
    }
    wk_k_mmq_mma_iq_grouped<T, 8><<<grid, 256, shmem, stream>>>(w, stride, q, out, rows, cols, 64,
        swiglu_mode, tok_map, tiles, tile_count);
    return (int)cudaGetLastError();
}

// down 预填充按 dst_pos 把路由行散射回原输出位置；pos 为空时保持路由行顺序。
template <class T, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32, 2) wk_k_mmq_mma_iq_grouped_down(
        const unsigned char *__restrict__ w, size_t stride, const unsigned char *__restrict__ xq,
        float *__restrict__ out, int rows, int cols, int tokens,
        const int *tok_map, const ExpertSlots<64> *tiles, const int *tile_count, const int *dst_pos) {
    wk_iq_panel<T, NWARPS, false, true, 4, true>(w, xq, out, rows, cols, tokens, 4, stride, tok_map, tiles,
                                                 tile_count, 0, dst_pos);
}

template<class T>
static int launch_grouped_down_panel_one(dim3 grid, const unsigned char *w, size_t stride, const unsigned char *q,
        float *out, int cols, int rows, const int *tok_map, const int *dst_pos, const ExpertSlots<64> *tiles,
        const int *tile_count, int ttype, cudaStream_t stream) {
    const int shmem = (8 * 16 * 272) + (WK_MMQ_STAGE_TILES * WK_MMQ_TILE_TOKENS * 272) + (8 * 16 * 18 * 2) + wk_iq_grid_bytes(ttype);
    static bool attr = false;
    if (!attr) {
        attr = true;
        cudaError_t rc = cudaFuncSetAttribute(wk_k_mmq_mma_iq_grouped_down<T, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, shmem);
        if (rc != cudaSuccess) return (int)rc;
    }
    wk_k_mmq_mma_iq_grouped_down<T, 8><<<grid, 256, shmem, stream>>>(w, stride, q, out, rows, cols, 64,
        tok_map, tiles, tile_count, dst_pos);
    return (int)cudaGetLastError();
}

static int launch_grouped_gate_up_panel(const unsigned char *gate_w, const unsigned char *up_w,
        size_t gu_stride, const unsigned char *q_act, float *swiglu, int cols, int hidden,
        const int *tok_map, int count, int experts, int gu_type, int *scratch, cudaStream_t stream) {
    const dim3 grid((hidden + 127) / 128, min(count, count / kPrefillTileWidth + experts));
    const auto *tiles = reinterpret_cast<const ExpertSlots<64> *>(scratch + 1);
    for (int pass = 0; pass < 2; ++pass) {
        const unsigned char *w = pass == 0 ? gate_w : up_w;
        int rc;
        switch (gu_type) {
        case WK_TT_IQ3_XXS: rc = launch_grouped_panel_one<WKIq3Xxs>(grid, w, gu_stride, q_act, swiglu, cols, hidden, pass, tok_map, tiles, scratch, gu_type, stream); break;
        case WK_TT_IQ3_S: rc = launch_grouped_panel_one<WKIq3S>(grid, w, gu_stride, q_act, swiglu, cols, hidden, pass, tok_map, tiles, scratch, gu_type, stream); break;
        case WK_TT_IQ4_XS: rc = launch_grouped_panel_one<WKIq4Xs>(grid, w, gu_stride, q_act, swiglu, cols, hidden, pass, tok_map, tiles, scratch, gu_type, stream); break;
        case WK_TT_IQ2_S: rc = launch_grouped_panel_one<WKIq2S>(grid, w, gu_stride, q_act, swiglu, cols, hidden, pass, tok_map, tiles, scratch, gu_type, stream); break;
        case WK_TT_IQ2_XXS: rc = launch_grouped_panel_one<WKIq2Xxs>(grid, w, gu_stride, q_act, swiglu, cols, hidden, pass, tok_map, tiles, scratch, gu_type, stream); break;
        case WK_TT_IQ2_XS: rc = launch_grouped_panel_one<WKIq2Xs>(grid, w, gu_stride, q_act, swiglu, cols, hidden, pass, tok_map, tiles, scratch, gu_type, stream); break;
        default: return cudaErrorInvalidValue;
        }
        if (rc) return rc;
    }
    return (int)cudaSuccess;
}

// ---------------------------------------------------------------------------
// IQ prefill kernel, llama.cpp's dp4a shape (NOT the tensor-core one above).
//
// Why this exists: on sm_89 llama.cpp does NOT use an mma for the IQ dot.  Its
// `ggml_cuda_mmq_load_tiles_iq3_xxs` unpacks the weights into shared memory as
// plain int8 rows and `ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a` folds those rows
// against a q8_1 activation tile with __dp4a -- the tensor cores are only used
// by the *other* `_mma` vec_dot, which pairs with a different sram_stride (84
// vs 65, mmq.cuh:131 vs mmq-vec-dot.cuh:134) and which the IQ3_XXS dispatch
// does not select.  Our kernel went the other way (mma IS the dot), and it
// measures 71.9 TFLOPS on the 27B ffn shape against llama.cpp's 180.6.
//
// This kernel is a faithful port of that dp4a shape so the two can be
// compared on identical shapes.  Layout, verbatim from the source:
//
//   tile_x (weights), I=128 rows, sram_stride = 2*32+1 = 65 int per row:
//     [i*65 + 0 .. i*65+63]  256 int8 = the whole 256-element super-block,
//                            written as 8 lanes/row * QR3_XXS=4 * 2 ints
//                            (mmq-load-tiles.cuh: threads_per_row = 8)
//     [i*65 + 64]            unused padding (the +1 of the stride)
//   tile_df (weight scales), a SEPARATE array -- llama.cpp does not append them
//   to the rows, it writes `x_df[i*(MMQ_TILE_NE_K/4) + i/4 + kqsx]`:
//     [i*8 + i/4 + 0..7]     one float per 32-int8 group, the `i/4` being the
//                            +16 B/four-rows padding that keeps the 8 floats of
//                            a row off one shared-memory bank
//   tile_y (activations), J=128 rows x MMQ_TILE_Y_K = 4 + 32 = 36 int, matching
//   llama.cpp's `block_q8_1_mmq`, whose two accessors are
//   `y_qs = (const int*)y + 4` and `y_df = (const float*)y`:
//     [j*36 + 0..3]          4 float scales, one per 32 int8 (`d4[4]`)
//     [j*36 + 4..35]         128 int8 of the half of the super-block being dotted
//
// Our activations arrive as q8_K (292 B: one f32 scale + 256 int8 + bsums), not
// as `block_q8_1_mmq`, so the staging loop transposes them.  That is exact: q8_K
// carries ONE scale for all 256 values, so all four `d4` entries are that same
// number, and the 128-int8 halves are qs[k00h*4 ..] selected by `k00h` in INTS.
//
// The float scale is folded ONCE per (i, kqsx) here -- `d*ls/4` with `ls =
// 2*aux+1`, algebraically llama.cpp's `(ls_4bit*d + d/2)/2` -- i.e. exactly what
// the mma kernel applies as `d * isum * OUT_SCALE_Q/DEN`.  Both forms are exact
// in f32 for the values involved (ls is a small odd integer, d is an f16), and
// the accumulator is a plain float sum in ascending k order in both, so the two
// kernels agree bit for bit (that is what MVCHECK checks).
//
// Cost note (measured, 27B IQ3_XXS, 525-token prefill).  This shape runs at
// 425-426 tok/s against the mma kernel's 435-436, i.e. ~2.4% SLOWER, and
// PROF-GPU puts the per-launch time at 3052 us against 2912.
//
// Two rounds of measurement went into that number, and the second one is the
// interesting result:
//
//   * First version transposed q8_K -> `block_q8_1_mmq` on the accumulator
//     side of EVERY launch: 421-424 tok/s, 3103 us/launch.
//   * Now the quantizer emits the mmq reshape in the same pass it produces
//     q8_K (wk_launch_quantize_q8_K_mmq), so the tile staging here is
//     llama.cpp's contiguous copy: 425-426 tok/s, 3052 us/launch.
//
// So removing the redundant transpose bought 1.7% and the remaining gap is NOT
// memory traffic -- it is the dp4a dot itself being slower than the mma path on
// this shape.  llama.cpp picks dp4a on sm_89 only because ITS tile geometry,
// register budget and activation layout are all tuned around it; porting the
// instruction choice without the rest does not reproduce the result.  Do not
// read this kernel's presence as "dp4a is faster".
//
// Every index in the inner loop is a compile-time constant: I, J, nwarps and
// the k/VDR steps are template/constexpr, so `sum[...]` below is 64 scalars in
// REGISTERS.  This is the property the mma kernel lacks -- see the comment at
// the top of it.
// ---------------------------------------------------------------------------

#define WK_DP4A_I      128   // weight rows per block (llama.cpp's I for IQ3_XXS)
#define WK_DP4A_J      128   // tokens per block     (llama.cpp's J)
#define WK_DP4A_THREADS 256  // 8 warps, llama.cpp's nthreads
#define WK_DP4A_NE_K    32   // MMQ_TILE_NE_K: k per vec_dot call
#define WK_DP4A_VDR      8   // VDR_Q8_0_Q8_1_MMQ: int per dp4a chunk
#define WK_DP4A_SX      (2 * WK_DP4A_NE_K + 1)          // 65 int per weight row
// llama.cpp keeps the weight scales in their own array (`x_df`), NOT at the end
// of each weight row: `x_df[i*(MMQ_TILE_NE_K/4) + i/4 + kqsx]`.  The `i/4` is
// +16 B of padding per 4 rows, which is what keeps the 8 scale floats of one
// row off the same shared-memory bank.  One float per 32 int8 (one 8-int group).
#define WK_DP4A_SDF     8
#define WK_DP4A_DF(i, g) ((i) * WK_DP4A_SDF + (i) / 4 + (g))
// llama.cpp's `block_q8_1_mmq` layout, which is what vec_dot_q8_0_q8_1_dp4a
// reads: 4 float scales (one per 32 int8) followed by 128 int8 (32 int).
// `y_qs = (const int*)y + 4` and `y_df = (const float*)y` are exactly this.
#define WK_DP4A_SY      (4 + WK_DP4A_NE_K)              // 36: 4 scale ints + 32 int8 ints
#define WK_DP4A_NW      (WK_DP4A_THREADS / 32)          // 8 warps
#define WK_DP4A_NSUM    (WK_DP4A_J * WK_DP4A_I / WK_DP4A_THREADS)  // 64

// One thread's 64 accumulators, indexed by (j0/nwarps, i0/warp_size) exactly as
// llama.cpp indexes its `sum[]`.  I and J are compile-time, so both loops
// unroll to constant indices.
struct WKDp4aSums {
    float v[WK_DP4A_NSUM];
    __device__ __forceinline__ float &at(int jq, int iq) {
        return v[jq * (WK_DP4A_I / 32) + iq];
    }
};

// vec_dot_q8_0_q8_1_impl<float, 8>: 8 dp4a over 32 int8, scaled by (d8_0 * d8_1).
// v and u are `int*` into the int8 rows; we read them as 8 ints.
__device__ __forceinline__ float wk_dp4a_dot32(const int *v, const int *u,
                                               float d8_0, float d8_1) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < WK_DP4A_VDR; ++i) sumi = wk_dp4a(v[i], u[i], sumi);
    return __fmul_rn(__fmul_rn(d8_0, d8_1), (float)sumi);
}

// Weight unpack for one row / one super-block, producing the 8 ints (32 int8)
// that lane `kqsx` owns.
//
// Mapping, from mmq-load-tiles.cuh (`ggml_cuda_mmq_load_tiles_iq3_xxs`):
//   threads_per_row = (MMQ_ITER_K / (4*QR3_XXS)) / 2 = (256/16)/2 = 8
//   kqsx = threadIdx.x % 8
//   q3_packed = { get_int_b2(qs, 2*kqsx + 0), get_int_b2(qs, 2*kqsx + 1) }
//   for l in 0..QR3_XXS-1 (4):
//       grid_l = iq3xxs_grid[q3[2*l + 0]]      -> x_qs[i*65 + 8*kqsx + 2*l + 0]
//       grid_h = iq3xxs_grid[q3[2*l + 1]]      -> x_qs[i*65 + 8*kqsx + 2*l + 1]
//
// So lane `kqsx` owns the 8 ints at offset 8*kqsx, which is exactly ONE
// 32-element group (32 int8) -- group index kqsx, not 2*kqsx.  Reuses
// wk_iq3xxs_group32, the same helper the mma kernel calls, so both kernels
// multiply identical int8 bytes.
template <class T>
__device__ __forceinline__ int wk_dp4a_unpack_row(const unsigned char *wb, int kqsx, int out[8]) {
    int p[8];
    int ls[2];
    T::group(wb, kqsx, p, ls);
#pragma unroll
    for (int l = 0; l < 8; ++l) out[l] = p[l];
    return ls[0];
}

__global__ void wk_k_mmq_dp4a_iq(const unsigned char *__restrict__ w,
                                  const unsigned char *__restrict__ xq,
                                  float *__restrict__ out,
                                  int rows, int cols, int tokens, int ttype) {
    (void)ttype;
    extern __shared__ int smem[];
    int *tile_x = smem;                                  // I * SX int
    // x_df: one float per (row, 32-int8 group), padded `i/4` per row -- see
    // WK_DP4A_DF.  I*8 + I/4 floats.
    float *tile_df = (float *)(tile_x + WK_DP4A_I * WK_DP4A_SX);
    int *tile_y = (int *)(tile_df + WK_DP4A_I * WK_DP4A_SDF + WK_DP4A_I / 4);

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i0blk = blockIdx.x * WK_DP4A_I;
    const int j0blk = blockIdx.y * WK_DP4A_J;

    WKDp4aSums sum;
#pragma unroll
    for (int q = 0; q < WK_DP4A_NSUM; ++q) sum.v[q] = 0.0f;

    for (int k00 = 0; k00 < cols; k00 += 256) {
        // ---- weights: 8 lanes per row (llama.cpp threads_per_row = 8) ----
        {
            const int kqsx = tid & 7;
            for (int r = tid >> 3; r < WK_DP4A_I; r += WK_DP4A_THREADS / 8) {
                const int i = i0blk + r;
                int *dst = tile_x + r * WK_DP4A_SX;
                if (i < rows) {
                    const unsigned char *wb = w + (size_t)i * (size_t)(cols / 256) * 98 + (k00 / 256) * 98;
                    const int lsi = wk_dp4a_unpack_row<WKIq3Xxs>(wb, kqsx, dst + 8 * kqsx);
                    const float d = wk_f16_at(wb, 0);
                    // The weight scale.  llama.cpp writes `(ls*d + d/2)/2` with
                    // `ls = aux32 >> 28` (the RAW 4-bit value), which is
                    // d*(aux + 0.5)/2 = d*(2*aux + 1)/4.  Our helper already
                    // returns the doubled odd scale `2*aux + 1`, so feeding it
                    // into llama.cpp's expression adds a stray +d*0.5 term -- a
                    // quarter of the whole block's contribution.  Express it as
                    // d*ls/4, identical by construction to the mma kernel's
                    // `d * isum * 0.25` and to llama.cpp's value.
                    const float lsf = (float)lsi;
                    tile_df[WK_DP4A_DF(r, kqsx)] = __fmul_rn(__fmul_rn(lsf, d), 0.25f);
                } else {
#pragma unroll
                    for (int q = 0; q < 8; ++q) dst[8 * kqsx + q] = 0;
                    tile_df[WK_DP4A_DF(r, kqsx)] = 0.0f;
                }
            }
        }
        // ---- activations: J token rows x 36 int (32 int8 + 4 scale ints) ----
        {
            // Q8_K -> block_q8_1_mmq shape.  A Q8_K block is 256 int8 with ONE
            // f32 scale; block_q8_1_mmq is 128 int8 with FOUR float scales
            // (d4[0..3], one per 32 values).  The half selected by `half` picks
            // which 128 int8 land in tile_y, and all four d4 entries carry the
            // Q8_K scale -- Q8_K does not sub-divide it, so this is exact (not
            // an approximation), and `y_df[... + k0/8 % 4]` then returns the
            // same number for every k0.
            const unsigned char *base = xq + (size_t)(k00 / 256) * 292;
            const size_t tstride = (size_t)(cols / 256) * 292;
            // 4 scale ints + 32 qs ints per token row, one word per thread slot.
            for (int q = tid; q < WK_DP4A_J * WK_DP4A_SY; q += WK_DP4A_THREADS) {
                const int j = q / WK_DP4A_SY;
                const int w = q % WK_DP4A_SY;
                const int tj = j0blk + j;
                if (tj >= tokens) { tile_y[q] = 0; continue; }
                const unsigned char *yb = base + (size_t)tj * tstride;
                if (w < 4) {
                    // All four scales are the single Q8_K scale (see above).
                    *((float *)(tile_y + j * WK_DP4A_SY + w)) = wk_q8k_d(yb);
                } else {
                    // qs[] starts at byte 4; this launch stages the k00 half of
                    // the 256 int8, i.e. int8 [k00, k00+128) -> int [k00/4,
                    // k00/4 + 32).
                    const int *src = (const int *)yb + 1 + (k00 / 4) + (w - 4);
                    tile_y[j * WK_DP4A_SY + w] = *src;
                }
            }
        }
        __syncthreads();

        // ---- vec_dot, twice: k00 = 0 and k00 = 32 ----
        // llama.cpp reloads tile_y between the two calls (mmq.cuh:921 and :938
        // stage `by0` and `by0 + sz` respectively), because each call consumes a
        // DIFFERENT 128-value half of the activation.
        //
        // `xq` here is already in `block_q8_1_mmq` layout -- 4 float scales then
        // 128 int8 per block, two blocks per super-block -- because the
        // quantizer that produced it (wk_launch_quantize_q8_K_mmq) emitted that
        // reshape in the same pass.  So this is llama.cpp's contiguous
        // `tile_y[l] = by0[l]` copy, with NO per-launch transpose.  An earlier
        // version transposed out of q8_K every launch and had to get the
        // int-vs-int8 offset of the upper half right by hand.
#pragma unroll
        for (int half2 = 0; half2 < 2; ++half2) {
            const int k00h = half2 * WK_DP4A_NE_K;
            {
                // One mmq block is 36 ints (4 scale + 32 int8 payload), which is
                // exactly WK_DP4A_SY, so the copy is a straight 32-bit move.
                // 144 B = 4 float scales + 128 int8, i.e. sizeof(block_q8_1_mmq)
                // (mmq-smem.cuh's wk_block_q8_1_mmq, not visible up here).
                const int *base = (const int *)(xq +
                    ((size_t)(k00 / 256) * 2 + half2) * 144);
                const int tstride = 2 * (WK_DP4A_SY);   // two mmq blocks per super-block
                const int nsup = cols / 256;
                for (int q = tid; q < WK_DP4A_J * WK_DP4A_SY; q += WK_DP4A_THREADS) {
                    const int j = q / WK_DP4A_SY;
                    const int w = q % WK_DP4A_SY;
                    const int tj = j0blk + j;
                    if (tj >= tokens) { tile_y[q] = 0; continue; }
                    tile_y[j * WK_DP4A_SY + w] =
                        base[(size_t)tj * nsup * tstride + w];
                }
            }
            __syncthreads();

#pragma unroll
            for (int k01 = 0; k01 < WK_DP4A_NE_K; k01 += WK_DP4A_VDR) {
                const int k0 = k00h + k01;
#pragma unroll
                for (int jq = 0; jq < WK_DP4A_J / WK_DP4A_NW; ++jq) {
                    const int j = jq * WK_DP4A_NW + warp;
                    const int *y_qs = tile_y + j * WK_DP4A_SY + 4;
                    // All four d4 entries equal q8_K's single scale, so any
                    // index works; `(k0/8)%4` selects the quarter the dp4a
                    // consumes, matching llama.cpp's
                    // `y_df[j*MMQ_TILE_Y_K + (k0/QI8_1) % (MMQ_TILE_NE_K/QI8_1)]`.
                    const float dy = ((const float *)(tile_y + j * WK_DP4A_SY))[(k0 / 8) % 4];
#pragma unroll
                    for (int iq = 0; iq < WK_DP4A_I / 32; ++iq) {
                        const int i = iq * 32 + lane;
                        const int *x_qs = tile_x + i * WK_DP4A_SX;
                        const float dx = tile_df[WK_DP4A_DF(i, k0 / 8)];
                        // `k0 % 32` on the activation side: tile_y holds the 128
                        // int8 of this half, and the four k01 steps inside a
                        // half walk its four 32-int8 quarters.
                        sum.at(jq, iq) = __fadd_rn(sum.at(jq, iq),
                            wk_dp4a_dot32(x_qs + k0, y_qs + k01, dx, dy));
                    }
                }
            }
            __syncthreads();
        }   // half2
    }

    // ---- write back: sum[jq][iq] -> out[(j0blk+j)*rows + i0blk+i] ----
#pragma unroll
    for (int jq = 0; jq < WK_DP4A_J / WK_DP4A_NW; ++jq) {
        const int j = jq * WK_DP4A_NW + warp;
        const int tj = j0blk + j;
        if (tj >= tokens) continue;
#pragma unroll
        for (int iq = 0; iq < WK_DP4A_I / 32; ++iq) {
            const int i = i0blk + iq * 32 + lane;
            if (i < rows) out[(size_t)tj * (size_t)rows + (size_t)i] = sum.at(jq, iq);
        }
    }
}

// Launcher for the dp4a IQ kernel above.
static cudaError_t mmq_dp4a_iq_launch(const unsigned char *d_w, const unsigned char *d_xq,
                                      float *d_out, int rows, int cols, int tokens,
                                      cudaStream_t stream) {
    const int gridx = (rows + WK_DP4A_I - 1) / WK_DP4A_I;
    const int gridy = (tokens + WK_DP4A_J - 1) / WK_DP4A_J;
    const size_t shmem =
        (size_t)(WK_DP4A_I * WK_DP4A_SX + WK_DP4A_J * WK_DP4A_SY) * sizeof(int) +
        (size_t)(WK_DP4A_I * WK_DP4A_SDF + WK_DP4A_I / 4) * sizeof(float);
    // (I*SX + J*SY) int + (I*SDF + I/4) float = 12928*4 + 1056*4 = 55,936 B,
    // over the 48 KiB static limit, so it MUST go through the dynamic path
    // (which needs the opt-in below past 48 KiB).  ptxas -v: 0 stack frame,
    // 0 spill, 174 registers -- i.e. occupancy 1 block/SM, the same as the mma
    // kernel and as llama.cpp's own dp4a config.
    static bool opted = false;
    if (!opted) {
        if (shmem > 48 * 1024) {
            cudaError_t e = cudaFuncSetAttribute(wk_k_mmq_dp4a_iq,
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
            if (e != cudaSuccess) return e;
        }
        // NOTE: deliberately NO cudaDeviceSynchronize here.  It would break
        // graph capture (the engine captures one forward per chunk), and an
        // earlier version that added one was chasing a `misaligned address`
        // that turned out to be an int/byte offset mix-up in the activation
        // staging loop -- not an attribute-ordering problem.
        opted = true;
    }
    dim3 grid(gridx, gridy, 1);
    wk_k_mmq_dp4a_iq<<<grid, WK_DP4A_THREADS, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens,
                                                                WK_TT_IQ3_XXS);
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
        fprintf(stderr, "[dp4a] LAUNCH FAILED rows=%d cols=%d tokens=%d shmem=%zu grid=%dx%d: %s\n",
                rows, cols, tokens, shmem, gridx, gridy, cudaGetErrorString(le));
    }
    return le;
}

// WUKONG_CUDA_MMQ_DP4A=<tag,...> routes those types to the dp4a kernel above.
// Same parsing convention as wk_mma_iq_enabled: unset/"0" means off.
static bool wk_dp4a_enabled(int ttype) {
    // Re-read on every call: the A/B harness (/tmp/mbm/cmpsmall.cu) flips
    // $WUKONG_CUDA_MMQ_DP4A between two launches in one process to compare the
    // two kernels on identical data, and a cached value made both launches run
    // the same kernel (which reads as "the two agree perfectly").
    static int mode = -1;   // -1 unknown, 1 on, 2 off
    static char list[256];
    {
        const char *e = getenv("WUKONG_CUDA_MMQ_DP4A");
        if (e == nullptr || (e[0] == '0' && e[1] == '\0')) {
            mode = 2;
        } else {
            mode = 1;
            size_t n = sizeof(list) - 1;
            size_t i = 0;
            for (; i < n && e[i] != '\0'; ++i) list[i] = e[i];
            list[i] = '\0';
        }
    }
    if (mode == 2) return false;
    struct { int tt; const char *tag; } names[] = {
        {WK_TT_IQ3_XXS, "iq3_xxs"},
    };
    for (const auto &nm : names) {
        if (nm.tt != ttype) continue;
        const char *p = list;
        const size_t ln = strlen(nm.tag);
        while (*p) {
            while (*p == ',' || *p == ' ') ++p;
            if (strncmp(p, nm.tag, ln) == 0 && (p[ln] == ',' || p[ln] == '\0')) return true;
            while (*p && *p != ',') ++p;
        }
        return false;
    }
    return false;
}

// How many WARPS per block the IQ prefill tile should use.
//
// Occupancy is what is left on the table.  The tile is 16 rows per warp, so the
// original 8-warp shape is a 128-row block and the 27B ffn (rows=5120,
// cols=17408) launches only (5120+127)/128 = 40 blocks for 114 SMs -- 65% of
// the device idle on the largest matrix in the model.  Measured throughput on
// that shape was 17.2 GB/s, against 250+ GB/s the same weights achieve in the
// decode kernel.
//
// Fewer warps = more blocks AND less shared memory (`sA` is NWARPS*16*256 int8),
// so the small-row matrices fill the device.  This is deliberately a launch-shape
// change only: each block still owns whole rows over the whole K range, so the
// store stays a plain assignment and the float summation order is untouched.
//
// (The obvious other lever, splitting the K range across grid.y, measured
// slightly better -- 88.8 -> 105.3 tok/s -- but it needs atomicAdd, which
// reorders the float sums.  MVCHECK passed and the token stream still diverged
// from the --MMQ=0 reference, so it was dropped: this project's decode/prefill
// equivalence standard is the token stream, not a tolerance.)
//
// $WUKONG_CUDA_MMQ_WARPS forces the warp count (1..8; 8 restores the old shape).
static int wk_iq_warps(int rows) {
    static int forced = -1;
    if (forced < 0) {
        forced = 0;
        const char *raw = getenv("WUKONG_CUDA_MMQ_WARPS");
        if (raw != nullptr && *raw) {
            int v = atoi(raw);
            if (v >= 1 && v <= 8) forced = v;
            else fprintf(stderr, "cuda kernels: WUKONG_CUDA_MMQ_WARPS='%s' is not in 1..8; ignoring\n", raw);
        }
    }
    if (forced > 0) return forced;
    // 8 warps (128 rows/block, 256 threads) -- re-measured after WK_MMQ_MAX_TILES
    // dropped 128 -> 16.  The old note here said 4 warps and "w=4 vs w=8 is a
    // tie"; that tie was an artifact of the 2 KB per-thread accumulator.  With
    // the frame down to 128 B the 8-warp block no longer loses on occupancy and
    // wins outright:
    //   27B IQ3_XXS, 525-token prompt, tok/s:
    //     MAX_TILES \ warps:   4       8
    //          8              265.0   265.1
    //         16              268.7   274.1   <- both defaults
    //         24              267.7   274.1
    //         32              268.3   274.4
    // w=8 also halves the grid (27B ffn: 136 blocks per token slice instead of
    // 272), which is still 1.2x the 114 SMs once the token split is applied.
    // Historical sweep (MAX_TILES=128, IQ3_XXS, 525-token prompt) -- kept so the
    // old numbers are not re-litigated:
    //     warps:   1      2      4      8
    //   before:  94.6   96.0   97.4   88.5    (79-token prompt, pre-padding)
    //   after:  141.6  160.1  170.0  160.2    (525-token prompt, padded)
    //   J=128:  180.0  216.5  231.4  231.8
    (void)rows;
    return 8;
}

static cudaError_t mmq_mma_iq_launch(const unsigned char *d_w, const unsigned char *d_xq,
                                     float *d_out, int rows, int cols, int tokens, int ttype,
                                     cudaStream_t stream) {
    const int nw = wk_iq_warps(rows);
    const int rowtile = nw * 16;
    // grid.x is one row tile (NWARPS*16 rows) per block; grid.y is the token
    // split below.
    // J = tokens per block.  0 in the env var means "use the default"; a
    // negative value disables the split entirely (grid.y == 1, the old shape).
    //
    // 128 is not a padding-friendly round number, it is the measured optimum and
    // it is the SAME value llama.cpp's IQ3_XXS config picks (J=128,
    // mmq-config-ampere.cuh:293) -- two independent implementations converging.
    // 525-token IQ3_XXS prefill, tok/s:
    //     J:     0(old)  8     16    32    64    96    128   160   192   256
    //   tok/s:   202.3  121.0 169.6 206.2 225.7 224.8 233.7 231.8 227.9 225.0
    // The shape is a broad plateau, not a spike, so it does not need tuning per
    // model: 92/145/183-token prompts all peak at 64 or 128 too.
    //
    // Why splitting -- which RE-READS the weights 5x at 525 tokens -- is faster:
    // it is the same conclusion the chunk-size work reached from the other side.
    // This kernel is latency-bound, not bandwidth-bound (one launch costs ~the
    // same for 105 or 525 tokens), so what matters is how many independent
    // memory streams are in flight to hide the 600-800 ns HBM latency between
    // two __syncthreads().  grid.y == 1 gives the 27B ffn 272 blocks (2.4 per
    // SM); J=128 gives 272 x 5 = 1360 (12 per SM), and the extra parallelism is
    // worth far more than the duplicated traffic.  Confirmed by the J=8 point:
    // maximum parallelism but 66 weight re-reads, and it is the worst result.
    //
    // (K side of the same coin: raising the chunk 128 -> 1024 in engine.zig is
    // worth +18% and the two combine, 170.3 -> 233.7.)
    static int j_env = -2;
    if (j_env == -2) { const char* e = getenv("WUKONG_CUDA_MMQ_J"); j_env = e ? atoi(e) : 128; }
    // Tile unit is WK_MMQ_TILE_TOKENS tokens, not 8: the kernel sizes its
    // acc[] and its t_lo/t_hi from the same constant, so a launcher that
    // computed tiles at 8/tile would hand out twice the tpt the kernel
    // expects and silently leave half of every block's token range uncomputed.
    constexpr int TPT = WK_MMQ_TILE_TOKENS;
    const int ntiles = (tokens + TPT - 1) / TPT;
    int tiles_per_cta = j_env > 0 && j_env >= TPT ? j_env / TPT : ntiles;
    tiles_per_cta = min(tiles_per_cta, WK_MMQ_MAX_TILES);
    const dim3 grid((rows + rowtile - 1) / rowtile, (ntiles + tiles_per_cta - 1) / tiles_per_cta);
    const int threads = nw * WK_WARP;
    // Dynamic shared-memory size, mirroring the kernel's own three arrays:
    //   sA  = NWARPS*16*SA_STRIDE int8
    //   sB  = TILE_TOKENS*SBT_STRIDE int8
    //   sLs = NWARPS*16*LS_STRIDE int
    // SA/SB/LS strides are the constants inside the kernel (272/272/18); they
    // are repeated here because a __global__ template cannot export them, and a
    // mismatch means either a uint32 under-allocation (launch failure, loud) or
    // unused tail (harmless).  cudaFuncSetAttribute is per template instance,
    // so it has to happen once per (type, warp) -- cached in a static.
    const int shmem = (nw * 16 * 272) + (WK_MMQ_STAGE_TILES * WK_MMQ_TILE_TOKENS * 272) + (nw * 16 * 18 * 2) + wk_iq_grid_bytes(ttype);
    #define WK_IQ_ATTR(TP, W)                                                  \
        do {                                                                    \
            static bool done_##W = false;                                       \
            if (!done_##W) {                                                    \
                done_##W = true;                                                \
                cudaFuncSetAttribute(wk_k_mmq_mma_iq<TP, W>,                   \
                    cudaFuncAttributeMaxDynamicSharedMemorySize, shmem);         \
            }                                                                   \
        } while (0)
    #define WK_IQ_LAUNCH(TP)                                                   \
        do {                                                                    \
            WK_IQ_ATTR(TP, 1); WK_IQ_ATTR(TP, 2);                             \
            WK_IQ_ATTR(TP, 4); WK_IQ_ATTR(TP, 8);                             \
            switch (nw) {                                                       \
            case 1: wk_k_mmq_mma_iq<TP, 1><<<grid, threads, shmem, stream>>>(  \
                        d_w, d_xq, d_out, rows, cols, tokens, tiles_per_cta); break;           \
            case 2: wk_k_mmq_mma_iq<TP, 2><<<grid, threads, shmem, stream>>>(  \
                        d_w, d_xq, d_out, rows, cols, tokens, tiles_per_cta); break;           \
            case 4: wk_k_mmq_mma_iq<TP, 4><<<grid, threads, shmem, stream>>>(  \
                        d_w, d_xq, d_out, rows, cols, tokens, tiles_per_cta); break;           \
            default: wk_k_mmq_mma_iq<TP, 8><<<grid, threads, shmem, stream>>>( \
                        d_w, d_xq, d_out, rows, cols, tokens, tiles_per_cta); break;           \
            }                                                                   \
        } while (0)
    switch (ttype) {
        case WK_TT_IQ3_XXS: WK_IQ_LAUNCH(WKIq3Xxs); break;
        case WK_TT_IQ3_S:   WK_IQ_LAUNCH(WKIq3S);   break;
        case WK_TT_IQ2_S:   WK_IQ_LAUNCH(WKIq2S);   break;
        case WK_TT_IQ4_XS:  WK_IQ_LAUNCH(WKIq4Xs);  break;
        case WK_TT_IQ2_XXS: WK_IQ_LAUNCH(WKIq2Xxs); break;
        case WK_TT_IQ2_XS:  WK_IQ_LAUNCH(WKIq2Xs);  break;
        case WK_TT_IQ1_S:   WK_IQ_LAUNCH(WKIq1S);   break;
        case WK_TT_IQ1_M:   WK_IQ_LAUNCH(WKIq1M);   break;
        default:
            return (cudaError_t)-1;
    }
    #undef WK_IQ_LAUNCH
    return cudaGetLastError();
}

// WUKONG_CUDA_MMQ_KMM: "0" disables the K-family tensor-core path entirely;
// otherwise it is a comma list of `q.ttype` tag names to enable selectively
// (empty/unset = all five).  Read once per launch shape; a getenv on the
// prefill path is noise next to the kernel itself.
static bool wk_mma_k_enabled(int ttype) {
    static int mode = -1;   // -1 unknown, 0 all, 1 list
    static char list[256];
    if (mode < 0) {
        const char *e = getenv("WUKONG_CUDA_MMQ_KMM");
        if (e == nullptr) {
            mode = 0;
        } else if (e[0] == '0' && e[1] == '\0') {
            mode = 2;  // explicit off
        } else {
            mode = 1;
            size_t n = sizeof(list) - 1;
            size_t i = 0;
            for (; i < n && e[i] != '\0'; ++i) list[i] = e[i];
            list[i] = '\0';
        }
    }
    if (mode == 2) return false;
    if (mode == 0) return true;
    // Selective: match the tag name of this ttype against the list.
    struct { int tt; const char *tag; } names[] = {
        {WK_TT_Q2_K, "q2_k"}, {WK_TT_Q3_K, "q3_k"}, {WK_TT_Q4_K, "q4_k"},
        {WK_TT_Q5_K, "q5_k"}, {WK_TT_Q6_K, "q6_k"},
    };
    for (const auto &nm : names) {
        if (nm.tt != ttype) continue;
        const char *p = list;
        const size_t ln = strlen(nm.tag);
        while (*p) {
            while (*p == ',' || *p == ' ') ++p;
            if (strncmp(p, nm.tag, ln) == 0 && (p[ln] == ',' || p[ln] == '\0')) return true;
            while (*p && *p != ',') ++p;
        }
        return false;
    }
    return false;
}

// WUKONG_CUDA_MMQ_IQM: "0" disables the IQ-family tensor-core path entirely;
// otherwise it is a comma list of `q.ttype` tag names to enable selectively
// (empty/unset = all implemented).  Same shape as WUKONG_CUDA_MMQ_KMM so the
// two families A/B the same way.
static bool wk_mma_iq_enabled(int ttype) {
    static int mode = -1;   // -1 unknown, 0 all, 1 list, 2 off
    static char list[256];
    if (mode < 0) {
        const char *e = getenv("WUKONG_CUDA_MMQ_IQM");
        if (e == nullptr) {
            mode = 0;
        } else if (e[0] == '0' && e[1] == '\0') {
            mode = 2;
        } else {
            mode = 1;
            size_t n = sizeof(list) - 1;
            size_t i = 0;
            for (; i < n && e[i] != '\0'; ++i) list[i] = e[i];
            list[i] = '\0';
        }
    }
    if (mode == 2) return false;
    if (mode == 0) return true;
    struct { int tt; const char *tag; } names[] = {
        {WK_TT_IQ3_XXS, "iq3_xxs"},
        {WK_TT_IQ3_S,   "iq3_s"},
        {WK_TT_IQ2_S,   "iq2_s"},
        {WK_TT_IQ4_XS,  "iq4_xs"},
        {WK_TT_IQ2_XXS, "iq2_xxs"},
        {WK_TT_IQ2_XS,  "iq2_xs"},
        {WK_TT_IQ1_S,   "iq1_s"},
        {WK_TT_IQ1_M,   "iq1_m"},
    };
    for (const auto &nm : names) {
        if (nm.tt != ttype) continue;
        const char *p = list;
        const size_t ln = strlen(nm.tag);
        while (*p) {
            while (*p == ',' || *p == ' ') ++p;
            if (strncmp(p, nm.tag, ln) == 0 && (p[ln] == ',' || p[ln] == '\0')) return true;
            while (*p && *p != ',') ++p;
        }
        return false;
    }
    return false;
}




// See api.h.  `wk_dp4a_enabled` is the single source of truth for the switch.
extern "C" int wk_mmq_dp4a_wants(int ttype, int tokens) {
    return ttype == WK_TT_IQ3_XXS && wk_dp4a_enabled(ttype) && tokens <= WK_MMQ_MAX_TOKENS && wk_uses_mmq_tile(ttype, tokens);
}

// 2 mmq blocks per 256-element super-block, 144 B each.
extern "C" int wk_mmq_act_block_bytes(void) { return 2 * 144; }

extern "C" int wk_launch_mul_mat_vec_tile(const void *d_w_v, const void *d_xq_v,
                                           float *d_out, int rows, int cols,
                                           int tokens, int ttype, void *stream_v) {
    const unsigned char *d_w = (const unsigned char *)d_w_v;
    const unsigned char *d_xq = (const unsigned char *)d_xq_v;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (rows <= 0 || cols <= 0 || tokens <= 0) return 0;   // nothing to do
    const WKQuantInfo info = wk_quant_info(ttype);
    if (info.block_elems == 0) return (int)cudaErrorInvalidValue;
    if (cols % info.block_elems != 0) return (int)cudaErrorInvalidValue;
    // Declines: "not my shape, use the caller's fallback".  -1 is outside the
    // cudaError_t range (those are >= 0), so it cannot be mistaken for a launch
    // failure that would need reporting.
    // Q8_0 的每个 tile 最多处理 32 行，增加 tile 数不增加块内临时存储。
    if (tokens > WK_MMQ_MAX_TOKENS && !(ttype == WK_TT_Q8_0 && tokens <= 4096)) {
        // 拼接多个输入流后投影行数可能超过预填充批宽。该内核的临时区只与 tile 有关。
        if ((ttype == WK_TT_Q4_K || ttype == WK_TT_Q6_K) && tokens <= 64 * 65535 && wk_mma_k_enabled(ttype))
            return (int)mmq_mma_k_launch(d_w, d_xq, d_out, rows, cols, tokens, ttype, stream);
        return -1;
    }

    // Tensor-core path: 32-element weight family.  mma gives the SAME exact
    // int32 per-block dot as the dp4a path, so the result is bit-identical
    // (MVCHECK: mismatched=0).  All six 32-elem types route here; the 256-elem
    // family (K/IQ) routes here per-type once each is implemented and verified.
    if (info.block_elems == 32) {
        if (ttype == WK_TT_Q8_0) {
            if (cols < 256 || tokens < 8) return -1;
            if (rows >= 256 && tokens >= 32) {
                // 尾部权重行只在最后一块屏蔽，其余块仍可在 32 个词元间复用权重。
                const dim3 grid((rows + 15) / 16, (tokens + 31) / 32);
                if (rows % 16)
                    wk_mmq_q32_wide<false, 4, true><<<grid, 128, 0, stream>>>(
                        d_w, d_xq, d_out, rows, cols / 32, tokens, 0, 1, nullptr, nullptr, nullptr);
                else
                    wk_mmq_q32_wide<false, 4><<<grid, 128, 0, stream>>>(
                        d_w, d_xq, d_out, rows, cols / 32, tokens, 0, 1, nullptr, nullptr, nullptr);
                return cudaGetLastError();
            }
            if (rows % 16 || rows < 256) {
                wk_mmq_q32_wide<false, 1, true><<<dim3((rows + 15) / 16, (tokens + 7) / 8), 128, 0, stream>>>(
                    d_w, d_xq, d_out, rows, cols / 32, tokens, 0, 1, nullptr, nullptr, nullptr);
                return cudaGetLastError();
            }
            wk_mmq_q32_wide<false><<<dim3(rows / 16, (tokens + 7) / 8), 128, 0, stream>>>(
                d_w, d_xq, d_out, rows, cols / 32, tokens, 0, 1, nullptr, nullptr, nullptr);
            return cudaGetLastError();
        }
        return (int)mmq_mma_launch(d_w, d_xq, d_out, rows, cols, tokens, ttype, stream);
    }
    // K family (256 elements, per-16 scales).  Gated by WUKONG_CUDA_MMQ_KMM
    // (a comma list of ttype tags, or "0" to disable, default on) so each type
    // can be A/B'd against the dp4a tile kernel in isolation.
    if (info.block_elems == 256 && wk_mma_k_enabled(ttype) &&
        (ttype == WK_TT_Q2_K || ttype == WK_TT_Q3_K || ttype == WK_TT_Q4_K ||
         ttype == WK_TT_Q5_K || ttype == WK_TT_Q6_K)) {
        return (int)mmq_mma_k_launch(d_w, d_xq, d_out, rows, cols, tokens, ttype, stream);
    }

    // IQ family (256 elements, tensor-core path).  The mma D fragment IS the
    // 32-element integer reduction (see the block comment above
    // wk_k_mmq_mma_iq3xxs).  Gated by WUKONG_CUDA_MMQ_IQM ("0" to disable, or
    // a comma list of ttype tags, default on) so each type can be A/B'd
    // against the caller's thread-per-row kernel.
    // WUKONG_CUDA_MMQ_DP4A selects the llama.cpp-shaped dp4a kernel instead of
    // the mma one, per type, so the two can be measured on identical shapes.
    // Unset/"0" = mma (the long-standing path); a comma list of ttype tags
    // selects dp4a for exactly those types.  Currently only IQ3_XXS has a
    // dp4a kernel -- see wk_k_mmq_dp4a_iq.
    if (ttype == WK_TT_IQ3_XXS && wk_dp4a_enabled(ttype)) {
        return (int)mmq_dp4a_iq_launch(d_w, d_xq, d_out, rows, cols, tokens, stream);
    }
    if (info.block_elems == 256 && wk_mma_iq_enabled(ttype) &&
        (ttype == WK_TT_IQ3_XXS || ttype == WK_TT_IQ3_S || ttype == WK_TT_IQ2_S ||
         ttype == WK_TT_IQ4_XS || ttype == WK_TT_IQ2_XXS || ttype == WK_TT_IQ2_XS ||
         ttype == WK_TT_IQ1_S || ttype == WK_TT_IQ1_M)) {
        return (int)mmq_mma_iq_launch(d_w, d_xq, d_out, rows, cols, tokens, ttype, stream);
    }

    // Types with no tensor-core kernel yet DECLINE to the caller's
    // thread-per-row path rather than running the dp4a tile kernel: measured
    // on 27B IQ3_XXS prefill (523 tokens), the dp4a tile is 19.3 tok/s against
    // 36.2 for thread-per-row, so routing the IQ family there is strictly
    // worse.  Each remaining IQ type gets its own mma kernel and flips over
    // around.  Each remaining IQ type gets its own mma kernel and flips over
    // here:  IQ4_XS done (1 scale per 32 elements, signed ls, no sign table),
    // IQ2_XXS done (u64 grid -> 8 unsigned magnitude bytes, 7-bit ksigns
    // expansion, 1 positive odd scale per 32 elements = the IQ3_XXS shape).
    // Still falling back: IQ1_S, IQ1_M.  WKIq1S exists and is registered in
    // the launcher's switch, but deliberately NOT in the dispatch list above:
    // it produces a wrong result, and the failing probe is worth recording
    // because it rules out the obvious causes.
    //
    // Unit probe (rows=1 cols=256, d=1.0, every qs byte 0 so idx=0, ls=1,
    // all-ones activations; iq1s_grid[0] is eight -1 bytes): the correct
    // answer is grid(-256) + delta(-32) = -288.  Measured -64 with the delta
    // bit set and 0 with it clear.  So the integer (grid) part contributes
    // NOTHING while the delta term is right, and the shortfall is a clean 1/8
    // -- one group out of eight -- not the 1/4 the first reading suggested
    // (that reading was taken while the dispatch list still excluded IQ1_S, so
    // it measured the thread-per-row path, not this kernel).
    //
    // Ruled out: block_bytes/field offsets (50 = 2+32+16, matches
    // block_iq1_s), grid index extraction (qs[l] | (((qh>>3l)&7)<<8), matches
    // dequantize_row_iq1_s:2665), the scale ((qh>>12)&7, and the probe scales
    // linearly with it: ls=1 -> -64, ls=3 -> -192), the delta decomposition
    // (matches vecdotq.cuh:1210 wk_vec_dot_iq1_s_q8_k_part), p[] contents
    // (0xFFFFFFFF per int is what a signed -1 table should yield, and the
    // group() loop covers g=0..7), and both staging paths (k16 reads
    // (const int*)sAw + h*4, k32 reads + g*8, both of which are correct for
    // the other five traits).
    //
    // Next step is a fragment-level probe in the style of /tmp/frag/*.cu, not
    // another dispatch experiment.
    // IQ2_XS is done: its uint16 grid index + 7-bit sign code unpack into the
    // same 8-byte magnitude shape as IQ2_XXS, and its two per-16 scales go
    // through the existing scale16 path (see WKIq2Xs).
    return -1;
}

// ---------------------------------------------------------------------------
// 分组 BF16 专家 GEMM（全驻留显存的 BF16 专家，如多卡流水线的 Qwen4）
// ---------------------------------------------------------------------------
// 路由槽按专家分桶（group_expert_slots<16> 设备端构建），每个 tile 是同一专家的
// 16 个路由槽；一个 block 算 64 行 × 16 槽（4 warp，每 warp 一个 16×16 WMMA tile）。
// 同一 tile 的 16 个路由共享一次权重读取，权重按（专家, 行 tile）只读一遍；
// 输入 x 为 FP32，装载到共享内存时转 BF16，与 dense 投影的舍入一致。
// 槽位 -1 表示空槽，读零输入、不写输出。
#ifndef WK_CUDA_TURING
static __global__ void grouped_bf16(const __nv_bfloat16 *w, size_t stride_elems, const float *x,
                                    float *out, int cols, int rows, int repeat,
                                    const ExpertSlots<16> *tiles, const int *tile_count) {
    namespace wm = nvcuda::wmma;
    const int tile_id = blockIdx.y;
    if (tile_id >= *tile_count) return;
    const ExpertSlots<16> tile = tiles[tile_id];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row0 = blockIdx.x * 64 + warp * 16;
    constexpr int KCHUNK = 64;
    constexpr int KSTRIDE = 72; // 144 B 行跨距：16 字节对齐，供 WMMA 装载
    __shared__ __align__(32) __nv_bfloat16 sB[16][KSTRIDE];
    __shared__ __align__(32) __nv_bfloat16 sA[4][16][KSTRIDE];
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.f);
    const __nv_bfloat16 *we = w + (size_t)tile.expert * stride_elems;
    for (int k0 = 0; k0 < cols; k0 += KCHUNK) {
        // 输入列（B）：16 槽 × KCHUNK，FP32 → BF16；每线程两个 float4（4 个 f32
        // 转 2 个 bf162）。块内 128 线程恰好覆盖 16 × 64。
        {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = threadIdx.x + i * 128;
                const int s = idx / (KCHUNK / 4), kq = (idx % (KCHUNK / 4)) * 4;
                const int slot = tile.slots[s];
                const float4 v = slot >= 0 && k0 + kq < cols
                    ? *reinterpret_cast<const float4 *>(x + (size_t)(slot / repeat) * cols + k0 + kq)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
                const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
                const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
                *reinterpret_cast<uint2 *>(&sB[s][kq]) = make_uint2(
                    *reinterpret_cast<const unsigned *>(&lo), *reinterpret_cast<const unsigned *>(&hi));
            }
        }
        // 权重（A）：本 warp 的 16 行 × KCHUNK；每行 8 个 16 字节块，32 个 lane 各搬四块。
        {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j = lane + i * 32; // 0..127
                const int r = j / (KCHUNK / 8), chunk = j % (KCHUNK / 8);
                const int row = row0 + r;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (row < rows && k0 + chunk * 8 < cols)
                    v = *reinterpret_cast<const uint4 *>(we + (size_t)row * cols + k0 + chunk * 8);
                *reinterpret_cast<uint4 *>(&sA[warp][r][chunk * 8]) = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int sub = 0; sub < KCHUNK; sub += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __nv_bfloat16, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, __nv_bfloat16, wm::col_major> b;
            wm::load_matrix_sync(a, &sA[warp][0][sub], KSTRIDE);
            wm::load_matrix_sync(b, &sB[0][sub], KSTRIDE);
            wm::mma_sync(acc, a, b, acc);
        }
        __syncthreads();
    }
    __shared__ __align__(32) float sC[4][16][16];
    wm::store_matrix_sync(&sC[warp][0][0], acc, 16, wm::mem_row_major);
    __syncwarp();
    for (int j = lane; j < 16 * 16; j += 32) {
        const int r = j / 16, s = j % 16;
        const int slot = tile.slots[s];
        const int row = row0 + r;
        if (slot >= 0 and row < rows) out[(size_t)slot * rows + row] = sC[warp][r][s];
    }
}
#endif

extern "C" int wk_grouped_bf16(const unsigned char *w, size_t stride, const float *x, float *out,
                               int cols, int rows, const int *ids, int count, int repeat, int experts,
                               int *scratch, cudaStream_t stream) {
#ifdef WK_CUDA_TURING
    return cudaErrorNotSupported;
#else
    if (count <= 0 || cols % 64 != 0 || rows % 64 != 0) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemsetAsync(scratch, 0, sizeof(int), stream);
    if (err != cudaSuccess) return err;
    group_expert_slots<16><<<experts, 256, 0, stream>>>(
        ids, count, scratch, reinterpret_cast<ExpertSlots<16> *>(scratch + 1));
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    const int tiles_max = min(count, count / 16 + experts);
    grouped_bf16<<<dim3(rows / 64, tiles_max), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(w), stride / 2, x, out, cols, rows, repeat,
        reinterpret_cast<const ExpertSlots<16> *>(scratch + 1), scratch);
    return cudaGetLastError();
#endif
}
