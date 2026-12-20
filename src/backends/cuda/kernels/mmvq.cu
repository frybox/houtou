// mmvq.cu -- quantized matrix-vector products, ALL weight types, plus the
// activation quantizers they need (Q8_0 for the 32-element block family, Q8_K
// for the 256-element one) and the f32 path.
//
// ---------------------------------------------------------------------------
// DESIGN: one thread per output element, one type-dispatched dot function
// ---------------------------------------------------------------------------
// Anchors:
//   ggml/src/ggml-cuda/mmvq.cu          mul_mat_vec_q (grid/shape idea)
//   ggml/src/ggml-cuda/vecdotq.cuh      per-type vec_dot_* (numerics live in
//                                       this repo's vecdotq.cuh instead)
//   src/kernel.cu:239 (deleted)           k_matvec_q8 (dp4a + prefetch idea)
//
// DELIBERATE DIFFERENCE from the retired src/kernel.cu (deleted): that kernel
// parallelises a row across a warp and reduces with shuffles.  Here one thread
// owns one whole row
// and accumulates strictly left to right (block by block), which is exactly
// the CPU kernel's float addition tree.  A warp reduction reorders that tree,
// was measured to be ~1 ulp off, and compounds over 150+ matvecs per token into
// a different sampled token.  The acceptance criterion is an identical token
// stream, not a tolerance -- so the one-thread-per-row mapping stays, and the
// per-type functions in vecdotq.cuh are written to fold one block at a time.
//
// The "type table" is a compile-time switch (`wk_dot_row`) rather than an
// array of device function pointers: nvcc resolves the switch to a branch, and
// keeping it as code lets every type's block loop be unrolled.  The type list,
// block sizes and activation choice come from ONE table (wk_quant_info below)
// so a new type cannot be half-wired.
//
// ---------------------------------------------------------------------------
// ACTIVATION SIDE
// ---------------------------------------------------------------------------
// 32-element family (q8_0/q4_0/q4_1/q5_0/q5_1/iq4_nl) uses Q8_0 activations:
//   34 B per 32 elements, one quantized copy per (token, column range).
// 256-element family (q2_k..q6_k, iq1_s..iq4_xs) uses Q8_K activations:
//   292 B per 256 elements, d(f32) @0, qs[256] @4, bsums[16] @260.
// Both are produced ON THE GPU (wk_launch_quantize_q8_0 / _q8_K); nothing
// falls back to the CPU.
#include "common.cuh"
#include "vecdotq.cuh"
#include "api.h"
#include <cuda_bf16.h>

#include <stdlib.h>
#include <string.h>

// The per-type geometry table and the block/row dot helpers moved to
// dotq.cuh so that mmq.cu (the prefill tile kernel) can use the exact same
// definitions instead of a second copy (AGENTS.md: one source for one fact).
#include "dotq.cuh"
// Largest `tokens` the cooperative warp-per-row kernels accept, **per type**.
//
// This is the crossover between the two prefill matvec implementations, and it
// is a measurement, not a preference.  The mma tile stages a 16-row slab, so it
// pays a fixed cost (staging + barriers + SM drain) that only amortises once the
// batch fills the tile; the warp-per-row kernel has no such cost but reads the
// weights K times instead of once.  Measured on the 27B IQ3_XXS ffn shape
// (`rows=5120 cols=17408`, RTX 4090 D, 200 iterations per point):
//
//   k           4        5        6        7        8
//   IQ3_XXS   0.75x    0.97x    1.17x    1.36x    1.54x   (tile_us / wpr_us)
//   IQ4_XS    0.64x    0.81x    0.97x    1.13x    1.30x
//
// So IQ3_XXS flips over at k=6 and IQ4_XS at k=7.  A single constant of 5 would
// cost IQ4_XS 19% at k=5 and 3% at k=6, which is exactly the range speculative
// decoding lives in (verify blocks are 2..max_draft+1 rows).
//
// The value is the largest `tokens` that still goes to warp-per-row, so it is
// `flip - 1`.  Types not listed use `WK_COOP_MAX_DEFAULT`; that default is the
// most conservative measured crossover, so an unmeasured type never pays the
// tile's fixed cost on a batch too small to amortise it.
//
// `$WUKONG_COOP_MAX_TOKENS` overrides every type for A/B; `$WUKONG_COOP_MAX_TOKENS_<TT>`
// (TT = the `WK_TT_*` numeric tag) overrides one.  1 reproduces the old
// single-token-only dispatch.
#define WK_COOP_MAX_DEFAULT 4

static int wk_coop_max_tokens(int ttype) {
    static const struct { int ttype; int max_tokens; } table[] = {
        // Measured crossovers minus one (see the comment above).
        { WK_TT_IQ3_XXS, 5 },
        { WK_TT_IQ4_XS,  6 },
    };
    // `$WUKONG_COOPDBG`: print the decision the FIRST time each type is seen, so
    // "which kernel ran for this type" is a fact rather than an inference.
    const bool dbg = getenv("WUKONG_COOPDBG") != nullptr;
    const char *v = getenv("WUKONG_COOP_MAX_TOKENS");
    if (v != nullptr) {
        const int n = atoi(v);
        if (n >= 1) {
            if (dbg) fprintf(stderr, "[coop] ttype=%d max_tokens=%d ($WUKONG_COOP_MAX_TOKENS)\n", ttype, n);
            return n;
        }
    }
    // Per-type override: `WUKONG_COOP_MAX_TOKENS_<tag>`.  Built by hand rather
    // than with snprintf so this file keeps its existing include set.
    char key[64];
    {
        const char *pfx = "WUKONG_COOP_MAX_TOKENS_";
        size_t n = 0;
        while (pfx[n] != '\0' && n < sizeof key - 1) { key[n] = pfx[n]; ++n; }
        char digits[12];
        size_t nd = 0;
        int t = ttype < 0 ? -ttype : ttype;
        do { digits[nd++] = (char)('0' + t % 10); t /= 10; } while (t != 0 && nd < sizeof digits);
        if (ttype < 0 && n < sizeof key - 1) key[n++] = '-';
        while (nd > 0 && n < sizeof key - 1) key[n++] = digits[--nd];
        key[n] = '\0';
    }
    if (getenv(key) != nullptr) {
        const int n = atoi(getenv(key));
        if (n >= 1) {
            if (dbg) fprintf(stderr, "[coop] ttype=%d max_tokens=%d (%s)\n", ttype, n, key);
            return n;
        }
    }
    for (size_t i = 0; i < sizeof table / sizeof table[0]; ++i) {
        if (table[i].ttype == ttype) {
            if (dbg) fprintf(stderr, "[coop] ttype=%d max_tokens=%d (table)\n", ttype, table[i].max_tokens);
            return table[i].max_tokens;
        }
    }
    if (dbg) fprintf(stderr, "[coop] ttype=%d max_tokens=%d (default)\n", ttype, WK_COOP_MAX_DEFAULT);
    return WK_COOP_MAX_DEFAULT;
}


// ---------------------------------------------------------------------------
// matvec kernel: out[t*rows + r] = W[r] . x[t]
// ---------------------------------------------------------------------------
__global__ void wk_k_mul_mat_vec_q(const unsigned char *__restrict__ w,
                                    const unsigned char *__restrict__ xq,
                                    float *__restrict__ out,
                                    int rows, int cols, int tokens, int ttype) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * tokens;
    if (idx >= total) return;
    const WKQuantInfo info = wk_quant_info(ttype);
    const int nblk = cols / info.block_elems;
    const int t = idx / rows;
    const int r = idx - t * rows;

    const unsigned char *wrow = w + (size_t)r * (size_t)nblk * (size_t)info.block_bytes;
    const unsigned char *arow = xq + (size_t)t * (size_t)nblk * (size_t)info.act_bytes;
    out[(size_t)t * rows + r] =
        wk_dot_row(ttype, wrow, arow, info.block_bytes, info.act_bytes, nblk);
}

// ---------------------------------------------------------------------------
// Cooperative-row variant: one warp per output row.
//
// Why this exists.  The kernel above maps thread -> row, so the 32 threads of a
// warp walk 32 *different* rows: at any step their addresses are
// `nblk * block_bytes` apart (2200 B for IQ3_XXS at cols=5120), i.e. every load
// touches its own 128 B sector and the warp uses 1/128th of each.  Measured
// effect: the batchK path ran at ~80 GB/s of the 4090D's ~1008 GB/s.
// Flipping the mapping so a warp covers consecutive *blocks of one row* makes
// the warp read a contiguous 32 x block_bytes stretch -> fully coalesced.
//
// Reduced precision concern: the reduction order is NOT changed.  Each lane
// computes one block's term with `wk_dot_1blk`, the partial sums go to shared
// memory, and lane 0 folds them strictly b = 0 .. nblk-1 -- the same left-to-
// right order `wk_dot_row` uses, so the result is bit-identical (the file
// header forbids reordering; this respects it).
//
// Block shape is a template parameter (WARPS = warps per block, one row per
// warp).  `part` must be exactly WARPS deep: it is indexed by the warp number,
// which runs 0..WARPS-1, so the launcher's block size (WARPS*WK_WARP threads)
// and this dimension are ONE decision -- wk_coop_warps() below picks it and
// the host-side table instantiates every shape in the 1..8 domain.  WARPS=4
// (128 threads) is the measured-best shape on sm_89; see wk_coop_warps().
// ---------------------------------------------------------------------------
// A warp owns one output row and its lanes sweep the row's `nblk` blocks in
// strides of WK_WARP: at every step the 32 lanes read 32 *consecutive*
// blocks, which is what makes the load coalesced (see the file header).
//
// The partials live in DYNAMIC shared (extern __shared__): the launcher sizes
// it WARPS * nblk floats and passes the byte count at launch, so nblk is
// unbounded.  Slot (warp, b) is part_dyn[warp*nblk + b] (a row per warp);
// lane `l` writes block `l, l+32, l+64, ...` into that warp's row, so each
// block's term lands in its own slot regardless of how many blocks a lane
// owned.  Lane 0 then folds strictly b = 0..nblk-1 with __fadd_rn -- the
// same left-to-right order wk_dot_row produces, so the value is
// bit-identical to the thread-per-row mapping.  Shared-memory writes are
// conflict-free: within a warp the lane `l` of step `k` writes slot
// `l + 32k`, bank `(l + 32k) % 32 == l`, one per bank.
template <int WARPS>
__global__ void wk_k_mul_mat_vec_q_coop_t(const unsigned char *__restrict__ w,
                                           const unsigned char *__restrict__ xq,
                                           float *__restrict__ out,
                                           int rows, int cols, int tokens, int ttype,
                                           int memonly, int rpb) {
    const WKQuantInfo info = wk_quant_info(ttype);
    const int nblk = cols / info.block_elems;
    const int lane = threadIdx.x & (WK_WARP - 1);
    const int warp = threadIdx.x / WK_WARP;

    // Dynamic shared: the launcher sizes it WARPS * nblk floats (one slot per
    // (warp, block) -- the exact shape the static part[WARPS][WK_COOP_MAXNBLK]
    // used to have, just with the 256 bound gone) and passes the byte count as
    // the third <<<>>> argument, so nblk is unbounded.  Slot (warp, b) lives at
    // part_dyn[warp*nblk + b]; lane `l` writes block l, l+32, ... and lane 0
    // folds b = 0..nblk-1 strictly left to right, so the value stays
    // bit-identical to the static shape (see the header on reduction order).
    extern __shared__ float part_dyn[];
    // Each row the warp owns gets its OWN nblk-slot region, so the lane-0 fold
    // below is the same strict b = 0..nblk-1 order for every row -- multi-row
    // per warp must not change the reduction order (see the header contract).
    float *part_w = part_dyn + (size_t)warp * (size_t)rpb * nblk;

    // A warp owns `rpb` CONSECUTIVE rows: row (warp*rpb + k).  The base is
    // WARPS*rpb per block, so rows stay covered in order with no gaps.
    const int row_base = blockIdx.x * WARPS * rpb + warp * rpb;
    if (row_base >= rows) return;
    const size_t row_stride = (size_t)nblk * (size_t)info.block_bytes;

    // Tokens are split across grid.y (`tok_per_block` per block).  This is a
    // pure unrolling of the loop that used to sit here: every (row, token)
    // output is independent, `part_dyn` is private to the block, and the fold
    // below still runs b = 0..nblk-1 left to right for its own row, so the
    // value is bit-identical.  What it buys is OCCUPANCY: the launcher sizes the
    // grid as ceil(rows/rows_per_block) * ceil(tokens/tok_per_block), so a
    // short matrix (the 48-row q8_0 projections) no longer runs a full
    // 525-token sweep on 12 blocks out of 114 SMs.
    const int tok_per_block = gridDim.y > 0 ? (tokens + (int)gridDim.y - 1) / (int)gridDim.y : tokens;
    const int t_begin = (int)blockIdx.y * tok_per_block;
    const int t_end   = min(t_begin + tok_per_block, tokens);
    for (int t = t_begin; t < t_end; ++t) {
        const unsigned char *arow = xq + (size_t)t * (size_t)nblk * (size_t)info.act_bytes;

        // Lane `l` owns blocks l, l+32, l+64, ...; each step the warp reads
        // 32 consecutive blocks, coalesced.  Each term is stored at its own
        // block index so the lane-0 fold below is order-independent of strides.
        for (int b = lane; b < nblk; b += WK_WARP) {
            // All rpb rows in one pass: the rpb wk_dot_1blk chains are
            // independent (different rows, different weights), so issuing them
            // back to back gives the scheduler rpb-way ILP where the old
            // single-row mapping had one chain per warp.
            for (int k = 0; k < rpb; ++k) {
                const int row = row_base + k;
                if (row >= rows) break;
                const unsigned char *wrow = w + (size_t)row * row_stride;
                const unsigned char *pb = wrow + (size_t)b * (size_t)info.block_bytes;
                float *slot = part_w + (size_t)k * nblk + b;
                if (memonly) {
                    // Load-only: touch every byte of the block, no IQ math.  The
                    // address pattern, the lane->block mapping and the shared
                    // write are identical to the real path, so the difference in
                    // time is the IQ dot product plus its dependent loads.
                    int s = 0;
                    for (int i = 0; i < info.block_bytes; ++i) s += pb[i];
                    *slot = (float)s;
                } else {
                    *slot = wk_dot_1blk(ttype, pb,
                                         arow + (size_t)b * (size_t)info.act_bytes, 0.0f);
                }
            }
        }
        __syncwarp();

        // Fold `rpb` rows in PARALLEL: lane `k` folds row `k`.  Each row keeps
        // the strict b = 0..nblk-1 left-to-right fold that wk_dot_row uses, so
        // every value is bit-identical (the header's reduction-order contract).
        // Folding everything on lane 0 would serialize rpb*nblk FADDs and make
        // the reduction the bottleneck as rpb grows.
        if (lane < rpb && row_base + lane < rows) {
            const float *slot_row = part_w + (size_t)lane * nblk;
            float acc = 0.0f;
            for (int b = 0; b < nblk; ++b) acc = __fadd_rn(acc, slot_row[b]);
            out[(size_t)t * rows + row_base + lane] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// K-SPLIT decode kernel: `SPLIT` lanes cooperate on ONE 256-element weight block
// ---------------------------------------------------------------------------
// Why this exists.  `wk_k_mul_mat_vec_q_coop_t` above gives each lane an entire
// 256-element block, so a lane's dot is a strict serial chain of eight
// 32-element sub-blocks (8 x (2 grid lookups + 2 dp4a) into ONE accumulator).
// Measured on 27B IQ3_XXS decode (5120x10240 qkv), the coop kernel moves the
// weights at 251 GB/s while the SAME loads with the arithmetic replaced by a
// byte checksum reach 885 GB/s: decode is not bandwidth-starved, it is bound by
// that per-lane chain.  A microbenchmark over the identical bytes measured
// 251 GB/s at one lane per block, 285 at 2, 453 at 4 and 694 at 8 -- the chain,
// not the parallelism, is the limit.  llama.cpp reaches the same conclusion by
// different means (`vdr` splits K across lanes).
//
// Shape here.  Lane `l` of a warp works on block `b` and sub-block slice
// `l % SPLIT`, and the SPLIT lanes of one block are lane-consecutive so their
// weight reads for that block are one coalesced region.  Blocks stride by
// `WK_WARP / SPLIT`, so the warp still covers 32 blocks per step (unchanged
// coalescing) and every block is covered exactly once.
//
// REDUCTION.  Each lane holds a partial sum.  They are folded with a
// `SPLIT`-wide butterfly (`__shfl_down_sync` by 1, 2, 4) inside each subgroup,
// then the SPLIT-wide results are folded across the warp exactly like the coop
// kernel does -- except that the cross-warp part still goes through
// `part_dyn[block]` + a lane-0 strict `b = 0..nblk-1` fold, so the value stays
// in the same reduction class as the coop kernel (checked by WUKONG_MVCHECK).
//
// Deliberately NO `rpb`: multi-row-per-warp was measured worse on this model
// (17.8 -> 12.6 tok/s at rpb=4), and it multiplies the shared-memory footprint
// which is the other thing this kernel must keep small.
// `WARPS` warps cooperate on ONE row (the shape llama.cpp's `mul_mat_vec_q`
// uses: `blocks_per_iter = vdr*nwarps*32/qi`, so the whole block covers the row
// in a single pass).  The alternative -- each warp taking its own row, which is
// what this kernel originally did via `row = blockIdx.x*WARPS + warp` -- only
// ever gave one warp's worth of loads per row in flight, and on 27B IQ3_XXS
// decode that left the reduce cost dominant: a 20-block row needs 20 serial
// `__fadd_rn` plus 20 shared stores per token, against only 5 rounds of actual
// dot work when SPLIT=8.  Measured on the 27B: 26.9 tok/s with one warp per row
// vs a warp-group per row below.
//
// Lane->work mapping: lane `l` handles block `b` and the `l % SPLIT` slice of it,
// blocks stride by `WARPS*WK_WARP/SPLIT` so the warp group covers the row in
// `nblk / (WARPS * WK_WARP / SPLIT)` rounds and each lane's reads for a block
// stay contiguous.
// Upper bound on `tokens` for the split kernel's per-token register
// accumulators.  Must match `wk_coop_max_tokens`'s largest value with margin;
// the launcher asserts it (a larger batch would index past `acc[]`).
#define WK_SPLIT_MAX_TOKENS 16

// `TOK` is a COMPILE-TIME token count, exactly like llama.cpp's `ncols_dst`
// template parameter, because a runtime trip count makes `float acc[TOK]`
// un-indexable by the compiler: it placed the array in local memory (ptxas
// `STACK:80`) and every token's accumulate became a local load/store, which
// erased the whole point of reusing the weight block.  The launcher switches
// on `tokens` (1..WK_SPLIT_MAX_TOKENS) and instantiates each value once.
template <int WARPS, int SPLIT, int TOK>
__global__ void wk_k_mul_mat_vec_q_split_t(const unsigned char *__restrict__ w,
                                            const unsigned char *__restrict__ xq,
                                            float *__restrict__ out,
                                            int rows, int cols, int ttype) {
    const WKQuantInfo info = wk_quant_info(ttype);
    const int nblk = cols / info.block_elems;
    const int lane = threadIdx.x & (WK_WARP - 1);
    const int warp = threadIdx.x / WK_WARP;

    // One float per (token, block) for the whole warp group: each block's FULL
    // sum lands in its own token row, so the lane-0 fold below keeps the same
    // strict b = 0..nblk-1 order the coop kernel uses for EVERY token
    // (bit-identical reduction order, checked by MVCHECK).
    extern __shared__ float part_dyn[];
    float *part_all = part_dyn;

    const int row = blockIdx.x;
    if (row >= rows) return;
    const size_t row_stride = (size_t)nblk * (size_t)info.block_bytes;

    const int part = lane & (SPLIT - 1);        // which slice of the block
    const int lblock = lane / SPLIT;            // which lane-slot within a block
    constexpr int kBlocksPerStep = WK_WARP / SPLIT;
    // All WARPS warps walk one interleaved block sequence so no block is covered
    // twice: warp `w` starts at `lblock + w*kBlocksPerStep` and every step
    // advances by the full group width.
    constexpr int kGroupStep = WARPS * kBlocksPerStep;
    // Round the block count UP to a multiple of `kGroupStep` so every lane
    // executes the same number of loop rounds.  This is not cosmetic: with a
    // ragged trip count the warp is left DIVERGENT at the loop exit, and the
    // `__shfl_down_sync` below would have to run on a partial mask.  (The
    // original version used a full-mask `__syncwarp()` there instead and hung
    // the device outright whenever `nblk % kBlocksPerStep != 0`; measured:
    // SPLIT=2/4 hung on the very first block, while SPLIT=8 survived only
    // because 20 % 4 == 0.)
    const int rounds = (nblk + kGroupStep - 1) / kGroupStep;
    // Fast path: when `nblk` divides evenly the padding never triggers, so the
    // in-range test inside the loop is pure overhead on the hot path.
    const bool even = (nblk % kGroupStep) == 0;

    // The partial for block `b` and token `t` goes to its own shared slot, so
    // every lane group's result survives until the fold.
    //
    // The butterfly uses a FULL mask, so it must run when the whole warp is
    // converged: the body therefore always executes and only the STORE is
    // predicated on `b < nblk`.  (Running the shuffle inside `if (b < nblk)`
    // deadlocks: a padded round leaves some lanes at the reconvergence point
    // while the others enter `__shfl_down_sync(0xffffffff)`, which never
    // completes.  Measured as a hard hang of the whole device on the first
    // 2-token verify of a Q4_K projection, where nblk=20 does not divide the
    // 16-block group stride.)
    for (int r = 0; r < rounds; ++r) {
        const int b = lblock + warp * kBlocksPerStep + r * kGroupStep;
        const bool live = even || b < nblk;
        const unsigned char *pb = w + (size_t)row * row_stride +
                                  (size_t)(live ? b : 0) * (size_t)info.block_bytes;
        float acc[TOK];
        // WEIGHT DECODE ONCE, NOT TOK TIMES (see dotq.cuh's note on
        // `wk_dot_blk_part_tok_iq3_xxs`): the grid lookups and the sign
        // expansion depend only on `pb`.  Measured on 27B IQ3_XXS ffn down:
        // k=4 149.6 -> 99.9 us, bit-identical.
        constexpr int PER = 8 / SPLIT;
        const bool reuse = TOK > 1 && SPLIT >= 2 && PER > 0 && wk_has_tok_reuse(ttype);
        if (reuse) {
            WKW32 wd[PER];
            const int lo = part * PER;
            #pragma unroll
            for (int k = 0; k < PER; ++k) wd[k] = wk_decode_iq3_xxs_32(pb, lo + k);
            #pragma unroll
            for (int t = 0; t < TOK; ++t) {
                const unsigned char *ab = xq + ((size_t)t * (size_t)nblk +
                                                (size_t)(live ? b : 0)) * (size_t)info.act_bytes;
                acc[t] = live ? wk_dot_blk_part_tok_iq3_xxs<PER>(wd, pb, ab,
                                                                 (const unsigned char *)wk_q8k_qs(ab) + 32 * lo) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int t = 0; t < TOK; ++t) {
                const unsigned char *ab = xq + ((size_t)t * (size_t)nblk +
                                                (size_t)(live ? b : 0)) * (size_t)info.act_bytes;
                acc[t] = live ? wk_dot_blk_part(ttype, pb, ab, part, SPLIT) : 0.0f;
            }
        }
        // ONE butterfly for all tokens of this block: the shuffle is warp
        // (full-mask) work and must not be nested inside a per-token loop.
        // Nesting it made ptxas emit `BRA.DIV` convergence points between the
        // shuffles and the device deadlocked on the first 2-token verify.
        #pragma unroll
        for (int o = 1; o < SPLIT; o <<= 1) {
            #pragma unroll
            for (int t = 0; t < TOK; ++t) acc[t] += __shfl_down_sync(0xffffffffu, acc[t], o);
        }
        if (live && part == 0) {
            #pragma unroll
            for (int t = 0; t < TOK; ++t) part_all[(size_t)t * (size_t)nblk + b] = acc[t];
        }
    }
    // Block-wide barrier, NOT `__syncwarp()`: the WARPS warps of this block all
    // write `part_all`, so the fold has to wait for every warp, not just this
    // one.  It must be reached by ALL threads unconditionally -- a
    // `__syncthreads()` inside the `warp == 0` branch deadlocks the block.
    __syncthreads();
    // Strict left-to-right fold per token, matching wk_dot_row's order, on one
    // lane: b = 0..nblk-1 with __fadd_rn, so the value is bit-identical to the
    // single-token path.
    if (warp == 0 && lane == 0) {
        #pragma unroll
        for (int t = 0; t < TOK; ++t) {
            const float *slot = part_all + (size_t)t * (size_t)nblk;
            float sum = 0.0f;
            for (int b = 0; b < nblk; ++b) sum = __fadd_rn(sum, slot[b]);
            out[(size_t)t * rows + row] = sum;
        }
    }
}
// ---------------------------------------------------------------------------
// Q6_K 的 warp-per-row 解码点积。
//
// 旧路径在 cols=2048（nblk=8）时每个 warp 只有 8/32 个 lane 有效（一个 lane
// 负责整个 256 元素块，还要把整块展开到本地 w8[256]）。这里改为 4 个 lane
// 合算一个 256 元素块：32 个 lane 一次覆盖 8 个块，每 lane 负责连续两个
// 32 元素单元（64 个元素），全部元素都直接按 6 位打包布局解成 int8 喂给
// dp4a，不再经过本地数组。整数部分跨 lane 精确求和后再乘块比例，各块按
// 顺序由 lane 0 折叠，结果与旧 wk_dot_1blk/coop 路径逐位一致。
// 只读权重/激活，不需要 wk_ld_u32 的 memory clobber（那会让编译器无法调度
// 这些载入，并把巨型 split 模板的 ptxas 时间拖到数分钟）。
static __device__ __forceinline__ unsigned short q6_nc_u16(const unsigned char *p) {
    unsigned short v;
    asm("ld.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
static __device__ __forceinline__ unsigned int q6_nc_u32(const unsigned char *p) {
    const unsigned int lo = q6_nc_u16(p);
    const unsigned int hi = q6_nc_u16(p + 2);
    return lo | (hi << 16);
}
__global__ void wk_k_q6k_matvec_warp(const unsigned char *__restrict__ w,
                                     const unsigned char *__restrict__ xq,
                                     float *__restrict__ out, int rows, int cols) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int nblk = cols / 256;
    const unsigned char *wrow = w + (size_t)row * (size_t)nblk * 210;
    const int part = lane & 3;
    const int h = part >> 1;
    const int hi_nib = part & 1;
    const int ql_shift = hi_nib ? 4 : 0;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nblk; b0 += 8) {
        const int b = b0 + (lane >> 2);
        const bool live = b < nblk;
        const unsigned char *wb = wrow + (size_t)(live ? b : b0) * 210;
        const unsigned char *ab = xq + (size_t)(live ? b : b0) * 292;
        int isum = 0;
        if (live) {
            const signed char *sc = (const signed char *)(wb + 192);
            // 每个 lane 负责两个连续 32 元素单元：u0=2*part、u1=u0+1。
            // 单元 2k/2k+1 共用同一份 qh 半块；ql 则分别落在 ql 的低/高 32 字节。
            const unsigned char *ql0 = wb + h * 64;
            const unsigned char *ql1 = ql0 + 32;
            const unsigned char *qhp = wb + 128 + h * 32;
            const unsigned char *q8 = ab + 4;
            const unsigned char *ap0 = q8 + (2 * part) * 32;
            const unsigned char *ap1 = ap0 + 32;
            const int qh_shift = 4 * hi_nib;
            int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
#pragma unroll
            for (int k = 0; k < 32; k += 4) {
                const unsigned int qh4 = q6_nc_u32(qhp + k);
                const unsigned int ql4_0 = q6_nc_u32(ql0 + k);
                const unsigned int ql4_1 = q6_nc_u32(ql1 + k);
                const unsigned int a4_0 = q6_nc_u32(ap0 + k);
                const unsigned int a4_1 = q6_nc_u32(ap1 + k);
                const unsigned int val0 = ((ql4_0 >> ql_shift) & 0x0f0f0f0fu) |
                                          (((qh4 >> qh_shift) & 0x03030303u) << 4);
                const unsigned int val1 = ((ql4_1 >> ql_shift) & 0x0f0f0f0fu) |
                                          (((qh4 >> (qh_shift + 2)) & 0x03030303u) << 4);
                // 6 位无符号值 0..63 转成有符号 int8（减 32）：直接异或 0x20
                // 在值 <32 时得到 +32..+63 而不是 -32..-1；用 |0x80 防跨字节借位。
                const int wv0 = (int)(((val0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                const int wv1 = (int)(((val1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                if (k < 16) {
                    lo0 = wk_dp4a(wv0, (int)a4_0, lo0);
                    lo1 = wk_dp4a(wv1, (int)a4_1, lo1);
                } else {
                    hi0 = wk_dp4a(wv0, (int)a4_0, hi0);
                    hi1 = wk_dp4a(wv1, (int)a4_1, hi1);
                }
            }
            const int u0 = 2 * part;
            isum = lo0 * (int)sc[2 * u0] + hi0 * (int)sc[2 * u0 + 1] +
                   lo1 * (int)sc[2 * u0 + 2] + hi1 * (int)sc[2 * u0 + 3];
        }
        // 4 个 lane 的整数部分先精确求和，再乘该块比例。
        isum += __shfl_down_sync(0xffffffffu, isum, 2, 4);
        isum += __shfl_down_sync(0xffffffffu, isum, 1, 4);
        float blk = 0.0f;
        if (live && part == 0) {
            const float dy = __uint_as_float(q6_nc_u32(ab));
            const float d = __fmul_rn(wk_f16_at(wb, 208), dy);
            blk = __fmul_rn(d, (float)isum);
        }
        // lane0 按 b 顺序折叠本轮的 8 个块（与 coop 的 b=0..nblk-1 一致）。
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float bi = __shfl_sync(0xffffffffu, blk, 4 * i);
            if (b0 + i < nblk) acc = __fadd_rn(acc, bi);
        }
    }
    if (lane == 0) out[row] = acc;
}

// Q6_K 单 token 的共享内存版本：每个 warp 负责一行，先把整行权重和整份
// 激活用合并访问搬进共享内存（行字节数 = nblk*210，nblk 为 8 的倍数时
// 16 字节对齐，可用 uint4），再在共享内存里解码。旧版直接从全局内存做
// 2 字节窄读，warp 内 32 个 lane 落在 16 个不同 sector，L1 请求放大数倍，
// 实测 head(248320x2048) 只有 103 GB/s；共享版约 177 GB/s。
static __device__ __forceinline__ unsigned short q6s_u16(const unsigned char *p) {
    return *reinterpret_cast<const unsigned short *>(p);
}
static __device__ __forceinline__ unsigned int q6s_u32(const unsigned char *p) {
    return (unsigned int)q6s_u16(p) | ((unsigned int)q6s_u16(p + 2) << 16);
}
template <int WARPS>
__global__ void wk_k_q6k_matvec_smem(const unsigned char *__restrict__ w,
                                     const unsigned char *__restrict__ xq,
                                     float *__restrict__ out, int rows, int cols) {
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblk = cols / 256;
    const int row = blockIdx.x * WARPS + warp;
    const int act_bytes = nblk * 292;
    const int row_bytes = nblk * 210;
    const int act_pad = (act_bytes + 15) & ~15;
    const int row_pad = (row_bytes + 15) & ~15;
    const int words = act_bytes >> 2;
    unsigned int *adst = reinterpret_cast<unsigned int *>(smem);
    const unsigned int *asrc = reinterpret_cast<const unsigned int *>(xq);
    for (int i = tid; i < words; i += WARPS * 32) adst[i] = asrc[i];
    __syncthreads();
    if (row >= rows) return;
    unsigned char *sbuf = smem + act_pad + warp * row_pad;
    const unsigned char *src = w + (size_t)row * (size_t)row_bytes;
    const uint4 *vsrc = reinterpret_cast<const uint4 *>(src);
    uint4 *vdst = reinterpret_cast<uint4 *>(sbuf);
    const int nvec = row_bytes >> 4;
    for (int i = lane; i < nvec; i += 32) vdst[i] = vsrc[i];
    __syncwarp();

    const int part = lane & 3;
    const int h = part >> 1;
    const int hi_nib = part & 1;
    const int ql_shift = hi_nib ? 4 : 0;
    float acc = 0.0f;
    for (int b0 = 0; b0 < nblk; b0 += 8) {
        const int b = b0 + (lane >> 2);
        const bool live = b < nblk;
        const unsigned char *wb = sbuf + (live ? b : b0) * 210;
        const unsigned char *ab = smem + (live ? b : b0) * 292;
        int isum = 0;
        if (live) {
            const signed char *sc = reinterpret_cast<const signed char *>(wb + 192);
            const unsigned char *ql0 = wb + h * 64;
            const unsigned char *ql1 = ql0 + 32;
            const unsigned char *qhp = wb + 128 + h * 32;
            const unsigned char *q8 = ab + 4;
            const unsigned char *ap0 = q8 + (2 * part) * 32;
            const unsigned char *ap1 = ap0 + 32;
            const int qh_shift = 4 * hi_nib;
            int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
#pragma unroll
            for (int k = 0; k < 32; k += 4) {
                const unsigned int qh4 = q6s_u32(qhp + k);
                const unsigned int ql4_0 = q6s_u32(ql0 + k);
                const unsigned int ql4_1 = q6s_u32(ql1 + k);
                const unsigned int a4_0 = q6s_u32(ap0 + k);
                const unsigned int a4_1 = q6s_u32(ap1 + k);
                const unsigned int val0 = ((ql4_0 >> ql_shift) & 0x0f0f0f0fu) |
                                          (((qh4 >> qh_shift) & 0x03030303u) << 4);
                const unsigned int val1 = ((ql4_1 >> ql_shift) & 0x0f0f0f0fu) |
                                          (((qh4 >> (qh_shift + 2)) & 0x03030303u) << 4);
                const int wv0 = (int)(((val0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                const int wv1 = (int)(((val1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                if (k < 16) {
                    lo0 = wk_dp4a(wv0, (int)a4_0, lo0);
                    lo1 = wk_dp4a(wv1, (int)a4_1, lo1);
                } else {
                    hi0 = wk_dp4a(wv0, (int)a4_0, hi0);
                    hi1 = wk_dp4a(wv1, (int)a4_1, hi1);
                }
            }
            const int u0 = 2 * part;
            isum = lo0 * (int)sc[2 * u0] + hi0 * (int)sc[2 * u0 + 1] +
                   lo1 * (int)sc[2 * u0 + 2] + hi1 * (int)sc[2 * u0 + 3];
        }
        isum += __shfl_down_sync(0xffffffffu, isum, 2, 4);
        isum += __shfl_down_sync(0xffffffffu, isum, 1, 4);
        float blk = 0.0f;
        if (live && part == 0) {
            float dy;
            memcpy(&dy, ab, 4);
            blk = __fmul_rn(__fmul_rn(wk_f16_at(wb, 208), dy), (float)isum);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float bi = __shfl_sync(0xffffffffu, blk, 4 * i);
            if (b0 + i < nblk) acc = __fadd_rn(acc, bi);
        }
    }
    if (lane == 0) out[row] = acc;
}

// ---------------------------------------------------------------------------
// f16 / bf16 weights x f32 activation (the "w16" family).
//
// f16 and bf16 have no block metadata, so there is nothing to quantize: the
// weights stay in their native 2-byte form on the device (one u16 per element)
// and are expanded INSIDE the kernel.  No f32 copy of the weights exists
// anywhere -- resident footprint is 2 B/elem, not 4.
//
// The activation is the engine's own f32 vector, NOT a quantized copy:
//   - the widening is exact for both types (bf16 is the truncated high half of
//     an f32; f16 -> f32 is exact), so the products are the same f32 values the
//     materialized-f32 kernel multiplied;
//   - quantizing the activation to Q8_0 costs ~5 significant digits, and on a
//     0.8B BF16 model that is enough to flip an argmax in a near-tie and
//     diverge the rest of the generation.  Measured: the Q8_0-activation CPU
//     path matched the baseline for 42 tokens, then diverged.
//
// Accumulation order is one thread per output row, `c = 0..cols-1` left to
// right -- the same fold `wk_k_mul_mat_vec_f32` below uses, so a bf16 row here
// is bit-identical to the same row run as f32, and the CUDA BF16 token stream
// stays identical to the f32-materialization baseline.  A warp-cooperative
// reduction would agree only to ~1 ulp; deliberately not used (see the file
// header's reduction-order contract).
// ---------------------------------------------------------------------------
__global__ void wk_k_mul_mat_vec_w16(const unsigned char *__restrict__ w,
                                      const float *__restrict__ x,
                                      float *__restrict__ out,
                                      int rows, int cols, int tokens, int ttype) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * tokens;
    if (idx >= total) return;
    const int t = idx / rows;
    const int r = idx - t * rows;
    const unsigned char *wrow = w + (size_t)r * (size_t)cols * (size_t)WK_BYTES_F16;
    const float *xrow = x + (size_t)t * (size_t)cols;
    out[(size_t)t * rows + r] = wk_dot_row_w16(ttype, wrow, xrow, cols);
}

// f16/bf16 weights x f32 activation, warp-per-row cooperative (decode hot path).
// One warp owns one output row; lanes stride 4 elements at a time (8-byte weight
// load + 16-byte float4 activation load -> coalesced), then the warp reduces with
// shuffles.  The previous one-thread-per-row mapping (`wk_k_mul_mat_vec_w16` above)
// made the 32 lanes of a warp read 32 *different* rows: uncoalesced, ~1 sector per
// lane, which starves the weight streaming that decode is bound by.  The
// reduction order is a tree (1 ulp off the left-to-right fold); prefill does not
// use this kernel (cuBLAS GEMM path) and decode does not require bit-exactness
// against the CPU (see AGENTS.md 4).
template <int WARPS>
__global__ void wk_k_mul_mat_vec_w16_coop(const unsigned char *__restrict__ w,
                                          const float *__restrict__ x,
                                          float *__restrict__ out,
                                          int rows, int cols, int tokens, int ttype) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * WARPS + warp;
    if (row >= rows) return;
    const uint16_t *wrow = reinterpret_cast<const uint16_t *>(w) + (size_t)row * (size_t)cols;
    const int vec_end = cols & ~3;
    const int gt = gridDim.y > 0 ? (int)gridDim.y : 1;
    const int tok_begin = tokens * (int)blockIdx.y / gt;
    const int tok_end = tokens * ((int)blockIdx.y + 1) / gt;
    for (int t = tok_begin; t < tok_end; ++t) {
        const float *xrow = x + (size_t)t * (size_t)cols;
        float acc = 0.0f;
        for (int c = lane * 4; c < vec_end; c += 128) {
            const uint2 raww = *reinterpret_cast<const uint2 *>(wrow + c);
            const float4 xv = *reinterpret_cast<const float4 *>(xrow + c);
            if (ttype == WK_TT_BF16) {
                acc = fmaf(__uint_as_float((raww.x & 0xffffu) << 16), xv.x, acc);
                acc = fmaf(__uint_as_float((raww.x >> 16) << 16), xv.y, acc);
                acc = fmaf(__uint_as_float((raww.y & 0xffffu) << 16), xv.z, acc);
                acc = fmaf(__uint_as_float((raww.y >> 16) << 16), xv.w, acc);
            } else {
                const __half2 h0 = *reinterpret_cast<const __half2 *>(&raww.x);
                const __half2 h1 = *reinterpret_cast<const __half2 *>(&raww.y);
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                acc = fmaf(f0.x, xv.x, acc);
                acc = fmaf(f0.y, xv.y, acc);
                acc = fmaf(f1.x, xv.z, acc);
                acc = fmaf(f1.y, xv.w, acc);
            }
        }
        for (int c = vec_end + lane; c < cols; c += 32) {
            const float wv = ttype == WK_TT_BF16
                ? __uint_as_float((uint32_t)wrow[c] << 16)
                : __half2float(__ushort_as_half(wrow[c]));
            acc = fmaf(wv, xrow[c], acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) out[(size_t)t * rows + row] = acc;
    }
}

// f32 weights x f32 activation, same one-thread-per-element mapping.
__global__ void wk_k_mul_mat_vec_f32(const float *__restrict__ w,
                                      const float *__restrict__ x,
                                      float *__restrict__ out,
                                      int rows, int cols, int tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * tokens) return;
    const int t = idx / rows;
    const int r = idx - t * rows;
    const float *wrow = w + (size_t)r * (size_t)cols;
    const float *xrow = x + (size_t)t * (size_t)cols;
    float acc = 0.0f;
    for (int c = 0; c < cols; ++c) acc = fmaf(wrow[c], xrow[c], acc);
    out[(size_t)t * rows + r] = acc;
}

// ---------------------------------------------------------------------------
// Q8_K activation quantizer (f32 -> block_q8_K, 292 B / 256 elems)
//
// Bit-exact port of src/backends/cpu/x86/kernels256.c:392 quantize_q8_K.  Three
// details that are easy to get wrong and that this reproduces deliberately:
//   1. `scale` goes into the header as a raw f32 (NOT rounded to f16 as Q8_0
//      does), and `inv` is built from that same f32 scale.
//   2. Rounding is roundf() = round half away from zero.
//   3. The clamp is [-127, 127], NOT [-128, 127]: the IQ kernels negate q8
//      (x86 _mm256_sign_epi8 in the CPU kernel, a plain negate on device), and
//      -128 has no positive counterpart.  The `!(r >= -127) -> 127` line is the
//      NaN/Inf guard (NaN compares false and would otherwise become garbage).
//   4. bsums[16] are int16 sums over each 16-element group of qs, little-endian,
//      consumed by the Q2_K/Q4_K/Q5_K min terms and the IQ1 delta terms.
// One thread per block (a block is 256 elements, so per-thread work is fine).
// ---------------------------------------------------------------------------
// block_q8_1_mmq (llama.cpp ggml-cuda/mmq.cuh:27): 4 float scales + 128 int8.
// Same numbers as mmq-smem.cuh's WK_QK8_1_MMQ / sizeof(wk_block_q8_1_mmq), but
// that header is not visible from this translation unit, so the two constants
// are restated here next to their only use.
#define WK_MMQ_BLK_VALS   128
#define WK_MMQ_BLK_BYTES  144

// `out_mmq`, when non-null, receives the SAME int8 values reshaped into
// llama.cpp's `block_q8_1_mmq` layout (4 float scales + 128 int8, two blocks per
// super-block).  This exists so the dp4a prefill kernel (mmq.cu
// wk_k_mmq_dp4a_iq) can read its activations directly instead of
// re-transposing out of q8_K on every launch -- llama.cpp has no such transpose
// because quantize_mmq_q8_1 (ggml-cuda/quantize.cu:457) emits that layout
// straight from f32.  Doing it here costs one extra store per value and NO
// extra f32 load, and it is exact: q8_K has a single scale for all 256 values,
// so all four `d4` entries of both mmq blocks are that same scale.
//
// Layout, per super-block (2 * 144 = 288 B, laid out interleaved by k-block the
// same way the weight side is, so `mmq + (t*nblk + blk)*2 + half` addresses
// block `half` of super-block `blk` of token `t`):
//   [0..15]    float d4[4]  -- one scale per 32 int8  (all == q8_K's d)
//   [16..143]  128 int8     -- qs[half*128 .. half*128+128)
template<bool Gated = false>
__global__ void wk_k_quantize_q8_K(const float *__restrict__ x,
                                    unsigned char *__restrict__ out,
                                    int nblocks,
                                    unsigned char *__restrict__ out_mmq, const float *up = nullptr) {
    // ONE WARP PER 256-ELEMENT SUPER-BLOCK.  The original mapping was one
    // THREAD per super-block, which for the decode shapes (20 blocks for a
    // 5120-wide activation) launched a single 20-thread block: 1 SM active, 20
    // of 128 lanes doing work, each walking 256 floats twice.  Measured on the
    // 27B at 5120 wide: 19.2 us per launch, i.e. 1.2 GB/s for 23 KiB of
    // traffic, and decode issues this 306 times per token (WUKONG_QSTAT
    // hit=192 miss=306) -- 5.9 ms of the 26.6 ms token, the single largest
    // remaining cost after the matvecs themselves.
    //
    // The byte-for-byte result is IDENTICAL to the thread-per-block version:
    // `amax` is a max over the same 256 values (max is associative and exact in
    // f32, so the tree order does not matter), `gsum[g]` is an integer sum over
    // the same 16 values (also exact), and every lane applies the same
    // `roundf` + clamp + NaN guard to its own elements.  Only the ORDER of the
    // scalar updates changes, and none of them is order-sensitive.
    const int nwarp = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * nwarp + warp;
    if (b >= nblocks) return;
    const float *xb = x + (size_t)b * WK_QK8K;
    unsigned char *ob = out + (size_t)b * WK_BYTES_Q8_K;

    // 256 elements = 8 per lane, laid out lane-major so each of the eight
    // passes is a fully coalesced 128 B warp read.
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = xb[lane + k * 32];
        if constexpr (Gated) {
            // 与 act.cu 的 k_swiglu 保持相同舍入顺序，直接送入本 warp 的量化归约。
            const float silu = __fdiv_rn(v[k], __fadd_rn(1.0f, expf(-v[k])));
            v[k] = __fmul_rn(silu, up[(size_t)b * WK_QK8K + lane + k * 32]);
        }
        const float a = v[k] < 0.0f ? -v[k] : v[k];
        if (a > amax) amax = a;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
        if (o > amax) amax = o;
    }
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = amax > 0.0f ? 1.0f / scale : 0.0f;
    if (lane == 0) {
        const unsigned int sbits = __float_as_uint(scale);
        ob[0] = (unsigned char)(sbits & 0xFFu);
        ob[1] = (unsigned char)((sbits >> 8) & 0xFFu);
        ob[2] = (unsigned char)((sbits >> 16) & 0xFFu);
        ob[3] = (unsigned char)((sbits >> 24) & 0xFFu);
    }

    // Each lane's eight elements are 32 apart, so they fall in EIGHT DISTINCT
    // 16-element `gsum` groups (element index lane + k*32 -> group (lane+k*32)
    // /16 = 2k + (lane>>4)).  So no two of a lane's values share a group, and
    // the per-group total is the sum of just two lanes (lane and lane^16).
    int gsum_local[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float r = roundf(v[k] * inv);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        if (!(r >= -127.0f)) r = 127.0f;  // NaN/Inf guard, see note 3
        const int q = (int)r;
        ob[4 + lane + k * 32] = (unsigned char)(signed char)q;
        gsum_local[k] = q;
    }
    // `gsum` mapping: this lane's k-th value is element `lane + k*32`, so it
    // belongs to group `(lane + k*32) / 16 = 2k + (lane >> 4)`.  A group is
    // therefore SIXTEEN contributions wide -- group `2k` is the k-th value of
    // lanes 0..15 and group `2k+1` the k-th value of lanes 16..31 -- so each
    // bsum needs a 16-lane reduction, not one lane's value.
    //
    // Reduce inside the 16-lane half with `shfl_down 8/4/2/1`: after it every
    // lane holds the full half-sum, and the half's lowest lane writes it.  (Two
    // earlier versions got this wrong -- one added a `shfl_xor 16` partner term
    // that double-counted, one used the raw per-lane value; both left the qs and
    // the scale byte-exact and only the bsum region wrong, 528/5840 bytes.)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int sum = gsum_local[k];
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 8);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
        if ((lane & 15) == 0) {
            const int g = 2 * k + (lane >> 4);
            const short sv = (short)sum;
            ob[260 + g * 2 + 0] = (unsigned char)((unsigned short)sv & 0xFFu);
            ob[260 + g * 2 + 1] = (unsigned char)(((unsigned short)sv >> 8) & 0xFFu);
        }
    }
    // Every lane's qs bytes are written; the scale (lane 0) and the sixteen
    // bsums are now complete, so the block is ready for any consumer.
    // The barrier is REQUIRED before the mmq copy below: that copy re-reads the
    // qs bytes from `ob`, and without it a lane can read a neighbour's slot
    // before the neighbour stored it (measured: q4_k / q2_k / q5_k -- the three
    // types that use the mmq reshape -- mismatched on every row while every
    // non-mmq type stayed exact).
    __syncwarp();

    if (out_mmq != nullptr) {
        // Two mmq blocks per super-block, each 4 float scales + 128 int8.
        // Copied straight from the packed qs bytes the warp just produced, so
        // the mmq tile sees exactly the tail the q8_K dot sees.
        unsigned char *mb = out_mmq + (size_t)b * (2 * WK_MMQ_BLK_BYTES);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned char *mh = mb + half * WK_MMQ_BLK_BYTES;
            if (lane == 0) {
                float *d4 = (float *)mh;
#pragma unroll
                for (int q = 0; q < 4; ++q) d4[q] = scale;
            }
            // 128 bytes = 4 per lane.
            signed char *dst = (signed char *)(mh + 16);
            const signed char *srcq = (const signed char *)(ob + 4 + half * WK_MMQ_BLK_VALS);
#pragma unroll
            for (int k = 0; k < 4; ++k) dst[lane + k * 32] = srcq[lane + k * 32];
        }
    }
}

// ---------------------------------------------------------------------------
// launchers
//
// Grid sizing lives here because Zig cannot express `<<< >>>`.  Errors are
// returned as the numeric cudaError_t (0 == cudaSuccess) so the Zig side can
// surface cudaGetErrorString().
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// `$WUKONG_CUDA_MMQ=0|1`: which kernel serves a prefill (tokens > 1) matvec.
//
//   1 (default)  the tile kernel in mmq.cu -- K-dimension reuse (a weight block
//                is dotted into every token of the chunk) plus coalesced loads
//                (a warp reads 32 consecutive blocks of ONE row), which is
//                what the thread-per-row kernel below cannot do, and what the
//                warp-per-row kernel can only do per token, serially.
//   0            the thread-per-row kernel, kept as the A/B reference (and as
//                the fallback, see below).
//
// Any other value (including unset) keeps the default.  Read once and cached:
// this is per launch and `getenv` per launch is the kind of syscall this
// backend exists to avoid.  A launch failure is NOT fatal and is NOT silent
// either: the message names the kernel and the tile, and the old kernel runs.
static bool wk_mmq_enabled() {
    static int cached = -1;
    if (cached < 0) {
        // Default ON.  This switch now gates the whole mmq.cu tensor-core
        // prefill path, and `wk_launch_mul_mat_vec_tile` decides per TYPE
        // whether the tensor-core kernel serves it: it returns 0 (handled) for
        // the 32-element family, the K family and IQ3_XXS, and -1 ("use the
        // fallback") for everything still without an mma kernel -- so enabling
        // this cannot route a type to the old dp4a tile kernel, which was the
        // reason the default used to be OFF (dp4a tile 19.3 tok/s vs 36.2
        // thread-per-row on 27B IQ3_XXS).  `=0` stays the A/B reference: it
        // forces the thread-per-row kernel for every type.
        cached = 1;
        const char *raw = getenv("WUKONG_CUDA_MMQ");
        if (raw != NULL) {
            const char *v = raw;
            while (*v == ' ' || *v == '\t') ++v;
            const bool tail_ok = (v[1] == '\0' || v[1] == ' ' || v[1] == '\t' ||
                                  v[1] == '\r' || v[1] == '\n');
            if (v[0] == '0' && tail_ok) {
                cached = 0;
            } else if (v[0] == '1' && tail_ok) {
                cached = 1;
            } else {
                // Not 0/1: keep the default and say so, exactly like
                // $WUKONG_CUDA_ROPE does for a bad value in backend_cuda.zig.
                fprintf(stderr, "cuda kernels: WUKONG_CUDA_MMQ='%s' is neither '0' nor '1'; using 1\n", v);
            }
        }
        if (cached == 0) fprintf(stderr, "cuda kernels: prefill matvec = thread-per-row ($WUKONG_CUDA_MMQ=1 for the tile kernel)\n");
        else fprintf(stderr, "cuda kernels: prefill matvec = mmq tile ($WUKONG_CUDA_MMQ)\n");
    }
    return cached == 1;
}

// Defined in mmq.cu.  Return value contract (different from cudaError_t, which
// is >= 0): cudaSuccess (0) == handled, every output element written; -1 ==
// "not my shape, use the fallback"; anything else == a real launch failure.
// Declared weak so a build without mmq.cu still links; nvcc rejects the GNU
// attribute on a bare declaration, so it goes through a pointer.
extern "C" int wk_launch_mul_mat_vec_tile(const void *d_w, const void *d_xq,
                                           float *d_out, int rows, int cols,
                                           int tokens, int ttype, void *stream)
#ifndef _WIN32
    __attribute__((weak))
#endif
    ;

// ---------------------------------------------------------------------------
// Warp-per-row block shape: ONE decision, picked once, from the GPU.
//
// The decode (tokens == 1) coop kernel is launched with WARPS warps per block
// (one row per warp, block size WARPS*WK_WARP threads).  The shared array
// `part` inside the kernel is exactly WARPS deep, so the launcher's block
// size and the kernel's `part` dimension are the SAME number -- this function
// is the single place that fixes it.
//
// The shape is a hardware fact, probed once via caps.cu (the CUDA-side mirror
// of src/backends/cpu/x86/cpu_caps.c):
//   * sm_89:  4 warps (128 threads).  The measured-best shape on this box
//     (4090D): decode 128-thread -> 124 tok/s vs 256-thread -> 77 tok/s.
//   * any other compute capability: the occupancy formula -- the warp count
//     that maximises RESIDENT warps per SM, queried from the compiled kernel
//     via cudaOccupancyMaxActiveBlocksPerMultiprocessor.  The decode matvec is
//     bandwidth-bound, so resident-warps-per-SM is the right proxy; the
//     occupancy API accounts for register / shared / thread limits the way
//     the hardware actually does.
//
// $WUKONG_CUDA_COOP_WARPS=<1..8> overrides the shape (A/B only, like
// $WUKONG_CUDA_MMQ).  An empty or out-of-range value is ignored with a note.
// A failed probe (no usable device) keeps the sm_89-measured 4, which is the
// value every prior build used, so an unprobed device never regresses.
// ---------------------------------------------------------------------------
// Occupancy formula for a non-sm_89 device: the warp count that maximises
// RESIDENT warps per SM.  A kernel function pointer may not be stored in an
// object-pointer variable (C++ [conv.ptr] defines the pointer-to-function ->
// pointer-to-void conversion only at a function call), so each instantiation
// is passed as a first-class function pointer (the `auto` parameter) and the
// `void*` conversion happens right at the occupancy call.
static int wk_coop_occ_best_warps(int nblk) {
    int best_warps = 0;
    int best_resident = -1;
    auto occ = [&](auto kern, int warps) {
        int active = 0;
        // The kernel's `part` is dynamic shared sized WARPS * nblk floats, so
        // each candidate's per-block shared depends on that candidate's warp
        // count: pass it so the resident-block count is what the hardware
        // actually gives (passing 0 would over-estimate residency once nblk is
        // large enough that shared, not threads, becomes the limit).
        const size_t shmem = (size_t)warps * (size_t)nblk * sizeof(float);
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active, (const void *)kern, warps * WK_WARP, shmem) == cudaSuccess
            && active * warps > best_resident) {
            best_resident = active * warps;
            best_warps = warps;
        }
    };
    occ(wk_k_mul_mat_vec_q_coop_t<1>, 1);
    occ(wk_k_mul_mat_vec_q_coop_t<2>, 2);
    occ(wk_k_mul_mat_vec_q_coop_t<3>, 3);
    occ(wk_k_mul_mat_vec_q_coop_t<4>, 4);
    occ(wk_k_mul_mat_vec_q_coop_t<5>, 5);
    occ(wk_k_mul_mat_vec_q_coop_t<6>, 6);
    occ(wk_k_mul_mat_vec_q_coop_t<7>, 7);
    occ(wk_k_mul_mat_vec_q_coop_t<8>, 8);
    return best_warps;
}

/// `$WUKONG_CUDA_MEMONLY`: load-only decode matvec (see the memonly branch in
/// wk_k_mul_mat_vec_q_coop_t).  Diagnostic only -- it produces garbage output,
/// so it exists to answer "how much of the decode matvec time is the IQ dot
/// product" and must never be used for a real run.
static int wk_memonly() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char *raw = getenv("WUKONG_CUDA_MEMONLY");
    cached = (raw != NULL && *raw && strcmp(raw, "0") != 0) ? 1 : 0;
    if (cached) fprintf(stderr, "cuda kernels: decode matvec = LOAD ONLY (no IQ math); output is garbage\n");
    return cached;
}

/// `$WUKONG_CUDA_RPB`: rows per warp in the decode matvec (see wk_k_mul_mat_vec_q_coop_t).
/// 1 = the original one-row-per-warp mapping.
///
/// MEASURED, AND IT DOES NOT WORK: on 27B IQ3_XXS (RTX 4090 D, 4 warps, decode
/// tok/s) rpb = 1/2/4/8/16 gives 17.82 / 17.35 / 16.84 / 15.04 / 12.62 --
/// strictly WORSE as rpb grows.  The reasoning that motivated it (nblk = 20 < 32,
/// so a warp's lanes each do one block per row, giving rpb independent
/// wk_dot_1blk chains) is correct about ILP and wrong about everything else:
/// with rpb = 1 the 1280 blocks already fill all 114 SMs, so there is no
/// parallelism left to add, and the only thing rpb changes is the shared-memory
/// footprint (warps * rpb * nblk floats = 20 KiB at rpb = 16), which lowers
/// occupancy.  Rows-per-warp is NOT the lever; the chain length inside
/// wk_dot_1blk (256 elements per lane) is.  Keep the knob as an A/B tool, do
/// not tune it.
static int wk_rpb() {
    static int cached = -1;
    if (cached >= 0) return cached;
    int v = 1;
    const char *raw = getenv("WUKONG_CUDA_RPB");
    if (raw != NULL && *raw) {
        int t = atoi(raw);
        if (t >= 1 && t <= 32) v = t;
        else fprintf(stderr, "cuda kernels: WUKONG_CUDA_RPB='%s' is not in 1..32; using 1\n", raw);
    }
    cached = v;
    fprintf(stderr, "cuda kernels: decode matvec rows-per-warp = %d ($WUKONG_CUDA_RPB overrides)\n", cached);
    return cached;
}

static int wk_coop_warps(int nblk) {
    static int cached = -1;
    if (cached >= 0) return cached;
    int warps = 0;
    const char *raw = getenv("WUKONG_CUDA_COOP_WARPS");
    if (raw != NULL && *raw) {
        int v = atoi(raw);
        if (v >= 1 && v <= 8) {
            warps = v;
        } else {
            fprintf(stderr,
                    "cuda kernels: WUKONG_CUDA_COOP_WARPS='%s' is not in 1..8; ignoring\n",
                    raw);
        }
    }
    if (warps == 0) {
        const int cc = wk_gpu_cc();
        if (cc == 809) {
            // sm_89: 2 warps (64 threads), NOT the 4 the older 124-vs-77 tok/s
            // header measurement picked.  That measurement predates the
            // K-split decode path; once the row is split across lanes the
            // shared-memory footprint per block is what limits occupancy, and
            // 64 threads doubles the resident block count.  Re-measured on the
            // 27B IQ3_XXS at -n 300 and -n 400 with the long prompt, twice each:
            //   warps=1  32.18 / 32.03   (long: 31.89)
            //   warps=2  32.42 / 32.28   (long: 32.30)   <- best
            //   warps=3  28.90 / 28.92   (3 warps leaves a partial warp's
            //                             worth of lanes idle in the 4-warp
            //                             scheduler slots: never pick it)
            //   warps=4  31.76 / 31.55   (long: 31.59)
            // +0.7 tok/s over 4.  The {1,2,4,8} switch below also means 3 could
            // only ever be reached by the occupancy probe, never by this table.
            warps = 2;
        } else if (cc > 0) {
            // The probe can return 3, which the launch switch rounds up to the
            // 8-warp kernel (see `default:` in WK_SPLIT_SW) -- a shape the
            // sm_89 sweep above measured 10% slower.  Snap it down instead.
            const int best = wk_coop_occ_best_warps(nblk);
            warps = (best >= 1 && best <= 8) ? best : 2;
            if (warps == 3) warps = 2;
        } else {
            // No usable device (probe failed): keep the sm_89-measured value.
            warps = 2;
        }
    }
    cached = warps;
    fprintf(stderr,
            "cuda kernels: decode matvec block = %d warps/block (%d threads); "
            "device cc=%d \"%s\" %d SMs ($WUKONG_CUDA_COOP_WARPS overrides)\n",
            cached, cached * WK_WARP, wk_gpu_cc(), wk_gpu_name(), wk_gpu_sm_count());
    return cached;
}

// How many lanes cooperate on one 256-element weight block in the decode
// kernel.  0 (or 1) means "use the whole-block coop kernel".
// `$WUKONG_CUDA_SPLIT` overrides; accepted values 0/1/2/4/8/16/32.  A value the
// type cannot support (`wk_split_units(ttype) % split != 0`) is clamped down to
// the largest supported divisor at the call site, so the env var can never make
// the kernel read a slice that does not exist.

/// 诊断开关 `$WUKONG_CUDA_NOSPLIT=<WK_TT_* 数值>`：让该类型的 decode matvec
/// 不走 K-split 形态（退回 1-block-per-warp 的 coop 形态）。
///
/// 用途只有一个：量出"某类型在 decode 流量里的份额及其 split 带来的收益"。
/// host-only，设备侧绝不读环境变量 —— 那样会静默污染结果，是本仓库踩过的坑。
static int wk_split_disabled_for(int ttype) {
    static int cached = -2;   // -2 = 未初始化, -1 = 关闭
    if (cached == -2) {
        const char *raw = getenv("WUKONG_CUDA_NOSPLIT");
        cached = (raw != NULL && *raw) ? atoi(raw) : -1;
    }
    return cached >= 0 && cached == ttype;
}

static int wk_split_for(int ttype) {
    static int cached_global = -1;
    if (cached_global < 0) {
        int v = 8;   // measured-best on sm_89 for IQ3_XXS (see the kernel header)
        const char *raw = getenv("WUKONG_CUDA_SPLIT");
        if (raw != NULL && *raw) {
            int t = atoi(raw);
            if (t == 0 || t == 1 || t == 2 || t == 4 || t == 8 || t == 16 || t == 32) v = t;
            else fprintf(stderr, "cuda kernels: WUKONG_CUDA_SPLIT='%s' is not one of 0/1/2/4/8/16/32; using 8\n", raw);
        }
        cached_global = v;
        fprintf(stderr, "cuda kernels: decode K-split lanes/block = %d ($WUKONG_CUDA_SPLIT overrides)\n", cached_global);
    }
    // 诊断：`$WUKONG_CUDA_SPLIT_TT="<ttype>:<split>,<ttype>:<split>"` 按类型覆盖。
    // 只用于找每型最优；host-only。
    static int parsed = -1;
    static int over_t[32];
    static int over_v[32];
    static int over_n = 0;
    if (parsed < 0) {
        parsed = 0;
        const char *raw = getenv("WUKONG_CUDA_SPLIT_TT");
        if (raw != NULL && *raw && over_n < 32) {
            const char *p = raw;
            while (*p && over_n < 32) {
                int tt = atoi(p);
                const char *c = strchr(p, ':');
                if (c == NULL) break;
                int sp = atoi(c + 1);
                over_t[over_n] = tt;
                over_v[over_n] = sp;
                over_n++;
                const char *n = strchr(c + 1, ',');
                if (n == NULL) break;
                p = n + 1;
            }
        }
    }
    for (int i = 0; i < over_n; ++i) {
        if (over_t[i] == ttype) return over_v[i];
    }
    return cached_global;
}

[[maybe_unused]] static int wk_split() {
    static int cached = -1;
    if (cached >= 0) return cached;
    int v = 8;   // measured-best on sm_89 for IQ3_XXS (see the kernel header)
    const char *raw = getenv("WUKONG_CUDA_SPLIT");
    if (raw != NULL && *raw) {
        int t = atoi(raw);
        if (t == 0 || t == 1 || t == 2 || t == 4 || t == 8 || t == 16 || t == 32) v = t;
        else fprintf(stderr, "cuda kernels: WUKONG_CUDA_SPLIT='%s' is not one of 0/1/2/4/8/16/32; using 8\n", raw);
    }
    cached = v;
    fprintf(stderr, "cuda kernels: decode K-split lanes/block = %d ($WUKONG_CUDA_SPLIT overrides)\n", cached);
    return cached;
}

extern "C" int wk_launch_small_matvec(const unsigned char *, const unsigned char *, float *,
                                      int, int, int, int, cudaStream_t);

// 后端按同一个分派条件选择激活布局：只有真正走 MMQ tile 才能传入重排缓冲。
extern "C" int wk_uses_mmq_tile(int type, int tokens) {
    return tokens > wk_coop_max_tokens(type) && wk_mmq_enabled() && wk_launch_mul_mat_vec_tile != nullptr;
}

extern "C" int wk_launch_mul_mat_vec(const void *d_w_v, const void *d_xq_v,
                                      float *d_out, int rows, int cols,
                                      int tokens, int ttype, void *stream_v) {
    const unsigned char *d_w = (const unsigned char *)d_w_v;
    const unsigned char *d_xq = (const unsigned char *)d_xq_v;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (rows <= 0 || cols <= 0 || tokens <= 0) return (int)cudaSuccess;
    // Host-side validation: a wrong ttype or a cols that is not a multiple of
    // the type's block size would silently read out of bounds in the kernel.
    const WKQuantInfo info = wk_quant_info(ttype);
    if (info.block_elems == 0) return (int)cudaErrorInvalidValue;
    if (cols % info.block_elems != 0) return (int)cudaErrorInvalidValue;

    // SMALL BATCHES SKIP THE TILE.  The tile kernel stages a 16-row slab and runs
    // tensor-core mma over it, so it pays a fixed cost (staging + barriers + SM
    // drain) that only amortises once the batch fills the slab; the warp-per-row
    // kernel has no such cost but re-reads the weights `tokens` times.  Where the
    // two cross is a measurement and it is NOT the same for every type — see
    // `wk_coop_max_tokens(ttype)`, which carries the numbers.  Sizes at or below
    // that per-type crossover go to the cooperative warp-per-row kernels below.
    if (wk_uses_mmq_tile(ttype, tokens)) {
        const int rc = wk_launch_mul_mat_vec_tile(d_w, d_xq, d_out, rows, cols,
                                                   tokens, ttype, stream_v);
        if (rc == (int)cudaSuccess) return rc;   // the tile kernel owns the output
        if (rc != -1 && wk_mmq_dp4a_wants(ttype, tokens)) return rc; // 重排布局不能交给普通 kernel。
        if (rc != -1) {
            // A real launch failure: nothing was written, so report it and run
            // the old kernel below, which is correct for every shape.
            fprintf(stderr,
                    "cuda kernels: mmq tile launch failed (%d: %s) for rows=%d cols=%d "
                    "tokens=%d ttype=%d; falling back to the thread-per-row kernel\n",
                    rc, cudaGetErrorString((cudaError_t)rc), rows, cols, tokens, ttype);
            (void)cudaGetLastError();   // clear so the fallback's check is clean
        }
        // rc == -1: shape the tile was not sized for -> silent, intended fallback.
    }
    const int total = rows * tokens;
    const int nblk = cols / info.block_elems;
    // The warp-per-row mapping wins at small batches: below the per-type
    // crossover the tile cannot be filled, and the per-token `__syncwarp()` plus
    // lane-0 fold is cheaper than the fixed staging cost it saves.  Beyond the
    // crossover the tile reuses each weight read across `tokens` and wins instead
    // (measured: 27B IQ3_XXS prefill 11.3 -> 10.1 t/s when it was forced to stay
    // on this kernel at k=525).
    if (tokens <= wk_coop_max_tokens(ttype)) {
        // Q6_K 单 token 解码走专用 4-lane/块 warp kernel：旧 coop 路径每行只用
        // nblk 个 lane（cols=2048 时仅 8/32），且每 lane 在本地展开 256 字节。
        if (ttype == WK_TT_Q6_K && tokens == 1) {
            const int nblk_k = cols / 256;
            const size_t act_pad_k = ((size_t)nblk_k * 292 + 15) & ~(size_t)15;
            const size_t row_pad_k = ((size_t)nblk_k * 210 + 15) & ~(size_t)15;
            const size_t shmem_k = act_pad_k + 8 * row_pad_k;
            if (cols % 2048 == 0 && shmem_k <= 48u * 1024u) {
                wk_k_q6k_matvec_smem<8><<<(rows + 7) / 8, 256, shmem_k, stream>>>(d_w, d_xq, d_out, rows, cols);
            } else {
                wk_k_q6k_matvec_warp<<<(rows + 3) / 4, 128, 0, stream>>>(d_w, d_xq, d_out, rows, cols);
            }
            return (int)cudaGetLastError();
        }
        // 保留显式内核调优开关；新布局仅在实测的 Ada 架构上默认启用。
        static const bool use_small = !getenv("WUKONG_CUDA_NOSPLIT") && !getenv("WUKONG_CUDA_SPLIT_TT") &&
            !getenv("WUKONG_CUDA_SPLIT") && !getenv("WUKONG_CUDA_COOP_WARPS") &&
            !getenv("WUKONG_CUDA_RPB") && !getenv("WUKONG_CUDA_MEMONLY") && !getenv("WUKONG_SPLITDBG");
        if (tokens <= 4 && use_small && wk_gpu_cc() == 809) {
            const int rc = wk_launch_small_matvec(d_w, d_xq, d_out, rows, cols, tokens, ttype, stream);
            if (rc != -1) return rc;
        }
        // K-split kernel first: it needs a type with a `_part` body and a block
        // whose sub-block count divides `SPLIT` evenly.  `wk_split()` returns
        // the wanted lane count; clamp to the largest divisor of the type's unit
        // count so an unsupported value degrades to a valid shape instead of
        // reading a slice that does not exist.
        {
            const int units = wk_split_disabled_for(ttype) ? 0 : wk_split_units(ttype);
            int split = wk_split_for(ttype);
            if (units > 0 && split > 1) {
                // Clamp to the largest divisor of the unit count, capped at the
                // unit count itself: `split > units` would give every lane an
                // EMPTY sub-block range and the dot would contribute nothing
                // (measured: IQ3_XXS at SPLIT=16 "ran" fine and fast on a
                // zero-valued dot product).
                while (split > 1 && (units % split) != 0) split >>= 1;
                if (split > units) split = units;
                // A type whose `_part` body needs a MINIMUM slice width (IQ3_S
                // can only start on a pair boundary, so `per` must be even and
                // at least 2) would otherwise be handed a one-unit slice that
                // its body rejects -- and a rejected slice returns 0.0f, i.e.
                // the block silently contributes nothing while the run stays
                // fast and the output looks plausible.  Clamp instead of
                // trusting the body's own guard, so `split` can never describe
                // a shape the body cannot compute.
                const int min_per = wk_split_min_per(ttype);
                while (split > 1 && (units / split) < min_per) split >>= 1;
            } else {
                split = 0;
            }
            if (split >= 2 && wk_memonly() == 0) {
                const int warps_s = wk_coop_warps(nblk);
                const size_t shmem_s = (size_t)tokens * (size_t)nblk * sizeof(float);
                if (shmem_s > 48u * 1024u) {
                    static size_t max_set_s = 0;
                    if (shmem_s > max_set_s) {
                        auto opt = [&](auto kern) {
                            cudaError_t e = cudaFuncSetAttribute((const void *)kern,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem_s);
                            if (e != cudaSuccess) {
                                // Silently ignoring this used to leave the launch
                                // asking for more dynamic shmem than the variant
                                // was ever granted, i.e. an immediate crash on the
                                // first block.  Fail the launch instead, so the
                                // caller reports the kernel as unsupported.
                                fprintf(stderr, "[cuda] dynshmem %zu B rejected: %s\n",
                                        shmem_s, cudaGetErrorString(e));
                                cudaGetLastError();
                            }
                        };
                        // Every (W, S, TOK) the launcher can select: the
                        // attribute is per template instance, so a missed one
                        // means the launch asking for more dynamic shared than
                        // that instance was granted (immediate crash).
                        #define WK_SPLIT_ATTR(W, S) \
                            opt(wk_k_mul_mat_vec_q_split_t<W, S, 1>); \
                            opt(wk_k_mul_mat_vec_q_split_t<W, S, 2>); \
                            opt(wk_k_mul_mat_vec_q_split_t<W, S, 3>); \
                            opt(wk_k_mul_mat_vec_q_split_t<W, S, 4>); \
                            opt(wk_k_mul_mat_vec_q_split_t<W, S, 5>); \
                            opt(wk_k_mul_mat_vec_q_split_t<W, S, 6>); \
                            opt(wk_k_mul_mat_vec_q_split_t<W, S, 7>); \
                            opt(wk_k_mul_mat_vec_q_split_t<W, S, 8>);
                        WK_SPLIT_ATTR(1, 2)
                        WK_SPLIT_ATTR(1, 4)
                        WK_SPLIT_ATTR(1, 8)
                        WK_SPLIT_ATTR(2, 2)
                        WK_SPLIT_ATTR(2, 4)
                        WK_SPLIT_ATTR(2, 8)
                        WK_SPLIT_ATTR(4, 2)
                        WK_SPLIT_ATTR(4, 4)
                        WK_SPLIT_ATTR(4, 8)
                        WK_SPLIT_ATTR(8, 2)
                        WK_SPLIT_ATTR(8, 4)
                        WK_SPLIT_ATTR(8, 8)
                        #undef WK_SPLIT_ATTR
                        max_set_s = shmem_s;
                    }
                }
                // One block per ROW now: the WARPS warps inside it split that
                // row's K dimension between them (see the kernel header), so
                // the shared buffer is one `nblk`-float row, not WARPS of them.
                const int blocks_s = rows;
                // Kernel hands out (W, S) x TOK instantiations: TOK is the
                // compile-time token count.  A runtime `tokens` would put
                // `acc[TOK]` in local memory (measured: `STACK:80`) and every
                // token's accumulate became a local load/store, which cancelled
                // the weight reuse entirely.  `tokens > WK_SPLIT_MAX_TOKENS`
                // cannot reach here: the caller only enters the split path when
                // `tokens <= wk_coop_max_tokens(ttype)`, whose largest value
                // is 6.
                #define WK_SPLIT_LAUNCH(W, S, T) \
                    wk_k_mul_mat_vec_q_split_t<W, S, T><<<blocks_s, W * WK_WARP, shmem_s, stream>>>( \
                        d_w, d_xq, d_out, rows, cols, ttype)
                #define WK_SPLIT_W(W, S) \
                    switch (tokens) { \
                    case 1:  WK_SPLIT_LAUNCH(W, S, 1); break; \
                    case 2:  WK_SPLIT_LAUNCH(W, S, 2); break; \
                    case 3:  WK_SPLIT_LAUNCH(W, S, 3); break; \
                    case 4:  WK_SPLIT_LAUNCH(W, S, 4); break; \
                    case 5:  WK_SPLIT_LAUNCH(W, S, 5); break; \
                    case 6:  WK_SPLIT_LAUNCH(W, S, 6); break; \
                    case 7:  WK_SPLIT_LAUNCH(W, S, 7); break; \
                    case 8:  WK_SPLIT_LAUNCH(W, S, 8); break; \
                    default: return (int)cudaErrorInvalidValue; /* > 8 never reaches here */ \
                    }
                #define WK_SPLIT_SW(S) \
                    switch (warps_s) { \
                    case 1:  WK_SPLIT_W(1, S); break; \
                    case 2:  WK_SPLIT_W(2, S); break; \
                    case 4:  WK_SPLIT_W(4, S); break; \
                    default: WK_SPLIT_W(8, S); break; \
                    }
                if (getenv("WUKONG_SPLITDBG")) {
                    fprintf(stderr, "[split] ttype=%d rows=%d cols=%d nblk=%d split=%d warps=%d shmem=%zu\n",
                            ttype, rows, cols, nblk, split, warps_s, shmem_s);
                }
                switch (split) {
                case 2:  WK_SPLIT_SW(2); break;
                case 4:  WK_SPLIT_SW(4); break;
                default: WK_SPLIT_SW(8); break;
                }
                #undef WK_SPLIT_SW
                #undef WK_SPLIT_LAUNCH
                return (int)cudaGetLastError();
            }
        }
        // One warp per row: coalesced because the warp's lanes read consecutive
        // blocks of a single row.  See wk_k_mul_mat_vec_q_coop for why this is
        // numerically identical to the thread-per-row mapping (bit-identical:
        // part[warp][b] holds block b's term, lane 0 folds b = 0..nblk-1 with
        // __fadd_rn -- the exact order wk_dot_row uses).
        // nblk is unbounded: `part` is dynamic shared, sized WARPS * nblk floats
        // and passed as the third <<<>>> argument (was a static part[WARPS]
        // [WK_COOP_MAXNBLK] with nblk<=256; the bound is gone).
        const int warps = wk_coop_warps(nblk);
        const int memonly = wk_memonly();
        const int rpb = wk_rpb();
        const int rows_per_block = warps * rpb;
        const int blocks = (rows + rows_per_block - 1) / rows_per_block;
        // Spread the TOKEN dimension over grid.y when `blocks` alone cannot fill
        // the device.  Without this a short matrix runs one block per
        // rows_per_block rows: the 27B model's three 48-row q8_0 projections
        // opened 12 of 114 SMs.  Each block still owns whole rows and one
        // contiguous token range and the reduction order inside a block is
        // untouched, so this cannot change a single result (MVCHECK confirms).
        int tok_per_block = tokens;
        int tok_blocks = 1;
        {
            const int sm_count = wk_gpu_sm_count();
            if (blocks < sm_count && tokens > 1) {
                const int want = (sm_count + blocks - 1) / blocks;
                if (want > 1) {
                    tok_blocks = want < tokens ? want : tokens;
                    tok_per_block = (tokens + tok_blocks - 1) / tok_blocks;
                    tok_blocks = (tokens + tok_per_block - 1) / tok_per_block;
                }
            }
        }
        const size_t shmem = (size_t)warps * (size_t)rpb * (size_t)nblk * sizeof(float);
        if (shmem > 48u * 1024u) {
            // Above the default dynamic-shared ceiling (48 KiB/block).  Raise it
            // (sticky attribute, set on every instantiation; the launch below
            // uses the matching one) -- without this the launch fails and
            // decode silently degrades to thread-per-row for wide rows.
            // NOTE: the attribute can only ever GROW (a smaller set returns
            // cudaErrorInvalidValue), so track the high water mark and skip
            // the call when nothing grew.
            static size_t max_set = 0;
            if (shmem > max_set) {
                auto opt = [&](auto kern) {
                    cudaFuncSetAttribute(
                        (const void *)kern,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
                };
                opt(wk_k_mul_mat_vec_q_coop_t<1>);
                opt(wk_k_mul_mat_vec_q_coop_t<2>);
                opt(wk_k_mul_mat_vec_q_coop_t<3>);
                opt(wk_k_mul_mat_vec_q_coop_t<4>);
                opt(wk_k_mul_mat_vec_q_coop_t<5>);
                opt(wk_k_mul_mat_vec_q_coop_t<6>);
                opt(wk_k_mul_mat_vec_q_coop_t<7>);
                opt(wk_k_mul_mat_vec_q_coop_t<8>);
                max_set = shmem;
            }
        }
        switch (warps) {
        case 1:  wk_k_mul_mat_vec_q_coop_t<1><<<dim3(blocks, tok_blocks), 1 * WK_WARP, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype, memonly, rpb); break;
        case 2:  wk_k_mul_mat_vec_q_coop_t<2><<<dim3(blocks, tok_blocks), 2 * WK_WARP, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype, memonly, rpb); break;
        case 3:  wk_k_mul_mat_vec_q_coop_t<3><<<dim3(blocks, tok_blocks), 3 * WK_WARP, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype, memonly, rpb); break;
        case 4:  wk_k_mul_mat_vec_q_coop_t<4><<<dim3(blocks, tok_blocks), 4 * WK_WARP, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype, memonly, rpb); break;
        case 5:  wk_k_mul_mat_vec_q_coop_t<5><<<dim3(blocks, tok_blocks), 5 * WK_WARP, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype, memonly, rpb); break;
        case 6:  wk_k_mul_mat_vec_q_coop_t<6><<<dim3(blocks, tok_blocks), 6 * WK_WARP, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype, memonly, rpb); break;
        case 7:  wk_k_mul_mat_vec_q_coop_t<7><<<dim3(blocks, tok_blocks), 7 * WK_WARP, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype, memonly, rpb); break;
        default: wk_k_mul_mat_vec_q_coop_t<8><<<dim3(blocks, tok_blocks), 8 * WK_WARP, shmem, stream>>>(d_w, d_xq, d_out, rows, cols, tokens, ttype, memonly, rpb); break;
        }
        return (int)cudaGetLastError();
    }
    const int threads = 128;
    const int blocks = (total + threads - 1) / threads;
    wk_k_mul_mat_vec_q<<<blocks, threads, 0, stream>>>(d_w, d_xq, d_out, rows, cols,
                                                        tokens, ttype);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_mul_mat_vec_q8_0(const void *d_w, const void *d_xq,
                                           float *d_out, int rows, int cols,
                                           int tokens, void *stream) {
    // Backwards-compatible entry point: identical to
    // wk_launch_mul_mat_vec(..., WK_TT_Q8_0, ...).
    return wk_launch_mul_mat_vec(d_w, d_xq, d_out, rows, cols, tokens,
                                  WK_TT_Q8_0, stream);
}

extern "C" int wk_launch_mul_mat_vec_f32(const float *d_w, const float *d_x,
                                          float *d_out, int rows, int cols,
                                          int tokens, void *stream_v) {
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (rows <= 0 || cols <= 0 || tokens <= 0) return (int)cudaSuccess;
    const int threads = 256;
    const int total = rows * tokens;
    const int blocks = (total + threads - 1) / threads;
    // Scalar order on purpose: the warp-per-row fold (~1 ulp different) changed
    // the BF16 token stream on the 0.8B probe for only +12% throughput, which is
    // not a trade worth making while the quantized path is the hot one.
    wk_k_mul_mat_vec_f32<<<blocks, threads, 0, stream>>>(d_w, d_x, d_out, rows, cols,
                                                          tokens);
    return (int)cudaGetLastError();
}

// f16/bf16 weights x f32 activation.  `d_w` is `rows*cols` u16 (2 B/elem),
// `d_x` is `tokens*cols` f32.  Same thread mapping as the f32 kernel, so the
// result is bit-identical to the f32-materialization path (see the w16 header
// above).  `ttype` picks bf16 (bits << 16) vs f16 (__half2float).
extern "C" int wk_launch_mul_mat_vec_w16(const void *d_w, const float *d_x,
                                          float *d_out, int rows, int cols,
                                          int tokens, int ttype, void *stream_v) {
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (rows <= 0 || cols <= 0 || tokens <= 0) return (int)cudaSuccess;
    if (ttype != WK_TT_F16 && ttype != WK_TT_BF16) return (int)cudaErrorInvalidValue;
    // Decode（及小批量 <= 8）：warp-per-row 协作核，合并读取；需要 4 元素对齐
    // （uint2 权重 / float4 激活），模型所有投影宽度都是 4 的倍数。
    if (tokens <= 8 && cols >= 64 && (cols & 3) == 0) {
        constexpr int kWarps = 4;
        const int blocks = (rows + kWarps - 1) / kWarps;
        wk_k_mul_mat_vec_w16_coop<kWarps><<<blocks, kWarps * 32, 0, stream>>>(
            (const unsigned char *)d_w, d_x, d_out, rows, cols, tokens, ttype);
        return (int)cudaGetLastError();
    }
    const int threads = 256;
    const int total = rows * tokens;
    const int blocks = (total + threads - 1) / threads;
    wk_k_mul_mat_vec_w16<<<blocks, threads, 0, stream>>>(
        (const unsigned char *)d_w, d_x, d_out, rows, cols, tokens, ttype);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_quantize_q8_K(const float *d_x, void *d_out_v,
                                        int nblocks, void *stream_v) {
    unsigned char *d_out = (unsigned char *)d_out_v;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (nblocks <= 0) return (int)cudaSuccess;
    // 4 warps per block, one super-block per warp: a 20-block decode quantize
    // then fills 5 blocks instead of one 20-thread block.
    const int threads = 128;
    const int warps_per_block = threads / 32;
    const int blocks = (nblocks + warps_per_block - 1) / warps_per_block;
    wk_k_quantize_q8_K<><<<blocks, threads, 0, stream>>>(d_x, d_out, nblocks, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int wk_quantize_swiglu_q8k(const float *gate, const float *up, void *q, int blocks, void *stream) {
    wk_k_quantize_q8_K<true><<<(blocks + 3) / 4, 128, 0, (cudaStream_t)stream>>>(
        gate, (unsigned char *)q, blocks, nullptr, up);
    return cudaGetLastError();
}

// Same as above but also emits the block_q8_1_mmq reshape (see the kernel's
// comment).  Callers that want the mmq copy use this; `d_mmq` must hold
// nblocks * 2 * WK_BYTES_Q8_1_MMQ = nblocks * 288 bytes.
extern "C" int wk_launch_quantize_q8_K_mmq(const float *d_x, void *d_out_v,
                                           void *d_mmq, int nblocks, void *stream_v) {
    unsigned char *d_out = (unsigned char *)d_out_v;
    unsigned char *d_mmq_v = (unsigned char *)d_mmq;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (nblocks <= 0) return (int)cudaSuccess;
    const int threads = 128;
    const int warps_per_block = threads / 32;
    const int blocks = (nblocks + warps_per_block - 1) / warps_per_block;
    wk_k_quantize_q8_K<><<<blocks, threads, 0, stream>>>(d_x, d_out, nblocks, d_mmq_v);
    return (int)cudaGetLastError();
}

// Which activation layout a type needs, for the Zig caller's buffer sizing.
// Returns 256 if the type uses Q8_K activations, 32 if it uses Q8_0 ones, and
// 0 for an unknown type.
extern "C" int wk_quant_act_block_elems(int ttype) {
    const WKQuantInfo info = wk_quant_info(ttype);
    if (info.block_elems == 0) return 0;
    return info.wants_q8k ? WK_QK8K : 32;
}

// UE4M3 比例和两个 E2M1 半字节共同还原一对相隔八列的权重。
__device__ __forceinline__ float2 unpack_pair(const uint8_t *block, int lane) {
    unsigned e = block[lane / 8], p = block[4 + lane], exponent = (e >> 3) & 15;
    float scale =
        exponent ? __uint_as_float(((exponent + 120) << 23) | ((e & 7) << 20)) : (e & 7) / 512.f;
    scale = e == 127 ? 0 : 0.5f * scale;
    return make_float2(((0xc8643210u >> (4 * (p & 7))) & 15) * ((p & 8) ? -scale : scale),
                       ((0xc8643210u >> (4 * ((p >> 4) & 7))) & 15) * ((p & 128) ? -scale : scale));
}
// 一个 warp 读取同一行的连续字节，最多四个 token 共用一次权重解码。
template <int TYPE, int TOK, int WARPS>
__global__ static void packed_rows(const uint8_t *weight, const float *x, float *out, int cols,
                                   int rows) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = WARPS == 1 ? blockIdx.x * (blockDim.x / 32) + warp : blockIdx.x;
    if (row >= rows)
        return;
    // 同一发射的 y 维遍历独立 token 小组；各组沿用原点积归约顺序。
    x += (size_t)blockIdx.y * TOK * cols;
    out += (size_t)blockIdx.y * TOK * rows;
    float acc[TOK] = {};
    if constexpr (TYPE == WK_TT_NVFP4) {
        for (int b = 0; b < cols / 64; ++b) {
            const uint8_t *block = weight + ((size_t)row * (cols / 64) + b) * 36;
            float2 w = unpack_pair(block, lane);
            int c = b * 64 + (lane / 8) * 16 + lane % 8;
#pragma unroll
            for (int t = 0; t < TOK; ++t)
                acc[t] += w.x * x[t * cols + c] + w.y * x[t * cols + c + 8];
        }
    } else if constexpr (TYPE == WK_TT_F32) {
        const uintptr_t wbase = (uintptr_t)(weight + (size_t)row * cols * 4);
        // 小列宽（数值夹具）保持原标量归约顺序，避免改变路由边界上的排序。
        if (cols >= 256 && cols % 4 == 0 && (wbase & 15) == 0 && ((uintptr_t)x & 15) == 0) {
            float4 accv[TOK] = {};
            const int vectors = cols / 4;
            const float4 *wv = reinterpret_cast<const float4 *>(weight + (size_t)row * cols * 4);
            for (int c4 = (WARPS == 1 ? lane : threadIdx.x); c4 < vectors; c4 += 32 * WARPS) {
                const float4 w = wv[c4];
                for (int t = 0; t < TOK; ++t) {
                    const float4 xv = reinterpret_cast<const float4 *>(x + t * cols)[c4];
                    accv[t].x = fmaf(w.x, xv.x, accv[t].x);
                    accv[t].y = fmaf(w.y, xv.y, accv[t].y);
                    accv[t].z = fmaf(w.z, xv.z, accv[t].z);
                    accv[t].w = fmaf(w.w, xv.w, accv[t].w);
                }
            }
#pragma unroll
            for (int t = 0; t < TOK; ++t)
                acc[t] = (accv[t].x + accv[t].y) + (accv[t].z + accv[t].w);
        } else {
            for (int c = (WARPS == 1 ? lane : threadIdx.x); c < cols; c += 32 * WARPS) {
                const size_t i = (size_t)row * cols + c;
                const float w = ((const float *)weight)[i];
#pragma unroll
                for (int t = 0; t < TOK; ++t)
                    acc[t] += w * x[t * cols + c];
            }
        }
    } else {
        const uintptr_t wbase = (uintptr_t)(weight + (size_t)row * cols * 2);
        // 16 字节向量装载：每 lane 一次读 8 个 bf16/f16，匹配 2 个 float4 激活。
        // 对齐或列宽不满足时回退标量路径（保持与标量参照一致）。
        if (cols % 8 == 0 && (wbase & 15) == 0 && ((uintptr_t)x & 15) == 0) {
            float accv[TOK][8] = {};
            const int vectors = cols / 8;
            const uint4 *wv = reinterpret_cast<const uint4 *>(weight + (size_t)row * cols * 2);
            for (int c8 = (WARPS == 1 ? lane : threadIdx.x); c8 < vectors; c8 += 32 * WARPS) {
                const uint4 w = wv[c8];
                float wf[8];
                if constexpr (TYPE == WK_TT_BF16) {
                    const unsigned words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162 *>(&words[q]);
                        const float2 f = __bfloat1622float2(b);
                        wf[2 * q] = f.x;
                        wf[2 * q + 1] = f.y;
                    }
                } else {
                    const __half2 h[4] = {
                        *reinterpret_cast<const __half2 *>(&w.x), *reinterpret_cast<const __half2 *>(&w.y),
                        *reinterpret_cast<const __half2 *>(&w.z), *reinterpret_cast<const __half2 *>(&w.w)};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __half22float2(h[q]);
                        wf[2 * q] = f.x;
                        wf[2 * q + 1] = f.y;
                    }
                }
#pragma unroll
                for (int t = 0; t < TOK; ++t) {
                    const float4 *xv = reinterpret_cast<const float4 *>(x + t * cols);
                    const float4 x0 = xv[2 * c8], x1 = xv[2 * c8 + 1];
                    accv[t][0] = fmaf(wf[0], x0.x, accv[t][0]);
                    accv[t][1] = fmaf(wf[1], x0.y, accv[t][1]);
                    accv[t][2] = fmaf(wf[2], x0.z, accv[t][2]);
                    accv[t][3] = fmaf(wf[3], x0.w, accv[t][3]);
                    accv[t][4] = fmaf(wf[4], x1.x, accv[t][4]);
                    accv[t][5] = fmaf(wf[5], x1.y, accv[t][5]);
                    accv[t][6] = fmaf(wf[6], x1.z, accv[t][6]);
                    accv[t][7] = fmaf(wf[7], x1.w, accv[t][7]);
                }
            }
#pragma unroll
            for (int t = 0; t < TOK; ++t)
                acc[t] = ((accv[t][0] + accv[t][1]) + (accv[t][2] + accv[t][3])) +
                         ((accv[t][4] + accv[t][5]) + (accv[t][6] + accv[t][7]));
        } else {
            for (int c = (WARPS == 1 ? lane : threadIdx.x); c < cols; c += 32 * WARPS) {
                size_t i = (size_t)row * cols + c;
                uint16_t v = ((const uint16_t *)weight)[i];
                const float w = TYPE == WK_TT_BF16 ? __uint_as_float((unsigned)v << 16)
                                                   : __half2float(__ushort_as_half(v));
#pragma unroll
                for (int t = 0; t < TOK; ++t)
                    acc[t] += w * x[t * cols + c];
            }
        }
    }
    __shared__ float partial[TOK][WARPS];
#pragma unroll
    for (int t = 0; t < TOK; ++t) {
        for (int d = 16; d; d /= 2)
            acc[t] += __shfl_down_sync(0xffffffff, acc[t], d);
        if (!lane) {
            if constexpr (WARPS == 1)
                out[t * rows + row] = acc[t];
            else
                partial[t][warp] = acc[t];
        }
    }
    if constexpr (WARPS > 1) {
        __syncthreads();
        if (threadIdx.x < TOK) {
            float sum = 0;
            for (int w = 0; w < WARPS; ++w)
                sum += partial[threadIdx.x][w];
            out[threadIdx.x * rows + row] = sum;
        }
    }
}

// 同一行的两组点积共享输入，直接写门控结果，保持 packed_rows 的 warp 归约顺序。
static __global__ void dual_project_update(const float *gain, const float *forget, const float *code,
        const float *src, const float *msg, float *dst, int rows, int tokens) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const size_t i = (size_t)row * 64 + lane;
    const float g0 = gain[i], g1 = gain[i + 32];
    const float f0 = forget[i], f1 = forget[i + 32];
    for (int t = 0; t < tokens; ++t) {
        const float a = code[t * 64 + lane], b = code[t * 64 + lane + 32];
        float g = fmaf(g1, b, g0 * a);
        float f = fmaf(f1, b, f0 * a);
        for (int d = 16; d; d >>= 1) {
            g += __shfl_down_sync(0xffffffff, g, d);
            f += __shfl_down_sync(0xffffffff, f, d);
        }
        const size_t at = (size_t)t * rows + row;
        if (lane == 0) dst[at] = (1 - tanhf(f)) * src[at] + tanhf(g) * msg[at];
    }
}
extern "C" int wk_graph_dual_project_update(const float *gain, const float *forget, const float *code,
        const float *src, const float *msg, float *dst, int rows, int tokens, cudaStream_t stream) {
    dual_project_update<<<(rows + 3) / 4, 128, 0, stream>>>(gain, forget, code, src, msg, dst, rows, tokens);
    return cudaGetLastError();
}

template <int TYPE, int TOK>
static int launch_rows(const uint8_t *w, const float *x, float *out, int cols, int rows, cudaStream_t stream, int groups) {
    if (TYPE != WK_TT_NVFP4 && rows <= 512 && cols >= 512)
        packed_rows<TYPE, TOK, 8><<<dim3(rows, groups), 256, 0, stream>>>(w, x, out, cols, rows);
    else
        packed_rows<TYPE, TOK, 1><<<dim3((rows + 3) / 4, groups), 128, 0, stream>>>(w, x, out, cols, rows);
    return cudaGetLastError();
}
template <int TOK>
static int dense_rows(const uint8_t *w, const float *x, float *out, int cols, int rows, int type, cudaStream_t stream = nullptr, int groups = 1) {
    switch (type) {
    case WK_TT_F32:
        return launch_rows<WK_TT_F32, TOK>(w, x, out, cols, rows, stream, groups);
    case WK_TT_F16:
        return launch_rows<WK_TT_F16, TOK>(w, x, out, cols, rows, stream, groups);
    case WK_TT_BF16:
        return launch_rows<WK_TT_BF16, TOK>(w, x, out, cols, rows, stream, groups);
    case WK_TT_NVFP4:
        return launch_rows<WK_TT_NVFP4, TOK>(w, x, out, cols, rows, stream, groups);
    default:
        return cudaErrorInvalidValue;
    }
}
static int matvec(const void *w, const float *x, float *out, int cols, int rows, int type,
                  void *q, cudaStream_t stream = nullptr) {
    int code = 0;
    if (type == WK_TT_F32 || type == WK_TT_F16 || type == WK_TT_BF16 || type == WK_TT_NVFP4)
        return dense_rows<1>((const uint8_t *)w, x, out, cols, rows, type, stream);
    {
        int unit = wk_quant_act_block_elems(type);
        if (!unit || cols % unit)
            return cudaErrorInvalidValue;
        code = unit == 32 ? wk_launch_quantize_q8_0(x, q, cols / 32, stream)
                          : wk_launch_quantize_q8_K(x, q, cols / 256, stream);
        if (!code)
            code = wk_launch_mul_mat_vec(w, q, out, rows, cols, 1, type, stream);
    }
    return code;
}
template<class Indices>
__global__ static void selected_dot(const uint8_t *weights, size_t stride, const float *x,
                                    const uint8_t *q, float *out, int cols, int rows, int type,
                                    Indices selection, int inputs_per_row) {
    int slot = blockIdx.y, row = (blockIdx.x * blockDim.x + threadIdx.x) / 32,
        lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    const uint8_t *w = weights + stride * selection.id[slot];
    int input = slot / inputs_per_row;
    float sum = 0;
    if (type == WK_TT_NVFP4) {
        const float *v = x + input * cols;
        for (int b = 0; b < cols / 64; ++b) {
            const uint8_t *blk = w + ((size_t)row * (cols / 64) + b) * 36;
            float2 pair = unpack_pair(blk, lane);
            int c = b * 64 + (lane / 8) * 16 + lane % 8;
            sum += pair.x * v[c] + pair.y * v[c + 8];
        }
    } else if (type == WK_TT_BF16 || type == WK_TT_F16 || type == WK_TT_F32) {
        for (int c = lane; c < cols; c += 32) {
            size_t idx = (size_t)row * cols + c;
            float v;
            if (type == WK_TT_F32)
                v = ((const float *)w)[idx];
            else {
                unsigned b = ((const uint16_t *)w)[idx];
                v = type == WK_TT_BF16 ? __uint_as_float(b << 16)
                                        : __half2float(__ushort_as_half(b));
            }
            sum += v * x[input * cols + c];
        }
    } else {
        WKQuantInfo info = wk_quant_info(type);
        int n = cols / info.block_elems;
        const uint8_t *a = q + (size_t)input * n * info.act_bytes;
        w += (size_t)row * n * info.block_bytes;
        for (int b = lane; b < n; b += 32)
            sum = wk_dot_1blk(type, w + b * info.block_bytes, a + b * info.act_bytes, sum);
    }
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane)
        out[slot * rows + row] = sum;
}
// 八个 lane 解一块 64 列 NVFP4，每个 lane 连读四个打包字节。
// 先还原权重再乘激活，极小和零比例的权重也保持原来的指数范围。
template<class Indices>
__global__ static void selected_nvfp4(const uint8_t *weights, size_t stride, const float *x,
                                       float *out, int cols, int rows, Indices ids, int repeat) {
    const int slot = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32, sub = (lane % 8) / 2, offset = (lane % 2) * 4;
    const int blocks = cols / 64;
    const uint8_t *w = weights + stride * ids.id[slot] + (size_t)row * blocks * 36;
    x += (size_t)(slot / repeat) * cols;
    float sum = 0;
    for (int b = lane / 8; b < blocks; b += 4) {
        const uint8_t *block = w + b * 36;
        const unsigned e = block[sub], exp = (e >> 3) & 15;
        const float scale = e == 127 ? 0.f : 0.5f * (exp ? __uint_as_float(((exp + 120) << 23) | ((e & 7) << 20)) : (e & 7) / 512.f);
        unsigned packed = wk_ld_u32(block + 4 + sub * 8 + offset);
        const float *v = x + b * 64 + sub * 16 + offset;
        const float4 lower = *reinterpret_cast<const float4 *>(v);
        const float4 upper = *reinterpret_cast<const float4 *>(v + 8);
        const float lo_x[] = {lower.x, lower.y, lower.z, lower.w};
        const float hi_x[] = {upper.x, upper.y, upper.z, upper.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lo = (0xc8643210u >> (4 * (packed & 7))) & 15;
            const int hi = (0xc8643210u >> (4 * ((packed >> 4) & 7))) & 15;
            const float lo_w = (packed & 8 ? -scale : scale) * lo;
            const float hi_w = (packed & 128 ? -scale : scale) * hi;
            sum += lo_w * lo_x[j] + hi_w * hi_x[j];
            packed >>= 8;
        }
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!lane) out[(size_t)slot * rows + row] = sum;
}
// 每行的多个 lane 合算同一量化块；分片数取自块布局，以完整覆盖每个子块。
template<int TYPE>
static __device__ __forceinline__ float selected_part(const uint8_t *wb, const uint8_t *ab, int part) {
    if constexpr (TYPE == WK_TT_IQ3_XXS)
        return wk_vec_dot_iq3_xxs_q8_k_part<true>(wb, ab, part, part + 1);
    else if constexpr (TYPE == WK_TT_IQ2_S)
        return wk_vec_dot_iq2_s_q8_k_part<true>(wb, ab, part, part + 1);
    else return wk_dot_blk_part(TYPE, wb, ab, part, wk_split_units(TYPE));
}
template<int TYPE, bool Fuse = false, class Indices>
__global__ static void selected_dot_iq(const uint8_t *weights, size_t stride, const uint8_t *q,
                                       float *out, int cols, int rows, Indices ids, int repeat, const uint8_t *up = nullptr) {
    const int slot = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32, blocks = cols / 256;
    const auto info = wk_quant_info(TYPE);
    const uint8_t *w = weights + stride * ids.id[slot] + (size_t)row * blocks * info.block_bytes;
    const uint8_t *a = q + (size_t)(slot / repeat) * blocks * info.act_bytes;
    const int split = wk_split_units(TYPE);
    float sum = 0, up_sum = 0;
    if constexpr (Fuse) up += w - weights;
    for (int b = lane / split; b < blocks; b += 32 / split) {
        const uint8_t *wb = w + b * info.block_bytes, *ab = a + b * info.act_bytes;
        const int part = lane % split;
        sum += selected_part<TYPE>(wb, ab, part);
        if constexpr (Fuse) up_sum += selected_part<TYPE>(up + b * info.block_bytes, ab, part);
    }
    for (int d = 16; d; d /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, d);
        if constexpr (Fuse) up_sum += __shfl_down_sync(0xffffffff, up_sum, d);
    }
    if (!lane) {
        // 与 act.cu 的 k_swiglu 相同，先做 FP32 除法再乘上第二个点积。
        if constexpr (Fuse) sum = __fmul_rn(__fdiv_rn(sum, __fadd_rn(1.f, expf(-sum))), up_sum);
        out[slot * rows + row] = sum;
    }
}
// 列宽只覆盖少数 256 元素块时，旧内核每个 row 只用 blocks*split 个 lane，
// 剩余 lane 整段空转（如 cols=512 的 down 投影：IQ3 只用到 16/32 lane，
// IQ4_XS/Q4_K 只用到 8/32 lane）。这里把多条 row 铺进同一个 warp：
// 每条 row 占 per_row = blocks*split 个 lane，一个 warp 恰好放 R=32/per_row 条，
// 归约用同宽度子组 shuffle，与旧全 warp 归约的加法树一致。
template<int TYPE, bool Fuse, int R, class Indices>
__global__ static void selected_dot_iq_rows(const uint8_t *weights, size_t stride, const uint8_t *q,
                                            float *out, int cols, int rows, Indices ids, int repeat,
                                            const uint8_t *up = nullptr) {
    const int slot = blockIdx.y;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto info = wk_quant_info(TYPE);
    const int blocks = cols / 256;
    const int split = wk_split_units(TYPE);
    const int per_row = blocks * split;
    const int row_in_warp = lane / per_row;
    const int sub = lane % per_row;
    const int blk = sub / split, part = sub % split;
    const int row = (blockIdx.x * 4 + warp) * R + row_in_warp;
    const bool live = row < rows;
    const uint8_t *a = q + (size_t)(slot / repeat) * blocks * info.act_bytes;
    float sum = 0, up_sum = 0;
    if (live) {
        const uint8_t *w = weights + stride * ids.id[slot] + (size_t)row * blocks * info.block_bytes;
        const uint8_t *wb = w + blk * info.block_bytes, *ab = a + blk * info.act_bytes;
        sum = selected_part<TYPE>(wb, ab, part);
        if constexpr (Fuse) {
            const uint8_t *uw = up + stride * ids.id[slot] + (size_t)row * blocks * info.block_bytes + blk * info.block_bytes;
            up_sum = selected_part<TYPE>(uw, ab, part);
        }
    }
    // 全 warp 必须一起执行 shuffle；宽度 per_row 的子组互相独立。
#pragma unroll
    for (int d = per_row / 2; d; d >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, d, per_row);
        if constexpr (Fuse) up_sum += __shfl_down_sync(0xffffffffu, up_sum, d, per_row);
    }
    if (live && sub == 0) {
        if constexpr (Fuse) sum = __fmul_rn(__fdiv_rn(sum, __fadd_rn(1.f, expf(-sum))), up_sum);
        out[slot * rows + row] = sum;
    }
}
// 返回每条 warp 铺几条 row；0 表示列宽太长，走逐 block 循环的旧内核。
static int selected_rows_per_warp(int type, int cols) {
    if (cols <= 0 || cols % 256) return 0;
    const int split = wk_split_units(type);
    const int per_row = (cols / 256) * split;
    if (split == 0 || per_row <= 0 || per_row >= 32 || 32 % per_row) return 0;
    return 32 / per_row;
}
template<int TYPE, bool Fuse, class Indices>
static void launch_selected_rows(const uint8_t *w, size_t stride, const uint8_t *q, float *out,
                                 int cols, int rows, Indices ids, int count, int repeat,
                                 int rpw, const uint8_t *up, cudaStream_t stream) {
#define WK_SEL_R(R) \
    if (rpw == (R)) { \
        const dim3 grid((rows + 4 * (R) - 1) / (4 * (R)), count); \
        selected_dot_iq_rows<TYPE, Fuse, R><<<grid, 128, 0, stream>>>(w, stride, q, out, cols, rows, ids, repeat, up); \
        return; \
    }
    WK_SEL_R(2)
    WK_SEL_R(4)
    WK_SEL_R(8)
#undef WK_SEL_R
    const dim3 grid((rows + 3) / 4, count);
    selected_dot_iq<TYPE, Fuse><<<grid, 128, 0, stream>>>(w, stride, q, out, cols, rows, ids, repeat, up);
}
static int quant_rows(const float *x, uint8_t *q, int cols, int tokens, int type, cudaStream_t stream = nullptr) {
    int unit = wk_quant_act_block_elems(type);
    if (!unit)
        return 0;
    if (cols % unit)
        return cudaErrorInvalidValue;
    int blocks = cols / unit * tokens;
    return unit == 32 ? wk_launch_quantize_q8_0(x, q, blocks, stream)
                      : wk_launch_quantize_q8_K(x, q, blocks, stream);
}
extern "C" int wk_launch_matvec_rows(const uint8_t *w, const float *x, float *out, int cols,
                                       int rows, int tokens, int type, uint8_t *q) {
    int rc = 0;
    int unit = wk_quant_act_block_elems(type);
    if (type == WK_TT_F32 || type == WK_TT_F16 || type == WK_TT_BF16 || type == WK_TT_NVFP4) {
        switch (tokens) {
        case 1:
            rc = dense_rows<1>(w, x, out, cols, rows, type);
            break;
        case 2:
            rc = dense_rows<2>(w, x, out, cols, rows, type);
            break;
        case 3:
            rc = dense_rows<3>(w, x, out, cols, rows, type);
            break;
        case 4:
            rc = dense_rows<4>(w, x, out, cols, rows, type);
            break;
        default:
            return cudaErrorInvalidValue;
        }
    } else if (unit &&
               !wk_uses_mmq_tile(type, tokens)) {
        if (cols % unit)
            return cudaErrorInvalidValue;
        const int blocks = tokens * cols / unit;
        rc = unit == 32 ? wk_launch_quantize_q8_0(x, q, blocks, nullptr)
                        : wk_launch_quantize_q8_K(x, q, blocks, nullptr);
        if (!rc)
            rc = wk_launch_mul_mat_vec(w, q, out, rows, cols, tokens, type, nullptr);
    } else {
        for (int t = 0; !rc && t < tokens; ++t)
            rc = matvec(w, x + t * cols, out + t * rows, cols, rows, type, q);
    }
    return rc;
}

template<class Indices>
static int indexed_rows(const uint8_t *w, size_t stride, const float *x,
                                       uint8_t *q, float *out, int cols, int rows, int type,
                                       Indices ids, int count, int repeat, cudaStream_t stream) {
    int rc = quant_rows(x, q, cols, count / repeat, type, stream);
    if (rc) return rc;
    const dim3 grid((rows + 3) / 4, count);
    if (type == WK_TT_NVFP4 && count < 64 && cols % 64 == 0 && ((uintptr_t)x & 15) == 0) {
        selected_nvfp4<<<grid, 128, 0, stream>>>(w, stride, x, out, cols, rows, ids, repeat);
        return cudaGetLastError();
    }
    const int rpw = selected_rows_per_warp(type, cols);
    switch (type) {
#define WK_SELECTED_IQ(T) case T: \
        if (rpw >= 2) launch_selected_rows<T, false>(w, stride, q, out, cols, rows, ids, count, repeat, rpw, nullptr, stream); \
        else selected_dot_iq<T><<<grid, 128, 0, stream>>>(w, stride, q, out, cols, rows, ids, repeat); \
        break
        WK_SELECTED_IQ(WK_TT_IQ3_S);
        WK_SELECTED_IQ(WK_TT_IQ4_XS);
        WK_SELECTED_IQ(WK_TT_Q4_K);
        WK_SELECTED_IQ(WK_TT_IQ3_XXS);
        WK_SELECTED_IQ(WK_TT_IQ2_S);
        WK_SELECTED_IQ(WK_TT_IQ2_XXS);
        WK_SELECTED_IQ(WK_TT_IQ2_XS);
#undef WK_SELECTED_IQ
        default: selected_dot<<<grid, 128, 0, stream>>>(w, stride, x, q, out, cols, rows, type, ids, repeat);
    }
    return cudaGetLastError();
}

extern "C" int wk_launch_mul_mat_vec_id(const uint8_t *w, size_t stride, const float *x,
        uint8_t *q, float *out, int cols, int rows, int type, WKIndices ids, int count, int repeat) {
    return indexed_rows(w, stride, x, q, out, cols, rows, type, ids, count, repeat, nullptr);
}
// 专家编号由本次重放的路由节点产生，设备指针在整张图中保持稳定。
struct DeviceIndices { const int *id; };
extern "C" int wk_graph_indexed(const uint8_t *w, size_t stride, const float *x, uint8_t *q,
        float *out, int cols, int rows, int type, const int *ids, int count, int repeat, cudaStream_t stream) {
    return indexed_rows(w, stride, x, q, out, cols, rows, type, DeviceIndices{ids}, count, repeat, stream);
}
// 短批的两个专家投影使用同一输入与路由；量化一次，在行内完成 SwiGLU。
extern "C" int wk_selected_swiglu(const uint8_t *gate, const uint8_t *up, size_t stride, const float *x,
        uint8_t *q, float *out, int cols, int rows, int type, const int *ids, int count, int repeat, cudaStream_t stream) {
    const int rc = quant_rows(x, q, cols, count / repeat, type, stream);
    if (rc) return rc;
    const dim3 grid((rows + 3) / 4, count);
    const DeviceIndices index{ids};
    const int rpw = selected_rows_per_warp(type, cols);
    switch (type) {
#define WK_GATE(T) case T: \
        if (rpw >= 2) launch_selected_rows<T, true>(gate, stride, q, out, cols, rows, index, count, repeat, rpw, up, stream); \
        else selected_dot_iq<T, true><<<grid, 128, 0, stream>>>(gate, stride, q, out, cols, rows, index, repeat, up); \
        break
        WK_GATE(WK_TT_IQ3_XXS);
        WK_GATE(WK_TT_IQ3_S);
        WK_GATE(WK_TT_IQ4_XS);
        WK_GATE(WK_TT_Q4_K);
        WK_GATE(WK_TT_IQ2_S);
#undef WK_GATE
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
// 批次沿 token 维复用权重。量化布局与 Qwen 的 matvecBatchK 分派一致。
// FP32 批量点积。每次装入 32×32 的权重和激活，各线程交叉计算 4×4 个输出。
// 较窄的长投影沿输入列切分，补足行、词元两个方向上的并行度。
static __global__ void dense_f32_tiles(const float *w, const float *x, float *out,
                                       int rows, int cols, int tokens) {
    const int tid = threadIdx.x, lane = tid % 32;
    const int row0 = blockIdx.x * 32, token0 = blockIdx.y * 32;
    const int tiles = cols / 32, begin = tiles * blockIdx.z / gridDim.z;
    const int end = tiles * (blockIdx.z + 1) / gridDim.z;
    __shared__ float weights[32][33], inputs[32][33];
    float acc[4][4] = {};
    for (int b = begin; b < end; ++b) {
        for (int j = tid / 32; j < 32; j += 2) {
            const int k = b * 32 + lane;
            weights[lane][j] = w[(size_t)(row0+j) * cols + k];
            inputs[lane][j] = token0+j < tokens ? x[(size_t)(token0+j) * cols + k] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a[4], y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = weights[k][tid % 8 + i*8];
                y[i] = inputs[k][tid / 8 + i*8];
            }
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[t][r] += y[t] * a[r];
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int token = token0 + tid / 8 + t*8;
        if (token >= tokens) break;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            out[((size_t)blockIdx.z * tokens + token)*rows + row0 + tid % 8 + r*8] = acc[t][r];
    }
}

static __global__ void dense_f32_sum(const float *partial, float *out, size_t n, int parts) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = 0;
    for (int j = 0; j < parts; ++j) sum += partial[(size_t)j*n+i];
    out[i] = sum;
}

extern "C" int wk_graph_matvec_rows(const uint8_t *w, const float *x, float *out, int cols,
        int rows, int type, uint8_t *q, int tokens, cudaStream_t stream) {
    if (type == WK_TT_F32 && rows % 32 == 0 && cols % 32 == 0 && tokens >= 16 && tokens <= 65535) {
        // 临时区有 tokens*cols 个 float，所有部分和合计必须容纳在其中。
        const int parts = rows <= 512 ? max(1, min(32, min(cols/256, cols/rows))) : 1;
        float *partial = parts == 1 ? out : (float *)q;
        dense_f32_tiles<<<dim3(rows/32,(tokens+31)/32,parts),64,0,stream>>>(
            (const float *)w, x, partial, rows, cols, tokens);
        int rc = cudaGetLastError();
        if (rc || parts == 1) return rc;
        size_t n = (size_t)tokens * rows;
        dense_f32_sum<<<(n+255)/256,256,0,stream>>>(partial, out, n, parts);
        return cudaGetLastError();
    }
    if (type == WK_TT_F32 || type == WK_TT_F16 || type == WK_TT_BF16 || type == WK_TT_NVFP4) {
        int groups = tokens / 4;
        // CUDA 网格 y 维最多 65535 个块。
        while (groups > 0) {
            const int n = min(groups, 65535);
            int rc = dense_rows<4>(w, x, out, cols, rows, type, stream, n);
            if (rc) return rc;
            groups -= n;
            x += (size_t)n * 4 * cols;
            out += (size_t)n * 4 * rows;
        }
        switch (tokens % 4) {
            case 3: return dense_rows<3>(w, x, out, cols, rows, type, stream);
            case 2: return dense_rows<2>(w, x, out, cols, rows, type, stream);
            case 1: return dense_rows<1>(w, x, out, cols, rows, type, stream);
            default: return cudaSuccess;
        }
    }
    int rc;
    if (wk_mmq_dp4a_wants(type, tokens)) {
        const int blocks = (cols / 256) * tokens;
        uint8_t *reordered = q + ((size_t)blocks * wk_quant_info(type).act_bytes + 15) / 16 * 16;
        rc = wk_launch_quantize_q8_K_mmq(x, q, reordered, blocks, stream);
        q = reordered;
    } else {
        rc = quant_rows(x, q, cols, tokens, type, stream);
    }
    if (rc) return rc;
    return wk_launch_mul_mat_vec(w,q,out,rows,cols,tokens,type,stream);
}
// 图内这份激活只供紧接着的点积使用。量化字节和半精度比例分开存放，
// 让每个 lane 能按八字节对齐一次读取自己的两个 dp4a 操作数。
static __device__ __forceinline__ void quantize_q8_plane(const float *x, unsigned char *out, int blocks, int b) {
    const int lane = threadIdx.x % 32;
    if (b >= blocks) return;
    const float v = x[(size_t)b * 32 + lane];
    float peak = fabsf(v);
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    const float scale = peak > 0 ? peak / 127.f : 1.f;
    const float z = v * (peak > 0 ? 1.f / scale : 0.f);
    out[(size_t)b * 32 + lane] = (unsigned char)max(-128, min(127, (int)(z + (z >= 0 ? 0.5f : -0.5f))));
    if (!lane) wk_store_scale(out + (size_t)blocks * 32 + 2 * b, scale);
}
// 行内前段先乘 scale 再做 SiLU，随后按 32 元素块量化成 q8_0，直接写进供
// 门控投影读取的紧凑布局；尾段（inject 通道）原样拷贝。每个 token 一个 block，
// 八个 warp 各负责一块，省掉先写 f32 再在投影 kernel 里重复量化的两次访存。
static __global__ void k_scaled_silu_q8(const float *x, unsigned char *q, float *tail, int width, int split,
                                        int qstride, float scale) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int blocks = split / 32;
    for (int b = warp; b < blocks; b += blockDim.x / 32) {
        const int j = b * 32 + lane;
        const float z = __fmul_rn(x[(size_t)row * width + j], scale);
        const float act = __fdiv_rn(z, __fadd_rn(1.f, expf(-z)));
        float peak = fabsf(act);
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        const float sc = peak > 0 ? peak / 127.f : 1.f;
        const float qv = act * (peak > 0 ? 1.f / sc : 0.f);
        q[(size_t)row * qstride + b * 32 + lane] =
            (unsigned char)max(-128, min(127, (int)(qv + (qv >= 0 ? 0.5f : -0.5f))));
        if (!lane) wk_store_scale(q + (size_t)row * qstride + split + 2 * b, sc);
    }
    const int tailw = width - split;
    for (int j = split + threadIdx.x; j < width; j += blockDim.x)
        tail[(size_t)row * tailw + j - split] = x[(size_t)row * width + j];
}
extern "C" int wk_launch_scaled_silu_q8(const float *x, unsigned char *q, float *tail, int width, int split,
                                        int qstride, float scale, int rows, cudaStream_t stream) {
    if (width <= 0 || rows <= 0 || split <= 0 || split > width || split % 32 || split > 256 ||
        qstride < split + split / 16 || tail == nullptr)
        return cudaErrorInvalidValue;
    k_scaled_silu_q8<<<rows, 256, 0, stream>>>(x, q, tail, width, split, qstride, scale);
    return cudaGetLastError();
}
// 与 q8_gate_mean 相同，但输入已经是上一步写好的 q8_0 紧凑布局，省去每个
// block 重复量化输入和第一次 __syncthreads()。
template<int Tokens>
static __global__ void q8_gate_mean_q8(const unsigned char *weights, const unsigned char *q,
                                       const float *x, float *out, int width, int qstride) {
    constexpr int Channels = 2;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int s = warp / Channels, c = warp % Channels, j = blockIdx.x * Channels + c;
    const bool live = j < width;
    const int b = lane / 4, part = lane % 4;
    const unsigned char *w = weights + ((size_t)s * width + (live ? j : 0)) * 272 + 34 * b;
    const unsigned lo = wk_ld_u32(w + 2 + part * 8), hi = wk_ld_u32(w + 6 + part * 8);
    const float dw = wk_f16_at(w, 0);
    __shared__ float gates[Tokens][4][Channels];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const unsigned char *a = q + (size_t)t * qstride;
        const uint2 v = reinterpret_cast<const uint2 *>(a)[lane];
        int dot = wk_dp4a(hi, v.y, wk_dp4a(lo, v.x, 0));
        dot += __shfl_down_sync(~0u, dot, 2, 4);
        dot += __shfl_down_sync(~0u, dot, 1, 4);
        float sum = dw * wk_f16_at(a + 256, 2 * b) * dot;
        for (int d = 16; d >= 4; d >>= 1) sum += __shfl_down_sync(~0u, sum, d);
        if (!lane) gates[t][s][c] = 1.f / (1.f + expf(-sum));
    }
    __syncthreads();
    if (threadIdx.x < Channels && blockIdx.x * Channels + threadIdx.x < width) {
        const int channel = blockIdx.x * Channels + threadIdx.x;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sum = fmaf(x[((size_t)t * 4 + i) * width + channel], gates[t][i][threadIdx.x], sum);
            out[t * width + channel] = sum * .25f;
        }
    }
}
extern "C" int wk_project_q8_gate_mean_q8(const unsigned char *w, const unsigned char *q, const float *x,
                                          float *out, int width, int qstride, int tokens, cudaStream_t stream) {
    if (width <= 0 || qstride < 272) return cudaErrorInvalidValue;
    const int blocks = (width + 1) / 2;
    if (tokens == 1) q8_gate_mean_q8<1><<<blocks, 256, 0, stream>>>(w, q, x, out, width, qstride);
    else if (tokens == 2) q8_gate_mean_q8<2><<<blocks, 256, 0, stream>>>(w, q, x, out, width, qstride);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
// 路由 f32 投影与 shared 专家标量门共用同一输入行：合进一次发射，
// 最后一行读 gate 权重并写 gout；逐行循环与归约顺序与 packed_rows 相同。
template<int Tokens, int Warps>
static __global__ void router_gate_f32(const float *router, const float *gate, const float *x,
                                       float *out, float *gout, int cols, int rows) {
    const int row = blockIdx.x;
    const bool is_gate = row >= rows;
    const int ridx = is_gate ? 0 : row;
    const float *wr = is_gate ? gate : router + (size_t)ridx * cols;
    const int vectors = cols / 4;
    const float4 *wv = reinterpret_cast<const float4 *>(wr);
    float4 accv[Tokens] = {};
    for (int c4 = threadIdx.x; c4 < vectors; c4 += 32 * Warps) {
        const float4 w = wv[c4];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float4 xv = reinterpret_cast<const float4 *>(x + (size_t)t * cols)[c4];
            accv[t].x = fmaf(w.x, xv.x, accv[t].x);
            accv[t].y = fmaf(w.y, xv.y, accv[t].y);
            accv[t].z = fmaf(w.z, xv.z, accv[t].z);
            accv[t].w = fmaf(w.w, xv.w, accv[t].w);
        }
    }
    __shared__ float partial[Tokens][Warps];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float acc = (accv[t].x + accv[t].y) + (accv[t].z + accv[t].w);
        for (int d = 16; d; d /= 2) acc += __shfl_down_sync(0xffffffff, acc, d);
        if (!lane) partial[t][warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x < Tokens) {
        float sum = 0;
#pragma unroll
        for (int w = 0; w < Warps; ++w) sum += partial[threadIdx.x][w];
        if (is_gate) gout[threadIdx.x] = sum;
        else out[(size_t)threadIdx.x * rows + ridx] = sum;
    }
}
extern "C" int wk_project_f32_router_gate(const float *router, const float *gate, const float *x,
                                          float *out, float *gout, int cols, int rows, int tokens,
                                          cudaStream_t stream) {
    if (cols <= 0 || cols % 4 || rows <= 0 || tokens < 1 || tokens > 2) return cudaErrorInvalidValue;
    if ((((uintptr_t)router | (uintptr_t)gate | (uintptr_t)x) & 15) != 0) return cudaErrorInvalidValue;
    if (tokens == 1) router_gate_f32<1, 8><<<rows + 1, 256, 0, stream>>>(router, gate, x, out, gout, cols, rows);
    else router_gate_f32<2, 8><<<rows + 1, 256, 0, stream>>>(router, gate, x, out, gout, cols, rows);
    return cudaGetLastError();
}
// 八个量化块恰好铺满一个 warp；每条流使用相邻两个 warp，分别计算两个通道的门。
template<int Tokens>
static __global__ void q8_gate_mean(const unsigned char *weights, const float *input,
                                    const float *x, float *out, int width) {
    constexpr int Channels = 2;
    __shared__ __align__(8) unsigned char q[272 * Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t)
        quantize_q8_plane(input + 256 * t, q + 272 * t, 8, threadIdx.x / 32);
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int s = warp / Channels, c = warp % Channels, j = blockIdx.x * Channels + c;
    const bool live = j < width;
    const int b = lane / 4, part = lane % 4;
    const unsigned char *w = weights + ((size_t)s * width + (live ? j : 0)) * 272 + 34 * b;
    const unsigned lo = wk_ld_u32(w + 2 + part * 8), hi = wk_ld_u32(w + 6 + part * 8);
    const float dw = wk_f16_at(w, 0);
    __shared__ float gates[Tokens][4][Channels];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const unsigned char *a = q + 272 * t;
        const uint2 v = reinterpret_cast<const uint2 *>(a)[lane];
        int dot = wk_dp4a(hi, v.y, wk_dp4a(lo, v.x, 0));
        dot += __shfl_down_sync(~0u, dot, 2, 4);
        dot += __shfl_down_sync(~0u, dot, 1, 4);
        float sum = dw * wk_f16_at(a + 256, 2 * b) * dot;
        for (int d = 16; d >= 4; d >>= 1) sum += __shfl_down_sync(~0u, sum, d);
        if (!lane) gates[t][s][c] = 1.f / (1.f + expf(-sum));
    }
    __syncthreads();
    if (threadIdx.x < Channels && blockIdx.x * Channels + threadIdx.x < width) {
        const int channel = blockIdx.x * Channels + threadIdx.x;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sum = fmaf(x[((size_t)t * 4 + i) * width + channel], gates[t][i][threadIdx.x], sum);
            out[t * width + channel] = sum * .25f;
        }
    }
}
extern "C" int wk_project_q8_gate_mean(const unsigned char *w, const float *input, const float *x,
                                       float *out, int width, int tokens, cudaStream_t stream) {
    const int blocks = (width + 1) / 2;
    if (tokens == 1) q8_gate_mean<1><<<blocks, 256, 0, stream>>>(w, input, x, out, width);
    else if (tokens == 2) q8_gate_mean<2><<<blocks, 256, 0, stream>>>(w, input, x, out, width);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
// 与 q8_gate_mean 相同，但列宽可为任意 32 的倍数（如 low_rank=320）：
// 输入只量化一次并放共享内存，每个 warp 计算一条流在一个输出通道上的点积。
template<int Tokens>
static __global__ void q8_gate_mean_cols(const unsigned char *weights, const float *input,
                                         const float *x, float *out, int width, int cols, int blocks,
                                         int stride) {
    constexpr int Channels = 2;
    extern __shared__ __align__(8) unsigned char qs[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int t = 0; t < Tokens; ++t) {
        unsigned char *qt = qs + (size_t)t * stride;
        for (int blk = warp; blk < blocks; blk += 8)
            quantize_q8_plane(input + (size_t)t * cols, qt, blocks, blk);
    }
    __syncthreads();
    const int s = warp / Channels, c = warp % Channels;
    const int j = blockIdx.x * Channels + c;
    const bool live = j < width;
    const int part = lane % 4;
    const unsigned char *wrow = weights + (size_t)(s * width + (live ? j : 0)) * (size_t)blocks * 34;
    float sum[Tokens] = {};
    for (int base = 0; base < blocks; base += 8) {
        const int b = base + lane / 4;
        const bool ok = live && b < blocks;
        unsigned lo = 0, hi = 0;
        float dw = 0;
        if (ok) {
            const unsigned char *wb = wrow + 34 * b;
            dw = wk_f16_at(wb, 0);
            lo = wk_ld_u32(wb + 2 + 8 * part);
            hi = wk_ld_u32(wb + 6 + 8 * part);
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const unsigned char *a = qs + (size_t)t * stride;
            int dot = 0;
            if (ok) {
                const uint2 v = reinterpret_cast<const uint2 *>(a)[4 * b + part];
                dot = wk_dp4a(hi, v.y, wk_dp4a(lo, v.x, 0));
            }
            dot += __shfl_down_sync(~0u, dot, 2, 4);
            dot += __shfl_down_sync(~0u, dot, 1, 4);
            if (ok) sum[t] = __fadd_rn(sum[t], __fmul_rn(dw * wk_f16_at(a + blocks * 32, 2 * b), (float)dot));
        }
    }
    __shared__ float gates[Tokens][4][Channels];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        for (int d = 16; d >= 4; d >>= 1) sum[t] += __shfl_down_sync(~0u, sum[t], d);
        if (lane == 0 && live) gates[t][s][c] = 1.f / (1.f + expf(-sum[t]));
    }
    __syncthreads();
    if (threadIdx.x < Channels && blockIdx.x * Channels + threadIdx.x < width) {
        const int channel = blockIdx.x * Channels + threadIdx.x;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float total = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                total = fmaf(x[((size_t)t * 4 + i) * width + channel], gates[t][i][threadIdx.x], total);
            out[t * width + channel] = total * .25f;
        }
    }
}
extern "C" int wk_project_q8_gate_mean_cols(const unsigned char *w, const float *input, const float *x,
                                            float *out, int width, int cols, int tokens, cudaStream_t stream) {
    if (cols <= 0 || cols > 512 || cols % 32) return cudaErrorInvalidValue;
    const int blocks = cols / 32;
    const int stride = (blocks * 34 + 7) / 8 * 8;
    const int shared = tokens * stride;
    const int grid = (width + 1) / 2;
    if (tokens == 1) q8_gate_mean_cols<1><<<grid, 256, shared, stream>>>(w, input, x, out, width, cols, blocks, stride);
    else if (tokens == 2) q8_gate_mean_cols<2><<<grid, 256, shared, stream>>>(w, input, x, out, width, cols, blocks, stride);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
static __global__ void quantize_q8_planes(const float *x, unsigned char *out, int blocks) {
    quantize_q8_plane(x, out, blocks, blockIdx.x * 4 + threadIdx.x / 32);
}
// 四个 lane 共同读取一个 34 字节块，先合并整数点积再应用块比例。
template<int Tokens = 1, int Warps = 1>
static __device__ __forceinline__ void q8_dot_row(const unsigned char *weights, const unsigned char *x,
                                   float *out, int blocks, int rows, int row, int stride = 0) {
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;
    const int part = lane % 4;
    weights += (size_t)row * blocks * 34;
    float acc[Tokens] = {};
    for (int base = 0; base < blocks; base += 8 * Warps) {
        const int b = base + (Warps == 1 ? lane : threadIdx.x) / 4;
        unsigned lo = 0, hi = 0;
        float dw = 0;
        if (b < blocks) {
            const unsigned char *w = weights + 34 * b;
            dw = wk_f16_at(w, 0);
            lo = wk_ld_u32(w + 2 + 8 * part);
            hi = wk_ld_u32(w + 6 + 8 * part);
        }
        // 同行权重供整组词元复用，各行激活仍按单词元的块顺序归约。
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            int dot = 0;
            float scale = 0;
            if (b < blocks) {
                const unsigned char *a = x + (size_t)t * stride;
                scale = dw * wk_f16_at(a + (size_t)blocks * 32, 2 * b);
                const uint2 v = reinterpret_cast<const uint2 *>(a)[4 * b + part];
                dot = wk_dp4a(lo, v.x, dot);
                dot = wk_dp4a(hi, v.y, dot);
            }
            dot += __shfl_down_sync(0xffffffff, dot, 2, 4);
            dot += __shfl_down_sync(0xffffffff, dot, 1, 4);
            if (part == 0) acc[t] = __fadd_rn(acc[t], __fmul_rn(scale, (float)dot));
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        for (int d = 16; d >= 4; d >>= 1) acc[t] += __shfl_down_sync(0xffffffff, acc[t], d);
        if constexpr (Warps == 1) {
            if (!lane) out[(size_t)t * rows + row] = acc[t];
        }
    }
    if constexpr (Warps > 1) {
        // 各 warp 的块范围互不重叠，各自归约后只需跨 warp 合并一次。
        __shared__ float partial[Tokens][Warps];
#pragma unroll
        for (int t = 0; t < Tokens; ++t)
            if (!lane) partial[t][threadIdx.x / 32] = acc[t];
        __syncthreads();
        if (threadIdx.x < Tokens) {
            float sum = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) sum += partial[threadIdx.x][w];
            out[(size_t)threadIdx.x * rows + row] = sum;
        }
    }
}
template<int Warps = 1>
static __global__ void q8_row_dot(const unsigned char *weights, const unsigned char *x, float *out, int blocks, int rows) {
    q8_dot_row<1, Warps>(weights, x, out, blocks, rows, Warps == 1 ? blockIdx.x * 4 + threadIdx.x / 32 : blockIdx.x);
}
// 这些矩阵的列数相同，行数和输入可以不同。按实际行数拼接网格，
// 输入地址相同的矩阵只量化一次，地址和分段边界随图节点录制。
constexpr int max_q8_projections = 6;
struct Q8Projection {
    const unsigned char *weights;
    const float *input;
    float *output;
    int rows;
};
struct Q8Group {
    Q8Projection matrix[max_q8_projections];
    int first[max_q8_projections], source[max_q8_projections];
    const float *input[max_q8_projections];
};
static __global__ void quantize_q8_group(Q8Group group, unsigned char *q, int stride, int blocks, int tokens) {
    quantize_q8_plane(group.input[blockIdx.y / tokens] + (size_t)(blockIdx.y % tokens) * blocks * 32, q + (size_t)blockIdx.y * stride, blocks,
                      blockIdx.x * 4 + threadIdx.x / 32);
}
template<int Tokens, int Warps = 1>
static __global__ void q8_group_dot(Q8Group group, const unsigned char *q, int stride, int blocks, int count) {
    int i = count - 1;
    while (blockIdx.x < group.first[i]) --i;
    const Q8Projection &m = group.matrix[i];
    const int block = blockIdx.x - group.first[i];
    const int row = Warps == 1 ? block * 4 + threadIdx.x / 32 : block;
    const int first = (group.source[i] * gridDim.y + blockIdx.y) * Tokens;
    q8_dot_row<Tokens, Warps>(m.weights, q + (size_t)stride * first, m.output + (size_t)blockIdx.y * Tokens * m.rows,
                       blocks, m.rows, row, stride);
}
// 短宽矩阵按输出行分块时并行度不足。按实测列宽分配四或八个 warp。
static int q8_row_warps(int cols, int rows) {
    if (rows > 1024 || cols < 2048) return 1;
    return cols >= 8192 ? 8 : 4;
}
template<int Tokens>
static void launch_q8_group(const Q8Group &group, const unsigned char *q, int stride, int blocks, int count,
                            int grid, int batches, int warps, cudaStream_t stream) {
    const dim3 shape(grid, batches);
    if (warps == 8) q8_group_dot<Tokens, 8><<<shape, 256, 0, stream>>>(group, q, stride, blocks, count);
    else if (warps == 4) q8_group_dot<Tokens, 4><<<shape, 128, 0, stream>>>(group, q, stride, blocks, count);
    else q8_group_dot<Tokens><<<shape, 128, 0, stream>>>(group, q, stride, blocks, count);
}
extern "C" int wk_graph_q8_group(const Q8Projection *matrices, int count, int cols, unsigned char *q, int tokens,
                                    cudaStream_t stream) {
    if (count < 1 || count > max_q8_projections || cols < 32 || cols % 32) return cudaErrorInvalidValue;
    Q8Group group{};
    int total_rows = 0;
    for (int i = 0; i < count; ++i) total_rows = min(1025, total_rows + min(matrices[i].rows, 1025));
    const int warps = q8_row_warps(cols, total_rows);
    int inputs = 0, grid = 0;
    for (int i = 0; i < count; ++i) {
        const Q8Projection &m = matrices[i];
        if (m.rows <= 0) return cudaErrorInvalidValue;
        int src = 0;
        while (src < inputs && group.input[src] != m.input) ++src;
        if (src == inputs) group.input[inputs++] = m.input;
        group.source[i] = src;
        group.matrix[i] = m;
        group.first[i] = grid;
        grid += warps == 1 ? (m.rows + 3) / 4 : m.rows;
    }
    const int blocks = cols / 32, stride = (blocks * 34 + 7) & ~7;
    quantize_q8_group<<<dim3((blocks + 3) / 4, inputs * tokens), 128, 0, stream>>>(group, q, stride, blocks, tokens);
    int rc = cudaGetLastError();
    if (rc) return rc;
    if (tokens == 2) launch_q8_group<2>(group, q, stride, blocks, count, grid, 1, warps, stream);
    else if (tokens == 3) launch_q8_group<3>(group, q, stride, blocks, count, grid, 1, warps, stream);
    else launch_q8_group<1>(group, q, stride, blocks, count, grid, tokens, warps, stream);
    return cudaGetLastError();
}
extern "C" int wk_graph_matvec(const void *w, const float *x, float *out, int cols, int rows,
        int type, void *q, cudaStream_t stream) {
    if (type == WK_TT_Q8_0 && cols >= 256 && cols % 32 == 0 && rows > 0) {
        const int blocks = cols / 32;
        quantize_q8_planes<<<(blocks + 3) / 4, 128, 0, stream>>>(x, (unsigned char *)q, blocks);
        int rc = cudaGetLastError();
        if (rc) return rc;
        const int warps = q8_row_warps(cols, rows);
        const auto weights = (const unsigned char *)w, activations = (const unsigned char *)q;
        if (warps == 8) q8_row_dot<8><<<rows, 256, 0, stream>>>(weights, activations, out, blocks, rows);
        else if (warps == 4) q8_row_dot<4><<<rows, 128, 0, stream>>>(weights, activations, out, blocks, rows);
        else q8_row_dot<><<<(rows + 3) / 4, 128, 0, stream>>>(weights, activations, out, blocks, rows);
        return cudaGetLastError();
    }
    return matvec(w, x, out, cols, rows, type, q, stream);
}
