// elementwise.cu -- the four pure elementwise (per-element, no reduction)
// activation operations, moved off the CPU in P2b:
//
//   scaleVec   x[i] *= s
//   addResid   dst[i] += src[i]
//   copyRange  dst[i]  = src[i]
//   zeroBuf    buf[i]  = 0
//
// ---------------------------------------------------------------------------
// WHY THESE ARE TRIVIAL AND WHY THAT IS THE POINT
// ---------------------------------------------------------------------------
// None of the four has a reduction, a lookup table or a transcendental, so
// there is no summation order to preserve and no table to share.  Each element
// is one IEEE-754 single operation on the same input the CPU kernel sees,
// therefore GPU and CPU results must be **bit-identical**, not "within a
// tolerance" (the acceptance probe compares token ids, which requires exactly
// this).  Keep it that way: no fused multiply-add, no fast-math reassociation,
// no `-use_fast_math`.
//
// To make that guarantee independent of nvcc's default contraction (`-fmad`,
// which is ON and is allowed to weld a `*` and a neighbouring `+` into one
// fma), the two arithmetic kernels use the explicit round-to-nearest
// intrinsics `__fmul_rn` / `__fadd_rn`.  Those are the *uncontractable*
// spelling of exactly the operation the CPU performs, so a later edit that
// happens to add an add next to the multiply cannot silently change the
// numerics, and the file needs no special nvcc flag (the shared stage-1 flags
// in build.zig stay uniform across .cu files).
//
// Copies and zero-fill are bit moves / exact zero, so they need no intrinsic.
//
// ---------------------------------------------------------------------------
// LAYOUT / CONTRACT
// ---------------------------------------------------------------------------
// All four take raw device pointers plus an ELEMENT count (`n` of f32), never a
// byte count, and never a stride: every buffer the engine hands over is a
// contiguous span of f32 (backend.Buf).  `n <= 0` returns cudaSuccess without
// launching, which is what the Zig side does for an empty Buf -- the alternative
// (launching a zero-thread grid) is a cudaErrorInvalidConfiguration.
//
// There is one thread per element from a single flat index (no grid-stride
// loop), so the mapping is exact: element i is handled by exactly one thread
// and no element is read or written twice.  That is what makes the in-place
// `addResid` / `scaleVec` safe, and it is also why the result does not depend
// on the block size.
#include "common.cuh"
#include "api.h"
#include "xd.h"  // XD_CTL_*: the per-step control block indices
#include <math_constants.h>

namespace {

extern "C" __global__ void k_scale_vec(float *__restrict__ x, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fmul_rn(x[i], s);
}

// `tokens` runs of `n` elements starting `stride` floats apart (see
// `wk_launch_scale_vec_strided`).  Same `__fmul_rn` per element.
__global__ void k_scale_vec_strided(float *__restrict__ x, float s, int n, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float *xp = x + (size_t)blockIdx.y * (size_t)stride + (size_t)i;
    *xp = __fmul_rn(*xp, s);
}

extern "C" __global__ void k_add_resid(float *__restrict__ dst, const float *__restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __fadd_rn(dst[i], src[i]);
}

extern "C" __global__ void k_copy_range(float *__restrict__ dst, const float *__restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// `k_copy_range` 的行数从**设备控制块**读（`XD_CTL_ROWS`）。
//
// 为什么要这一版：`matvec` 之外还有一批"每行固定宽、行数等于本步 rows"的
// 拷贝（`forwardChunk` 的 tap_hidden 就是），行数若是主机实参，录进图之后
// 被烘死成录制那一轮的 k —— k 从 2 变 3 时第三行不写，草稿头读到旧 hidden，
// 表现为接受率突然塌掉（实测 62.5% → 12.5%）且很快 EOS。
//
// `row_elems` 与 `rows` 的乘积可能超过 grid 覆盖的范围，所以 kernel 内再判一次。
extern "C" __global__ void k_copy_range_rows_ctl(float *__restrict__ dst,
                                                 const float *__restrict__ src,
                                                 int row_elems,
                                                 const int *__restrict__ d_ctl,
                                                 int cap_elems) {
    const int n = d_ctl[XD_CTL_ROWS] * row_elems;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && i < cap_elems) dst[i] = src[i];
}

// `k_copy_range` with the destination row chosen on the DEVICE: `dst_base` is
// the region base, `stride` the byte offset from an f32 base to the next row,
// and the row index comes from the per-step control block (XD_CTL_KV_SLOT).
//
// This is the f32-KV append inside a captured graph.  The captured node holds
// only `dst_base` (a constant) and the control-block pointer, so a replay needs
// no `SetParams` even though the destination moves one row per token -- the same
// argument `wk_k_kv_quant_dslot` is built on for the quantized formats.
extern "C" __global__ void k_copy_range_dslot(float *__restrict__ dst_base,
                                              int dst_stride_floats,
                                              const float *__restrict__ src,
                                              int rows, int n,
                                              const int *__restrict__ ctl) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = i / dst_stride_floats;
    const int j = i - r * dst_stride_floats;
    if (r >= rows) return;
    const int slot = ctl[XD_CTL_KV_SLOT] + r;
    dst_base[(size_t)slot * (size_t)dst_stride_floats + (size_t)j] = src[i];
}

// Split `[h][q_head | gate_head]` into two dense head-major arrays.
//
// One block per head, `hd` elements in, `2*hd` out: the source block for head
// `h` is contiguous (two `hd` runs), so a block copy is the natural shape and
// the whole thing is one launch for the entire projection instead of `2*heads`
// launches of one head each.  That is the entire point -- the bytes are the
// same, the launch count is not (`PROF-COPY` put the per-head form at 768
// calls/token and 99% of the `copy_range` slot).
//
// EXACTNESS: a pure move, no arithmetic, so it is bit-identical to
// `elementwise.bufDeinterleaveQG` by construction.
extern "C" __global__ void k_deinterleave_qg(float *__restrict__ q, float *__restrict__ gate,
                                 const float *__restrict__ src, int hd) {
    const int h = blockIdx.x;
    const float *s = src + (size_t)h * 2 * hd;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        q[(size_t)h * hd + i] = s[i];
        gate[(size_t)h * hd + i] = s[hd + i];
    }
}

// Chunk form: blockIdx.y selects the token, and each row starts `row_stride`
// (= heads*hd) floats past the previous one on every buffer.  Same per-element
// move, so a prefill chunk gets one launch instead of one per token.
__global__ void k_deinterleave_qg_strided(float *__restrict__ q, float *__restrict__ gate,
                                         const float *__restrict__ src, int hd,
                                         int row_stride) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const float *s = src + (size_t)t * 2 * row_stride + (size_t)h * 2 * hd;
    float *qt = q + (size_t)t * row_stride + (size_t)h * hd;
    float *gt = gate + (size_t)t * row_stride + (size_t)h * hd;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        qt[i] = s[i];
        gt[i] = s[hd + i];
    }
}

extern "C" __global__ void k_zero_buf(float *__restrict__ buf, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = 0.0f;
}

// 256 threads: same choice as mmvq.cu / convert.cu (an integer multiple of the
// warp size that keeps the launch config identical across the kernel set, so a
// profiler comparison between kernels is not confounded by occupancy).
constexpr int kThreads = 256;

inline int gridFor(int n) { return (n + kThreads - 1) / kThreads; }

} // namespace

extern "C" int wk_launch_scale_vec(float *d_x, float s, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_scale_vec<<<gridFor(n), kThreads, 0, stream>>>(d_x, s, n);
    return (int)cudaGetLastError();
}

// final_logit_softcapping: x[i] = cap * tanh(x[i] / cap)（与 CPU 的 wk_host_softcap 同式）。
extern "C" __global__ void k_softcap(float *__restrict__ x, float cap, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = cap * tanhf(v / cap);
    }
}

extern "C" int wk_launch_softcap(float *d_x, float cap, int n, void *stream_v) {
    if (n <= 0 || !(cap > 0.0f)) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_softcap<<<gridFor(n), kThreads, 0, stream>>>(d_x, cap, n);
    return (int)cudaGetLastError();
}

// `tokens * n` elements scaled in ONE launch: token t's run starts `stride`
// floats past token t-1's.  Same per-element multiply as `wk_launch_scale_vec`,
// so a prefill chunk gets one launch where it used to get one per token.
extern "C" int wk_launch_scale_vec_strided(float *d_x, int offset, float s, int n,
                                          int tokens, int stride, void *stream_v) {
    if (n <= 0 || tokens <= 0) return (int)cudaSuccess;
    if (stride < offset + n) return (int)cudaErrorInvalidValue;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_scale_vec_strided<<<dim3((unsigned)gridFor(n), (unsigned)tokens), kThreads, 0,
                          stream>>>(d_x + (size_t)offset, s, n, stride);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_add_resid(float *d_dst, const float *d_src, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_add_resid<<<gridFor(n), kThreads, 0, stream>>>(d_dst, d_src, n);
    return (int)cudaGetLastError();
}

// Host-stub address of the copy kernel, so a replaying decode graph can find
// this node's captured arguments (see `wk_func_rope64` for the mechanism).
// The KV append is why it matters: its destination is `cache + slot * kv_dim`,
// a pointer that moves once per token.
extern "C" void *wk_func_copy_range(void) { return (void *)&k_copy_range; }

extern "C" int wk_launch_copy_range(float *d_dst, const float *d_src, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_copy_range<<<gridFor(n), kThreads, 0, stream>>>(d_dst, d_src, n);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_deinterleave_qg(float *d_q, float *d_gate, const float *d_src,
                                          int heads, int hd, void *stream_v) {
    if (heads <= 0 || hd <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    // `hd` threads per block is 256 for every model in this family (head_dim is
    // 128 or 256), i.e. the same as `kThreads`; the loop in the kernel handles
    // a larger `hd` without changing the launch config.
    k_deinterleave_qg<<<heads, hd < kThreads ? hd : kThreads, 0, stream>>>(d_q, d_gate, d_src, hd);
    return (int)cudaGetLastError();
}

// `tokens` rows split in ONE launch: row t's [q|gate] block starts at
// `t * 2 * heads * hd` on both sides, exactly where the per-row call pointed.
// Pure move, no arithmetic, so it is bit-identical to `tokens` per-row calls
// (that is what `forwardFullChunk` used to make -- 940 launches per 525-token
// prefill, 1.2% of device time at 6 us each).
extern "C" int wk_launch_deinterleave_qg_strided(float *d_q, float *d_gate, const float *d_src,
                                                  int heads, int hd, int tokens,
                                                  void *stream_v) {
    if (heads <= 0 || hd <= 0 || tokens <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_deinterleave_qg_strided<<<dim3((unsigned)heads, (unsigned)tokens),
                                hd < kThreads ? hd : kThreads, 0, stream>>>(
        d_q, d_gate, d_src, hd, heads * hd);
    return (int)cudaGetLastError();
}

// Publish one int32 into device memory from a 1-thread kernel.
//
// This is the CUDA-graph escape hatch for "a scalar launch argument that changes
// every token": if the value lives in DEVICE memory, the captured node's
// argument block and shared-memory size stay constant, so the node never needs
// `cudaGraphExecKernelNodeSetParams`.  Same trick as `k_rope64_setenv`
// (rope.cu:182), generalised so any kernel can take a per-token int this way.
// Measured motivation: the per-layer, per-token SetParams on the attn_decode
// node was costing 14.3 ms/token of the 27B's 33.8 ms decode.
extern "C" __global__ void k_set_int1(int *d, int v) { *d = v; }

extern "C" int wk_launch_set_int1(int *d, int v, void *stream_v) {
    if (d == nullptr) return (int)cudaErrorInvalidValue;
    k_set_int1<<<1, 1, 0, (cudaStream_t)stream_v>>>(d, v);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_copy_range_dslot(float *d_dst_base, int dst_stride_floats,
                                          const float *d_src, int rows, int n,
                                          const int *d_ctl, void *stream_v) {
    if (rows <= 0 || n <= 0 || dst_stride_floats <= 0) return (int)cudaSuccess;
    if (d_ctl == nullptr) return (int)cudaErrorInvalidValue;
    if (n != rows * dst_stride_floats) return (int)cudaErrorInvalidValue;
    k_copy_range_dslot<<<gridFor(n), kThreads, 0, (cudaStream_t)stream_v>>>(
        d_dst_base, dst_stride_floats, d_src, rows, n, d_ctl);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_copy_range_rows_ctl(float *d_dst, const float *d_src,
                                               int row_elems, const int *d_ctl,
                                               int cap_elems, void *stream_v) {
    if (row_elems <= 0 || cap_elems <= 0 || d_ctl == nullptr) return (int)cudaErrorInvalidValue;
    k_copy_range_rows_ctl<<<gridFor(cap_elems), kThreads, 0, (cudaStream_t)stream_v>>>(
        d_dst, d_src, row_elems, d_ctl, cap_elems);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_zero_buf(float *d_buf, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_zero_buf<<<gridFor(n), kThreads, 0, stream>>>(d_buf, n);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// argmax -- the one REDUCTION here, because it cannot be avoided: `sample`
// needs the index of the largest logit and the engine holds logits in device
// memory (P2c).  Doing it on the host would mean a D2H of the whole vocabulary
// per token, which is exactly the kind of transfer P2c removes.
//
// EXACTNESS: a max over floats is order-independent (no rounding), so the
// requirement is only that the TIE-BREAK matches `elementwise.argmaxKernel`:
// it uses `v > best` scanning ascending, so the FIRST index of the maximum
// wins.  This kernel therefore reduces (value, index) pairs with
// "greater value wins; equal value keeps the SMALLER index".
// ---------------------------------------------------------------------------

// Block reduction over (value, index).  Each thread scans a strided slice, then
// the block folds 256 candidates down in shared memory.
extern "C" __global__ void k_argmax(const float *__restrict__ d_x, int n, int *d_out) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    const int tid = threadIdx.x;
    float best = -CUDART_INF_F;
    int best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = d_x[i];
        // Strict > keeps the first index on ties within a thread's slice; the
        // (value, index) combine below extends that across threads.
        if (v > best) { best = v; best_i = i; }
    }
    s_val[tid] = best;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid] ||
                (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *d_out = s_idx[0];
}

// ---------------------------------------------------------------------------
// argmax: TWO-STAGE, MANY BLOCKS.
//
// The single-block version above (`k_argmax<<<1,256>>>`) scans all `n` logits
// from ONE SM.  On the 27B the lm_head is 248320 rows, i.e. ~1 MB of f32, and a
// lone SM streams that at roughly 1/114 of the chip's bandwidth: measured
// 13.4 ms of DEVICE time per token for `argmax` alone, which was 34% of the
// whole decode step (35.4 ms total, of which the matvecs were only 22.4 ms).
// The wait showed up as "sample"/"argmax" in PROF-SLOT and looked like host
// overhead; it was one block reading 1 MB.
//
// Stage 1 runs `blocks` blocks of 256 threads over strided slices and writes
// one (value, index) pair each.  Stage 2 folds those `blocks` pairs with a
// single block.  Ties still resolve to the SMALLER index -- the same
// "value, then index" combine, so the answer is identical to the serial scan --
// which is why this can replace the old kernel without changing the token
// stream.
// ---------------------------------------------------------------------------
constexpr int kArgmaxThreads = 256;
constexpr int kArgmaxMaxBlocks = 512;

__device__ __forceinline__ void argmax_combine(float &bv, int &bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// Reduce (value, index) across one block into lane 0 of `s_val`/`s_idx`.
__device__ __forceinline__ void argmax_block_reduce(float *s_val, int *s_idx, int tid) {
    __syncthreads();
    for (int stride = kArgmaxThreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float v = s_val[tid + stride];
            int i = s_idx[tid + stride];
            argmax_combine(s_val[tid], s_idx[tid], v, i);
        }
        __syncthreads();
    }
}

__global__ void k_argmax_partial(const float *__restrict__ d_x, int n,
                                 float *__restrict__ d_pv, int *__restrict__ d_pi,
                                 int nblocks) {
    __shared__ float s_val[kArgmaxThreads];
    __shared__ int s_idx[kArgmaxThreads];
    const int tid = threadIdx.x;
    // Interleave block and thread so consecutive warps read consecutive memory
    // and the whole grid strides the array exactly once.
    const int stride = blockDim.x * nblocks;
    float best = -CUDART_INF_F;
    int best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const float v = d_x[i];
        if (v > best) { best = v; best_i = i; }
    }
    s_val[tid] = best;
    s_idx[tid] = best_i;
    argmax_block_reduce(s_val, s_idx, tid);
    if (tid == 0) { d_pv[blockIdx.x] = s_val[0]; d_pi[blockIdx.x] = s_idx[0]; }
}

template <bool store_top = false>
__global__ void k_argmax_final(const float *__restrict__ d_pv, const int *__restrict__ d_pi,
                               int m, int *__restrict__ d_out) {
    __shared__ float s_val[kArgmaxThreads];
    __shared__ int s_idx[kArgmaxThreads];
    const int tid = threadIdx.x;
    float best = -CUDART_INF_F;
    int best_i = 0;
    for (int i = tid; i < m; i += blockDim.x) argmax_combine(best, best_i, d_pv[i], d_pi[i]);
    s_val[tid] = best;
    s_idx[tid] = best_i;
    argmax_block_reduce(s_val, s_idx, tid);
    if (tid == 0) {
        d_out[0] = s_idx[0];
        if constexpr (store_top) d_out[1] = __float_as_int(s_val[0]);
    }
}

// One block per row: blockIdx.y picks the row, the block strides that row's `n`
// floats and reduces in shared memory.  A single block per row is enough here
// because the caller is the spec VERIFY (a handful of vocab scans) rather than
// per-token decode, and it keeps the whole call to one launch + one D2H.
extern "C" __global__ void k_argmax_batch(const float *__restrict__ d_x, int n, int *__restrict__ d_out) {
    __shared__ float s_val[kArgmaxThreads];
    __shared__ int s_idx[kArgmaxThreads];
    const int tid = threadIdx.x;
    const float *row = d_x + (size_t)blockIdx.y * (size_t)n;
    const int stride = blockDim.x;
    float best = -CUDART_INF_F;
    int best_i = 0;
    for (int i = tid; i < n; i += stride) {
        const float v = row[i];
        if (v > best) { best = v; best_i = i; }
    }
    s_val[tid] = best;
    s_idx[tid] = best_i;
    argmax_block_reduce(s_val, s_idx, tid);
    if (tid == 0) d_out[blockIdx.y] = s_idx[0];
}

extern "C" int wk_launch_argmax_batch(const float *d_x, int n, int rows,
                                       int *d_out, void *stream_v) {
    // `rows` independent argmaxes over `n` contiguous floats each, written to
    // `d_out[0..rows)`.  One launch, so a speculative verify's per-row picks
    // cost ONE blocking D2H instead of `rows` of them: measured on 27B MTP, the
    // five per-row calls each waited 6.5 ms on a 9 us kernel (36 calls, 235 ms
    // of pure host wait per run).
    if (n <= 0 || rows <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_argmax_batch<<<dim3(1, rows), 256, 0, stream>>>(d_x, n, d_out);
    return (int)cudaGetLastError();
}

// `wk_launch_argmax` plus the top-1 softmax probability.  One block, two
// reductions: the (value, index) argmax exactly as `k_argmax` does it, then a
// sum of `exp(x - best)` over the same row.  The shift keeps the sum finite for
// any logit range, and it is accumulated in `double` so a 248k-element row does
// not lose the tail to f32 rounding.
__global__ void k_argmax_conf(const float *__restrict__ d_x, int n, int *d_out) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ double s_sum[256];
    const int tid = threadIdx.x;
    float best = -CUDART_INF_F;
    int best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = d_x[i];
        if (v > best) { best = v; best_i = i; }
    }
    s_val[tid] = best;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid] ||
                (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    const float top = s_val[0];
    // Second pass: sum of exp(x - top).  Same striding, so every element is
    // visited exactly once.
    double acc = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        acc += (double)__expf(d_x[i] - top);
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        d_out[0] = s_idx[0];
        d_out[1] = __float_as_int(top);
        const float sum = (float)s_sum[0];
        d_out[2] = __float_as_int(sum);
    }
}

extern "C" int wk_launch_argmax_conf(const float *d_x, int n, int *d_out, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_argmax_conf<<<1, 256, 0, stream>>>(d_x, n, d_out);
    return (int)cudaGetLastError();
}

// 草稿头既要知道最可能的 token，也需要归一化因子来计算置信度。
// 短行用上面的单块实现即可。词表很大时，两次整行扫描都分给多个块，
// 由后端提供临时缓冲以免调用间互相覆盖。
template <bool final_sum>
__global__ void k_conf_sum(const float *x, int n, int *result, double *partials) {
    __shared__ double sums[kArgmaxThreads];
    const int tid = threadIdx.x;
    const float top = __int_as_float(result[1]);
    double sum = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        if constexpr (final_sum) sum += partials[i];
        else sum += (double)__expf(x[i] - top);
    }
    sums[tid] = sum;
    __syncthreads();
    for (int stride = kArgmaxThreads / 2; stride; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        if constexpr (final_sum) result[2] = __float_as_int((float)sums[0]);
        else partials[blockIdx.x] = sums[0];
    }
}

extern "C" int wk_launch_argmax_conf_buffered(const float *x, int n, int *out, int words, void *stream_v) {
    // 头部预留四个字以保存结果并保证对齐，随后每个块占两个字。
    // 两次遍历复用这片缓冲，依次保存最大值及下标、双精度部分和。
    const int capacity = (words - 4) / 2;
    if (n <= kArgmaxThreads * 8 || capacity < 2) return wk_launch_argmax_conf(x, n, out, stream_v);
    const int blocks = min(min((n - 1) / (kArgmaxThreads * 4) + 1, capacity), kArgmaxMaxBlocks);
    cudaStream_t stream = (cudaStream_t)stream_v;
    float *values = reinterpret_cast<float *>(out + 4);
    int *indices = out + 4 + blocks;
    double *partials = reinterpret_cast<double *>(out + 4);
    k_argmax_partial<<<blocks, kArgmaxThreads, 0, stream>>>(x, n, values, indices, blocks);
    k_argmax_final<true><<<1, kArgmaxThreads, 0, stream>>>(values, indices, blocks, out);
    k_conf_sum<false><<<blocks, kArgmaxThreads, 0, stream>>>(x, n, out, partials);
    k_conf_sum<true><<<1, kArgmaxThreads, 0, stream>>>(nullptr, blocks, out, partials);
    return (int)cudaGetLastError();
}

// 由图会话提供临时区，捕获时无需分配，多个会话可以独立重放。
extern "C" int wk_launch_argmax_buffered(const float *x, int n, int *out, float *work, int words, void *stream_v) {
    const int blocks = min(min((n - 1) / (kArgmaxThreads * 4) + 1, words / 2), kArgmaxMaxBlocks);
    if (blocks < 2 || n <= kArgmaxThreads * 8) return wk_launch_argmax_batch(x, n, 1, out, stream_v);
    int *indices = reinterpret_cast<int *>(work + blocks);
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_argmax_partial<<<blocks, kArgmaxThreads, 0, stream>>>(x, n, work, indices, blocks);
    const cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    k_argmax_final<><<<1, kArgmaxThreads, 0, stream>>>(work, indices, blocks, out);
    return cudaGetLastError();
}

extern "C" int wk_launch_argmax(const float *d_x, int n, int *d_out, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (n <= kArgmaxThreads * 8) {
        k_argmax<<<1, 256, 0, stream>>>(d_x, n, d_out);
        return (int)cudaGetLastError();
    }
    // ONE scratch allocation, made on the first call and never resized: this
    // launcher also runs INSIDE a CUDA graph capture (decode replays `argmax`
    // as a graph node), and `cudaMalloc` during a capture is illegal -- it
    // aborts the graph, exactly as `ensureRopeDyn`'s comment records for the
    // rope channel.  Fixed size for `kArgmaxMaxBlocks`, allocated once.
    static float *s_pv = nullptr;
    static int *s_pi = nullptr;
    if (s_pv == nullptr) {
        if (cudaMalloc((void **)&s_pv, sizeof(float) * kArgmaxMaxBlocks) != cudaSuccess) {
            s_pv = nullptr;
            return (int)cudaGetLastError();
        }
        if (cudaMalloc((void **)&s_pi, sizeof(int) * kArgmaxMaxBlocks) != cudaSuccess) {
            cudaFree(s_pv);
            s_pv = nullptr;
            return (int)cudaGetLastError();
        }
    }
    int blocks = (n + kArgmaxThreads * 4 - 1) / (kArgmaxThreads * 4);
    if (blocks > kArgmaxMaxBlocks) blocks = kArgmaxMaxBlocks;
    if (blocks < 1) blocks = 1;
    k_argmax_partial<<<blocks, kArgmaxThreads, 0, stream>>>(d_x, n, s_pv, s_pi, blocks);
    k_argmax_final<><<<1, kArgmaxThreads, 0, stream>>>(s_pv, s_pi, blocks, d_out);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// The per-step control block (xd.h XD_CTL_*).
//
// One 1-thread kernel per step writes the whole block on the LAUNCH STREAM, so
// stream order alone makes it visible to every node of a replayed graph -- no
// event, no `cudaMemcpyAsync` whose address would be baked into a node.
//
// Why a kernel and not an async H2D: an H2D launched *during* a capture would be
// recorded into the graph and replayed with the capture token's value.  A
// `cudaMemcpyAsync` issued outside the capture is fine, but it costs a driver
// round trip; a 1-thread kernel costs ~3 us and composes with the graph's own
// stream.  (This is the same argument `k_rope64_setenv` records in rope.cu.)
// ---------------------------------------------------------------------------
// `WUKONG_TAPDBG`：把一个 float 记进设备侧的探针表。
//
// 为什么必须走 kernel：主机侧阻塞 D2H 会打断 `g_stream` 与默认流的同步顺序，
// 读到的可能是陈旧值 —— 用它排查时得到过自相矛盾的结论（同一个 tap 行在两
// 个构建里数值不同，而该行由完全相同的 prefill 写）。写进设备表则只是一次
// 发射，可以出现在 capture 里，最后统一读一次。
//
// 槽号是调用方给的序号：同一次运行内按发射顺序累加。
__global__ void k_probe_record(float *__restrict__ table, int slot, const float *__restrict__ src) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    // `src == nullptr` 表示"值已经在主机上算好"，此时不做任何事（调用方不该
    // 走到这里）；设备指针则由 kernel 自己读 —— 主机侧解引用设备地址会崩。
    table[slot & 1023] = (src != nullptr) ? src[0] : 0.0f;
}

// `d_src` 是**设备**指针（读它的第一个 float）。这是唯一安全的形态：主机侧
// 不能 `ptr[0]` 去读设备内存，而那正是探针最初写法犯的错。
extern "C" int wk_launch_probe_record(float *d_table, int slot, const float *d_src, void *stream_v) {
    if (d_table == nullptr) return (int)cudaErrorInvalidValue;
    k_probe_record<<<1, 1, 0, (cudaStream_t)stream_v>>>(d_table, slot, d_src);
    return (int)cudaGetLastError();
}

__global__ void k_xd_ctl_publish(int *__restrict__ ctl, int pos, int base_bits,
                                 int kv_slot, int attn_slot, int rows) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    ctl[XD_CTL_POS] = pos;
    ctl[XD_CTL_BASE_BITS] = base_bits;
    ctl[XD_CTL_KV_SLOT] = kv_slot;
    ctl[XD_CTL_ATTN_SLOT] = attn_slot;
    ctl[XD_CTL_ROWS] = rows;
}

extern "C" int wk_launch_xd_ctl_publish(void *d_ctl, int pos, int base_bits,
                                         int kv_slot, int attn_slot, int rows,
                                         void *stream_v) {
    if (d_ctl == nullptr) return (int)cudaErrorInvalidValue;
    k_xd_ctl_publish<<<1, 1, 0, (cudaStream_t)stream_v>>>(
        (int *)d_ctl, pos, base_bits, kv_slot, attn_slot, rows);
    return (int)cudaGetLastError();
}

__global__ static void selected_sum(const float *value, float *out, int width, int top,
                                    WKRowScales s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= width)
        return;
    float sum = 0;
    for (int j = t * top; j < (t + 1) * top; ++j)
        sum += value[j * width + i] * s.values[j];
    out[t * width + i] = sum;
}

extern "C" int wk_launch_weighted_sum_rows(const float *x, float *out, int width, int top,
                                           int tokens, WKRowScales scales) {
    selected_sum<<<dim3((width + 255) / 256, tokens), 256>>>(x, out, width, top, scales);
    return cudaGetLastError();
}

// 控制器和短卷积与 CPU host_ops.c 使用相同的历史顺序。
static __global__ void tanh_update(float *x,const float *msg,const float *g,const float *f,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) x[i]=(1-tanhf(f[i]))*x[i]+tanhf(g[i])*msg[i];
}
extern "C" int wk_graph_update(float *x,const float *m,const float *g,const float *f,int n,cudaStream_t s) {
    tanh_update<<<(n+255)/256,256,0,s>>>(x,m,g,f,n); return cudaGetLastError();
}
static __global__ void residual_conv(float *x,float *hist,const float *w,const float *dyn,int n,int taps,int width,int tokens, float *trace, size_t stride) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    hist+=i*(taps-1); w+=i*taps;
    // 同一通道的卷积历史随 token 顺序推进，通道之间独立。
    for(int t=0;t<tokens;++t){
    float raw=x[t*n+i], sum=raw;
    for(int j=0;j<taps;++j){float v=j+1==taps?raw:hist[j]; sum+=v*w[j]; if(dyn)sum+=v*dyn[(t*(n/width)+i/width)*taps+taps-1-j]; if(j)hist[j-1]=v;}
    if (trace) for (int j = 0; j < taps - 1; ++j)
        trace[(size_t)t * stride + i * (taps - 1) + j] = hist[j];
    x[t*n+i]=sum*rsqrtf(float(1+taps*(dyn?2:1)));
    }
}
// 四抽头短卷积只读取原始输入。每块独占 16 个通道，先暂存整段输入与
// 三行旧历史，再并行写回各行输出；下一批的历史取自本批最后三行原始输入。
static __global__ void residual_conv4_batch(float *x, float *history, const float *weights,
                                            const float *dynamic, int n, int width, int tokens) {
    constexpr int channels = 16;
    extern __shared__ float raw[];
    const int lane = threadIdx.x % channels;
    const int c = blockIdx.x * channels + lane;
    const int first = threadIdx.x / channels, step = blockDim.x / channels;
    if (c < n) {
        if (first < 3) raw[first * channels + lane] = history[c * 3 + first];
        for (int r = first; r < tokens; r += step)
            raw[(r + 3) * channels + lane] = x[(size_t)r * n + c];
    }
    __syncthreads();
    if (c >= n) return;
    if (first < 3) history[c * 3 + first] = raw[(tokens + first) * channels + lane];
    for (int r = first; r < tokens; r += step) {
        float sum = raw[(r + 3) * channels + lane];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = raw[(r + j) * channels + lane];
            sum += v * weights[c * 4 + j];
            if (dynamic) sum += v * dynamic[(r * (n / width) + c / width) * 4 + 3 - j];
        }
        x[(size_t)r * n + c] = sum * rsqrtf(dynamic ? 9.f : 5.f);
    }
}
extern "C" int wk_graph_conv(float *x,float *hist,const float *w,const float *dyn,int n,int taps,int heads,int tokens,float *trace,size_t stride,cudaStream_t s){
    // 每行 16 个通道，加三行历史后须落在普通 CTA 的 48 KiB 共享内存内。
    if (!trace && taps == 4 && tokens >= 16 && tokens <= 48 * 1024 / (16 * sizeof(float)) - 3) {
        residual_conv4_batch<<<(n+15)/16, 256, (tokens+3)*16*sizeof(float), s>>>(x,hist,w,dyn,n,n/heads,tokens);
        return cudaGetLastError();
    }
    residual_conv<<<(n+255)/256,256,0,s>>>(x,hist,w,dyn,n,taps,n/heads,tokens,trace,stride);return cudaGetLastError();
}
// 历史保存的是卷积前的原始值，残差只在输出端相加。
template<bool Weighted>
static __global__ void conv4_add(const float *x, const float *scales, float *out, float *hist,
                                 const float *weights, const float *residual, int n, int count,
                                 int tokens, float *trace, size_t stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    hist += 3 * i;
    float a = hist[0], b = hist[1], c = hist[2];
    const float4 w = reinterpret_cast<const float4 *>(weights)[i];
    for (int t = 0; t < tokens; ++t) {
        float raw = 0;
        const size_t at = (size_t)t * n + i;
        if constexpr (Weighted) {
            for (int j = 0; j < count; ++j) raw += scales[t * count + j] * x[((size_t)t * count + j) * n + i];
        } else raw = x[at];
        float sum = raw + a * w.x;
        sum += b * w.y;
        sum += c * w.z;
        sum += raw * w.w;
        a = b; b = c; c = raw;
        if (trace) {
            float *saved = trace + t * stride + 3 * i;
            saved[0] = a; saved[1] = b; saved[2] = c;
        }
        const float conv = __fmul_rn(sum, rsqrtf(5.f));
        out[at] = residual ? __fadd_rn(conv, residual[at]) : conv;
    }
    hist[0] = a; hist[1] = b; hist[2] = c;
}
extern "C" int wk_graph_conv4_add(const float *x, const float *scales, float *out, float *hist,
                                  const float *weights, const float *residual, int n, int count,
                                  int tokens, float *trace, size_t stride, cudaStream_t stream) {
    const int blocks = (n + 127) / 128;
    if (scales) conv4_add<true><<<blocks,128,0,stream>>>(x,scales,out,hist,weights,residual,n,count,tokens,trace,stride);
    else conv4_add<false><<<blocks,128,0,stream>>>(x,nullptr,out,hist,weights,residual,n,1,tokens,trace,stride);
    return cudaGetLastError();
}
static __global__ void weighted_rows(const float *x,float *out,const float *scales,int n,int k,int weight_stride){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x+=blockIdx.y*k*n; out+=blockIdx.y*n; scales+=blockIdx.y*weight_stride;
    if(i<n){float sum=0;for(int j=0;j<k;++j)sum+=scales[j]*x[j*n+i];out[i]=sum;}
}
extern "C" int wk_graph_weighted(const float *x,float *out,const float *w,int n,int k,int tokens,int weight_stride,cudaStream_t s){
    weighted_rows<<<dim3((n+255)/256,tokens),256,0,s>>>(x,out,w,n,k,weight_stride);return cudaGetLastError();
}
static __global__ void softcap_values(float *x,int n,float cap){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]=cap*tanhf(x[i]/cap);}
extern "C" int wk_graph_softcap(float *x,int n,float cap,cudaStream_t s){if(cap>0)softcap_values<<<(n+255)/256,256,0,s>>>(x,n,cap);return cudaGetLastError();}

static __global__ void scatter_at_position(const float *x, float *dst, const int *pos, int width, int elements) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) dst[(size_t)*pos * width + i] = x[i];
}
extern "C" int wk_graph_scatter(const float *x, float *dst, const int *pos, int width, int elements, cudaStream_t stream) {
    scatter_at_position<<<(elements + 255) / 256, 256, 0, stream>>>(x, dst, pos, width, elements);
    return cudaGetLastError();
}
static __global__ void gated_state(float *x,float *joint,const float *bias,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    float g=1/(1+expf(-joint[i]-bias[i])),c=tanhf(joint[i+n]+bias[i+n]);
    x[i]=c+g*(x[i]-c);joint[2*n+i]=tanhf(joint[2*n+i]+bias[2*n+i]);
}
extern "C" int wk_graph_gated_state(float *x,float *joint,const float *bias,int n,cudaStream_t s){gated_state<<<(n+255)/256,256,0,s>>>(x,joint,bias,n);return cudaGetLastError();}
static __global__ void advance_position(int *pos){++*pos;}
extern "C" int wk_graph_advance(int *pos,cudaStream_t s){advance_position<<<1,1,0,s>>>(pos);return cudaGetLastError();}
static __global__ void load_token(const int *tokens,const int *at,int *dst){*dst=tokens[*at];}
extern "C" int wk_graph_load_id(const int *tokens,const int *at,int *dst,cudaStream_t s){load_token<<<1,1,0,s>>>(tokens,at,dst);return cudaGetLastError();}

// 输入行是锚点和草稿链。首个不匹配行提供纠正词，全接受时使用链后的奖励行。
static __global__ void verify_rows(const int *chain, const int *samples, int n, int eos,
                                   int *kept, int *row, int *next) {
    int r = 0;
    while (r < n && samples[r] == chain[r] && samples[r] != eos) ++r;
    *row = r;
    *next = samples[r];
    *kept = r + (r < n && samples[r] == chain[r]);
}
static __global__ void hc_gate_kernel(const float *__restrict__ x, const float *__restrict__ gate,
                                     float *__restrict__ y, int d, int streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float acc = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const float g = gate[(size_t)s * d + i];
        acc += x[(size_t)s * d + i] * (1.0f / (1.0f + expf(-g)));
    }
    y[i] = acc / (float)streams;
}
extern "C" int wk_launch_hc_gate_v2(const float *d_x, const float *d_gate, float *d_y,
                                    int d, int streams, void *stream_v) {
    if (d <= 0 || streams <= 0) return (int)cudaSuccess;
    hc_gate_kernel<<<(d + 255) / 256, 256, 0, (cudaStream_t)stream_v>>>(d_x, d_gate, d_y, d, streams);
    return (int)cudaGetLastError();
}
extern "C" int wk_graph_verify_rows(const int *chain, const int *samples, int n, int eos,
                                    int *kept, int *row, int *next, cudaStream_t stream) {
    verify_rows<<<1, 1, 0, stream>>>(chain, samples, n, eos, kept, row, next);
    return cudaGetLastError();
}
static __global__ void select_row(float *out, const float *rows, const int *index, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) out[i] = rows[(size_t)*index * width + i];
}
extern "C" int wk_graph_select_row(float *out, const float *rows, const int *index, int width, cudaStream_t stream) {
    select_row<<<(width + 255) / 256, 256, 0, stream>>>(out, rows, index, width);
    return cudaGetLastError();
}

// 掩码非零时从设备来源覆盖整行，否则保留主机计算结果。
static __global__ void wk_masked_rows(float *dst, const float *src, const int *mask, int width, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total && mask[i / width] != 0) dst[i] = src[i];
}
extern "C" int wk_launch_masked_rows(float *dst, const float *src, const int *mask, int width, int rows, void *stream) {
    if (width <= 0 || rows <= 0) return (int)cudaErrorInvalidValue;
    const int total = width * rows;
    wk_masked_rows<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dst, src, mask, width, total);
    return (int)cudaGetLastError();
}

// 按路由位置从 token 行收集激活，再将计算结果散射回路由顺序。
static __global__ void wk_gather_routed_rows(float *dst, const float *src, const int *positions, int width, int total, int top) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = src[(size_t)(positions[i / width] / top) * width + i % width];
}
static __global__ void wk_scatter_routed_rows(float *dst, const float *src, const int *positions, int width, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[(size_t)positions[i / width] * width + i % width] = src[i];
}
extern "C" int wk_launch_gather_routed_rows(float *dst, const float *src, const int *positions, int width, int rows, int top, void *stream) {
    if (width <= 0 || rows <= 0 || top <= 0) return (int)cudaErrorInvalidValue;
    const int total = width * rows;
    wk_gather_routed_rows<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dst, src, positions, width, total, top);
    return (int)cudaGetLastError();
}
extern "C" int wk_launch_scatter_routed_rows(float *dst, const float *src, const int *positions, int width, int rows, void *stream) {
    if (width <= 0 || rows <= 0) return (int)cudaErrorInvalidValue;
    const int total = width * rows;
    wk_scatter_routed_rows<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dst, src, positions, width, total);
    return (int)cudaGetLastError();
}

// ---- 通用行搬运 / 动态分组卷积（DFlash2 草稿模型用） -----------------------
// 行搬运：把 `rows` 行（每行 `width` 个 f32）从连续源写到目标每行跨距
// `dst_stride` 的位置（特征拼接：把一层 residual 写进 [rows][taps*d] 的一列）。
static __global__ void wk_copy_rows_strided_kernel(float *__restrict__ dst, const float *__restrict__ src,
                                                   int rows, int width, int dst_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * width;
    if (i >= total) return;
    const int r = i / width, c = i % width;
    dst[(size_t)r * dst_stride + c] = src[i];
}
extern "C" int wk_launch_copy_rows_strided(float *dst, const float *src, int rows, int width,
                                           int dst_stride, void *stream_v) {
    if (rows <= 0 || width <= 0) return (int)cudaSuccess;
    const int total = rows * width;
    wk_copy_rows_strided_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream_v>>>(
        dst, src, rows, width, dst_stride);
    return (int)cudaGetLastError();
}

// 环形写：`src` 连续 `rows` 行写到 `dst` 环（`cap` 行）的 `pos % cap` 起。
static __global__ void wk_ring_write_kernel(float *__restrict__ dst, const float *__restrict__ src,
                                            int pos, int rows, int width, int cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * width;
    if (i >= total) return;
    const int r = i / width, c = i % width;
    const int slot = (pos + r) % cap;
    dst[(size_t)slot * width + c] = src[i];
}
extern "C" int wk_launch_ring_write(float *dst, const float *src, int pos, int rows,
                                    int width, int cap, void *stream_v) {
    if (rows <= 0 || width <= 0 || cap <= 0) return (int)cudaSuccess;
    const int total = rows * width;
    wk_ring_write_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream_v>>>(
        dst, src, pos, rows, width, cap);
    return (int)cudaGetLastError();
}

// 动态分组 token 卷积（DFlash2 `build_dflash2_conv` 的逐元素形式）：
//   out[p, c] = Σ_{tap=0..min(kernel-1, p)} ( coeff[p, side, tap, c/group_size]
//                                            + base[side, tap, c] ) * hidden[p - tap, c]
// coeff 每 token 一段 `2*kernel*groups`（布局 [side][tap][group]），base 为
// [side][tap][hidden]。
static __global__ void wk_token_conv_kernel(float *__restrict__ out, const float *__restrict__ hidden,
                                            const float *__restrict__ coeff, const float *__restrict__ base,
                                            int rows, int hidden_size, int kernel, int groups, int side) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (c >= hidden_size || p >= rows) return;
    const int group_size = hidden_size / groups;
    const int g = c / group_size;
    const int per_tok = 2 * kernel * groups;
    const int coeff_off = p * per_tok + side * kernel * groups + g;
    const float *hrow = hidden + (size_t)p * hidden_size + c;
    const float *brow = base + (size_t)side * kernel * hidden_size + c;
    float acc = 0.0f;
    const int taps = min(kernel, p + 1);
    for (int tap = 0; tap < taps; ++tap) {
        const float w = coeff[coeff_off + tap * groups] + brow[(size_t)tap * hidden_size];
        acc = __fadd_rn(acc, __fmul_rn(w, hrow[-(size_t)tap * hidden_size]));
    }
    out[(size_t)p * hidden_size + c] = acc;
}
extern "C" int wk_launch_token_conv(float *out, const float *hidden, const float *coeff,
                                    const float *base, int rows, int hidden_size, int kernel,
                                    int groups, int side, void *stream_v) {
    if (rows <= 0 || hidden_size <= 0 || kernel <= 0 || groups <= 0) return (int)cudaSuccess;
    dim3 grid((hidden_size + 255) / 256, rows);
    wk_token_conv_kernel<<<grid, 256, 0, (cudaStream_t)stream_v>>>(
        out, hidden, coeff, base, rows, hidden_size, kernel, groups, side);
    return (int)cudaGetLastError();
}
