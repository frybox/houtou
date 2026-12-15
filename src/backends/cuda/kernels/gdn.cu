// Gated Delta Net state machine on the device: the per-token delta-rule state
// update (`gdnStep`) and the per-token beta/gamma derivation (`gdnGamma`).
//
// WHY THESE ARE THE ONLY KERNELS WITH A WRITTEN-OUT ACCUMULATION CONTRACT
// ----------------------------------------------------------------------
// The GDN state is a 128x128 matrix that is carried across tokens: whatever
// error one step leaves behind is the STARTING POINT of the next one, and the
// model runs thousands of steps.  Every other kernel in this backend is
// pointwise or a norm, where an error stays inside one token.  So this file is
// held to a stricter bar than the rest: the accumulation ORDER is specified
// here and checked against the CPU reference, not left to the scheduler.
//
// The CPU reference is `gdnFused` in src/engine.zig (the fast path, vd == 128).
// It is a TWO-PASS algorithm, and so is this kernel:
//
//   Pass 1 (read-only over the state): km += S[i] * k[i], accumulated in
//           registers over i; the decay is applied at STORE time.
//           Concretely:  acc[j] = sum_i S[i][j]*k[i];  km[j] = acc[j]*gamma.
//   delta = beta * (v - km)                        (pointwise)
//   Pass 2: S[i][j] = S[i][j]*gamma + k[i]*delta[j];  out[j] += S[i][j]*q[i]
//           out is accumulated over i in the same i order as pass 1.
//
// Both sums are over i = 0..kd-1 IN ORDER, per output column j.  The CPU does
// them as 4 independent @Vector(32) lanes with the loop over i outermost, so
// element j of the sum sees i in increasing order and no reassociation happens
// either side.  This kernel reproduces that literally: one thread per output
// column j, sequential loop over i.
//
// WHY ONE THREAD PER COLUMN AND NOT A REDUCTION: a reduction over i would sum
// in a tree (or in warp-shuffle order), which changes the result in the last
// few ULPs.  Those ULPs are then amplified by the state carry.  Columns are
// independent (column j of pass 1/2 only ever touches column j of S), so
// "one thread per column, loop over rows" is both the CPU order and fully
// parallel.  128 columns per head = 4 warps, which is small, but this kernel
// runs once per value head per token (16-48 launches of 128 threads for the
// 0.8B) and its cost is dominated by the 64 KB state read, not by occupancy.
//
// BIT-EXACTNESS: NOT claimed, and not achievable in general -- nvcc contracts
// `a*b + c` into an FMA by default while the CPU emits separate mul and add
// (Zig does not fuse across statements), so each accumulation step differs by
// up to half an ULP.  The measured divergence is in the header of the test
// harness (tools/verify_cuda_slots, run by hand); one step is ~1e-7 relative
// per element, and it does NOT grow without bound over a long run because the
// delta rule contracts (gamma < 1 multiplies the carried state every token).
// What IS guaranteed: the loop order and therefore the error BOUND.

#include <cuda_runtime.h>
#include <math_constants.h>

#define WK_GDN_THREADS 128

// One block per value head; thread j owns output column j of the 128x128 state.
//
// `d_state` is the [kd, vd] slice for this head. kd == vd == 128 for every
// Qwen3.5 variant (asserted host-side), so the grid is (128) threads and each
// thread walks its own column, both passes.
__global__ void wk_gdn_step_kernel(
    float *__restrict__ d_state,
    const float *__restrict__ d_k,
    const float *__restrict__ d_v,
    const float *__restrict__ d_q,
    float *__restrict__ d_km,
    float *__restrict__ d_delta,
    float *__restrict__ d_out,
    float gamma, float beta, int vd)
{
    const int j = threadIdx.x;
    if (j >= vd) return;

    // Pass 1: rate read-only sweep, mirroring engine.zig gdnFused's first loop.
    // A plain `acc += S*k` would let nvcc contract to FMA; `__fmul_rn` +
    // `__fadd_rn` pin it to the CPU's separate mul/add so the only difference
    // left is the value of the operands.  This is the one place worth the
    // intrinsics: it is 128 sequential dependent adds, the longest reduction in
    // the whole model.
    float acc = 0.0f;
    for (int i = 0; i < vd; ++i) {
        const float s = d_state[(size_t)i * vd + j];
        acc = __fadd_rn(acc, __fmul_rn(s, d_k[i]));
    }
    const float km = __fmul_rn(acc, gamma);
    d_km[j] = km;

    // delta = beta * (v - km)
    const float delta = __fmul_rn(__fsub_rn(d_v[j], km), beta);
    d_delta[j] = delta;

    // Pass 2: rewrite the column with the decayed value plus the outer-product
    // update, and accumulate S^T q in the same i order.
    float out = 0.0f;
    for (int i = 0; i < vd; ++i) {
        const size_t idx = (size_t)i * vd + j;
        const float r = __fadd_rn(__fmul_rn(d_state[idx], gamma), __fmul_rn(d_k[i], delta));
        d_state[idx] = r;
        out = __fadd_rn(out, __fmul_rn(r, d_q[i]));
    }
    d_out[j] = out;
}

// Batched form: one block per value head, same one-thread-per-column mapping
// and the SAME accumulation statements as `wk_gdn_step_kernel` above (the
// __fmul_rn/__fadd_rn pinning is repeated verbatim, not factored behind a
// helper, so that a diff of the two bodies stays a line-by-line read).
//
// Every operand is a strided base: head h reads
//   d_state + h*state_stride, d_v/d_km/d_delta/d_out + h*vd,
//   d_k/d_q at kv head (h % nk) * kd, and its own gamma[h] / beta[h].
// Rows do not overlap (`state_stride` is kd*vd per head; each block only ever
// touches its own head's state block and its own vd-wide scratch slice), so
// `heads` blocks in parallel are race-free -- which is exactly why km/delta had
// to stop being single shared vd-float buffers (heads blocks writing one slice
// would be a silent wrong answer, not a crash).
extern "C" __global__ void wk_gdn_step_rows_kernel(
    float *__restrict__ d_state, int state_stride,
    const float *__restrict__ d_k, int k_stride,
    const float *__restrict__ d_v, int v_stride,
    const float *__restrict__ d_q, int q_stride,
    float *__restrict__ d_km, float *__restrict__ d_delta,
    float *__restrict__ d_out,
    const float *__restrict__ d_gamma, const float *__restrict__ d_beta,
    int nk, int kd, int vd)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= vd) return;

    const int kh = h % nk;
    const float gamma = d_gamma[h];
    const float beta = d_beta[h];
    const float *__restrict__ k_h = d_k + (size_t)kh * k_stride;
    const float *__restrict__ q_h = d_q + (size_t)kh * q_stride;
    const float *__restrict__ v_h = d_v + (size_t)h * v_stride;
    float *__restrict__ state = d_state + (size_t)h * state_stride;
    float *__restrict__ km_p = d_km + (size_t)h * vd;
    float *__restrict__ delta_p = d_delta + (size_t)h * vd;
    float *__restrict__ out_p = d_out + (size_t)h * vd;

    // Pass 1: read-only sweep.  Same intrinsics, same order as the single-row
    // kernel (see the contract at the top of this file).
    float acc = 0.0f;
    for (int i = 0; i < kd; ++i) {
        const float s = state[(size_t)i * vd + j];
        acc = __fadd_rn(acc, __fmul_rn(s, k_h[i]));
    }
    const float km = __fmul_rn(acc, gamma);
    km_p[j] = km;

    // delta = beta * (v - km)
    const float delta = __fmul_rn(__fsub_rn(v_h[j], km), beta);
    delta_p[j] = delta;

    // Pass 2: rewrite the column, accumulate S^T q in the same i order.
    float out = 0.0f;
    for (int i = 0; i < kd; ++i) {
        const size_t idx = (size_t)i * vd + j;
        const float r = __fadd_rn(__fmul_rn(state[idx], gamma), __fmul_rn(k_h[i], delta));
        state[idx] = r;
        out = __fadd_rn(out, __fmul_rn(r, q_h[i]));
    }
    out_p[j] = out;
}

// beta = sigmoid(b) in place; gamma = exp(A * softplus(a + dt_bias)).
//
// Mirrors elementwise.zig `gdnGammaKernel`, including softplus's branch:
//   softplus(x) = x > 20 ? x : log1p(exp(x))
// and `sigmoid(x) = 1/(1+exp(-x))` exactly as `elementwise.sigmoid` spells it,
// so the only divergence is expf/log1pf accuracy (see the note on
// `wk_launch_gdn_gamma` below).
__device__ __forceinline__ float wk_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

extern "C" __global__ void wk_gdn_gamma_kernel(
    const float *__restrict__ d_a_raw,
    float *__restrict__ d_b_raw,
    const float *__restrict__ d_ssm_a,
    const float *__restrict__ d_dt_bias,
    float *__restrict__ d_gamma,
    int nv)
{
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= nv) return;
    // sigmoid(b) written back into b_raw, exactly like the CPU version.
    d_b_raw[h] = 1.0f / (1.0f + expf(-d_b_raw[h]));
    const float g = d_ssm_a[h] * wk_softplus(d_a_raw[h] + d_dt_bias[h]);
    d_gamma[h] = expf(g);
}

extern "C" int wk_launch_gdn_step(float *d_state, const float *d_k,
                                   const float *d_v, const float *d_q,
                                   float *d_km, float *d_delta, float *d_out,
                                   float gamma, float beta, int vd,
                                   void *stream)
{
    if (vd != 128) {
        // The vtable passes vd from the model config.  Every Qwen3.5 variant is
        // 128; the CPU `gdnFused` has a four-kernel fallback for anything else,
        // and the Zig side routes to it, so reaching here means the caller did
        // not check.  Refuse rather than launch a kernel that would read OOB.
        return cudaErrorInvalidValue;
    }
    wk_gdn_step_kernel<<<1, WK_GDN_THREADS, 0, (cudaStream_t)stream>>>(
        d_state, d_k, d_v, d_q, d_km, d_delta, d_out, gamma, beta, vd);
    return (int)cudaGetLastError();
}

// 单行 decode 的状态更新用列并行、状态常驻寄存器的内核（与短批次 verify
// 同一个 `wk_gdn_verify_columns`，只是 rows=1、不写快照）：每 head 拆成 4 个
// 32-thread block，192 个 block 铺到全部 SM 上，并且 state 只读一次写一次
// （原内核 pass1/pass2 各读一遍，单 token 多 1/3 状态流量）。
__global__ void wk_gdn_verify_columns(
    float *__restrict__ d_state, int state_stride,
    const float *__restrict__ d_k, int k_stride,
    const float *__restrict__ d_v, int v_stride,
    const float *__restrict__ d_q, int q_stride,
    float *__restrict__ d_km, int km_stride,
    float *__restrict__ d_delta, int delta_stride,
    float *__restrict__ d_out, int out_stride,
    const float *__restrict__ d_gamma, int gamma_stride,
    const float *__restrict__ d_beta, int beta_stride,
    float *__restrict__ d_snap, int nsnap,
    int nk, int rows);

extern "C" int wk_launch_gdn_step_rows(float *d_state, int state_stride,
                                        const float *d_k, int k_stride,
                                        const float *d_v, int v_stride,
                                        const float *d_q, int q_stride,
                                        float *d_km, float *d_delta,
                                        float *d_out,
                                        const float *d_gamma,
                                        const float *d_beta,
                                        int heads, int nk, int kd, int vd,
                                        void *stream)
{
    // Same shape gate as the single-row launcher: the kernel is written for the
    // 128-wide fast path only.  A zero/negative head count launches nothing
    // (the empty batch is not an error).
    if (heads <= 0) return (int)cudaSuccess;
    if (vd != 128 || kd != 128) return cudaErrorInvalidValue;
    if (nk <= 0) return cudaErrorInvalidValue;
    // The kv-head index the kernel computes must land inside the caller's row
    // array; nk > heads would make `h % nk` a head the caller never addressed.
    if (nk > heads) return cudaErrorInvalidValue;
    wk_gdn_verify_columns<<<dim3(4, heads), 32, 0, (cudaStream_t)stream>>>(
        d_state, state_stride, d_k, k_stride, d_v, v_stride, d_q, q_stride,
        d_km, heads * vd, d_delta, heads * vd, d_out, heads * vd,
        d_gamma, heads, d_beta, heads, nullptr, 0, nk, 1);
    return (int)cudaGetLastError();
}

// Chunk form: one block per value head, and the per-token loop runs INSIDE the
// kernel instead of once per launch.
//
// The steps are sequential by construction (`state` is the recurrence), so this
// buys no parallelism over `wk_gdn_step_rows_kernel` -- it buys the launch.
// A 525-token prefill used to issue 525 launches per GDN layer (10,500 total at
// 48 layers); each ran ~4 us of work but the host could not submit them faster
// than ~57 us apart, so 641 ms of a 1752 ms prefill was the host, not the GPU.
// Removing the loop entirely (measurement only, wrong results) took prefill
// 299 -> 453 tok/s, i.e. the whole overhead was ~594 ms.
//
// Everything below is `wk_gdn_step_rows_kernel`'s body verbatim -- same
// intrinsics, same i-order, same pass structure -- with the token index `t`
// advancing every strided base by one row.  The only edits are the loop and the
// per-row pointer bumps, which is what keeps the two versions comparable
// line by line.
__global__ void wk_gdn_step_rows_chunk_kernel(
    float *__restrict__ d_state, int state_stride,
    const float *__restrict__ d_k, int k_stride,
    const float *__restrict__ d_v, int v_stride,
    const float *__restrict__ d_q, int q_stride,
    float *__restrict__ d_km, int km_stride,
    float *__restrict__ d_delta, int delta_stride,
    float *__restrict__ d_out, int out_stride,
    const float *__restrict__ d_gamma, int gamma_stride,
    const float *__restrict__ d_beta, int beta_stride,
    float *__restrict__ d_snap, int nsnap,
    int nk, int kd, int vd, int rows)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= vd) return;

    const int kh = h % nk;
    // Per-head bases that do NOT move with the token.
    float *__restrict__ state = d_state + (size_t)h * state_stride;
    // 快照布局与 `d_state` 相同：`[heads][kd][vd]`，槽 t 是"跑完第 t+1 行之后"
    // 的整份状态。 `d_snap` 为 null 或 `nsnap == 0` 时完全不写。
    float *__restrict__ snap_h = d_snap ? (d_snap + (size_t)h * state_stride) : nullptr;
    const int heads = gridDim.x;
    const float *__restrict__ k_h0 = d_k + (size_t)kh * kd;
    const float *__restrict__ q_h0 = d_q + (size_t)kh * kd;

    for (int t = 0; t < rows; ++t) {
        const float gamma = d_gamma[(size_t)t * gamma_stride + h];
        const float beta = d_beta[(size_t)t * beta_stride + h];
        const float *__restrict__ k_h = k_h0 + (size_t)t * k_stride;
        const float *__restrict__ q_h = q_h0 + (size_t)t * q_stride;
        const float *__restrict__ v_h = d_v + (size_t)t * v_stride + (size_t)h * vd;
        float *__restrict__ km_p = d_km + (size_t)t * km_stride + (size_t)h * vd;
        float *__restrict__ delta_p = d_delta + (size_t)t * delta_stride + (size_t)h * vd;
        float *__restrict__ out_p = d_out + (size_t)t * out_stride + (size_t)h * vd;

        // Pass 1: read-only sweep.
        float acc = 0.0f;
        for (int i = 0; i < kd; ++i) {
            const float s = state[(size_t)i * vd + j];
            acc = __fadd_rn(acc, __fmul_rn(s, k_h[i]));
        }
        const float km = __fmul_rn(acc, gamma);
        km_p[j] = km;

        // delta = beta * (v - km)
        const float delta = __fmul_rn(__fsub_rn(v_h[j], km), beta);
        delta_p[j] = delta;

        // Pass 2: rewrite the column, accumulate S^T q in the same i order.
        float out = 0.0f;
        for (int i = 0; i < kd; ++i) {
            const size_t idx = (size_t)i * vd + j;
            const float r = __fadd_rn(__fmul_rn(state[idx], gamma), __fmul_rn(k_h[i], delta));
            state[idx] = r;
            out = __fadd_rn(out, __fmul_rn(r, q_h[i]));
        }
        out_p[j] = out;

        // 快照：这一行跑完后的整份状态写进槽 t。 `state` 在这一行已被
        // Pass 2 全部写完（每个线程写自己那一列 j 的全部 kd 行），但其它
        // 线程的列未必完成，所以拷之前要同步一次。
        if (snap_h != nullptr && t < nsnap) {
            __syncthreads();
            float *__restrict__ slot = snap_h + (size_t)t * heads * state_stride;
            for (int i = 0; i < kd; ++i) {
                slot[(size_t)i * vd + j] = state[(size_t)i * vd + j];
            }
            __syncthreads();
        }
    }
}

extern "C" int wk_launch_gdn_step_rows_chunk(float *d_state, int state_stride,
                                              const float *d_k, int k_stride,
                                              const float *d_v, int v_stride,
                                              const float *d_q, int q_stride,
                                              float *d_km, int km_stride,
                                              float *d_delta, int delta_stride,
                                              float *d_out, int out_stride,
                                              const float *d_gamma, int gamma_stride,
                                              const float *d_beta, int beta_stride,
                                              int heads, int nk, int kd, int vd,
                                              int rows, void *stream)
{
    // Same shape gate as the per-row launcher: 128-wide fast path only, and a
    // zero/negative head count or row count launches nothing (an empty batch is
    // not an error).
    if (heads <= 0 || rows <= 0) return (int)cudaSuccess;
    if (vd != 128 || kd != 128) return cudaErrorInvalidValue;
    if (nk <= 0) return cudaErrorInvalidValue;
    if (nk > heads) return cudaErrorInvalidValue;
    wk_gdn_step_rows_chunk_kernel<<<heads, WK_GDN_THREADS, 0, (cudaStream_t)stream>>>(
        d_state, state_stride, d_k, k_stride, d_v, v_stride, d_q, q_stride,
        d_km, km_stride, d_delta, delta_stride, d_out, out_stride,
        d_gamma, gamma_stride, d_beta, beta_stride, nullptr, 0, nk, kd, vd, rows);
    return (int)cudaGetLastError();
}

// 每个线程独立负责一列状态，把 128 个分量留在寄存器中，
// 在处理短批次时逐行写出所需的前缀快照。
__global__ void wk_gdn_verify_columns(
    float *__restrict__ d_state, int state_stride,
    const float *__restrict__ d_k, int k_stride,
    const float *__restrict__ d_v, int v_stride,
    const float *__restrict__ d_q, int q_stride,
    float *__restrict__ d_km, int km_stride,
    float *__restrict__ d_delta, int delta_stride,
    float *__restrict__ d_out, int out_stride,
    const float *__restrict__ d_gamma, int gamma_stride,
    const float *__restrict__ d_beta, int beta_stride,
    float *__restrict__ d_snap, int nsnap,
    int nk, int rows)
{
    const int h = blockIdx.y, j = 32 * blockIdx.x + threadIdx.x;
    float *column = d_state + (size_t)h * state_stride + j;
    float state[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) state[i] = column[128 * i];
    for (int t = 0; t < rows; ++t) {
        const float *k = d_k + (size_t)t * k_stride + (h % nk) * 128;
        const float *q = d_q + (size_t)t * q_stride + (h % nk) * 128;
        const float gamma = d_gamma[(size_t)t * gamma_stride + h];
        const float beta = d_beta[(size_t)t * beta_stride + h];
        const int idx = h * 128 + j;
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 128; ++i) acc = __fadd_rn(acc, __fmul_rn(state[i], k[i]));
        const float km = __fmul_rn(acc, gamma);
        const float delta = __fmul_rn(__fsub_rn(d_v[(size_t)t * v_stride + idx], km), beta);
        d_km[(size_t)t * km_stride + idx] = km;
        d_delta[(size_t)t * delta_stride + idx] = delta;
        float out = 0.0f;
#pragma unroll
        for (int i = 0; i < 128; ++i) {
            state[i] = __fadd_rn(__fmul_rn(state[i], gamma), __fmul_rn(k[i], delta));
            out = __fadd_rn(out, __fmul_rn(state[i], q[i]));
        }
        d_out[(size_t)t * out_stride + idx] = out;
        if (t < nsnap) {
            float *dst = d_snap + ((size_t)t * gridDim.y + h) * state_stride + j;
#pragma unroll
            for (int i = 0; i < 128; ++i) dst[128 * i] = state[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 128; ++i) column[128 * i] = state[i];
}

// 与上面同一个内核，额外把每行结束后的状态写进 `d_snap` 的第 t 个槽
// （`d_snap` 是 `nsnap * heads * kd * vd`）。推测解码的回滚靠它把"重跑 rows
// 行递推"换成"改一个索引"。`d_snap == nullptr` 或 `nsnap == 0` 时行为与上一个
// launcher 完全一致。
extern "C" int wk_launch_gdn_step_rows_snap(float *d_state, int state_stride,
                                             const float *d_k, int k_stride,
                                             const float *d_v, int v_stride,
                                             const float *d_q, int q_stride,
                                             float *d_km, int km_stride,
                                             float *d_delta, int delta_stride,
                                             float *d_out, int out_stride,
                                             const float *d_gamma, int gamma_stride,
                                             const float *d_beta, int beta_stride,
                                             float *d_snap, int nsnap,
                                             int heads, int nk, int kd, int vd,
                                             int rows, void *stream)
{
    if (heads <= 0 || rows <= 0) return (int)cudaSuccess;
    if (vd != 128 || kd != 128) return cudaErrorInvalidValue;
    if (nk <= 0 || nk > heads) return cudaErrorInvalidValue;
    // 一个 warp 负责 32 列。短批次验证期间把各列保存在寄存器里，
    // 沿用普通解码的规约顺序，在每个前缀末尾直接写出快照。
    if (rows <= 4 && d_snap && nsnap > 0) {
        wk_gdn_verify_columns<<<dim3(4, heads), 32, 0, (cudaStream_t)stream>>>(
            d_state, state_stride, d_k, k_stride, d_v, v_stride, d_q, q_stride,
            d_km, km_stride, d_delta, delta_stride, d_out, out_stride,
            d_gamma, gamma_stride, d_beta, beta_stride, d_snap, nsnap, nk, rows);
        return (int)cudaGetLastError();
    }
    wk_gdn_step_rows_chunk_kernel<<<heads, WK_GDN_THREADS, 0, (cudaStream_t)stream>>>(
        d_state, state_stride, d_k, k_stride, d_v, v_stride, d_q, q_stride,
        d_km, km_stride, d_delta, delta_stride, d_out, out_stride,
        d_gamma, gamma_stride, d_beta, beta_stride,
        (d_snap != nullptr && nsnap > 0) ? d_snap : nullptr,
        (d_snap != nullptr && nsnap > 0) ? nsnap : 0,
        nk, kd, vd, rows);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_gdn_gamma(const float *d_a_raw, float *d_b_raw,
                                    const float *d_ssm_a,
                                    const float *d_dt_bias, float *d_gamma,
                                    int nv, void *stream)
{
    if (nv <= 0) return (int)cudaSuccess;
    const int threads = 32;
    const int blocks = (nv + threads - 1) / threads;
    wk_gdn_gamma_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        d_a_raw, d_b_raw, d_ssm_a, d_dt_bias, d_gamma, nv);
    return (int)cudaGetLastError();
}

// `tokens` tokens' worth of gamma/beta in ONE launch.  Token t reads its own
// `nv`-wide a/b slices (`a_stride`/`b_stride` floats apart) and writes its own
// `gamma_stride`-apart gamma row; `d_ssm_a`/`d_dt_bias` are per-head model
// weights shared by every token.  Per token the arithmetic is identical to the
// single-token launcher, so a prefill chunk replaces `tokens` launches.
__global__ void wk_gdn_gamma_rows_kernel(
    const float *__restrict__ d_a_raw, float *__restrict__ d_b_raw,
    const float *__restrict__ d_ssm_a, const float *__restrict__ d_dt_bias,
    float *__restrict__ d_gamma, int nv, int a_stride, int b_stride,
    int gamma_stride)
{
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (h >= nv) return;
    const int a_off = t * a_stride + h;
    const int b_off = t * b_stride + h;
    // sigmoid(b) written back into b_raw, exactly like the CPU version.
    d_b_raw[b_off] = 1.0f / (1.0f + expf(-d_b_raw[b_off]));
    const float g = d_ssm_a[h] * wk_softplus(d_a_raw[a_off] + d_dt_bias[h]);
    d_gamma[t * gamma_stride + h] = expf(g);
}

extern "C" int wk_launch_gdn_gamma_rows(const float *d_a_raw, float *d_b_raw,
                                         const float *d_ssm_a,
                                         const float *d_dt_bias, float *d_gamma,
                                         int nv, int tokens, int a_stride,
                                         int b_stride, int gamma_stride,
                                         void *stream)
{
    if (nv <= 0 || tokens <= 0) return (int)cudaSuccess;
    if (a_stride < nv || b_stride < nv || gamma_stride < nv)
        return (int)cudaErrorInvalidValue;
    const int threads = 32;
    const dim3 blocks((unsigned)((nv + threads - 1) / threads), (unsigned)tokens);
    wk_gdn_gamma_rows_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        d_a_raw, d_b_raw, d_ssm_a, d_dt_bias, d_gamma, nv, a_stride, b_stride,
        gamma_stride);
    return (int)cudaGetLastError();
}

// ===========================================================================
// Chunked GDN state update via the WY / UT transform.
//
// WHY: `wk_gdn_step_rows_chunk_kernel` above carries the recurrence one token
// at a time, so its two i-loops run 2*rows times per thread and its only
// parallelism is (head, column) = 48 x 128 = 6144 threads.  On the 27B that is
// 2.6% of the box's 233k thread slots, and the per-thread `acc` chain is a
// serial dependency on a 4-cycle-latency FADD, so the latency is exposed rather
// than hidden.  Measured: 1.94 ms per GDN layer x 48 layers = 93 ms of a 419 ms
// 525-token prefill, i.e. 22% of prefill, while the same ablation on llama.cpp
// puts its GDN at ~0.  That single op was the whole prefill gap.
//
// Every per-token step is `state <- state*gamma + k (x) delta` with `delta`
// depending on the state, so the t axis cannot simply be parallelised -- the
// recurrence is gated, hence non-linear.  What CAN be relaxed is its DEPTH:
// over a block of C tokens the update is affine in the C deltas,
//
//   delta_r = beta_r (v_r - g_r k_r^T S_prev) - sum_{u<r} A[r][u] delta_u,
//   A[r][u] = beta_r (g_r/g_u)(k_r . k_u)   (strict lower triangular),
//   g_r     = prod_{u<=r} gamma_u,
//
// so the C equations are one triangular solve and only the BLOCK boundary stays
// serial: rows/C steps instead of rows (525 -> 66 at C=8).
//
// PARALLEL AXIS: the state is [kd][vd] and every value column j is completely
// independent -- column j of the state is only ever touched by column j of v,
// km, delta and out -- so the value axis is sliced into V columns and the grid
// becomes heads * (vd/V) = 96 blocks (V=64) instead of 48.  That is the same
// split llama.cpp's gated-delta-net-mma.cu makes (`slice32` for a 48-head
// model).  Slicing t instead would not work: the block boundary in t IS the
// sequential part.
//
// C=8 / V=64 / 1024 threads came out of a sweep over (C, V, threads) on the
// device: 1.44 ms/call at rows=525 against 3.53 for the per-token kernel (2.45x),
// and 2.78 against 10.84 at rows=1024 (3.9x).  Small C wins because the solve's
// serial prologue is C steps long; V=64 wins over 32 and over 128; the whole
// block fits in one wave of 1024 threads, and the long dots are the only thing
// each thread does inside a row, so buying width there pays for itself.
//
// CORRECTNESS: this is an ALGEBRAIC IDENTITY, not an approximation, and it was
// checked numerically twice before it went into the tree --
//   1. an f64 reference of the block form against the literal per-token loop
//      agrees to 1e-7 relative on state, km, delta and out for C = 8/16/32 at
//      rows = 525;
//   2. the kernel against `wk_launch_gdn_step_rows_chunk` on the device:
//      out 3.3e-07, state 1.6e-07, delta 6.9e-08, km 1.8e-06 relative.
// The identity is exact because the decay factors telescope: gamma_r*g_{r-1} =
// g_r and gamma_r*(g_{r-1}/g_u) = g_r/g_u.
//
// `km` deserves a note: it is gamma_r * k_r^T S_{r-1} with S_{r-1} the state
// AFTER rows 0..r-1 of this block, not g_r * k_r^T S_prev.  Instead of summing
// the extra A-term explicitly the kernel uses km_r = v_r - delta_r / beta_r,
// which is the same quantity by the definition of delta.  This is the only
// place the two forms differ and the f64 harness is what caught it: the first
// version was exact on row 0 of every block and wrong from row 1 on.
//
// NOT bit-identical to the per-token kernel: the arithmetic is reassociated
// (products against S_prev are hoisted out of the t loop, and the solve order
// is triangular).  That is the same trade llama.cpp makes; the CPU oracle in
// src/engine.zig stays the per-token form, so the two implementations agree to
// f32 rounding rather than to the last bit.  `wk_launch_gdn_step_rows_chunk`
// stays in the file as that reference.
#define WK_GDN_BLK 8       // tokens per block (C)
#define WK_GDN_V   64      // value columns per block
#define WK_GDN_WY_THREADS 1024

__global__ __launch_bounds__(WK_GDN_WY_THREADS) void wk_gdn_step_wy_kernel(
    float *__restrict__ d_state, int state_stride,
    const float *__restrict__ d_k, int k_stride,
    const float *__restrict__ d_v, int v_stride,
    const float *__restrict__ d_q, int q_stride,
    float *__restrict__ d_km, int km_stride,
    float *__restrict__ d_delta, int delta_stride,
    float *__restrict__ d_out, int out_stride,
    const float *__restrict__ d_gamma, int gamma_stride,
    const float *__restrict__ d_beta, int beta_stride,
    int nk, int kd, int vd, int rows)
{
    constexpr int C = WK_GDN_BLK, V = WK_GDN_V, THR = WK_GDN_WY_THREADS;
    extern __shared__ float sh[];
    float *s_state = sh;                        // kd*V   this slice's state columns
    float *s_k     = s_state + (size_t)kd * V;  // C*kd
    float *s_q     = s_k + (size_t)C * kd;      // C*kd
    float *s_gram  = s_q + (size_t)C * kd;      // C*C    K K^T
    float *s_qk    = s_gram + C * C;            // C*C    Q K^T
    float *s_dlt   = s_qk + C * C;              // C*V
    float *s_gamma = s_dlt + (size_t)C * V;     // C
    float *s_beta  = s_gamma + C;               // C
    float *s_g     = s_beta + C;                // C      decay from block start

    const int slices = vd / V;
    const int h  = blockIdx.x / slices;
    const int v0 = (blockIdx.x % slices) * V;
    const int tid = threadIdx.x;
    const int kh = h % nk;
    float *__restrict__ state = d_state + (size_t)h * state_stride + v0;

    // Stage this slice's state columns once; the whole block then works out of
    // shared.  Rows are `vd` apart in the caller's [kd][vd] layout.
    for (int i = tid; i < kd * V; i += THR) {
        const int di = i / V, j = i % V;
        s_state[i] = state[(size_t)di * vd + j];
    }
    __syncthreads();

    for (int t0 = 0; t0 < rows; t0 += C) {
        const int n = min(C, rows - t0);

        // ---- this block's k/q rows and gamma/beta -------------------------
        for (int i = tid; i < n * kd; i += THR) {
            const int t = i / kd, d = i % kd;
            s_k[i] = d_k[(size_t)(t0 + t) * k_stride + (size_t)kh * kd + d];
            s_q[i] = d_q[(size_t)(t0 + t) * q_stride + (size_t)kh * kd + d];
        }
        if (tid < n) {
            s_gamma[tid] = d_gamma[(size_t)(t0 + tid) * gamma_stride + h];
            s_beta[tid]  = d_beta[(size_t)(t0 + tid) * beta_stride + h];
        }
        __syncthreads();

        // ---- prefix decay g_r = prod_{u<=r} gamma_u (C <= 8 serial steps) --
        if (tid == 0) {
            float run = 1.0f;
            for (int r = 0; r < n; ++r) { run *= s_gamma[r]; s_g[r] = run; }
        }
        __syncthreads();

        // ---- Gram matrices: K K^T and Q K^T (C x C each, kd-long dots) ----
        // These do not depend on the V slice, so the slices of a head
        // recompute them; at 2*C*C*kd dots that is 2k FMA per block, far below
        // the state update it feeds, and it keeps the slices independent.
        for (int i = tid; i < 2 * n * n; i += THR) {
            const bool is_q = (i >= n * n);
            const int base = is_q ? i - n * n : i;
            const int r = base / n, u = base % n;
            const float *a = (is_q ? s_q : s_k) + (size_t)r * kd;
            const float *b = s_k + (size_t)u * kd;
            float acc = 0.0f;
            for (int d = 0; d < kd; ++d) acc = __fadd_rn(acc, __fmul_rn(a[d], b[d]));
            if (is_q) s_qk[base] = acc; else s_gram[base] = acc;
        }
        __syncthreads();

        // ---- forward substitution over C, then the per-column products ----
        // Row r depends on rows u<r only, so row r is one serial step; inside a
        // row the V columns and the kd-long state dot are fully parallel.
        for (int r = 0; r < n; ++r) {
            const float *kr = s_k + (size_t)r * kd;
            const float gr = s_g[r], br = s_beta[r];
            const size_t vo = (size_t)(t0 + r) * v_stride + (size_t)h * vd + v0;
            for (int j = tid; j < V; j += THR) {
                float ks = 0.0f;
                for (int d = 0; d < kd; ++d)
                    ks = __fadd_rn(ks, __fmul_rn(kr[d], s_state[(size_t)d * V + j]));
                const float vv = d_v[vo + j];
                float acc = __fmul_rn(__fsub_rn(vv, __fmul_rn(gr, ks)), br);
                for (int u = 0; u < r; ++u) {
                    const float a = __fmul_rn(__fmul_rn(br, __fdiv_rn(gr, s_g[u])), s_gram[(size_t)r * n + u]);
                    acc = __fsub_rn(acc, __fmul_rn(a, s_dlt[(size_t)u * V + j]));
                }
                s_dlt[(size_t)r * V + j] = acc;
                // km_r = v_r - delta_r / beta_r   (see the header note); km is
                // stored already decayed, like the per-token kernel.
                d_km[(size_t)(t0 + r) * km_stride + (size_t)h * vd + v0 + j] =
                    __fsub_rn(vv, __fdiv_rn(acc, br));
                d_delta[(size_t)(t0 + r) * delta_stride + (size_t)h * vd + v0 + j] = acc;
            }
            __syncthreads();
        }

        // ---- out_r = g_r (q_r^T S_prev) + sum_{u<=r} (g_r/g_u)(q_r.k_u) delta_u
        for (int i = tid; i < n * V; i += THR) {
            const int r = i / V, j = i % V;
            const float *qr = s_q + (size_t)r * kd;
            float acc = 0.0f;
            for (int d = 0; d < kd; ++d)
                acc = __fadd_rn(acc, __fmul_rn(qr[d], s_state[(size_t)d * V + j]));
            acc = __fmul_rn(s_g[r], acc);
            for (int u = 0; u <= r; ++u) {
                const float a = __fmul_rn(__fdiv_rn(s_g[r], s_g[u]), s_qk[(size_t)r * n + u]);
                acc = __fadd_rn(acc, __fmul_rn(a, s_dlt[(size_t)u * V + j]));
            }
            d_out[(size_t)(t0 + r) * out_stride + (size_t)h * vd + v0 + j] = acc;
        }
        __syncthreads();

        // ---- S' = g_last*S + sum_r (g_last/g_r) k_r delta_r^T -------------
        // Independent per (row, column), so the whole kd*V block is one
        // parallel sweep; only the sum over r is serial and it is C <= 8 long.
        const float glast = s_g[n - 1];
        const bool last = (t0 + C >= rows);
        for (int i = tid; i < kd * V; i += THR) {
            const int di = i / V, j = i % V;
            float acc = __fmul_rn(s_state[i], glast);
            for (int r = 0; r < n; ++r) {
                const float w = __fmul_rn(__fdiv_rn(glast, s_g[r]), s_k[(size_t)r * kd + di]);
                acc = __fadd_rn(acc, __fmul_rn(w, s_dlt[(size_t)r * V + j]));
            }
            s_state[i] = acc;
            if (last) state[(size_t)di * vd + j] = acc;
        }
        __syncthreads();
    }
}

// 8 个线程共同持有一列递归状态，连续处理整块提示词。
// K^T S 和 Q^T S 仅在组内规约，线程块之间无需交换状态。
// 每 block 64 线程（8 列）并限制 8 block/SM：128 线程/3 block 时每 SM 只有
// 12 warp，降到 64 线程 + __launch_bounds__(64,8) 变成 16 warp，实测
// rows=517 单层 409 -> 318 us（-22%）。
__global__ void __launch_bounds__(64, 8) wk_gdn_prefill_columns(
    float *__restrict__ d_state, int state_stride,
    const float *__restrict__ d_k, int k_stride,
    const float *__restrict__ d_v, int v_stride,
    const float *__restrict__ d_q, int q_stride,
    float *__restrict__ d_km, int km_stride,
    float *__restrict__ d_delta, int delta_stride,
    float *__restrict__ d_out, int out_stride,
    const float *__restrict__ d_gamma, int gamma_stride,
    const float *__restrict__ d_beta, int beta_stride,

    int nk, int rows)
{
    constexpr int lanes = 8, dims = 128 / lanes;
    const int h = blockIdx.y;
    const int j = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    float *col = d_state + (size_t)h * state_stride + j;
    float state[dims];
#pragma unroll
    for (int i = 0; i < dims; ++i) state[i] = col[(lane + i * lanes) * 128];
    for (int t = 0; t < rows; ++t) {
        const int offset = (h % nk) * 128 + lane;
        const float *key = d_k + (size_t)t * k_stride + offset;
        const float *query = d_q + (size_t)t * q_stride + offset;
        const int idx = h * 128 + j;
        const float decay = d_gamma[(size_t)t * gamma_stride + h];
        const float beta = d_beta[(size_t)t * beta_stride + h];
        const float value = d_v[(size_t)t * v_stride + idx];
        float dot = 0, out = 0;
        float k[dims], q[dims];
#pragma unroll
        for (int i = 0; i < dims; ++i) {
            k[i] = key[i * lanes];
            q[i] = query[i * lanes];
            dot = fmaf(k[i], state[i], dot);
        }
#pragma unroll
        for (int n = lanes / 2; n; n /= 2) dot += __shfl_xor_sync(~0u, dot, n, lanes);
        const float km = dot * decay;
        const float delta = (value - km) * beta;
#pragma unroll
        for (int i = 0; i < dims; ++i) {
            state[i] = fmaf(k[i], delta, decay * state[i]);
            out = fmaf(q[i], state[i], out);
        }
#pragma unroll
        for (int n = lanes / 2; n; n /= 2) out += __shfl_down_sync(~0u, out, n, lanes);
        if (lane == 0) {
            d_km[(size_t)t * km_stride + idx] = km;
            d_delta[(size_t)t * delta_stride + idx] = delta;
            d_out[(size_t)t * out_stride + idx] = out;
        }
    }
#pragma unroll
    for (int i = 0; i < dims; ++i) col[(lane + i * lanes) * 128] = state[i];
}

extern "C" int wk_launch_gdn_step_wy(float *d_state, int state_stride,
                                      const float *d_k, int k_stride,
                                      const float *d_v, int v_stride,
                                      const float *d_q, int q_stride,
                                      float *d_km, int km_stride,
                                      float *d_delta, int delta_stride,
                                      float *d_out, int out_stride,
                                      const float *d_gamma, int gamma_stride,
                                      const float *d_beta, int beta_stride,
                                      int heads, int nk, int kd, int vd,
                                      int rows, void *stream)
{
    if (kd == 128 && vd == 128 && nk > 0 && nk <= heads && heads > 0 && rows >= 32) {
        constexpr int threads = 64;
        wk_gdn_prefill_columns<<<dim3(128 * 8 / threads, heads), threads, 0, (cudaStream_t)stream>>>(
            d_state, state_stride, d_k, k_stride, d_v, v_stride, d_q, q_stride, d_km, km_stride,
            d_delta, delta_stride, d_out, out_stride, d_gamma, gamma_stride, d_beta, beta_stride, nk, rows);
        return cudaGetLastError();
    }
    constexpr int C = WK_GDN_BLK, V = WK_GDN_V;
    if (heads <= 0 || rows <= 0) return (int)cudaSuccess;
    // The kernel's fast path is the 128-wide k/q head this model family uses.
    if (kd != 128) return cudaErrorInvalidValue;
    // vd must split into whole V-column slices.
    if (vd % V != 0) return cudaErrorInvalidValue;
    if (nk <= 0 || nk > heads) return cudaErrorInvalidValue;
    const size_t shmem = ((size_t)kd * V               // state slice
                        + 2 * (size_t)C * kd           // k, q
                        + 2 * (size_t)C * C            // gram, qk
                        + (size_t)C * V                // deltas
                        + 3 * C) * sizeof(float);      // gamma, beta, g
    static bool attr_done = false;
    if (!attr_done) {
        // Dynamic shared above the 48 KB static limit needs the opt-in, and it
        // is per kernel instantiation, not per module.
        const cudaError_t st = cudaFuncSetAttribute(
            (const void *)wk_gdn_step_wy_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
        if (st != cudaSuccess) { (void)cudaGetLastError(); return (int)st; }
        attr_done = true;
    }
    const int blocks = heads * (vd / V);
    wk_gdn_step_wy_kernel<<<blocks, WK_GDN_WY_THREADS, shmem, (cudaStream_t)stream>>>(
        d_state, state_stride, d_k, k_stride, d_v, v_stride, d_q, q_stride,
        d_km, km_stride, d_delta, delta_stride, d_out, out_stride,
        d_gamma, gamma_stride, d_beta, beta_stride, nk, kd, vd, rows);
    return (int)cudaGetLastError();
}
