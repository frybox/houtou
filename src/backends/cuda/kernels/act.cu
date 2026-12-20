#include <math_constants.h>
// act.cu -- the activation slots (silu, mulSilu, mulSigmoid, swiglu, softmax)
// moved off the CPU in P2b batch 2, and the GDN causal convolution
// (convStep).
//
//   silu        x[i]  = x[i] / (1 + exp(-x[i]))
//   mulSilu     out[i] = out[i] * (g / (1 + exp(-g)))          (g = gate[i])
//   mulSigmoid  out[i] = out[i] * (1 / (1 + exp(-g)))
//   swiglu      gate[i] = silu(gate[i]) * up[i]
//   softmax     x[i]  = exp(x[i]-max) / sum(exp(x-max))        (whole slice)
//   convStep    y[i]  = silu(4-tap FIR over the per-channel history), then the
//                       history shifts by one
//
// ---------------------------------------------------------------------------
// THE SIGMOID IS BIT-EXACT; THE TRANSCENDENTAL IS NOT
// ---------------------------------------------------------------------------
// Every one of these reduces to `expf` and then only IEEE additions,
// multiplications and one division.  Of those, `+ - * /` and `sqrtf` are
// correctly rounded on both sides, but `expf` is NOT the same implementation
// on the two sides.  Measured here (1 Mi samples across [-20,20], CUDA 13 /
// glibc, sm_89):
//
//   expf   max 2 ULP, ~30 % of inputs differ in the last bit(s)
//
// So the GPU activations are within 2 ULP of the CPU's, never bit-identical,
// and no flag fixes that (`-use_fast_math` would widen the gap, not close it;
// it is deliberately not used anywhere in this backend).  What the kernels
// below do guarantee is that the *expression* matches elementwise.zig
// character for character, so the only error introduced is the device
// runtime's `expf`, and it appears exactly once per element:
//
//   * `expf`, not `__expf`: the fast intrinsic is a ~2^-22-relative-error
//     approximation, ~10x worse in ULP terms and with its own bias; it would
//     make the gap between the two backends large enough to change sampled
//     token ids in the tail.
//   * `1.0f / (1.0f + expf(-g))` and NOT the algebraically equivalent
//     `expf(g) / (1.0f + expf(g))` -- elementwise.zig
//     `sigmoid`/`sigmoidVec`/`silu`/`mulSiluVec`/`mulSigmoidVec` all use the
//     `-g` form, and the two forms differ by up to an ULP even with a perfect
//     exponential.  Spelling the same one keeps the gap at one `expf`.
//   * `__fadd_rn`/`__fmul_rn`/`__fdiv_rn` wherever `-fmad` contraction could
//     otherwise weld neighbours: `x * (g / (1+e))` in mulSilu may not become
//     an fma with a different rounding.
//
// MEASURED ERROR (1 Mi random inputs over [-20,20]; softmax over n=1024 x 200
// trials; harness /tmp/q35parity/driver.cu, rebuilt from this file):
//   silu        max  4 ULP, max relative 3.5e-7
//   mulSilu     max  5 ULP, max relative 3.6e-7
//   mulSigmoid  max  5 ULP, max relative 3.5e-7
//   swiglu      max  5 ULP, max relative 3.7e-7
//   softmax     max 34 ULP, max relative 2.1e-6
// The activations land at ~2x the `expf` figure because the subsequent divide
// rounds again; softmax is the outlier because it stacks three sources -- the
// exp error, a block-tree denominator (the CPU sums serially), and the final
// divide -- on values that are all < 1, where ULP is tiny in absolute terms
// (max absolute error 3.2e-8).
//
// convStep's arithmetic is one multiply per tap and a fixed left-to-right sum
// per element (elementwise.zig `convStepKernel` pins the order with
// `prod[0]+prod[1]+prod[2]+prod[3]`), so the GPU match is exact up to the
// trailing `silu`.  MEASURED: max 3 ULP / 2.4e-7 relative on y, and the
// history shifts are bit-identical (they are copies).
//
// ---------------------------------------------------------------------------
// LAYOUT / CONTRACT
// ---------------------------------------------------------------------------
// Flat, one thread per element, `kThreads` = 256 like the rest of the kernel
// set, `n <= 0` returns cudaSuccess without launching (a zero-thread grid is
// cudaErrorInvalidConfiguration).  `out` and `gate` are distinct buffers in
// the engine's calls, but the kernels tolerate aliasing because each element
// is read then written by the same thread exactly once.
//
// softmax is the only reduction here: one block, `kThreads` threads, stride
// loop, two block reductions (max then sum), so it is limited to the block's
// own shared-memory tree rather than a grid sync.  The engine only ever calls
// it on one attention row (head_dim = 256 floats), which is far below that.
#include "common.cuh"
#include "api.h"

namespace {

constexpr int kThreads = 256;

inline int gridFor(int n) { return (n + kThreads - 1) / kThreads; }

// `g / (1 + exp(-g))` -- elementwise.zig `silu`.
__device__ __forceinline__ float silu_dev(float g) {
    return __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
}

extern "C" __global__ void k_silu(float *__restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_dev(x[i]);
}

// 每行的前段缩放后激活，尾段原样输出；单行和无尾段时可就地更新。
__global__ void k_scaled_silu_split(const float *x, float *active, float *tail, int width, int split, float scale) {
    const size_t row = blockIdx.x;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = x[row * width + j];
        if (j < split) active[row * split + j] = silu_dev(__fmul_rn(v, scale));
        else tail[row * (width - split) + j - split] = v;
    }
}

// `x * (g / (1 + exp(-g)))` -- elementwise.zig `mulSiluVec`.
__global__ void k_mul_silu(float *__restrict__ out, const float *__restrict__ gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __fmul_rn(out[i], silu_dev(gate[i]));
}

// `x * (1 / (1 + exp(-g)))` -- elementwise.zig `mulSigmoidVec`.
__global__ void k_mul_sigmoid(float *__restrict__ out, const float *__restrict__ gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
        out[i] = __fmul_rn(out[i], s);
    }
}

// `gate = silu(gate) * up` -- elementwise.zig `bufSwiglu`, which multiplies the
// two AFTER the silu, not as `gate * up` then reduce.
extern "C" __global__ void k_swiglu(float *__restrict__ gate, const float *__restrict__ up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gate[i] = __fmul_rn(silu_dev(gate[i]), up[i]);
}

// 融合 gate/up 的 SwiGLU：输入每行是 [gate(width/2), up(width/2)] 拼接，
// 输出每行是 silu(gate) * up（宽 width/2），省去逐层两次 2D 拷贝切分。
__global__ void k_swiglu_split(const float *__restrict__ x, float *__restrict__ out,
                               int total, int width, int split) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int r = i / split, j = i - r * split;
    const int base = r * width;
    out[i] = __fmul_rn(silu_dev(x[base + j]), x[base + split + j]);
}

// Same tree as norm.cu's block_reduce but for both max and sum; kept local so
// this file does not grow a shared header for one extra helper.
template <bool IsMax>
__device__ __forceinline__ float block_reduce(float v) {
    __shared__ float warp_vals[kThreads / 32];
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xffffffffu, v, off);
        v = IsMax ? fmaxf(v, o) : __fadd_rn(v, o);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) warp_vals[wid] = v;
    __syncthreads();
    v = (threadIdx.x < kThreads / 32) ? warp_vals[threadIdx.x]
                                      : (IsMax ? -INFINITY : 0.0f);
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_down_sync(0xffffffffu, v, off);
            v = IsMax ? fmaxf(v, o) : __fadd_rn(v, o);
        }
    }
    if (threadIdx.x == 0) warp_vals[0] = v;
    __syncthreads();
    return warp_vals[0];
}

// softmax over the whole slice, exactly elementwise.zig `softmax`'s three
// passes: max, then exp(v-max) accumulated, then divide.  The max is essential
// (a raw exp of a logit-style value would overflow) and the CPU takes it too,
// so the two paths agree on which value is subtracted.
__global__ void k_softmax(float *__restrict__ x, int n) {
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    m = block_reduce<true>(m);

    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(__fadd_rn(x[i], -m));
        x[i] = e;
        s = __fadd_rn(s, e);
    }
    s = block_reduce<false>(s);

    const float inv = __fdiv_rn(1.0f, s);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = __fmul_rn(x[i], inv);
}

// GDN causal convolution: 4 taps per channel, history is 3 f32 per channel.
//
// Batched twin of the decode kernel below: `tokens` consecutive rows of `y`,
// `y_stride` floats apart, sharing ONE per-channel history block `conv`.
//
// Why this exists: prefill used to call `convStep` once per token (525 launches
// per GDN layer for a 525-token prompt, times two because of the silu tail).
// The convolution is a per-channel sliding window, so the tokens are NOT
// independent -- token t's taps read the history token t-1 left behind.  What
// makes batching legal is that every channel's chain is independent of every
// other channel's: one thread owns one channel and walks its own k tokens in
// ascending order, which is exactly the sequence of per-token launches the
// engine used to issue.  Same 4 products, same left-to-right `__fadd_rn` chain,
// same history shift -- the result is bit-identical.
//
// `silu` is a separate pass over the whole `tokens` x `n` region afterwards,
// preserving "silu after the entire conv" (what the engine's two-pass CPU form
// does; the old launcher also ran it as its own kernel per token).
__global__ void k_conv_step_rows(float *__restrict__ conv, float *__restrict__ y,
                                 const float *__restrict__ wconv, int n,
                                 int tokens, int y_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float *hp = conv + (size_t)i * 3;
    const float *wp = wconv + (size_t)i * 4;
    // 历史与权重整个 token 循环都留在寄存器：旧实现每 token 把 hp[0..2] 写回
    // 全局内存，48 层共约 3 GB 额外写流量，单 kernel 169 us -> 88 us；再按 8
    // token 展开把 8 行输入读提前，35 us。
    const float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
    float h0 = hp[0], h1 = hp[1], h2 = hp[2];
    float *yp = y + i;
#define WK_CONV_STEP(CUR, DST)                                                    \
    do {                                                                          \
        const float p0 = __fmul_rn(h0, w0);                                       \
        const float p1 = __fmul_rn(h1, w1);                                       \
        const float p2 = __fmul_rn(h2, w2);                                       \
        const float p3 = __fmul_rn((CUR), w3);                                    \
        (DST) = silu_dev(__fadd_rn(__fadd_rn(__fadd_rn(p0, p1), p2), p3));        \
        h0 = h1;                                                                  \
        h1 = h2;                                                                  \
        h2 = (CUR);                                                               \
    } while (0)
    int t = 0;
    for (; t + 7 < tokens; t += 8, yp += 8 * y_stride) {
        float c[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) c[k] = yp[k * y_stride];
#pragma unroll
        for (int k = 0; k < 8; ++k) WK_CONV_STEP(c[k], yp[k * y_stride]);
    }
    for (; t < tokens; ++t, yp += y_stride) {
        const float cur = *yp;
        WK_CONV_STEP(cur, *yp);
    }
#undef WK_CONV_STEP
    hp[0] = h0;
    hp[1] = h1;
    hp[2] = h2;
}

// silu over `tokens` rows of `y`（`y_stride` apart），旧 conv 两段式的第二段；
// 现已并入 `k_conv_step_rows`。


// Decode-rung fused twin of `k_conv_step` + `k_silu_tail`: one launch where the
// launcher used to issue two.
//
// `wk_launch_conv_step` was already one C call, so this saves no host work --
// it saves a LAUNCH, and launch latency is what this rung is made of: a decode
// token issues 1220 kernels, 723 of them non-matvec, and each costs ~3.7 us
// standalone no matter how little it computes (/tmp/shp/lch.cu).  `conv_step`
// and `silu_tail` are 48+48 of those 723.
//
// Fusing them is sound because the two passes touch the same element with the
// same thread: `k_conv_step`'s thread i writes only `y[i]`, and
// `k_silu_tail`'s thread i reads only `y[i]`.  So applying `silu_dev` to the
// value this thread just stored is exactly the second pass, with no ordering
// question and no change to the conv arithmetic (`__fmul_rn`/`__fadd_rn` chain
// kept verbatim, which is the kernel's whole numeric contract).
__global__ void k_conv_step_silu(float *__restrict__ conv, float *__restrict__ y,
                                 const float *__restrict__ wconv, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float *hp = conv + (size_t)i * 3;
    const float cur = y[i];
    const float *wp = wconv + (size_t)i * 4;
    const float p0 = __fmul_rn(hp[0], wp[0]);
    const float p1 = __fmul_rn(hp[1], wp[1]);
    const float p2 = __fmul_rn(hp[2], wp[2]);
    const float p3 = __fmul_rn(cur, wp[3]);
    y[i] = silu_dev(__fadd_rn(__fadd_rn(__fadd_rn(p0, p1), p2), p3));
    hp[0] = hp[1];
    hp[1] = hp[2];
    hp[2] = cur;
}

} // namespace

extern "C" int wk_launch_scaled_silu_split(const float *x, float *active, float *tail, int width,
                                           int split, float scale, int rows, void *stream) {
    k_scaled_silu_split<<<rows, kThreads, 0, (cudaStream_t)stream>>>(x, active, tail, width, split, scale);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_silu(float *d_x, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    k_silu<<<gridFor(n), kThreads, 0, (cudaStream_t)stream_v>>>(d_x, n);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_mul_silu(float *d_out, const float *d_gate, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    k_mul_silu<<<gridFor(n), kThreads, 0, (cudaStream_t)stream_v>>>(d_out, d_gate, n);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_mul_sigmoid(float *d_out, const float *d_gate, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    k_mul_sigmoid<<<gridFor(n), kThreads, 0, (cudaStream_t)stream_v>>>(d_out, d_gate, n);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_swiglu(float *d_gate, const float *d_up, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    k_swiglu<<<gridFor(n), kThreads, 0, (cudaStream_t)stream_v>>>(d_gate, d_up, n);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_swiglu_split(const float *d_x, float *d_out, int rows, int width, int split, void *stream_v) {
    const int total = rows * split;
    if (total <= 0) return (int)cudaSuccess;
    k_swiglu_split<<<gridFor(total), kThreads, 0, (cudaStream_t)stream_v>>>(d_x, d_out, total, width, split);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_softmax(float *d_x, int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    // ONE block: the reduction is block-wide, so `n` must fit the stride loop.
    k_softmax<<<1, kThreads, 0, (cudaStream_t)stream_v>>>(d_x, n);
    return (int)cudaGetLastError();
}

extern "C" int wk_launch_conv_step(float *d_conv, float *d_y, const float *d_wconv,
                                    int n, void *stream_v) {
    if (n <= 0) return (int)cudaSuccess;
    cudaStream_t stream = (cudaStream_t)stream_v;
    // One launch, not two: see `k_conv_step_silu`.  The activation tail used to
    // be a second kernel over the same row with the same thread mapping.
    k_conv_step_silu<<<gridFor(n), kThreads, 0, stream>>>(d_conv, d_y, d_wconv, n);
    return (int)cudaGetLastError();
}

// Batched form: `tokens` rows of `d_y`, consecutive rows `y_stride` floats
// apart, one shared per-channel history `d_conv`.  Equivalent to calling
// `wk_launch_conv_step` on each row in ascending order, in TWO launches
// instead of `2 * tokens`.  See `k_conv_step_rows` for why the per-token
// coupling does not forbid batching.
extern "C" int wk_launch_conv_step_rows(float *d_conv, float *d_y,
                                         const float *d_wconv, int n, int tokens,
                                         int y_stride, void *stream_v) {
    if (n <= 0 || tokens <= 0) return (int)cudaSuccess;
    // A stride narrower than the row would make consecutive tokens alias.
    if (y_stride < n) return (int)cudaErrorInvalidValue;
    cudaStream_t stream = (cudaStream_t)stream_v;
    k_conv_step_rows<<<gridFor(n), kThreads, 0, stream>>>(
        d_conv, d_y, d_wconv, n, tokens, y_stride);
    return (int)cudaGetLastError();
}

__global__ static void selected_situ(const float *pair, float *gate, int ff, WKRowScales s,
                                     float beta, float limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, slot = blockIdx.y;
    if (i >= ff)
        return;
    pair += 2 * ff * slot;
    float g = pair[i] * s.values[slot], u = pair[ff + i] * s.values[slot];
    gate[slot * ff + i] = beta * tanhf(g / beta) / (1 + expf(-g)) * limit * tanhf(u / limit);
}

extern "C" int wk_launch_situ_rows(const float *pair, float *out, int ff, int count,
                                   WKRowScales scales, float beta, float limit) {
    selected_situ<<<dim3((ff + 255) / 256, count), 256>>>(pair, out, ff, scales, beta, limit);
    return cudaGetLastError();
}

// 路由按加偏置的 sigmoid 排序，混合权重取选中项加偏置前的分数。
static __global__ void sigmoid_topk(const float *x, const float *bias, int n, int k,
        int *ids, float *weights, const float *up, const float *down, float *us, float scale) {
    x += blockIdx.x*n; ids += blockIdx.x*k; weights += blockIdx.x*k; us += blockIdx.x*k;
    extern __shared__ float ranked[];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        ranked[i] = 1.f / (1.f + expf(-x[i])) + (bias ? bias[i] : 0.f);
    __syncthreads();
    if (threadIdx.x) return;
    float total = 0;
    for (int j = 0; j < k; ++j) {
        int best = 0;
        for (int i = 1; i < n; ++i) if (ranked[i] > ranked[best]) best = i;
        ranked[best] = -CUDART_INF_F;
        ids[j] = best;
        us[j] = up ? up[best] : 1;
        total += weights[j] = 1.f / (1.f + expf(-x[best]));
    }
    for (int j = 0; j < k; ++j) weights[j] *= scale / fmaxf(total,1e-20f) * (down ? down[ids[j]] : 1);
}
// 每个 lane 保留四个专家。相同分数按较小编号优先，与顺序扫描一致。
static __global__ void sigmoid_top8_warp(const float *x, const float *bias, int *ids,
        float *weights, const float *up, const float *down, float *us, float scale) {
    const int lane = threadIdx.x;
    x += blockIdx.x * 128;
    ids += blockIdx.x * 8;
    weights += blockIdx.x * 8;
    us += blockIdx.x * 8;
    float ranked[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int id = 32 * g + lane;
        const float rank = 1.f / (1.f + expf(-x[id])) + (bias ? bias[id] : 0.f);
        // 顺序扫描从编号零开始，其他 NaN 不能赢得比较。
        ranked[g] = isnan(rank) ? (id == 0 ? CUDART_INF_F : -CUDART_INF_F) : rank;
    }
    float total = 0, probability = 0;
    int chosen = 0;
    for (int j = 0; j < 8; ++j) {
        int local = 0;
#pragma unroll
        for (int g = 1; g < 4; ++g) if (ranked[g] > ranked[local]) local = g;
        const float candidate = ranked[local];
        float best = candidate;
#pragma unroll
        for (int d = 16; d; d >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, d));
        const int id = 32 * local + lane;
        int winner = candidate == best ? id : 128;
#if __CUDA_ARCH__ >= 800
        winner = __reduce_min_sync(0xffffffff, winner);
#else
        for (int d = 16; d; d >>= 1) winner = min(winner, __shfl_xor_sync(0xffffffff, winner, d));
#endif
        if (id == winner) ranked[local] = -CUDART_INF_F;
        const float v = 1.f / (1.f + expf(-x[winner]));
        total += v;
        if (lane == j) { chosen = winner; probability = v; }
    }
    if (lane < 8) {
        ids[lane] = chosen;
        us[lane] = up ? up[chosen] : 1;
        weights[lane] = probability * (scale / fmaxf(total, 1e-20f) * (down ? down[chosen] : 1));
    }
}
extern "C" int wk_graph_route(const float *x,const float *bias,int n,int k,int *ids,float *weights,
        const float *up,const float *down,float *us,float scale,int tokens,cudaStream_t stream) {
    if (tokens < 16 && n == 128 && k == 8)
        sigmoid_top8_warp<<<tokens,32,0,stream>>>(x,bias,ids,weights,up,down,us,scale);
    else sigmoid_topk<<<tokens,128,n*sizeof(float),stream>>>(x,bias,n,k,ids,weights,up,down,us,scale);
    return cudaGetLastError();
}
static __global__ void situ_device_scales(const float *p,float *out,int width,const float *s,float beta,float limit) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= width) return;
    float g = p[2*i*width+j]*s[i], u = p[(2*i+1)*width+j]*s[i];
    out[i*width+j] = beta*tanhf(g/beta)/(1+expf(-g))*limit*tanhf(u/limit);
}
extern "C" int wk_graph_situ(const float *x,float *out,int ff,int k,const float *s,float beta,float limit,cudaStream_t stream) {
    situ_device_scales<<<dim3((ff+255)/256,k),256,0,stream>>>(x,out,ff,s,beta,limit);
    return cudaGetLastError();
}
