// api.h -- the only surface the Zig backend sees of the CUDA kernels.
//
// Why a separate header: `src/backends/cuda/backend.zig` declares these with `extern`
// and never includes a CUDA header, so the Zig side cannot accidentally pick
// up a link-time dependency on cudart.  Everything that touches the CUDA
// runtime lives in the .cu files on the other side of this boundary, and those
// .cu files are compiled into a plain .o that is linked into the executable.
//
// The launchers return the numeric value of `cudaError_t` (0 == cudaSuccess)
// cast to int, so the caller can turn a failure into a named Zig error plus
// cudaGetErrorString() text instead of panicking.  Device pointers are opaque
// `void *` and the stream is `void *` too, which keeps this header free of
// cuda_runtime.h (and therefore includable from plain C/C++ if ever needed).
#ifndef WK_CUDA_API_H
#define WK_CUDA_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Layout the host side must satisfy (mirrors ggml block_q8_0):
//   32 elements per block, 34 bytes per block (f16 d @0, int8 qs @2).
#define WK_API_QK8_0 32
#define WK_API_Q8_0_BLOCK_BYTES 34

// Layout of a Q8_K activation block (mirrors ggml block_q8_K):
//   float d @0, int8 qs[256] @4, int16 bsums[16] @260 -> 292 bytes / 256 elems.
#define WK_API_QK_K 256
#define WK_API_Q8_K_BLOCK_BYTES 292

// 按掩码选择整行；非零的行取 src，其余保留 dst。
int wk_launch_masked_rows(float *dst, const float *src, const int *mask, int width, int rows, void *stream);
// 按路由位置收集 token 激活并散射专家输出。
int wk_launch_gather_routed_rows(float *dst, const float *src, const int *positions, int width, int rows, int top, void *stream);
int wk_launch_scatter_routed_rows(float *dst, const float *src, const int *positions, int width, int rows, void *stream);

// --- device capability probe (src/backends/cuda/kernels/caps.cu) -------------------
// The CUDA-side mirror of src/backends/cpu/x86/cpu_caps.c: probed once on first
// use, every later call is a cached read.  cc is major*100 + minor (809 ==
// sm_89); -1 / 0 when no usable device was found (caps stay at zero).
int wk_gpu_cc(void);
int wk_gpu_sm_count(void);
const char *wk_gpu_name(void);

// ---------------------------------------------------------------------------
// TensorType ids.
//
// MUST MATCH src/gguf.zig's `TensorType` enum, both in VALUE and in NAME --
// the numeric values below are copied from that enum, so Zig can pass
// `@intFromEnum(ttype)` straight through without a translation table.
// Renumbering anything here without renumbering gguf.zig silently makes every
// CUDA kernel read the wrong block geometry (the kernels then read
// out of bounds rather than producing obviously-wrong numbers).
//
// Types with no CUDA dot/dequant implementation are deliberately absent; the
// host launchers reject unknown ids with cudaErrorInvalidValue.
// ---------------------------------------------------------------------------
#define WK_TT_F32      0
#define WK_TT_F16      1
#define WK_TT_Q4_0     2
#define WK_TT_Q4_1     3
#define WK_TT_Q5_0     6
#define WK_TT_Q5_1     7
#define WK_TT_Q8_0     8
#define WK_TT_Q8_1     9
#define WK_TT_Q2_K     10
#define WK_TT_Q3_K     11
#define WK_TT_Q4_K     12
#define WK_TT_Q5_K     13
#define WK_TT_Q6_K     14
#define WK_TT_Q8_K     15
#define WK_TT_IQ2_XXS  16
#define WK_TT_IQ2_XS   17
#define WK_TT_IQ3_XXS  18
#define WK_TT_IQ1_S    19
#define WK_TT_IQ4_NL   20
#define WK_TT_IQ3_S    21
#define WK_TT_IQ2_S    22
#define WK_TT_IQ4_XS   23
#define WK_TT_BF16     30
#define WK_TT_NVFP4    40
#define WK_TT_IQ1_M    29
// Q2_0：64 元素一个原生块（f16 d + 16 字节 qs），一个块配两个 Q8_0 激活块。
#define WK_TT_Q2_0     42

// --- activation quantization (src/backends/cuda/kernels/convert.cu, mmvq.cu) --------
// `nblocks` is a count of 32-ELEMENT blocks, not a count of elements.
int wk_launch_quantize_q8_0(const float *d_x, void *d_out, int nblocks,
                             void *stream);
// `nblocks` is a count of 256-ELEMENT blocks.  Bit-exact with the CPU
// quantize_q8_K (src/backends/cpu/x86/kernels256.c:392).
int wk_launch_quantize_q8_K(const float *d_x, void *d_out, int nblocks,
                             void *stream);
// MMQ activation layout (block_q8_1_mmq, 160 B per 128 values, D4 scales).
// `nblocks_k` counts 128-VALUE blocks per row and `nrows` token rows, so the
// destination holds nrows*nblocks_k blocks.  This is the layout the prefill
// tile kernel reads; see src/backends/cuda/kernels/mmq-smem.cuh.
int wk_launch_quantize_q8_1_mmq(const float *d_x, void *d_y, int nblocks_k,
                                 int nrows, void *stream);

// --- dequantization (src/backends/cuda/kernels/convert.cu) --------------------------
// `nblocks` is a count of the type's NATIVE blocks (32 elements for
// q8_0/q4_0/q4_1/q5_0/q5_1/iq4_nl, 256 for the K/IQ family), NOT elements.
int wk_launch_dequantize(int ttype, const void *d_src, float *d_dst, int nblocks,
                          void *stream);
// Dequantize one weight row of `cols` floats.  `cols` must be a multiple of the
// type's native block size.  Same semantics as src/backends/cpu/backend.zig's
// dequantRowInto: handles the row block by block, so it never needs a
// temporary allocation.
int wk_launch_dequantize_row(int ttype, const void *d_src_row, float *d_dst,
                              int cols, void *stream);

// 行反量化，但**行号从每步控制块读**（`ctl[XD_CTL_TOKEN]`）。
//
// MTP 草稿块每轮/每链步换一个嵌入 token，而它的嵌入查表是对着设备权重做
// `dequantize_row` 的。行号若作为 kernel 实参，就会被烧进捕捉下来的节点，
// 重放永远嵌入第一轮那个 token（实测：前 16 个 token 与普通解码逐位一致，
// 之后整段跑偏）。地址与列宽仍是常量，所以节点实参固定。
// 多行版：行号来自设备控制块（第 r 行是 `ctl[XD_CTL_TOK + r]`），`d_dst` 是
// 连续排布的 `rows` 行。行号**只能在 kernel 里读**（`d_ctl` 是设备指针），
// 所以先由一个 kernel 把它展开成每块的源偏移表（`scratch`，调用方常驻分配），
// 再交给各类型的解码 kernel。全部实参都是模型常量，整条路径可以录进图。
int wk_launch_dequantize_rows_ctl(int ttype, const void *d_src_base,
                                   float *d_dst, int cols, int row_bytes,
                                   const int *d_ctl, int rows,
                                   int *scratch, int scratch_ints, void *stream);
// 批量行反量化：行号来自设备端的 token 列表 `d_tok[rows]`，不受控制块
// `XD_CTL_TOKENS`（16）行上限限制；直通 prefill 整块 embedding 用。
int wk_launch_dequantize_rows_tok(int ttype, const void *d_src_base,
                                   float *d_dst, int cols, int row_bytes,
                                   const int *d_tok, int rows,
                                   int *scratch, int scratch_ints, void *stream);

// --- matvec (src/backends/cuda/kernels/mmvq.cu) -------------------------------------
// out[t*rows + r] = W[r] . xq[t] for `tokens` activation rows.
// `xq` must be quantized in the layout the type asks for: Q8_0 (34 B / 32
// elems) for the 32-element family, Q8_K (292 B / 256 elems) for the 256-elem
// family -- see wk_quant_act_block_elems().  `cols` must be a multiple of the
// type's native block size.  Returns cudaErrorInvalidValue for an unknown type.
int wk_launch_mul_mat_vec(const void *d_w, const void *d_xq, float *d_out,
                           int rows, int cols, int tokens, int ttype,
                           void *stream);

// Backwards-compatible alias for
// wk_launch_mul_mat_vec(..., WK_TT_Q8_0, ...).
int wk_launch_mul_mat_vec_q8_0(const void *d_w, const void *d_xq, float *d_out,
                                int rows, int cols, int tokens, void *stream);

int wk_launch_mul_mat_vec_f32(const float *d_w, const float *d_x, float *d_out,
                               int rows, int cols, int tokens, void *stream);

// LoRA 低秩旁路叠加（src/backends/cuda/kernels/lora.cu）：
//   out[t * out_stride + o] += scale * Σ_r (Σ_i x[t * x_stride + i] * A[r,i]) * B[o,r]
// A 为 [rank, in_dim]，B 为 [out_dim, rank]；scratch 为 tokens*rank 个 float。
int wk_launch_lora_apply(const float *x, const float *a, const float *b,
                         float *out, float *scratch,
                         int tokens, int in_dim, int out_dim, int rank,
                         float scale, int x_stride, int out_stride,
                         void *stream);

// --- pure elementwise activations (src/backends/cuda/kernels/elementwise.cu) --------
//
// `n` is always an ELEMENT count of f32 (never bytes), and every buffer is a
// contiguous span.  `n <= 0` returns cudaSuccess without launching.
//
// All four are BIT-EXACT with their CPU counterparts in src/backends/cpu/elementwise.zig
// (one IEEE single multiply / add / copy / zero per element, no fusion, no
// reassociation), which is why the engine's token stream must not change when
// these are served by the GPU.  See the file's own comment.
// Fused GDN q/k normalisation: `nk` q rows at offset 0 and `nk` k rows at
// `k_offset`, each an independent l2norm of `kd` floats, and the q rows then
// scaled by `qscale`.  Replaces two `wk_launch_l2norm` + one
// `wk_launch_scale_vec` per recurrent layer (see norm.cu).
int wk_launch_l2norm_qk_scale(float *d_x, int nk, int kd, int k_offset,
                               float eps, float qscale, void *stream);
int wk_launch_scale_vec(float *d_x, float s, int n, void *stream);
int wk_launch_softcap(float *d_x, float cap, int n, void *stream);
// Prefill twin: `tokens` runs of `n` elements, consecutive runs `stride` floats
// apart, `offset` floats into `d_x`.  One launch instead of one per token.
int wk_launch_scale_vec_strided(float *d_x, int offset, float s, int n,
                                 int tokens, int stride, void *stream);
int wk_launch_add_resid(float *d_dst, const float *d_src, int n, void *stream);
int wk_launch_copy_range(float *d_dst, const float *d_src, int n, void *stream);

// 行数从每步控制块读（`ctl[XD_CTL_ROWS]`）的拷贝：拷 `rows * row_elems` 个
// float。给"每行定宽、行数等于本步行数"的拷贝用（`forwardChunk` 的 tap），
// 否则行数会随图录死，k 变化时不匹配。`cap_elems` 是目标区能装下的上界。
int wk_launch_copy_range_rows_ctl(float *d_dst, const float *d_src, int row_elems,
                                   const int *d_ctl, int cap_elems, void *stream);
int wk_launch_deinterleave_qg(float *d_q, float *d_gate, const float *d_src, int heads, int hd, void *stream);
// `tokens` rows of [q|gate] split in ONE launch (chunk-wide prefill).  Row t
// starts at `t * 2 * heads * hd`; bit-identical to `tokens` calls above.
int wk_launch_deinterleave_qg_strided(float *d_q, float *d_gate, const float *d_src,
                                       int heads, int hd, int tokens, void *stream);
int wk_launch_zero_buf(float *d_buf, int n, void *stream);

// Debug only (`WUKONG_TAPDBG`): write one float into a device-side probe table.
// Used instead of a host read-back so the probe cannot disturb stream ordering
// (a blocking D2H between two launches reorders what the graph sees).
int wk_launch_probe_record(float *d_table, int slot, const float *d_src, void *stream);

// Write one int32 from a 1-thread kernel.  The graph-safe way to pass a
// per-token scalar: the reader takes a device POINTER, so the captured node's
// argument block never has to be retargeted with GraphExecKernelNodeSetParams.
int wk_launch_set_int1(int *d, int v, void *stream);

// --- normalisation slots (src/backends/cuda/kernels/norm.cu) ------------------------
//
// `rows` blocks of `n` f32 each, contiguous.  `d_w` is a length-`n` weight
// (the same one for every row); l2norm has none.  `eps` is passed by the Zig
// side so the CPU reference's constant lives in one place (elementwise.zig
// `l2norm` hardcodes 1e-6, `rmsNorm` takes it from the model config).
//
// NOT bit-exact with the CPU: the sum of squares is a block tree reduction
// whereas the CPU sums serially, so the last bits of the scale differ.  The
// elementwise multiply and the `1/sqrtf` are exact.  Measured max relative
// error 8.8e-7 (13 ULP) for rmsnorm, 8.3e-7 (12 ULP) for l2norm; see norm.cu's
// header for why the ULP count is higher than the scale's own 1-2.
int wk_launch_rmsnorm(float *d_out, const float *d_x, const float *d_w,
                       int rows, int n, float eps, void *stream);
int wk_launch_l2norm(float *d_x, int rows, int n, float eps, void *stream);
// Prefill twin: `tokens` x `rows` normalisations in one launch; token t's row
// block starts `row_stride` floats past token t-1's, and `row_offset` selects
// the q run (0) or the k run (kq_dim) inside that block.
int wk_launch_l2norm_strided(float *d_x, int row_offset, int rows, int n,
                              float eps, int tokens, int row_stride, void *stream);

// --- activation / conv slots (src/backends/cuda/kernels/act.cu) ---------------------
//
// Not bit-exact either, for one reason and one only: the device `expf` is a
// different implementation from glibc's (max 2 ULP measured), while everything
// around it is spelled as the same sequence of rounded operations the CPU
// performs.  softmax additionally sums over a block instead of serially.
// Measured: 4-5 ULP / <=3.7e-7 relative for the four activations, 34 ULP but
// only 2.1e-6 relative for softmax (its outputs are all < 1).  See act.cu.
int wk_launch_silu(float *d_x, int n, void *stream);
int wk_launch_mul_silu(float *d_out, const float *d_gate, int n, void *stream);
int wk_launch_mul_sigmoid(float *d_out, const float *d_gate, int n, void *stream);
int wk_launch_swiglu(float *d_gate, const float *d_up, int n, void *stream);
int wk_launch_softmax(float *d_x, int n, void *stream);
// 4-tap causal conv over the per-channel history `d_conv` (3 f32 per channel,
// shifted in place), then silu over the whole row.  Two launches internally.
int wk_launch_conv_step(float *d_conv, float *d_y, const float *d_wconv,
                         int n, void *stream);
// Prefill twin: `tokens` rows of `d_y` (`y_stride` floats apart) sharing ONE
// per-channel history `d_conv`, in two launches instead of `2 * tokens`.
// Equivalent to calling `wk_launch_conv_step` on each row in ascending order.
int wk_launch_conv_step_rows(float *d_conv, float *d_y, const float *d_wconv,
                              int n, int tokens, int y_stride, void *stream);

// hyper-connection: y[i] = sum_s sigmoid(gate[s*d+i]) * x[s*d+i] / streams
int wk_launch_hc_gate_v2(const float *d_x, const float *d_gate, float *d_y,
                      int d, int streams, void *stream);
// index of the largest logit (first index wins on ties, matching
// elementwise.argmaxKernel).  Input is device logits, output a single int.
int wk_launch_argmax(const float *d_x, int n, int *d_out, void *stream);// `rows` independent argmaxes over `rows * n` contiguous floats, results in
// `d_out[0..rows)`.  Exists so a speculative verify's per-row picks cost ONE
// launch and ONE host read-back instead of `rows` of each (measured: 6.5 ms of
// blocking wait per 9 us kernel at five rows per round).
int wk_launch_argmax_batch(const float *d_x, int n, int rows, int *d_out, void *stream);

// `wk_launch_argmax` plus the winner's VALUE, and the sum of exp over the whole
// row, so the host can form the top-1 softmax probability
// (`exp(best - max) / sum`) without a second pass.
//
// WHY: llama.cpp's MTP drafter stops a chain once the draft token's probability
// falls below `p_min` (`common/speculative.cpp:1789`), because a drafted token
// costs a full verify row whether or not it is accepted.  Reproducing that needs
// one probability per drafted token, and this is the cheapest way to get it: the
// same single launch, two extra scalars, no vocabulary read-back.
// `d_out` is `[index, value_bits, sum_bits]` (3 ints); `sum` is exp-shifted by
// `value` (the standard max-subtraction) and accumulated in double on device.
int wk_launch_argmax_conf(const float *d_x, int n, int *d_out, void *stream);
// 前三个输出字的布局与原接口一致，d_out 的其余空间供本次调用暂存部分结果。
int wk_launch_argmax_conf_buffered(const float *d_x, int n, int *d_out, int words, void *stream);

// --- rotary embedding (src/backends/cuda/kernels/rope.cu) ---------------------------
//
// `d_x` is `heads * hd` contiguous f32; the FIRST 64 floats of every `hd`-wide
// head are rotated with cross-half pairing (j, j+32), dims 64..hd-1 pass
// through.  `pos` is the absolute position, `base` the model's rope freq base.
//
// NOT bit-exact with the CPU, and cannot be: the device `powf` differs from
// glibc's by ~1 ULP relative, which is an absolute phase error growing with
// `pos` (see rope.cu's header).  On by default on the Zig side anyway: the
// drift costs cross-path token identity, which was judged worth +10.6% prefill
// / +4.4% generate, and is documented with the measured divergence in
// rope.cu's header and backend_cuda.zig `ropeOnDevice`.  $WUKONG_CUDA_ROPE=host
// reverts to the bit-exact CPU body.
int wk_launch_rope64(float *d_x, int heads, int hd, int pos, float base,
                      void *stream);

// `rope64` with the per-token inputs kept in DEVICE memory: `d_dyn` points at
// two device int32, {pos, bit pattern of the f32 base}.  Same arithmetic as
// `wk_launch_rope64` (see rope.cu), but because no kernel parameter changes
// from token to token, a captured decode graph can replay these nodes without
// `cudaGraphExecKernelNodeSetParams` -- which on a 27B meant 448 calls per
// token and was the single largest host cost in decode.
int wk_launch_rope64_dpos(float *d_x, int heads, int hd, const void *d_dyn,
                           void *stream);
void *wk_func_rope64_dpos(void);

// Rotary embedding with a RUNTIME rotary width: `rows` rows x `heads` heads of
// `hd` floats, rotating each head's leading `rotary_dim` (row r at `pos0 + r`).
// `rotary_dim` must be even and <= hd.
//
// Qwen3.5/3.8 need only the 64-wide `wk_launch_rope64_rows`; Qwen3 rotates the
// whole head (rotary_dim == hd == 128), which that kernel cannot express.  The
// CPU twin is `backend_cpu.zig` `vRopeRows` -> `elementwise.applyRope`.
// `rotary_dim == 64` is bit-identical to `wk_launch_rope64_rows`; the same
// accuracy contract applies (not bit-exact with the host, see rope.cu).
int wk_launch_rope_rows_dim(float *d_x, int rows, int heads, int hd, int pos0,
                             float base, int rotary_dim, void *stream);
// 配对（interleaved）RoPE：旋转每头前 rotary_dim 内相邻元素 (2j, 2j+1)。
int wk_launch_rope_rows_pairs(float *d_x, int rows, int heads, int hd, int pos0,
                              float base, int rotary_dim, void *stream);
// 通用行搬运/环形写/动态分组卷积/块内非因果窗口注意力（DFlash2 草稿模型用）。
int wk_launch_copy_rows_strided(float *dst, const float *src, int rows, int width,
                                int dst_stride, void *stream);
int wk_launch_ring_write(float *dst, const float *src, int pos, int rows,
                         int width, int cap, void *stream);
int wk_launch_token_conv(float *out, const float *hidden, const float *coeff,
                         const float *base, int rows, int hidden_size, int kernel,
                         int groups, int side, void *stream);
int wk_launch_attn_block_flash(const float *d_q, const float *d_k, const float *d_v,
                               float *d_out, float *d_partial, int pos0, int rows,
                               int window, int ring_cap, int heads, int kv, int hd,
                               int kv_dim, float scale, int splits, void *stream);



// Row-batched twin of the above: `rows` rows x `heads` heads, rotating row r
// at {pos+r, base} read from the same device channel.  Exists so decode can
// issue ONE rope node per tensor instead of one per head -- `k_rope64_dpos`
// cost 6188 launches / 12.84 ms over 20 decode tokens on 27B IQ3_XXS, all of
// them rotating the same {pos, base}.  See its comment in rope.cu.
int wk_launch_rope64_rows_dpos(float *d_x, int rows, int heads, int hd,
                                const void *d_dyn, void *stream);
void *wk_func_rope64_rows_dpos(void);
// Publish {pos, float-bits(base)} into the channel `wk_launch_rope64_dpos`
// reads.  A kernel, not a memcpy, because only a kernel is capturable.
int wk_launch_rope64_setenv(int *d_dyn, int pos, float base, void *stream);

// --- Gated Delta Net state machine -----------------------------------------
// All `heads` value heads of one delta-rule state update in ONE launch
// (`heads` blocks; block h is the call above for head h).
//
// NOTE: wk_launch_gdn_step_rows() below is the batched form.  Both exist: the
// engine uses the batched one, the single-row one is kept for fallback/A-B.
//
// Strided bases, all in elements.  Head h touches
//   d_state + h*state_stride   (kd*vd floats, updated in place)
//   d_k / d_q  + (h % nk)*k_stride / q_stride   (kd floats)
//   d_v / d_out / d_km / d_delta + h*v_stride   (vd floats)
// and scalars d_gamma[h], d_beta[h].  d_km / d_delta are PER-HEAD scratch and
// be `heads*vd` long: the blocks run concurrently, so a shared vd-float buffer
// would be a silent race (not a crash).  The engine sizes them.
// Returns cudaErrorInvalidValue unless vd == kd == 128 and heads > 0.
int wk_launch_gdn_step_rows(float *d_state, int state_stride,
                             const float *d_k, int k_stride,
                             const float *d_v, int v_stride,
                             const float *d_q, int q_stride,
                             float *d_km, float *d_delta,
                             float *d_out,
                             const float *d_gamma,
                             const float *d_beta,
                             int heads, int nk, int kd, int vd,
                             void *stream);

// Chunk form: the SAME state update, `rows` times, with the per-token loop
// inside the kernel.  The steps are sequential (state is the recurrence), so
// this is a launch-count win, not a parallelism win -- see gdn.cu.
//
// Unlike wk_launch_gdn_step_rows, every per-token operand carries a stride,
// because one call now spans the whole chunk:
//   d_gamma/d_beta   rows of `heads` floats, stride gamma_stride/beta_stride
//   d_km/d_delta/d_out/d_v  rows of heads*vd floats, stride *_stride
//   d_k/d_q          rows of nk*kd floats, stride k_stride/q_stride
// `state` does NOT stride: it is the carried recurrence, one [kd,vd] block per
// head for the whole call.
int wk_launch_gdn_step_rows_chunk(float *d_state, int state_stride,
                                   const float *d_k, int k_stride,
                                   const float *d_v, int v_stride,
                                   const float *d_q, int q_stride,
                                   float *d_km, int km_stride,
                                   float *d_delta, int delta_stride,
                                   float *d_out, int out_stride,
                                   const float *d_gamma, int gamma_stride,
                                   const float *d_beta, int beta_stride,
                                   int heads, int nk, int kd, int vd,
                                   int rows, void *stream);

// 128×128 的长提示路径由 8 个线程共同持有一列递归状态。其余支持的形状走 WY / UT 变换，
// 按 C 个 token 求解递归，并沿 value 轴切为 heads*(vd/64) 个块。WY 的推导见 gdn.cu。
// wk_launch_gdn_step_rows_chunk 提供逐行参考值，并接管本接口不支持的形状。
int wk_launch_gdn_step_wy(float *d_state, int state_stride,
                           const float *d_k, int k_stride,
                           const float *d_v, int v_stride,
                           const float *d_q, int q_stride,
                           float *d_km, int km_stride,
                           float *d_delta, int delta_stride,
                           float *d_out, int out_stride,
                           const float *d_gamma, int gamma_stride,
                           const float *d_beta, int beta_stride,
                           int heads, int nk, int kd, int vd,
                           int rows, void *stream);

// Same recurrence as `wk_launch_gdn_step_rows_chunk`, but it ALSO writes one
// state snapshot per finished row into `d_snap`, so a caller that later needs
// the state "as of after row r" does not have to re-run the recurrence.
//
// WHY (speculative decoding): a verify block pushes `k` rows through the state
// update, but only the accepted `r <= k` of them should remain.  Without
// snapshots the rollback re-runs the prelude and this kernel for `r` rows on
// EVERY GDN layer -- measured at 73.9% of MTP's total time (`mv_batchk`
// calls=18885 vs plain decode's 496 for 64 tokens).  With snapshots the
// rollback is "point the state view at snapshot r", i.e. zero compute and zero
// copy.  Same trade llama.cpp makes with `n_rs_seq`
// (`src/models/delta-net-base.cpp`, `ggml_gated_delta_net(..., K)`).
//
//   d_snap   `nsnap * heads * kd * vd` floats, slot-major.  Slot `t` is the
//            state after row t+1, i.e. slot 0 is "after one row".  The state
//            BEFORE any row is the caller's own copy, so it is not written.
//   nsnap    slots to write.  `nsnap == 0` or a null `d_snap` makes this
//            behave exactly like the no-snapshot launcher.
int wk_launch_gdn_step_rows_snap(float *d_state, int state_stride,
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
                                  int rows, void *stream);

// One token of the delta-rule state update, one launch per value head.
// d_state is the [kd, vd] slice for THIS head (row-major S[k][v], kd*vd floats),
// updated in place; d_k/d_q are kd, d_v/d_km/d_delta/d_out are vd.  See
// gdn.cu for the accumulation-order contract with engine.zig's gdnFused.
int wk_launch_gdn_step(float *d_state, const float *d_k, const float *d_v,
                        const float *d_q, float *d_km, float *d_delta,
                        float *d_out, float gamma, float beta, int vd,
                        void *stream);

// beta = sigmoid(b) written IN PLACE into d_b_raw; gamma = exp(ssm_a *
// softplus(a + dt_bias)).  nv = per-value-head scalars.
int wk_launch_gdn_gamma(const float *d_a_raw, float *d_b_raw,
                         const float *d_ssm_a, const float *d_dt_bias,
                         float *d_gamma, int nv, void *stream);
// Prefill twin: `tokens` tokens' gamma/beta in ONE launch.  Token t reads its
// `nv`-wide a/b slices `a_stride`/`b_stride` floats apart, writes gamma
// `gamma_stride` floats apart; `d_ssm_a`/`d_dt_bias` are shared per-head model
// weights.  beta is still overwritten in place with sigmoid(b).
// Per-token arithmetic is identical to `wk_launch_gdn_gamma`.
int wk_launch_gdn_gamma_rows(const float *d_a_raw, float *d_b_raw,
                              const float *d_ssm_a, const float *d_dt_bias,
                              float *d_gamma, int nv, int tokens, int a_stride,
                              int b_stride, int gamma_stride, void *stream);

// --- KV-cache quantize (src/backends/cuda/kernels/convert.cu) -----------------------
// f32 rows -> the cache byte layout, one thread per 32-element block.
// `nblocks` counts 32-element blocks; `kind` is 0=f16, 1=block_q8_0,
// 2=block_q4_0 (block bytes 64/34/18).  Byte-identical to the CPU's
// `wk_kv_quant_*`; the attention kernels decode it with `wk_kv_block_elem`.
int wk_launch_kv_quant(const float *d_x, void *d_out, int nblocks, int kind,
                        void *stream);
void *wk_func_kv_quant(void);

// `wk_launch_kv_quant` 的变体：目标行号从 DEVICE 读（`d_slot`，一个 int），
// 输出基址固定，行号在 kernel 内从控制块读。`kind` 与 `wk_launch_kv_quant`
// 同义：0 = f16，1 = q8_0，2 = q4_0。
//
// 用途是 CUDA graph：把"写到第几行"从捕获时固化的 host 地址里挪出来，重放才
// 能把每个 token 写到自己的行上。见 convert.cu 里的注释。
int wk_launch_kv_quant_dslot(const float *d_x, void *d_out_base,
                              const int *d_slot, int nblocks_per_row,
                              int rows_this, int row_bytes, int kind,
                              void *stream);
void *wk_func_kv_quant_dslot(void);

// --- Full-attention decode -------------------------------------------------
// scores(q,K) -> softmax -> P.V -> sigmoid gate, for every head, in ONE launch.
// d_q / d_gate / d_gout are heads*hd; d_kcache / d_vcache are (slot+1) rows of
// kv_dim; d_att is scratch, (slot+1) floats (reused per head).
int wk_launch_attn_decode(const float *d_q, const float *d_gate,
                           const float *d_kcache, const float *d_vcache,
                           float *d_att, float *d_gout, int slot, int heads,
                           int gqa, int hd, int kv_dim, float scale,
                           int kv_kind, void *stream);

// Chunk-wide causal attention for PREFILL: one launch for `rows` tokens instead
// of `rows` launches.  `d_q`/`d_gate`/`d_gout` are `rows * heads * hd` (row r at
// `r*heads*hd + h*hd`); the KV cache must already hold slots [0, slot0+rows).
// Row r attends to [0, slot0+r] inclusive, so the r-loop inside the kernel is
// serial -- what the merge removes is the per-token KERNEL BOUNDARY (8400
// launches -> 16 on a 525-token 27B prefill), not the dependency.
//
// `s_scores` is `slot0+rows` floats, so a chunk appended to a long KV cache can
// exceed the 48 KB dynamic budget; the caller slices with
// `wk_attn_chunk_max_rows` in that case.  Slicing is safe: row r depends only
// on earlier rows and the cache prefix it needs.
int wk_launch_attn_chunk(const float *d_q, const float *d_gate,
                          const float *d_kcache, const float *d_vcache,
                          float *d_gout, int slot0, int rows, int heads,
                          int gqa, int hd, int kv_dim, float scale,
                          int kv_kind, void *stream);

// 长上下文全注意力 flash 路径（f16 KV、hd==128、heads/kv 为 8 的倍数）。
// 每行 t（0..rows-1）的可见范围为 [max(0, pos0+t+1-window), pos0+t+1)，
// window==0 表示整段因果前缀。部分结果写入 `d_partial`
// （`rows * heads * splits * (hd + 2)` 个 float：未归一化输出 + peak + mass），
// 内部再调用 merge 合并并乘 sigmoid gate 写入 `d_gout`。
int wk_launch_attn_flash_full(const float *d_q, const float *d_gate,
                              const float *d_kcache, const float *d_vcache,
                              float *d_gout, float *d_partial, int pos0, int rows,
                              int window, int heads, int kv, int hd, int kv_dim,
                              float scale, int splits, void *stream);
int wk_attn_chunk_max_rows(int slot0, int hd, int kv_kind);

// `wk_launch_attn_chunk` 的 CUDA-graph 变体：起始行 `slot0` 从设备读
// （`d_slot0`，一个 int），dynamic shared 固定为最大值（调用方须先用
// `wk_attn_chunk_dyn_smem` 调 `cudaFuncSetAttribute`）。捕获后指针、形状、
// smem 全部不变，重放无需节点重定向。
int wk_launch_attn_chunk_dyn(const float *d_q, const float *d_gate,
                              const float *d_kcache, const float *d_vcache,
                              float *d_gout, const int *d_slot0, int rows,
                              int heads, int gqa, int hd, int kv_dim,
                              float scale, int kv_kind, void *stream);
unsigned long long wk_attn_chunk_dyn_smem(int hd, int kv_kind);

// Same kernel, but `slot` is read from DEVICE memory (`d_slot`, one int) and the
// dynamic shared block is the fixed maximum.  Because neither the argument block
// nor `shared_mem_bytes` changes between tokens, a captured decode-graph node
// for this launch never needs `cudaGraphExecKernelNodeSetParams` -- which cost
// 14.3 ms/token (43% of decode) on the 27B when it ran once per layer per token.
// Preferred on the graph path; the scalar-`slot` form above stays for prefill,
// the direct path and the fallback.
void *wk_func_attn_decode_dyn(void);
void *wk_func_attn_decode_coal(void);
void *wk_func_attn_score_split(void);
int wk_launch_attn_decode_dyn(const float *d_q, const float *d_gate,
                               const float *d_kcache, const float *d_vcache,
                               float *d_att, float *d_gout, const int *d_slot,
                               int heads, int gqa, int hd, int kv_dim,
                               float scale, int kv_kind, void *stream);

// Warp-tiled decode attention: the row loop is re-tiled so a warp reads ONE
// contiguous run of a KV row instead of 32 rows 4 KB apart (which over-fetches
// by kv_dim/hd and defeats coalescing).  Still bit-exact -- the score j-sum is
// the serial order and the PV t-sum walks rows in increasing order.
// Measured (24 layers, distinct 100-180 MB KV caches, i.e. NOT L2-resident):
// 3.1 -> 1.5 ms/token at slot=518, 4.9 -> 2.5 ms at slot=917 (33 -> 72 GB/s).
int wk_launch_attn_decode_coal(const float *d_q, const float *d_gate,
                                const float *d_kcache, const float *d_vcache,
                                float *d_att, float *d_gout, int slot, int heads,
                                int gqa, int hd, int kv_dim, float scale,
                                int kv_kind, void *stream);

// Split decode attention: BOTH walks (score and PV) divide the row range across
// `split` blocks per head, so the kernel stops being 24-blocks-on-114-SMs.
// `d_part` must hold `heads * split * hd` floats.
// Measured: 325 GB/s / 0.555 ms at slot=917 (vs 4.93 ms naive) with output
// BIT-IDENTICAL to the reference (the score sum keeps the serial j order and the
// softmax keeps the CPU's max/exp/serial-sum/div order; only the PV t-sum is a
// 2-level tree, which re-associates f32 addition -- and even that came out
// identical on the probe).  `split <= 1` falls back to the coalesced kernel.
void *wk_func_attn_score_split_dyn(void);
void *wk_func_attn_pv_split_dyn(void);
void *wk_func_attn_softmax_dyn(void);
void *wk_func_attn_reduce(void);
// Device-`slot` split path: four launches, every argument constant, so a
// captured decode-graph node never needs retargeting.  `split` is a constant.
int wk_launch_attn_decode_split_dyn(const float *d_q, const float *d_gate,
                                     const float *d_kcache, const float *d_vcache,
                                     float *d_att, float *d_gout, float *d_part,
                                     const int *d_slot, int heads, int gqa, int hd,
                                     int kv_dim, float scale, int split,
                                     int kv_kind, void *stream);
// 每个验证位置独立使用单 token 解码的分段规约顺序；
// d_att 和 d_part 按行分配，避免不同因果位置覆盖彼此的结果。
int wk_launch_attn_rows_split_dyn(const float *d_q, const float *d_gate,
                                   const float *d_kcache, const float *d_vcache,
                                   float *d_att, float *d_gout, float *d_part,
                                   const int *d_slot, int heads, int gqa, int hd,
                                   int kv_dim, float scale, int split,
                                   int kv_kind, int rows, void *stream);
int wk_launch_attn_decode_split2(const float *d_q, const float *d_gate,
                                  const float *d_kcache, const float *d_vcache,
                                  float *d_att, float *d_gout, float *d_part,
                                  int slot, int heads, int gqa, int hd,
                                  int kv_dim, float scale, int split,
                                  int kv_kind, void *stream);

// --- IQ codebook upload (call ONCE, before the first IQ kernel) -------------
//
// The twelve IQ lookup tables are DEFINED ONCE, in src/iq_tables.zig, and are
// compiled into this executable (the CUDA kernels are linked into the CLI now,
// not into a separately dlopen'd .so, so their host addresses are ordinary
// link-time symbols).  Device code cannot read host memory, so this call copies
// all twelve to a single ~40 KB device buffer at start-up and points the
// __device__ pointers of iq_tables.cuh at their slices; every kernel that
// touches an IQ type reads that copy, and none of them can work before this has
// succeeded.
//
// Returns 0 (cudaSuccess) or the numeric cudaError_t of the first failure -- a
// failure is never swallowed, the backend turns it into a load error rather than
// launching IQ kernels over a null table pointer.  Idempotent: later calls return
// the first result without touching the device again.  See iq_tables.cu for the
// upload plan and for why it uses cudaMemcpyToSymbolAsync rather than an init
// kernel (measured, on this toolchain).
int wk_launch_init_tables(void *stream);

// Bytes resident on the device for the codebooks (0 before a successful init),
// and 1 once the upload succeeded.  Both are pure host reads: no CUDA call.
unsigned long long wk_iq_tables_bytes(void);
int wk_iq_tables_ready(void);

// Free the device buffer and reset the idempotence flag (so a later backend in
// the same process re-uploads).  Safe to call when init never ran.
void wk_launch_deinit_tables(void);

// --- geometry queries (pure host code, no launch) --------------------------
// 256 for types that want Q8_K activations, 32 for Q8_0, 0 for unknown types.
int wk_quant_act_block_elems(int ttype);
// Native block geometry of a type.  Returns 1 and fills the out-params on
// success, 0 for an unknown type.
int wk_quant_geom(int ttype, int *block_elems, int *block_bytes);

// 1 when the prefill (tokens > 1) matvec for `ttype` is served by the dp4a
// kernel in mmq.cu instead of the mma one.  That kernel reads activations in
// `block_q8_1_mmq` layout, NOT q8_K, so the caller has to keep a second
// activation buffer and quantize with wk_launch_quantize_q8_K_mmq.
//
// Must be consulted BEFORE the quantize launch of each chunk: the env var is
// read on every call (no caching), so the answer is stable within a run unless
// the harness flips it, which is exactly what the A/B harness does.
int wk_uses_mmq_tile(int ttype, int tokens);
int wk_mmq_dp4a_wants(int ttype, int tokens);

// Bytes per 256-element super-block of the mmq activation layout: 288
// (2 x (4 float scales + 128 int8)).  Callers sizing the second buffer use
// `blocks_256 * wk_mmq_act_block_bytes()`.
int wk_mmq_act_block_bytes(void);

// 小批量行运算按值传递索引或系数，设备发射后不依赖主机数组的生命周期。
typedef struct { int id[64]; } WKIndices;
typedef struct { float values[64]; } WKRowScales;
int wk_launch_matvec_rows(const uint8_t *, const float *, float *, int, int, int, int, uint8_t *);
int wk_launch_mul_mat_vec_id(const uint8_t *, size_t, const float *, uint8_t *, float *, int, int, int, WKIndices, int, int);
int wk_launch_situ_rows(const float *, float *, int, int, WKRowScales, float, float);
int wk_launch_weighted_sum_rows(const float *, float *, int, int, int, WKRowScales);

#ifdef __cplusplus
}
#endif

#endif // WK_CUDA_API_H
