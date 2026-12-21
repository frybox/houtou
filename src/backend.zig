//! Hardware abstraction boundary.
//!
//! A model engine must not know how a
//! matvec is executed.  Everything that depends on the hardware -- which ISA
//! tier is available, whether weights are streamed from host memory or from
//! device memory, how a quantization block is unpacked -- lives behind `Exec`.
//!
//! Layout:
//!
//!   gguf.QuantRow   packed tensor + its layout geometry (no maths, no hardware)
//!   backend.zig     this file: the `Exec` interface + `LinearW` + dispatch
//!   backends/cpu/backend.zig   CPU implementation and x86 dispatch
//!   backends/cuda/backend.zig  CUDA implementation and kernel dispatch
//!
//! Adding a backend means implementing `Exec` and registering it in
//! `selectBackend`; the engine does not change.
//!
//! Activation and model state (residual stream, projections, KV cache, GDN
//! conv history and 128x128 state, logits) are **backend-owned regions**
//! (`Buf`), not host slices the engine dereferences.  Every per-op call takes
//! `Buf`s, so the arithmetic runs *inside* the backend: on a device backend the
//! activations stay on the device and nothing crosses PCIe between two ops; the
//! only host-visible values are the token ids the engine feeds in and the token
//! id it gets back.
//!
//! The CPU backend implements each elementwise slot with the same Zig loops the
//! engine used to contain (src/backends/cpu/elementwise.zig), byte-for-byte, so the CPU path
//! is bit-identical with the historical engine.

const std = @import("std");
const gguf = @import("gguf.zig");
const sampler = @import("sampler.zig");

const cpu_ops = @import("backends/cpu/backend.zig");
const cuda_ops = @import("backends/cuda/backend.zig");
pub const row_graph = @import("backends/cuda/row_graph.zig");
pub const cuda_built = @import("build_options").cuda_linked;
pub const loadTensorF32 = cpu_ops.loadTensorF32;
pub const relative_attention = @import("backends/relative_attention.zig");
pub const host_ops = @import("backends/cpu/host_ops.zig");
/// 主机预解码 4-bit IQ3 权重块大小（qs[128] + scales[8] + float d）。
pub const iq3_dec_block_bytes: usize = 140;
pub fn decodeHostIq3(kind: u8, src: []const u8, dst: []u8, blocks: usize) void {
    cpu_ops.decodeHostIq3(kind, src, dst, blocks);
}

pub const QuantRow = gguf.QuantRow;

/// A 2-D linear weight as the engine sees it: either still packed in its
/// quantization format (the normal case, zero-copy -- this includes f16 and
/// bf16, which stay 2 B/elem and are widened inside the dot kernels) or, for
/// `.f32` tensors, the native f32 slice.
///
/// Both forms are zero-copy views into the GGUF mapping: `.f32` is the tensor
/// bytes reinterpreted as `[]const f32` (the mapping pads every tensor to a
/// 32-byte alignment, so the 4-byte f32 alignment holds).  Nothing in either
/// arm is allocated, so a `LinearW` carries no destructor of its own -- the
/// view is valid only while the mapping is, and a device backend uploads from
/// it without copying host-side first.
pub const LinearW = union(enum) {
    quant: QuantRow,
    f32: []const f32,
};

/// LoRA 低秩旁路权重（host 侧规范布局）：
///   a: [rank][in_dim] 行主序（a[r * in_dim + i]）
///   b: [out_dim][rank] 行主序（b[o * rank + r]）
/// 前向增量为 `scale * (x A) B`，其中 x 是 [tokens, in_dim]。
pub const LoraWeight = struct {
    rank: usize,
    scale: f32,
    in_dim: usize,
    out_dim: usize,
    a: []const f32,
    b: []const f32,
};

/// 后端持有的 LoRA 句柄。`ptr` 由具体后端解释；其余字段供引擎/日志读取。
pub const LoraHandle = struct {
    ptr: ?*anyopaque = null,
    rank: usize = 0,
    in_dim: usize = 0,
    out_dim: usize = 0,
    scale: f32 = 0,

    pub const none: LoraHandle = .{};

    pub fn attached(self: LoraHandle) bool {
        return self.ptr != null;
    }
};

/// A region of activation / state memory owned by the backend.
///
/// This is what makes "skeleton on the host, arithmetic on the device" possible.
/// The engine no longer holds `[]f32` scratch it can only touch in host memory:
/// it holds opaque regions the backend may have made device-resident, and every
/// per-op call takes `Buf`s, so elementwise kernels (`rmsnorm`, `rope64`,
/// `convStep`, `gdnStep`, ...) read and write activations *inside* the backend
/// — nothing crosses PCIe between two ops.
///
/// `ptr` is a host pointer for the CPU backend and a device pointer for a
/// device backend; the engine must never dereference it.  `slice()` exists for
/// the CPU backend (and for the matvec/dequant signatures, which take plain
/// slices: on a device backend that slice is a device pointer, which the
/// backend's own kernel treats as such).
pub const Buf = struct {
    ptr: [*]f32,
    len: usize,

    pub fn slice(self: Buf) []f32 {
        return self.ptr[0..self.len];
    }
    /// Sub-window `[off, off+len)`.  Valid on both sides: pure pointer
    /// arithmetic on a `Buf`, the backend resolves its own base.
    pub fn span(self: Buf, off: usize, len: usize) Buf {
        std.debug.assert(off + len <= self.len);
        return .{ .ptr = self.ptr + off, .len = len };
    }
    /// Wrap an existing host slice (the CPU case for GGUF-side tensors: norm
    /// weights, conv taps, rope tables).  A device backend must instead upload
    /// the tensor at load time and hand back a device-backed `Buf` — see
    /// `loadVecF32`.
    pub fn wrap(s: []const f32) Buf {
        return .{ .ptr = @constCast(s.ptr), .len = s.len };
    }

    /// The "nothing allocated" sentinel: `len == 0`, pointer never
    /// dereferenced.  Use it for optional/unallocated scratch fields instead
    /// of `&.{}`, which is a host-slice value and says nothing about which
    /// address space the region lives in.
    pub const empty: Buf = .{ .ptr = undefined, .len = 0 };
};

/// Storage format of one full-attention layer's KV cache rows.
///
/// `f32` is the historical layout (one float per element).  `f16` is the
/// default: 2 B/elem, 10-bit mantissa, near-lossless for post-norm K/V
/// values.  `q8_0`/`q4_0` reuse the project's OWN block layouts (the same
/// ones the weight tensors use): 34 B per 32 elements (f16 `d` + 32 x i8,
/// dequant `d*q`) and 18 B per 32 elements (f16 `d` + 16 nibbles, symmetric
/// `(q-8)*d`) -- see `quant_dequant.zig` for the canonical formulas.  The
/// block types need `kv_dim % 32 == 0` (`kvTypeFits`); every model has it,
/// because `kv_dim` is a multiple of `head_dim` and `head_dim` of 64.
pub const KvType = enum { f32, f16, q8_0, q4_0 };

/// Bytes of ONE KV row (one token, `kv_dim` elements) in format `t`.
pub fn kvRowBytes(kv_dim: usize, t: KvType) usize {
    return switch (t) {
        .f32 => kv_dim * @sizeOf(f32),
        .f16 => kv_dim * 2,
        .q8_0 => (kv_dim / 32) * 34,
        .q4_0 => (kv_dim / 32) * 18,
    };
}

/// Whether a `kv_dim`-wide row is representable in format `t`.
pub fn kvTypeFits(kv_dim: usize, t: KvType) bool {
    return switch (t) {
        .f32, .f16 => true,
        .q8_0, .q4_0 => kv_dim % 32 == 0,
    };
}

/// The two halves of one layer's KV cache, as the engine sees them.
pub const KvRegion = struct {
    k: Buf,
    v: Buf,
};

/// Errors every backend can report while loading weights.
pub const LoadError = error{
    MissingTensor,
    UnsupportedTensorType,
    OutOfMemory,
    /// The selected backend (e.g. `--backend cuda`) cannot run on this host:
    /// no libcudart, no device, or a device too old for the compiled kernels.
    /// The reason is printed by the backend itself, because this error set only
    /// carries names.
    BackendUnavailable,
};

/// What a graph captures.  **decode** is the one-row forward
/// (`forwardGdn`/`forwardFull`/`forwardMlp`); **verify** is the K-row forward
/// of a speculative verify block (`forwardChunk` behind `.verify`).
///
/// prefill 的 K 行块走的是同一个 `forwardChunk`，但它**没有 kind**：块长度
/// 是数据相关的（`min(nbatch, 剩余 token)`），按形状建图最多要 nbatch-1 张，
/// 而它的发射开销在 238 ms 的块里上界只有 6.3%（AGENTS.md §5.7）。所以
/// prefill 一律直发，`forwardChunk` 自己也不开 span —— kind 是**调用方**声明
/// 的意图，不是被调函数的属性。
pub const GraphKind = enum {
    /// 一个 token 的完整前向（`forwardLogits` 的调用方 `step` 开）。
    decode,
    /// 推测解码的 K 行验证块（`forwardChunkVerify` 开）。K 是草稿块长度，
    /// 逐轮可能变（2..max_draft+1），所以**每种 K 要各自一槽**。
    verify,
    /// MTP 草稿头的**一个链步**（`Engine.draft` 的每一步），1 行。
    ///
    /// 它和 decode 是**两张图**：节点集合不同（草稿块反量化的是嵌入行、
    /// 走的是 drafter 自己的那一层），共用一槽会让每步都失配重捕。逐轮变化的
    /// 只有嵌入 token（走设备控制块的 `tok` 字段）和几个位置标量（同 decode）。
    /// 图里比 decode 多一个节点：`argmax_conf`（草稿链的早停要它）。
    draft,
};

/// Per-step scalars of one graph.  This is the HOST mirror of the device control
/// block (`GraphCtlDev` in `src/backends/cuda/kernels/xd.h`): the backend copies it to
/// the device once per step, so a per-token scalar never has to be retargeted on
/// a graph node (see plan §1.5, `cell`).
///
/// EVERY field here is read by a kernel through `const int *`/`const float *`
/// pointing at the device block, never passed by value.  That is the whole point:
/// a captured node's argument list stays constant, so a replay needs no
/// `cudaGraphExecKernelNodeSetParams` for any of them.
///
/// The CPU backend stores one of these as a plain value and never reads it.
pub const GraphCtl = extern struct {
    /// Position of this step's first row (`rope64`'s phase base).
    pos: u32 = 0,
    /// Bit pattern of the RoPE `base` (theta), as an `i32` so the block is one
    /// uniform int array the publish kernel copies verbatim.  The engine fills it
    /// with `@bitCast(base)`; kernels read it with `__int_as_float`.
    rope_base_bits: i32 = 0,
    /// First KV row this step writes (`pos` for decode, `slot0` for a chunk).
    kv_slot: u32 = 0,
    /// KV row the full-attention kernels must cover (`slot` = `kv_slot` for
    /// decode; for a chunk the kernels derive it from `kv_slot + rows`).
    attn_slot: u32 = 0,
    /// Rows this step produces (1 for decode, k for a verify chunk).
    rows: u32 = 1,
    /// 本步各行的嵌入 token id：第 r 行读 `tok[r]`。
    ///
    /// 为什么是数组：embedding 查表是**按行选源地址**的，行号若作为 kernel
    /// 实参，录进图之后重放永远嵌入录制那一轮的行。让行号走控制块、由 kernel
    /// 在设备上读，节点实参才能全是模型常量。`rows` 给出有效前缀，其余填 0。
    tok: [ctl_tokens]u32 = @splat(0),

    // ---- 采样器字段 ----------------------------------------------------
    //
    // 原本是另一块常驻缓冲（`SampleCtl`），每步单独一次 H2D。合并进来的理由：
    // 采样 kernel 是图的**最后一个节点**，它和前面 65 层读的是同一时刻的状态、
    // 由同一次 `publishCtl` 在 launch 之前整块写好 —— 拆成两次 H2D 只是把
    // "每步要发的东西"分散到两处，没有任何好处。
    //
    // 前一半是输入（每步由主机写），后一半 `token_out`/`rng_out_*`/`flags`
    // 是 kernel 写回的结果（`dSampledToken` 在 graphEnd 之后读）。

    /// 词表大小（logits 长度）。
    vocab: i32 = 0,
    temperature_bits: i32 = 0,
    top_k: i32 = 0,
    top_p_bits: i32 = 0,
    /// 本步 PRNG 状态的起值（由内核推进后写回 `rng_out_*`）。
    rng_lo: i32 = 0,
    rng_hi: i32 = 0,
    /// kernel 写：采样出的 token id。
    token_out: i32 = 0,
    rng_out_lo: i32 = 0,
    rng_out_hi: i32 = 0,
    /// CDF 二分用的阈值。
    thresh_bits: i32 = 0,
    /// kernel 写：`k_plan` 决定的采样路径标志位。
    flags: i32 = 0,
    sel_prefix: i32 = 0,
    sel_mask: i32 = 0,
    sel_rank: i32 = 0,
    reserved0: i32 = 0,
    reserved1: i32 = 0,
};

/// 每步控制块里嵌入行号数组的长度。与 `src/backends/cuda/kernels/xd.h` 的
/// `XD_CTL_TOKENS` 是同一个事实（两边的 comptime / static_assert 互相钉住）。
///
/// 这个数不是随手取的：一次块前向最多读多少行 embedding 由引擎的
/// `spec_verify_rows` 决定（16），而 `logitsK`、GDN 状态快照槽数也都是按它
/// 预留的。取同一个上界，行号数组就不可能比块短。
pub const ctl_tokens: usize = 16;

comptime {
    // 设备块是 `int32_t[XD_CTL_INTS]` = 5 + XD_CTL_TOKENS + 16 = 37。
    // 必须与 `src/backends/cuda/kernels/xd.h` 的 `XD_CTL_INTS` 一致。
    std.debug.assert(@sizeOf(GraphCtl) == (5 + ctl_tokens + 16) * @sizeOf(i32));
    std.debug.assert(@alignOf(GraphCtl) == 4);
}

/// 采样器字段在控制块里的起始下标（以 int 为单位）。kernel 侧是
/// `src/backends/cuda/kernels/sample.cu` 的 `SCTL_*`，两边的 comptime / static_assert
/// 互相钉住。用来给设备指针做 `+ SCTL_BASE` 的偏移算术。
pub const sctl_base: usize = 5 + ctl_tokens;

/// 一次前向在设备后端眼里的三种形态。这是**显式**的阶段，引擎直接据它分支，
/// 不再靠"每个 op 自己查 `replayed` 再决定要不要发射"。
///
/// 参照 ds4 的 `ds4_gpu_decode_graph_begin()` 返回值：`-1` 直发、`0` 录制、
/// `1` 重放命中。关键在 `replay` 这一态的用法 —— 调用方看到它应当**直接跳过
/// 整段构建**，而不是把构建照跑一遍再让每个 op 空转返回。
pub const Phase = enum {
    /// 没有图：每个 op 照常发射。CPU 后端、prefill、图关闭时都是它。
    direct,
    /// 本步正在被录入一张图：op 必须照常发射，CUDA 才录得到。
    record,
    /// 本步已由图重放完成：**主机侧不要再构建任何东西**。
    replay,
};

/// **本步的上下文**，不是图本身。
///
/// 图存在后端按槽号索引的 `g_slots[slot].xd_gexec` 里，跨步存活；这个结构
/// 每步一个，携带 op 执行时需要的三件事：`slot` 指明动哪张图、`phase` 说明
/// 这一轮是直通还是在录制、`ctl` 是本步的标量。
///
/// 名字从 `Graph` 改成 `StepCtx`，因为旧名字让"给 `Engine.gctx` 赋值"看起来
/// 像是在换图 —— 它从来不是。参照实现（llama.cpp 的 `ctx`、ds4 的 `g`、
/// Strata 的 `stream`）都是这个角色：一个一路传下去的执行上下文。
pub const StepCtx = struct {
    /// 图文混排时 RoPE 使用逻辑坐标，KV 仍按物理行号追加。
    rope_position: ?[3]u32 = null,
    kind: GraphKind = .decode,
    ctl: GraphCtl = .{},
    /// 直通 prefill 的批量 embedding 行号列表（仅 `dequantRows` 使用）。
    /// 行数超过 `ctl_tokens` 时由引擎一次给全，后端据此批处理反量化；
    /// 图录制/重放路径行数不超过 `ctl_tokens`，走 `ctl.tok`，不使用本字段。
    tok_list: []const u32 = &.{},
    /// 本步是直发 / 正在录制 / 已重放。引擎据它**跳过整段构建**（见 `Phase`）。
    ///
    /// 历史：这里原来是一个 `replayed: bool`，每个 op 调 `graphGate(g)` 判断
    /// "要不要发射"。那让重放仍然要跑完整段前向 —— 65 层、约 2000 次 vtable
    /// 分派，全部空转。四个参考实现（llama.cpp / squid5090 / ds4 / Strata）都是
    /// 重放时主机侧只 `GraphLaunch` 一次，不做任何遍历。
    phase: Phase = .direct,
    /// Backend-defined slot index for this graph, carried **by the handle**
    /// rather than looked up from a "current graph" global.
    ///
    /// 为什么要放进句柄：开/收 span 会**嵌套**。草稿链与 verify 在
    /// `generateSpec` 里交替出现，若槽号存在后端的一个"当前槽"字段里，
    /// 内层退出时就把外层的当前槽覆盖了 — 外层收尾于是落到错误的槽上
    /// （实测：草稿槽永远停在 `.off`，草稿的 op 全落到主机侧又算一遍，
    /// 接受率 0%）。带上句柄之后嵌套天然正确，后端也不需要 `g_cur`。
    ///
    /// 直通图（`ptr == null`）不看它。
    slot: u8 = 0,

    /// The graph a caller passes when it wants the historical direct path.
    pub const direct = StepCtx{};
};

/// The hardware boundary.  One instance per loaded model.
///
/// Every method the engine calls during a forward pass is here; the engine
/// holds `*Exec` and never names a concrete backend.
pub const Exec = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        // ---- weight loading -------------------------------------------------
        /// Load one 2-D weight, keeping quantized tensors packed.
        loadLinear: *const fn (ctx: *anyopaque, name: []const u8) LoadError!LinearW,
        /// Release what `loadLinear`/`allocScratch` allocated.
        freeLinear: *const fn (ctx: *anyopaque, w: LinearW) void,
        /// 加载一个 LoRA 低秩旁路；后端复制/上传权重并返回句柄。
        loadLora: *const fn (ctx: *anyopaque, lora: LoraWeight) anyerror!LoraHandle,
        /// 释放 `loadLora` 创建的句柄；`LoraHandle.none` 是空操作。
        freeLora: *const fn (ctx: *anyopaque, h: LoraHandle) void,
        /// Load one 1-D f32 weight vector (a norm's gamma, a conv tap row,
        /// `ssm_a`, `dt_bias`, ...) by tensor name.  The returned `Buf` is a
        /// backend region -- a host pointer on a CPU backend, a device pointer
        /// on a device backend -- that the elementwise slots read directly; the
        /// engine keeps only this handle and never dereferences it.  The tensor
        /// is widened (f16/bf16/quant -> f32) and, on a device backend, uploaded
        /// ONCE here at load time, not per token.
        loadVecF32: *const fn (ctx: *anyopaque, tensor_name: []const u8) LoadError!Buf,
        /// Release what `loadVecF32` allocated.  A `Buf.empty` argument is a
        /// no-op (the sentinel the engine uses for an unallocated optional
        /// vector), so callers can free unconditionally.
        freeVec: *const fn (ctx: *anyopaque, v: Buf) void,

        // ---- activation scratch --------------------------------------------
        /// Allocate the per-token / per-chunk scratch the kernels need.
        /// `max_cols` is the widest row any weight in the model can have.
        allocScratch: *const fn (ctx: *anyopaque, max_cols: usize) anyerror!void,
        /// Grow scratch for a K-token prefill chunk.
        allocScratchK: *const fn (ctx: *anyopaque, max_cols: usize, k: usize) anyerror!void,
        freeScratch: *const fn (ctx: *anyopaque) void,

        /// A region of activation/state memory the backend owns.  The engine
        /// asks for regions by length and never owns the memory itself: a CPU
        /// backend allocates from its allocator and wraps the slice, a device
        /// backend allocates on the device.  Regions live as long as the model
        /// run, released by `freeScratch` (all of them at once).
        allocBuf: *const fn (ctx: *anyopaque, len: usize) anyerror!Buf,

        // ---- KV cache -------------------------------------------------------
        //
        // The full-attention KV cache is the one backend-owned region whose
        // LAYOUT depends on a model-level choice (`KvType`), so the engine
        // never does pointer arithmetic on it: it allocates through `allocKv`,
        // writes rows through `kvAppend`, and hands the WHOLE regions to
        // `attnDecode`/`attnChunk` (which already carry `slot`/`slot0` and
        // `kv_dim`, and so know how many rows are live).  `Buf.len` on the
        // returned regions is in f32 units (`ceil(bytes/4)`); only the
        // backend interprets the bytes.

        /// Storage format for this model's KV cache.  Must be set before the
        /// first `allocKv`/`kvAppend`/attention call; the backend keeps it for
        /// the whole run (one model load has one format).
        setKvType: *const fn (ctx: *anyopaque, t: KvType) void,
        /// Allocate one layer's KV cache: `max_seq` rows of `kv_dim` elements,
        /// in the format `setKvType` chose.  Replaces the historical two
        /// `allocBuf(max_seq * kv_dim)` calls; only the backend knows the
        /// format-dependent byte size.
        allocKv: *const fn (ctx: *anyopaque, kv_dim: usize, max_seq: usize) anyerror!KvRegion,
        /// Quantize `rows` f32 rows (in `src`, `kv_dim` wide, row-major) into
        /// the cache `dst` starting at row `slot`.  `dst` is the layer's WHOLE
        /// k or v region -- the backend strides it by its own row bytes, so the
        /// caller does no format-dependent arithmetic.
        ///
        /// Decode calls this with `rows = 1` per token; on a graph-replaying
        /// backend the destination advances one row per token exactly like the
        /// historical `copyRangeSlot` KV append (which this replaces).  Prefill
        /// calls it with `rows = k` for the chunk, outside any capture.
        kvAppend: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, slot: usize, kv_dim: usize, rows: usize) void,

        // ---- dequantization -------------------------------------------------
        /// Expand one row of a packed weight into `dst` (f32, `cols` wide).
        /// Used by the embedding lookup, which needs values rather than dots.
        dequantRow: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, w: QuantRow, row: usize) void,

        /// 展开 `g.ctl.rows` 行到连续排布的 `dst`，第 r 行是 `g.ctl.tok[r]` 的
        /// embedding。行号走**设备控制块**，所以这条路径可以录进图；循环调用
        /// `dequantRow` 做不到这一点（行号会被烘成录制时的值）。
        dequantRows: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, w: QuantRow) void,

        // ---- matvec ---------------------------------------------------------
        /// `out = W * x` with `W` packed, `x` `w.cols()` f32 values.  Both
        /// activation sides are `Buf`s, so on a device backend the input is the
        /// region the previous op wrote and the output is the region the next
        /// op reads: no PCIe between them.
        matvec: *const fn (g: StepCtx, ctx: *anyopaque, out: Buf, w: LinearW, x: Buf) void,
        /// `matvec(out[0..r], a, x)` then `matvec(out[r..2r], b, x)` as ONE
        /// device launch, when `a` and `b` are the *same* shape and type and
        /// their device ranges are adjacent (`a.dev + a_bytes == b.dev`), so the
        /// two are one `2r x cols` matrix in memory.
        ///
        /// Why this is worth an interface slot.  On the 27B's 48 recurrent
        /// layers `ssm_alpha.weight` and `ssm_beta.weight` are exactly that pair
        /// (verified for all 48 in the GGUF: `alpha.off + alpha.size ==
        /// beta.off`), 48x5120 q8_0 each.  Two launches of 255 KB apiece is
        /// 96 launches per token, and 255 KB does not even reach the launch
        /// floor: measured 3.1-4.4 us at 60-85 GB/s for EVERY block shape tried
        /// (/tmp/shp/bw2.cu, 24..192 blocks x 32..128 threads -- the 3 us is
        /// fixed latency, not traffic).  So 96 x 3.1 us, about 0.3 ms or 1.6% of
        /// the token, buys 25 MB/s of actual work.
        ///
        /// The fallback is two plain `matvec` calls, so a backend (or a GGUF)
        /// that cannot prove adjacency pays exactly what it paid before.
        matvecPair: *const fn (g: StepCtx, ctx: *anyopaque, out: Buf, a: LinearW, b: LinearW, x: Buf) void,
        /// Same, for `k` tokens at once: `out[j*rows + r] = W[r] . x_j`.
        matvecBatchK: *const fn (g: StepCtx, ctx: *anyopaque, out: Buf, w: LinearW, xK: Buf, k: usize) void,
        /// LoRA 旁路叠加：对 `tokens` 行执行
        ///   out[t * out_stride + o] += scale * Σ_r (Σ_i x[t * x_stride + i] A[r,i]) B[o,r]
        /// 其中 `x_stride = x.len / tokens`、`out_stride = out.len / tokens`，
        /// 要求不小于句柄中的 in_dim/out_dim。基座 matvec 必须先写入 out。
        /// 该操作必须是“只依赖输入、按固定地址写输出”的纯对齐操作，以便
        /// CUDA 显式图捕获时以固定指针录制。
        loraApply: *const fn (g: StepCtx, ctx: *anyopaque, h: LoraHandle, out: Buf, x: Buf, tokens: usize) void,

        /// Create the intra-op thread pool (CPU); a device backend ignores it.
        /// `nt` is the worker count, 1 = serial.
        setThreads: *const fn (ctx: *anyopaque, io: std.Io, nt: usize) void,

        // ---- elementwise / state kernels -------------------------------------
        //
        // These used to be plain Zig loops inside the engine, which required the
        // activations to live in host memory.  They are backend calls now: the
        // engine hands `Buf`s (regions the backend owns), so a device backend
        // runs the arithmetic on the device and activation never leaves it.
        // The CPU backend implements each slot with the same Zig loops the
        // engine used to contain, byte-for-byte (src/backends/cpu/elementwise.zig), so the
        // CPU path is bit-identical to the historical engine.

        /// out = x * rsqrt(mean(x^2) + eps) * w, all `n` wide.
        rmsnorm: *const fn (g: StepCtx, ctx: *anyopaque, out: Buf, x: Buf, w: Buf, eps: f32) void,
        /// `rows` consecutive `rmsnorm` calls on `out.span(r*h, h)` / `x.span(r*h, h)`.
        ///
        /// The ROW-BATCHED form: `out` and `x` are `rows * w.len` long and pack
        /// `rows` consecutive rows of `w.len` floats; `w` stays ONE row and is
        /// reused for every row.  Every row is normalised independently (its own
        /// sum of squares), so this is exactly `rows` consecutive `rmsnorm`
        /// calls on `out.span(r*h, h)` -- one host launch instead of `rows`.
        ///
        /// It is a SEPARATE slot rather than "infer rows from the lengths" (which
        /// `out.len == rows * w.len` would allow) because `copyRange` feeds host
        /// embedding rows through this vtable: a host-only `Buf` of length
        /// `rows * n` must NOT silently become a device launch.  A batch caller
        /// has to ask for the batch reading explicitly.
        rmsnormRows: *const fn (g: StepCtx, ctx: *anyopaque, out: Buf, x: Buf, w: Buf, rows: usize, eps: f32) void,
        /// `rows` consecutive `l2norm` calls on `x.span(r*n, n)`.  Same
        /// "explicit, never inferred" rule as `rmsnormRows`; each row's eps is
        /// inside its own sum, so the rows are fully independent.
        l2normRows: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf, n: usize) void,
        /// Rotate the 64-dim rotary block of a row in place (cross-half pairing).
        rope64: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf, pos: u32, base: f32) void,
        /// `rows` consecutive `rope64` calls on `x.span(r * heads * hd, heads * hd)`
        /// with `pos + r`, i.e. row r is prefill token `pos + r`.  `heads` is the
        /// head count PER ROW, so `x.len == rows * heads * hd`.  Same
        /// "explicit, never inferred" rule as `rmsnormRows`.
        ///
        /// PREFILL ONLY in practice: the decode path must keep issuing single-row
        /// `rope64` calls because the decode CUDA graph identifies and retargets
        /// those nodes by host-stub address (see `wk_func_rope64`).  Prefill
        /// never captures a graph, so the batch reading is free there.
        rope64Rows: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf, pos: u32, base: f32, rows: usize, heads: usize, hd: usize) void,
        /// RoPE over `rotary_dim` of each head, for architectures that are not
        /// Qwen3.5/3.8.  Qwen3 rotates the WHOLE head (`rotary_dim == hd`),
        /// so `rope64Rows` cannot express it.
        ///
        /// Separate slot on purpose: `rope64Rows` is what the decode CUDA graph
        /// identifies and retargets by host-stub address for Qwen3.5, and adding
        /// a parameter there would invalidate every captured node.  Backends
        /// that do not implement this may fall back to their CPU twin.
        ropeRows: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf, pos: u32, base: f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize) void,
        /// 配对（interleaved）RoPE：与 `ropeRows` 相同的行/头形状，但旋转的是
        /// 每个头 `rotary_dim` 内相邻的 (2j, 2j+1)，对应 llama.cpp
        /// `LLAMA_ROPE_TYPE_NORM`（GGUF 转换后的 Q/K 布局）。
        ropeRowsPairs: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf, pos: u32, base: f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize) void,
        /// x *= rsqrt(sum(x^2) + 1e-6)
        l2norm: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf) void,
        /// x *= s
        scaleVec: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf, s: f32) void,
        /// 逐元素 `x[i] = cap * tanh(x[i] / cap)`（`cap <= 0` 时不动）。
        softcap: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf, cap: f32) void,
        /// The GDN q/k normalisation as ONE launch: `nk` q rows at `x[0..]` and
        /// `nk` k rows at `x[k_offset..]`, each an independent l2norm of `kd`
        /// floats (eps inside the sum), then the q rows scaled by `qscale`.
        /// Bit-identical to `l2normRows(q)` + `l2normRows(k)` + `scaleVec(q)`,
        /// which is 3 launches where this is 1 -- and at 3.7 us per launch
        /// (measured, /tmp/shp/lch.cu) that matters: a decode token issues 1220
        /// kernels, so the 48 recurrent layers' 96 saved launches are 1.8% of
        /// the token.  Added after decode RoPE batching and the GDN l2norm fix
        /// had both landed; see docs in norm.cu.
        l2normQkScale: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf, nk: usize, kd: usize, k_offset: usize, qscale: f32) void,
        /// x = silu(x) in place
        siluInPlace: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf) void,
        /// out[i] *= silu(gate[i])
        mulSilu: *const fn (g: StepCtx, ctx: *anyopaque, out: Buf, gate: Buf) void,
        /// out[i] *= sigmoid(gate[i])
        mulSigmoid: *const fn (g: StepCtx, ctx: *anyopaque, out: Buf, gate: Buf) void,
        /// softmax over the whole slice
        softmax: *const fn (g: StepCtx, ctx: *anyopaque, x: Buf) void,
        /// dst[i] += src[i]
        addResid: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, src: Buf) void,
        /// SwiGLU: gate[i] = silu(gate[i]) * up[i], in place
        swiglu: *const fn (g: StepCtx, ctx: *anyopaque, gate: Buf, up: Buf) void,
        /// Gated Delta Net: one token of the causal conv (history `conv` is
        /// `y.len * 3` floats, oldest..newest) + silu, in place on `y`.
        convStep: *const fn (g: StepCtx, ctx: *anyopaque, conv: Buf, y: Buf, wconv: Buf, k: usize) void,
        /// Gated Delta Net: one token of the delta-rule state update.
        /// state is [nv, kd, vd] (kd == vd == 128), `k`/`q` are kd wide,
        /// `v`/`km`/`delta`/`out` are vd wide, per head.
        gdnStep: *const fn (g: StepCtx, ctx: *anyopaque, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf, gamma: f32, beta: f32, vd: usize) void,
        /// Batched `gdnStep`: the SAME per-head call, `heads` times, in one
        /// launch instead of `heads` launches (48 of them per token per layer on
        /// this model).  Semantics are defined as "for h in 0..heads-1: the
        /// `gdnStep` call that `h` would have made", so the CPU implementation
        /// here is literally that loop.
        ///
        /// Rows are *strided bases*, not a packed array: the engine's regions
        /// interleave (a v-head run of `vd` floats inside `qkv`, a
        /// `kd*vd` state block per head), so each operand gets an explicit
        /// element stride.  `heads`, `nk` and `kd`/`vd` are passed for the same
        /// "explicit, never inferred" reason as `rmsnormRows`.
        ///
        ///   state[*h*st_state .. +kd*vd]   the [kd, vd] matrix for head h
        ///   k     [kh*kd .. +kd],  kh = h % nk      (kv-head mapping: a v head
        ///   q     [kh*kd .. +kd]    reuses k head h%nk, and `q` is implicitly
        ///                                            scaled by 1/sqrt(kd))
        ///   v     [h*vd  .. +vd]
        ///   out   [h*vd  .. +vd]
        ///   km    [h*vd  .. +vd]   PER-HEAD scratch, `heads*vd` long
        ///   delta [h*vd  .. +vd]   PER-HEAD scratch, `heads*vd` long
        ///   gamma [h], beta [h]    per-head scalars, in backend regions
        ///
        /// `km`/`delta` must be per-head (stride vd): with a single shared `vd`
        /// buffer the `heads` blocks would race, and the wrong answer would be
        /// silent.  The caller sizes them.
        ///
        /// `gamma`/`beta` are `Buf`s, i.e. backend regions (device memory on a
        /// device backend) of at least `heads` floats -- `gdnGamma`'s output
        /// and its in-place sigmoid(b) write-back respectively.  Passing them
        /// as regions is what keeps a token from making `2 * heads` floats of
        /// PCIe round trip per GDN layer (read back for an `f32` argument,
        /// then re-uploaded): a device backend just reads its own memory.
        ///
        /// Their CONTENTS change every token (per-layer, per-position), so they
        /// must NEVER be routed through a `devConst`-style cache: those key on
        /// pointer identity and never re-upload, which would silently serve the
        /// first layer's coefficients forever.
        gdnStepRows: *const fn (g: StepCtx, ctx: *anyopaque, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
            gamma: Buf, beta: Buf, heads: usize, nk: usize, kd: usize, vd: usize) void,

        /// Chunk-wide twin of `gdnStepRows` for prefill: `rows` successive state
        /// steps in ONE call.  Row r is exactly the `gdnStepRows` call on the
        /// r-th slice of every strided operand, and the steps are inherently
        /// SEQUENTIAL (`state` is carried from row to row), so this is not a
        /// parallelism win -- it is a LAUNCH-count win.
        ///
        /// Rationale, measured: the per-token loop issued `rows` launches of a
        /// ~4 us kernel per GDN layer.  On a 525-token prefill that is 10,500
        /// launches whose device time totalled 42 ms while the wall clock they
        /// occupied was 641 ms -- the host could not submit them fast enough.
        /// Deleting the loop entirely (wrong results, measurement only) took
        /// prefill from 299 to 453 tok/s, which puts the whole launch overhead
        /// at ~594 ms.  Fusing the loop into the kernel recovers it without
        /// touching the arithmetic: same statements, same __fmul_rn/__fadd_rn
        /// pinning, same i-order, only the row index becomes a loop variable.
        ///
        /// `gamma`/`beta` are per-head coefficient rows (`heads` floats each
        /// per token), so they stride the same way `out` does.
        ///
        /// Explicit strides: `k` and `q` live inside one `qkv` row of
        /// `2*nk*kd + heads*vd` floats, so their per-token stride is the whole
        /// row, NOT `nk*kd`.  Inferring it from the buffer length would read the
        /// gate half as if it were the next token's k.
        gdnStepRowsChunk: *const fn (g: StepCtx, ctx: *anyopaque, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
            gamma: Buf, beta: Buf, heads: usize, nk: usize, kd: usize, vd: usize, rows: usize,
            k_stride: usize, v_stride: usize, q_stride: usize) void,

        /// `gdnStepRowsChunk` 加"每行结束后写一份状态快照"。
        ///
        /// 目的（推测解码）：verify 块把 `k` 行推进状态，但只有被接受的
        /// `r <= k` 行该留下。没有快照时回滚要在每一层重跑 `r` 行递推
        /// （实测占 MTP 总时间 73.9%）；有快照时回滚只是把 state 视图指到
        /// 第 `r` 个槽——零计算、零拷贝。与 llama.cpp 的 `n_rs_seq` 同一交易。
        ///
        ///   * `snap` 是 `nsnap * heads * kd * vd`，槽 `t` = 跑完第 t+1 行之后
        ///     的状态。第 0 行**之前**的状态不写（调用方自己有）。
        ///   * 空 `snap` 表示不要快照；被拒绝的形状同样退化为普通 chunk 递推。
        gdnStepRowsSnap: *const fn (g: StepCtx, ctx: *anyopaque, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
            gamma: Buf, beta: Buf, snap: Buf, heads: usize, nk: usize, kd: usize, vd: usize, rows: usize,
            k_stride: usize, v_stride: usize, q_stride: usize) void,

        /// Full-attention decode for one token: scores against the KV rows,
        /// softmax, PV accumulation into `gout`, then the sigmoid gate.  `kcache`
        /// / `vcache` are this layer's WHOLE KV regions (`kv_dim` elements per
        /// token row, `slot+1` rows written so far); the backend strides them in
        /// its own `KvType` layout.
        attnDecode: *const fn (g: StepCtx, ctx: *anyopaque, q: Buf, gate: Buf, kcache: Buf, vcache: Buf,
            att: Buf, gout: Buf, slot: usize, heads: usize, gqa: usize, hd: usize,
            kv_dim: usize, scale: f32) void,
        /// Chunk-wide twin of `attnDecode` for prefill: `rows` tokens in ONE call
        /// instead of `rows` calls.
        ///
        /// `q`/`gate`/`gout` are `rows * heads * hd` (row r at
        /// `r*heads*hd + h*hd`).  Row r attends to cache rows `[0, slot0+r]`
        /// inclusive, so the rows are still ordered inside the backend -- what
        /// this removes is the per-token KERNEL BOUNDARY, not the dependency
        /// (8400 launches -> 16 for a 525-token 27B prefill).
        ///
        /// PRECONDITIONS the caller owns (this does the score/softmax/PV/gate
        /// only): q/k RoPE, q_norm/k_norm and the [q|gate] deinterleave are done
        /// chunk-wide already, and `kcache`/`vcache` are the layer's WHOLE
        /// regions, holding rows `[0, slot0+rows)` (the chunk's own k/v
        /// included).  `att` is scratch, unused by the CUDA
        /// path; a backend may need it and may grow it.
        ///
        /// Equivalent to calling `attnDecode` once per row with
        /// `slot = slot0 + r`, ULP for ULP -- the CUDA kernel was gated against
        /// exactly that (`/tmp/gate_attn_chunk.cu`: 23 rows, bit-identical).
        attnChunk: *const fn (g: StepCtx, ctx: *anyopaque, q: Buf, gate: Buf, kcache: Buf, vcache: Buf,
            att: Buf, gout: Buf, slot0: usize, rows: usize, heads: usize, gqa: usize,
            hd: usize, kv_dim: usize, scale: f32) void,
        /// 与 `attnDecode` 相同，但只 attend 最近的 `window` 行（滑动窗口注意力）：
        /// 观看 cache 行 `[max(0, slot+1-window), slot]`。`window == 0` 等价于
        /// 不限制（即 `attnDecode`）。其余参数语义与 `attnDecode` 一致。
        attnDecodeWindow: *const fn (g: StepCtx, ctx: *anyopaque, q: Buf, gate: Buf, kcache: Buf, vcache: Buf,
            att: Buf, gout: Buf, slot: usize, window: usize, heads: usize, gqa: usize,
            hd: usize, kv_dim: usize, scale: f32) void,
        /// `attnChunk` 的滑动窗口版本：行 r 只 attend `[max(0, slot0+r+1-window), slot0+r]`。
        /// `window == 0` 等价于 `attnChunk`。
        attnChunkWindow: *const fn (g: StepCtx, ctx: *anyopaque, q: Buf, gate: Buf, kcache: Buf, vcache: Buf,
            att: Buf, gout: Buf, slot0: usize, rows: usize, window: usize, heads: usize, gqa: usize,
            hd: usize, kv_dim: usize, scale: f32) void,
        /// GDN per-token beta/gamma from the raw a/b projections.
        gdnGamma: *const fn (g: StepCtx, ctx: *anyopaque, a_raw: Buf, b_raw: Buf, ssm_a: Buf, dt_bias: Buf, gamma: Buf, nv: usize) void,

        /// GDN chunk prelude: the three per-token GDN steps that do NOT depend on
        /// the running state, done for a whole prefill chunk in a handful of
        /// launches instead of per token.
        ///
        /// `forwardGdnCore` needs `tokens` x {convStep, gdnGamma, l2norm(x 2
        /// runs x nk_reps), scaleVec(x nk_reps)} before the first `gdnStepRows`.
        /// None of those read or write `state`, and `gdnStepRows` only *reads*
        /// qkv -- it writes state/km/delta/out -- so they can all run up front.
        /// The one genuine coupling is the conv history: token t's taps read what
        /// token t-1 shifted in, so a backend MUST process the tokens in ascending
        /// order (the CUDA kernel does, inside one thread per channel).
        ///
        /// Semantics are defined as exactly the CPU bodies below, so a backend
        /// is free to fuse/launch as it likes as long as the numbers match.
        /// Every region is `tokens` rows of `row_stride` floats:
        ///   qkv   [t*row_stride .. +conv_dim]   conv + silu applied in place
        ///   ab    [t*a_stride .. +nv]           a, and [t*b_stride .. +nv] b
        ///   gamma [t*gamma_stride .. +nv]       written by gamma, shared by tokens
        ///   l2q   [t*row_stride + row_offset .. ] the q run, normalised nk_reps
        ///   l2k   [t*row_stride + kq_offset ..]  the k run, same
        /// `nk_reps` is `nv / nk` and is applied to each run in exactly the order
        /// the per-head loop did (q then k, then the q scale, repeated).
        gdnPrefillCore: *const fn (g: StepCtx, ctx: *anyopaque, qkv: Buf, conv: Buf, wconv: Buf,
            ab: Buf, ssm_a: Buf, dt_bias: Buf, gamma: Buf,
            tokens: usize, conv_dim: usize, ab_a_offset: usize, ab_b_offset: usize,
            ab_stride: usize, gamma_stride: usize,
            kq_dim: usize, nv: usize, nk: usize, kd: usize, conv_k: usize, eps: f32) void,
        /// Region-to-region copy (KV writes, GDN state snapshots): a device
        /// backend maps this to cudaMemcpy, so a snapshot never touches host.
        copyRange: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, src: Buf) void,

        /// 拷贝 `g.ctl.rows` 行、每行 `row_elems` 个 f32；`cap` 是 `dst` 能装下
        /// 的上界。行数走**设备控制块**，所以录进图之后 k 变化仍然正确 ——
        /// `copyRange` 的长度是主机实参，会被烘死成录制那一轮的 k。
        copyRowsCtl: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, row_elems: usize) void,
        /// 行搬运：`rows` 行每行 `width` 个 f32，从连续 `src` 写到目标
        /// 每行跨距 `dst_stride` 的位置（特征拼接等）。`dst` 的指针是第 0 行
        /// 的起始位置，总容量由调用方保证。
        copyRowsStrided: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, rows: usize, width: usize, dst_stride: usize) void,
        /// 环形写：`src` 连续 `rows` 行每行 `width` 个 f32 写到 `dst`（`cap` 行的环）
        /// 的位置 `pos % cap` 起，回绕覆盖。
        ringWrite: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, pos: usize, rows: usize, width: usize, cap: usize) void,
        /// 动态分组 token 卷积（DFlash2）：对 `rows` 个连续 token，通道 c 在行 p 的
        /// 输出为 Σ_{tap<=p} (coeff[p, side, tap, c/group_size] + base[side, tap, c])
        /// * hidden[p - tap, c]。coeff 每 token 一段 `2*kernel*groups`（[side][tap][group]），
        /// base 为 `[2][kernel][hidden_size]`。
        tokenConv: *const fn (g: StepCtx, ctx: *anyopaque, out: Buf, hidden: Buf, coeff: Buf, base: Buf, rows: usize, hidden_size: usize, kernel: usize, groups: usize, side: usize) void,
        /// 块内非因果滑动窗口注意力（DFlash2 草稿）：行 t（位置 `pos0+t`）可见
        /// key 位置 `[max(0, pos0+t+1-window), pos0+rows)`，K/V 为 f32，可按
        /// `ring_cap` 回绕；无 sigmoid gate。`q`/`out` 为 `rows * heads * hd`。
        attnBlock: *const fn (g: StepCtx, ctx: *anyopaque, q: Buf, kcache: Buf, vcache: Buf, out: Buf, pos0: usize, rows: usize, window: usize, ring_cap: usize, heads: usize, gqa: usize, hd: usize, kv_dim: usize, scale: f32) void,
        /// `copyRange` whose destination advances once per token: the KV cache
        /// append, `dst = cache.k/v + slot * kv_dim`.
        ///
        /// Identical to `copyRange` for every backend except one that replays a
        /// captured schedule.  Such a backend snapshots a launch's arguments,
        /// and a destination that moves per token would then be re-recorded to
        /// the capture token's row forever -- the cache never grows and each
        /// token attends to the prefix it saw the first time.  Wrong numbers, no
        /// error, so the slot has to be declared rather than inferred: a bare
        /// device pointer carries no trace of which row of which cache it is.
        copyRangeSlot: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, slot: usize) void,
        /// Split the interleaved `attn_q` projection into `q` and `gate`.
        ///
        /// The GGUF `attn_q` rows are ordered `[h][q_head | gate_head]` -- one
        /// `hd`-wide q block then one `hd`-wide gate block per head -- because
        /// upstream packs them that way; nothing in the engine wants that
        /// layout, both `q` and `gate` are consumed per head.  Doing it as
        /// `2*heads` `copyRange` calls costs one launch per 1 KB on a device
        /// backend (`PROF-COPY`: 768 calls/token, 99% of the `copy_range`
        /// slot), so it gets its own slot and moves the whole `2*q_dim` in one
        /// go.
        ///
        /// `dst_q.len == dst_gate.len == heads*hd`, `src.len == 2*heads*hd`.
        deinterleaveQG: *const fn (g: StepCtx, ctx: *anyopaque, dst_q: Buf, dst_gate: Buf, src: Buf, heads: usize, hd: usize) void,
        /// Chunk-wide twin of `deinterleaveQG`: `tokens` rows in ONE call.
        /// Row t's `[q|gate]` block starts `t * 2 * heads * hd` floats into
        /// `src`, and row t's q/gate start `t * heads * hd` into each output.
        /// Pure move, no arithmetic -- exactly `tokens` per-row calls.
        deinterleaveQGStrided: *const fn (g: StepCtx, ctx: *anyopaque, dst_q: Buf, dst_gate: Buf, src: Buf, heads: usize, hd: usize, tokens: usize) void,
        /// Copy a host tensor row into a backend region (the f32 embedding row
        /// when token_embd is unquantized).
        copyFromHost: *const fn (g: StepCtx, ctx: *anyopaque, dst: Buf, src: []const f32) void,
        /// Copy a small backend region back into a host slice.
        ///
        /// NOT on the per-token path any more: its one historical user was the
        /// per-layer `nv` scalars (`beta`/`gamma`) that `gdnGamma` produces on
        /// the backend, which `gdnStepRows` now takes as `Buf`s and reads on
        /// the device.  It survives for diagnostics and for callers that
        /// genuinely need a host copy of a small region (tests, `WUKONG_DUMP_*`
        /// style tooling, debug paths).  Never use it to bring activations
        /// back -- that is what P2c removed, and a device->host copy also
        /// serialises the stream.
        copyOut: *const fn (g: StepCtx, ctx: *anyopaque, dst: []f32, src: Buf) void,
        /// Zero a region (reset of the conv history / GDN state).
        zeroBuf: *const fn (g: StepCtx, ctx: *anyopaque, buf: Buf) void,
        /// Greedy argmax over logits.  On a device backend this runs on the
        /// device and the token id is the only thing that comes back.
        argmax: *const fn (g: StepCtx, ctx: *anyopaque, logits: Buf) u32,
        /// `argmax` plus the top-1 softmax probability, for the speculative
        /// drafter's confidence early stop.  `p` receives a value in (0, 1];
        /// a backend that cannot produce it cheaply reports 1.0, which makes
        /// the stop a no-op rather than changing any output.
        argmaxConf: *const fn (g: StepCtx, ctx: *anyopaque, logits: Buf, p: *f32) u32,
        /// `rows` independent argmaxes over `rows * vocab` contiguous logits
        /// (the batched speculative verify's output), written to `out[0..rows)`.
        ///
        /// A separate slot rather than `rows` calls to `argmax` because on a
        /// device each `argmax` ends in a BLOCKING read-back: measured on 27B
        /// MTP, five per-row calls cost 6.5 ms of host wait each against a 9 us
        /// kernel.  One launch + one copy removes that.
        argmaxRows: *const fn (g: StepCtx, ctx: *anyopaque, logits: Buf, rows: usize, out: []u32) void,
        /// Sampling.  The policy/PRNG object stays in the engine (set from the
        /// CLI); the backend runs the algorithm wherever the logits live, so a
        /// device backend samples on the device and returns a 4-byte token id.
        /// Passing the sampler by pointer keeps its PRNG state advancing
        /// identically on both paths.
        sample: *const fn (g: StepCtx, ctx: *anyopaque, logits: Buf, scratch: Buf, sp: *sampler.Sampler) u32,


        // ---- explicit compute graph (XG) ------------------------------------
        //
        // 录制与重放是**两个显式动作**，不是"每步进来问一次该录还是该放"。
        // 调用方（`Engine` 的 `decode` / `draft` / `verify`）这样用：
        //
        //     if (!hasGraph(slot)) {
        //         beginRecord(slot);      // 开 capture
        //             ...构建整段前向...   // op 照常发射，CUDA 记录它们
        //         endRecord(slot);        // 关 capture + instantiate（仅此而已）
        //     }
        //     publishCtl(slot, ctl);      // 一次 H2D，位置 + 采样参数
        //     launch(slot);               // 纯 GraphLaunch
        //
        // 录制那一轮同样要 `publishCtl` + `launch`（capture 不执行 kernel，
        // 不 launch 这一轮就没有任何计算发生），所以两轮走同一段收尾。
        //
        // 参照实现都是这个形态：llama.cpp 重放时不进逐节点循环
        // （`ggml-cuda.cu:5529`），squid5090 两条互斥路径（`engine.zig:1091`），
        // ds4 的 `if (state == 1) return true`（`ds4.c:43133`），Strata 的
        // `CapturedGraph::launch`（`graph.cpp:77`）。

        /// 这个槽里是否已有一张可重放的图。
        hasGraph: *const fn (ctx: *anyopaque, slot: u8) bool,
        /// 丢弃所有已录制的图（保留流/事件资源）。adapter 切换等会改变
        /// 图内固化的权重指针时必须调用；下一次使用会重新录制。
        invalidateGraphs: *const fn (ctx: *anyopaque) void,
        /// 打开 capture。这一轮随后发出的每个 op 都会被录进图；**不执行**。
        /// 槽里已有一张图时先销毁它（形状变了就必须重录）。
        ///
        /// 返回本步的 `StepCtx`：`phase = .record`。**调用方必须把它赋给
        /// `Engine.gctx`** —— 各 op 用 `g.phase == .record` 判断"我现在是在
        /// 录制吗"（例如 `dequantRow` 走设备行号还是主机行号）。capture 打不开
        /// 时返回 `phase = .direct` 的上下文，那一轮就退化成直通。
        beginRecord: *const fn (ctx: *anyopaque, slot: u8, ctl: GraphCtl) StepCtx,
        /// 关 capture 并 instantiate。**只做这两件事** —— 不发布、不 launch。
        /// 失败时槽保持"没有图"，随后的 `launch` 是空操作。
        endRecord: *const fn (ctx: *anyopaque, slot: u8) void,
        /// 把本步的标量（位置 + 采样参数）一次 H2D 写进设备控制块。
        /// 必须在 capture **之外**、`launch` **之前**。
        publishCtl: *const fn (ctx: *anyopaque, slot: u8, ctl: GraphCtl) void,
        /// 纯 `GraphLaunch`：不判断、不重录、不改节点。
        launch: *const fn (ctx: *anyopaque, slot: u8) void,

        /// The token this step's `sample` produced, valid AFTER `graphEnd`.
        ///
        /// `sample` runs INSIDE the graph span (it is the graph's last node) so a
        /// device backend can capture it, but getting the id to the host is a
        /// blocking D2H that neither can be recorded (a captured copy replays the
        /// same id forever) nor legally performed while the stream is capturing.
        /// So the split is: `sample` launches and returns 0 on a device backend;
        /// this slot performs the one 4-byte read after the graph has been
        /// closed.  A backend that samples eagerly (the CPU one) returns the
        /// value `sample` already produced, i.e. an identity.
        /// `sp` 是本步的采样器。**显式传进来而不是让后端记着上一步是谁**：
        /// 重放轮不会执行 `sample`（它已在图里），如果后端靠上一次调用留下的
        /// 指针，正确的代价就是"碰巧同一个对象"，换一个 sampler 就静默读错。
        sampledToken: *const fn (ctx: *anyopaque, sp: *sampler.Sampler) u32,

        /// 草稿链的**一步**：发布本步标量 → 首次则录制 → 重放 → 把
        /// `(argmax, 最高概率)` 这 12 字节读回主机。
        ///
        /// 顺序是硬约束：那次读是阻塞 D2H，只能发生在 launch 之后、下一次发布
        /// 之前。所以这三件事必须由后端一次做完，不能让引擎在中间穿插原语。
        draftStep: *const fn (ctx: *anyopaque, slot: u8, ctl: GraphCtl) void,
        /// 同 `draftStep`，但**不进图**：发布标量 → 直通构建一遍 → 就地读回。
        ///
        /// 这是 `$WUKONG_XD_DRAFT` 关着时走的路，也是草稿图还不正确时的默认。
        /// 与 `draftStep` 分开而不是让后端自己判断"要不要录"：录/放是显式动作，
        /// 引擎决定用哪条（见 `AGENTS.md` §5.bb）。
        draftStepDirect: *const fn (ctx: *anyopaque, slot: u8, ctl: GraphCtl) void,
        /// 上一步 `draftStep` 留下的 `(token, p)`；只在 `draftStep` 之后调用。
        draftPick: *const fn (ctx: *anyopaque, p: *f32) u32,
        /// 草稿链单步"录什么"：`draftStep` 首次遇到某个槽时回调它来构建节点。
        ///
        /// 为什么由引擎给：草稿头的层结构、输入缓冲、lm_head 都在引擎里，后端
        /// 只有"图怎么录、怎么放、怎么读回"的知识。回调里的 `g` 是本次录制的
        /// 句柄（`phase == .record`，图关闭时为 `.direct`）。
        setDraftBuild: *const fn (ctx: *anyopaque, build: ?*const fn (opctx: *anyopaque, g: StepCtx) void, opctx: *anyopaque) void,
        /// 调试用（`WUKONG_TAPDBG`）：在设备侧记 `src` 的首元素，不打断流序。
        probeRecord: *const fn (ctx: *anyopaque, src: Buf) void,
        probeDump: *const fn (ctx: *anyopaque, out: []f32) usize,

        /// Mark a phase boundary in the pool's timing counters (no-op for a
        /// device backend, which reports its own timings).
        profPhase: *const fn (ctx: *anyopaque, on: bool) void,
        profReset: *const fn (ctx: *anyopaque) void,
        /// End of the prefill loop.  A CPU backend ignores it (its pool
        /// profiler already separates the phases); the CUDA backend uses it to
        /// close its GPU-side prefill window, because `profPhase(false)` only
        /// fires after the decode loop and would fold decode into prefill.
        profPrefillEnd: *const fn (ctx: *anyopaque) void,


        // ---- introspection --------------------------------------------------
        name: *const fn (ctx: *anyopaque) []const u8,
        /// Human-readable one-liner for the tier actually in use.
        describe: *const fn (ctx: *anyopaque) []const u8,
        /// Restrict implementation, e.g. "baseline"/"avx2"/"avx512".
        setTier: *const fn (ctx: *anyopaque, tier: []const u8) void,

        // ---- profiling ------------------------------------------------------
        /// Matvec-domain counters, printed at shutdown when profiling is on.
        reportProfile: *const fn (ctx: *anyopaque) void,
        /// One-shot *complete* profile dump, called by `Engine.profBackendReport`
        /// at a caller-chosen point (the CLI calls it right after `generate`
        /// returns, gated on `$WUKONG_PROF`).
        ///
        /// Separate from `reportProfile` because that one is the host pool's
        /// table and is also what a device backend's `deinit` would print; the
        /// engine is arena-allocated, so `deinit` never runs on the CLI path and
        /// a device backend's per-type / `PROF-SLOT` / `PROF-COPY` tables would
        /// otherwise only appear at an internal trigger point (`% 500` matvecs,
        /// or the closing of the prefill window) -- which a long EOS-less decode
        /// never reaches, leaving the run with a single header line.
        profReport: *const fn (ctx: *anyopaque) void,
    };

    // Convenience forwarding.  Kept trivial on purpose: these are called on
    // the hot path, so each one is a single indirect call.

    pub fn loadLinear(self: Exec, tensor_name: []const u8) LoadError!LinearW {
        return self.vtable.loadLinear(self.ptr, tensor_name);
    }
    pub fn freeLinear(self: Exec, w: LinearW) void {
        self.vtable.freeLinear(self.ptr, w);
    }
    pub fn loadVecF32(self: Exec, tensor_name: []const u8) LoadError!Buf {
        return self.vtable.loadVecF32(self.ptr, tensor_name);
    }
    pub fn freeVec(self: Exec, v: Buf) void {
        self.vtable.freeVec(self.ptr, v);
    }
    pub fn allocScratch(self: Exec, max_cols: usize) anyerror!void {
        return self.vtable.allocScratch(self.ptr, max_cols);
    }
    pub fn allocScratchK(self: Exec, max_cols: usize, k: usize) anyerror!void {
        return self.vtable.allocScratchK(self.ptr, max_cols, k);
    }
    pub fn freeScratch(self: Exec) void {
        self.vtable.freeScratch(self.ptr);
    }
    pub fn allocBuf(self: Exec, len: usize) anyerror!Buf {
        return self.vtable.allocBuf(self.ptr, len);
    }
    pub fn setKvType(self: Exec, t: KvType) void {
        self.vtable.setKvType(self.ptr, t);
    }
    pub fn allocKv(self: Exec, kv_dim: usize, max_seq: usize) anyerror!KvRegion {
        return self.vtable.allocKv(self.ptr, kv_dim, max_seq);
    }
    /// Quantize `rows` f32 rows into the KV cache `dst` at row `slot`; see
    /// `VTable.kvAppend`.
    pub fn kvAppend(self: Exec, g: StepCtx, dst: Buf, src: Buf, slot: usize, kv_dim: usize, rows: usize) void {
        self.vtable.kvAppend(g, self.ptr, dst, src, slot, kv_dim, rows);
    }
    pub fn dequantRow(self: Exec, g: StepCtx, dst: Buf, w: QuantRow, row: usize) void {
        self.vtable.dequantRow(g, self.ptr, dst, w, row);
    }
    /// 展开 `g.ctl.rows` 行，行号取 `g.ctl.tok[r]`（见 `VTable.dequantRows`）。
    pub fn dequantRows(self: Exec, g: StepCtx, dst: Buf, w: QuantRow) void {
        self.vtable.dequantRows(g, self.ptr, dst, w);
    }
    pub fn matvec(self: Exec, g: StepCtx, out: Buf, w: LinearW, x: Buf) void {
        self.vtable.matvec(g, self.ptr, out, w, x);
    }
    /// Two same-shape matvecs over adjacent weights, as one launch when the
    /// backend can prove the layout.  `out` is `2*rows` long, `a`'s result
    /// first.  Semantically identical to two `matvec` calls.
    pub fn matvecPair(self: Exec, g: StepCtx, out: Buf, a: LinearW, b: LinearW, x: Buf) void {
        self.vtable.matvecPair(g, self.ptr, out, a, b, x);
    }
    pub fn matvecBatchK(self: Exec, g: StepCtx, out: Buf, w: LinearW, xK: Buf, k: usize) void {
        self.vtable.matvecBatchK(g, self.ptr, out, w, xK, k);
    }
    pub fn loadLora(self: Exec, lora: LoraWeight) anyerror!LoraHandle {
        return self.vtable.loadLora(self.ptr, lora);
    }
    pub fn freeLora(self: Exec, h: LoraHandle) void {
        if (h.attached()) self.vtable.freeLora(self.ptr, h);
    }
    pub fn loraApply(self: Exec, g: StepCtx, h: LoraHandle, out: Buf, x: Buf, tokens: usize) void {
        if (h.attached() and tokens > 0) self.vtable.loraApply(g, self.ptr, h, out, x, tokens);
    }
    pub fn rmsnorm(self: Exec, g: StepCtx, out: Buf, x: Buf, w: Buf, eps: f32) void {
        self.vtable.rmsnorm(g, self.ptr, out, x, w, eps);
    }
    /// See `VTable.rmsnormRows`: `out` / `x` are `rows * w.len` long, `w` is one
    /// row.  Equivalent to `rows` calls of `rmsnorm` on consecutive sub-rows.
    pub fn rmsnormRows(self: Exec, g: StepCtx, out: Buf, x: Buf, w: Buf, rows: usize, eps: f32) void {
        self.vtable.rmsnormRows(g, self.ptr, out, x, w, rows, eps);
    }
    pub fn rope64(self: Exec, g: StepCtx, x: Buf, pos: u32, base: f32) void {
        self.vtable.rope64(g, self.ptr, x, pos, base);
    }
    /// See `VTable.rope64Rows`: `x` is `rows * heads * hd` long, row r (prefill
    /// token `pos + r`) is `heads * hd` floats.
    pub fn rope64Rows(self: Exec, g: StepCtx, x: Buf, pos: u32, base: f32, rows: usize, heads: usize, hd: usize) void {
        self.vtable.rope64Rows(g, self.ptr, x, pos, base, rows, heads, hd);
    }
    /// RoPE over `rotary_dim` of each head (`rotary_dim == 64` reproduces
    /// `rope64Rows` exactly).
    pub fn ropeRows(self: Exec, g: StepCtx, x: Buf, pos: u32, base: f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize) void {
        self.vtable.ropeRows(g, self.ptr, x, pos, base, rows, heads, hd, rotary_dim);
    }
    /// 配对（interleaved）RoPE，见 `VTable.ropeRowsPairs`。
    pub fn ropeRowsPairs(self: Exec, g: StepCtx, x: Buf, pos: u32, base: f32, rows: usize, heads: usize, hd: usize, rotary_dim: usize) void {
        self.vtable.ropeRowsPairs(g, self.ptr, x, pos, base, rows, heads, hd, rotary_dim);
    }
    pub fn l2norm(self: Exec, g: StepCtx, x: Buf) void {
        self.vtable.l2norm(g, self.ptr, x);
    }
    /// See `VTable.l2normRows`: `x` is `rows * n` long.  Equivalent to `rows`
    /// calls of `l2norm` on `x.span(r*n, n)`.
    pub fn l2normRows(self: Exec, g: StepCtx, x: Buf, n: usize) void {
        self.vtable.l2normRows(g, self.ptr, x, n);
    }
    pub fn scaleVec(self: Exec, g: StepCtx, x: Buf, s: f32) void {
        self.vtable.scaleVec(g, self.ptr, x, s);
    }
    /// 逐元素 `x[i] = cap * tanh(x[i] / cap)`（`cap <= 0` 时不动）。
    pub fn softcap(self: Exec, g: StepCtx, x: Buf, cap: f32) void {
        self.vtable.softcap(g, self.ptr, x, cap);
    }
    /// One-launch form of `l2normRows(x[0..nk*kd], kd)`,
    /// `l2normRows(x[k_offset..k_offset+nk*kd], kd)` and
    /// `scaleVec(x[0..nk*kd], qscale)`.  The eps is the GDN one (1e-6), which
    /// the three-call form also uses via `l2normRows`.
    pub fn l2normQkScale(self: Exec, g: StepCtx, x: Buf, nk: usize, kd: usize, k_offset: usize, qscale: f32) void {
        self.vtable.l2normQkScale(g, self.ptr, x, nk, kd, k_offset, qscale);
    }
    pub fn siluInPlace(self: Exec, g: StepCtx, x: Buf) void {
        self.vtable.siluInPlace(g, self.ptr, x);
    }
    pub fn mulSilu(self: Exec, g: StepCtx, out: Buf, gate: Buf) void {
        self.vtable.mulSilu(g, self.ptr, out, gate);
    }
    pub fn mulSigmoid(self: Exec, g: StepCtx, out: Buf, gate: Buf) void {
        self.vtable.mulSigmoid(g, self.ptr, out, gate);
    }
    pub fn softmax(self: Exec, g: StepCtx, x: Buf) void {
        self.vtable.softmax(g, self.ptr, x);
    }
    pub fn addResid(self: Exec, g: StepCtx, dst: Buf, src: Buf) void {
        self.vtable.addResid(g, self.ptr, dst, src);
    }
    pub fn swiglu(self: Exec, g: StepCtx, gate: Buf, up: Buf) void {
        self.vtable.swiglu(g, self.ptr, gate, up);
    }
    pub fn convStep(self: Exec, g: StepCtx, conv: Buf, y: Buf, wconv: Buf, k: usize) void {
        self.vtable.convStep(g, self.ptr, conv, y, wconv, k);
    }
    pub fn gdnStep(self: Exec, g: StepCtx, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf, gamma: f32, beta: f32, vd: usize) void {
        self.vtable.gdnStep(g, self.ptr, state, k, v, q, km, delta, out, gamma, beta, vd);
    }
    /// Batched `gdnStep` -- see `VTable.gdnStepRows` for the per-head strides.
    /// Byte-for-byte the `heads` single calls it replaces; the engine uses this
    /// one (the single-row slot is kept for fallback and for A/B).
    pub fn gdnStepRows(self: Exec, g: StepCtx, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
                       gamma: Buf, beta: Buf, heads: usize, nk: usize, kd: usize, vd: usize) void {
        self.vtable.gdnStepRows(g, self.ptr, state, k, v, q, km, delta, out, gamma, beta, heads, nk, kd, vd);
    }
    /// See `VTable.gdnStepRowsChunk`: `rows` sequential `gdnStepRows` steps in
    /// one call, on the successive slices of every strided operand.
    pub fn gdnStepRowsChunk(self: Exec, g: StepCtx, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
                            gamma: Buf, beta: Buf, heads: usize, nk: usize, kd: usize, vd: usize,
                            rows: usize, k_stride: usize, v_stride: usize, q_stride: usize) void {
        self.vtable.gdnStepRowsChunk(g, self.ptr, state, k, v, q, km, delta, out, gamma, beta, heads, nk, kd, vd, rows, k_stride, v_stride, q_stride);
    }
    /// `gdnStepRowsChunk` 加每行的状态快照，见 `VTable.gdnStepRowsSnap`。
    pub fn gdnStepRowsSnap(self: Exec, g: StepCtx, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
                           gamma: Buf, beta: Buf, snap: Buf,
                           heads: usize, nk: usize, kd: usize, vd: usize,
                           rows: usize, k_stride: usize, v_stride: usize, q_stride: usize) void {
        self.vtable.gdnStepRowsSnap(g, self.ptr, state, k, v, q, km, delta, out, gamma, beta, snap, heads, nk, kd, vd, rows, k_stride, v_stride, q_stride);
    }
    pub fn attnDecode(self: Exec, g: StepCtx, q: Buf, gate: Buf, kcache: Buf, vcache: Buf, att: Buf, gout: Buf,
                      slot: usize, heads: usize, gqa: usize, hd: usize, kv_dim: usize, scale: f32) void {
        self.vtable.attnDecode(g, self.ptr, q, gate, kcache, vcache, att, gout, slot, heads, gqa, hd, kv_dim, scale);
    }
    /// `rows` tokens of prefill attention in one call; see `VTable.attnChunk`
    /// for the preconditions and the equivalence to the per-row form.
    pub fn attnChunk(self: Exec, g: StepCtx, q: Buf, gate: Buf, kcache: Buf, vcache: Buf, att: Buf, gout: Buf,
                     slot0: usize, rows: usize, heads: usize, gqa: usize, hd: usize,
                     kv_dim: usize, scale: f32) void {
        self.vtable.attnChunk(g, self.ptr, q, gate, kcache, vcache, att, gout, slot0, rows, heads, gqa, hd, kv_dim, scale);
    }
    /// 滑动窗口 decode 注意力：只看最近 `window` 行（0 = 不限）。
    pub fn attnDecodeWindow(self: Exec, g: StepCtx, q: Buf, gate: Buf, kcache: Buf, vcache: Buf, att: Buf, gout: Buf,
                            slot: usize, window: usize, heads: usize, gqa: usize, hd: usize,
                            kv_dim: usize, scale: f32) void {
        self.vtable.attnDecodeWindow(g, self.ptr, q, gate, kcache, vcache, att, gout, slot, window, heads, gqa, hd, kv_dim, scale);
    }
    /// 滑动窗口 chunk 注意力（prefill）：行 r 只看最近 `window` 行（0 = 不限）。
    pub fn attnChunkWindow(self: Exec, g: StepCtx, q: Buf, gate: Buf, kcache: Buf, vcache: Buf, att: Buf, gout: Buf,
                           slot0: usize, rows: usize, window: usize, heads: usize, gqa: usize, hd: usize,
                           kv_dim: usize, scale: f32) void {
        self.vtable.attnChunkWindow(g, self.ptr, q, gate, kcache, vcache, att, gout, slot0, rows, window, heads, gqa, hd, kv_dim, scale);
    }
    /// beta = sigmoid(b_raw) written IN PLACE into `b_raw`, and
    /// gamma[h] = exp(ssm_a[h] * softplus(a_raw[h] + dt_bias[h])).
    /// `a_raw` and `b_raw` are separate buffers because the batched prefill
    /// writes alpha as `abK[0..k*nv]` and beta as `abK[k*nv..]` -- two
    /// non-contiguous regions -- while the serial path passes the two halves
    /// of one row.
    pub fn gdnGamma(self: Exec, g: StepCtx, a_raw: Buf, b_raw: Buf, ssm_a: Buf, dt_bias: Buf, gamma: Buf, nv: usize) void {
        self.vtable.gdnGamma(g, self.ptr, a_raw, b_raw, ssm_a, dt_bias, gamma, nv);
    }

    /// GDN chunk prelude -- see `VTable.gdnPrefillCore` for the contract.
    pub fn gdnPrefillCore(self: Exec, g: StepCtx, qkv: Buf, conv: Buf, wconv: Buf, ab: Buf,
        ssm_a: Buf, dt_bias: Buf, gamma: Buf, tokens: usize, conv_dim: usize,
        ab_a_offset: usize, ab_b_offset: usize, ab_stride: usize,
        gamma_stride: usize, kq_dim: usize, nv: usize, nk: usize, kd: usize,
        conv_k: usize, eps: f32) void {
        self.vtable.gdnPrefillCore(g, self.ptr, qkv, conv, wconv, ab, ssm_a, dt_bias, gamma, tokens, conv_dim, ab_a_offset, ab_b_offset, ab_stride, gamma_stride, kq_dim, nv, nk, kd, conv_k, eps);
    }
    pub fn copyRange(self: Exec, g: StepCtx, dst: Buf, src: Buf) void {
        self.vtable.copyRange(g, self.ptr, dst, src);
    }

    /// 拷贝 `g.ctl.rows` 行（每行 `row_elems` 个 f32），行数取设备控制块。
    pub fn copyRowsCtl(self: Exec, g: StepCtx, dst: Buf, src: Buf, row_elems: usize) void {
        self.vtable.copyRowsCtl(g, self.ptr, dst, src, row_elems);
    }
    /// 行搬运（跨距目标），见 `VTable.copyRowsStrided`。
    pub fn copyRowsStrided(self: Exec, g: StepCtx, dst: Buf, src: Buf, rows: usize, width: usize, dst_stride: usize) void {
        self.vtable.copyRowsStrided(g, self.ptr, dst, src, rows, width, dst_stride);
    }
    /// 环形写，见 `VTable.ringWrite`。
    pub fn ringWrite(self: Exec, g: StepCtx, dst: Buf, src: Buf, pos: usize, rows: usize, width: usize, cap: usize) void {
        self.vtable.ringWrite(g, self.ptr, dst, src, pos, rows, width, cap);
    }
    /// 动态分组 token 卷积（DFlash2），见 `VTable.tokenConv`。
    pub fn tokenConv(self: Exec, g: StepCtx, out: Buf, hidden: Buf, coeff: Buf, base: Buf, rows: usize, hidden_size: usize, kernel: usize, groups: usize, side: usize) void {
        self.vtable.tokenConv(g, self.ptr, out, hidden, coeff, base, rows, hidden_size, kernel, groups, side);
    }
    /// 块内非因果滑动窗口注意力，见 `VTable.attnBlock`。
    pub fn attnBlock(self: Exec, g: StepCtx, q: Buf, kcache: Buf, vcache: Buf, out: Buf, pos0: usize, rows: usize, window: usize, ring_cap: usize, heads: usize, gqa: usize, hd: usize, kv_dim: usize, scale: f32) void {
        self.vtable.attnBlock(g, self.ptr, q, kcache, vcache, out, pos0, rows, window, ring_cap, heads, gqa, hd, kv_dim, scale);
    }

    /// Device -> host copy into a plain host slice.
    ///
    /// `copyRange` cannot serve this: it decides the direction from whether the
    /// SOURCE is a backend region, so a host destination (wrapped as a `Buf`)
    /// is written through as if it were device memory, which aborts the context
    /// on CUDA.  Any caller holding a host buffer uses this instead.
    pub fn copyOut(self: Exec, g: StepCtx, dst: []f32, src: Buf) void {
        std.debug.assert(dst.len >= src.len);
        self.vtable.copyOut(g, self.ptr, dst[0..src.len], src);
    }


    /// KV-cache append: `copyRange` whose destination is `base + slot * stride`.
    /// See `VTable.copyRangeSlot` for why a replaying backend needs the slot
    /// spelled out.
    pub fn copyRangeSlot(self: Exec, g: StepCtx, dst: Buf, src: Buf, slot: usize) void {
        self.vtable.copyRangeSlot(g, self.ptr, dst, src, slot);
    }
    pub fn deinterleaveQG(self: Exec, g: StepCtx, dst_q: Buf, dst_gate: Buf, src: Buf, heads: usize, hd: usize) void {
        self.vtable.deinterleaveQG(g, self.ptr, dst_q, dst_gate, src, heads, hd);
    }
    pub fn deinterleaveQGStrided(self: Exec, g: StepCtx, dst_q: Buf, dst_gate: Buf, src: Buf, heads: usize, hd: usize, tokens: usize) void {
        self.vtable.deinterleaveQGStrided(g, self.ptr, dst_q, dst_gate, src, heads, hd, tokens);
    }
    pub fn copyFromHost(self: Exec, g: StepCtx, dst: Buf, src: []const f32) void {
        self.vtable.copyFromHost(g, self.ptr, dst, src);
    }
    pub fn copyToHost(self: Exec, g: StepCtx, dst: []f32, src: Buf) void {
        self.vtable.copyOut(g, self.ptr, dst, src);
    }
    pub fn zeroBuf(self: Exec, g: StepCtx, buf: Buf) void {
        self.vtable.zeroBuf(g, self.ptr, buf);
    }
    pub fn argmax(self: Exec, g: StepCtx, logits: Buf) u32 {
        return self.vtable.argmax(g, self.ptr, logits);
    }
    /// See `VTable.argmaxConf`.
    pub fn argmaxConf(self: Exec, g: StepCtx, logits: Buf, p: *f32) u32 {
        return self.vtable.argmaxConf(g, self.ptr, logits, p);
    }
    /// `rows` argmaxes over `rows * vocab` logits, one launch and one
    /// read-back on a device backend.  See `VTable.argmaxRows`.
    pub fn argmaxRows(self: Exec, g: StepCtx, logits: Buf, rows: usize, out: []u32) void {
        self.vtable.argmaxRows(g, self.ptr, logits, rows, out);
    }
    pub fn sample(self: Exec, g: StepCtx, logits: Buf, scratch: Buf, sp: *sampler.Sampler) u32 {
        return self.vtable.sample(g, self.ptr, logits, scratch, sp);
    }
    pub fn profPhase(self: Exec, on: bool) void {
        self.vtable.profPhase(self.ptr, on);
    }
    pub fn profReset(self: Exec) void {
        self.vtable.profReset(self.ptr);
    }
    pub fn profPrefillEnd(self: Exec) void {
        self.vtable.profPrefillEnd(self.ptr);
    }
    /// Open / close one decode step.  See the vtable comments: this is a
    /// boundary hint the backend may ignore, and the CPU backend does.
    /// `slot` 由调用方指定（同一时刻不同 kind 的图必须落在不同槽），后端只
    /// 原样记进句柄。见 `StepCtx.slot` 的说明：槽号走句柄而不是后端全局，才能
    /// 让嵌套 span 正确收尾。
    /// 这个槽里是否已有一张可重放的图（见 `VTable.hasGraph`）。
    pub fn hasGraph(self: Exec, slot: u8) bool {
        return self.vtable.hasGraph(self.ptr, slot);
    }
    pub fn invalidateGraphs(self: Exec) void {
        self.vtable.invalidateGraphs(self.ptr);
    }
    pub fn beginRecord(self: Exec, slot: u8, ctl: GraphCtl) StepCtx {
        return self.vtable.beginRecord(self.ptr, slot, ctl);
    }
    pub fn endRecord(self: Exec, slot: u8) void {
        self.vtable.endRecord(self.ptr, slot);
    }
    pub fn publishCtl(self: Exec, slot: u8, ctl: GraphCtl) void {
        self.vtable.publishCtl(self.ptr, slot, ctl);
    }
    pub fn launch(self: Exec, slot: u8) void {
        self.vtable.launch(self.ptr, slot);
    }
    /// See `VTable.sampledToken`: valid only after `graphEnd`.
    pub fn sampledToken(self: Exec, sp: *sampler.Sampler) u32 {
        return self.vtable.sampledToken(self.ptr, sp);
    }
    /// See `VTable.draftStep`.
    pub fn draftStep(self: Exec, slot: u8, ctl: GraphCtl) void {
        self.vtable.draftStep(self.ptr, slot, ctl);
    }
    /// 同 `draftStep`，但明确不进图。见 `VTable.draftStepDirect`。
    pub fn draftStepDirect(self: Exec, slot: u8, ctl: GraphCtl) void {
        self.vtable.draftStepDirect(self.ptr, slot, ctl);
    }
    /// 上一步 `draftStep` 的 `(argmax, p)`。见 `VTable.draftPick`。
    pub fn draftPick(self: Exec, p: *f32) u32 {
        return self.vtable.draftPick(self.ptr, p);
    }
    /// 登记草稿链单步的构建回调。见 `VTable.setDraftBuild`。
    pub fn setDraftBuild(self: Exec, build: ?*const fn (opctx: *anyopaque, g: StepCtx) void, opctx: *anyopaque) void {
        self.vtable.setDraftBuild(self.ptr, build, opctx);
    }
    /// 调试用。见 `VTable.probeRecord`。
    pub fn probeRecord(self: Exec, src: Buf) void {
        self.vtable.probeRecord(self.ptr, src);
    }
    /// 调试用：读回探针表。返回写入的元素个数。
    pub fn probeDump(self: Exec, out: []f32) usize {
        return self.vtable.probeDump(self.ptr, out);
    }
    pub fn setThreads(self: Exec, io: std.Io, nt: usize) void {
        self.vtable.setThreads(self.ptr, io, nt);
    }
    pub fn setName(self: Exec, tier: []const u8) void {
        self.vtable.setTier(self.ptr, tier);
    }
    pub fn name(self: Exec) []const u8 {
        return self.vtable.name(self.ptr);
    }
    pub fn describe(self: Exec) []const u8 {
        return self.vtable.describe(self.ptr);
    }
    pub fn reportProfile(self: Exec) void {
        self.vtable.reportProfile(self.ptr);
    }
    /// Print the complete profile report once.  Callers gate this on their own
    /// debug switch; the vtable slot itself is unconditional.
    pub fn profReport(self: Exec) void {
        self.vtable.profReport(self.ptr);
    }
};

/// Which backend a model run uses.
///
/// `.cuda` is wired up but currently a *trampoline*: `backend_cuda.CudaBackend`
/// embeds a CPU backend and hands out its `Exec`, so `--backend cuda` exercises
/// the selection path end-to-end with byte-identical numbers while the device
/// implementation does not exist yet.  See the header of `backend_cuda.zig`.
pub const Kind = enum { cpu, cuda };

pub fn selectBackend(kind: Kind) type {
    return switch (kind) {
        .cpu => @import("backends/cpu/backend.zig").CpuBackend,
        .cuda => @import("backends/cuda/backend.zig").CudaBackend,
    };
}

pub const max_indexed_rows = 64;

pub const MatvecContext = union(Kind) {
    cpu: cpu_ops.MatvecContext,
    cuda: cuda_ops.MatvecContext,
    pub fn init(a: std.mem.Allocator, io: std.Io, kind: Kind, threads: usize, cols: usize, rows: usize) !MatvecContext {
        return initWithBudget(a, io, kind, threads, cols, rows, null);
    }
    pub fn initWithBudget(a: std.mem.Allocator, io: std.Io, kind: Kind, threads: usize, cols: usize, rows: usize, budget: ?*VramBudget) !MatvecContext {
        return switch (kind) {
            .cpu => .{ .cpu = try cpu_ops.MatvecContext.init(a, io, threads, cols) },
            .cuda => if (cuda_built) .{ .cuda = try cuda_ops.MatvecContext.initWithBudget(a, cols, rows, budget) } else error.CudaNotBuilt,
        };
    }
    pub fn deinit(o: *MatvecContext) void {
        switch (o.*) {
            .cpu => |*c| c.deinit(),
            .cuda => |*c| if (cuda_built) c.deinit(),
        }
    }
    /// 返回所选后端地址空间中的权重，CUDA 端由模型上下文统一释放。
    pub fn loadVector(o: *MatvecContext, a: std.mem.Allocator, g: *const gguf.File, t: *const gguf.Tensor) ![]const f32 {
        return switch (o.*) {
            .cpu => cpu_ops.loadTensorF32(a, g, t.name),
            .cuda => |*c| if (cuda_built) c.loadVector(try g.tensorData(t), t.ttype, @intCast(t.nElems())) else error.CudaNotBuilt,
        };
    }
    pub fn upload(o: *MatvecContext, data: []const u8) !?[*]u8 {
        return switch (o.*) {
            .cpu => null,
            .cuda => |*c| if (cuda_built) try c.upload(data) else error.CudaNotBuilt,
        };
    }
    /// 设备裸分配（专家槽），生命周期由 MatvecContext 统一释放。
    pub fn allocDevice(o: *MatvecContext, n: usize) ![*]u8 {
        return switch (o.*) {
            .cpu => unreachable,
            .cuda => |*c| if (cuda_built) try c.allocDevice(n) else error.CudaNotBuilt,
        };
    }
    pub fn copyToDevice(o: *MatvecContext, dst: [*]u8, src: []const u8) !void {
        switch (o.*) {
            .cpu => unreachable,
            .cuda => if (cuda_built) try cuda_ops.MatvecContext.copyToDevice(dst, src) else return error.CudaNotBuilt,
        }
    }
    pub fn copyFromDevice(o: *MatvecContext, dst: []u8, src: [*]const u8) !void {
        switch (o.*) {
            .cpu => unreachable,
            .cuda => if (cuda_built) try cuda_ops.MatvecContext.copyFromDevice(dst, src) else return error.CudaNotBuilt,
        }
    }
    pub fn freeDevice(o: *MatvecContext, p: [*]u8) void {
        switch (o.*) {
            .cpu => unreachable,
            .cuda => |*c| if (cuda_built) c.freeDevice(p),
        }
    }
    pub fn zeroDevice(o: *MatvecContext, p: [*]u8, n: usize) !void {
        switch (o.*) {
            .cpu => unreachable,
            .cuda => if (cuda_built) try cuda_ops.MatvecContext.zeroDevice(p, n) else return error.CudaNotBuilt,
        }
    }
    pub fn workspace(o: *MatvecContext, a: std.mem.Allocator, n: usize) !Buf {
        return switch (o.*) {
            .cpu => Buf.wrap(try a.alloc(f32, n)),
            .cuda => |*c| if (cuda_built) try c.workspace(n) else error.CudaNotBuilt,
        };
    }
    pub fn releaseWorkspace(o: *MatvecContext, a: std.mem.Allocator, work: Buf) void {
        if (o.* == .cpu) a.free(work.slice());
    }
    pub fn put(o: *MatvecContext, dst: Buf, x: []const f32) !void {
        if (o.* == .cuda and cuda_built) return cuda_ops.MatvecContext.put(dst, x);
        @memcpy(dst.slice(), x);
    }
    pub fn get(o: *MatvecContext, dst: []f32, x: Buf) !void {
        if (o.* == .cuda and cuda_built) return cuda_ops.MatvecContext.get(dst, x);
        @memcpy(dst, x.slice());
    }
    pub fn mulMatVecId(o: *MatvecContext, m: Matrix, ids: []const c_int, x: Buf, y: Buf) !void {
        if (ids.len == 0 or ids.len > max_indexed_rows or x.len == 0 or x.len % m.cols != 0 or ids.len % (x.len / m.cols) != 0 or y.len != ids.len * m.rows) return error.InvalidMatrixShape;
        for (ids) |id| if (id < 0 or @as(usize, @intCast(id)) >= m.planes) return error.InvalidMatrixIndex;
        switch (o.*) {
            .cpu => |*c| cpu_ops.mulMatVecId(c, m, ids, x, y),
            .cuda => |*c| if (cuda_built) try c.mulMatVecId(m, ids, x, y) else return error.CudaNotBuilt,
        }
    }
    pub fn situRows(o: *MatvecContext, pair: Buf, y: Buf, scales: []const f32, beta: f32, limit: f32) !void {
        if (scales.len == 0 or scales.len > max_indexed_rows or y.len % scales.len != 0 or pair.len != 2 * y.len) return error.InvalidMatrixShape;
        if (o.* == .cuda and cuda_built) return cuda_ops.MatvecContext.situRows(pair, y, scales, beta, limit);
        cpu_ops.situRows(pair, y, scales, beta, limit);
    }
    pub fn weightedSumRows(o: *MatvecContext, x: Buf, y: Buf, scales: []const f32, top: usize) !void {
        if (top == 0 or scales.len == 0 or scales.len > max_indexed_rows or scales.len % top != 0 or x.len % scales.len != 0 or y.len * top != x.len) return error.InvalidMatrixShape;
        if (o.* == .cuda and cuda_built) return cuda_ops.MatvecContext.weightedSumRows(x, y, scales, top);
        cpu_ops.weightedSumRows(x, y, scales, top);
    }
    /// 主机专家批量投影：一次 pool 任务算多个专家。仅 CPU 上下文有效。
    pub fn matvecExperts(o: *MatvecContext, m: Matrix, planes: []const usize, xs: []const []const f32, out: []f32) void {
        switch (o.*) {
            .cpu => |*c| cpu_ops.matvecExperts(c, m, planes, xs, out),
            .cuda => unreachable,
        }
    }
    /// 按相同专家的连续区间批量计算，复用权重行。
    pub fn matvecExpertsGrouped(o: *MatvecContext, m: Matrix, planes: []const usize, xs: []const []const f32, out: []f32, groups: ?[]const usize) void {
        switch (o.*) {
            .cpu => |*c| cpu_ops.matvecExpertsGrouped(c, m, planes, xs, out, groups),
            .cuda => unreachable,
        }
    }
    /// 两个同形状专家投影共用输入，合并成一次 pool 任务。
    pub fn matvecExperts2(o: *MatvecContext, m0: Matrix, m1: Matrix, planes: []const usize, x: []const f32, out0: []f32, out1: []f32) void {
        switch (o.*) {
            .cpu => |*c| cpu_ops.matvecExperts2(c, m0, m1, planes, x, out0, out1),
            .cuda => unreachable,
        }
    }
    /// 主机预解码 4-bit IQ3 的单投影/双投影 matvec；不支持时返回 false。
    pub fn matvecExpertsDec(o: *MatvecContext, m: Matrix, dec: []const u8, planes: []const usize, xs: []const []const f32, out: []f32, dec_kind: u8) bool {
        return switch (o.*) {
            .cpu => |*c| cpu_ops.matvecExpertsDec(c, m, dec, planes, xs, out, dec_kind),
            .cuda => false,
        };
    }
    pub fn matvecExperts2Dec(o: *MatvecContext, m0: Matrix, dec0: []const u8, m1: Matrix, dec1: []const u8, planes: []const usize, x: []const f32, out0: []f32, out1: []f32, dec_kind: u8) bool {
        return switch (o.*) {
            .cpu => |*c| cpu_ops.matvecExperts2Dec(c, m0, dec0, m1, dec1, planes, x, out0, out1, dec_kind),
            .cuda => false,
        };
    }
    /// 跨 token 批量计算两个专家投影，每个输入只量化一次。
    pub fn matvecExperts2Batch(o: *MatvecContext, m0: Matrix, m1: Matrix, planes: []const usize, token_rows: []const usize, x: []const f32, out0: []f32, out1: []f32, groups: ?[]const usize) void {
        switch (o.*) {
            .cpu => |*c| cpu_ops.matvecExperts2Batch(c, m0, m1, planes, token_rows, x, out0, out1, groups),
            .cuda => unreachable,
        }
    }
    /// 投影输出留在设备上；调用方负责同步后再读回。
    pub fn applyToDevice(o: *MatvecContext, m: Matrix, x: []const f32, out: [*]f32) !void {
        switch (o.*) {
            .cpu => unreachable,
            .cuda => |*c| if (cuda_built) try c.applyToDevice(m.device orelse return error.WeightNotUploaded, x, out, m.cols, m.rows, @intCast(@backingInt(m.kind))) else return error.CudaNotBuilt,
        }
    }
    /// 用 CPU 线程池跑 count 个独立回调（GDN 按头并行）。
    pub fn parallelMap(o: *MatvecContext, ctx: *anyopaque, run: *const fn (*anyopaque, usize) void, count: usize) void {
        o.parallelMapWithMinChunk(ctx, run, count, 16);
    }
    pub fn parallelMapWithMinChunk(o: *MatvecContext, ctx: *anyopaque, run: *const fn (*anyopaque, usize) void, count: usize, min_chunk: usize) void {
        switch (o.*) {
            .cpu => |*c| cpu_ops.parallelMap(c, ctx, run, count, @max(1, min_chunk)),
            .cuda => unreachable,
        }
    }
};
/// 初始化一个 CPU MatvecContext；用于“稠密在设备、专家在主机”的混合路径。
pub fn initCpuMatvec(a: std.mem.Allocator, io: std.Io, threads: usize, cols: usize) !MatvecContext {
    return .{ .cpu = try cpu_ops.MatvecContext.init(a, io, threads, cols) };
}
const cuda_vram = @import("backends/cuda/vram.zig");
pub const VramBudget = cuda_vram.Budget;
/// 设备空闲字节，CPU 构建或查询失败返回 0。
pub fn freeDeviceBytes() usize {
    return availableDeviceBytes(null);
}
/// 实际空闲显存和应用预算余量的较小值。
pub fn availableDeviceBytes(budget: ?*const VramBudget) usize {
    if (comptime !cuda_built) return 0;
    return cuda_vram.available(budget);
}

/// 可见 CUDA 设备数（未编入 CUDA 时为 0）。
pub fn cudaDeviceCount() usize {
    if (comptime !cuda_built) return 0;
    return cuda_ops.deviceCount();
}

pub const CudaDeviceInfo = struct { free: usize, total: usize, cc: u32 };

/// 指定 CUDA 设备的空闲/总显存与计算能力（未编入 CUDA 或查询失败返回 null）。
pub fn cudaDeviceInfo(device: c_int) ?CudaDeviceInfo {
    if (comptime !cuda_built) return null;
    const info = cuda_ops.deviceInfo(device) orelse return null;
    return .{ .free = info.free, .total = info.total, .cc = info.cc };
}

/// 把当前线程的 CUDA 设备切到 `device`；没有 CUDA 时返回 false。
pub fn selectCudaDevice(device: c_int) bool {
    if (comptime !cuda_built) return false;
    return cuda_ops.selectDevice(device);
}
pub const Matrix = struct {
    bytes: []const u8,
    device: ?[*]u8 = null,
    cols: usize,
    rows: usize,
    planes: usize,
    kind: gguf.TensorType,
    pub fn load(o: *MatvecContext, g: *const gguf.File, t: *const gguf.Tensor, cols: usize, rows: usize, planes: usize, upload: bool) !Matrix {
        if (t.dims.len != (if (planes == 1) @as(usize, 2) else 3) or t.dims[0] != cols or t.dims[1] != rows or (planes > 1 and t.dims[2] != planes)) return error.InvalidMatrixShape;
        switch (t.ttype) {
            .f32, .bf16, .f16, .q8_0, .nvfp4, .q4_0, .q5_0, .iq4_nl, .q4_k, .q5_k, .q6_k, .iq2_s, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .iq4_xs, .q2_k, .q3_k, .q2_0 => {},
            else => return error.UnsupportedMatrixType,
        }
        if (cols % gguf.blockElems(t.ttype) != 0) return error.InvalidMatrixShape;
        const data = try g.tensorData(t);
        const dev = if (upload) try o.upload(data) else null;
        return .{ .bytes = data, .cols = cols, .rows = rows, .planes = planes, .kind = t.ttype, .device = dev };
    }
    pub fn canReadRow(m: Matrix) bool {
        return cpu_ops.canReadRow(m.kind);
    }
    pub fn row(m: Matrix, dst: []f32, id: usize) void {
        cpu_ops.readWeightRow(m, dst, id);
    }
    pub fn applyRows(m: Matrix, o: *MatvecContext, dst: []f32, x: []const f32, rows: usize) !void {
        std.debug.assert(rows > 0 and rows <= m.rows and x.len % m.cols == 0 and dst.len == rows * (x.len / m.cols));
        if (o.* == .cuda and cuda_built) return o.cuda.applyRows(m.device orelse return error.WeightNotUploaded, x, dst, m.cols, rows, @intCast(@backingInt(m.kind)));
        for (0..x.len / m.cols) |t| try m.apply(o, dst[t * rows ..][0..rows], x[t * m.cols ..][0..m.cols], 0);
    }
    pub fn apply(m: Matrix, o: *MatvecContext, dst: []f32, x: []const f32, plane: usize) !void {
        std.debug.assert(dst.len <= m.rows and x.len == m.cols and plane < m.planes);
        const off = m.bytes.len / m.planes * plane;
        switch (o.*) {
            .cpu => |*c| cpu_ops.matvecPlane(c, m, dst, x, off),
            .cuda => |*c| if (cuda_built) try c.applyRows((m.device orelse return error.WeightNotUploaded) + off, x, dst, x.len, dst.len, @intCast(@backingInt(m.kind))) else return error.CudaNotBuilt,
        }
    }
};
test "NVFP4 专家下投影按 1152 列切行和专家平面" {
    const cols = 1152;
    const rows = 3;
    const planes = 2;
    var bytes: [planes * rows * (cols / 64) * 36]u8 = undefined;
    var x: [cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = if (i % 16 < 8) 127 else -127;
    var reference: [rows]f32 = @splat(0);
    for (0..planes * rows) |row| {
        for (0..cols / 64) |block| {
            const b = bytes[(row * (cols / 64) + block) * 36 ..][0..36];
            @memcpy(b[0..4], &[_]u8{ 48, 56, 64, 72 });
            @memset(b[4..], if (row < rows) 0 else @as(u8, @intCast(0xa0 + (row - rows + 1))));
            if (row >= rows) {
                // 高半字节 0xa 对应 -1，低半字节 1、2、3 分别对应 0.5、1、1.5。
                const low = @as(f32, @floatFromInt(row - rows + 1)) * 0.5;
                reference[row - rows] += 8 * 127 * (low + 1) * (0.5 + 1 + 2 + 4);
            }
        }
    }
    for ([_]Kind{ .cpu, .cuda }) |kind| {
        if (kind == .cuda and !cuda_built) continue;
        var o = try MatvecContext.init(std.testing.allocator, std.testing.io, kind, 1, cols, rows);
        defer o.deinit();
        var m: Matrix = .{ .bytes = &bytes, .cols = cols, .rows = rows, .planes = planes, .kind = .nvfp4 };
        m.device = try o.upload(&bytes);
        var out: [rows]f32 = undefined;
        try m.apply(&o, &out, &x, 1);
        for (out, reference) |value, expected| try std.testing.expectApproxEqRel(expected, value, 1e-5);
    }
}

test "Q2_0 行点积的 CPU 与 CUDA 结果一致" {
    if (!cuda_built) return;
    const cols = 640;
    const rows = 3;
    const planes = 2;
    const nb = cols / 64; // Q2_0 原生块 64 元素 / 18 字节
    var weights: [planes * rows * nb * 18]u8 = undefined;
    for (&weights, 0..) |*v, i| v.* = @truncate(i * 37 + 11);
    for (0..planes * rows * nb) |b| {
        // 每块 d = f16(1.0)，其余字节保留上面的模式。
        weights[b * 18] = 0x00;
        weights[b * 18 + 1] = 0x3c;
    }
    var x: [cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast((i * 13) % 97)) - 48);
    var cpu = try MatvecContext.init(std.testing.allocator, std.testing.io, .cpu, 1, cols, rows);
    defer cpu.deinit();
    var cuda = try MatvecContext.init(std.testing.allocator, std.testing.io, .cuda, 1, cols, rows);
    defer cuda.deinit();
    const m = Matrix{
        .bytes = &weights,
        .device = try cuda.upload(&weights),
        .cols = cols,
        .rows = rows,
        .planes = planes,
        .kind = .q2_0,
    };
    var out_cpu: [rows]f32 = undefined;
    var out_cuda: [rows]f32 = undefined;
    for (0..planes) |p| {
        try m.apply(&cpu, &out_cpu, &x, p);
        try m.apply(&cuda, &out_cuda, &x, p);
        for (out_cpu, out_cuda) |a, b| try std.testing.expectApproxEqRel(a, b, 1e-5);
    }
}

test "按专家索引的 IQ 短行点积与标量逐块对拍" {
    if (!cuda_built) return;
    const ref = @import("quant_dequant.zig");
    const a = std.testing.allocator;
    const blocks = 9;
    const cols = blocks * 256;
    const rows = 3;
    const ids = [_]c_int{ 2, 0, 1, 2 };
    var x: [2 * cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = if (i % 256 == 0) 127 else @floatFromInt(@as(i32, @intCast((i * 7) % 241)) - 120);
    var ctx = try MatvecContext.init(a, std.testing.io, .cuda, 1, cols, rows);
    defer ctx.deinit();
    var out: [ids.len * rows]f32 = undefined;
    const work = try ctx.workspace(a, x.len + out.len);
    defer ctx.releaseWorkspace(a, work);
    const input = work.span(0, x.len);
    const output = work.span(x.len, out.len);
    try ctx.put(input, &x);
    inline for (.{ gguf.TensorType.iq3_xxs, gguf.TensorType.iq2_s, gguf.TensorType.iq2_xxs, gguf.TensorType.iq2_xs }, .{ ref.rowDotIQ3XXS, ref.rowDotIQ2S, ref.rowDotIQ2XXS, ref.rowDotIQ2XS }) |kind, dot| {
        const bytes = comptime gguf.blockBytes(kind);
        var weights: [3 * rows * blocks * bytes]u8 = undefined;
        for (&weights, 0..) |*v, i| v.* = switch (i % bytes) {
            0 => 0,
            1 => 0x24,
            else => @truncate(i * 53 + i / bytes),
        };
        const matrix: Matrix = .{ .bytes = &weights, .device = try ctx.upload(&weights), .cols = cols, .rows = rows, .planes = 3, .kind = kind };
        try ctx.mulMatVecId(matrix, &ids, input, output);
        try ctx.get(&out, output);
        for (ids, 0..) |id, slot| for (0..rows) |r| {
            var expected: f32 = 0;
            for (0..blocks) |b| {
                const block = (@as(usize, @intCast(id)) * rows + r) * blocks + b;
                expected += dot(weights[block * bytes ..][0..bytes], x[(slot / 2) * cols + b * 256 ..][0..256]);
            }
            try std.testing.expectApproxEqAbs(expected, out[slot * rows + r], 0.01);
        };
    }
}
