//! DFlash2 变体草稿模型（`--dspark`，如 Muse-Glimmer 1.5 的 `dflash-*.gguf`）。
//!
//! 与 llama.cpp `src/models/dflash2.cpp` / `common/speculative.cpp`
//! (`common_speculative_impl_draft_dflash2`) 逐式对应：
//!   * 注入上下文：target 若干层（`dflash.target_layers`）的层输入残差波形
//!     拼接成 [tokens][taps*d] → `fc` 投影 → `enc.output_norm` → 每层 K/V 线性投影
//!     （K 逐头 RMSNorm + NEOX RoPE）写入该层环形 KV 缓存（窗口 2048 + 块长）。
//!   * 提议块：输入 [anchor, mask, ..., mask]（块长 = 草稿数 + 1）→ 逐层
//!     attn_norm → 动态分组卷积（`conv_proj` 产生逐 token 系数 + `conv_base`）→
//!     Q/K/V → 逐头 Q/K RMSNorm + NEOX RoPE → 块内非因果滑动窗口注意力（同一个
//!     环形缓存，含当前块）→ `attn_output` 投影 → 注意力动态卷积 → FFN（同前
//!     动态卷积 + SwiGLU）→ 末层 `output_norm` → 共享 target 的 lm_head logits。
//!   * selector 格点：每行取 top-k 候选，分数 = selector_next[cand] ·
//!     (selector_prev[pred] ⊙ gate) + logit(cand)，gate = selector_hidden @ h。
//!     贪心路径逐位置取 argmax 候选作为下一 token。
//!
//! 草稿模型与 target 分开的后端上下文（权重名空间不同），共享同一 CUDA 设备
//! 默认流；target 侧的输入/输出缓冲区按裸设备指针传入也能互通（两者都通过
//! `cudaMemcpy`/kernel 访问，不依赖本后端登记表）。

const std = @import("std");
const gguf = @import("../../gguf.zig");
const model_source = @import("../../model_source.zig");
const backend = @import("../../backend.zig");
const backend_cpu = @import("../../backends/cpu/backend.zig");
const backend_cuda = @import("../../backends/cuda/backend.zig");
const Sampler = @import("../../sampler.zig").Sampler;

const A = std.mem.Allocator;
const Io = std.Io;
const Buf = backend.Buf;
const Exec = backend.Exec;
const StepCtx = backend.StepCtx;
const LinearW = backend.LinearW;
const TensorType = gguf.TensorType;

pub const Config = struct {
    n_layers: usize,
    d: usize,
    ff: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    window: usize,
    block_size: usize,
    kernel: usize,
    groups: usize,
    rank: usize,
    top_k: usize,
    taps: []usize,
    eps: f32,
    base: f32,
    vocab: usize,
    mask_id: u32,
    ring_cap: usize,

    pub fn qDim(self: Config) usize {
        return self.heads * self.hd;
    }
    pub fn kvDim(self: Config) usize {
        return self.kv * self.hd;
    }
    pub fn gqa(self: Config) usize {
        return self.heads / self.kv;
    }
};

const Layer = struct {
    attn_norm: Buf,
    attn_q_norm: Buf,
    attn_k_norm: Buf,
    ffn_norm: Buf,
    attn_conv_base: Buf,
    ffn_conv_base: Buf,
    attn_conv_proj: LinearW,
    ffn_conv_proj: LinearW,
    wq: LinearW,
    wk: LinearW,
    wv: LinearW,
    wo: LinearW,
    ffn_gate: LinearW,
    ffn_up: LinearW,
    ffn_down: LinearW,
    /// 本层草稿 KV 环形缓存（f32，`[ring_cap][kv][hd]`）。
    kring: Buf,
    vring: Buf,
};

pub const Model = struct {
    alloc: A,
    io: Io,
    cfg: Config,
    loaded: *model_source.ModelSource.Loaded,
    exec: Exec,
    cuda: ?*@import("../../backends/cuda/backend.zig").CudaBackend = null,
    cpu: ?*backend_cpu.CpuBackend = null,
    kind: backend.Kind,
    device: i32,

    fc: LinearW,
    enc_norm: Buf,
    out_norm: Buf,
    selector_hidden: LinearW,
    /// selector 权重留在主机 mmap（bf16/f16/f32 行），按 token id 取行。
    sel_prev: model_source.TensorView,
    sel_next: model_source.TensorView,
    layers: []Layer,

    // ---- 设备工作缓冲（按 draft exec 分配） ----
    /// target 特征捕获/拼接：`[max_in][taps*d]`。
    feat: Buf,
    max_in: usize,
    /// 注入阶段 `[max_in][d]`。
    g_buf: Buf,
    k_buf: Buf,
    v_buf: Buf,
    // 单块提议用（行数 ≤ block_size）
    p_x: Buf,
    p_a: Buf,
    p_b: Buf,
    p_c: Buf,
    p_tmp: Buf,
    p_q: Buf,
    p_k: Buf,
    p_v: Buf,
    p_o: Buf,
    p_ff1: Buf,
    p_ff2: Buf,
    p_dyn: Buf,
    p_logits: Buf,
    p_gate: Buf,
    // 主机侧下载
    host_logits: []f32,
    host_gate: []f32,
    host_arg: []usize,

    fn initExec(m: *Model, a: A, loaded: *const model_source.ModelSource.Loaded, kind: backend.Kind, device: i32, threads: usize, widest: usize, chunk: usize) !void {
        if (kind == .cpu) {
            const cb = try a.create(backend_cpu.CpuBackend);
            cb.* = backend_cpu.CpuBackend.initWithLoaded(a, loaded);
            m.cpu = cb;
            m.exec = cb.exec();
            m.exec.setThreads(m.io, if (threads == 0) 1 else threads);
        } else {
            if (comptime !backend.cuda_built) return error.BackendUnavailable;
            const cb = try a.create(@import("../../backends/cuda/backend.zig").CudaBackend);
            cb.* = @import("../../backends/cuda/backend.zig").CudaBackend.initWithLoadedOnDeviceReserve(a, loaded, device, 0);
            if (cb.cu == null) {
                a.destroy(cb);
                return error.BackendUnavailable;
            }
            cb.multi_device = true;
            m.cuda = cb;
            m.exec = cb.exec();
            m.exec.setThreads(m.io, if (threads == 0) 1 else threads);
        }
        try m.exec.allocScratch(widest);
        try m.exec.allocScratchK(widest, @max(chunk, 64));
    }

    pub fn init(a: A, io: Io, draft_path: []const u8, kind: backend.Kind, device: i32, threads: usize, target_d: usize, target_vocab: usize, chunk: usize) !*Model {
        const loaded_source = try model_source.load(a, io, draft_path);
        const loaded = try a.create(model_source.ModelSource.Loaded);
        loaded.* = loaded_source;
        errdefer {
            loaded.deinit(io);
            a.destroy(loaded);
        }
        if (loaded.infoUint("block_count") == null) return error.InvalidDraftConfig;
        const gfile = loaded.ggufFile() orelse return error.UnsupportedDraftLayout;
        const mask_id = gfile.getUint("tokenizer.ggml.mask_token_id") orelse return error.MissingDraftConfig;
        const conv_group_size: usize = @intCast(loaded.infoUint("conv_group_size") orelse return error.MissingDraftConfig);
        if (conv_group_size == 0 or target_d % conv_group_size != 0) return error.UnsupportedDraftLayout;
        const cfg = Config{
            .n_layers = @intCast(loaded.infoUint("block_count").?),
            .d = target_d,
            .ff = @intCast(loaded.infoUint("feed_forward_length") orelse return error.MissingDraftConfig),
            .heads = @intCast(loaded.infoUint("attention.head_count") orelse return error.MissingDraftConfig),
            .kv = @intCast(loaded.infoUint("attention.head_count_kv") orelse return error.MissingDraftConfig),
            .hd = @intCast(loaded.infoUint("attention.key_length") orelse return error.MissingDraftConfig),
            .window = @intCast(loaded.infoUint("attention.sliding_window") orelse 2048),
            .block_size = @intCast(loaded.infoUint("block_size") orelse return error.MissingDraftConfig),
            .kernel = @intCast(loaded.infoUint("conv_kernel_size") orelse 2),
            .groups = target_d / conv_group_size,
            .rank = @intCast(loaded.infoUint("selector_rank") orelse return error.MissingDraftConfig),
            .top_k = @intCast(loaded.infoUint("selector_top_k") orelse return error.MissingDraftConfig),
            .taps = undefined,
            .eps = @floatCast(loaded.infoFloat("attention.layer_norm_rms_epsilon") orelse 1e-5),
            .base = @floatCast(loaded.infoFloat("rope.freq_base") orelse 500000),
            .vocab = target_vocab,
            .mask_id = @intCast(mask_id),
            .ring_cap = 0,
        };
        var cfg2 = cfg;
        const dfl = loaded.infoUint("embedding_length") orelse return error.MissingDraftConfig;
        if (dfl != target_d) return error.IncompatibleDraft;
        const tl = (try loaded.infoUintList(a, "target_layers")) orelse return error.MissingDraftConfig;
        if (tl.len == 0) return error.MissingDraftConfig;
        for (tl) |x| if (x > std.math.maxInt(usize)) return error.InvalidDraftConfig;
        const taps = try a.alloc(usize, tl.len);
        for (tl, 0..) |x, i| taps[i] = @intCast(x);
        cfg2.taps = taps;
        const ring_raw = cfg.window + cfg.block_size + 32;
        cfg2.ring_cap = std.mem.alignForward(usize, ring_raw, 16);
        if (cfg.n_layers == 0 or cfg.d == 0 or cfg.ff == 0 or cfg.heads == 0 or cfg.kv == 0 or cfg.hd != 128 or
            cfg.heads % cfg.kv != 0 or cfg.block_size < 2 or cfg.block_size > 64 or cfg.kernel < 1 or cfg.kernel > 8 or
            cfg.groups == 0 or cfg.d % cfg.groups != 0 or cfg.rank == 0 or cfg.top_k == 0 or cfg.top_k > 64)
        {
            return error.UnsupportedDraftLayout;
        }
        const widest = @max(cfg.d, @max(cfg.ff, @max(cfg.qDim(), cfg2.taps.len * cfg.d)));
        const max_in = @max(chunk, cfg.block_size);
        const m = try a.create(Model);
        m.* = .{
            .alloc = a,
            .io = io,
            .cfg = cfg2,
            .loaded = loaded,
            .exec = undefined,
            .kind = kind,
            .device = device,
            .fc = undefined,
            .enc_norm = undefined,
            .out_norm = undefined,
            .selector_hidden = undefined,
            .sel_prev = undefined,
            .sel_next = undefined,
            .layers = &.{},
            .feat = Buf.empty,
            .max_in = max_in,
            .g_buf = Buf.empty,
            .k_buf = Buf.empty,
            .v_buf = Buf.empty,
            .p_x = Buf.empty,
            .p_a = Buf.empty,
            .p_b = Buf.empty,
            .p_c = Buf.empty,
            .p_tmp = Buf.empty,
            .p_q = Buf.empty,
            .p_k = Buf.empty,
            .p_v = Buf.empty,
            .p_o = Buf.empty,
            .p_ff1 = Buf.empty,
            .p_ff2 = Buf.empty,
            .p_dyn = Buf.empty,
            .p_logits = Buf.empty,
            .p_gate = Buf.empty,
            .host_logits = &.{},
            .host_gate = &.{},
            .host_arg = &.{},
        };
        errdefer a.destroy(m);
        try m.initExec(a, loaded, kind, device, threads, widest, chunk);
        errdefer {
            if (m.cpu) |cb| {
                cb.deinit();
                a.destroy(cb);
                m.cpu = null;
            }
            if (m.cuda) |cb| {
                cb.deinit();
                a.destroy(cb);
                m.cuda = null;
            }
        }
        const ex = m.exec;
        m.fc = try ex.loadLinear("fc.weight");
        m.enc_norm = try ex.loadVecF32("enc.output_norm.weight");
        m.out_norm = try ex.loadVecF32("output_norm.weight");
        m.selector_hidden = try ex.loadLinear("selector_hidden.weight");
        m.sel_prev = (try loaded.tensor(a, "selector_predecessor.weight")) orelse return error.MissingDraftWeight;
        m.sel_next = (try loaded.tensor(a, "selector_successor.weight")) orelse return error.MissingDraftWeight;
        const pv = m.sel_prev;
        if (pv.dims.len != 2 or pv.dims[0] != cfg.rank or pv.dims[1] != cfg.vocab) return error.IncompatibleDraft;
        const nx = m.sel_next;
        if (nx.dims.len != 2 or nx.dims[0] != cfg.rank or nx.dims[1] != cfg.vocab) return error.IncompatibleDraft;
        m.layers = try a.alloc(Layer, cfg.n_layers);
        for (0..cfg.n_layers) |i| {
            var b: [96]u8 = undefined;
            const nm = struct {
                fn f(buf: []u8, comptime fmt: []const u8, idx: usize) []const u8 {
                    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
                }
            };
            m.layers[i] = .{
                .attn_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_norm.weight", i)),
                .attn_q_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_q_norm.weight", i)),
                .attn_k_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_k_norm.weight", i)),
                .ffn_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.ffn_norm.weight", i)),
                .attn_conv_base = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_conv_base", i)),
                .ffn_conv_base = try ex.loadVecF32(nm.f(&b, "blk.{d}.ffn_conv_base", i)),
                .attn_conv_proj = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_conv_proj.weight", i)),
                .ffn_conv_proj = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_conv_proj.weight", i)),
                .wq = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_q.weight", i)),
                .wk = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_k.weight", i)),
                .wv = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_v.weight", i)),
                .wo = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_output.weight", i)),
                .ffn_gate = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_gate.weight", i)),
                .ffn_up = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_up.weight", i)),
                .ffn_down = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_down.weight", i)),
                .kring = try ex.allocBuf(cfg2.ring_cap * cfg.kvDim()),
                .vring = try ex.allocBuf(cfg2.ring_cap * cfg.kvDim()),
            };
        }
        const taps_n = cfg2.taps.len;
        const p_rows = cfg.block_size;
        m.feat = try ex.allocBuf(max_in * taps_n * cfg.d);
        m.g_buf = try ex.allocBuf(max_in * cfg.d);
        m.k_buf = try ex.allocBuf(max_in * cfg.kvDim());
        m.v_buf = try ex.allocBuf(max_in * cfg.kvDim());
        m.p_x = try ex.allocBuf(p_rows * cfg.d);
        m.p_a = try ex.allocBuf(p_rows * cfg.d);
        m.p_b = try ex.allocBuf(p_rows * cfg.d);
        m.p_c = try ex.allocBuf(p_rows * cfg.d);
        m.p_tmp = try ex.allocBuf(p_rows * cfg.d);
        m.p_q = try ex.allocBuf(p_rows * cfg.qDim());
        m.p_k = try ex.allocBuf(p_rows * cfg.kvDim());
        m.p_v = try ex.allocBuf(p_rows * cfg.kvDim());
        m.p_o = try ex.allocBuf(p_rows * cfg.qDim());
        m.p_ff1 = try ex.allocBuf(p_rows * cfg.ff);
        m.p_ff2 = try ex.allocBuf(p_rows * cfg.ff);
        m.p_dyn = try ex.allocBuf(p_rows * 2 * cfg.kernel * cfg.groups);
        m.p_logits = try ex.allocBuf(p_rows * cfg.vocab);
        m.p_gate = try ex.allocBuf(p_rows * cfg.rank);
        m.host_logits = try a.alloc(f32, p_rows * cfg.vocab);
        m.host_gate = try a.alloc(f32, p_rows * cfg.rank);
        m.host_arg = try a.alloc(usize, p_rows);
        return m;
    }

    pub fn tapIndex(m: *const Model, layer: usize) ?usize {
        for (m.cfg.taps, 0..) |t, i| if (t == layer) return i;
        return null;
    }

    /// target 某 tap 层的输入残差写入拼接特征缓冲的第 `tap` 列（每行跨
    /// `taps*d` 个 f32）。由 target 的 Exec 调用（设备指针可跨上下文使用）。
    pub fn captureTap(m: *Model, ex: Exec, g: StepCtx, tap: usize, x: Buf, rows: usize) void {
        const d = m.cfg.d;
        const stride = m.cfg.taps.len * d;
        const dst = m.feat.span(tap * d, m.feat.len - tap * d);
        ex.copyRowsStrided(g, dst, x.span(0, rows * d), rows, d, stride);
    }

    fn matmulRows(m: *Model, out: Buf, w: LinearW, x: Buf, rows: usize) void {
        const gd = StepCtx{};
        if (rows == 1) m.exec.matvec(gd, out, w, x) else m.exec.matvecBatchK(gd, out, w, x, rows);
    }

    /// 用 target 特征（`feat` 的 [row0, row0+rows) 行）更新草稿各层 KV 环，
    /// 位置从 `pos` 起。调用方保证这些位置是已提交的 target token。
    pub fn ingest(m: *Model, pos: usize, row0: usize, rows: usize) !void {
        if (rows == 0) return;
        const cfg = &m.cfg;
        const d = cfg.d;
        const gd = StepCtx{};
        const ex = m.exec;
        const taps_n = cfg.taps.len;
        const stride = taps_n * d;
        const feats = m.feat.span(row0 * stride, rows * stride);
        const gbuf = m.g_buf.span(0, rows * d);
        const kbuf = m.k_buf.span(0, rows * cfg.kvDim());
        const vbuf = m.v_buf.span(0, rows * cfg.kvDim());
        if (rows == 1) ex.matvec(gd, gbuf, m.fc, feats) else ex.matvecBatchK(gd, gbuf, m.fc, feats, rows);
        ex.rmsnormRows(gd, gbuf, gbuf, m.enc_norm, rows, cfg.eps);
        for (m.layers, 0..) |*l, i| {
            _ = i;
            if (rows == 1) {
                ex.matvec(gd, kbuf, l.wk, gbuf);
                ex.matvec(gd, vbuf, l.wv, gbuf);
            } else {
                ex.matvecBatchK(gd, kbuf, l.wk, gbuf, rows);
                ex.matvecBatchK(gd, vbuf, l.wv, gbuf, rows);
            }
            ex.rmsnormRows(gd, kbuf, kbuf, l.attn_k_norm, rows * cfg.kv, cfg.eps);
            ex.ropeRows(gd, kbuf, @intCast(pos), cfg.base, rows, cfg.kv, cfg.hd, cfg.hd);
            ex.ringWrite(gd, l.kring, kbuf, pos, rows, cfg.kvDim(), cfg.ring_cap);
            ex.ringWrite(gd, l.vring, vbuf, pos, rows, cfg.kvDim(), cfg.ring_cap);
        }
    }

    fn readScalar(tv: model_source.TensorView, elem: usize) f32 {
        switch (tv.ttype) {
            .f32 => return @as([*]const f32, @ptrCast(@alignCast(tv.data.ptr)))[elem],
            .bf16 => {
                const bits: u16 = @as([*]const u16, @ptrCast(@alignCast(tv.data.ptr)))[elem];
                return @bitCast(@as(u32, bits) << 16);
            },
            .f16 => {
                const h: f16 = @bitCast(@as([*]const u16, @ptrCast(@alignCast(tv.data.ptr)))[elem]);
                return @floatCast(h);
            },
            else => unreachable,
        }
    }

    /// 用 target 的 embed/head 构造草稿块并走 selector 贪心路径。
    /// `target_ex`/`g` 为 target stage 的 Exec/StepCtx；`embed` 为 target 的
    /// token_embd LinearW，`output_weight`/`output_norm` 为 target 的 lm_head。
    /// 返回草稿 token 数（≤ chain.len，≤ block_size-1）。
    pub fn propose(
        m: *Model,
        target_ex: Exec,
        gt: StepCtx,
        embed: LinearW,
        output_weight: LinearW,
        pos0: usize,
        anchor: u32,
        chain: []u32,
    ) !usize {
        const cfg = &m.cfg;
        const k = @min(chain.len, cfg.block_size - 1);
        if (k == 0) return 0;
        const rows = k + 1;
        const d = cfg.d;
        const gd = StepCtx{};
        const ex = m.exec;
        // ---- 块输入 embedding（target 的 token_embd） ----
        var buf_ids: [64]u32 = undefined;
        buf_ids[0] = anchor;
        for (1..rows) |i| buf_ids[i] = cfg.mask_id;
        switch (embed) {
            .quant => |q| {
                for (0..rows) |r| {
                    _ = &buf_ids;
                    target_ex.dequantRow(gt, m.p_x.span(r * d, d), q, buf_ids[r]);
                }
            },
            .f32 => |w| {
                // 主机 f32 切片；`copyFromHost` 对 CPU/CUDA 方向一致的写入。
                for (0..rows) |r| {
                    _ = &buf_ids;
                    target_ex.copyFromHost(gt, m.p_x.span(r * d, d), w[@as(usize, buf_ids[r]) * d ..][0..d]);
                }
            },
        }
        var cur = m.p_x;
        var t1 = m.p_tmp;
        var t2 = m.p_b;
        var t3 = m.p_c;
        // ---- 逐层 ----
        for (m.layers) |*l| {
            const cx = cur.span(0, rows * d);
            const norm1 = t1.span(0, rows * d);
            ex.rmsnormRows(gd, norm1, cx, l.attn_norm, rows, cfg.eps);
            const dyn = m.p_dyn.span(0, rows * 2 * cfg.kernel * cfg.groups);
            if (rows == 1) ex.matvec(gd, dyn, l.attn_conv_proj, norm1) else ex.matvecBatchK(gd, dyn, l.attn_conv_proj, norm1, rows);
            const conv_in = t2.span(0, rows * d);
            ex.tokenConv(gd, conv_in, norm1, dyn, l.attn_conv_base, rows, d, cfg.kernel, cfg.groups, 0);
            const q = m.p_q.span(0, rows * cfg.qDim());
            const kk = m.p_k.span(0, rows * cfg.kvDim());
            const vv = m.p_v.span(0, rows * cfg.kvDim());
            if (rows == 1) {
                ex.matvec(gd, q, l.wq, conv_in);
                ex.matvec(gd, kk, l.wk, conv_in);
                ex.matvec(gd, vv, l.wv, conv_in);
            } else {
                ex.matvecBatchK(gd, q, l.wq, conv_in, rows);
                ex.matvecBatchK(gd, kk, l.wk, conv_in, rows);
                ex.matvecBatchK(gd, vv, l.wv, conv_in, rows);
            }
            ex.rmsnormRows(gd, q, q, l.attn_q_norm, rows * cfg.heads, cfg.eps);
            ex.rmsnormRows(gd, kk, kk, l.attn_k_norm, rows * cfg.kv, cfg.eps);
            ex.ropeRows(gd, q, @intCast(pos0), cfg.base, rows, cfg.heads, cfg.hd, cfg.hd);
            ex.ropeRows(gd, kk, @intCast(pos0), cfg.base, rows, cfg.kv, cfg.hd, cfg.hd);
            ex.ringWrite(gd, l.kring, kk, pos0, rows, cfg.kvDim(), cfg.ring_cap);
            ex.ringWrite(gd, l.vring, vv, pos0, rows, cfg.kvDim(), cfg.ring_cap);
            const att = m.p_o.span(0, rows * cfg.qDim());
            const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.hd)));
            ex.attnBlock(gd, q, l.kring, l.vring, att, pos0, rows, cfg.window, cfg.ring_cap, cfg.heads, cfg.gqa(), cfg.hd, cfg.kvDim(), scale);
            const proj = t3.span(0, rows * d);
            if (rows == 1) ex.matvec(gd, proj, l.wo, att) else ex.matvecBatchK(gd, proj, l.wo, att, rows);
            // 注意力后的动态卷积（side=1），再与层输入残差相加
            const post = t2.span(0, rows * d);
            ex.tokenConv(gd, post, proj, dyn, l.attn_conv_base, rows, d, cfg.kernel, cfg.groups, 1);
            ex.addResid(gd, post, cx);
            // FFN
            const fnorm = t1.span(0, rows * d);
            ex.rmsnormRows(gd, fnorm, post, l.ffn_norm, rows, cfg.eps);
            if (rows == 1) ex.matvec(gd, dyn, l.ffn_conv_proj, fnorm) else ex.matvecBatchK(gd, dyn, l.ffn_conv_proj, fnorm, rows);
            const fconv_in = t3.span(0, rows * d);
            ex.tokenConv(gd, fconv_in, fnorm, dyn, l.ffn_conv_base, rows, d, cfg.kernel, cfg.groups, 0);
            const g1 = m.p_ff1.span(0, rows * cfg.ff);
            const g2 = m.p_ff2.span(0, rows * cfg.ff);
            if (rows == 1) {
                ex.matvec(gd, g1, l.ffn_gate, fconv_in);
                ex.matvec(gd, g2, l.ffn_up, fconv_in);
            } else {
                ex.matvecBatchK(gd, g1, l.ffn_gate, fconv_in, rows);
                ex.matvecBatchK(gd, g2, l.ffn_up, fconv_in, rows);
            }
            ex.swiglu(gd, g1, g2);
            const down = t2.span(0, rows * d);
            if (rows == 1) ex.matvec(gd, down, l.ffn_down, g1) else ex.matvecBatchK(gd, down, l.ffn_down, g1, rows);
            const fconv_out = t3.span(0, rows * d);
            ex.tokenConv(gd, fconv_out, down, dyn, l.ffn_conv_base, rows, d, cfg.kernel, cfg.groups, 1);
            ex.addResid(gd, fconv_out, post);
            // 下一层输入 = fconv_out（t3）
            const swap = cur;
            cur = t3;
            t3 = t1;
            t1 = swap;
        }
        // ---- 末归一化（行 1..rows-1）+ lm_head + selector gate ----
        const n_draft = rows - 1;
        const hidden_rows = cur.span(d, n_draft * d);
        const normed = t1.span(0, n_draft * d);
        ex.rmsnormRows(gd, normed, hidden_rows, m.out_norm, n_draft, cfg.eps);
        // selector gate（草稿自己的 selector_hidden）
        if (n_draft == 1) ex.matvec(gd, m.p_gate.span(0, cfg.rank), m.selector_hidden, normed) else ex.matvecBatchK(gd, m.p_gate.span(0, n_draft * cfg.rank), m.selector_hidden, normed, n_draft);
        // lm_head（共享 target 的 output_weight）
        if (n_draft == 1) {
            target_ex.matvec(gt, m.p_logits.span(0, cfg.vocab), output_weight, normed);
        } else {
            target_ex.matvecBatchK(gt, m.p_logits.span(0, n_draft * cfg.vocab), output_weight, normed, n_draft);
        }
        target_ex.copyOut(gt, m.host_logits[0 .. n_draft * cfg.vocab], m.p_logits.span(0, n_draft * cfg.vocab));
        ex.copyOut(gd, m.host_gate[0 .. n_draft * cfg.rank], m.p_gate.span(0, n_draft * cfg.rank));

        // ---- 主机 selector 格点（贪心路径） ----
        const rank = cfg.rank;
        const top_k = cfg.top_k;
        var prev_token = anchor;
        var cand_ids: [64]u32 = undefined;
        var cand_scores: [64]f32 = undefined;
        var prev_scaled: [256]f32 = undefined;
        if (rank > prev_scaled.len) return error.UnsupportedDraftLayout;
        var produced: usize = 0;
        for (0..n_draft) |pos_i| {
            const lg = m.host_logits[pos_i * cfg.vocab ..][0..cfg.vocab];
            const gate = m.host_gate[pos_i * rank ..][0..rank];
            // top-k（降序，稳定按较小 id 优先）
            var count: usize = 0;
            for (lg, 0..) |v, id| {
                if (count < top_k) {
                    var j = count;
                    while (j > 0 and cand_scores[j - 1] < v) : (j -= 1) {
                        cand_scores[j] = cand_scores[j - 1];
                        cand_ids[j] = cand_ids[j - 1];
                    }
                    cand_scores[j] = v;
                    cand_ids[j] = @intCast(id);
                    count += 1;
                } else if (v > cand_scores[top_k - 1]) {
                    var j = top_k - 1;
                    while (j > 0 and cand_scores[j - 1] < v) : (j -= 1) {
                        cand_scores[j] = cand_scores[j - 1];
                        cand_ids[j] = cand_ids[j - 1];
                    }
                    cand_scores[j] = v;
                    cand_ids[j] = @intCast(id);
                }
            }
            if (count == 0) break;
            // predecessor 向量乘以 gate
            for (0..rank) |j| {
                prev_scaled[j] = readScalar(m.sel_prev, @as(usize, prev_token) * rank + j) * gate[j];
            }
            var best: usize = 0;
            var best_score: f32 = -std.math.inf(f32);
            for (0..count) |ci| {
                const tok = cand_ids[ci];
                var sc: f32 = 0;
                const off = @as(usize, tok) * rank;
                for (0..rank) |j| sc += readScalar(m.sel_next, off + j) * prev_scaled[j];
                sc += cand_scores[ci];
                if (sc > best_score) {
                    best_score = sc;
                    best = ci;
                }
            }
            const chosen = cand_ids[best];
            chain[produced] = chosen;
            produced += 1;
            prev_token = chosen;
        }
        return produced;
    }

    pub fn deinit(m: *Model) void {
        if (m.cpu) |cb| {
            cb.deinit();
            m.alloc.destroy(cb);
        }
        if (m.cuda) |cb| {
            cb.deinit();
            m.alloc.destroy(cb);
        }
        m.loaded.deinit(m.io);
        m.alloc.destroy(m.loaded);
    }
};

