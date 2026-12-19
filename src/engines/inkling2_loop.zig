//! Inkling 2 循环文本解码器。层访问和消息库顺序对应 inkling2-loop.cpp 的 build_arch_graph。
const std = @import("std");
const gguf = @import("../gguf.zig");
const model_source = @import("../model_source.zig");
const backend = @import("../backend.zig");
const ops = backend.host_ops;
const dspark = @import("drafts/dspark.zig");
const shared = @import("common.zig");
const Matrix = backend.Matrix;
const A = std.mem.Allocator;
const Bytes = []const u8;
const Model = model_source.ModelSource.Loaded;

fn integer(M: *const Model, comptime name: Bytes) !usize {
    const v = M.infoUint(name) orelse return error.MissingConfig;
    if (v == 0 or v > std.math.maxInt(i32)) return error.InvalidConfig;
    return @intCast(v);
}
fn real(M: *const Model, comptime name: Bytes, fallback: ?f32) !f32 {
    const v: f32 = if (M.infoFloat(name)) |x| @floatCast(x) else fallback orelse return error.MissingConfig;
    if (!std.math.isFinite(v)) return error.InvalidConfig;
    return v;
}
/// `name` 可以标量也可以按层是数组；数组时取第 index 项。
fn at(a: A, M: *const Model, comptime name: Bytes, index: usize, n: usize) !usize {
    if (M.infoUint(name)) |v| return @intCast(v);
    const list = (try M.infoUintList(a, name)) orelse return error.MissingConfig;
    if (list.len != n) return error.InvalidConfig;
    return @intCast(list[index]);
}

/// 张量视图（GGUF 顺序维度：[cols, rows(, planes)]）→ backend.Matrix。
fn matrixFromView(o: *backend.MatvecContext, tv: model_source.TensorView, cols: usize, rows: usize, planes: usize, upload: bool) !Matrix {
    if (tv.dims.len != (if (planes == 1) @as(usize, 2) else 3) or tv.dims[0] != cols or tv.dims[1] != rows or (planes > 1 and tv.dims[2] != planes)) return error.InvalidMatrixShape;
    const be = gguf.blockElems(tv.ttype);
    if (cols % be != 0) return error.InvalidMatrixShape;
    const need = (cols / be) * gguf.blockBytes(tv.ttype) * rows * planes;
    if (tv.data.len < need) return error.InvalidMatrixShape;
    const data = tv.data[0..need];
    const dev = if (upload) try o.upload(data) else null;
    return .{ .bytes = data, .cols = cols, .rows = rows, .planes = planes, .kind = tv.ttype, .device = dev };
}

const Loader = struct {
    loaded: *const Model,
    o: *backend.MatvecContext,
    a: A,
    base: Bytes,
    fn name(l: Loader, buf: []u8, key: Bytes, suffix: Bytes) !Bytes {
        return std.fmt.bufPrint(buf, "{s}{s}.{s}", .{ l.base, key, suffix });
    }
    fn tensorOf(l: Loader, key: Bytes, suffix: Bytes) !?model_source.TensorView {
        var buf: [128]u8 = undefined;
        return try l.loaded.tensor(l.a, try l.name(&buf, key, suffix));
    }
    fn matrix(l: Loader, key: Bytes, n: usize, m: usize, planes: usize) !Matrix {
        const tv = (try l.tensorOf(key, "weight")) orelse return error.MissingMatrix;
        return matrixFromView(l.o, tv, n, m, planes, true);
    }
    fn vector(l: Loader, key: Bytes, suffix: Bytes, n: usize) ![]const f32 {
        const tv = (try l.tensorOf(key, suffix)) orelse return error.MissingVector;
        if (tv.nElems() != n) return error.InvalidVectorShape;
        return l.loaded.tensorToF32(l.a, tv);
    }
    fn optional(l: Loader, key: Bytes, suffix: Bytes, n: usize) !?[]const f32 {
        if (try l.tensorOf(key, suffix) == null) return null;
        return try l.vector(key, suffix, n);
    }
};
const Controller = struct { down: Matrix, gain: Matrix, forget: Matrix };
const Loop = struct { query: []const f32, ctrl: [4]Controller };
const Layer = struct {
    heads: usize,
    kv: usize,
    swa: bool,
    ff: usize,
    top: usize,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    gate: Matrix,
    r: Matrix,
    sink: Matrix,
    norm: [3][]const f32,
    clipq: []const f32,
    clipr: []const f32,
    rel_bias: []const f32,
    conv: [4][]const f32,
    dynamic: ?[2]Matrix,
    aq: ?[]const f32,
    fq: []const f32,
    fnorm: []const f32,
    router: Matrix,
    bias: ?[]const f32,
    up: Matrix,
    down: Matrix,
    us: ?[]const f32,
    ds: ?[]const f32,
    loop: ?Loop = null,
};
const State = struct { cache: backend.relative_attention.Cache, hist: [4][]f32 };
const Visit = struct { layer: usize, pass: usize };
fn visit(i: usize, start: usize, end: usize, passes: usize) Visit {
    if (i < start) return .{ .layer = i, .pass = 0 };
    const span = end - start;
    if (i < start + span * passes) return .{ .layer = start + (i - start) % span, .pass = (i - start) / span };
    return .{ .layer = i - (passes - 1) * span, .pass = 0 };
}
fn ci(n: usize) c_int {
    return @intCast(n);
}
fn norm(dst: []f32, src: []const f32, w: ?[]const f32, eps: f32) void {
    ops.wk_host_rms_norm(dst.ptr, src.ptr, if (w) |v| v.ptr else null, ci(dst.len), eps);
}
fn mix(a: A, blocks: []const []const f32, cur: []const f32, queries: []const f32) ![]f32 {
    const d = cur.len;
    const out = try a.alloc(f32, queries.len);
    const states = try a.alloc([*]const f32, blocks.len + 1);
    const tmp = try a.alloc(f32, d);
    norm(tmp, cur, null, 1e-6);
    states[blocks.len] = tmp.ptr;
    for (blocks, 0..) |b, i| states[blocks.len - 1 - i] = b.ptr;
    const scores = try a.alloc(f32, states.len);
    for (0..queries.len / d) |j| ops.wk_host_softmax_mix(out.ptr + j * d, states.ptr, ci(states.len), queries.ptr + j * d, ci(d), scores.ptr);
    return out;
}
fn row(x: []f32, i: usize, width: usize) []f32 {
    return x[i * width ..][0..width];
}
fn projectRows(a: A, o: *backend.MatvecContext, m: Matrix, x: []const f32) ![]f32 {
    const y = try a.alloc(f32, x.len / m.cols * m.rows);
    try m.applyRows(o, y, x, m.rows);
    return y;
}
fn controlRows(a: A, o: *backend.MatvecContext, c: Controller, x: []f32, lanes: []Lane, index: usize, d: usize) !void {
    const pair = try a.alloc(f32, 2 * x.len);
    for (lanes, 0..) |lane, t| {
        const msg = lane.msg.?[index * d ..][0..d];
        const v = row(pair, t, 2 * d);
        norm(v[0..d], row(x, t, d), null, 1e-6);
        norm(v[d..], msg, null, 1e-6);
    }
    const code = try projectRows(a, o, c.down, pair);
    const gain = try projectRows(a, o, c.gain, code);
    const forget = try projectRows(a, o, c.forget, code);
    for (lanes, 0..) |lane, t| ops.wk_host_tanh_gated_update(row(x, t, d).ptr, lane.msg.?.ptr + index * d, row(gain, t, d).ptr, row(forget, t, d).ptr, ci(d));
}
const Lane = struct { cur: []f32, blocks: std.ArrayList([]const f32) = .empty, prelude: []f32 = undefined, prefix: usize = 0, bank: []const []const f32 = &.{}, bank_out: []const f32 = undefined, msg: ?[]f32 = null };
// 每个候选行仅保存该行写入前会被覆盖的环形槽和卷积历史。
const Undo = struct {
    hist: [4][]f32,
    key: []u8,
    value: []u8,
    fn save(a: A, s: *State, pos: usize) !Undo {
        var u: Undo = undefined;
        for (s.hist, 0..) |h, i| u.hist[i] = if (i < 2) try a.dupe(f32, h) else try a.alloc(f32, h.len);
        const rb = s.cache.key.len / s.cache.cap;
        const offset = pos % s.cache.cap * rb;
        u.key = if (pos >= s.cache.cap) try a.dupe(u8, s.cache.key[offset..][0..rb]) else &.{};
        u.value = if (pos >= s.cache.cap) try a.dupe(u8, s.cache.value[offset..][0..rb]) else &.{};
        return u;
    }
    fn restore(u: Undo, s: *State, pos: usize) !void {
        for (s.hist, u.hist) |dst, src| @memcpy(dst, src);
        if (u.key.len > 0) {
            try s.cache.restore(pos % s.cache.cap, u.key, u.value);
        }
    }
};
const Verify = struct {
    undo: ?[]Undo,
    features: []f32,
    ids: []const usize,
    fn capture(v: Verify, t: usize, visit_id: usize, x: []const f32) void {
        for (v.ids, 0..) |id, i| if (id == visit_id) {
            @memcpy(row(v.features, t * v.ids.len + i, x.len), x);
        };
    }
    fn truncate(v: Verify, state: []State, pos: usize, keep: usize, n: usize) !void {
        var r = n;
        while (r > keep) {
            r -= 1;
            for (state, 0..) |*st, i| try v.undo.?[r * state.len + i].restore(st, pos + r);
        }
    }
};
pub const Engine = struct {
    pub const max_seq = shared.default_context_limit;
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    /// 统一模型源（GGUF 或 safetensors 目录），引擎不区分存储格式。
    loaded: *Model,
    o: backend.MatvecContext,
    draft: ?dspark.Model,
    draft_max: usize,
    kv_type: backend.KvType,
    sampler: @import("../sampler.zig").Sampler = undefined,
    d: usize,
    hd: usize,
    rd: usize,
    extent: usize,
    window: usize,
    taps: usize,
    block: usize,
    start: usize,
    end: usize,
    passes: usize,
    experts: usize,
    vocab: usize,
    limit: usize,
    eos: u32,
    eps: f32,
    qclip: f32,
    rclip: f32,
    floor: usize,
    alpha: f32,
    scale: f32,
    beta: f32,
    lb: f32,
    cap: f32,
    embed: Matrix,
    head: Matrix,
    enorm: []const f32,
    onorm: []const f32,
    query: []const f32,
    layers: []Layer,
    pub fn load(e: *Engine, parent: A, path: Bytes, io: std.Io, threads: usize, kind: backend.Kind, kv_type: backend.KvType, context_size: ?u32) !void {
        e.arena = .init(parent);
        errdefer e.arena.deinit();
        const a = e.arena.allocator();
        e.io = io;
        e.draft = null;
        e.draft_max = if (kind == .cuda) 1 else 2;
        e.kv_type = kv_type;
        const loaded_source = try model_source.load(a, io, path);
        const loaded_ptr = try a.create(model_source.ModelSource.Loaded);
        loaded_ptr.* = loaded_source;
        e.loaded = loaded_ptr;
        errdefer e.loaded.deinit(io);
        const M = e.loaded;
        if (!M.isArch("inkling2_loop")) return error.UnsupportedArchitecture;
        const d = try integer(M, "embedding_length");
        e.d = d;
        e.hd = try integer(M, "attention.key_length");
        e.rd = try integer(M, "attention.relative_length");
        e.extent = try integer(M, "attention.relative_extent");
        e.window = try integer(M, "attention.sliding_window");
        e.taps = try integer(M, "shortconv.l_cache");
        e.block = try integer(M, "attn_res.block_size");
        e.start = try integer(M, "loop.start");
        e.end = try integer(M, "loop.end");
        e.passes = try integer(M, "loop.count");
        e.experts = try integer(M, "expert_count");
        e.vocab = try integer(M, "vocab_size_unpadded");
        e.eos = M.stopTokenId() orelse return error.MissingConfig;
        const model_limit = try integer(M, "context_length");
        e.limit = context_size orelse @min(max_seq, model_limit);
        if (e.limit > model_limit) return error.ContextLengthExceeded;
        e.eps = try real(M, "attention.layer_norm_rms_epsilon", null);
        e.qclip = try real(M, "attention.qk_clip", null);
        e.rclip = try real(M, "attention.relative_clip", null);
        e.floor = try integer(M, "attention.log_scale_floor");
        e.alpha = try real(M, "attention.log_scale_alpha", null);
        e.scale = try real(M, "expert_weights_scale", 1);
        e.beta = try real(M, "activation.situ_beta", null);
        e.lb = try real(M, "activation.situ_linear_beta", null);
        e.cap = try real(M, "final_logit_softcapping", 0);
        const depth = try integer(M, "block_count");
        const rank = try integer(M, "loop.gate_rank");
        const padded = try integer(M, "vocab_size");
        if (e.start >= e.end or e.end > depth or e.start % e.block != 0 or e.end % e.block != 0 or e.taps < 2 or e.taps > 64 or e.vocab > padded or e.eos >= e.vocab or e.hd != try integer(M, "attention.value_length") or e.eps <= 0 or e.qclip <= 0 or e.rclip <= 0 or e.beta <= 0 or e.lb <= 0) return error.InvalidConfig;
        const vocab_u64 = M.vocabSize() orelse return error.MissingConfig;
        if (vocab_u64 != e.vocab) return error.InvalidVocabulary;
        var maxwidth = @max(d * 2, rank);
        for (0..depth) |i| maxwidth = @max(maxwidth, (try at(a, M, "attention.head_count", i, depth)) * @max(e.rd, e.hd), (try at(a, M, "expert_feed_forward_length", i, depth)) * 2);
        e.o = try backend.MatvecContext.init(a, io, kind, threads, maxwidth, @max(maxwidth, padded, e.experts));
        errdefer e.o.deinit();
        var l = Loader{ .loaded = M, .o = &e.o, .a = a, .base = "" };
        const emb_tv = (try M.tensor(a, "token_embd.weight")) orelse return error.MissingMatrix;
        e.embed = try matrixFromView(&e.o, emb_tv, d, padded, 1, kind == .cuda);
        if (!e.embed.canReadRow()) return error.UnsupportedEmbedding;
        e.head = try l.matrix("output", d, padded, 1);
        e.enorm = try l.vector("token_embd_norm", "weight", d);
        e.onorm = try l.vector("output_norm", "weight", d);
        e.query = try l.vector("output_res_query", "weight", d);
        e.layers = try a.alloc(Layer, depth);
        for (e.layers, 0..) |*w, i| {
            var buf: [32]u8 = undefined;
            l.base = try std.fmt.bufPrint(&buf, "blk.{d}.", .{i});
            const h = try at(a, M, "attention.head_count", i, depth);
            const kh = try at(a, M, "attention.head_count_kv", i, depth);
            const ff = try at(a, M, "expert_feed_forward_length", i, depth);
            const top = try at(a, M, "expert_used_count", i, depth);
            const swa = (try at(a, M, "attention.sliding_window_pattern", i, depth)) != 0;
            if (h == 0 or kh == 0 or h % kh != 0 or ff == 0 or top == 0 or top > e.experts or !backend.kvTypeFits(kh * e.hd, kv_type)) return error.InvalidConfig;
            const qdim = h * e.hd;
            const kdim = kh * e.hd;
            const taps = e.taps;
            const normals = if (swa) [3][]const f32{ @as([]const f32, try l.vector("attn_norm", "weight", d)), undefined, undefined } else [3][]const f32{ try l.vector("attn_q_inp_norm", "weight", d), try l.vector("attn_k_inp_norm", "weight", d), try l.vector("attn_v_inp_norm", "weight", d) };
            w.* = .{
                .heads = h,
                .kv = kh,
                .swa = swa,
                .ff = ff,
                .top = top,
                .q = try l.matrix("attn_q", d, qdim, 1),
                .k = try l.matrix("attn_k", d, kdim, 1),
                .v = try l.matrix("attn_v", d, kdim, 1),
                .out = try l.matrix("attn_output", qdim, d, 1),
                .gate = try l.matrix("attn_gate", d, qdim, 1),
                .r = try l.matrix("attn_rel", d, h * e.rd, 1),
                .sink = try l.matrix("attn_sink_proj", d, h, 1),
                .norm = normals,
                .clipq = try l.vector("attn_q_clip", "weight", qdim),
                .clipr = try l.vector("attn_rel_clip", "weight", h * e.rd),
                .rel_bias = try l.vector("attn_rel_bias", "weight", e.rd * (if (swa) e.window else e.extent)),
                .conv = .{ try l.vector("attn_k_conv", "weight", taps * kdim), try l.vector("attn_v_conv", "weight", taps * kdim), try l.vector("attn_post_conv", "weight", taps * d), try l.vector("ffn_post_conv", "weight", taps * d) },
                .dynamic = if (swa) null else .{ try l.matrix("attn_k_conv_proj", d, kh * taps, 1), try l.matrix("attn_v_conv_proj", d, kh * taps, 1) },
                .aq = if (i == 0) null else try l.vector("attn_res_query", "weight", if (swa) d else d * 3),
                .fq = try l.vector("ffn_res_query", "weight", d),
                .fnorm = try l.vector("ffn_norm", "weight", d),
                .router = try l.matrix("ffn_gate_inp", d, e.experts, 1),
                .bias = try l.optional("exp_probs_b", "bias", e.experts),
                .up = try l.matrix("ffn_gate_up_exps", d, 2 * ff, e.experts),
                .down = try l.matrix("ffn_down_exps", ff, d, e.experts),
                .us = try l.optional("ffn_gate_up_exps", "scale", e.experts),
                .ds = try l.optional("ffn_down_exps", "scale", e.experts),
            };
            if ((w.up.kind == .nvfp4 and w.us == null) or (w.down.kind == .nvfp4 and w.ds == null)) return error.MissingExpertScale;
            if (swa) {
                w.norm[1] = w.norm[0];
                w.norm[2] = w.norm[0];
            }
            if (i >= e.start and i < e.end) {
                var loop = Loop{ .query = try l.vector("loop_msg_query", "weight", 4 * d), .ctrl = undefined };
                inline for (.{ "q", "k", "v", "ffn" }, 0..) |name, j| loop.ctrl[j] = .{
                    .down = try l.matrix("loop_" ++ name ++ "_ctrl_down", 2 * d, rank, 1),
                    .gain = try l.matrix("loop_" ++ name ++ "_ctrl_gain", rank, d, 1),
                    .forget = try l.matrix("loop_" ++ name ++ "_ctrl_forget", rank, d, 1),
                };
                w.loop = loop;
            }
        }
    }
    pub fn loadDraft(e: *Engine, path: Bytes, threads: usize) !void {
        if (e.draft != null) return error.DraftAlreadyLoaded;
        var draft: dspark.Model = undefined;
        try draft.load(e.arena.allocator(), e.io, path, std.meta.activeTag(e.o), threads, e.d, e.vocab, e.layers.len + (e.passes - 1) * (e.end - e.start));
        e.draft = draft;
    }
    pub fn deinit(e: *Engine) void {
        if (e.draft) |*m| m.deinit();
        e.o.deinit();
        e.loaded.deinit(e.io);
        e.arena.deinit();
    }
    pub fn layerVisit(e: *const Engine, i: usize) Visit {
        return visit(i, e.start, e.end, e.passes);
    }
    fn initState(e: *Engine, a: A, length: usize) ![]State {
        const result = try a.alloc(State, e.layers.len + (e.passes - 1) * (e.end - e.start));
        var initialized: usize = 0;
        errdefer for (result[0..initialized]) |st| st.cache.deinit(a);
        for (result, 0..) |*s, i| {
            const v = visit(i, e.start, e.end, e.passes);
            const l = e.layers[v.layer];
            const k = l.kv * e.hd;
            const cap = if (l.swa) @min(length, e.window) else length;
            s.* = .{ .cache = try backend.relative_attention.Cache.init(a, &e.o, e.kv_type, cap, l.kv, e.hd), .hist = undefined };
            initialized += 1;
            for (&s.hist, [_]usize{ k, k, e.d, e.d }) |*hist, n| {
                hist.* = try a.alloc(f32, n * (e.taps - 1));
                @memset(hist.*, 0);
            }
        }
        return result;
    }
    fn convolve(e: *Engine, l: *const Layer, s: *State, i: usize, x: []f32, dynamic: ?[]const f32) void {
        ops.wk_host_residual_short_conv(x.ptr, s.hist[i].ptr, l.conv[i].ptr, if (dynamic) |v| v.ptr else null, ci(x.len), ci(e.taps), ci(if (dynamic != null) l.kv else 1));
    }
    fn normalizeAttention(e: *Engine, l: *const Layer, pos: usize, q: []f32, k: []f32, val: []f32, r: []f32) void {
        const tau = if (l.swa) 1 else 1 + e.alpha * @log(@max(1, @as(f32, @floatFromInt(pos + 1)) / @as(f32, @floatFromInt(e.floor))));
        ops.wk_host_clip_head_norm(q.ptr, l.clipq.ptr, ci(e.hd), ci(l.heads), e.qclip, tau);
        ops.wk_host_clip_head_norm(k.ptr, null, ci(e.hd), ci(l.kv), e.qclip, 1);
        ops.wk_host_clip_head_norm(r.ptr, l.clipr.ptr, ci(e.rd), ci(l.heads), e.rclip, tau);
        for (0..l.kv) |h| {
            const v = val[h * e.hd ..][0..e.hd];
            norm(v, v, null, e.eps);
        }
    }
    fn layerRows(e: *Engine, a: A, token_arena: A, l: *const Layer, s: *State, ip: usize, pos: usize, lanes: []Lane, verify: ?Verify, visit_id: usize, nvis: usize) !void {
        const d = e.d;
        const n = lanes.len;
        const o = &e.o;
        var inputs: [3][]f32 = undefined;
        for (&inputs) |*v| v.* = try a.alloc(f32, n * d);
        for (lanes, 0..) |lane, t| {
            const mixed = if (l.aq) |aq| try mix(a, lane.blocks.items, lane.cur, aq) else lane.cur;
            for (inputs, 0..) |x, i| @memcpy(row(x, t, d), if (l.swa or l.aq == null) mixed else mixed[i * d ..][0..d]);
        }
        for (inputs, 0..) |x, i| {
            if (lanes[0].msg != null) try controlRows(a, o, l.loop.?.ctrl[i], x, lanes, i, d);
            for (0..n) |t| {
                const v = row(x, t, d);
                norm(v, v, l.norm[i], e.eps);
            }
        }
        const qs = try projectRows(a, o, l.q, inputs[0]);
        const ks = try projectRows(a, o, l.k, inputs[1]);
        const vs = try projectRows(a, o, l.v, inputs[2]);
        const rs = try projectRows(a, o, l.r, inputs[0]);
        const sinks = try projectRows(a, o, l.sink, inputs[0]);
        const gates = try projectRows(a, o, l.gate, inputs[0]);
        const ats = try a.alloc(f32, qs.len);
        const kd = if (l.dynamic) |w| try projectRows(a, o, w[0], inputs[1]) else null;
        const vd = if (l.dynamic) |w| try projectRows(a, o, w[1], inputs[2]) else null;
        const attention: backend.relative_attention.Input = .{ .q = qs, .rel = rs, .sink = sinks, .gate = gates, .bias = l.rel_bias, .kv = l.kv, .out = ats };
        const save_undo = if (verify) |v| v.undo != null else false;
        for (0..n) |t| {
            if (verify) |v| if (v.undo) |undo| {
                if (t > 0) undo[t * nvis + visit_id] = try Undo.save(token_arena, s, pos + t);
            };
            const k = row(ks, t, l.k.rows);
            const value = row(vs, t, l.v.rows);
            e.convolve(l, s, 0, k, if (kd) |x| row(x, t, l.kv * e.taps) else null);
            e.convolve(l, s, 1, value, if (vd) |x| row(x, t, l.kv * e.taps) else null);
            e.normalizeAttention(l, pos + t, row(qs, t, l.q.rows), k, value, row(rs, t, l.r.rows));
            if (save_undo) try s.cache.attend(a, pos + t, k, value, attention.rows(t, 1, n), null);
        }
        if (!save_undo) try s.cache.attendRows(a, pos, ks, vs, attention, null, n);
        const residuals = try projectRows(a, o, l.out, ats);
        const ff = try a.alloc(f32, n * d);
        for (lanes, 0..) |*lane, t| {
            const residual = row(residuals, t, d);
            if (verify) |v| if (v.undo) |undo| {
                if (t > 0) @memcpy(undo[t * nvis + visit_id].hist[2], s.hist[2]);
            };
            e.convolve(l, s, 2, residual, null);
            if (ip % e.block == 0) {
                const saved = try token_arena.alloc(f32, d);
                norm(saved, lane.cur, null, 1e-6);
                try lane.blocks.append(token_arena, saved);
            } else ops.wk_host_axpy(residual.ptr, lane.cur.ptr, ci(d), 1);
            @memcpy(row(ff, t, d), try mix(a, lane.blocks.items, residual, l.fq));
        }
        if (lanes[0].msg != null) try controlRows(a, o, l.loop.?.ctrl[3], ff, lanes, 3, d);
        for (0..n) |t| {
            const f = row(ff, t, d);
            norm(f, f, l.fnorm, e.eps);
        }
        const scores = try projectRows(a, o, l.router, ff);
        const ids = try a.alloc(c_int, n * l.top);
        const weights = try a.alloc(f32, n * l.top);
        for (0..n) |t| ops.wk_host_sigmoid_topk(row(scores, t, e.experts).ptr, if (l.bias) |b| b.ptr else null, ci(e.experts), ci(l.top), ids.ptr + t * l.top, weights.ptr + t * l.top, e.scale);
        const outs = try token_arena.alloc(f32, n * d);
        try expertFfn(o, a, .{ .up = l.up, .down = l.down, .ids = ids, .weights = weights, .up_scale = l.us, .down_scale = l.ds, .beta = e.beta, .limit = e.lb }, ff, outs);
        for (lanes, 0..) |*lane, t| {
            const out = row(outs, t, d);
            if (verify) |v| if (v.undo) |undo| {
                if (t > 0) @memcpy(undo[t * nvis + visit_id].hist[3], s.hist[3]);
            };
            e.convolve(l, s, 3, out, null);
            ops.wk_host_axpy(out.ptr, row(residuals, t, d).ptr, ci(d), 1);
            lane.cur = out;
        }
    }
    fn forwardRows(e: *Engine, a: A, state: []State, tokens: []const u32, pos: usize, logits: ?[]f32, verify: ?Verify) !void {
        var work = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer work.deinit();
        const lanes = try a.alloc(Lane, tokens.len);
        for (lanes, tokens) |*lane, token| {
            if (token >= e.vocab) return error.UnknownToken;
            lane.* = .{ .cur = try a.alloc(f32, e.d) };
            e.embed.row(lane.cur, token);
            norm(lane.cur, lane.cur, e.enorm, e.eps);
        }
        for (state, 0..) |*st, i| {
            const v = visit(i, e.start, e.end, e.passes);
            const l = &e.layers[v.layer];
            _ = work.reset(.retain_capacity);
            const temp = work.allocator();
            for (lanes, 0..) |*lane, t| {
                if (v.layer == e.start) {
                    if (v.pass == 0) {
                        lane.prelude = lane.cur;
                        lane.prefix = lane.blocks.items.len;
                    } else {
                        lane.bank = try a.dupe([]const f32, lane.blocks.items[lane.prefix + 1 ..]);
                        lane.bank_out = lane.cur;
                        lane.blocks.shrinkRetainingCapacity(lane.prefix);
                        lane.cur = lane.prelude;
                    }
                }
                if (verify) |batch| batch.capture(t, i, lane.cur);
                lane.msg = if (v.pass > 0) try mix(temp, lane.bank, lane.bank_out, l.loop.?.query) else null;
            }
            try e.layerRows(temp, a, l, st, v.layer, pos, lanes, verify, i, state.len);
        }
        if (logits != null or verify != null) {
            const hidden = try a.alloc(f32, tokens.len * e.d);
            for (lanes, 0..) |lane, t| {
                const x = row(hidden, t, e.d);
                norm(x, try mix(a, lane.blocks.items, lane.cur, e.query), e.onorm, e.eps);
                if (verify) |batch| batch.capture(t, state.len, x);
            }
            if (logits) |ys| {
                try e.head.applyRows(&e.o, ys, if (ys.len == e.vocab) hidden[hidden.len - e.d ..] else hidden, e.vocab);
                ops.wk_host_softcap(ys.ptr, ci(ys.len), e.cap);
            }
        }
    }
    pub fn generate(e: *Engine, a: A, prompt: []const u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque) !shared.GenResult {
        return e.generateRows(a, prompt, &.{}, 0, n, progress, ctx, null);
    }
    pub fn generateRows(e: *Engine, a: A, prompt: []const u32, rows: []const shared.InputRow, next: u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !shared.GenResult {
        _ = next;
        if (rows.len != 0) return error.UnsupportedImageInput;
        if (prompt.len == 0 or prompt.len >= e.limit) return error.ContextLengthExceeded;
        if (@import("build_options").cuda_linked and e.o == .cuda) return GraphSession.generate(e, a, prompt, n, progress, ctx, halt);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        const count = @min(n, e.limit - prompt.len);
        const state = try e.initState(scratch, prompt.len + count);
        defer for (state) |st| st.cache.deinit(scratch);
        const logits = try scratch.alloc(f32, e.vocab);
        const sample_scratch = try scratch.alloc(f32, e.vocab);
        var session = if (e.draft) |*m| try dspark.Session.init(scratch, m, prompt.len + count) else null;
        const draft = if (session) |*ss| ss else null;
        const start = std.Io.Clock.Timestamp.now(e.io, .awake);
        var round_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer round_arena.deinit();
        var prefill_pos: usize = 0;
        while (prefill_pos < prompt.len) {
            _ = round_arena.reset(.retain_capacity);
            const tmp = round_arena.allocator();
            const nrows: usize = @min(backend.relative_attention.batch_rows, prompt.len - prefill_pos);
            const taps: ?Verify = if (draft) |ss| .{ .undo = null, .features = try tmp.alloc(f32, nrows * ss.features.len), .ids = ss.model.taps } else null;
            try e.forwardRows(tmp, state, prompt[prefill_pos..][0..nrows], prefill_pos, if (prefill_pos + nrows == prompt.len) logits else null, taps);
            if (draft) |ss| for (0..nrows) |t| {
                @memcpy(ss.features, row(taps.?.features, t, ss.features.len));
                try ss.ingest(tmp, prefill_pos + t);
            };
            prefill_pos += nrows;
        }
        const middle = std.Io.Clock.Timestamp.now(e.io, .awake);
        var generated: std.ArrayList(u32) = .empty;
        errdefer generated.deinit(a);
        var eos = false;
        var rounds: usize = 0;
        var proposed: usize = 0;
        var accepted: usize = 0;
        var next_token = e.sampler.sample(logits, sample_scratch);
        decode: while (generated.items.len < count) {
            if (next_token == e.eos) {
                eos = true;
                break;
            }
            try generated.append(a, next_token);
            if (progress) |cb| cb(ctx, next_token);
            if ((halt != null and halt.?.*) or generated.items.len == count) break;
            _ = round_arena.reset(.retain_capacity);
            const pos = prompt.len + generated.items.len - 1;
            if (draft) |ss| {
                const a_round = round_arena.allocator();
                const chain = try a_round.alloc(u32, @min(ss.model.block - 1, e.draft_max, count - generated.items.len));
                try ss.propose(a_round, next_token, e.embed, e.head, chain);
                rounds += 1;
                proposed += chain.len;
                const inputs = try a_round.alloc(u32, chain.len + 1);
                inputs[0] = next_token;
                @memcpy(inputs[1..], chain);
                const batch = Verify{ .undo = try a_round.alloc(Undo, inputs.len * state.len), .features = try a_round.alloc(f32, inputs.len * ss.features.len), .ids = ss.model.taps };
                const ys = try a_round.alloc(f32, inputs.len * e.vocab);
                try e.forwardRows(a_round, state, inputs, pos, ys, batch);
                for (inputs, 0..) |_, t| {
                    @memcpy(ss.features, row(batch.features, t, ss.features.len));
                    try ss.ingest(a_round, pos + t);
                    next_token = e.sampler.sample(row(ys, t, e.vocab), sample_scratch);
                    if (t == chain.len or next_token != chain[t]) {
                        try batch.truncate(state, pos, t + 1, inputs.len);
                        continue :decode;
                    }
                    accepted += 1;
                    if (next_token == e.eos) {
                        eos = true;
                        break :decode;
                    }
                    try generated.append(a, next_token);
                    if (progress) |cb| cb(ctx, next_token);
                    if ((halt != null and halt.?.*) or generated.items.len == count) break :decode;
                }
                unreachable;
            }
            try e.forwardRows(round_arena.allocator(), state, &.{next_token}, pos, logits, null);
            next_token = e.sampler.sample(logits, sample_scratch);
        }
        const end = std.Io.Clock.Timestamp.now(e.io, .awake);
        const ms = @as(f64, @floatFromInt(middle.durationTo(end).raw.nanoseconds)) / 1e6;
        const total = generated.items.len;
        return .{ .tokens = try generated.toOwnedSlice(a), .spec_rounds = rounds, .spec_proposed = proposed, .spec_accepted = accepted, .prefill_ms = @as(f64, @floatFromInt(start.durationTo(middle).raw.nanoseconds)) / 1e6, .decode_ms = ms, .ms_per_token = ms / @as(f64, @floatFromInt(@max(total, 1))), .hit_eos = eos, .hit_context_limit = !eos and total == e.limit - prompt.len };
    }
};

// 每种图形状独立录制；位置、专家路由和草稿接受长度在设备端随重放更新。
const GraphSession = struct {
    const rg = backend.row_graph;
    const G = rg.Graph;
    const Vec = rg.Vec;
    const GraphState = struct { cap: usize, slots: usize, rb: usize, k: Vec, v: Vec, hist: [4]Vec };
    const Phase = enum { prefill, last, decode, verify };

    e: *Engine,
    a: A,
    state: []GraphState,
    history: Vec,
    prompt: Vec,
    chain: Vec,
    reply: Vec,
    draft: ?dspark.DeviceSession,
    bank_queries: ?Vec = null,
    phase: Phase = .prefill,
    n: usize = 0,
    batch: usize = 1,
    fn mixStates(s: *GraphSession, g: *G, blocks: []const Vec, cur: Vec, q: []const f32, tokens: usize) !Vec {
        const states = try s.a.alloc(Vec, blocks.len + 1);
        defer s.a.free(states);
        for (blocks, 0..) |v, i| states[blocks.len - 1 - i] = v;
        const current = g.tmp(cur.len);
        try g.norm(current, cur, null, cur.len / tokens, 1e-6);
        states[blocks.len] = current;
        return g.mix(states, q, cur.len / tokens, tokens);
    }
    fn control(g: *G, c: anytype, dst: Vec, x: Vec, msg: Vec, d: usize) !void {
        const mark = g.cursor;
        const pair = g.tmp(2 * x.len);
        try g.normPair(pair, x, msg, d, 1e-6);
        const code = try g.proj(c.down, pair, c.down.rows);
        try g.projectUpdate(dst, x, msg, c.gain, c.forget, code);
        g.cursor = mark;
    }
    fn target(s: *GraphSession, g: *G) !void {
        const e = s.e;
        const d = e.d;
        const tokens = s.batch;
        const width = d * tokens;
        const base = g.ctl;
        const controls = if (tokens > 1) g.tmp(tokens * base.len) else base;
        const verifying = s.phase == .verify;
        const selected = if (verifying) g.tmp(1) else null;
        if (verifying) {
            const ids = g.tmp(tokens);
            try g.copy(ids[0..1], g.field("token_out"));
            try g.copy(ids[1..], s.chain[0..s.n]);
            try g.scatter(ids, s.prompt, 1);
            g.history_trace = .{ .history = s.history, .rows = g.tmp(tokens * s.history.len) };
        }
        defer g.history_trace = null;
        var cur = if (tokens > 1) try g.gatherPrompt(e.embed, s.prompt, controls, tokens) else cur: {
            if (s.phase == .prefill or s.phase == .last) try rg.loadId(g, s.prompt, g.field("pos"), g.field("tok")) else try g.copy(g.field("tok"), g.field("token_out"));
            break :cur try g.gather(e.embed, base);
        };
        const features = if (s.draft) |draft| g.tmp(draft.features.len * tokens) else null;
        try g.norm(cur, cur, e.enorm, d, e.eps);
        var blocks: std.ArrayList(Vec) = .empty;
        var bank: []const Vec = &.{};
        var bank_out: Vec = undefined;
        var messages: ?Vec = null;
        var prelude: Vec = undefined;
        var prefix_len: usize = 0;
        for (s.state, 0..) |st, i| {
            const v = e.layerVisit(i);
            const l = &e.layers[v.layer];
            if (v.layer == e.start) {
                if (v.pass == 0) {
                    prelude = cur;
                    prefix_len = blocks.items.len;
                } else {
                    bank = try s.a.dupe(Vec, blocks.items[prefix_len + 1 ..]);
                    bank_out = cur;
                    // 本轮循环内各层查询同一组上轮状态。按层排列四个查询，重放时只混合一次。
                    if (tokens == 1 or verifying) if (s.bank_queries) |queries| {
                        messages = try s.mixStates(g, bank, bank_out, queries, tokens);
                    };
                    blocks.shrinkRetainingCapacity(prefix_len);
                    cur = prelude;
                }
            }
            if (s.draft) |*draft| try draft.tapRows(g, features.?, i, cur, tokens);
            const next = g.tmp(width);
            const saved = if (v.layer % e.block == 0) g.tmp(width) else null;
            const mark = g.cursor;
            const msg = if (v.pass == 0) null else if (messages) |all|
                all[(v.layer - e.start) * 4 * width ..][0 .. 4 * width]
            else
                try s.mixStates(g, bank, bank_out, l.loop.?.query, tokens);
            const mixed = if (l.aq) |q| try s.mixStates(g, blocks.items, cur, q, tokens) else cur;
            var ins: [3]Vec = undefined;
            for (&ins, 0..) |*x, j| {
                // 滑窗三个分支共用同一输入和归一化权重；带控制消息时各分支分别更新。
                if (j > 0 and l.swa and msg == null) {
                    x.* = ins[0];
                    continue;
                }
                x.* = g.tmp(width);
                const src = if (l.swa or l.aq == null) mixed else mixed[j * width ..][0..width];
                if (msg) |m| {
                    try control(g, l.loop.?.ctrl[j], x.*, src, m[j * width ..][0..width], d);
                }
                try g.norm(x.*, if (msg != null) x.* else src, l.norm[j], d, e.eps);
            }
            const q, const k, const val, const r, const sink, const gate = try g.projections(
                6,
                .{ l.q, l.k, l.v, l.r, l.sink, l.gate },
                .{ ins[0], ins[1], ins[2], ins[0], ins[0], ins[0] },
            );
            var dyn: [2]?Vec = .{ null, null };
            if (l.dynamic) |w| for (w, 0..) |m, j| {
                dyn[j] = try g.proj(m, ins[j + 1], m.rows);
            };
            const kind: c_int = switch (e.kv_type) {
                .f32 => -1,
                .f16 => 0,
                .q8_0 => 1,
                .q4_0 => 2,
            };
            try g.prepareAttention(.{
                .query = .{ q, r },
                .clip_weights = .{ l.clipq, l.clipr },
                .relative_width = e.rd,
                .relative_threshold = e.rclip,
                .alpha = if (l.swa) 0 else e.alpha,
                .floor = e.floor,
                .kv = .{ k, val },
                .history = st.hist[0..2].*,
                .conv_weights = l.conv[0..2].*,
                .dynamic = dyn,
                .cache = .{ st.k, st.v },
                .taps = e.taps,
                .kv_heads = l.kv,
                .head_width = e.hd,
                .row_bytes = st.rb,
                .kv_kind = kind,
                .slots = st.slots,
                .tokens = tokens,
                .threshold = e.qclip,
                .eps = e.eps,
            });
            const att = try g.relative(st.k, st.v, q, r, sink, gate, l.rel_bias, st.cap, l.heads, l.kv, e.hd, e.rd, kind, st.slots, tokens);
            const res = try g.proj(l.out, att, d);
            try g.convAdd(res, res, null, st.hist[2], l.conv[2], if (saved == null) cur else null, e.taps, tokens);
            if (saved) |x| {
                try g.norm(x, cur, null, d, 1e-6);
                try blocks.append(s.a, x);
            }
            const ff = try s.mixStates(g, blocks.items, res, l.fq, tokens);
            if (msg) |m| try control(g, l.loop.?.ctrl[3], ff, ff, m[3 * width ..][0..width], d);
            try g.norm(ff, ff, l.fnorm, d, e.eps);
            const ids = g.tmp(tokens * l.top);
            const us = g.tmp(tokens * l.top);
            const ds = g.tmp(tokens * l.top);
            try g.route(try g.proj(l.router, ff, e.experts), l.bias, ids, ds, l.us, l.ds, us, e.scale, tokens);
            const pair = try g.indexed(l.up, ff, ids, l.top);
            const act = try g.situ(pair, us, e.beta, e.lb);
            const vals = try g.indexed(l.down, act, ids, 1);
            try g.convAdd(next, vals, ds, st.hist[3], l.conv[3], res, e.taps, tokens);
            g.cursor = mark;
            cur = next;
        }
        if (s.phase != .prefill or s.draft != null) {
            const hidden = try s.mixStates(g, blocks.items, cur, e.query, tokens);
            try g.norm(hidden, hidden, e.onorm, d, e.eps);
            if (verifying) {
                const logits = try g.proj(e.head, hidden, e.vocab);
                try g.softcap(logits, e.cap);
                try g.verifyRows(logits, s.chain[0..s.n], e.eos, s.reply[0..1], selected.?, e.sampler.temperature <= 0);
            }
            if (s.draft) |*draft| {
                try draft.tapRows(g, features.?, s.state.len, hidden, tokens);
                try draft.ingestRows(g, features.?, tokens, selected);
            }
            if (s.phase == .last or s.phase == .decode) {
                const logits = try g.proj(e.head, hidden[hidden.len - d ..], e.vocab);
                try g.softcap(logits, e.cap);
                try g.sample(logits, e.sampler.temperature <= 0, false);
                if (e.sampler.temperature > 0) {
                    try g.copy(g.field("rng_lo"), g.field("rng_out_lo"));
                    try g.copy(g.field("rng_hi"), g.field("rng_out_hi"));
                }
            }
        }
        if (selected) |r| {
            try g.selectRow(s.history, g.history_trace.?.rows, r);
            const ctl = g.tmp(base.len);
            try g.selectRow(ctl, controls, r);
            try g.copy(base[0..1], ctl[0..1]);
        } else if (tokens > 1) try g.copy(base[0..1], controls[(tokens - 1) * base.len ..][0..1]);
        try rg.advance(g, g.field("pos"));
    }
    fn draftAndVerify(s: *GraphSession, g: *G) !void {
        const mark = g.cursor;
        try s.draft.?.propose(g, s.e.embed, s.e.head, s.chain[0..s.n]);
        // 草稿链已写入常驻缓冲，验证可在同一张图内复用临时区。
        g.cursor = mark;
        try s.target(g);
        try g.copy(s.reply[1..2], g.field("token_out"));
    }

    fn generate(e: *Engine, a: A, prompt: []const u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !shared.GenResult {
        for (prompt) |token| if (token >= e.vocab) return error.UnknownToken;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const tmp = arena.allocator();
        var g = try G.init(tmp);
        defer g.deinit();
        const count = @min(n, e.limit - prompt.len);
        const capacity = prompt.len + count;
        const visits = e.layers.len + (e.passes - 1) * (e.end - e.start);
        const states = try tmp.alloc(GraphState, visits);
        // 相对注意力的分片临时区随批宽和上下文长度的乘积增长。
        const batch_limit = @max(1, 704 * @as(usize, Engine.max_seq) / @max(capacity, Engine.max_seq));
        const batch: usize = if (@import("../process_env.zig").get("WUKONG_NO_BATCH") != null) 1 else @min(batch_limit, prompt.len);
        const max = if (e.draft) |m| @min(e.draft_max, m.block - 1) else 0;
        var history_len: usize = 0;
        for (0..visits) |i| history_len += 2 * (e.taps - 1) * (e.layers[e.layerVisit(i).layer].kv * e.hd + e.d);
        const history = try g.alloc(history_len);
        try g.clear(history);
        var history_offset: usize = 0;
        for (states, 0..) |*st, i| {
            const l = e.layers[e.layerVisit(i).layer];
            const cap = if (l.swa) @min(e.window, capacity) else capacity;
            const kd = l.kv * e.hd;
            const rb = backend.kvRowBytes(kd, e.kv_type);
            // 同批后续行可以先写 KV；额外槽位保留较早行仍需读取的滑窗历史。
            const slots = @min(capacity, cap + @max(batch - 1, max));
            st.* = .{ .cap = cap, .slots = slots, .rb = rb, .k = try g.alloc((rb * slots + 3) / 4), .v = try g.alloc((rb * slots + 3) / 4), .hist = undefined };
            for (&st.hist, [_]usize{ kd, kd, e.d, e.d }) |*h, w| {
                h.* = history[history_offset..][0 .. (e.taps - 1) * w];
                history_offset += h.len;
            }
        }
        const ids = try g.alloc(if (max > 0) capacity else prompt.len);
        try g.put(ids, std.mem.sliceAsBytes(prompt));
        const reply = try g.alloc(2 + max);
        var s = GraphSession{ .e = e, .a = tmp, .state = states, .history = history, .prompt = ids, .chain = reply[2..], .reply = reply, .draft = if (e.draft) |*m| try dspark.DeviceSession.init(tmp, &g, m, capacity) else null };
        const span = e.end - e.start;
        if (e.passes > 1 and span <= 65535 / 4) {
            const parts = try tmp.alloc([]const f32, span);
            for (parts, e.layers[e.start..e.end]) |*part, layer| part.* = layer.loop.?.query;
            s.bank_queries = g.concatWeights(parts) catch |err| switch (err) {
                error.CudaOutOfMemory => null,
                else => return err,
            };
        }
        var ctl = backend.GraphCtl{ .vocab = @intCast(e.vocab), .temperature_bits = @bitCast(e.sampler.temperature), .top_k = @intCast(@min(e.vocab, e.sampler.top_k)), .top_p_bits = @bitCast(e.sampler.top_p), .rng_lo = @bitCast(@as(u32, @truncate(e.sampler.state))), .rng_hi = @bitCast(@as(u32, @truncate(e.sampler.state >> 32))) };
        try g.put(g.ctl, std.mem.asBytes(&ctl));
        var pre: rg.Slot = .{};
        var last: rg.Slot = .{};
        var decode: rg.Slot = .{};
        const verifies = try tmp.alloc(rg.Slot, max + 1);
        @memset(verifies, .{});
        const begin = std.Io.Clock.Timestamp.now(e.io, .awake);
        var rest = prompt.len;
        s.batch = batch;
        while (rest > 0) {
            s.batch = @min(s.batch, rest);
            s.phase = if (s.batch == rest) .last else .prefill;
            g.run(if (s.phase == .last) &last else &pre, &s, GraphSession.target) catch |err| switch (err) {
                // 临时区在录图和推进位置之前分配，失败时从同一位置缩批重试。
                error.CudaOutOfMemory => {
                    if (s.batch == 1) return err;
                    // 末批录图失败后也可能重新进入预填充，旧图的行数已失效。
                    pre = .{};
                    s.batch = @max(1, s.batch / 2);
                    continue;
                },
                else => return err,
            };
            rest -= s.batch;
        }
        s.batch = 1;

        var token: u32 = 0;
        try g.get(std.mem.asBytes(&token), g.field("token_out"));
        const middle = std.Io.Clock.Timestamp.now(e.io, .awake);
        var output: std.ArrayList(u32) = .empty;
        errdefer output.deinit(a);
        var rounds: usize = 0;
        var proposed: usize = 0;
        var accepted: usize = 0;
        var eos = false;
        const round_output = try tmp.alloc(u32, 2 + max);
        outer: while (output.items.len < count) {
            if (token == e.eos) {
                eos = true;
                break;
            }
            try output.append(a, token);
            if (progress) |cb| cb(ctx, token);
            if (output.items.len == count or (halt != null and halt.?.*)) break;
            // 温度采样给整链接受后的目标 token 留一位，避免达到预算后再推进随机状态。
            const remaining = count - output.items.len;
            const candidates = if (e.sampler.temperature > 0) remaining - 1 else remaining;
            if (max != 0 and candidates != 0) {
                s.n = @min(max, candidates);
                s.phase = .verify;
                s.batch = s.n + 1;
                try g.run(&verifies[s.n], &s, GraphSession.draftAndVerify);
                s.batch = 1;
                try g.get(std.mem.sliceAsBytes(round_output[0 .. 2 + s.n]), s.reply);
                const kept = round_output[0];
                token = round_output[1];
                if (kept > s.n) return error.InvalidVerifyCount;
                rounds += 1;
                proposed += s.n;
                accepted += kept;
                if (kept > 0) {
                    for (round_output[2..][0..kept]) |id| {
                        if (id == e.eos) {
                            eos = true;
                            break :outer;
                        }
                        try output.append(a, id);
                        if (progress) |cb| cb(ctx, id);
                        if (output.items.len == count or (halt != null and halt.?.*)) break :outer;
                    }
                }
            } else {
                s.phase = .decode;
                try g.run(&decode, &s, GraphSession.target);
                try g.get(std.mem.asBytes(&token), g.field("token_out"));
            }
        }
        if (e.sampler.temperature > 0) {
            try g.get(std.mem.asBytes(&ctl.rng_lo), g.field("rng_lo"));
            try g.get(std.mem.asBytes(&ctl.rng_hi), g.field("rng_hi"));
            e.sampler.state = (@as(u64, @as(u32, @bitCast(ctl.rng_hi))) << 32) | @as(u32, @bitCast(ctl.rng_lo));
        }
        const end = std.Io.Clock.Timestamp.now(e.io, .awake);
        const ms = @as(f64, @floatFromInt(middle.durationTo(end).raw.nanoseconds)) / 1e6;
        const total = output.items.len;
        return .{ .tokens = try output.toOwnedSlice(a), .spec_rounds = rounds, .spec_proposed = proposed, .spec_accepted = accepted, .prefill_ms = @as(f64, @floatFromInt(begin.durationTo(middle).raw.nanoseconds)) / 1e6, .decode_ms = ms, .ms_per_token = ms / @as(f64, @floatFromInt(@max(1, total))), .hit_eos = eos, .hit_context_limit = !eos and total == e.limit - prompt.len };
    }
};

test "循环层访问按物理权重复用且每遍占独立状态槽" {
    const physical = [_]usize{ 0, 1, 2, 3, 2, 3, 2, 3, 4, 5 };
    const passes = [_]usize{ 0, 0, 0, 0, 1, 1, 2, 2, 0, 0 };
    for (physical, passes, 0..) |layer, pass, i| {
        const v = visit(i, 2, 4, 3);
        try std.testing.expectEqual(layer, v.layer);
        try std.testing.expectEqual(pass, v.pass);
    }
}

test "截断验证块恢复被环形 KV 覆盖的行和四份卷积历史" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var states = [_]State{.{ .cache = .{ .cap = 2, .key = try a.dupe(u8, &.{ 10, 11 }), .value = try a.dupe(u8, &.{ 20, 21 }), .kind = .f32 }, .hist = undefined }};
    const s = &states[0];
    for (&s.hist, 0..) |*h, i| h.* = try a.dupe(f32, &.{@floatFromInt(i)});
    const undo = try a.alloc(Undo, 4);
    for (0..4) |i| {
        const pos = 2 + i;
        undo[i] = try Undo.save(a, s, pos);
        for (2..4) |h| @memcpy(undo[i].hist[h], s.hist[h]);
        s.cache.key[pos % 2] = @intCast(30 + i);
        s.cache.value[pos % 2] = @intCast(40 + i);
        for (s.hist) |h| h[0] += 1;
    }
    const batch = Verify{ .undo = undo, .ids = &.{}, .features = &.{} };
    try batch.truncate(&states, 2, 1, 4);
    try std.testing.expectEqualSlices(u8, &.{ 30, 11 }, s.cache.key);
    try std.testing.expectEqualSlices(u8, &.{ 40, 21 }, s.cache.value);
    for (s.hist, 0..) |h, i| try std.testing.expectEqual(@as(f32, @floatFromInt(i + 1)), h[0]);
}

const Experts = struct { up: Matrix, down: Matrix, ids: []const c_int, weights: []const f32, up_scale: ?[]const f32, down_scale: ?[]const f32, beta: f32, limit: f32 };
fn expertFfn(o: *backend.MatvecContext, a: A, e: Experts, x: []const f32, out: []f32) !void {
    const width = e.up.cols;
    const ff = e.down.cols;
    const tokens = x.len / width;
    const top = e.ids.len / tokens;
    if (top == 0 or top > backend.max_indexed_rows) return error.UnsupportedExpertBatch;
    const chunk = @min(tokens, backend.max_indexed_rows / top);
    const work = try o.workspace(a, chunk * (2 * width + top * (3 * ff + width)));
    defer o.releaseWorkspace(a, work);
    var start: usize = 0;
    while (start < tokens) {
        const n = @min(tokens - start, chunk);
        const count = n * top;
        const ids = e.ids[start * top ..][0..count];
        var up: [backend.max_indexed_rows]f32 = undefined;
        var down: [backend.max_indexed_rows]f32 = undefined;
        for (ids, 0..) |id, slot| {
            const j: usize = @intCast(id);
            up[slot] = if (e.up_scale) |v| v[j] else 1;
            down[slot] = e.weights[start * top + slot] * (if (e.down_scale) |v| v[j] else 1);
        }
        const input = work.span(0, n * width);
        const pair = work.span(input.len, count * 2 * ff);
        const act = work.span(input.len + pair.len, count * ff);
        const value = work.span(input.len + pair.len + act.len, count * width);
        const sum = work.span(input.len + pair.len + act.len + value.len, n * width);
        try o.put(input, x[start * width ..][0..input.len]);
        try o.mulMatVecId(e.up, ids, input, pair);
        try o.situRows(pair, act, up[0..count], e.beta, e.limit);
        try o.mulMatVecId(e.down, ids, act, value);
        try o.weightedSumRows(value, sum, down[0..count], top);
        try o.get(out[start * width ..][0..sum.len], sum);
        start += n;
    }
}

test "多行投影与专家缩放按 token 和专家独立索引" {
    const t = std.testing;
    const cols = 64;
    const ff = 32;
    const tokens = 3;
    var up: [2 * 2 * ff * cols]f32 = undefined;
    var down: [2 * cols * ff]f32 = undefined;
    for (&up, 0..) |*v, i| v.* = if (i % cols == (i / cols) % ff) @as(f32, @floatFromInt(1 + i / (2 * ff * cols))) else 0;
    for (&down, 0..) |*v, i| v.* = if (i % ff == (i / ff) % ff) @as(f32, @floatFromInt(1 + i / (cols * ff))) else 0;
    var x: [tokens * cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7 + 1)) / 8;
    const ids = [_]c_int{ 1, 0, 0, 1, 1, 0 };
    const weights = [_]f32{ 1, 2, 3, 1, 2, 4 };
    const us = [_]f32{ 0.5, 1 };
    const ds = [_]f32{ 2, 3 };
    for ([_]backend.Kind{ .cpu, .cuda }) |kind| {
        if (kind == .cuda and !@import("build_options").cuda_linked) continue;
        var ctx = try backend.MatvecContext.init(t.allocator, t.io, kind, 1, cols, 2 * ff);
        defer ctx.deinit();
        var gate = Matrix{ .bytes = std.mem.asBytes(&up), .cols = cols, .rows = 2 * ff, .planes = 2, .kind = .f32 };
        gate.device = try ctx.upload(gate.bytes);
        var out_matrix = Matrix{ .bytes = std.mem.asBytes(&down), .cols = ff, .rows = cols, .planes = 2, .kind = .f32 };
        out_matrix.device = try ctx.upload(out_matrix.bytes);
        var y: [tokens * cols]f32 = undefined;
        try gate.applyRows(&ctx, &y, &x, cols);
        for (y, 0..) |val, i| try t.expectApproxEqAbs(x[i / cols * cols + i % ff], val, 1e-6);
        try expertFfn(&ctx, t.allocator, .{ .up = gate, .down = out_matrix, .ids = &ids, .weights = &weights, .up_scale = &us, .down_scale = &ds, .beta = 4, .limit = 25 }, &x, &y);
        for (y, 0..) |val, i| {
            const r = i / cols;
            var expected: f32 = 0;
            for (0..2) |slot| {
                const j: usize = @intCast(ids[2 * r + slot]);
                const w: f32 = @floatFromInt(j + 1);
                const g = x[r * cols + i % ff] * w * us[j];
                expected += weights[2 * r + slot] * ds[j] * w * 4 * std.math.tanh(g / 4) / (1 + @exp(-g)) * 25 * std.math.tanh(g / 25);
            }
            try t.expectApproxEqAbs(expected, val, 2e-5);
        }
    }
}
