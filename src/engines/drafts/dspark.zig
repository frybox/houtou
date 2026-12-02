//! DSpark 的上下文来自目标模型的层访问特征，草稿层只持有自己投影的 KV。
const std = @import("std");
const gguf = @import("../../gguf.zig");
const backend = @import("../../backend.zig");
const ops = backend.host_ops;
const Matrix = backend.Matrix;
const A = std.mem.Allocator;
const Layer = struct {
    mix: []const f32,
    ctx_norm: []const f32,
    kctx: Matrix,
    vctx: Matrix,
    kcn: []const f32,
    norm: []const f32,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    qn: []const f32,
    kn: []const f32,
    out: Matrix,
    fnorm: []const f32,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    swa: bool,
};
const Loader = struct {
    g: *const gguf.File,
    a: A,
    o: *backend.MatvecContext,
    base: []const u8 = "",
    fn name(l: Loader, key: []const u8) ![]const u8 {
        return std.mem.concat(l.a, u8, &.{ l.base, key });
    }
    fn mat(l: Loader, key: []const u8, cols: usize, rows: usize, upload: bool) !Matrix {
        const t = l.g.findTensor(try l.name(key)) orelse return error.MissingDraftWeight;
        return Matrix.load(l.o, l.g, t, cols, rows, 1, upload);
    }
    fn vec(l: Loader, key: []const u8, n: usize) ![]const f32 {
        const k = try l.name(key);
        const t = l.g.findTensor(k) orelse return error.MissingDraftWeight;
        if (t.dims.len != 1 or t.dims[0] != n) return error.InvalidDraftShape;
        return l.o.loadVector(l.a, l.g, t);
    }
};
fn size(g: *const gguf.File, comptime key: []const u8) !usize {
    const n = g.getUint("dflash." ++ key) orelse return error.MissingDraftConfig;
    if (n == 0 or n > std.math.maxInt(i32)) return error.InvalidDraftConfig;
    return @intCast(n);
}
fn array(a: A, g: *const gguf.File, comptime key: []const u8) ![]usize {
    const v = g.findKey("dflash." ++ key) orelse return error.MissingDraftConfig;
    if (v.* != .array or v.array.count == 0 or v.array.count > 256) return error.InvalidDraftConfig;
    const out = try a.alloc(usize, @intCast(v.array.count));
    var r = gguf.arrayReader(g, v.array);
    for (out) |*n| n.* = @intCast(try gguf.arrayElemU64(&r, v.array.element_type));
    return out;
}
fn norm(x: []f32, w: []const f32, eps: f32) void {
    ops.q35_host_rms_norm(x.ptr, x.ptr, w.ptr, @intCast(x.len), eps);
}
fn add(dst: []f32, src: []const f32, weight: f32) void {
    ops.q35_host_axpy(dst.ptr, src.ptr, @intCast(dst.len), weight);
}
fn proj(a: A, o: *backend.MatvecContext, m: Matrix, x: []const f32) ![]f32 {
    const y = try a.alloc(f32, x.len / m.cols * m.rows);
    try m.applyRows(o, y, x, m.rows);
    return y;
}
fn part(x: []f32, i: usize, n: usize) []f32 {
    return x[i * n ..][0..n];
}
pub const Model = struct {
    map: std.Io.File.MemoryMap,
    io: std.Io,
    o: backend.MatvecContext,
    d: usize,
    hd: usize,
    h: usize,
    kv: usize,
    window: usize,
    block: usize,
    taps: []usize,
    vocab: usize,
    rank: usize,
    eps: f32,
    base: f32,
    layers: []Layer,
    masks: Matrix,
    tnorm: []const f32,
    onorm: []const f32,
    rmix: []const f32,
    rnorm: []const f32,
    w1: Matrix,
    w2: Matrix,
    w2bias: []const f32,
    joint: Matrix,
    jbias: []const f32,
    pub fn load(m: *Model, a: A, io: std.Io, path: []const u8, kind: backend.Kind, threads: usize, d: usize, vocab: usize, visits: usize) !void {
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        m.map = try f.createMemoryMap(io, .{ .len = @intCast((try f.stat(io)).size), .protection = .{ .read = true } });
        errdefer m.map.destroy(io);
        m.io = io;
        const g = try gguf.parse(a, m.map.memory);
        if (!std.mem.eql(u8, g.getString("general.architecture") orelse "", "dflash") or try size(&g, "embedding_length") != d) return error.IncompatibleDraft;
        inline for (.{ "sample_from_anchor", "has_markov_context", "has_confidence_head" }, .{ false, true, false }) |key, expected| {
            const v = g.findKey("dflash." ++ key) orelse return error.MissingDraftConfig;
            if (v.* != .boolean or v.boolean != expected) return error.UnsupportedDraftLayout;
        }
        m.taps = try array(a, &g, "target_layers");
        for (m.taps) |t| if (t > visits) return error.IncompatibleDraft;
        m.d = d;
        m.vocab = vocab;
        m.hd = try size(&g, "attention.key_length");
        m.h = try size(&g, "attention.head_count");
        m.kv = try size(&g, "attention.head_count_kv");
        m.window = try size(&g, "attention.sliding_window");
        m.block = try size(&g, "block_size");
        m.eps = @floatCast(g.getFloat("dflash.attention.layer_norm_rms_epsilon") orelse return error.MissingDraftConfig);
        m.base = @floatCast(g.getFloat("dflash.rope.freq_base") orelse return error.MissingDraftConfig);
        if (m.h % m.kv != 0 or m.hd % 2 != 0 or m.block < 2 or m.block > 64 or m.hd != try size(&g, "rope.dimension_count") or m.hd != try size(&g, "attention.value_length")) return error.UnsupportedDraftLayout;
        const wt = g.findTensor("markov_w1.weight") orelse return error.MissingDraftWeight;
        if (wt.dims.len != 2 or wt.dims[0] == 0 or wt.dims[1] != vocab) return error.IncompatibleDraft;
        m.rank = @intCast(wt.dims[0]);
        const ff = try size(&g, "feed_forward_length");
        const joint_width = 2 * (d + m.rank);
        const qdim = m.h * m.hd;
        const kdim = m.kv * m.hd;
        m.o = try backend.MatvecContext.init(a, io, kind, threads, @max(ff, joint_width, qdim), @max(ff, vocab, qdim, 3 * m.rank));
        errdefer m.o.deinit();
        var l = Loader{ .a = a, .g = &g, .o = &m.o };
        m.masks = try l.mat("mask_embd.weight", d, m.block - 1, kind == .cuda);
        m.tnorm = try l.vec("token_embd_norm.weight", d);
        m.onorm = try l.vec("output_norm.weight", d);
        m.rmix = try l.vec("markov_ctx_mix.weight", m.taps.len);
        m.rnorm = try l.vec("markov_ctx_norm.weight", d);
        m.w1 = try l.mat("markov_w1.weight", m.rank, vocab, kind == .cuda);
        if (!m.masks.canReadRow() or !m.w1.canReadRow()) return error.UnsupportedDraftLayout;
        m.w2 = try l.mat("markov_w2.weight", m.rank, vocab, true);
        m.w2bias = try l.vec("markov_w2.bias", vocab);
        m.joint = try l.mat("joint_proj.weight", joint_width, 3 * m.rank, true);
        m.jbias = try l.vec("joint_proj.bias", 3 * m.rank);
        const sw = try array(a, &g, "attention.sliding_window_pattern");
        m.layers = try a.alloc(Layer, try size(&g, "block_count"));
        if (sw.len != m.layers.len) return error.InvalidDraftConfig;
        for (m.layers, 0..) |*layer, i| {
            l.base = try std.fmt.allocPrint(a, "blk.{d}.", .{i});
            layer.* = .{
                .mix = try l.vec("ctx_mix.weight", m.taps.len),
                .ctx_norm = try l.vec("ctx_norm.weight", d),
                .kctx = try l.mat("attn_k_ctx.weight", d, kdim, true),
                .vctx = try l.mat("attn_v_ctx.weight", d, kdim, true),
                .kcn = try l.vec("attn_k_ctx_norm.weight", m.hd),
                .norm = try l.vec("attn_norm.weight", d),
                .q = try l.mat("attn_q.weight", d, qdim, true),
                .k = try l.mat("attn_k.weight", d, kdim, true),
                .v = try l.mat("attn_v.weight", d, kdim, true),
                .qn = try l.vec("attn_q_norm.weight", m.hd),
                .kn = try l.vec("attn_k_norm.weight", m.hd),
                .out = try l.mat("attn_output.weight", qdim, d, true),
                .fnorm = try l.vec("ffn_norm.weight", d),
                .gate = try l.mat("ffn_gate.weight", d, ff, true),
                .up = try l.mat("ffn_up.weight", d, ff, true),
                .down = try l.mat("ffn_down.weight", ff, d, true),
                .swa = sw[i] != 0,
            };
        }
    }
    pub fn deinit(m: *Model) void {
        m.o.deinit();
        m.map.destroy(m.io);
    }
    fn rotate(m: *Model, x: []f32, w: []const f32, pos: usize) void {
        for (0..x.len / m.hd) |i| norm(part(x, i, m.hd), w, m.eps);
        ops.q35_host_rope_neox(x.ptr, @intCast(x.len / m.hd), @intCast(m.hd), @intCast(pos), m.base);
    }
};
const KV = struct { k: []f32, v: []f32 };
pub const Session = struct {
    model: *Model,
    cache: []KV,
    features: []f32,
    context: []f32,
    len: usize = 0,
    pub fn init(a: A, m: *Model, capacity: usize) !Session {
        const cache = try a.alloc(KV, m.layers.len);
        for (cache) |*c| c.* = .{ .k = try a.alloc(f32, capacity * m.kv * m.hd), .v = try a.alloc(f32, capacity * m.kv * m.hd) };
        return .{ .model = m, .cache = cache, .features = try a.alloc(f32, m.d * m.taps.len), .context = try a.alloc(f32, m.d) };
    }
    fn mix(s: *Session, dst: []f32, weights: []const f32, n: []const f32) void {
        @memset(dst, 0);
        for (weights, 0..) |w, i| add(dst, part(s.features, i, dst.len), w);
        norm(dst, n, s.model.eps);
    }
    pub fn ingest(s: *Session, a: A, pos: usize) !void {
        std.debug.assert(pos == s.len);
        const m = s.model;
        const x = try a.alloc(f32, m.d);
        const width = m.kv * m.hd;
        for (m.layers, s.cache) |l, c| {
            s.mix(x, l.mix, l.ctx_norm);
            const k = part(c.k, pos, width);
            try l.kctx.apply(&m.o, k, x, 0);
            m.rotate(k, l.kcn, pos);
            try l.vctx.apply(&m.o, part(c.v, pos, width), x, 0);
        }
        s.mix(s.context, m.rmix, m.rnorm);
        s.len += 1;
    }
    pub fn propose(s: *Session, a: A, anchor: u32, embed: Matrix, head: Matrix, output: []u32) !void {
        const m = s.model;
        const rows = output.len + 1;
        std.debug.assert(rows <= m.block);
        const x = try a.alloc(f32, rows * m.d);
        embed.row(part(x, 0, m.d), anchor);
        norm(part(x, 0, m.d), m.tnorm, m.eps);
        for (1..rows) |r| m.masks.row(part(x, r, m.d), r - 1);
        const qd = m.h * m.hd;
        const kd = m.kv * m.hd;
        const scores = try a.alloc(f32, s.len + rows);
        for (m.layers, s.cache) |l, c| {
            const input = try a.dupe(f32, x);
            for (0..rows) |r| norm(part(input, r, m.d), l.norm, m.eps);
            const q = try proj(a, &m.o, l.q, input);
            const k = try proj(a, &m.o, l.k, input);
            const v = try proj(a, &m.o, l.v, input);
            const att = try a.alloc(f32, q.len);
            for (0..rows) |r| {
                m.rotate(part(q, r, qd), l.qn, s.len + r);
                m.rotate(part(k, r, kd), l.kn, s.len + r);
            }
            // dflash.cpp 的块掩码对每一行使用锚点的滑窗，并包含所有临时掩码行。
            const start = if (l.swa) s.len -| (m.window - 1) else 0;
            for (0..rows) |r| ops.q35_host_block_attention(part(att, r, qd).ptr, part(q, r, qd).ptr, c.k[start * kd ..].ptr, c.v[start * kd ..].ptr, @intCast(s.len - start), k.ptr, v.ptr, @intCast(rows), @intCast(m.h), @intCast(m.kv), @intCast(m.hd), scores.ptr);
            add(x, try proj(a, &m.o, l.out, att), 1);
            @memcpy(input, x);
            for (0..rows) |r| norm(part(input, r, m.d), l.fnorm, m.eps);
            const gate = try proj(a, &m.o, l.gate, input);
            const up = try proj(a, &m.o, l.up, input);
            ops.q35_host_swiglu(gate.ptr, up.ptr, @intCast(up.len));
            add(x, try proj(a, &m.o, l.down, gate), 1);
        }
        const joint = try a.alloc(f32, m.joint.cols);
        const state = joint[0..m.rank];
        @memset(state, 0);
        @memcpy(joint[2 * m.rank + m.d ..], s.context);
        var prev = anchor;
        const base_logits = try a.alloc(f32, output.len * m.vocab);
        for (1..rows) |r| norm(part(x, r, m.d), m.onorm, m.eps);
        try head.applyRows(&m.o, base_logits, x[m.d..], m.vocab);
        const bias = try a.alloc(f32, m.vocab);
        for (output, 1..) |*tok, r| {
            const hidden = part(x, r, m.d);
            const logits = part(base_logits, r - 1, m.vocab);
            m.w1.row(joint[m.rank .. 2 * m.rank], prev);
            @memcpy(joint[2 * m.rank ..][0..m.d], hidden);
            const gates = try proj(a, &m.o, m.joint, joint);
            ops.q35_host_gated_state(state.ptr, gates.ptr, m.jbias.ptr, @intCast(m.rank));
            try m.w2.apply(&m.o, bias, gates[2 * m.rank ..], 0);
            add(logits, bias, 1);
            add(logits, m.w2bias, 1);
            tok.* = @intCast(std.mem.indexOfMax(f32, logits));
            prev = tok.*;
        }
    }
};

const Graph = backend.row_graph.Graph;
const Vec = backend.row_graph.Vec;
pub const DeviceSession = struct {
    model: *Model,
    capacity: usize,
    cache: []KV,
    features: Vec,
    context: Vec,
    pub fn init(a: A, g: *Graph, m: *Model, capacity: usize) !DeviceSession {
        const cache = try a.alloc(KV, m.layers.len);
        for (cache) |*c| {
            c.* = .{ .k = try g.alloc(capacity * m.kv * m.hd), .v = try g.alloc(capacity * m.kv * m.hd) };
        }
        return .{ .model = m, .capacity = capacity, .cache = cache, .features = try g.alloc(m.d * m.taps.len), .context = try g.alloc(m.d) };
    }
    pub fn tapRows(s: *DeviceSession, g: *Graph, features: Vec, visit: usize, x: Vec, tokens: usize) !void {
        const d = s.model.d;
        for (s.model.taps, 0..) |id, i| if (id == visit) try g.copyRows(features[i * d ..], s.features.len, x, d, d, tokens);
    }
    pub fn ingestRows(s: *DeviceSession, g: *Graph, features: Vec, controls: Vec, tokens: usize) !void {
        const m = s.model;
        const mark = g.cursor;
        const base = g.ctl;
        defer g.ctl = base;
        const x = g.tmp(tokens * m.d);
        const layer_mark = g.cursor;
        for (m.layers, s.cache) |l, c| {
            try g.mixWeights(x, features, l.mix, tokens);
            try g.norm(x, x, l.ctx_norm, m.d, m.eps);
            const k = try g.proj(l.kctx, x, l.kctx.rows);
            const v = try g.proj(l.vctx, x, l.vctx.rows);
            for (0..tokens) |t| {
                g.ctl = controls[t * base.len ..][0..base.len];
                const key = part(k, t, l.kctx.rows);
                try g.rope(key, l.kcn, m.hd, 0, m.base, m.eps);
                try g.scatter(key, c.k);
                try g.scatter(part(v, t, l.vctx.rows), c.v);
            }
            g.cursor = layer_mark;
        }
        // 草稿预测只使用本批最后一个已提交 token 的上下文向量。
        try g.mixWeights(s.context, features[(tokens - 1) * s.features.len ..], m.rmix, 1);
        try g.norm(s.context, s.context, m.rnorm, m.d, m.eps);
        g.cursor = mark;
    }
    fn projectBatch(g: *Graph, m: Matrix, x: Vec, out: Vec) !void {
        const mark = g.cursor;
        for (0..x.len / m.cols) |i| {
            try g.copy(part(out, i, m.rows), try g.proj(m, part(x, i, m.cols), m.rows));
            g.cursor = mark;
        }
    }
    pub fn propose(s: *DeviceSession, g: *Graph, embed: Matrix, head: Matrix, chain: Vec) !void {
        const m = s.model;
        const rows = chain.len + 1;
        const x = g.tmp(rows * m.d);
        const ctl = g.tmp(g.ctl.len);
        const token = ctl[5..6];
        try g.copy(token, g.field("token_out"));
        try g.norm(part(x, 0, m.d), try g.gather(embed, ctl), m.tnorm, m.d, m.eps);
        try g.zero(token);
        for (1..rows) |i| {
            try g.copy(part(x, i, m.d), try g.gather(m.masks, ctl));
            try backend.row_graph.advance(g, token);
        }
        for (m.layers, s.cache) |l, c| {
            const mark = g.cursor;
            const input = g.tmp(x.len);
            try g.norm(input, x, l.norm, m.d, m.eps);
            const q = g.tmp(rows * l.q.rows);
            const k = g.tmp(rows * l.k.rows);
            const v = g.tmp(rows * l.v.rows);
            try projectBatch(g, l.q, input, q);
            try projectBatch(g, l.k, input, k);
            try projectBatch(g, l.v, input, v);
            for (0..rows) |i| {
                try g.rope(part(q, i, l.q.rows), l.qn, m.hd, i, m.base, m.eps);
                try g.rope(part(k, i, l.k.rows), l.kn, m.hd, i, m.base, m.eps);
            }
            const att = try g.blockAttention(q, k, v, c.k, c.v, s.capacity, if (l.swa) m.window else s.capacity + 1, m.h, m.kv, m.hd);
            try projectBatch(g, l.out, att, input);
            try g.add(x, input);
            try g.norm(input, x, l.fnorm, m.d, m.eps);
            const gate = g.tmp(rows * l.gate.rows);
            const up = g.tmp(gate.len);
            try projectBatch(g, l.gate, input, gate);
            try projectBatch(g, l.up, input, up);
            try g.swiglu(gate, up);
            try projectBatch(g, l.down, gate, input);
            try g.add(x, input);
            g.cursor = mark;
        }
        const joint = g.tmp(m.joint.cols);
        const state = joint[0..m.rank];
        try g.zero(state);
        try g.copy(joint[2 * m.rank + m.d ..], s.context);
        try g.copy(token, g.field("token_out"));
        for (0..chain.len) |i| {
            const mark = g.cursor;
            const hidden = part(x, i + 1, m.d);
            try g.norm(hidden, hidden, m.onorm, m.d, m.eps);
            const logits = try g.proj(head, hidden, m.vocab);
            try g.copy(joint[m.rank..][0..m.rank], try g.gather(m.w1, ctl));
            try g.copy(joint[2 * m.rank ..][0..m.d], hidden);
            const gates = try g.proj(m.joint, joint, m.joint.rows);
            try g.gatedState(state, gates, m.jbias);
            try g.add(logits, try g.proj(m.w2, gates[2 * m.rank ..], m.vocab));
            try g.addWeight(logits, m.w2bias);
            try g.argmax(logits, token);
            try g.copy(chain[i..][0..1], token);
            g.cursor = mark;
        }
    }
};
