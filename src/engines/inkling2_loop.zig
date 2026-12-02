//! Inkling 2 循环文本解码器。层访问和消息库顺序对应 inkling2-loop.cpp 的 build_arch_graph。
const std = @import("std");
const gguf = @import("../gguf.zig");
const backend = @import("../backend.zig");
const ops = backend.host_ops;
const shared = @import("qwen35.zig");
const Matrix = backend.matrix.Matrix;
const A = std.mem.Allocator;
const Bytes = []const u8;
const prefix = "inkling2_loop.";
fn integer(g: *const gguf.File, comptime name: Bytes) !usize {
    const v = g.getUint(prefix ++ name) orelse return error.MissingConfig;
    if (v == 0 or v > std.math.maxInt(i32)) return error.InvalidConfig;
    return @intCast(v);
}
fn real(g: *const gguf.File, comptime name: Bytes, fallback: ?f32) !f32 {
    const v: f32 = if (g.getFloat(prefix ++ name)) |x| @floatCast(x) else fallback orelse return error.MissingConfig;
    if (!std.math.isFinite(v)) return error.InvalidConfig;
    return v;
}
fn at(g: *const gguf.File, comptime name: Bytes, index: usize, n: usize) !usize {
    if (g.getUint(prefix ++ name)) |v| return @intCast(v);
    const v = g.findKey(prefix ++ name) orelse return error.MissingConfig;
    if (v.* != .array or v.array.count != n) return error.InvalidConfig;
    var r = gguf.arrayReader(g, v.array);
    for (0..index) |_| _ = try gguf.arrayElemU64(&r, v.array.element_type);
    return @intCast(try gguf.arrayElemU64(&r, v.array.element_type));
}
const Loader = struct {
    g: *const gguf.File,
    o: *backend.matrix.Context,
    a: A,
    base: Bytes,
    fn name(l: Loader, buf: []u8, key: Bytes, suffix: Bytes) !Bytes {
        return std.fmt.bufPrint(buf, "{s}{s}.{s}", .{ l.base, key, suffix });
    }
    fn matrix(l: Loader, key: Bytes, n: usize, m: usize, planes: usize) !Matrix {
        var buf: [128]u8 = undefined;
        return Matrix.load(l.o, l.g, l.g.findTensor(try l.name(&buf, key, "weight")) orelse return error.MissingMatrix, n, m, planes, true);
    }
    fn vector(l: Loader, key: Bytes, suffix: Bytes, n: usize) ![]const f32 {
        var buf: [128]u8 = undefined;
        const name_ = try l.name(&buf, key, suffix);
        const t = l.g.findTensor(name_) orelse return error.MissingVector;
        if (t.nElems() != n) return error.InvalidVectorShape;
        return @import("../backends/cpu/backend.zig").loadTensorF32(l.a, l.g, name_);
    }
    fn optional(l: Loader, key: Bytes, suffix: Bytes, n: usize) !?[]const f32 {
        var buf: [128]u8 = undefined;
        if (l.g.findTensor(try l.name(&buf, key, suffix)) == null) return null;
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
const State = struct { cap: usize, key: []u8, value: []u8, hist: [4][]f32 };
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
    ops.q35_host_rms_norm(dst.ptr, src.ptr, if (w) |v| v.ptr else null, ci(dst.len), eps);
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
    for (0..queries.len / d) |j| ops.q35_host_softmax_mix(out.ptr + j * d, states.ptr, ci(states.len), queries.ptr + j * d, ci(d), scores.ptr);
    return out;
}
fn control(a: A, o: *backend.matrix.Context, c: Controller, cur: []f32, msg: []const f32) !void {
    const d = cur.len;
    const pair = try a.alloc(f32, 2 * d);
    norm(pair[0..d], cur, null, 1e-6);
    norm(pair[d..], msg, null, 1e-6);
    const code = try project(a, o, c.down, pair);
    const gain = try project(a, o, c.gain, code);
    const forget = try project(a, o, c.forget, code);
    ops.q35_host_tanh_gated_update(cur.ptr, msg.ptr, gain.ptr, forget.ptr, ci(d));
}
fn project(a: A, o: *backend.matrix.Context, m: Matrix, x: []const f32) ![]f32 {
    const y = try a.alloc(f32, m.rows);
    try m.apply(o, y, x, 0);
    return y;
}
fn factors(v: ?[]const f32, i: usize) f32 {
    return if (v) |s| s[i] else 1;
}
pub const Engine = struct {
    pub const max_seq = shared.Engine.max_seq;
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    map: std.Io.File.MemoryMap,
    g: gguf.File,
    o: backend.matrix.Context,
    kv_type: backend.KvType,
    sampler: shared.Sampler = undefined,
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
    pub fn load(e: *Engine, parent: A, path: Bytes, io: std.Io, threads: usize, kind: backend.Kind, kv_type: backend.KvType) !void {
        e.arena = .init(parent);
        errdefer e.arena.deinit();
        const a = e.arena.allocator();
        e.io = io;
        e.kv_type = kv_type;
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        e.map = try file.createMemoryMap(io, .{ .len = @intCast((try file.stat(io)).size), .protection = .{ .read = true } });
        errdefer e.map.destroy(io);
        e.g = try gguf.parse(a, e.map.memory);
        const g = &e.g;
        if (!std.mem.eql(u8, g.getString("general.architecture") orelse "", "inkling2_loop")) return error.UnsupportedArchitecture;
        const d = try integer(g, "embedding_length");
        e.d = d;
        e.hd = try integer(g, "attention.key_length");
        e.rd = try integer(g, "attention.relative_length");
        e.extent = try integer(g, "attention.relative_extent");
        e.window = try integer(g, "attention.sliding_window");
        e.taps = try integer(g, "shortconv.l_cache");
        e.block = try integer(g, "attn_res.block_size");
        e.start = try integer(g, "loop.start");
        e.end = try integer(g, "loop.end");
        e.passes = try integer(g, "loop.count");
        e.experts = try integer(g, "expert_count");
        e.vocab = try integer(g, "vocab_size_unpadded");
        e.eos = @intCast(g.getUint("tokenizer.ggml.eos_token_id") orelse return error.MissingConfig);
        e.limit = @min(max_seq, try integer(g, "context_length"));
        e.eps = try real(g, "attention.layer_norm_rms_epsilon", null);
        e.qclip = try real(g, "attention.qk_clip", null);
        e.rclip = try real(g, "attention.relative_clip", null);
        e.floor = try integer(g, "attention.log_scale_floor");
        e.alpha = try real(g, "attention.log_scale_alpha", null);
        e.scale = try real(g, "expert_weights_scale", 1);
        e.beta = try real(g, "activation.situ_beta", null);
        e.lb = try real(g, "activation.situ_linear_beta", null);
        e.cap = try real(g, "final_logit_softcapping", 0);
        const depth = try integer(g, "block_count");
        const rank = try integer(g, "loop.gate_rank");
        const padded = try integer(g, "vocab_size");
        if (e.start >= e.end or e.end > depth or e.start % e.block != 0 or e.end % e.block != 0 or e.taps < 2 or e.taps > 64 or e.vocab > padded or e.eos >= e.vocab or e.hd != try integer(g, "attention.value_length") or e.eps <= 0 or e.qclip <= 0 or e.rclip <= 0 or e.beta <= 0 or e.lb <= 0) return error.InvalidConfig;
        const tokens = g.findKey("tokenizer.ggml.tokens") orelse return error.MissingConfig;
        if (tokens.* != .array or tokens.array.count != e.vocab) return error.InvalidVocabulary;
        var maxwidth = @max(d * 2, rank);
        for (0..depth) |i| maxwidth = @max(maxwidth, (try at(g, "attention.head_count", i, depth)) * @max(e.rd, e.hd), (try at(g, "expert_feed_forward_length", i, depth)) * 2);
        e.o = try backend.matrix.Context.init(a, io, kind, threads, maxwidth, @max(maxwidth, padded, e.experts));
        errdefer e.o.deinit();
        var l = Loader{ .g = g, .o = &e.o, .a = a, .base = "" };
        e.embed = try Matrix.load(&e.o, g, g.findTensor("token_embd.weight") orelse return error.MissingMatrix, d, padded, 1, false);
        if (e.embed.kind != .f32 and @import("../backends/cpu/backend.zig").dequantRowFnFor(e.embed.kind) == null) return error.UnsupportedEmbedding;
        e.head = try l.matrix("output", d, padded, 1);
        e.enorm = try l.vector("token_embd_norm", "weight", d);
        e.onorm = try l.vector("output_norm", "weight", d);
        e.query = try l.vector("output_res_query", "weight", d);
        e.layers = try a.alloc(Layer, depth);
        for (e.layers, 0..) |*w, i| {
            var buf: [32]u8 = undefined;
            l.base = try std.fmt.bufPrint(&buf, "blk.{d}.", .{i});
            const h = try at(g, "attention.head_count", i, depth);
            const kh = try at(g, "attention.head_count_kv", i, depth);
            const ff = try at(g, "expert_feed_forward_length", i, depth);
            const top = try at(g, "expert_used_count", i, depth);
            const swa = (try at(g, "attention.sliding_window_pattern", i, depth)) != 0;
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
    pub fn deinit(e: *Engine) void {
        e.o.deinit();
        e.map.destroy(e.io);
        e.arena.deinit();
    }
    fn initState(e: *Engine, a: A, length: usize) ![]State {
        const result = try a.alloc(State, e.layers.len + (e.passes - 1) * (e.end - e.start));
        for (result, 0..) |*s, i| {
            const v = visit(i, e.start, e.end, e.passes);
            const l = e.layers[v.layer];
            const k = l.kv * e.hd;
            const cap = if (l.swa) @min(length, e.window) else length;
            const bytes = cap * backend.kvRowBytes(k, e.kv_type);
            s.* = .{ .cap = cap, .key = try a.alloc(u8, bytes), .value = try a.alloc(u8, bytes), .hist = undefined };
            for (&s.hist, [_]usize{ k, k, e.d, e.d }) |*hist, n| {
                hist.* = try a.alloc(f32, n * (e.taps - 1));
                @memset(hist.*, 0);
            }
        }
        return result;
    }
    fn convolve(e: *Engine, l: *const Layer, s: *State, i: usize, x: []f32, dynamic: ?[]const f32) void {
        ops.q35_host_residual_short_conv(x.ptr, s.hist[i].ptr, l.conv[i].ptr, if (dynamic) |v| v.ptr else null, ci(x.len), ci(e.taps), ci(if (dynamic != null) l.kv else 1));
    }
    fn layer(e: *Engine, a: A, token_arena: A, l: *const Layer, s: *State, ip: usize, pos: usize, cur: []f32, blocks: *std.ArrayList([]const f32), msg: ?[]f32) ![]f32 {
        const d = e.d;
        const o = &e.o;
        const mixed = if (l.aq) |aq| try mix(a, blocks.items, cur, aq) else cur;
        var inputs: [3][]f32 = undefined;
        for (&inputs, 0..) |*v, i| {
            v.* = try a.dupe(f32, if (l.swa) mixed else mixed[i * d ..][0..d]);
            if (msg) |m| try control(a, o, l.loop.?.ctrl[i], v.*, m[i * d ..][0..d]);
            norm(v.*, v.*, l.norm[i], e.eps);
        }
        const q = try project(a, o, l.q, inputs[0]);
        const k = try project(a, o, l.k, inputs[1]);
        const val = try project(a, o, l.v, inputs[2]);
        const r = try project(a, o, l.r, inputs[0]);
        e.convolve(l, s, 0, k, if (l.dynamic) |w| try project(a, o, w[0], inputs[1]) else null);
        e.convolve(l, s, 1, val, if (l.dynamic) |w| try project(a, o, w[1], inputs[2]) else null);
        const tau = if (l.swa) 1 else 1 + e.alpha * @log(@max(1, @as(f32, @floatFromInt(pos + 1)) / @as(f32, @floatFromInt(e.floor))));
        ops.q35_host_clip_head_norm(q.ptr, l.clipq.ptr, ci(e.hd), ci(l.heads), e.qclip, tau);
        ops.q35_host_clip_head_norm(k.ptr, null, ci(e.hd), ci(l.kv), e.qclip, 1);
        ops.q35_host_clip_head_norm(r.ptr, l.clipr.ptr, ci(e.rd), ci(l.heads), e.rclip, tau);
        for (0..l.kv) |h| {
            const v = val[h * e.hd ..][0..e.hd];
            norm(v, v, null, e.eps);
        }
        const rb = backend.kvRowBytes(k.len, e.kv_type);
        const slot = pos % s.cap;
        const used = @min(pos + 1, s.cap);
        ops.storeKV(e.kv_type, s.key[slot * rb ..][0..rb], k);
        ops.storeKV(e.kv_type, s.value[slot * rb ..][0..rb], val);
        const keys = try a.alloc(f32, used * k.len);
        const values = try a.alloc(f32, used * k.len);
        ops.unpackKV(e.kv_type, s.key[0 .. used * rb], keys);
        ops.unpackKV(e.kv_type, s.value[0 .. used * rb], values);
        const sink = try project(a, o, l.sink, inputs[0]);
        const gate = try project(a, o, l.gate, inputs[0]);
        const scores = try a.alloc(f32, used);
        const attn = try a.alloc(f32, q.len);
        ops.q35_host_gated_relative_attention(attn.ptr, q.ptr, keys.ptr, values.ptr, r.ptr, l.rel_bias.ptr, sink.ptr, gate.ptr, ci(pos), ci(s.cap), ci(l.heads), ci(l.kv), ci(e.hd), ci(e.rd), ci(if (l.swa) e.window else e.extent), scores.ptr);
        const residual = try project(a, o, l.out, attn);
        e.convolve(l, s, 2, residual, null);
        if (ip % e.block == 0) {
            const saved = try token_arena.alloc(f32, d);
            norm(saved, cur, null, 1e-6);
            try blocks.append(token_arena, saved);
        } else ops.q35_host_axpy(residual.ptr, cur.ptr, ci(d), 1);
        const f = try mix(a, blocks.items, residual, l.fq);
        if (msg) |m| try control(a, o, l.loop.?.ctrl[3], f, m[3 * d ..]);
        norm(f, f, l.fnorm, e.eps);
        const logits = try project(a, o, l.router, f);
        const ids = try a.alloc(c_int, l.top);
        const weights = try a.alloc(f32, l.top);
        ops.q35_host_sigmoid_topk(logits.ptr, if (l.bias) |b| b.ptr else null, ci(e.experts), ci(l.top), ids.ptr, weights.ptr, e.scale);
        const pair = try a.alloc(f32, 2 * l.ff);
        const down = try a.alloc(f32, d);
        const out = try token_arena.alloc(f32, d);
        @memset(out, 0);
        for (ids, weights) |id, weight| {
            const j: usize = @intCast(id);
            try l.up.apply(o, pair, f, j);
            ops.q35_host_situ(pair.ptr, ci(l.ff), factors(l.us, j), e.beta, e.lb);
            try l.down.apply(o, down, pair[0..l.ff], j);
            ops.q35_host_axpy(out.ptr, down.ptr, ci(d), weight * factors(l.ds, j));
        }
        e.convolve(l, s, 3, out, null);
        ops.q35_host_axpy(out.ptr, residual.ptr, ci(d), 1);
        return out;
    }
    fn forwardToken(e: *Engine, state: []State, token: u32, pos: usize, logits: ?[]f32) !void {
        if (token >= e.vocab) return error.UnknownToken;
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var work = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer work.deinit();
        var cur = try a.alloc(f32, e.d);
        e.embed.row(cur, token);
        norm(cur, cur, e.enorm, e.eps);
        var blocks: std.ArrayList([]const f32) = .empty;
        var prelude: []f32 = undefined;
        var prefix_count: usize = 0;
        var bank: []const []const f32 = &.{};
        var bank_out: []const f32 = undefined;
        for (state, 0..) |*s, i| {
            const v = visit(i, e.start, e.end, e.passes);
            const l = &e.layers[v.layer];
            if (v.layer == e.start) {
                if (v.pass == 0) {
                    prelude = cur;
                    prefix_count = blocks.items.len;
                } else {
                    // 核心第一块的输入就是 prelude，上一遍消息库只保留后续块及最终输出。
                    bank = try a.dupe([]const f32, blocks.items[prefix_count + 1 ..]);
                    bank_out = cur;
                    blocks.shrinkRetainingCapacity(prefix_count);
                    cur = prelude;
                }
            }
            _ = work.reset(.retain_capacity);
            const temp = work.allocator();
            const msg = if (v.pass > 0) try mix(temp, bank, bank_out, l.loop.?.query) else null;
            cur = try e.layer(temp, a, l, s, v.layer, pos, cur, &blocks, msg);
        }
        if (logits) |output| {
            const mixed = try mix(a, blocks.items, cur, e.query);
            norm(mixed, mixed, e.onorm, e.eps);
            try e.head.apply(&e.o, output, mixed, 0);
            ops.q35_host_softcap(output.ptr, ci(output.len), e.cap);
        }
    }
    pub fn generate(e: *Engine, a: A, prompt: []const u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque) !shared.Engine.GenResult {
        return e.generateRows(a, prompt, &.{}, 0, n, progress, ctx, null);
    }
    pub fn generateRows(e: *Engine, a: A, prompt: []const u32, rows: []const shared.Engine.InputRow, next: u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !shared.Engine.GenResult {
        _ = next;
        if (rows.len != 0) return error.UnsupportedImageInput;
        if (prompt.len == 0 or prompt.len >= e.limit) return error.ContextLengthExceeded;
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const scratch = arena.allocator();
        const count = @min(n, e.limit - prompt.len);
        const state = try e.initState(scratch, prompt.len + count);
        const logits = try scratch.alloc(f32, e.vocab);
        const sample_scratch = try scratch.alloc(f32, e.vocab);
        const start = std.Io.Clock.Timestamp.now(e.io, .awake);
        for (prompt, 0..) |token, i| try e.forwardToken(state, token, i, if (i + 1 == prompt.len) logits else null);
        const middle = std.Io.Clock.Timestamp.now(e.io, .awake);
        var generated: std.ArrayList(u32) = .empty;
        var eos = false;
        for (0..count) |i| {
            const token = e.sampler.sample(logits, sample_scratch);
            if (token == e.eos) {
                eos = true;
                break;
            }
            try generated.append(a, token);
            if (progress) |cb| cb(ctx, token);
            if ((halt != null and halt.?.*) or i + 1 == count) break;
            try e.forwardToken(state, token, prompt.len + i, logits);
        }
        const end = std.Io.Clock.Timestamp.now(e.io, .awake);
        const ms = @as(f64, @floatFromInt(middle.durationTo(end).raw.nanoseconds)) / 1e6;
        return .{ .tokens = generated.items, .prefill_ms = @as(f64, @floatFromInt(start.durationTo(middle).raw.nanoseconds)) / 1e6, .decode_ms = ms, .ms_per_token = ms / @as(f64, @floatFromInt(@max(generated.items.len, 1))), .hit_eos = eos, .hit_context_limit = !eos and generated.items.len == e.limit - prompt.len };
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
