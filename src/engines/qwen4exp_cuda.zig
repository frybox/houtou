//! 设备侧批量前向。主机只提供词嵌入、哈希表命中行和采样控制。
const std = @import("std");
const model = @import("qwen4exp.zig");
const b = @import("../backend.zig");
const common = @import("common.zig");
const rg = b.row_graph;
const G = rg.Graph;
const V = rg.Vec;
const A = std.mem.Allocator;
const max_batch = 4096;

fn prefillBatch(prompt_len: usize) !usize {
    const limit = if (@import("../process_env.zig").get("WUKONG_QWEN4_BATCH_K")) |value|
        std.fmt.parseInt(usize, value, 10) catch return error.InvalidBatchSize
    else
        1024;
    if (limit == 0 or limit > max_batch) return error.InvalidBatchSize;
    return @min(prompt_len, limit);
}
const Phase = enum { prompt, last, decode, verify, draft, catch_up, restore };
const Cache = struct { raw: V = &.{}, pool: V = &.{}, k: V = &.{}, v: V = &.{}, hist: V = &.{}, state: V = &.{}, before_hist: V = &.{}, before_state: V = &.{} };

fn vec(g: *G, x: []const f32) !V {
    return g.upload(std.mem.sliceAsBytes(x));
}
fn uploadNorm(g: *G, h: model.HC) !model.HC {
    var w = h;
    w.norm = try vec(g, w.norm);
    return w;
}
fn uploadLayer(g: *G, src: model.Layer) !model.Layer {
    var w = src;
    w.pre = try uploadNorm(g, w.pre);
    w.post = try uploadNorm(g, w.post);
    w.shared_gate = try vec(g, w.shared_gate);
    switch (w.mixer) {
        .linear => |*l| {
            l.conv = try vec(g, l.conv);
            l.norm = try vec(g, l.norm);
            l.dt = try vec(g, l.dt);
            l.decay = try vec(g, l.decay);
        },
        .attn => |*at| {
            at.qn = try vec(g, at.qn);
            at.kn = try vec(g, at.kn);
            at.ikn = try vec(g, at.ikn);
            at.iqn = try vec(g, at.iqn);
        },
    }
    return w;
}
fn zero(g: *G, n: usize) !V {
    const v = try g.alloc(@max(n, 1));
    try g.clear(v);
    return v;
}
fn cache(g: *G, e: *model.Engine, w: model.Layer, cap: usize, verify: bool) !Cache {
    return switch (w.mixer) {
        .attn => |at| blk: {
            const n = (cap * b.kvRowBytes(e.hd * e.kv, e.kt) + 3) / 4;
            break :blk .{
                .k = try g.alloc(n),
                .v = try g.alloc(n),
                .raw = if (cap > e.budget) try g.alloc(cap * e.idim) else &.{},
                .pool = if (cap > e.budget) try g.alloc(cap / at.ratio * e.idim) else &.{},
            };
        },
        .linear => blk: {
            const n = e.nv * e.dim * e.dim;
            const hist = (e.taps - 1) * (2 * e.nk + e.nv) * e.dim;
            break :blk .{
                .state = try zero(g, n),
                .hist = try zero(g, hist),
                .before_state = if (verify) try g.alloc(n) else &.{},
                .before_hist = if (verify) try g.alloc(@max(hist, 1)) else &.{},
            };
        },
    };
}
fn segment(g: *G, x: V, stride: usize, off: usize, n: usize) !V {
    const rows = x.len / stride;
    if (rows == 1 or n == stride) return x[off..][0 .. rows * n];
    const out = g.tmp(rows * n);
    try g.copyRows(out, n, x[off..], stride, n, rows);
    return out;
}
fn pair(g: *G, p: model.Pair, x: V) ![2]V {
    if (p.b) |second| return g.projections(2, .{ p.a, second }, .{ x, x });
    const y = try g.proj(p.a, x, p.a.rows);
    return .{ try segment(g, y, p.a.rows, 0, p.split), if (p.a.rows > p.split) try segment(g, y, p.a.rows, p.split, p.a.rows - p.split) else &.{} };
}
const Session = struct {
    e: *model.Engine,
    layers: []model.Layer,
    caches: []Cache,
    final: model.HC,
    ple: ?model.Ple,
    nextn: @FieldType(model.Engine, "nextn"),
    draft_cache: Cache,
    embeddings: V,
    ple_rows: V,
    ple_hist: V,
    ple_before: V,
    hidden: V,
    previous: V,
    outputs: V,
    cap: usize,
    host_logits: []f32,
    sample_work: []f32,
    rows: usize = 1,
    phase: Phase = .prompt,
    slots: [][std.enums.values(Phase).len]rg.Slot,
    fn init(e: *model.Engine, a: A, g: *G, cap: usize, batch: usize) !Session {
        // 验证需要两行，即使提示词只有一行或显式指定单行预填充。
        const capacity = @max(batch, 2);
        const slots = try a.alloc([std.enums.values(Phase).len]rg.Slot, capacity);
        @memset(slots, @splat(.{}));
        const layers = try a.alloc(model.Layer, e.layers.len);
        const caches = try a.alloc(Cache, layers.len);
        for (e.layers, layers, caches) |src, *w, *c| {
            w.* = try uploadLayer(g, src);
            c.* = try cache(g, e, src, cap, e.nextn != null);
        }
        var nextn = e.nextn;
        var dc = Cache{};
        if (nextn) |*m| {
            m.layer = try uploadLayer(g, m.layer);
            dc = try cache(g, e, m.layer, cap, false);
            m.final = try uploadNorm(g, m.final);
            m.hnorm = try vec(g, m.hnorm);
            m.enorm = try vec(g, m.enorm);
        }
        var ple = e.ple;
        var ph: V = &.{};
        var backup: V = &.{};
        if (ple) |*p| {
            p.kn = try vec(g, p.kn);
            p.qn = try vec(g, p.qn);
            p.cn = try vec(g, p.cn);
            p.conv = try vec(g, p.conv);
            ph = try zero(g, (p.taps - 1) * p.mul.len * e.d * e.hc);
            if (nextn != null) backup = try g.alloc(ph.len);
        }
        const vocab = if (e.sampler.temperature > 0) e.head.rows else 0;
        return .{
            .e = e,
            .layers = layers,
            .caches = caches,
            .final = try uploadNorm(g, e.final),
            .ple = ple,
            .nextn = nextn,
            .draft_cache = dc,
            .slots = slots,
            .embeddings = try g.alloc(capacity * e.d),
            .ple_rows = try g.alloc(capacity * e.d),
            .ple_hist = ph,
            .ple_before = backup,
            .hidden = try g.alloc(capacity * e.d * e.hc),
            .previous = try zero(g, e.d * e.hc),
            .outputs = try g.alloc(@max(2, 2 * vocab)),
            .host_logits = try a.alloc(f32, vocab),
            .sample_work = try a.alloc(f32, vocab),
            .cap = cap,
        };
    }
    fn norm(s: *Session, g: *G, x: V, w: []const f32, d: usize) !V {
        const y = g.tmp(x.len);
        try g.streamNorm(y, x, w, d, s.e.eps);
        return y;
    }
    fn mix(s: *Session, g: *G, h: model.HC, res: V) ![2]V {
        const e = s.e;
        const xn = try s.norm(g, res, h.norm, e.d);
        const p = try pair(g, h.down, xn);
        try g.scaleInPlace(p[0], 1 / @as(f32, @floatFromInt(e.hc)));
        try g.silu(p[0]);
        return .{ try g.sigmoidMean(xn, try g.proj(h.up, p[0], h.up.rows), e.d, e.hc), p[1] };
    }
    fn inject(s: *Session, g: *G, res: V, x: V, gate: V) !void {
        try g.gatedAdd(res, x, gate, s.e.d, s.e.hc, 1 / @as(f32, @floatFromInt(s.e.hc)), 2);
    }
    fn conv(s: *Session, g: *G, x: V, hist: V, before: V, w: []const f32, width: usize, taps: usize, dil: usize) !V {
        if (s.phase == .verify) {
            _ = try g.dilatedConv(x[0..width], hist, w, width, taps, dil, 0);
            try g.copy(before, hist);
            _ = try g.dilatedConv(x[width..], hist, w, width, taps, dil, 1);
            return x;
        }
        return g.dilatedConv(x, hist, w, width, taps, dil, 0);
    }
    fn embedLayer(s: *Session, g: *G, p: model.Ple, res: V) !void {
        const e = s.e;
        const x = s.ple_rows[0 .. s.rows * e.d];
        const k, const v = try g.projections(2, .{ p.key, p.value }, .{ x, x });
        const gate = try g.signedDotGate(try s.norm(g, res, p.qn, e.d), try s.norm(g, k, p.kn, e.d), v, e.d, e.hc);
        const cn = try s.norm(g, gate, p.cn, e.d);
        const convolved = try s.conv(g, cn, s.ple_hist, s.ple_before, p.conv, e.d * e.hc, p.taps, p.mul.len);
        try g.add(gate, convolved);
        try g.add(res, gate);
    }
    fn linear(s: *Session, g: *G, l: model.Linear, c: Cache, x: V) !V {
        const e = s.e;
        const n = e.nk * e.dim;
        const v = e.nv * e.dim;
        const width = 2 * n + v;
        const qz = try pair(g, l.qkvz, x);
        const ba = try pair(g, l.ba, x);
        const convolved = try s.conv(g, qz[0], c.hist, c.before_hist, l.conv, width, e.taps, 1);
        const q = try segment(g, convolved, width, 0, n);
        const k = try segment(g, convolved, width, n, n);
        const value = try segment(g, convolved, width, 2 * n, v);
        try g.l2(q, e.dim, e.eps);
        try g.l2(k, e.dim, e.eps);
        const gamma = try g.decayRows(ba[1], ba[0], l.decay, l.dt);
        const y = try g.deltaRows(c.state, q, k, value, gamma, ba[0], if (s.phase == .verify) c.before_state else null, e.dim, e.nk, e.nv);
        try g.norm(y, y, l.norm, e.dim, e.eps);
        try g.mulSigmoid(y, qz[1]);
        return g.proj(l.out, y, l.out.rows);
    }
    fn attention(s: *Session, g: *G, w: model.Attn, c: Cache, x: V, kv_only: bool) !V {
        const e = s.e;
        const k, const v = try g.projections(2, .{ w.k, w.v }, .{ x, x });
        const rb = b.kvRowBytes(e.kv * e.hd, e.kt);
        const kind: c_int = switch (e.kt) {
            .f32 => -1,
            .f16 => 0,
            .q8_0 => 1,
            .q4_0 => 2,
        };
        try g.norm(k, k, w.kn, e.hd, e.eps);
        try g.ropePrefix(k, e.hd, e.rd, e.kv, e.theta);
        try g.store(k, c.k, rb, kind, s.cap, s.rows);
        try g.store(v, c.v, rb, kind, s.cap, s.rows);
        if (c.raw.len != 0) {
            const ik = try g.proj(w.ik, x, w.ik.rows);
            try g.store(ik, c.raw, e.idim * 4, -1, s.cap, s.rows);
            try g.poolKeys(c.raw, c.pool, w.ikn, w.ratio, e.rd, e.eps, e.theta, s.rows);
        }
        if (kv_only) return &.{};
        const qg = try g.proj(w.q, x, w.q.rows);
        const q = try segment(g, qg, 2 * e.hd, 0, e.hd);
        const gate = try segment(g, qg, 2 * e.hd, e.hd, e.hd);
        try g.norm(q, q, w.qn, e.hd, e.eps);
        try g.ropePrefix(q, e.hd, e.rd, e.heads, e.theta);
        const y = if (c.raw.len != 0) blk: {
            const iq = try g.proj(w.iq, x, w.iq.rows);
            try g.norm(iq, iq, w.iqn, e.idim, e.eps);
            try g.ropePrefix(iq, e.idim, e.rd, e.ih, e.theta);
            const ids = try g.selectPools(iq, c.pool, e.idim, e.ih, w.ratio, e.budget / w.ratio);
            break :blk try g.indexedAttention(q, gate, c.k, c.v, ids, e.heads, e.kv, e.hd, w.ratio, e.budget, kind);
        } else if (e.hd % 32 != 0) try g.indexedAttention(q, gate, c.k, c.v, &.{}, e.heads, e.kv, e.hd, 1, s.cap, kind) else try g.causalAttention(q, gate, c.k, c.v, e.heads, e.kv, e.hd, kind);
        return g.proj(w.out, y, w.out.rows);
    }
    fn ffn(s: *Session, g: *G, w: model.Layer, x: V) !V {
        const e = s.e;
        const logits = try g.proj(w.router, x, w.router.rows);
        const ids = g.tmp(s.rows * e.top);
        const weights = g.tmp(ids.len);
        try g.topkSoftmax(logits, ids, weights, e.top, e.expert_scale);
        const value = blk: {
            if (w.experts.b) |up| if (try g.indexedSwiGLU(w.experts.a, up, w.down, x, ids, e.top)) |out| break :blk out;
            const both = try g.indexed(w.experts.a, x, ids, e.top);
            const gate, const up = if (w.experts.b) |u| .{ both, try g.indexed(u, x, ids, e.top) } else .{ try segment(g, both, 2 * w.experts.split, 0, w.experts.split), try segment(g, both, 2 * w.experts.split, w.experts.split, w.experts.split) };
            try g.swiglu(gate, up);
            break :blk try g.indexed(w.down, gate, ids, 1);
        };
        const mixed = g.tmp(x.len);
        try g.weighted(mixed, value, weights, s.rows);
        const sg, const su = try g.projections(2, .{ w.sg, w.su }, .{ x, x });
        try g.swiglu(sg, su);
        const shared = try g.proj(w.sd, sg, w.sd.rows);
        const m = b.Matrix{ .cols = e.d, .rows = 1, .planes = 1, .bytes = &.{}, .kind = .f32, .device = @ptrCast(@constCast(w.shared_gate.ptr)) };
        try g.gatedAdd(mixed, shared, try g.proj(m, x, 1), e.d, 1, 1, 1);
        return mixed;
    }
    fn layer(s: *Session, g: *G, w: model.Layer, c: Cache, res: V, kv_only: bool) !void {
        const mark = g.cursor;
        const pre = try s.mix(g, w.pre, res);
        const y = switch (w.mixer) {
            .linear => |l| try s.linear(g, l, c, pre[0]),
            .attn => |at| try s.attention(g, at, c, pre[0], kv_only),
        };
        if (kv_only) return;
        try s.inject(g, res, y, pre[1]);
        g.cursor = mark;
        const post = try s.mix(g, w.post, res);
        try s.inject(g, res, try s.ffn(g, w, post[0]), post[1]);
    }
    fn build(s: *Session, g: *G) !void {
        const e = s.e;
        const d = e.d;
        const wide = d * e.hc;
        const n = s.rows;
        if (s.phase == .restore) {
            for (s.caches) |c| if (c.state.len != 0) {
                try g.copy(c.state, c.before_state);
                try g.copy(c.hist, c.before_hist);
            };
            if (s.ple != null) try g.copy(s.ple_hist, s.ple_before);
            return;
        }
        const emb = s.embeddings[0 .. n * d];
        const drafting = s.phase == .draft or s.phase == .catch_up;
        var res: V = undefined;
        if (drafting) {
            const m = s.nextn.?;
            const h = g.tmp(n * wide);
            try g.copy(h[0..wide], s.previous);
            if (n > 1) try g.copy(h[wide..], s.hidden[0 .. (n - 1) * wide]);
            const hn = try s.norm(g, h, m.hnorm, d);
            const en = g.tmp(emb.len);
            try g.norm(en, emb, m.enorm, d, e.eps);
            const cat = g.tmp(2 * n * wide);
            for (0..e.hc) |j| try g.copyRows(cat[2 * j * d ..], 2 * wide, en, d, d, n);
            try g.copyRows(cat[d..], 2 * d, hn, d, d, n * e.hc);
            res = try g.proj(m.proj, cat, d);
            try s.layer(g, m.layer, s.draft_cache, res, s.phase == .catch_up);
            if (s.phase == .catch_up) return;
        } else {
            res = g.tmp(n * wide);
            for (0..e.hc) |j| try g.copyRows(res[j * d ..], wide, emb, d, d, n);
            const mark = g.cursor;
            for (s.layers, s.caches, 0..) |w, c, i| {
                if (s.ple) |p| if (i == p.layer) {
                    try s.embedLayer(g, p, res);
                    g.cursor = mark;
                };
                try s.layer(g, w, c, res, false);
                g.cursor = mark;
            }
            if (s.nextn != null) try g.copy(s.hidden[0 .. n * wide], res);
            if (s.phase == .prompt) return;
        }
        const x = (try s.mix(g, if (drafting) s.nextn.?.final else s.final, if (s.phase == .verify) res else res[(n - 1) * wide ..]))[0];
        const logits = try g.proj(e.head, x, e.head.rows);
        // 大词表的温度采样直接读取目标 logits；每轮只在实际提交的行消耗随机数。
        if (!drafting and e.sampler.temperature > 0) return g.copy(s.outputs[0..logits.len], logits);
        for (0..logits.len / e.head.rows) |r| try g.argmax(logits[r * e.head.rows ..][0..e.head.rows], s.outputs[r..][0..1]);
    }
    fn run(s: *Session, g: *G, phase: Phase, pos: usize, n: usize) !void {
        s.phase = phase;
        s.rows = n;
        const ctl = b.GraphCtl{ .pos = @intCast(pos), .kv_slot = @intCast(pos), .rope_base_bits = @bitCast(s.e.theta) };
        try g.put(g.ctl, std.mem.asBytes(&ctl));
        // 长提示只运行少数几个批次，直接提交可省去数千个节点的录制和实例化成本。
        if (n >= 128 and (phase == .last or phase == .prompt or phase == .catch_up)) return g.runDirect(n, s, build);
        try g.run(&s.slots[n - 1][@backingInt(phase)], s, build);
    }
    fn inputs(s: *Session, g: *G, tokens: []const u32, pos: usize, n: usize, emb: []f32, ple: []f32, indices: []usize) !void {
        const e = s.e;
        for (0..n) |r| {
            const id = tokens[pos + r];
            if (id >= e.embed.rows) return error.InvalidToken;
            e.embed.row(emb[r * e.d ..][0..e.d], id);
            if (s.ple) |p| model.readPleRow(p, ple[r * e.d ..][0..e.d], indices, tokens[0 .. pos + r + 1]);
        }
        try g.put(s.embeddings, std.mem.sliceAsBytes(emb[0 .. n * e.d]));
        if (s.ple != null) try g.put(s.ple_rows, std.mem.sliceAsBytes(ple[0 .. n * e.d]));
    }
    fn token(s: *Session, g: *G, row: usize) !u32 {
        if (s.phase != .draft and s.e.sampler.temperature > 0) {
            const n = s.host_logits.len;
            try g.get(std.mem.sliceAsBytes(s.host_logits), s.outputs[row * n ..][0..n]);
            return s.e.sampler.sample(s.host_logits, s.sample_work);
        }
        var id: u32 = undefined;
        try g.get(std.mem.asBytes(&id), s.outputs[row..][0..1]);
        return id;
    }
};

pub fn generate(e: *model.Engine, a: A, prompt: []const u32, count: usize, requested: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !common.GenResult {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    var g = try G.init(mem);
    defer g.deinit();
    const cap = prompt.len + count;
    const batch = try prefillBatch(prompt.len);
    var s = try Session.init(e, mem, &g, cap, batch);
    const tokens = try mem.alloc(u32, cap);
    @memcpy(tokens[0..prompt.len], prompt);
    const emb = try mem.alloc(f32, @max(batch, 2) * e.d);
    const ple = try mem.alloc(f32, emb.len);
    const indices = try mem.alloc(usize, if (e.ple) |p| p.sizes.len else 0);
    const wide = e.d * e.hc;
    const start = std.Io.Clock.Timestamp.now(e.io, .awake);
    var pos: usize = 0;
    while (pos < prompt.len) {
        const n = @min(batch, prompt.len - pos);
        try s.inputs(&g, tokens, pos, n, emb, ple, indices);
        try s.run(&g, if (pos + n == prompt.len) .last else .prompt, pos, n);
        if (s.nextn != null) {
            try s.run(&g, .catch_up, pos, n);
            try g.persist(s.previous, s.hidden[(n - 1) * wide ..][0..wide]);
        }
        pos += n;
    }
    var next = if (count > 0) try s.token(&g, 0) else blk: {
        try g.sync();
        break :blk @as(u32, 0);
    };
    const mid = std.Io.Clock.Timestamp.now(e.io, .awake);
    var produced: usize = 0;
    var rounds: usize = 0;
    var accepted: usize = 0;
    while (produced < count and next != e.eos) {
        tokens[pos] = next;
        produced += 1;
        if (progress) |cb| cb(ctx, next);
        if (produced == count or (halt != null and halt.?.*)) break;
        try s.inputs(&g, tokens, pos, 1, emb, ple, indices);
        if (s.nextn == null) {
            try s.run(&g, .decode, pos, 1);
            next = try s.token(&g, 0);
            pos += 1;
            continue;
        }
        try s.run(&g, .draft, pos, 1);
        const proposal = try s.token(&g, 0);
        tokens[pos + 1] = proposal;
        try s.inputs(&g, tokens, pos, 2, emb, ple, indices);
        try s.run(&g, .verify, pos, 2);
        next = try s.token(&g, 0);
        rounds += 1;
        pos += 1;
        // 验证行零的隐藏状态对应刚提交的锚点，下一次草稿输入与 llama.cpp 的右移配对一致。
        try g.persist(s.previous, s.hidden[0..wide]);
        if (next != proposal) {
            try s.run(&g, .restore, pos, 1);
            continue;
        }
        accepted += 1;
        if (next == e.eos) break;
        produced += 1;
        if (progress) |cb| cb(ctx, next);
        if (produced == count or (halt != null and halt.?.*)) break;
        next = try s.token(&g, 1);
        try s.inputs(&g, tokens, pos, 1, emb, ple, indices);
        try s.run(&g, .catch_up, pos, 1);
        try g.persist(s.previous, s.hidden[wide..][0..wide]);
        pos += 1;
    }
    const end = std.Io.Clock.Timestamp.now(e.io, .awake);
    const ms = @as(f64, @floatFromInt(mid.durationTo(end).raw.nanoseconds)) / 1e6;
    return .{
        .tokens = try a.dupe(u32, tokens[prompt.len..][0..produced]),
        .prefill_ms = @as(f64, @floatFromInt(start.durationTo(mid).raw.nanoseconds)) / 1e6,
        .decode_ms = ms,
        .ms_per_token = ms / @as(f64, @floatFromInt(@max(1, produced))),
        .hit_eos = count > 0 and next == e.eos,
        .hit_context_limit = count < requested and produced == count,
        .spec_rounds = rounds,
        .spec_proposed = rounds,
        .spec_accepted = accepted,
    };
}

// 交替录制和重放不同批宽，逐次检查末行的完整分布，覆盖池边界和 PLE 历史。
pub fn checkFixture(e: *model.Engine, a: A, tokens: []const u32, gold: []const u8, widths: []const usize) !void {
    var g = try G.init(a);
    defer g.deinit();
    e.sampler = @import("../sampler.zig").Sampler.init(.{ .temperature = 1 });
    var s = try Session.init(e, a, &g, tokens.len, tokens.len);
    const emb = try a.alloc(f32, tokens.len * e.d);
    const ple = try a.alloc(f32, emb.len);
    const indices = try a.alloc(usize, e.ple.?.sizes.len);
    const logits = try a.alloc(f32, e.head.rows);
    for (s.caches) |*c| if (c.state.len != 0) {
        c.before_state = try g.alloc(c.state.len);
        c.before_hist = try g.alloc(c.hist.len);
    };
    s.ple_before = try g.alloc(s.ple_hist.len);
    var pos: usize = 0;
    for (widths) |n| {
        try s.inputs(&g, tokens, pos, n, emb, ple, indices);
        if (pos == 6) {
            try s.run(&g, .verify, pos, 2);
            try s.run(&g, .restore, pos + 1, 1);
            try s.inputs(&g, tokens, pos + 1, 1, emb, ple, indices);
            try s.run(&g, .decode, pos + 1, 1);
        } else try s.run(&g, .last, pos, n);
        try g.get(std.mem.sliceAsBytes(logits), s.outputs);
        pos += n;
        var err: f64 = 0;
        var power: f64 = 0;
        for (logits, 0..) |v, j| {
            const off = ((pos - 1) * logits.len + j) * 4;
            const ref: f32 = @bitCast(std.mem.readInt(u32, gold[off..][0..4], .little));
            err += @as(f64, v - ref) * (v - ref);
            power += @as(f64, ref) * ref;
        }
        try std.testing.expect(err / power < 1e-5);
    }
}
