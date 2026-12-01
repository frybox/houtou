const std = @import("std");
const gguf = @import("../gguf.zig");
const pool = @import("../backends/cpu/pool.zig");
const simd = @import("../backends/cpu/x86/simd_api.zig");
const Decoder = @import("image.zig").Decoder;
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
extern fn ht_vision_patches([*]f32, [*]const u8, c_int, c_int, c_int, c_int, c_int, c_int, *const [3]f32, *const [3]f32) void;
extern fn ht_vision_position([*]f32, [*]const f32, c_int, c_int, c_int, c_int) void;
extern fn ht_vision_norm([*]f32, [*]const f32, [*]const f32, [*]const f32, c_int, c_int, f32) void;
extern fn ht_vision_attention([*]f32, [*]f32, [*]f32, c_int, c_int, c_int, c_int) void;
extern fn ht_vision_bias([*]f32, [*]const f32, ?[*]const f32, c_int, c_int, c_int) void;

const Weight = struct {
    data: Bytes,
    kind: gguf.TensorType,
    fn read(g: *const gguf.File, name: Bytes, dims: []const u64) !Weight {
        const t = g.findTensor(name) orelse return error.MissingVisionWeight;
        if (!std.mem.eql(u64, t.dims, dims)) return error.InvalidVisionShape;
        switch (t.ttype) {
            .f32, .f16, .bf16 => {},
            else => return error.UnsupportedVisionWeight,
        }
        const bytes = try g.tensorData(t);
        const alignment: usize = if (t.ttype == .f32) 4 else 2;
        if (@intFromPtr(bytes.ptr) % alignment != 0) return error.InvalidVisionAlignment;
        return .{ .data = bytes, .kind = t.ttype };
    }
    fn floats(w: Weight) []const f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(w.data)));
    }
    fn expand(w: Weight, a: Allocator) ![]const f32 {
        if (w.kind == .f32) return w.floats();
        const result = try a.alloc(f32, w.data.len / 2);
        for (result, std.mem.bytesAsSlice(u16, w.data)) |*v, b| v.* = if (w.kind == .f16) @as(f16, @bitCast(b)) else @bitCast(@as(u32, b) << 16);
        return result;
    }
    fn project(w: Weight, p: *pool.Pool, out: []f32, x: []const f32, k: usize, cols: usize, rows: usize) void {
        if (w.kind == .f32) {
            pool.parallel(p, .{ .f32 = .{
                .out = out.ptr,
                .mat = w.floats(),
                .x = x.ptr,
                .x_len = cols,
                .cols = cols,
                .rows = rows,
                .k = k,
            } });
        } else {
            pool.parallel(p, .{ .w16 = .{
                .out = out.ptr,
                .data = w.data,
                .x = x.ptr,
                .x_len = cols,
                .cols = cols,
                .rows = rows,
                .k = k,
                .dot = if (w.kind == .f16) simd.dotF16F32 else simd.dotBf16F32,
            } });
        }
    }
};
fn named(buf: []u8, base: Bytes, suffix: Bytes) !Bytes {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ base, suffix });
}
const Linear = struct {
    w: Weight,
    bias: []const f32,
    in: usize,
    out: usize,
    fn load(a: Allocator, g: *const gguf.File, base: Bytes, in: usize, out: usize) !Linear {
        var buf: [128]u8 = undefined;
        return .{
            .in = in,
            .out = out,
            .w = try Weight.read(g, try named(&buf, base, "weight"), &.{ in, out }),
            .bias = try (try Weight.read(g, try named(&buf, base, "bias"), &.{out})).expand(a),
        };
    }
    fn apply(l: Linear, p: *pool.Pool, dst: []f32, x: []const f32, k: usize, res: ?[*]const f32, gelu: bool) void {
        l.w.project(p, dst, x, k, l.in, l.out);
        ht_vision_bias(dst.ptr, l.bias.ptr, res, @intCast(k), @intCast(l.out), @intFromBool(gelu));
    }
};
const Norm = struct {
    w: []const f32,
    b: []const f32,
    fn load(a: Allocator, g: *const gguf.File, base: Bytes, d: usize) !Norm {
        var buf: [128]u8 = undefined;
        return .{
            .w = try (try Weight.read(g, try named(&buf, base, "weight"), &.{d})).expand(a),
            .b = try (try Weight.read(g, try named(&buf, base, "bias"), &.{d})).expand(a),
        };
    }
    fn apply(l: Norm, out: []f32, x: []const f32, k: usize, eps: f32) void {
        ht_vision_norm(out.ptr, x.ptr, l.w.ptr, l.b.ptr, @intCast(k), @intCast(l.w.len), eps);
    }
};
const Layer = struct { n1: Norm, n2: Norm, qkv: Linear, attn: Linear, up: Linear, down: Linear };
fn dim(g: *const gguf.File, key: Bytes) !usize {
    const v = g.getUint(key) orelse return error.MissingVisionConfig;
    if (v == 0 or v > 65536) return error.InvalidVisionShape;
    return @intCast(v);
}
fn channels(g: *const gguf.File, key: Bytes) ![3]f32 {
    const v = g.findKey(key) orelse return error.MissingVisionConfig;
    if (v.* != .array or v.array.element_type != .float32 or v.array.count != 3) return error.InvalidVisionShape;
    var r = gguf.arrayReader(g, v.array);
    return .{ try r.readF32(), try r.readF32(), try r.readF32() };
}
pub const Encoder = struct {
    arena: std.heap.ArenaAllocator,
    map: std.Io.File.MemoryMap,
    io: std.Io,
    workers: *pool.Pool,
    decoder: Decoder,
    d: usize,
    heads: usize,
    ff: usize,
    side: usize,
    eps: f32,
    mean: [3]f32,
    sd: [3]f32,
    patch: Weight,
    patch_bias: []const f32,
    pos: []const f32,
    layers: []Layer,
    post: Norm,
    merge1: Linear,
    merge2: Linear,
    pub fn open(parent: Allocator, io: std.Io, path: Bytes, threads: usize, width: usize) !*Encoder {
        const self = try parent.create(Encoder);
        errdefer parent.destroy(self);
        self.arena = .init(parent);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.io = io;
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        self.map = try .create(io, file, .{ .len = @intCast((try file.stat(io)).size), .protection = .{ .read = true } });
        errdefer self.map.destroy(io);
        var g = try gguf.parse(a, self.map.memory);
        defer g.deinit();
        if (!std.mem.eql(u8, g.getString("clip.projector_type") orelse "", "qwen3vl_merger") or g.getUint("clip.vision.projection_dim") != width or g.getUint("clip.vision.patch_size") != 16 or g.getUint("clip.vision.spatial_merge_size") != 2) return error.IncompatibleVisionProjector;
        const d = try dim(&g, "clip.vision.embedding_length");
        const ff = try dim(&g, "clip.vision.feed_forward_length");
        self.d = d;
        self.ff = ff;
        self.heads = try dim(&g, "clip.vision.attention.head_count");
        if (d % self.heads != 0 or d / self.heads % 4 != 0) return error.InvalidVisionShape;
        const image_size = try dim(&g, "clip.vision.image_size");
        if (image_size % 16 != 0) return error.InvalidVisionShape;
        self.side = image_size / 16;
        self.eps = @floatCast(g.getFloat("clip.vision.attention.layer_norm_epsilon") orelse return error.MissingVisionConfig);
        self.mean = try channels(&g, "clip.vision.image_mean");
        self.sd = try channels(&g, "clip.vision.image_std");
        if (!std.math.isFinite(self.eps) or self.eps <= 0) return error.InvalidVisionConfig;
        for (self.mean, self.sd) |mean, sd| {
            if (!std.math.isFinite(mean) or !std.math.isFinite(sd) or sd <= 0) return error.InvalidVisionConfig;
        }
        const depth = try dim(&g, "clip.vision.block_count");
        if (g.findKey("clip.vision.is_deepstack_layers")) |flags| {
            if (flags.* != .array or flags.array.element_type != .boolean or flags.array.count != depth) return error.InvalidVisionConfig;
            var reader = gguf.arrayReader(&g, flags.array);
            for (0..depth) |_| if ((try reader.readBytes(1))[0] != 0) return error.UnsupportedDeepstack;
        }
        self.layers = try a.alloc(Layer, depth);
        // 静态图片的两个时间片相同，先把两个卷积核相加，再对每个 patch 做一次投影。
        const dims = [_]u64{ 16, 16, 3, d };
        const first = try Weight.read(&g, "v.patch_embd.weight", &dims);
        const second = try Weight.read(&g, "v.patch_embd.weight.1", &dims);
        const merged = try a.alloc(f32, 768 * d);
        for (merged, try first.expand(a), try second.expand(a)) |*v, l, r| v.* = l + r;
        self.patch = .{ .kind = .f32, .data = std.mem.sliceAsBytes(merged) };
        self.patch_bias = try (try Weight.read(&g, "v.patch_embd.bias", &.{d})).expand(a);
        self.pos = try (try Weight.read(&g, "v.position_embd.weight", &.{ d, self.side * self.side })).expand(a);
        for (self.layers, 0..) |*l, i| {
            var prefix: [40]u8 = undefined;
            var buf: [96]u8 = undefined;
            const base = try std.fmt.bufPrint(&prefix, "v.blk.{d}", .{i});
            l.* = .{
                .n1 = try Norm.load(a, &g, try named(&buf, base, "ln1"), d),
                .n2 = try Norm.load(a, &g, try named(&buf, base, "ln2"), d),
                .qkv = try Linear.load(a, &g, try named(&buf, base, "attn_qkv"), d, 3 * d),
                .attn = try Linear.load(a, &g, try named(&buf, base, "attn_out"), d, d),
                .up = try Linear.load(a, &g, try named(&buf, base, "ffn_up"), d, ff),
                .down = try Linear.load(a, &g, try named(&buf, base, "ffn_down"), ff, d),
            };
        }
        self.post = try Norm.load(a, &g, "v.post_ln", d);
        self.merge1 = try Linear.load(a, &g, "mm.0", 4 * d, 4 * d);
        self.merge2 = try Linear.load(a, &g, "mm.2", 4 * d, width);
        self.decoder = try Decoder.init();
        errdefer self.decoder.lib.close();
        self.workers = try pool.init(io, parent, if (threads == 0) 4 else threads);
        return self;
    }
    pub fn close(self: *Encoder) void {
        const parent = self.arena.child_allocator;
        pool.deinit(self.workers, parent);
        self.decoder.lib.close();
        self.map.destroy(self.io);
        self.arena.deinit();
        parent.destroy(self);
    }
    pub const Output = struct { nx: u32, ny: u32, emb: []f32 };

    pub fn encode(self: *Encoder, parent: Allocator, data: Bytes, budget: usize) !Output {
        const image = try self.decoder.decode(data);
        defer image.deinit();
        const w: f64 = @floatFromInt(image.w);
        const h: f64 = @floatFromInt(image.h);
        var mx: usize = @intFromFloat(@max(1, @round(w / 32)));
        var my: usize = @intFromFloat(@max(1, @round(h / 32)));
        const area = mx * my;
        if (area > 1024 or area < 8) {
            const scale = @sqrt(@as(f64, if (area > 1024) 1024 else 8) * 1024 / (w * h));
            mx = @intFromFloat(@max(1, if (area > 1024) @floor(w * scale / 32) else @ceil(w * scale / 32)));
            my = @intFromFloat(@max(1, if (area > 1024) @floor(h * scale / 32) else @ceil(h * scale / 32)));
        }
        if (mx * my > budget or mx * my > 1024) return error.ContextLengthExceeded;
        const nx: c_int = @intCast(2 * mx);
        const ny: c_int = @intCast(2 * my);
        const k = 4 * mx * my;
        const d = self.d;
        var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer scratch.deinit();
        const a = scratch.allocator();
        const x = try a.alloc(f32, k * d);
        const tmp = try a.alloc(f32, k * d);
        const attn = try a.alloc(f32, k * d);
        const work = try a.alloc(f32, k * @max(768, 3 * d, self.ff));
        const score = try a.alloc(f32, k);
        ht_vision_patches(work.ptr, image.pixels, image.w, image.h, image.stride, image.channels, nx, ny, &self.mean, &self.sd);
        self.patch.project(self.workers, x, work, k, 768, d);
        ht_vision_bias(x.ptr, self.patch_bias.ptr, null, @intCast(k), @intCast(d), 0);
        ht_vision_position(x.ptr, self.pos.ptr, @intCast(self.side), nx, ny, @intCast(d));
        for (self.layers) |l| {
            l.n1.apply(tmp, x, k, self.eps);
            l.qkv.apply(self.workers, work, tmp, k, null, false);
            ht_vision_attention(attn.ptr, work.ptr, score.ptr, nx, ny, @intCast(d), @intCast(self.heads));
            l.attn.apply(self.workers, tmp, attn, k, x.ptr, false);
            l.n2.apply(attn, tmp, k, self.eps);
            l.up.apply(self.workers, work, attn, k, null, true);
            l.down.apply(self.workers, x, work, k, tmp.ptr, false);
        }
        self.post.apply(tmp, x, k, self.eps);
        self.merge1.apply(self.workers, work, tmp, k / 4, null, true);
        const emb = try parent.alloc(f32, k / 4 * self.merge2.out);
        self.merge2.apply(self.workers, emb, work, k / 4, null, false);
        return .{ .nx = @intCast(mx), .ny = @intCast(my), .emb = emb };
    }
};

test "视觉 patch 通道顺序、双线性位置、归一化和 GELU 残差" {
    var pixels: [64 * 32 * 3]u8 = undefined;
    for (0..32) |y| for (0..64) |x| {
        pixels[(y * 64 + x) * 3 ..][0..3].* = .{ @intCast(x), @intCast(y), 128 };
    };
    var patches: [8 * 768]f32 = undefined;
    ht_vision_patches(&patches, &pixels, 64, 32, 64 * 3, 3, 4, 2, &.{ 0, 0, 0 }, &.{ 1, 1, 1 });
    for (0..8) |i| {
        const x = (i / 4 * 2 + i % 2) * 16 + 3;
        const y = i % 4 / 2 * 16 + 5;
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(x)) / 255, patches[i * 768 + 5 * 16 + 3], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(y)) / 255, patches[i * 768 + 256 + 5 * 16 + 3], 1e-6);
    }
    var pos: [8]f32 = @splat(1);
    ht_vision_position(&pos, &.{ 0, 3, 6, 9 }, 2, 4, 2, 1);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 7, 8, 3, 4, 9, 10 }, &pos);
    var norm: [4]f32 = undefined;
    ht_vision_norm(&norm, &.{ 1, 3, 6, 2 }, &.{ 2, 3 }, &.{ 4, 5 }, 2, 2, 0);
    try std.testing.expectEqualSlices(f32, &.{ 2, 8, 6, 2 }, &norm);
    ht_vision_bias(&norm, &.{ -2, -7 }, &.{ 1, 2, 3, 4 }, 2, 2, 1);
    for (norm, [_]f32{ 0, 1, 4, -5 }, 0..) |v, x, i| {
        const expected = 0.5 * x * (1 + std.math.tanh(@as(f32, 0.79788456) * (x + 0.044715 * x * x * x))) + @as(f32, @floatFromInt(i + 1));
        try std.testing.expectApproxEqAbs(expected, v, 1e-5);
    }
}

test "视觉二维旋转与全注意力对拍独立标量式" {
    const n = 8;
    const d = 8;
    var qkv: [n * 3 * d]f32 = undefined;
    for (&qkv, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 13 + 7) % 31)) / 13 - 1;
    const original = qkv;
    var out: [n * d]f32 = undefined;
    var score: [n]f32 = undefined;
    ht_vision_attention(&out, &qkv, &score, 4, 2, d, 1);
    // 利用 R(a)^T R(b) = R(b-a)，直接从原 Q、K 与坐标差计算分数。
    const xs = [_]i32{ 0, 1, 0, 1, 2, 3, 2, 3 };
    const ys = [_]i32{ 0, 0, 1, 1, 0, 0, 1, 1 };
    for (0..n) |i| {
        var probs: [n]f64 = undefined;
        var sum: f64 = 0;
        for (0..n) |k| {
            var dot: f64 = 0;
            for (0..4) |j| {
                const axis = if (j < 2) ys else xs;
                const theta = @as(f64, @floatFromInt(axis[k] - axis[i])) * (if (j % 2 == 0) @as(f64, 1) else 0.01);
                const u = original[i * 24 ..][0..d];
                const v = original[k * 24 + 8 ..][0..d];
                dot += u[j] * (@cos(theta) * v[j] - @sin(theta) * v[j + 4]) + u[j + 4] * (@sin(theta) * v[j] + @cos(theta) * v[j + 4]);
            }
            probs[k] = @exp(dot / @sqrt(@as(f64, d)));
            sum += probs[k];
        }
        for (0..d) |j| {
            var v: f64 = 0;
            for (probs, 0..) |p, k| v += p / sum * original[k * 24 + 16 + j];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(v)), out[i * d + j], 2e-6);
        }
    }
}
