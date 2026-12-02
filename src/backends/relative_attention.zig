const std = @import("std");
const backend = @import("../backend.zig");
const linked = @import("build_options").cuda_linked;
const gpu = @import("cuda/relative_attention.zig");
pub const batch_rows = 8;
pub const Input = struct {
    q: []const f32,
    rel: []const f32,
    sink: []const f32,
    gate: []const f32,
    bias: []const f32,
    kv: usize,
    out: []f32,
    pub fn rows(v: Input, start: usize, n: usize, total: usize) Input {
        var part = v;
        inline for (.{ "q", "rel", "sink", "gate", "out" }) |field| {
            const width = @field(v, field).len / total;
            @field(part, field) = @field(v, field)[start * width ..][0 .. n * width];
        }
        return part;
    }
};
pub const Cache = struct {
    key: []u8,
    value: []u8,
    cap: usize,
    device: ?gpu.Cache = null,
    kind: backend.KvType,
    pub fn init(a: std.mem.Allocator, ctx: *backend.MatvecContext, kv_type: backend.KvType, cap: usize, kv: usize, hd: usize) !Cache {
        const bytes = cap * backend.kvRowBytes(kv * hd, kv_type);
        const key = try a.alloc(u8, bytes);
        errdefer a.free(key);
        const value = try a.alloc(u8, bytes);
        errdefer a.free(value);
        return .{ .key = key, .value = value, .cap = cap, .kind = kv_type, .device = if (ctx.* == .cuda and linked) try gpu.Cache.init(bytes, ctx) else null };
    }
    pub fn deinit(c: Cache, a: std.mem.Allocator) void {
        if (linked) if (c.device) |dev| dev.deinit();
        a.free(c.key);
        a.free(c.value);
    }
    pub fn restore(c: Cache, slot: usize, k: []const u8, v: []const u8) !void {
        const off = slot * k.len;
        @memcpy(c.key[off..][0..k.len], k);
        @memcpy(c.value[off..][0..v.len], v);
        if (linked) if (c.device) |dev| try dev.writeBytes(slot * k.len, k, v);
    }
    pub fn attend(c: Cache, a: std.mem.Allocator, pos: usize, k: []const f32, v: []const f32, input: Input, device_bias: ?[*]const u8) !void {
        return c.attendRows(a, pos, k, v, input, device_bias, 1);
    }
    pub fn attendRows(c: Cache, a: std.mem.Allocator, pos: usize, k: []const f32, v: []const f32, input: Input, device_bias: ?[*]const u8, rows: usize) !void {
        const width = k.len / rows;
        const rb = c.key.len / c.cap;
        var start: usize = 0;
        while (start < rows) {
            const at = pos + start;
            // 环满后下一行可能覆盖本行仍需读取的历史，因此按行提交。
            const n: usize = if (linked and c.device != null and at < c.cap) @min(batch_rows, rows - start, c.cap - at) else 1;
            const off = (at % c.cap) * rb;
            const kr = c.key[off..][0 .. rb * n];
            const vr = c.value[off..][0 .. rb * n];
            for (0..n) |i| {
                backend.host_ops.storeKV(c.kind, kr[i * rb ..][0..rb], k[(start + i) * width ..][0..width]);
                backend.host_ops.storeKV(c.kind, vr[i * rb ..][0..rb], v[(start + i) * width ..][0..width]);
            }
            const part = input.rows(start, n, rows);
            if (linked and c.device != null) {
                const dev = c.device.?;
                try dev.writeBytes(off, kr, vr);
                try dev.attend(a, part, device_bias.?, at, c.cap, c.kind, n);
            } else try backend.host_ops.relativeAttention(a, at, c.cap, c.kind, rb, width, c.key, c.value, part);
            start += n;
        }
    }
};

test "相对注意力按距离使用偏置并读取量化环形缓存" {
    const a = std.testing.allocator;
    const hd = 32;
    const bias = [_]f32{ 0.3, -0.4, 0.5, 0.1 };
    const rel = [_]f32{ 1, 0.5 };
    const sink = [_]f32{0.25};
    var q: [hd]f32 = @splat(0);
    q[0] = 2;
    var gate: [hd]f32 = @splat(0);
    gate[0] = 0.5;
    for ([_]backend.Kind{ .cpu, .cuda }) |kind| {
        if (!linked and kind == .cuda) continue;
        var ctx = try backend.MatvecContext.init(a, std.testing.io, kind, 1, hd, hd);
        defer ctx.deinit();
        const dev_bias = try ctx.upload(std.mem.asBytes(&bias));
        for ([_]backend.KvType{ .f32, .f16, .q8_0, .q4_0 }) |format| {
            var cache = try Cache.init(a, &ctx, format, 2, 1, hd);
            defer cache.deinit(a);
            var out: [hd]f32 = undefined;
            for (0..3) |pos| {
                const f: f32 = @floatFromInt(pos + 1);
                var k: [hd]f32 = @splat(0);
                k[0] = f;
                const v: [hd]f32 = @splat(f);
                try cache.attend(a, pos, &k, &v, .{ .q = &q, .rel = &rel, .sink = &sink, .gate = &gate, .bias = &bias, .kv = 1, .out = &out }, dev_bias);
            }
            var krows: [2 * hd]f32 = undefined;
            var vrows: [2 * hd]f32 = undefined;
            backend.host_ops.unpackKV(format, cache.key, &krows);
            backend.host_ops.unpackKV(format, cache.value, &vrows);
            const w0 = @exp(2 * krows[0] / @sqrt(@as(f32, hd)) + 0.3 - 0.2);
            const w1 = @exp(2 * krows[hd] / @sqrt(@as(f32, hd)) + 0.5 + 0.05);
            for (out, gate, 0..) |actual, g, j| try std.testing.expectApproxEqAbs((w0 * vrows[j] + w1 * vrows[hd + j]) / ((w0 + w1 + @exp(sink[0])) * (1 + @exp(-g))), actual, 1e-5);
        }
    }
}

test "八行相对注意力跨分片与环形边界时匹配逐行 CPU 参照" {
    if (!linked) return;
    const a = std.testing.allocator;
    const hd = 32;
    const heads = 2;
    const cap = 75;
    const n = batch_rows;
    var ctx = try backend.MatvecContext.init(a, std.testing.io, .cuda, 1, hd, hd);
    defer ctx.deinit();
    const bias = [_]f32{ 0.2, -0.7, -0.3, 0.35 };
    const device_bias = try ctx.upload(std.mem.asBytes(&bias));
    var host = try backend.MatvecContext.init(a, std.testing.io, .cpu, 1, hd, hd);
    defer host.deinit();
    var cpu = try Cache.init(a, &host, .f16, cap, 1, hd);
    defer cpu.deinit(a);
    var device = try Cache.init(a, &ctx, .f16, cap, 1, hd);
    defer device.deinit(a);
    var kv: [n * hd]f32 = undefined;
    var q: [n * heads * hd]f32 = undefined;
    var rel: [n * heads * 2]f32 = undefined;
    const sink: [n * heads]f32 = @splat(1.25);
    var expected: [q.len]f32 = undefined;
    var actual: [q.len]f32 = undefined;
    for (&q, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.2);
    for (&rel, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)));
    // 从单行开始，让第一个分片批次同时包含空片与非空片。
    var pos: usize = 0;
    while (pos < cap + n) {
        const count: usize = if (pos == 0) 1 else n;
        for (&kv, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(pos * hd + i)) * 0.03);
        const data = kv[0 .. count * hd];
        var args = (Input{ .q = &q, .gate = &q, .sink = &sink, .rel = &rel, .bias = &bias, .kv = 1, .out = &expected }).rows(0, count, n);
        try cpu.attendRows(a, pos, data, data, args, null, count);
        args.out = actual[0..args.out.len];
        try device.attendRows(a, pos, data, data, args, device_bias, count);
        for (args.out, expected[0..args.out.len]) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-5);
        pos += count;
    }
}
