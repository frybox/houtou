const std = @import("std");
const backend = @import("../backend.zig");
const linked = @import("build_options").cuda_linked;
const gpu = @import("cuda/relative_attention.zig");
pub const Input = struct { q: []const f32, rel: []const f32, sink: []const f32, gate: []const f32, bias: []const f32, kv: usize, out: []f32 };
pub const Cache = struct {
    key: []u8,
    value: []u8,
    cap: usize,
    device: ?gpu.Cache = null,
    kind: backend.KvType,
    pub fn init(a: std.mem.Allocator, kind: backend.Kind, kv_type: backend.KvType, cap: usize, heads: usize, kv: usize, hd: usize, rd: usize) !Cache {
        const bytes = cap * backend.kvRowBytes(kv * hd, kv_type);
        const key = try a.alloc(u8, bytes);
        errdefer a.free(key);
        const value = try a.alloc(u8, bytes);
        errdefer a.free(value);
        return .{ .key = key, .value = value, .cap = cap, .kind = kv_type, .device = if (kind == .cuda and linked) try gpu.Cache.init(bytes, heads, hd, rd) else null };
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
        if (linked) if (c.device) |dev| try dev.write(slot, k, v);
    }
    pub fn attend(c: Cache, a: std.mem.Allocator, pos: usize, k: []const f32, v: []const f32, input: Input, device_bias: ?[*]const u8) !void {
        const ops = backend.host_ops;
        const rb = c.key.len / c.cap;
        const slot = pos % c.cap;
        const kr = c.key[slot * rb ..][0..rb];
        const vr = c.value[slot * rb ..][0..rb];
        ops.storeKV(c.kind, kr, k);
        ops.storeKV(c.kind, vr, v);
        if (linked) if (c.device) |dev| {
            try dev.write(slot, kr, vr);
            return dev.attend(a, input, device_bias.?, pos, c.cap, c.kind);
        };
        try ops.relativeAttention(a, pos, c.cap, c.kind, rb, k.len, c.key, c.value, input);
    }
};

test "相对注意力按距离使用偏置并读取量化环形缓存" {
    const a = std.testing.allocator;
    const hd = 32;
    const rd = 2;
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
            var cache = try Cache.init(a, kind, format, 2, 1, 1, hd, rd);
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
