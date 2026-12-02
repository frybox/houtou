const std = @import("std");
const gguf = @import("../gguf.zig");
const backend = @import("../backend.zig");
const cpu = @import("cpu/backend.zig");
const pool = @import("cpu/pool.zig");
const simd = @import("cpu/x86/simd_dispatch.zig");
const api = @import("cpu/x86/simd_api.zig");
const linked = @import("build_options").cuda_linked;
extern fn cudaMalloc(*?[*]u8, usize) c_int;
extern fn cudaFree(?[*]u8) c_int;
extern fn cudaMemcpy([*]u8, [*]const u8, usize, c_int) c_int;
extern fn q35_launch_init_tables(?*anyopaque) c_int;
extern fn ink_gpu_mat([*]const u8, [*]const f32, [*]f32, c_int, c_int, c_int, [*]u8, [*]u8, [*]u8) c_int;
pub const Ops = struct {
    a: std.mem.Allocator,
    kind: backend.Kind,
    workers: ?*pool.Pool = null,
    device: std.ArrayList([*]u8) = .empty,
    x: [*]u8 = undefined,
    q: [*]u8 = undefined,
    y: [*]u8 = undefined,
    act: []u8,
    pub fn init(a: std.mem.Allocator, io: std.Io, kind: backend.Kind, threads: usize, cols: usize, rows: usize) !Ops {
        var o = Ops{ .a = a, .kind = kind, .act = try a.alloc(u8, cpu.q8kScratchBytes(cols) + 34) };
        errdefer o.deinit();
        simd.init();
        if (kind == .cpu) o.workers = try pool.init(io, a, if (threads == 0) 8 else threads) else {
            if (!linked) return error.CudaNotBuilt;
            if (q35_launch_init_tables(null) != 0) return error.CudaInitFailed;
            o.x = try o.allocDevice(4 * cols);
            o.q = try o.allocDevice(o.act.len);
            o.y = try o.allocDevice(4 * rows);
        }
        return o;
    }
    fn allocDevice(o: *Ops, n: usize) ![*]u8 {
        if (!linked) return error.CudaNotBuilt;
        var p: ?[*]u8 = null;
        if (cudaMalloc(&p, n) != 0) return error.CudaAllocationFailed;
        errdefer _ = cudaFree(p);
        try o.device.append(o.a, p.?);
        return p.?;
    }
    pub fn deinit(o: *Ops) void {
        if (linked) for (o.device.items) |p| {
            _ = cudaFree(p);
        };
        o.device.deinit(o.a);
        if (o.workers) |p| pool.deinit(p, o.a);
        o.a.free(o.act);
    }
};
pub const Matrix = struct {
    bytes: []const u8,
    device: ?[*]u8 = null,
    cols: usize,
    rows: usize,
    planes: usize,
    kind: gguf.TensorType,
    pub fn load(o: *Ops, g: *const gguf.File, name: []const u8, cols: usize, rows: usize, planes: usize, upload: bool) !Matrix {
        const t = g.findTensor(name) orelse return error.MissingMatrix;
        if (t.dims.len != (if (planes == 1) @as(usize, 2) else 3) or t.dims[0] != cols or t.dims[1] != rows or (planes > 1 and t.dims[2] != planes)) return error.InvalidMatrixShape;
        switch (t.ttype) {
            .f32, .bf16, .f16, .q8_0, .nvfp4, .q4_0, .q5_0, .iq4_nl, .q4_k, .q5_k, .q6_k, .iq2_s, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .iq4_xs, .q2_k, .q3_k => {},
            else => return error.UnsupportedMatrixType,
        }
        if (cols % gguf.blockElems(t.ttype) != 0) return error.InvalidMatrixShape;
        const data = try g.tensorData(t);
        var dev: ?[*]u8 = null;
        if (linked and o.kind == .cuda and upload) {
            dev = try o.allocDevice(data.len);
            if (cudaMemcpy(dev.?, data.ptr, data.len, 1) != 0) return error.CudaUploadFailed;
        }
        return .{ .bytes = data, .cols = cols, .rows = rows, .planes = planes, .kind = t.ttype, .device = dev };
    }
    pub fn row(m: Matrix, dst: []f32, id: usize) void {
        const rb = m.bytes.len / m.rows;
        const data = m.bytes[id * rb ..][0..rb];
        switch (m.kind) {
            .f32 => @memcpy(dst, std.mem.bytesAsSlice(f32, data)),
            .f16, .bf16 => for (dst, std.mem.bytesAsSlice(u16, data)) |*v, b| {
                v.* = if (m.kind == .f16) @as(f16, @bitCast(b)) else @bitCast(@as(u32, b) << 16);
            },
            else => cpu.dequantRowInto(dst, .{ .data = data, .ttype = m.kind, .rows = 1, .blocks_per_row = m.cols / gguf.rowBlockElems(m.kind) }, 0),
        }
    }
    pub fn apply(m: Matrix, o: *Ops, dst: []f32, x: []const f32, plane: usize) !void {
        const n = m.cols;
        const rows = dst.len;
        std.debug.assert(rows <= m.rows and x.len == n and plane < m.planes);
        const offset = m.bytes.len / m.planes * plane;
        if (linked and m.device != null) {
            if (ink_gpu_mat(m.device.? + offset, x.ptr, dst.ptr, @intCast(n), @intCast(rows), @intCast(@backingInt(m.kind)), o.x, o.q, o.y) != 0) return error.CudaMatvecFailed;
            return;
        }
        const data = m.bytes[offset..];
        if (m.kind == .f32) {
            pool.parallel(o.workers, .{ .f32 = .{ .out = dst.ptr, .mat = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(data))), .x = x.ptr, .x_len = n, .cols = n, .rows = rows, .k = 1 } });
            return;
        }
        if (m.kind == .bf16 or m.kind == .f16) {
            pool.parallel(o.workers, .{ .w16 = .{ .out = dst.ptr, .data = data, .x = x.ptr, .x_len = n, .cols = n, .rows = rows, .k = 1, .dot = if (m.kind == .bf16) api.dotBf16F32 else api.dotF16F32 } });
            return;
        }
        const small = gguf.blockElems(m.kind) < 256;
        const dot = switch (m.kind) {
            .nvfp4 => simd.d32row.nvfp4_q8_0,
            .q8_0 => simd.d32row.q8_0_q8_0,
            .q4_0 => simd.d32row.q4_0_q8_0,
            .q5_0 => simd.d32row.q5_0_q8_0,
            .iq4_nl => simd.d32row.iq4_nl_q8_0,
            .q2_k => simd.d256.q2_k_q8_k,
            .q3_k => simd.d256.q3_k_q8_k,
            .q4_k => simd.d256.q4_k_q8_k,
            .q5_k => simd.d256.q5_k_q8_k,
            .q6_k => simd.d256.q6_k_q8_k,
            .iq2_s => simd.d256.iq2_s_q8_k,
            .iq2_xxs => simd.d256.iq2_xxs_q8_k,
            .iq2_xs => simd.d256.iq2_xs_q8_k,
            .iq3_xxs => simd.d256.iq3_xxs_q8_k,
            .iq3_s => simd.d256.iq3_s_q8_k,
            .iq4_xs => simd.d256.iq4_xs_q8_k,
            else => unreachable,
        };
        if (small) simd.actQ8_0(n, x.ptr, o.act.ptr) else simd.actQ8_K(n, x.ptr, o.act.ptr);
        pool.parallel(o.workers, .{ .quantN = .{ .act_block = if (small) .b32 else .b256, .out = dst.ptr, .data = data, .act = o.act.ptr, .act_len = o.act.len, .blk_bytes = gguf.blockBytes(m.kind), .blk_elems = gguf.blockElems(m.kind), .bpr = n / 256, .cols = n, .rows = rows, .k = 1, .dot32 = dot, .dot256 = dot } });
    }
};
pub extern fn ink_norm([*]f32, [*]const f32, ?[*]const f32, c_int, f32) void;
pub extern fn ink_mix([*]f32, [*]const [*]const f32, c_int, [*]const f32, c_int, [*]f32) void;
pub extern fn ink_control([*]f32, [*]const f32, [*]const f32, [*]const f32, c_int) void;
pub extern fn ink_conv([*]f32, [*]f32, [*]const f32, ?[*]const f32, c_int, c_int, c_int) void;
pub extern fn ink_clip([*]f32, ?[*]const f32, c_int, c_int, f32, f32) void;
pub extern fn ink_attend([*]f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, c_int, c_int, c_int, c_int, c_int, c_int, c_int, [*]f32) void;
pub extern fn ink_route([*]f32, ?[*]const f32, c_int, c_int, [*]c_int, [*]f32, f32) void;
pub extern fn ink_situ([*]f32, c_int, f32, f32, f32) void;
pub extern fn ink_axpy([*]f32, [*]const f32, c_int, f32) void;
pub extern fn ink_softcap([*]f32, c_int, f32) void;

const kv = @import("cpu/x86/c_kernels.zig");
pub fn storeKV(kind: backend.KvType, bytes: []u8, row: []const f32) void {
    switch (kind) {
        .f32 => @memcpy(bytes, std.mem.sliceAsBytes(row)),
        .f16 => kv.kvQuantF16(row.len, row.ptr, bytes.ptr),
        .q8_0 => kv.quantizeQ8_0(row.len, row.ptr, bytes.ptr),
        .q4_0 => kv.kvQuantQ4_0(row.len, row.ptr, bytes.ptr),
    }
}
pub fn unpackKV(kind: backend.KvType, bytes: []const u8, out: []f32) void {
    switch (kind) {
        .f32 => @memcpy(std.mem.sliceAsBytes(out), bytes),
        .f16 => kv.kvDequantF16(out.len, bytes.ptr, out.ptr),
        .q8_0 => kv.kvDequantQ8_0(out.len, bytes.ptr, out.ptr),
        .q4_0 => kv.kvDequantQ4_0(out.len, bytes.ptr, out.ptr),
    }
}

test "短卷积的动态 tap、残差和连续两次状态更新" {
    var hist = [_]f32{ 1, 2, 4, 8 };
    const w = [_]f32{ 3, 2, 1, 1, 2, 3 };
    const dyn = [_]f32{ 0.5, -1, 2, -1, 1, 0.5 };
    var x = [_]f32{ 3, 12 };
    ink_conv(&x, &hist, &w, &dyn, 2, 3, 2);
    const denom = @sqrt(@as(f32, 7));
    try std.testing.expectApproxEqAbs(@as(f32, (3 + 3 + 4 + 3 + 1.5 - 2 + 2)) / denom, x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, (12 + 4 + 16 + 36 - 12 + 8 + 2)) / denom, x[1], 1e-5);
    try std.testing.expectEqualSlices(f32, &.{ 2, 3, 8, 12 }, &hist);
    x = .{ 5, 16 };
    ink_conv(&x, &hist, &w, null, 2, 3, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 11), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 48), x[1], 1e-5);
}
test "相对注意力包含 sink、距离补零和滑窗回绕" {
    var out: [2]f32 = undefined;
    var scores: [2]f32 = undefined;
    ink_attend(&out, &.{ 0, 0 }, &.{ 1, 2 }, &.{ 6, 12 }, &.{ 1, 2 }, &.{1}, &.{ 0, 0 }, &.{ 0, 0 }, 2, 2, 2, 1, 1, 1, 1, &scores);
    for (out, [_]f32{ 1, 2 }) |v, r| {
        const p = @exp(r);
        try std.testing.expectApproxEqAbs((6 * p + 12) / (p + 2) / 2, v, 1e-5);
    }
}
test "深度混合与门控、专家选择偏置及 SiTU" {
    var normalized: [2]f32 = undefined;
    ink_norm(&normalized, &.{ 3, 4 }, &.{ 1, 2 }, 2, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 8) / @sqrt(@as(f32, 12.5)), normalized[1], 1e-5);
    var scores: [2]f32 = undefined;
    const states = [_][*]const f32{ &.{ 1, 0 }, &.{ 0, 2 } };
    var mix: [2]f32 = undefined;
    ink_mix(&mix, &states, 2, &.{ 1, 0 }, 2, &scores);
    const p = @exp(1 / @sqrt(@as(f32, 2)));
    try std.testing.expectApproxEqAbs(p / (1 + p), mix[0], 1e-5);
    var control = [_]f32{ 2, 3 };
    ink_control(&control, &.{ 3, 4 }, &.{ 0.5, 0 }, &.{ 0, 0.5 }, 2);
    try std.testing.expectApproxEqAbs(2 + 3 * std.math.tanh(@as(f32, 0.5)), control[0], 1e-5);
    var clip = [_]f32{ 3, 2 };
    ink_clip(&clip, &.{ 1, 2 }, 2, 1, 2, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), clip[1], 1e-5);
    var logits = [_]f32{ 0, 1, 2 };
    var ids: [2]c_int = undefined;
    var weights: [2]f32 = undefined;
    ink_route(&logits, &.{ 4, 0, 0 }, 3, 2, &ids, &weights, 8);
    try std.testing.expectEqualSlices(c_int, &.{ 0, 2 }, &ids);
    try std.testing.expectApproxEqAbs(@as(f32, 4) / (0.5 + 1 / (1 + @exp(@as(f32, -2)))), weights[0], 1e-5);
    var pair = [_]f32{ 2, 3 };
    ink_situ(&pair, 1, 0.5, 4, 25);
    const expected = 4 * std.math.tanh(@as(f32, 0.25)) / (1 + @exp(@as(f32, -1))) * 25 * std.math.tanh(@as(f32, 1.5 / 25.0));
    try std.testing.expectApproxEqAbs(expected, pair[0], 1e-5);
    ink_axpy(&pair, &.{ 2, 2 }, 2, 0.5);
    ink_softcap(&pair, 2, 3);
    try std.testing.expectApproxEqAbs(3 * std.math.tanh((expected + 1) / 3), pair[0], 1e-5);
}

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
    for ([_]backend.Kind{ .cpu, .cuda }) |kind| {
        if (kind == .cuda and !linked) continue;
        var o = try Ops.init(std.testing.allocator, std.testing.io, kind, 1, cols, rows);
        defer o.deinit();
        var m: Matrix = .{ .bytes = &bytes, .cols = cols, .rows = rows, .planes = planes, .kind = .nvfp4 };
        if (linked and kind == .cuda) {
            m.device = try o.allocDevice(bytes.len);
            if (cudaMemcpy(m.device.?, &bytes, bytes.len, 1) != 0) return error.CudaUploadFailed;
        }
        var out: [rows]f32 = undefined;
        try m.apply(&o, &out, &x, 1);
        for (out, reference) |value, expected| try std.testing.expectApproxEqRel(expected, value, 1e-5);
    }
}
