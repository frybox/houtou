//! 训练侧 f32 参考原语：量化/float 权重的转置矩阵乘
//!   dX[t, i] = Σ_o dY[t, o] · W[o, i]
//! 对应反向传播中冻结基座线性层的 `dX = dY · W_q^T`。
//!
//! 当前实现是 CPU 参考/标量路径：逐行复用 `dequantRowInto` 得到 f32 权重行，
//! 再用 C 内核 `wk_host_axpy` 累加到每个 token 的梯度。后续会替换为分块
//! 反量化的 C/CUDA 转置 GEMM 内核；在此之前它保证数学定义和接口稳定，
//! 并与独立 dequant oracle 对拍。

const std = @import("std");
const Allocator = std.mem.Allocator;
const backend = @import("../backend.zig");
const backend_cpu = @import("../backends/cpu/backend.zig");
const host_ops = @import("../backends/cpu/host_ops.zig");
const gguf = @import("../gguf.zig");

/// 向 `out_dx` 累加一批 token 的 `dY · W^T`。
/// `dy` 布局 [tokens][rows]，`out_dx` 布局 [tokens][cols]；`w` 为
/// [rows][cols] 的 `LinearW`（`.quant` 或 `.f32`）。
pub fn transposeMatvecBatchAdd(
    alloc: Allocator,
    out_dx: []f32,
    dy: []const f32,
    w: backend.LinearW,
    tokens: usize,
    rows: usize,
    cols: usize,
) !void {
    if (tokens == 0) return;
    if (cols == 0 or rows == 0) return error.InvalidShape;
    if (dy.len < tokens * rows or out_dx.len < tokens * cols) return error.InvalidShape;

    switch (w) {
        .f32 => |m| {
            if (m.len != rows * cols) return error.InvalidShape;
            for (0..rows) |o| {
                const row = m[o * cols ..][0..cols];
                for (0..tokens) |t| {
                    host_ops.wk_host_axpy(
                        out_dx[t * cols ..].ptr,
                        row.ptr,
                        @intCast(cols),
                        dy[t * rows + o],
                    );
                }
            }
        },
        .quant => |q| {
            if (q.rows != rows or q.cols() != cols) return error.InvalidShape;
            const row_buf = try alloc.alloc(f32, cols);
            defer alloc.free(row_buf);
            for (0..rows) |o| {
                backend_cpu.dequantRowInto(row_buf, q, o);
                for (0..tokens) |t| {
                    host_ops.wk_host_axpy(
                        out_dx[t * cols ..].ptr,
                        row_buf.ptr,
                        @intCast(cols),
                        dy[t * rows + o],
                    );
                }
            }
        },
    }
}

test "transposeMatvecBatchAdd: f32 权重与 f64 参照一致" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const rows = 4;
    const cols = 3;
    const tokens = 2;
    const w = [_]f32{
        0.5, -1.0, 2.0,
        -0.25, 0.75, 0.1,
        1.5, 0.0, -0.5,
        0.3, -0.6, 0.9,
    };
    const dy = [_]f32{ 0.8, -0.2, 0.5, 1.0, -0.4, 0.3, -0.7, 0.6 };
    var out: [tokens * cols]f32 = @splat(0);
    try transposeMatvecBatchAdd(a, &out, &dy, .{ .f32 = &w }, tokens, rows, cols);
    for (0..tokens) |t| {
        for (0..cols) |i| {
            var want: f64 = 0;
            for (0..rows) |o| want += @as(f64, dy[t * rows + o]) * w[o * cols + i];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), out[t * cols + i], 2e-6);
        }
    }
}

test "transposeMatvecBatchAdd: IQ3_XXS 打包行与独立 dequant 参照一致" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    const quant_dequant = @import("../quant_dequant.zig");
    const data = try std.Io.Dir.cwd().readFileAlloc(io, "testdata/udtest/IQ3_XXS.bin", a, .limited(1 << 20));
    const rows = 96;
    const cols = 256;
    const row_bytes = 98;
    try std.testing.expect(data.len == rows * row_bytes);
    const q = gguf.QuantRow{ .data = data, .ttype = .iq3_xxs, .rows = rows, .blocks_per_row = 1 };
    try std.testing.expectEqual(cols, q.cols());

    const tokens = 2;
    const dy = try a.alloc(f32, tokens * rows);
    for (dy, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.17) * 0.1;
    const out = try a.alloc(f32, tokens * cols);
    @memset(out, 0);
    try transposeMatvecBatchAdd(a, out, dy, .{ .quant = q }, tokens, rows, cols);

    var row_f: [cols]f32 = undefined;
    for (0..tokens) |t| {
        for (0..cols) |i| {
            var want: f64 = 0;
            for (0..rows) |o| {
                quant_dequant.dequantIQ3XXS(data[o * row_bytes ..][0..row_bytes], &row_f);
                want += @as(f64, dy[t * rows + o]) * row_f[i];
            }
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), out[t * cols + i], 2e-4);
        }
    }
}
