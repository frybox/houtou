//! LoRA 低秩层的训练原语（CPU 侧，C 内核驱动）。
//!
//! 前向与推理共用同一 `wk_host_lora_apply_f32`；反向调用
//! `wk_host_lora_backward_f32`，按 [tokens][in_dim] / [tokens][out_dim] 行布局
//! 累加 dA、dB 与 dX。权重布局与 `src/adapter.zig` 一致：
//!   A: [rank][in_dim] 行主序，B: [out_dim][rank] 行主序，scale = alpha / rank。

const std = @import("std");
const Allocator = std.mem.Allocator;
const host_ops = @import("../backends/cpu/host_ops.zig");

pub const Layer = struct {
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a: []f32, // [rank][in_dim]
    b: []f32, // [out_dim][rank]

    /// 初始化 LoRA 参数：A 用小随机值，B 置零（初始增量恒为 0）。
    pub fn init(alloc: Allocator, rank: usize, in_dim: usize, out_dim: usize, alpha: f32, seed: u64) !Layer {
        if (rank == 0 or in_dim == 0 or out_dim == 0) return error.InvalidShape;
        const a = try alloc.alloc(f32, rank * in_dim);
        errdefer alloc.free(a);
        const b = try alloc.alloc(f32, out_dim * rank);
        errdefer alloc.free(b);
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        for (a) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * 0.02;
        @memset(b, 0);
        return .{
            .rank = rank,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .scale = alpha / @as(f32, @floatFromInt(rank)),
            .a = a,
            .b = b,
        };
    }

    pub fn deinit(self: *Layer, alloc: Allocator) void {
        alloc.free(self.a);
        alloc.free(self.b);
        self.* = undefined;
    }

    pub fn numParams(self: *const Layer) usize {
        return self.a.len + self.b.len;
    }

    /// 前向累加：`out[t * out_stride + o] += scale * (x[t] A) B`。
    /// `scratch` 至少 `rank` 个 float。
    pub fn forwardAdd(self: *const Layer, out: []f32, x: []const f32, tokens: usize, out_stride: usize, x_stride: usize, scratch: []f32) void {
        if (tokens == 0) return;
        std.debug.assert(x_stride >= self.in_dim and out_stride >= self.out_dim);
        std.debug.assert(x.len >= tokens * x_stride and out.len >= tokens * out_stride);
        std.debug.assert(scratch.len >= self.rank);
        host_ops.wk_host_lora_apply_f32(
            out.ptr,
            x.ptr,
            self.a.ptr,
            self.b.ptr,
            @intCast(tokens),
            @intCast(self.in_dim),
            @intCast(self.out_dim),
            @intCast(self.rank),
            self.scale,
            @intCast(x_stride),
            @intCast(out_stride),
            scratch.ptr,
        );
    }

    /// 反向累加：更新 `dx`（按 dx_stride 行跨距）、`dA`、`dB`。
    /// `scratch` 至少 `2 * rank` 个 float。
    pub fn backwardAdd(
        self: *const Layer,
        dx: []f32,
        dA: []f32,
        dB: []f32,
        x: []const f32,
        dy: []const f32,
        tokens: usize,
        x_stride: usize,
        dy_stride: usize,
        dx_stride: usize,
        scratch: []f32,
    ) void {
        if (tokens == 0) return;
        std.debug.assert(dA.len >= self.rank * self.in_dim);
        std.debug.assert(dB.len >= self.out_dim * self.rank);
        std.debug.assert(dx_stride >= self.in_dim and x_stride >= self.in_dim and dy_stride >= self.out_dim);
        std.debug.assert(x.len >= tokens * x_stride and dy.len >= tokens * dy_stride and dx.len >= tokens * dx_stride);
        std.debug.assert(scratch.len >= 2 * self.rank);
        host_ops.wk_host_lora_backward_f32(
            dx.ptr,
            dA.ptr,
            dB.ptr,
            x.ptr,
            dy.ptr,
            self.a.ptr,
            self.b.ptr,
            @intCast(tokens),
            @intCast(self.in_dim),
            @intCast(self.out_dim),
            @intCast(self.rank),
            self.scale,
            @intCast(x_stride),
            @intCast(dy_stride),
            @intCast(dx_stride),
            scratch.ptr,
        );
    }
};

test "LoRA 层训练冒烟：前向、反向、AdamW 使 MSE 下降" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const in_dim = 3;
    const out_dim = 2;
    const rank = 2;
    const tokens = 2;
    const scale_alpha: f32 = 4.0;
    var layer = try Layer.init(a, rank, in_dim, out_dim, scale_alpha, 42);
    defer layer.deinit(a);

    // 目标：让 2 个 token 的输出趋近 target。
    const x = [_]f32{ 0.5, -1.0, 2.0, 1.5, 0.25, -0.5 };
    const target = [_]f32{ 0.3, -0.2, 0.7, 0.4 };
    var y: [tokens * out_dim]f32 = @splat(0);
    var scratch: [2 * rank]f32 = undefined;
    layer.forwardAdd(y[0..], x[0..], tokens, out_dim, in_dim, scratch[0..rank]);
    for (y) |v| try std.testing.expectEqual(@as(f32, 0), v); // B=0 时初始增量为 0

    var dA: [rank * in_dim]f32 = @splat(0);
    var dB: [out_dim * rank]f32 = @splat(0);
    var dx: [tokens * in_dim]f32 = @splat(0);
    const lr: f32 = 0.08;

    // 正式优化循环（状态跨步保留）。
    var mA: [rank * in_dim]f32 = @splat(0);
    var vA: [rank * in_dim]f32 = @splat(0);
    var mB: [out_dim * rank]f32 = @splat(0);
    var vB: [out_dim * rank]f32 = @splat(0);
    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    var step: c_int = 0;
    for (0..400) |i| {
        @memset(y[0..], 0);
        layer.forwardAdd(y[0..], x[0..], tokens, out_dim, in_dim, scratch[0..rank]);
        var dy: [tokens * out_dim]f32 = undefined;
        var loss: f32 = 0;
        for (0..tokens * out_dim) |j| {
            const diff = y[j] - target[j];
            dy[j] = diff;
            loss += 0.5 * diff * diff;
        }
        if (i == 0) first_loss = loss;
        last_loss = loss;
        @memset(dA[0..], 0);
        @memset(dB[0..], 0);
        @memset(dx[0..], 0);
        layer.backwardAdd(dx[0..], dA[0..], dB[0..], x[0..], dy[0..], tokens, in_dim, out_dim, in_dim, scratch[0..]);
        step += 1;
        host_ops.wk_host_adamw_f32(layer.a.ptr, dA[0..].ptr, &mA, &vA, dA.len, lr, 0.9, 0.999, 1e-8, 0.0, step);
        host_ops.wk_host_adamw_f32(layer.b.ptr, dB[0..].ptr, &mB, &vB, dB.len, lr, 0.9, 0.999, 1e-8, 0.0, step);
    }
    try std.testing.expect(last_loss < first_loss);
    try std.testing.expect(last_loss < first_loss * 0.5);
}
