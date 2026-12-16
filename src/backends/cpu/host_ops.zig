const std = @import("std");
const backend = @import("../../backend.zig");

pub extern fn wk_host_rms_norm([*]f32, [*]const f32, ?[*]const f32, c_int, f32) void;
pub extern fn wk_host_softmax_mix([*]f32, [*]const [*]const f32, c_int, [*]const f32, c_int, [*]f32) void;
pub extern fn wk_host_tanh_gated_update([*]f32, [*]const f32, [*]const f32, [*]const f32, c_int) void;
pub extern fn wk_host_residual_short_conv([*]f32, [*]f32, [*]const f32, ?[*]const f32, c_int, c_int, c_int) void;
pub extern fn wk_host_clip_head_norm([*]f32, ?[*]const f32, c_int, c_int, f32, f32) void;
pub extern fn wk_host_gated_relative_attention([*]f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, c_int, c_int, c_int, c_int, c_int, c_int, c_int, [*]f32) void;
pub extern fn wk_host_sigmoid_topk([*]f32, ?[*]const f32, c_int, c_int, [*]c_int, [*]f32, f32) void;
pub extern fn wk_host_situ([*]const f32, [*]f32, c_int, f32, f32, f32) void;
pub extern fn wk_host_axpy([*]f32, [*]const f32, c_int, f32) void;
pub extern fn wk_host_softcap([*]f32, c_int, f32) void;

pub extern fn wk_host_silu_div([*]f32, c_int, f32) void;
pub extern fn wk_host_sigmoid_weighted_mean([*]f32, [*]const f32, [*]const f32, c_int, c_int) void;
pub extern fn wk_host_decode_e4m3fn([*]f32, [*]const u8, c_int, f32) void;
pub extern fn wk_host_mul_sigmoid([*]f32, [*]const f32, c_int) void;
pub extern fn wk_host_topk_softmax([*]f32, c_int, [*]c_int, [*]f32, c_int) void;
pub extern fn wk_host_relu_dot_scores([*]f32, [*]const f32, [*]const f32, c_int, c_int, c_int) void;
pub extern fn wk_host_conv_silu([*]f32, [*]const f32, [*]f32, [*]const f32, c_int, c_int, c_int, c_int, c_int, c_int) void;
pub extern fn wk_host_scale_copy([*]f32, [*]const f32, c_int, f32) void;
pub extern fn wk_host_delta_step([*]f32, [*]f32, [*]const f32, [*]const f32, [*]const f32, c_int, f32, f32) void;

const kv = @import("x86/c_kernels.zig");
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
    wk_host_residual_short_conv(&x, &hist, &w, &dyn, 2, 3, 2);
    const denom = @sqrt(@as(f32, 7));
    try std.testing.expectApproxEqAbs(@as(f32, (3 + 3 + 4 + 3 + 1.5 - 2 + 2)) / denom, x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, (12 + 4 + 16 + 36 - 12 + 8 + 2)) / denom, x[1], 1e-5);
    try std.testing.expectEqualSlices(f32, &.{ 2, 3, 8, 12 }, &hist);
    x = .{ 5, 16 };
    wk_host_residual_short_conv(&x, &hist, &w, null, 2, 3, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 11), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 48), x[1], 1e-5);
}
test "相对注意力包含 sink、距离补零和滑窗回绕" {
    var out: [2]f32 = undefined;
    var scores: [2]f32 = undefined;
    wk_host_gated_relative_attention(&out, &.{ 0, 0 }, &.{ 1, 2 }, &.{ 6, 12 }, &.{ 1, 2 }, &.{1}, &.{ 0, 0 }, &.{ 0, 0 }, 2, 2, 2, 1, 1, 1, 1, &scores);
    for (out, [_]f32{ 1, 2 }) |v, r| {
        const p = @exp(r);
        try std.testing.expectApproxEqAbs((6 * p + 12) / (p + 2) / 2, v, 1e-5);
    }
}
test "深度混合与门控、专家选择偏置及 SiTU" {
    var normalized: [2]f32 = undefined;
    wk_host_rms_norm(&normalized, &.{ 3, 4 }, &.{ 1, 2 }, 2, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 8) / @sqrt(@as(f32, 12.5)), normalized[1], 1e-5);
    var scores: [2]f32 = undefined;
    const states = [_][*]const f32{ &.{ 1, 0 }, &.{ 0, 2 } };
    var mix: [2]f32 = undefined;
    wk_host_softmax_mix(&mix, &states, 2, &.{ 1, 0 }, 2, &scores);
    const p = @exp(1 / @sqrt(@as(f32, 2)));
    try std.testing.expectApproxEqAbs(p / (1 + p), mix[0], 1e-5);
    var control = [_]f32{ 2, 3 };
    wk_host_tanh_gated_update(&control, &.{ 3, 4 }, &.{ 0.5, 0 }, &.{ 0, 0.5 }, 2);
    try std.testing.expectApproxEqAbs(2 + 3 * std.math.tanh(@as(f32, 0.5)), control[0], 1e-5);
    var clip = [_]f32{ 3, 2 };
    wk_host_clip_head_norm(&clip, &.{ 1, 2 }, 2, 1, 2, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), clip[1], 1e-5);
    var logits = [_]f32{ 0, 1, 2 };
    var ids: [2]c_int = undefined;
    var weights: [2]f32 = undefined;
    wk_host_sigmoid_topk(&logits, &.{ 4, 0, 0 }, 3, 2, &ids, &weights, 8);
    try std.testing.expectEqualSlices(c_int, &.{ 0, 2 }, &ids);
    try std.testing.expectApproxEqAbs(@as(f32, 4) / (0.5 + 1 / (1 + @exp(@as(f32, -2)))), weights[0], 1e-5);
    var pair = [_]f32{ 2, 3 };
    wk_host_situ(&pair, &pair, 1, 0.5, 4, 25);
    const expected = 4 * std.math.tanh(@as(f32, 0.25)) / (1 + @exp(@as(f32, -1))) * 25 * std.math.tanh(@as(f32, 1.5 / 25.0));
    try std.testing.expectApproxEqAbs(expected, pair[0], 1e-5);
    wk_host_axpy(&pair, &.{ 2, 2 }, 2, 0.5);
    wk_host_softcap(&pair, 2, 3);
    try std.testing.expectApproxEqAbs(3 * std.math.tanh((expected + 1) / 3), pair[0], 1e-5);
}

pub extern fn wk_host_rope_neox([*]f32, c_int, c_int, c_int, f32) void;
pub extern fn wk_host_block_attention([*]f32, [*]const f32, [*]const f32, [*]const f32, c_int, [*]const f32, [*]const f32, c_int, c_int, c_int, c_int, [*]f32) void;
pub extern fn wk_host_swiglu([*]f32, [*]const f32, c_int) void;
pub extern fn wk_host_gated_state([*]f32, [*]f32, [*]const f32, c_int) void;

test "双向块与上下文共享归一化及门控状态对拍" {
    var x = [_]f32{ 1, 2, 3, 4 };
    wk_host_rope_neox(&x, 1, 4, 1, 10000);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1)) - 3 * @sin(@as(f32, 1)), x[0], 1e-6);
    try std.testing.expectApproxEqAbs(2 * @sin(@as(f32, 0.01)) + 4 * @cos(@as(f32, 0.01)), x[3], 1e-6);
    var out: [2]f32 = undefined;
    var scores: [3]f32 = undefined;
    wk_host_block_attention(&out, &.{ 0, 0 }, &.{ 9, 1 }, &.{ 1, 2 }, 1, &.{ 0, 1, 1, 0 }, &.{ 4, 5, 7, 8 }, 2, 1, 1, 2, &scores);
    try std.testing.expectApproxEqAbs(@as(f32, 4), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5), out[1], 1e-6);
    var state = [_]f32{2};
    var joint = [_]f32{ 1, 2, 3 };
    wk_host_gated_state(&state, &joint, &.{ -1, -2, -2 }, 1);
    try std.testing.expectEqual(@as(f32, 1), state[0]);
    try std.testing.expectApproxEqAbs(std.math.tanh(@as(f32, 1)), joint[2], 1e-6);
    wk_host_swiglu(&state, &.{3}, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 3) / (1 + @exp(@as(f32, -1))), state[0], 1e-6);
}

pub fn relativeAttention(a: std.mem.Allocator, pos: usize, cap: usize, kind: backend.KvType, rb: usize, width: usize, key: []const u8, value: []const u8, input: backend.relative_attention.Input) !void {
    const used = @min(pos + 1, cap);
    const keys = try a.alloc(f32, used * width);
    defer a.free(keys);
    const values = try a.alloc(f32, used * width);
    defer a.free(values);
    unpackKV(kind, key[0 .. used * rb], keys);
    unpackKV(kind, value[0 .. used * rb], values);
    const scores = try a.alloc(f32, used);
    defer a.free(scores);
    const heads = input.sink.len;
    const rd = input.rel.len / heads;
    wk_host_gated_relative_attention(input.out.ptr, input.q.ptr, keys.ptr, values.ptr, input.rel.ptr, input.bias.ptr, input.sink.ptr, input.gate.ptr, @intCast(pos), @intCast(cap), @intCast(heads), @intCast(input.kv), @intCast(width / input.kv), @intCast(rd), @intCast(input.bias.len / rd), scores.ptr);
}

test "循环门控在饱和区和零点附近匹配标量 tanh" {
    var x: [1025]f32 = undefined;
    var msg: [x.len]f32 = undefined;
    var gain: [x.len]f32 = undefined;
    var forget: [x.len]f32 = undefined;
    var expected: [x.len]f32 = undefined;
    for (0..x.len) |i| {
        gain[i] = (@as(f32, @floatFromInt(i)) - 512) / 32;
        forget[i] = gain[i] * -0.75;
        msg[i] = @sin(gain[i]);
        x[i] = @cos(gain[i]);
        expected[i] = (1 - std.math.tanh(forget[i])) * x[i] + std.math.tanh(gain[i]) * msg[i];
    }
    wk_host_tanh_gated_update(&x, &msg, &gain, &forget, x.len);
    for (x, expected) |actual, want| try std.testing.expectApproxEqAbs(want, actual, 5e-7);
}

test "四 tap 短卷积按头复用动态系数并更新每个通道的历史" {
    const weights = [_]f32{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4 };
    const dynamic = [_]f32{ 4, 3, 2, 1, -2, -1, 0, 1 };
    for ([_]bool{ false, true }) |use_dyn| {
        var x = [_]f32{ 4, 5, 6, 7 };
        var hist = [_]f32{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3 };
        const raw = x;
        wk_host_residual_short_conv(&x, &hist, &weights, if (use_dyn) &dynamic else null, 4, 4, 2);
        for (raw, 0..) |v, i| {
            var expected = v;
            for ([_]f32{ 1, 2, 3, v }, 0..) |sample, j| expected += sample * (weights[i * 4 + j] + if (use_dyn) dynamic[(i / 2) * 4 + 3 - j] else 0);
            try std.testing.expectApproxEqAbs(expected / @sqrt(@as(f32, if (use_dyn) 9 else 5)), x[i], 2e-5);
            try std.testing.expectEqualSlices(f32, &.{ 2, 3, v }, hist[3 * i ..][0..3]);
        }
    }
}

pub extern fn wk_host_lora_apply_f32(out: [*]f32, x: [*]const f32, a: [*]const f32, b: [*]const f32, tokens: c_int, in_dim: c_int, out_dim: c_int, rank: c_int, scale: f32, x_stride: c_int, out_stride: c_int, h: [*]f32) void;

test "LoRA 旁路 f32 与标量参照对拍（单 token、多 token 与跨步布局）" {
    const in_dim = 5;
    const out_dim = 3;
    const rank = 2;
    const tokens = 3;
    const x_stride = 7;
    const out_stride = 5;
    var x: [tokens * x_stride]f32 = @splat(0);
    var out: [tokens * out_stride]f32 = @splat(0);
    var a: [rank * in_dim]f32 = @splat(0);
    var b: [out_dim * rank]f32 = @splat(0);
    var h: [rank]f32 = undefined;
    for (0..(tokens * x_stride)) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 0.5;
    for (0..(tokens * out_stride)) |i| out[i] = @cos(@as(f32, @floatFromInt(i)) * 0.21) * 0.25;
    for (0..(rank * in_dim)) |i| a[i] = @cos(@as(f32, @floatFromInt(i + 1)) * 0.53) * 0.4;
    for (0..(out_dim * rank)) |i| b[i] = @sin(@as(f32, @floatFromInt(i + 2)) * 0.29) * 0.6;
    const initial = out;
    const scale: f32 = 0.75;
    wk_host_lora_apply_f32(&out, &x, &a, &b, tokens, in_dim, out_dim, rank, scale, x_stride, out_stride, &h);
    for (0..tokens) |t| {
        for (0..out_dim) |o| {
            var acc: f32 = 0;
            for (0..rank) |r| {
                var dot: f32 = 0;
                for (0..in_dim) |i| dot += x[t * x_stride + i] * a[r * in_dim + i];
                acc += dot * b[o * rank + r];
            }
            try std.testing.expectApproxEqAbs(initial[t * out_stride + o] + scale * acc, out[t * out_stride + o], 2e-6);
        }
        // 跨距之外的列必须保持不变。
        for (out_dim..out_stride) |pad| {
            try std.testing.expectEqual(initial[t * out_stride + pad], out[t * out_stride + pad]);
        }
    }
}
