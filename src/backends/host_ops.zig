const std = @import("std");
const backend = @import("../backend.zig");

pub extern fn q35_host_rms_norm([*]f32, [*]const f32, ?[*]const f32, c_int, f32) void;
pub extern fn q35_host_softmax_mix([*]f32, [*]const [*]const f32, c_int, [*]const f32, c_int, [*]f32) void;
pub extern fn q35_host_tanh_gated_update([*]f32, [*]const f32, [*]const f32, [*]const f32, c_int) void;
pub extern fn q35_host_residual_short_conv([*]f32, [*]f32, [*]const f32, ?[*]const f32, c_int, c_int, c_int) void;
pub extern fn q35_host_clip_head_norm([*]f32, ?[*]const f32, c_int, c_int, f32, f32) void;
pub extern fn q35_host_gated_relative_attention([*]f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, c_int, c_int, c_int, c_int, c_int, c_int, c_int, [*]f32) void;
pub extern fn q35_host_sigmoid_topk([*]f32, ?[*]const f32, c_int, c_int, [*]c_int, [*]f32, f32) void;
pub extern fn q35_host_situ([*]f32, c_int, f32, f32, f32) void;
pub extern fn q35_host_axpy([*]f32, [*]const f32, c_int, f32) void;
pub extern fn q35_host_softcap([*]f32, c_int, f32) void;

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
    q35_host_residual_short_conv(&x, &hist, &w, &dyn, 2, 3, 2);
    const denom = @sqrt(@as(f32, 7));
    try std.testing.expectApproxEqAbs(@as(f32, (3 + 3 + 4 + 3 + 1.5 - 2 + 2)) / denom, x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, (12 + 4 + 16 + 36 - 12 + 8 + 2)) / denom, x[1], 1e-5);
    try std.testing.expectEqualSlices(f32, &.{ 2, 3, 8, 12 }, &hist);
    x = .{ 5, 16 };
    q35_host_residual_short_conv(&x, &hist, &w, null, 2, 3, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 11), x[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 48), x[1], 1e-5);
}
test "相对注意力包含 sink、距离补零和滑窗回绕" {
    var out: [2]f32 = undefined;
    var scores: [2]f32 = undefined;
    q35_host_gated_relative_attention(&out, &.{ 0, 0 }, &.{ 1, 2 }, &.{ 6, 12 }, &.{ 1, 2 }, &.{1}, &.{ 0, 0 }, &.{ 0, 0 }, 2, 2, 2, 1, 1, 1, 1, &scores);
    for (out, [_]f32{ 1, 2 }) |v, r| {
        const p = @exp(r);
        try std.testing.expectApproxEqAbs((6 * p + 12) / (p + 2) / 2, v, 1e-5);
    }
}
test "深度混合与门控、专家选择偏置及 SiTU" {
    var normalized: [2]f32 = undefined;
    q35_host_rms_norm(&normalized, &.{ 3, 4 }, &.{ 1, 2 }, 2, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 8) / @sqrt(@as(f32, 12.5)), normalized[1], 1e-5);
    var scores: [2]f32 = undefined;
    const states = [_][*]const f32{ &.{ 1, 0 }, &.{ 0, 2 } };
    var mix: [2]f32 = undefined;
    q35_host_softmax_mix(&mix, &states, 2, &.{ 1, 0 }, 2, &scores);
    const p = @exp(1 / @sqrt(@as(f32, 2)));
    try std.testing.expectApproxEqAbs(p / (1 + p), mix[0], 1e-5);
    var control = [_]f32{ 2, 3 };
    q35_host_tanh_gated_update(&control, &.{ 3, 4 }, &.{ 0.5, 0 }, &.{ 0, 0.5 }, 2);
    try std.testing.expectApproxEqAbs(2 + 3 * std.math.tanh(@as(f32, 0.5)), control[0], 1e-5);
    var clip = [_]f32{ 3, 2 };
    q35_host_clip_head_norm(&clip, &.{ 1, 2 }, 2, 1, 2, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), clip[1], 1e-5);
    var logits = [_]f32{ 0, 1, 2 };
    var ids: [2]c_int = undefined;
    var weights: [2]f32 = undefined;
    q35_host_sigmoid_topk(&logits, &.{ 4, 0, 0 }, 3, 2, &ids, &weights, 8);
    try std.testing.expectEqualSlices(c_int, &.{ 0, 2 }, &ids);
    try std.testing.expectApproxEqAbs(@as(f32, 4) / (0.5 + 1 / (1 + @exp(@as(f32, -2)))), weights[0], 1e-5);
    var pair = [_]f32{ 2, 3 };
    q35_host_situ(&pair, 1, 0.5, 4, 25);
    const expected = 4 * std.math.tanh(@as(f32, 0.25)) / (1 + @exp(@as(f32, -1))) * 25 * std.math.tanh(@as(f32, 1.5 / 25.0));
    try std.testing.expectApproxEqAbs(expected, pair[0], 1e-5);
    q35_host_axpy(&pair, &.{ 2, 2 }, 2, 0.5);
    q35_host_softcap(&pair, 2, 3);
    try std.testing.expectApproxEqAbs(3 * std.math.tanh((expected + 1) / 3), pair[0], 1e-5);
}
