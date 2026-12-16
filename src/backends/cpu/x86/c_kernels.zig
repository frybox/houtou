//! Zig wrapper for C IQ quantization kernels.
//!
//! This module provides a Zig interface to the C-optimized SIMD kernels
//! ported from llama.cpp. The C implementation uses AVX2 intrinsics
//! for maximum performance on x86-64 CPUs.

const std = @import("std");

// C function declarations (probes come from src/backends/cpu/x86/cpu_caps.c,
// the single source of truth for x86 feature detection — do not cpuid in Zig)
extern fn cpu_has_avx2() c_int;
extern fn cpu_has_avx512f() c_int;
extern fn cpu_has_avx512bw() c_int;
extern fn cpu_has_avx512vl() c_int;
extern fn cpu_has_avx512dq() c_int;
extern fn cpu_has_avx512_vnni() c_int;
extern fn cpu_has_avx512_vbmi() c_int;
extern fn cpu_has_fma() c_int;
extern fn cpu_has_f16c() c_int;
extern fn cpu_has_ssse3() c_int;
extern fn cpu_get_features_string() [*:0]const u8;

// 256-element IQ dot-product kernels (Q8_K activation)
extern fn iq2_xxs_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn iq2_xs_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn iq2_s_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn iq2_s_q8_k_multi(n: c_int, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: c_int) void;
extern fn iq3_xxs_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn iq3_xxs_q8_k_multi(n: c_int, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: c_int) void;
extern fn iq3_xxs_q8_k_rows4(n: c_int, wbase: [*]const u8, stride: usize, x: [*]const u8, out: [*]f32) void;
extern fn iq3_s_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn iq3_s_q8_k_multi(n: c_int, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: c_int) void;
extern fn iq3_s_q8_k_rows4(n: c_int, wbase: [*]const u8, stride: usize, x: [*]const u8, out: [*]f32) void;
extern fn iq1_s_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn iq1_m_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn iq4_xs_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn iq4_xs_q8_k_multi(n: c_int, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: c_int) void;
// 主机预解码 IQ3（4-bit LUT）格式：解码器与点积。
extern fn iq3_dec_decode_xxs(src: *const anyopaque, dst: *anyopaque, blocks: c_int) void;
extern fn iq3_dec_decode_s(src: *const anyopaque, dst: *anyopaque, blocks: c_int) void;
extern fn iq3_dec_xxs_q8_k(n: c_int, w: *const anyopaque, act: *const anyopaque) f32;
extern fn iq3_dec_s_q8_k(n: c_int, w: *const anyopaque, act: *const anyopaque) f32;
extern fn iq3_dec_rows4(kind: c_int, n: c_int, wbase: *const anyopaque, stride: usize, act: *const anyopaque, out: [*]f32) void;

// 256-element K-quant dot-product kernels (Q8_K activation)
extern fn q2_k_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q3_k_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q4_k_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q4_k_q8_k_multi(n: c_int, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: c_int) void;
extern fn q5_k_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q6_k_q8_k(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;

// 32-element dot-product kernels
extern fn q4_0_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q4_1_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
pub extern fn dequant_iq4_nl_avx2(dst: [*]f32, src: [*]const u8, blocks: usize) void;
extern fn iq4_nl_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q8_0_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q5_0_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q5_1_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q1_0_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn q2_0_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn mxfp4_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn nvfp4_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn quantize_q8_0(n: c_int, x: ?*const anyopaque, out: ?*anyopaque) void;

// KV-cache row quantize/dequant (src/backends/cpu/x86/kv.c).  Row layouts are the
// weight layouts (f16: 2 B/elem; q8_0: 34 B / 32 elems, d + 32 i8; q4_0:
// 18 B / 32 elems, d + 16 packed nibbles, elem j low / elem 16+j high).
// The q8_0 quantize is quantize_q8_0 above — kv.c has no q8_0 copy.
extern fn wk_kv_quant_f16(n: c_int, x: ?*const anyopaque, out: ?*anyopaque) void;
extern fn wk_kv_quant_q4_0(n: c_int, x: ?*const anyopaque, out: ?*anyopaque) void;
extern fn wk_kv_dequant_f16(n: c_int, data: ?*const anyopaque, out: ?*anyopaque) void;
extern fn wk_kv_dequant_q8_0(n: c_int, data: ?*const anyopaque, out: ?*anyopaque) void;
extern fn wk_kv_dequant_q4_0(n: c_int, data: ?*const anyopaque, out: ?*anyopaque) void;

// f16 / bf16 weight rows x Q8_0 activation (--threads-independent 32-block dots,
// exact fp16 scaling: one f16 scale per row block, one per activation block)
extern fn f16_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn bf16_q8_0(n: c_int, vx: ?*const anyopaque, vy: ?*const anyopaque) f32;
extern fn quantize_q8_K(n: c_int, x: ?*const anyopaque, out: ?*anyopaque) void;

/// Probes, forwarded to the C single source of truth (cpu_caps.c). These are
/// the only Zig-visible entry points for x86 feature detection; the extern
/// declarations below live here so no other Zig file needs `extern fn cpuid`.
pub fn cpuHasAvx2() bool { return cpu_has_avx2() != 0; }
pub fn cpuHasAvx512f() bool { return cpu_has_avx512f() != 0; }
pub fn cpuHasAvx512bw() bool { return cpu_has_avx512bw() != 0; }
pub fn cpuHasAvx512vl() bool { return cpu_has_avx512vl() != 0; }
pub fn cpuHasAvx512dq() bool { return cpu_has_avx512dq() != 0; }
pub fn cpuHasAvx512Vnni() bool { return cpu_has_avx512_vnni() != 0; }
pub fn cpuHasAvx512Vbmi() bool { return cpu_has_avx512_vbmi() != 0; }
pub fn cpuHasFma() bool { return cpu_has_fma() != 0; }
pub fn cpuHasF16c() bool { return cpu_has_f16c() != 0; }
pub fn cpuHasSsse3() bool { return cpu_has_ssse3() != 0; }
pub fn featuresString() []const u8 { return std.mem.span(cpu_get_features_string()); }

/// CPU feature detection results
pub const CpuFeatures = struct {
    avx2: bool,
    avx512f: bool,
    avx512_vnni: bool,

    pub fn detect() CpuFeatures {
        return .{
            .avx2 = cpuHasAvx2(),
            .avx512f = cpuHasAvx512f(),
            .avx512_vnni = cpuHasAvx512Vnni(),
        };
    }

    pub fn format(_: CpuFeatures, writer: anytype) !void {
        try writer.print("{s}", .{featuresString()});
    }
};

/// Compute dot product of IQ2_XXS quantized vector with Q8_K quantized vector.
///
/// Parameters:
///   n: Number of elements (must be multiple of 256)
///   vx: Pointer to IQ2_XXS quantized data
///   vy: Pointer to Q8_K quantized data
///
/// Returns: The dot product as a float
pub fn dotIq2XxsQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq2_xxs_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of IQ2_XS quantized vector with Q8_K quantized vector.
pub fn dotIq2XsQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq2_xs_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of IQ2_S quantized vector with Q8_K quantized vector.
/// 多 token 共用 IQ2_S 权重行；调用方负责运行时 ISA 检查。
pub fn dotIq2SMulti(n: usize, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: usize) void {
    iq2_s_q8_k_multi(@intCast(n), vx, inputs, out, @intCast(count));
}
pub fn dotIq3XxsMulti(n: usize, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: usize) void {
    iq3_xxs_q8_k_multi(@intCast(n), vx, inputs, out, @intCast(count));
}
pub fn dotIq3SMulti(n: usize, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: usize) void {
    iq3_s_q8_k_multi(@intCast(n), vx, inputs, out, @intCast(count));
}
pub fn dotIq3XxsRows4(n: usize, wbase: [*]const u8, stride: usize, x: [*]const u8, out: [*]f32) void {
    iq3_xxs_q8_k_rows4(@intCast(n), wbase, stride, x, out);
}
pub fn dotIq3SRows4(n: usize, wbase: [*]const u8, stride: usize, x: [*]const u8, out: [*]f32) void {
    iq3_s_q8_k_rows4(@intCast(n), wbase, stride, x, out);
}
pub fn dotIq4XsMulti(n: usize, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: usize) void {
    iq4_xs_q8_k_multi(@intCast(n), vx, inputs, out, @intCast(count));
}
/// 预解码 IQ3 点积：kind 1 = IQ3_XXS LUT，2 = IQ3_S LUT。
pub fn dotIq3Dec(kind: u8, n: usize, vx: [*]const u8, act: [*]const u8) f32 {
    if (kind == 1) return iq3_dec_xxs_q8_k(@intCast(n), @ptrCast(vx), @ptrCast(act));
    return iq3_dec_s_q8_k(@intCast(n), @ptrCast(vx), @ptrCast(act));
}
pub fn dotIq3DecRows4(kind: u8, n: usize, wbase: [*]const u8, stride: usize, act: [*]const u8, out: [*]f32) void {
    iq3_dec_rows4(@intCast(kind), @intCast(n), @ptrCast(wbase), stride, @ptrCast(act), out);
}
pub fn decodeIq3Dec(kind: u8, src: []const u8, dst: []u8, blocks: usize) void {
    if (kind == 1)
        iq3_dec_decode_xxs(@ptrCast(src.ptr), @ptrCast(dst.ptr), @intCast(blocks))
    else
        iq3_dec_decode_s(@ptrCast(src.ptr), @ptrCast(dst.ptr), @intCast(blocks));
}
pub fn dotQ4KMulti(n: usize, vx: [*]const u8, inputs: [*]const [*]const u8, out: [*]f32, count: usize) void {
    q4_k_q8_k_multi(@intCast(n), vx, inputs, out, @intCast(count));
}

pub fn dotIq2SQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq2_s_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of IQ3_XXS quantized vector with Q8_K quantized vector.
pub fn dotIq3XxsQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq3_xxs_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of IQ3_S quantized vector with Q8_K quantized vector.
pub fn dotIq3SQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq3_s_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of IQ1_S quantized vector with Q8_K quantized vector.
pub fn dotIq1SQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq1_s_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of IQ1_M quantized vector with Q8_K quantized vector.
pub fn dotIq1MQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq1_m_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of IQ4_XS quantized vector with Q8_K quantized vector.
pub fn dotIq4XsQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq4_xs_q8_k(@intCast(n), vx, vy);
}

// 256-element K-quant dot-product kernels (Q8_K activation)

/// Compute dot product of Q2_K quantized vector with Q8_K quantized vector.
pub fn dotQ2KQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q2_k_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of Q3_K quantized vector with Q8_K quantized vector.
pub fn dotQ3KQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q3_k_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of Q4_K quantized vector with Q8_K quantized vector.
pub fn dotQ4KQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q4_k_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of Q5_K quantized vector with Q8_K quantized vector.
pub fn dotQ5KQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q5_k_q8_k(@intCast(n), vx, vy);
}

/// Compute dot product of Q6_K quantized vector with Q8_K quantized vector.
pub fn dotQ6KQ8K(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q6_k_q8_k(@intCast(n), vx, vy);
}

// 32-element dot-product kernels

/// Compute dot product of Q4_0 quantized vector with Q8_0 quantized vector.
pub fn dotQ4_0Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q4_0_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of Q4_1 quantized vector with Q8_0 quantized vector.
pub fn dotQ4_1Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q4_1_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of IQ4_NL quantized vector with Q8_0 quantized vector.
pub fn dotIq4NlQ8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return iq4_nl_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of Q8_0 quantized vector with Q8_0 quantized vector.
pub fn dotQ8_0Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q8_0_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of Q5_0 quantized vector with Q8_0 quantized vector.
pub fn dotQ5_0Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q5_0_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of Q5_1 quantized vector with Q8_0 quantized vector.
pub fn dotQ5_1Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q5_1_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of Q1_0 quantized vector with Q8_0 quantized vector.
pub fn dotQ1_0Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q1_0_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of Q2_0 quantized vector with Q8_0 quantized vector.
pub fn dotQ2_0Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return q2_0_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of MXFP4 quantized vector with Q8_0 quantized vector.
pub fn dotMxfp4Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return mxfp4_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of NVFP4 quantized vector with Q8_0 quantized vector.
pub fn dotNvfp4Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return nvfp4_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of an F16 weight row with a Q8_0 quantized vector.
/// vx = f16 weights (2 B/elem), vy = Q8_0 activation (34 B / 32 elems).
pub fn dotF16Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return f16_q8_0(@intCast(n), vx, vy);
}

/// Compute dot product of a BF16 weight row with a Q8_0 quantized vector.
/// vx = bf16 weights (2 B/elem), vy = Q8_0 activation (34 B / 32 elems).
pub fn dotBf16Q8_0(n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32 {
    return bf16_q8_0(@intCast(n), vx, vy);
}

/// Quantize float array to Q8_0 format.
pub fn quantizeQ8_0(n: usize, x: [*]const f32, out: [*]u8) callconv(.c) void {
    quantize_q8_0(@intCast(n), x, out);
}

/// Quantize float array to Q8_K format.
pub fn quantizeQ8_K(n: usize, x: [*]const f32, out: [*]u8) callconv(.c) void {
    quantize_q8_K(@intCast(n), x, out);
}

// KV-cache row quantize/dequant (src/backends/cpu/x86/kv.c).

/// f32 row -> f16 KV bytes (2 B/elem, round-to-nearest-even cast).
pub fn kvQuantF16(n: usize, x: [*]const f32, out: [*]u8) callconv(.c) void {
    wk_kv_quant_f16(@intCast(n), x, out);
}

/// f32 row -> q4_0 KV bytes (18 B / 32 elems, weight q4_0 layout).
pub fn kvQuantQ4_0(n: usize, x: [*]const f32, out: [*]u8) callconv(.c) void {
    wk_kv_quant_q4_0(@intCast(n), x, out);
}

/// f16 KV row bytes -> f32 (`n` elements).
pub fn kvDequantF16(n: usize, data: [*]const u8, out: [*]f32) callconv(.c) void {
    wk_kv_dequant_f16(@intCast(n), data, out);
}

/// q8_0 KV row bytes -> f32 (`n` elements; layout = weight q8_0).
pub fn kvDequantQ8_0(n: usize, data: [*]const u8, out: [*]f32) callconv(.c) void {
    wk_kv_dequant_q8_0(@intCast(n), data, out);
}

/// q4_0 KV row bytes -> f32 (`n` elements; layout = weight q4_0).
pub fn kvDequantQ4_0(n: usize, data: [*]const u8, out: [*]f32) callconv(.c) void {
    wk_kv_dequant_q4_0(@intCast(n), data, out);
}

// Test the C kernels
test "CPU feature detection" {
    const feats = CpuFeatures.detect();
    std.debug.print("CPU features: AVX2={}, AVX512F={}, AVX512_VNNI={}\n", .{
        feats.avx2, feats.avx512f, feats.avx512_vnni,
    });
}

test "iq3 decoded format parity (single + rows4)" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xD3C0DE);
    const rnd = prng.random();
    var x: [512]f32 = undefined;
    for (&x) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * 3.0;
    var q8k: [584]u8 align(4) = undefined;
    quantizeQ8_K(512, &x, &q8k);
    inline for (.{ .{ .kind = @as(u8, 1), .src_rb = 98, .dec_rb = 140 }, .{ .kind = @as(u8, 2), .src_rb = 110, .dec_rb = 140 } }) |cfg| {
        const nblocks = 4;
        const src_len = nblocks * cfg.src_rb;
        const src = try alloc.alloc(u8, 4 * src_len);
        defer alloc.free(src);
        rnd.bytes(src);
        for (0..4 * nblocks) |b| {
            src[b * cfg.src_rb + 0] = 0x00;
            src[b * cfg.src_rb + 1] = 0x3c;
        }
        const dec_len = nblocks * cfg.dec_rb;
        const dec = try alloc.alloc(u8, 4 * dec_len);
        defer alloc.free(dec);
        for (0..4) |r| decodeIq3Dec(cfg.kind, src[r * src_len ..][0..src_len], dec[r * dec_len ..][0..dec_len], nblocks);
        for (0..4) |r| {
            const old = if (cfg.kind == 1) iq3_xxs_q8_k(512, @ptrCast(src[r * src_len ..].ptr), @ptrCast(&q8k)) else iq3_s_q8_k(512, @ptrCast(src[r * src_len ..].ptr), @ptrCast(&q8k));
            const new = dotIq3Dec(cfg.kind, 512, dec[r * dec_len ..].ptr, &q8k);
            try std.testing.expectEqual(old, new);
        }
        var out4: [4]f32 = undefined;
        dotIq3DecRows4(cfg.kind, 512, dec.ptr, cfg.dec_rb * nblocks, &q8k, &out4);
        for (0..4) |r| {
            const one = dotIq3Dec(cfg.kind, 512, dec[r * dec_len ..].ptr, &q8k);
            try std.testing.expectEqual(one, out4[r]);
        }
    }
}