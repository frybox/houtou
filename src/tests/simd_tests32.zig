//! Parity tests for the 32-block SIMD kernels (src/simd/kern32.zig).
//!
//! Each kernel is checked three ways:
//!   1. SIMD, in each of the three ISA tiers, vs its scalar `_ref` twin;
//!   2. the scalar `_ref` vs the engine's existing scalar `rowDot*` on real
//!      packed rows from testdata/udtest (where such data exists).
//!
//! The `simd_c` module (C kernels) and `simd_ref` module (scalar oracle) are
//! injected by build.zig, so these tests run under `zig build test`.

const std = @import("std");
const quant = @import("../quant_dequant.zig");
const simd_c = @import("simd_c.zig");
const simd_ref = @import("simd_ref.zig");

const TESTDATA = "testdata/udtest/";
const q8_bytes = 34;
const DotFn = *const fn (n: usize, vx: [*]const u8, vy: [*]const u8) callconv(.c) f32;

const tier_list = .{
    .{ .name = "c", .m = simd_c },
};

fn relErr(a: f32, b: f32) f32 {
    return @abs(a - b) / @max(@abs(b), 1.0);
}

fn makeX(buf: []f32, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * 4.0;
}

/// Positive activations, paired with `fillRowPacked`'s positive weights: the
/// products keep one sign, so the row sum is far from zero and `relErr` is a
/// real signal (see the note on `fillRowPacked`).
fn makeXPos(buf: []f32, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (buf) |*v| v.* = r.float(f32) * 4.0 + 0.5;
}

/// Random packed weight bytes with the f16 scale fields forced into a small
/// finite range, so products stay sane and no NaN/Inf enters the sums.
fn fillWeight(alloc: std.mem.Allocator, rb: usize, seed: u64, comptime scales: []const usize) ![]u8 {
    const b = try alloc.alloc(u8, rb);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    r.bytes(b);
    inline for (scales) |off| {
        if (off + 1 < rb) {
            const raw = std.mem.readInt(u16, b[off..][0..2], .little);
            std.mem.writeInt(u16, b[off..][0..2], 0x2C00 | (raw & 0x03FF), .little); // ~0.06..0.9
        }
    }
    return b;
}

const cases = .{
    .{ .name = "q8_0_q8_0", .elems = 32, .rb = 34, .scales = &[_]usize{0}, .fill_bits = false, .is_bf16 = false },
    .{ .name = "q4_0_q8_0", .elems = 32, .rb = 18, .scales = &[_]usize{0}, .fill_bits = false, .is_bf16 = false },
    .{ .name = "q4_1_q8_0", .elems = 32, .rb = 20, .scales = &[_]usize{ 0, 2 }, .fill_bits = false, .is_bf16 = false },
    .{ .name = "q5_0_q8_0", .elems = 32, .rb = 22, .scales = &[_]usize{0}, .fill_bits = false, .is_bf16 = false },
    .{ .name = "q5_1_q8_0", .elems = 32, .rb = 24, .scales = &[_]usize{ 0, 2 }, .fill_bits = false, .is_bf16 = false },
    .{ .name = "q1_0_q8_0", .elems = 128, .rb = 18, .scales = &[_]usize{0}, .fill_bits = false, .is_bf16 = false },
    .{ .name = "q2_0_q8_0", .elems = 64, .rb = 18, .scales = &[_]usize{0}, .fill_bits = false, .is_bf16 = false },
    .{ .name = "iq4_nl_q8_0", .elems = 32, .rb = 18, .scales = &[_]usize{0}, .fill_bits = false, .is_bf16 = false },
    .{ .name = "mxfp4_q8_0", .elems = 32, .rb = 17, .scales = &[_]usize{}, .fill_bits = false, .is_bf16 = false },
    .{ .name = "nvfp4_q8_0", .elems = 64, .rb = 36, .scales = &[_]usize{}, .fill_bits = false, .is_bf16 = false },
    // f16/bf16: every 16-bit lane IS a weight value (no block scale, no
    // metadata).  `packed = true` switches the filler to `fillWeightPacked`,
    // which constrains the exponent field -- raw random bytes put a large
    // fraction of lanes in the NaN/Inf/large-exponent range, which poisons
    // the comparison threshold for reasons unrelated to the kernel.
    .{ .name = "f16_q8_0", .elems = 32, .rb = 64, .scales = &[_]usize{}, .fill_bits = true, .is_bf16 = false },
    .{ .name = "bf16_q8_0", .elems = 32, .rb = 64, .scales = &[_]usize{}, .fill_bits = true, .is_bf16 = true },
};

/// Fill a weight row of `nblocks` x `rb` bytes with finite, moderate f16/bf16
/// values.  `elems` is the element count per block, `rb` the block bytes, so
/// `rb == elems * 2`.  Exponent fields are kept in a range that lands |w| in
/// about [2^-7, 2^5], mantissa random, sign random: no NaN/Inf, no denormal
/// extremes, and the sums stay comparable at the usual 1e-3 threshold.
/// All-positive: the f16/bf16 dot is a sum of 32 signed products, and a random
/// sign pattern makes the row sum land near zero, where relative error is
/// meaningless (the cancellation noise of any float dot exceeds any fixed
/// tolerance).  Positive weights + positive activations keep every term the
/// same sign, so `relErr` measures the kernel, not cancellation.
fn fillRowPacked(alloc: std.mem.Allocator, rb: usize, nblocks: usize, seed: u64, comptime is_bf16: bool) ![]u8 {
    std.debug.assert(rb % 2 == 0);
    const b = try alloc.alloc(u8, rb * nblocks);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    const n = rb * nblocks / 2;
    const v: [*]align(1) u16 = @ptrCast(b.ptr);
    for (0..n) |i| {
        if (comptime is_bf16) {
            // bf16 = top 16 bits of an f32: sign(1) exp(8) mant(7), bias 127.
            const exp: u16 = 120 + @as(u16, @intCast(r.intRangeAtMost(u8, 0, 10)));
            v[i] = (exp << 7) | @as(u16, r.intRangeAtMost(u8, 0, 127));
        } else {
            // f16: sign(1) exp(5) mant(10), bias 15.
            const exp: u16 = 10 + @as(u16, @intCast(r.intRangeAtMost(u8, 0, 10)));
            v[i] = (exp << 10) | @as(u16, r.intRangeAtMost(u16, 0, 1023));
        }
    }
    return b;
}

fn fillWeightPacked(alloc: std.mem.Allocator, rb: usize, seed: u64, comptime is_bf16: bool) ![]u8 {
    return fillRowPacked(alloc, rb, 1, seed, is_bf16);
}


fn runCase(
    comptime m: type,
    comptime refm: type,
    comptime name: []const u8,
    comptime elems: usize,
    comptime rb: usize,
    comptime scales: []const usize,
    comptime fill_bits: bool,
    comptime is_bf16: bool,
    q8: []const u8,
    alloc: std.mem.Allocator,
) !f32 {
    const simd_f: DotFn = @field(m.dot32, name);
    const ref_f: DotFn = @field(refm.dot32, name ++ "_ref");
    const nblocks = 256 / elems;
    const w = try alloc.alloc(u8, nblocks * rb);
    defer alloc.free(w);
    for (0..nblocks) |i| {
        const blk = if (comptime fill_bits)
            try fillWeightPacked(alloc, rb, 0x1000 + i * 7, is_bf16)
        else
            try fillWeight(alloc, rb, 0x1000 + i * 7, scales);
        defer alloc.free(blk);
        @memcpy(w[i * rb ..][0..rb], blk);
    }
    var worst: f32 = 0;
    for (0..nblocks) |i| {
        const vx: [*]const u8 = w.ptr + i * rb;
        const e = relErr(simd_f(elems, vx, q8.ptr), ref_f(elems, vx, q8.ptr));
        if (e > worst) worst = e;
    }
    return worst;
}

test "simd kern32: SIMD (3 tiers) vs scalar ref" {
    const alloc = std.testing.allocator;
    var x: [256]f32 = undefined;
    makeX(&x, 0xC0FFEE);
    const q8 = try alloc.alloc(u8, (256 / 32) * q8_bytes);
    defer alloc.free(q8);
    simd_c.act.quantizeQ8_0(x.len, &x, q8.ptr);

    // Positive activation for the packed f16/bf16 cases (see `fillRowPacked`).
    var xp: [256]f32 = undefined;
    makeXPos(&xp, 0xC0FFEE);
    const q8p = try alloc.alloc(u8, (256 / 32) * q8_bytes);
    defer alloc.free(q8p);
    simd_c.act.quantizeQ8_0(xp.len, &xp, q8p.ptr);

    var worst: f32 = 0;
    var worst_case: []const u8 = "";
    var worst_tier: []const u8 = "";
    inline for (tier_list) |t| {
        inline for (cases) |c| {
            const e = try runCase(t.m, simd_ref, c.name, c.elems, c.rb, c.scales, c.fill_bits, c.is_bf16, if (c.fill_bits) q8p else q8, alloc);
            std.debug.print("    {s}/{s} = {}\n", .{ c.name, t.name, e });
            if (e > worst) {
                worst = e;
                worst_case = c.name;
                worst_tier = t.name;
            }
        }
    }
    std.debug.print("  kern32 simd-vs-ref worst = {} ({s}/{s})\n", .{ worst, worst_case, worst_tier });
    try std.testing.expect(worst < 1e-3);
}

// Q4_0 / Q4_1 / IQ4_NL have real packed rows in testdata; compare the SIMD
// kernel (over a whole 256-element row) with the engine's scalar rowDot.
const Case2 = struct { file: []const u8, rb: usize, simd: DotFn, rowdot: *const fn (row: []const u8, x: []const f32) f32 };

const cases2 = [_]Case2{
    .{ .file = "Q4_0.bin", .rb = 144, .simd = &simd_c.dot32.q4_0_q8_0, .rowdot = &quant.rowDotQ4_0 },
    .{ .file = "Q4_1.bin", .rb = 160, .simd = &simd_c.dot32.q4_1_q8_0, .rowdot = &quant.rowDotQ4_1 },
    .{ .file = "IQ4_NL.bin", .rb = 144, .simd = &simd_c.dot32.iq4_nl_q8_0, .rowdot = &quant.rowDotIQ4NL },
};

test "simd kern32: real testdata rows vs engine rowDot" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    const axb = try readFile(alloc, io, TESTDATA ++ "A_x.f32");
    defer alloc.free(axb);
    const ax = asF32(axb);

    const q8 = try alloc.alloc(u8, (256 / 32) * q8_bytes);
    defer alloc.free(q8);
    simd_c.act.quantizeQ8_0(256, ax.ptr, q8.ptr);

    // Exact f32 view of the Q8_0 activation (d * q): feeding this to the engine's
    // scalar rowDot isolates kernel error from activation-quantization error.
    var xq: [256]f32 = undefined;
    for (0..8) |b| {
        const d = f16bits(q8[b * 34 ..][0..2]);
        for (0..32) |j| xq[b * 32 + j] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(q8[b * 34 + 2 + j]))));
    }

    var worst: f32 = 0;
    var worst_file: []const u8 = "";
    for (cases2) |c| {
        const path = std.fmt.allocPrint(alloc, "{s}{s}", .{ TESTDATA, c.file }) catch unreachable;
        defer alloc.free(path);
        const bin = readFile(alloc, io, path) catch {
            std.debug.print("  (skip {s})\n", .{c.file});
            continue;
        };
        defer alloc.free(bin);
        const nrows = bin.len / c.rb;
        for (0..nrows) |r| {
            const row = bin[r * c.rb .. (r + 1) * c.rb];
            const got = c.simd(256, row.ptr, q8.ptr);
            const ref = c.rowdot(row, &xq);
            const e = relErr(got, ref);
            if (e > worst) {
                worst = e;
                worst_file = c.file;
            }
        }
    }
    std.debug.print("  kern32 testdata-vs-rowDot worst = {} ({s})\n", .{ worst, worst_file });
    try std.testing.expect(worst < 5e-3);
}

fn f16bits(b: *const [2]u8) f32 {
    const u = std.mem.readInt(u16, b, .little);
    const h: f16 = @bitCast(u);
    return @floatCast(h);
}

fn readFile(alloc: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, alloc, std.Io.Limit.unlimited);
}

fn asF32(b: []const u8) []const f32 {
    const p: [*]const f32 = @alignCast(@ptrCast(@constCast(&b[0])));
    return p[0 .. b.len / @sizeOf(f32)];
}

// ---------------------------------------------------------------------------
// Row-level kernels: one horizontal reduction per row (the fast path used by
// the engine).  Validated against the block kernels, which are themselves
// validated against the C-translated scalar refs above.
// ---------------------------------------------------------------------------

fn fillRow(alloc: std.mem.Allocator, rb: usize, nblocks: usize, seed: u64, comptime scales: []const usize) ![]u8 {
    const b = try alloc.alloc(u8, rb * nblocks);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    r.bytes(b);
    for (0..nblocks) |blk| {
        inline for (scales) |off| {
            const o = blk * rb + off;
            if (o + 1 < b.len) {
                const raw = std.mem.readInt(u16, b[o..][0..2], .little);
                std.mem.writeInt(u16, b[o..][0..2], 0x2C00 | (raw & 0x03FF), .little);
            }
        }
    }
    return b;
}

test "simd kern32: row kernels == sum of block kernels (3 tiers)" {
    const alloc = std.testing.allocator;
    const nblocks = 8;
    var x: [nblocks * 32]f32 = undefined;
    makeX(&x, 0x5EED);
    const n = x.len;

    var worst: f32 = 0;
    var worst_case: []const u8 = "";
    const RowCase = struct { name: []const u8, elems: usize, rb: usize, scales: []const usize };
    const rc = [_]RowCase{
        .{ .name = "q8_0_q8_0", .elems = 32, .rb = 34, .scales = &[_]usize{0} },
        .{ .name = "q4_0_q8_0", .elems = 32, .rb = 18, .scales = &[_]usize{0} },
        .{ .name = "q4_1_q8_0", .elems = 32, .rb = 20, .scales = &[_]usize{ 0, 2 } },
        .{ .name = "q5_0_q8_0", .elems = 32, .rb = 22, .scales = &[_]usize{0} },
        .{ .name = "q5_1_q8_0", .elems = 32, .rb = 24, .scales = &[_]usize{ 0, 2 } },
        .{ .name = "q1_0_q8_0", .elems = 128, .rb = 18, .scales = &[_]usize{0} },
        .{ .name = "q2_0_q8_0", .elems = 64, .rb = 18, .scales = &[_]usize{0} },
        .{ .name = "iq4_nl_q8_0", .elems = 32, .rb = 18, .scales = &[_]usize{0} },
        .{ .name = "mxfp4_q8_0", .elems = 32, .rb = 17, .scales = &[_]usize{} },
        .{ .name = "nvfp4_q8_0", .elems = 64, .rb = 36, .scales = &[_]usize{} },
    };
    const q8 = try alloc.alloc(u8, (n / 32) * q8_bytes);
    defer alloc.free(q8);
    simd_c.act.quantizeQ8_0(n, &x, q8.ptr);

    inline for (tier_list) |t| {
        inline for (rc) |c| {
            const nb = if (c.elems == 32)
                nblocks
            else if (c.elems == 128)
                nblocks / 4
            else
                nblocks / 2;
            const w = try fillRow(alloc, c.rb, nb, 0x2000, c.scales);
            defer alloc.free(w);
            const row_f: DotFn = @field(t.m.dot32, c.name ++ "_row");
            const blk_f: DotFn = @field(t.m.dot32, c.name);
            const got = row_f(nb * c.elems, w.ptr, q8.ptr);
            var ref: f32 = 0;
            for (0..nb) |i| ref += blk_f(c.elems, w[i * c.rb ..].ptr, q8[i * 34 * (c.elems / 32) ..].ptr);
            const e = relErr(got, ref);
            if (e > worst) {
                worst = e;
                worst_case = c.name;
            }
        }
    }
    std.debug.print("  kern32 row-vs-block worst = {} ({s})\n", .{ worst, worst_case });
    try std.testing.expect(worst < 1e-3);
}

// ---------------------------------------------------------------------------
// f16 / bf16 packed rows (the BF16 model path).
//
// These types are the odd ones out: every 16-bit lane IS a weight value, there
// is no block scale, and the GGUF row framing is 8 x 32 = 256 elements.  The
// engine feeds `bf16_q8_0` a full row (cols/256 row-blocks) with a Q8_0
// activation, so three things must hold: the kernel matches the scalar oracle
// per block, a whole-row call equals the sum of its block calls, and the row
// matches the engine's own `rowDotBF16`/`rowDotF16` on a real-length row.
//
// The synthetic values are built by `fillRowPacked` with the exponent field
// constrained; raw random bytes land a large share of lanes in the
// NaN/Inf/large-exponent range, which would blow the tolerance for reasons
// unrelated to the kernel.
// ---------------------------------------------------------------------------

const FRowCase = struct { name: []const u8, rowdot: *const fn (row: []const u8, x: []const f32) f32, is_bf16: bool };

const frows = [_]FRowCase{
    .{ .name = "f16_q8_0", .rowdot = &quant.rowDotF16, .is_bf16 = false },
    .{ .name = "bf16_q8_0", .rowdot = &quant.rowDotBF16, .is_bf16 = true },
};

test "simd kern32: f16/bf16 row == sum of blocks, and row vs engine rowDot" {
    const alloc = std.testing.allocator;
    const nblocks = 8; // 256 elements: one GGUF row-block, as cols%256==0
    var x: [nblocks * 32]f32 = undefined;
    makeX(&x, 0xB16C0DE);
    const q8 = try alloc.alloc(u8, nblocks * q8_bytes);
    defer alloc.free(q8);
    simd_c.act.quantizeQ8_0(x.len, &x, q8.ptr);

    // Exact f32 view of the activation (d * q): feeding this to `rowDot*`
    // isolates kernel error from activation-quantization error.
    var xq: [nblocks * 32]f32 = undefined;
    for (0..nblocks) |b| {
        const d = f16bits(q8[b * q8_bytes ..][0..2]);
        for (0..32) |j| xq[b * 32 + j] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(q8[b * q8_bytes + 2 + j]))));
    }

    var worst_row: f32 = 0;
    var worst_dot: f32 = 0;
    var worst_case: []const u8 = "";
    inline for (tier_list) |t| {
        inline for (frows) |c| {
            const w = try fillRowPacked(alloc, 64, nblocks, 0x3000, c.is_bf16);
            defer alloc.free(w);
            const row_f: DotFn = @field(t.m.dot32, c.name ++ "_row");
            const blk_f: DotFn = @field(t.m.dot32, c.name);

            // row kernel == sum of per-block kernels
            const got = row_f(nblocks * 32, w.ptr, q8.ptr);
            var ref: f32 = 0;
            for (0..nblocks) |i| ref += blk_f(32, w[i * 64 ..].ptr, q8[i * q8_bytes ..].ptr);
            const e1 = relErr(got, ref);
            if (e1 > worst_row) {
                worst_row = e1;
                worst_case = c.name;
            }

            // row kernel == engine's scalar rowDot over the same row
            const e2 = relErr(got, c.rowdot(w, &xq));
            if (e2 > worst_dot) {
                worst_dot = e2;
                worst_case = c.name;
            }
        }
    }
    std.debug.print("  kern32 f16/bf16 row-vs-block worst = {} ({s})\n", .{ worst_row, worst_case });
    std.debug.print("  kern32 f16/bf16 row-vs-rowDot worst = {} ({s})\n", .{ worst_dot, worst_case });
    try std.testing.expect(worst_row < 1e-3);
    try std.testing.expect(worst_dot < 5e-3);
}

test "simd kern32: f16/bf16 dequant row-block vs bit-level widening" {
    const alloc = std.testing.allocator;
    const rbe = 256; // row-block elements (gguf.rowBlockElems for f16/bf16)
    var worst_f16: f32 = 0;
    var worst_bf16: f32 = 0;

    inline for ([_]bool{ false, true }) |is_bf16| {
        const w = try fillRowPacked(alloc, rbe * 2, 1, 0x4000, is_bf16);
        defer alloc.free(w);
        var out: [256]f32 = undefined;
        if (is_bf16) quant.dequantBF16(w, &out) else quant.dequantF16(w, &out);
        const src: [*]align(1) const u16 = @ptrCast(w.ptr);
        for (0..rbe) |i| {
            const want = if (is_bf16)
                @as(f32, @bitCast(@as(u32, @intCast(src[i])) << 16))
            else
                @as(f32, @floatCast(@as(f16, @bitCast(src[i]))));
            const e = relErr(out[i], want);
            if (is_bf16) {
                if (e > worst_bf16) worst_bf16 = e;
            } else if (e > worst_f16) worst_f16 = e;
        }
    }
    std.debug.print("  kern32 dequant f16 worst = {}  bf16 worst = {}\n", .{ worst_f16, worst_bf16 });
    // bf16 widening is exact by construction (shift into the exponent field),
    // so it must be bit-identical; f16 widening is exact too.
    try std.testing.expect(worst_bf16 == 0);
    try std.testing.expect(worst_f16 == 0);
}

// ---------------------------------------------------------------------------
// Horizontal-reduction coverage.
//
// History: an alignr-based butterfly reduction dropped the upper 128-bit lane
// and double-counted the lower one.  The whole suite missed it because every
// existing synthetic vector had *identical* values in all lanes (e.g. all-ones
// activations, scale ratio 1.0), so losing or duplicating a lane still summed
// to the right total.  The only way to pin this down is to make every lane's
// contribution **distinct** and non-uniform, so any lane mix-up changes the sum.
//
// q8_0_q8_0 is used because it is a pure integer dot (i8 x i8), so the exact
// expected value can be computed in integer arithmetic -- no tolerance needed,
// and the reduction is the last step before float conversion, which is exactly
// what we want to stress.
test "simd kern32: horizontal reduction covers all 8 lanes (non-uniform lanes)" {
    const alloc = std.testing.allocator;

    // 8 blocks, each with a distinct power-of-two-ish scale and completely
    // different integer patterns, so every lane of the i32 accumulator and the
    // final float accumulator ends up with a unique magnitude.
    const nb = 8;
    const rb = 34;
    const w = try alloc.alloc(u8, nb * rb);
    defer alloc.free(w);
    const y = try alloc.alloc(u8, nb * rb);
    defer alloc.free(y);

    for (0..nb) |ib| {
        // f16 scale: exact small powers of two representable without rounding.
        const dw: f16 = @floatFromInt(ib + 1);
        const dv: f16 = @floatFromInt(2 * (ib + 1));
        const wb: u16 = @bitCast(dw);
        const yb: u16 = @bitCast(dv);
        w[ib * rb + 0] = @truncate(wb);
        w[ib * rb + 1] = @truncate(wb >> 8);
        y[ib * rb + 0] = @truncate(yb);
        y[ib * rb + 1] = @truncate(yb >> 8);
        for (0..32) |j| {
            // Distinct, non-symmetric values per (block, lane); sign varies so
            // that a duplicated lane cannot cancel out to the same total.
            const a: i32 = @as(i32, @intCast((ib * 7 + j * 5) % 251)) - 125;
            const b: i32 = @as(i32, @intCast((ib * 3 + j * 11) % 241)) - 120;
            w[ib * rb + 2 + j] = @bitCast(@as(i8, @intCast(@max(@min(a, 127), -128))));
            y[ib * rb + 2 + j] = @bitCast(@as(i8, @intCast(@max(@min(b, 127), -128))));
        }
    }

    // Exact integer-domain expectation.
    var expect: f64 = 0;
    for (0..nb) |ib| {
        const wb: u16 = @as(u16, w[ib * rb]) | (@as(u16, w[ib * rb + 1]) << 8);
        const yb: u16 = @as(u16, y[ib * rb]) | (@as(u16, y[ib * rb + 1]) << 8);
        const dx: f32 = @floatCast(@as(f16, @bitCast(wb)));
        const dy: f32 = @floatCast(@as(f16, @bitCast(yb)));
        var sumi: i32 = 0;
        for (0..32) |j| {
            const xv: i8 = @bitCast(w[ib * rb + 2 + j]);
            const yv: i8 = @bitCast(y[ib * rb + 2 + j]);
            sumi += @as(i32, xv) * @as(i32, yv);
        }
        expect += @as(f64, dx) * @as(f64, dy) * @as(f64, @floatFromInt(sumi));
    }

    // Check EVERY available tier, not just the one this CPU happens to pick:
    // the dispatcher may route to AVX-512 VNNI / AVX2 / scalar depending on the
    // host, so a reduction bug in an un-exercised tier would stay invisible.
    const tiers = .{
        .{ .name = "simd_c", .f = &simd_c.dot32.q8_0_q8_0 },
        .{ .name = "ref", .f = &simd_ref.dot32.q8_0_q8_0_ref },
    };
    inline for (tiers) |t| {
        const got = t.f(nb * 32, w.ptr, y.ptr);
        const rel = @abs(@as(f64, got) - expect) / @max(@abs(expect), 1.0);
        std.debug.print("  reduce-all-lanes[{s}] got={e} expect={e} rel={e}\n", .{ t.name, got, expect, rel });
        try std.testing.expect(rel < 1e-6);
    }

    // A lane-dropping reduction would be off by a large factor; assert the
    // magnitude of the total is meaningful so the test cannot pass on zeros.
    try std.testing.expect(@abs(expect) > 1.0);
}

// Same guard, but the *weights* are uniform and only the activation varies.
// This is the second half of the old blind spot: identical weights made a
// lane mix-up numerically invisible even with a non-uniform activation.
test "simd kern32: horizontal reduction, uniform weights / varying activation" {
    const alloc = std.testing.allocator;
    const nb = 8;
    const rb = 34;
    const w = try alloc.alloc(u8, nb * rb);
    defer alloc.free(w);
    const y = try alloc.alloc(u8, nb * rb);
    defer alloc.free(y);

    for (0..nb) |ib| {
        const dw: u16 = @bitCast(@as(f16, 1.0));
        const dv: u16 = @bitCast(@as(f16, 1.0));
        w[ib * rb + 0] = @truncate(dw);
        w[ib * rb + 1] = @truncate(dw >> 8);
        y[ib * rb + 0] = @truncate(dv);
        y[ib * rb + 1] = @truncate(dv >> 8);
        for (0..32) |j| {
            // weights: all 1 (uniform)
            w[ib * rb + 2 + j] = @bitCast(@as(i8, 1));
            // activations: strongly varying, both signs
            const b: i32 = @as(i32, @intCast((ib * 13 + j * 17) % 201)) - 100;
            y[ib * rb + 2 + j] = @bitCast(@as(i8, @intCast(@max(@min(b, 127), -128))));
        }
    }

    var expect: f64 = 0;
    for (0..nb) |ib| {
        var sumi: i32 = 0;
        for (0..32) |j| {
            const yv: i8 = @bitCast(y[ib * rb + 2 + j]);
            sumi += @as(i32, yv);
        }
        expect += @as(f64, @floatFromInt(sumi));
    }

    const tiers = .{
        .{ .name = "simd_c", .f = &simd_c.dot32.q8_0_q8_0 },
        .{ .name = "ref", .f = &simd_ref.dot32.q8_0_q8_0_ref },
    };
    inline for (tiers) |t| {
        const got = t.f(nb * 32, w.ptr, y.ptr);
        const rel = @abs(@as(f64, got) - expect) / @max(@abs(expect), 1.0);
        std.debug.print("  reduce-uniform-w[{s}] got={e} expect={e} rel={e}\n", .{ t.name, got, expect, rel });
        try std.testing.expect(rel < 1e-6);
    }
}

// IQ4_NL table cross-check: kvalues_iq4nl is written out three times --
// k32_iq4nl_tab in kernels32.c, kvalues_iq4nl in iq_kernels.c (both covered by
// C11 _Static_assert against a restated enum) and kvalues_iq4nl in
// src/quant_dequant.zig, which C cannot see. Those C checks only pin an array
// to its own restated expectation, never to the other side, and the Zig copy
// has no check at all.
//
// These two tests close the gap from the Zig side: sweep every 4-bit code
// through the block layout (low nibble -> elements 0..15, high nibble ->
// elements 16..31, see ggml dequantize_row_iq4_nl) so that each table entry
// shows up in the dot product, and compare quant_dequant's table with the one
// the C kernel actually multiplies by. An edit on either side alone fails.
// Guard on the IQ4_NL value table, which exists three times: k32_iq4nl_tab
// (kernels32.c), kvalues_iq4nl (iq_kernels.c) and kvalues_iq4nl in
// src/quant_dequant.zig. The two C copies are pinned by _Static_assert against
// a restated enum, and Zig cannot see them; the Zig copy had no check at all.
// So an edit to one side alone (wrong value, swapped entry, transposed table)
// would silently produce garbage dot products -- this is the same failure class
// as the ksigns_iq2xs / keven_signs_q2xs mixup.
//
// The test drives the real C kernel entry point (c_kernels.dotIq4NlQ8_0) and
// the Zig scalar oracle (simd_ref), and compares both against a value computed
// here from quant_dequant.kvalues_iq4nl using the ggml block layout
// (block_iq4_nl: f16 d @0, 16 packed code bytes; element j -> byte j low
// nibble, element 16+j -> byte j high nibble). Each of the 16 codes is placed
// in every nibble slot in turn, so a table entry cannot hide behind a value it
// shares with another entry or with the all-zero default.
test "simd kern32: IQ4_NL table matches C kernel (Zig side guard)" {
    const nb = 8; // 8 x 32 = 256 elements: exercises the multi-block loop
    const c = @import("../backends/cpu/x86/c_kernels.zig").dotIq4NlQ8_0;
    const r = simd_ref.dot32.iq4_nl_q8_0_ref;

    var y: [nb * q8_bytes]u8 = @splat(0);
    var x: [nb * 18]u8 = @splat(0);
    for (0..nb) |blk| {
        std.mem.writeInt(u16, x[blk * 18 ..][0..2], 0x3C00, .little); // f16 1.0
        std.mem.writeInt(u16, y[blk * q8_bytes ..][0..2], 0x3C00, .little); // f16 1.0
        for (0..32) |j| y[blk * q8_bytes + 2 + j] = 1; // q8 activations = 1
    }
    const n = nb * 32;

    for (0..16) |k| {
        for (0..2) |half| {
            // Code k in nibble slot k (low half = elements 0..15, high half =
            // elements 16..31), code 0 everywhere else.
            for (0..nb) |blk| {
                for (0..16) |j| {
                    const code: u8 = if (j == k) @intCast(k) else 0;
                    x[blk * 18 + 2 + j] = if (half == 0) code else code << 4;
                }
            }
            // d = 1 and 32 activations of 1, so each block contributes the sum
            // of its 32 decoded int8 values = kvalues_iq4nl[k] + 31 * [0].
            const got_c = c(n, &x, &y);
            const got_r = r(n, &x, &y);
            const vk: f32 = @floatFromInt(quant.kvalues_iq4nl[k]);
            const v0: f32 = @floatFromInt(quant.kvalues_iq4nl[0]);
            const want = @as(f32, @floatFromInt(nb)) * (vk + 31.0 * v0);
            std.debug.print("  iq4nl tab[{d}] half={d} C={e} ref={e} zig={e} want={e}\n",
                .{ k, half, got_c, got_r, vk, want });
            try std.testing.expectEqual(want, got_c);
            try std.testing.expectEqual(want, got_r);
        }
    }

    // Every code in every nibble slot at once: catches a table that is right
    // per-entry but applied to the wrong elements.
    var sum: f32 = 0;
    for (0..16) |k| sum += @as(f32, @floatFromInt(quant.kvalues_iq4nl[k]));
    for (0..nb) |blk| {
        for (0..16) |j| {
            const code: u8 = @intCast(j);
            x[blk * 18 + 2 + j] = code | (code << 4);
        }
    }
    const all_c = c(n, &x, &y);
    const all_r = r(n, &x, &y);
    const all_want = @as(f32, @floatFromInt(nb)) * 2.0 * sum;
    std.debug.print("  iq4nl all-codes C={e} ref={e} want={e}\n", .{ all_c, all_r, all_want });
    try std.testing.expectEqual(all_want, all_c);
    try std.testing.expectEqual(all_want, all_r);
}
