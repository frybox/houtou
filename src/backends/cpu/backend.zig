//! CPU backend.
//!
//! Everything the engine must not know about lives here: the ISA-tier
//! dispatcher, the C kernels (src/backends/cpu/x86 via simd_dispatch), the
//! quantized-activation scratch, the per-row dequantizer used by the
//! embedding lookup, and the matvec family.
//!
//! The matvec code below is the engine's original implementation moved here
//! verbatim.  It keeps its structure on purpose: one decision only (the
//! weight's activation block width, 32 vs 256 elements), both shapes calling
//! the C kernel once per row.

const std = @import("std");
const gguf = @import("../../gguf.zig");
const model_source = @import("../../model_source.zig");
const backend = @import("../../backend.zig");
const quant = @import("../../quant_dequant.zig");
const pool_mod = @import("pool.zig");
const simd = @import("x86/simd_dispatch.zig");
const simd_api = @import("x86/simd_api.zig");
const c_kernels = @import("x86/c_kernels.zig");

const LinearW = backend.LinearW;
const QuantRow = backend.QuantRow;
const Buf = backend.Buf;
const ew = @import("elementwise.zig");
const host_ops = @import("host_ops.zig");
const sampler = @import("../../sampler.zig");
const Io = std.Io;

pub const blockElemsOf = gguf.blockElems;
pub const blockElemBytes = gguf.blockBytes;

/// Activation family of a weight type: which activation block its matvec
/// consumes (Q8_0 = 34 B / 32 elems, Q8_K = 292 B / 256 elems).
///
/// This is NOT derivable from `gguf.blockElems` alone, and keying on it is a
/// live bug: BF16/F16 weights store ONE element per 2-byte block
/// (`blockLayout` = elems 1 / bytes 2) and are framed into 256-element GGUF
/// row-blocks, so `blockElems == 32` is false for them -- they fell into the
/// Q8_K branch, found no dot kernel there, and landed in `matvecQuantScalar`,
/// which reads ONE 2-byte "row" per 256-element activation window (garbage).
/// Their dot kernel is `bf16_q8_0` / `f16_q8_0` -- the Q8_0 family.  So the
/// family is stated explicitly here; the single source CPU and CUDA share.
pub const ActFamily = enum { q8_0, q8_k };
pub fn actFamily(ttype: gguf.TensorType) ActFamily {
    return switch (ttype) {
        // 2-byte unquantized weights: no block scale, decoded element-by-element
        // inside the dot, activated with Q8_0.
        .f16, .bf16 => .q8_0,
        // Q2_0 的 64 元素块跨两个 Q8_0 激活块（18 B 权重块 + 68 B 激活）。
        .q2_0 => .q8_0,
        else => if (blockElemsOf(ttype) == 32) .q8_0 else .q8_k,
    };
}

pub const q8_0_block_elems = gguf.blockElems(.q8_0);
pub const q8_0_block_bytes = gguf.blockBytes(.q8_0);

// ---------------------------------------------------------------------------
// Matvec-level profiling
//
// Kept next to the matvec code it instruments.  `prof` is flipped by main()
// from WUKONG_PROF; the engine still owns the coarse per-phase timers.
// ---------------------------------------------------------------------------

pub var prof = false;
pub var prof_io: Io = undefined;

pub const ProfEntry = struct { key: [64]u8 = undefined, klen: usize = 0, ns: f64 = 0, calls: usize = 0 };
pub var prof_entries: [64]ProfEntry = std.mem.zeroes([64]ProfEntry);
pub var prof_n: usize = 0;

fn profStart(key: []const u8) usize {
    const n = prof_n;
    for (0..n) |i| {
        if (prof_entries[i].klen == key.len and std.mem.eql(u8, prof_entries[i].key[0..prof_entries[i].klen], key))
            return i;
    }
    var e = &prof_entries[n];
    e.klen = @min(key.len, 64);
    @memcpy(e.key[0..e.klen], key[0..e.klen]);
    e.ns = 0;
    e.calls = 0;
    prof_n = n + 1;
    return n;
}

fn profEnd(idx: usize, ns: f64) void {
    prof_entries[idx].ns += ns;
    prof_entries[idx].calls += 1;
}

fn profNs(io: Io, t0: Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds));
}

/// Dump the per-(ttype, rows) matvec timings, heaviest first.
/// The thread pool's own call/timing counters (PROF-P line).
pub fn pool_profReport() void {
    pool_mod.profReport();
}

pub fn profReportMatvec() void {
    var idx: [64]usize = undefined;
    for (0..prof_n) |i| idx[i] = i;
    for (0..prof_n) |i| {
        var best = i;
        for (i + 1..prof_n) |j| {
            if (prof_entries[idx[j]].ns > prof_entries[idx[best]].ns) best = j;
        }
        const t = idx[i];
        idx[i] = idx[best];
        idx[best] = t;
    }
    for (0..prof_n) |i| {
        const e = &prof_entries[idx[i]];
        std.debug.print("PROF-M {s} calls={d} ms={d:.2}\n", .{ e.key[0..e.klen], e.calls, e.ns / 1e6 });
    }
}

// ---------------------------------------------------------------------------
// Scratch sizing
// ---------------------------------------------------------------------------

/// Bytes the Q8_0 activation scratch must hold for an input of `cols`
/// elements (34 B per 32 elements), rounded up to whole blocks.
pub fn q8ScratchBytes(cols: usize) usize {
    return (cols + q8_0_block_elems - 1) / q8_0_block_elems * q8_0_block_bytes;
}

/// Bytes the Q8_K activation scratch must hold for an input of `cols`
/// elements (292 B per 256): f32 scale + 256 x i8 + 16 x i16 bsums.
pub fn q8kScratchBytes(cols: usize) usize {
    const be = gguf.blockElems(.q8_k);
    return (cols + be - 1) / be * gguf.blockBytes(.q8_k);
}

/// Guard the Q8_0 activation scratch against the widest matvec input.
pub fn checkQ8Scratch(scratch: []const u8, cols: usize) !void {
    if (scratch.len < q8ScratchBytes(cols)) return error.Q8ScratchTooSmall;
}

// ---------------------------------------------------------------------------
// Scalar fallback: Zig rowDot for types with no C dot kernel
// ---------------------------------------------------------------------------

fn rowDotFor(ttype: gguf.TensorType) ?*const fn (row: []const u8, x: []const f32) f32 {
    return switch (ttype) {
        .q4_k => &quant.rowDotQ4K,
        .q5_k => &quant.rowDotQ5K,
        .q6_k => &quant.rowDotQ6K,
        .q3_k => &quant.rowDotQ3K,
        .q2_k => &quant.rowDotQ2K,
        .iq4_xs => &quant.rowDotIQ4XS,
        .iq4_nl => &quant.rowDotIQ4NL,
        .iq3_s => &quant.rowDotIQ3S,
        .iq3_xxs => &quant.rowDotIQ3XXS,
        .iq2_s => &quant.rowDotIQ2S,
        .iq2_xxs => &quant.rowDotIQ2XXS,
        .iq2_xs => &quant.rowDotIQ2XS,
        .iq1_s => &quant.rowDotIQ1S,
        .iq1_m => &quant.rowDotIQ1M,
        .q4_0 => &quant.rowDotQ4_0,
        .q4_1 => &quant.rowDotQ4_1,
        .f16 => &quant.rowDotF16,
        .bf16 => &quant.rowDotBF16,
        else => null,
    };
}

fn matvecQuant(out: []f32, w: QuantRow, x: []const f32, q8k: []u8, q8: []u8, pool: ?*pool_mod.Pool) void {
    // f16/bf16: no activation quantization.  The dequant happens inside the C
    // dot element-by-element, so the activation stays the engine's f32 vector
    // and the row's sum is bit-identical to the materialized-f32 path.
    if (w.ttype == .f16 or w.ttype == .bf16) {
        matvecPacked(out, w, x, pool);
        return;
    }
    var pidx: usize = undefined;
    var pt0: Io.Clock.Timestamp = undefined;
    if (prof) {
        var kbuf: [64]u8 = undefined;
        const key = std.fmt.bufPrint(&kbuf, "{s}:{d}", .{ @tagName(w.ttype), w.rows }) catch "q?";
        pidx = profStart(key[0..@min(key.len, 64)]);
        pt0 = Io.Clock.Timestamp.now(prof_io, .awake);
        defer profEnd(pidx, profNs(prof_io, pt0));
    }
    const rows = w.rows;
    const bpr = w.blocks_per_row;
    // `blocks_per_row` counts the type's own row-blocks: 32 elements for
    // Q8_0, 256 for everything else (`QuantRow.rowBlockElems`).  The row
    // width is `bpr * rowBlockElems` (= bpr*256 for the 256-framed types)
    // -- NOT `bpr * blockElems()`, which for q4_0 (32-element blocks, 8 per
    // row-block) would give a 1/8-size row.
    const cols = w.cols();
    std.debug.assert(out.len == rows and x.len >= cols);
    // Activation family: Q8_0 (32-elem blocks) or Q8_K (256-elem blocks).
    // Explicit list, not `blockElems() == 32` -- see `actFamily`.
    const act_b32 = actFamily(w.ttype) == .q8_0;
    // `bpr` is always in row-blocks, and only q8_0 has 32-element row-blocks
    // (see `QuantRow.rowBlockElems`).  The framed 32-element-block types
    // (q4_0/q4_1/q5_*/iq4_nl/mxfp4...) still count 256-element row-blocks, so
    // they divide by 256 here exactly like the K/IQ types -- dividing by 32
    // would demand a bpr 8x too large and trip this assert on every Q4_0 row.
    std.debug.assert(bpr == cols / gguf.rowBlockElems(w.ttype));
    std.debug.assert(q8k.len >= q8kScratchBytes(cols));
    std.debug.assert(q8.len >= q8ScratchBytes(cols));

    if (act_b32) {
        // Q8_0 activation (34 B / 32 elems) + one 32-block row kernel per
        // row.  Q8_0 weights land here too: their activation quantizer and
        // dot call are exactly the family's, they are not special.
        const dot = switch (w.ttype) {
            .q8_0 => simd.d32row.q8_0_q8_0,
            .q4_0 => simd.d32row.q4_0_q8_0,
            .q4_1 => simd.d32row.q4_1_q8_0,
            .iq4_nl => simd.d32row.iq4_nl_q8_0,
            .q5_0 => simd.d32row.q5_0_q8_0,
            .q5_1 => simd.d32row.q5_1_q8_0,
            .q1_0 => simd.d32row.q1_0_q8_0,
            .q2_0 => simd.d32row.q2_0_q8_0,
            .mxfp4 => simd.d32row.mxfp4_q8_0,
            .nvfp4 => simd.d32row.nvfp4_q8_0,
            .f16 => simd.d32row.f16_q8_0,
            .bf16 => simd.d32row.bf16_q8_0,
            else => null,
        } orelse {
            // No C row dot for this 32-block type: Zig scalar rowDot
            // oracle (IQ types).  The .b32 shape is a bit-identity no-op
            // loop, so the assert would be wrong; return early below.
            matvecQuantScalar(out, w, x, cols, rows, bpr, pool);
            return;
        };
        simd.actQ8_0(cols, x.ptr, q8.ptr);
        pool_mod.parallel(pool, .{ .quantN = .{
            .act_block = .b32,
            .out = out.ptr,
            .data = w.data,
            .act = q8.ptr,
            .act_len = q8ScratchBytes(cols),
            .blk_bytes = blockElemBytes(w.ttype),
            .blk_elems = blockElemsOf(w.ttype),
            .bpr = bpr,
            .cols = cols,
            .rows = rows,
            .k = 1,
            .dot32 = dot,
            .dot256 = undefined,
        } });
        return;
    }

    // 256-element blocks: Q8_K activation (292 B / 256 elems) + one C dot
    // over the whole row.
    const dot = switch (w.ttype) {
        .q2_k => simd.d256.q2_k_q8_k,
        .q3_k => simd.d256.q3_k_q8_k,
        .q4_k => simd.d256.q4_k_q8_k,
        .q5_k => simd.d256.q5_k_q8_k,
        .q6_k => simd.d256.q6_k_q8_k,
        // Importance-sampled types: same Q8_K activation framing,
        // codebook gather instead of bit-unpacking.
        .iq2_xxs => simd.diq.iq2_xxs_q8_k,
        .iq2_xs => simd.diq.iq2_xs_q8_k,
        .iq2_s => simd.diq.iq2_s_q8_k,
        .iq3_xxs => simd.diq.iq3_xxs_q8_k,
        .iq3_s => simd.diq.iq3_s_q8_k,
        .iq1_s => simd.diq.iq1_s_q8_k,
        .iq1_m => simd.diq.iq1_m_q8_k,
        .iq4_xs => simd.diq.iq4_xs_q8_k,
        else => null,
    } orelse {
        matvecQuantScalar(out, w, x, cols, rows, bpr, pool);
        return;
    };
    simd.actQ8_K(cols, x.ptr, q8k.ptr);
    const rb256 = w.blockBytes(); // one 256-element block
    pool_mod.parallel(pool, .{ .quantN = .{
        .act_block = .b256,
        .out = out.ptr,
        .data = w.data,
        .act = q8k.ptr,
        .act_len = q8kScratchBytes(cols),
        .blk_bytes = rb256,
        .blk_elems = blockElemsOf(w.ttype),
        .bpr = bpr,
        .cols = cols,
        .rows = rows,
        .k = 1,
        .dot32 = undefined,
        .dot256 = dot,
    } });
}

/// Zig scalar reference path (`quant.rowDotXXX` over f32 activations),
/// shared by the serial matvec and the K-token batch (the entry point for
/// types with no C row dot, and for IQ types).  `act_b32` only decides which
/// activation block width the caller's scratch arrays were sized for; it is
/// unused here because this path never quantizes the activation.
///
/// WARNING: this path is only correct for 256-element-block types.  It hands
/// the pool `.row_bytes = blockBytes()` (ONE block) while the pool's
/// `quant_scalar` loop reads `xs[b*256 .. b*256+256]` -- i.e. it assumes one
/// 256-element row-block per `bpr` step.  For q4_0/iq4_nl (block=32,
/// row-block=256) the row stride and the activation window are therefore
/// wrong.  Not reachable for those types today (they have C row dots), but do
/// not use this as a Q4_0/IQ4_NL oracle.
fn matvecQuantScalar(out: []f32, w: QuantRow, x: []const f32, cols: usize, rows: usize, bpr: usize, pool: ?*pool_mod.Pool) void {
    const rowDot = rowDotFor(w.ttype) orelse unreachable; // only supported types load as .quant
    pool_mod.parallel(pool, .{ .quant_scalar = .{
        .out = out.ptr,
        .data = w.data,
        .x = x.ptr,
        .x_len = cols,
        .row_bytes = w.blockBytes(), // per row-block; pool indexes r*bpr*row_bytes
        .bpr = bpr,
        .rows = rows,
        .k = 1,
        .dot = rowDot,
    } });
}

/// Batched K-token matvec: `out` is [K, rows] row-major, `xK` is
/// [K, cols] row-major.  The activation is quantized once per token into
/// that token's slot of q8K/q8kK, then a single pool task covers K*rows
/// virtual rows (`tok = r/rows`, `rr = r%rows`).  It is the *same*
/// `quantN` task as the serial `matvecQuant` with `k > 1`; the per-row
/// kernel call is identical, so out[t*rows+rr] is bit-identical to
/// `linMatvec(out[t*rows .. t*rows+rows], w, xK[t*cols..])` per token.
/// There is no per-type branch here either: only the activation block
/// width of the weight decides between the two shapes.
fn matvecBatchK(out: []f32, w: LinearW, xK: []const f32, k: usize, q8K: []u8, q8kK: []u8, pool: ?*pool_mod.Pool) void {
    const rows = out.len / k;
    std.debug.assert(out.len % k == 0);
    switch (w) {
        .quant => |qrow| {
            const cols = qrow.cols();
            std.debug.assert(xK.len >= k * cols);
            if (qrow.ttype == .f16 or qrow.ttype == .bf16) {
                // Same as the single-token packed path: f32 activations, dequant
                // inside the C dot.  `tok = r / rows` indexes the K tokens.
                pool_mod.parallel(pool, .{ .w16 = .{
                    .out = out.ptr,
                    .data = qrow.data,
                    .x = xK.ptr,
                    .x_len = cols,
                    .cols = cols,
                    .rows = rows,
                    .k = k,
                    .dot = if (qrow.ttype == .bf16) simd_api.dotBf16F32 else simd_api.dotF16F32,
                } });
                return;
            }
            const act_b32 = actFamily(qrow.ttype) == .q8_0;
            if (act_b32) {
                const dot = switch (qrow.ttype) {
                    .q8_0 => simd.d32row.q8_0_q8_0,
                    .q4_0 => simd.d32row.q4_0_q8_0,
                    .q4_1 => simd.d32row.q4_1_q8_0,
                    .iq4_nl => simd.d32row.iq4_nl_q8_0,
                    .q5_0 => simd.d32row.q5_0_q8_0,
                    .q5_1 => simd.d32row.q5_1_q8_0,
                    .q1_0 => simd.d32row.q1_0_q8_0,
                    .q2_0 => simd.d32row.q2_0_q8_0,
                    .mxfp4 => simd.d32row.mxfp4_q8_0,
                    .nvfp4 => simd.d32row.nvfp4_q8_0,
                    .f16 => simd.d32row.f16_q8_0,
                    .bf16 => simd.d32row.bf16_q8_0,
                    else => null,
                } orelse {
                    matvecBatchKScalar(out, qrow, xK, k, rows, cols, pool);
                    return;
                };
                const blen = q8ScratchBytes(cols);
                std.debug.assert(q8K.len >= k * blen);
                var t: usize = 0;
                while (t < k) : (t += 1)
                    simd.actQ8_0(cols, xK[t * cols ..].ptr, q8K[t * blen ..].ptr);
                pool_mod.parallel(pool, .{ .quantN = .{
                    .act_block = .b32,
                    .out = out.ptr,
                    .data = qrow.data,
                    .act = q8K.ptr,
                    .act_len = blen,
                    .blk_bytes = blockElemBytes(qrow.ttype),
                    .blk_elems = blockElemsOf(qrow.ttype),
                    .bpr = qrow.blocks_per_row,
                    .cols = cols,
                    .rows = rows,
                    .k = k,
                    .dot32 = dot,
                    .dot256 = undefined,
                } });
                return;
            }
            const dot = switch (qrow.ttype) {
                .q2_k => simd.d256.q2_k_q8_k,
                .q3_k => simd.d256.q3_k_q8_k,
                .q4_k => simd.d256.q4_k_q8_k,
                .q5_k => simd.d256.q5_k_q8_k,
                .q6_k => simd.d256.q6_k_q8_k,
                .iq2_xxs => simd.diq.iq2_xxs_q8_k,
                .iq2_xs => simd.diq.iq2_xs_q8_k,
                .iq2_s => simd.diq.iq2_s_q8_k,
                .iq3_xxs => simd.diq.iq3_xxs_q8_k,
                .iq3_s => simd.diq.iq3_s_q8_k,
                .iq1_s => simd.diq.iq1_s_q8_k,
                .iq1_m => simd.diq.iq1_m_q8_k,
                .iq4_xs => simd.diq.iq4_xs_q8_k,
                else => null,
            } orelse {
                matvecBatchKScalar(out, qrow, xK, k, rows, cols, pool);
                return;
            };
            const klen = q8kScratchBytes(cols);
            std.debug.assert(q8kK.len >= k * klen);
            var t: usize = 0;
            while (t < k) : (t += 1)
                simd.actQ8_K(cols, xK[t * cols ..].ptr, q8kK[t * klen ..].ptr);
            pool_mod.parallel(pool, .{ .quantN = .{
                .act_block = .b256,
                .out = out.ptr,
                .data = qrow.data,
                .act = q8kK.ptr,
                .act_len = klen,
                .blk_bytes = qrow.blockBytes(), // one 256-element row-block
                .blk_elems = blockElemsOf(qrow.ttype),
                .bpr = qrow.blocks_per_row,
                .cols = cols,
                .rows = rows,
                .k = k,
                .dot32 = undefined,
                .dot256 = dot,
            } });
        },
        .f32 => |m| {
            const cols = m.len / rows;
            std.debug.assert(xK.len >= k * cols);
            pool_mod.parallel(pool, .{ .f32 = .{
                .out = out.ptr,
                .mat = m,
                .x = xK.ptr,
                .x_len = cols,
                .cols = cols,
                .rows = rows,
                .k = k,
            } });
        },
    }
}

/// Batched twin of `matvecQuantScalar`: identical zig rowDot per block,
/// just with `k` tokens in one task.
fn matvecBatchKScalar(out: []f32, qrow: QuantRow, xK: []const f32, k: usize, rows: usize, cols: usize, pool: ?*pool_mod.Pool) void {
    const rowDot = rowDotFor(qrow.ttype) orelse unreachable;
    pool_mod.parallel(pool, .{ .quant_scalar = .{
        .out = out.ptr,
        .data = qrow.data,
        .x = xK.ptr,
        .x_len = cols,
        .row_bytes = qrow.blockBytes(), // per row-block; pool indexes r*bpr*row_bytes
        .bpr = qrow.blocks_per_row,
        .rows = rows,
        .k = k,
        .dot = rowDot,
    } });
}

/// [rows, cols] so cols = len / rows.

// ---------------------------------------------------------------------------
// Dequantization (row expansion)
// ---------------------------------------------------------------------------

pub const dequantRowFn = *const fn (row: []const u8, out: []f32) void;

/// Row dequantizer per ttype.  These stay pure Zig: the embedding lookup needs
/// *values*, not dots, it runs once per token (not in the hot loop), and the
/// Zig implementations are the reference the C kernels are checked against.
pub fn dequantRowFnFor(ttype: gguf.TensorType) ?dequantRowFn {
    return switch (ttype) {
        // Q8_0 is registered too: its row-block unit is its own 32-element
        // block, so `dequantRowInto`'s generic walk gives it exactly one block
        // per call.  No per-type special case needed anywhere downstream.
        .q8_0 => &quant.dequantQ8_0,
        .q4_0 => &quant.dequantQ4_0,
        .q4_1 => &quant.dequantQ4_1,
        .q4_k => &quant.dequantQ4K,
        .q5_k => &quant.dequantQ5K,
        .q6_k => &quant.dequantQ6K,
        .q3_k => &quant.dequantQ3K,
        .iq4_xs => &quant.dequantIQ4XS,
        .iq4_nl => &quant.dequantIQ4NL,
        .iq3_s => &quant.dequantIQ3S,
        .iq3_xxs => &quant.dequantIQ3XXS,
        .iq2_s => &quant.dequantIQ2S,
        .iq2_xxs => &quant.dequantIQ2XXS,
        .iq2_xs => &quant.dequantIQ2XS,
        .iq1_s => &quant.dequantIQ1S,
        .iq1_m => &quant.dequantIQ1M,
        .q2_k => &quant.dequantQ2K,
        // 2-byte unquantized types: no block metadata, one element per 2-byte
        // block.  Registered so `dequantRowInto` (and the embedding lookup that
        // runs through it) can serve BF16 token rows without any f32 copy.
        .f16 => &quant.dequantF16,
        .bf16 => &quant.dequantBF16,
        else => null,
    };
}

/// Row-major [rows, cols] f32 matvec: out[r] = sum_c mat[r*cols+c] * x[c].
///
/// `pool` is the caller's thread pool and MUST be forwarded: the f32 path used
/// to call `parallel(null, ...)`, so every bf16/f16/f32 tensor (the whole BF16
/// model!) was decoded single-threaded -- ~1.5 tok/s at `--threads 1` AND at
/// `--threads 32`, because the argument was dropped here, not because the work
/// was small.
fn matvecF32(out: []f32, mat: []const f32, x: []const f32, pool: ?*pool_mod.Pool) void {
    const rows = out.len;
    const cols = x.len;
    std.debug.assert(mat.len == rows * cols);
    pool_mod.parallel(pool, .{ .f32 = .{
        .out = out.ptr,
        .mat = mat,
        .x = x.ptr,
        .x_len = cols,
        .cols = cols,
        .rows = rows,
        .k = 1,
    } });
}

/// f16/bf16 matvec over the mmap weight bytes, with the activation left as the
/// engine's own f32 vector.  The dequant happens inside the C dot, per element
/// (`kernels_f32.c`), so:
///   - no f32 copy of the weights exists (the .f32 materialization is gone),
///   - the values summed are exactly the f32 values the materialized copy
///     would have held, so the row's result matches the f32-materialized path
///     bit-for-bit, and
///   - decode reads 2 B/elem instead of 4.
/// This is `ggml_vec_mad_bf16` in llama.cpp.
fn matvecPacked(out: []f32, w: QuantRow, x: []const f32, pool: ?*pool_mod.Pool) void {
    const rows = out.len;
    const cols = w.cols();
    std.debug.assert(x.len >= cols);
    std.debug.assert(w.data.len >= rows * cols * 2);
    pool_mod.parallel(pool, .{ .w16 = .{
        .out = out.ptr,
        .data = w.data,
        .x = x.ptr,
        .x_len = cols,
        .cols = cols,
        .rows = rows,
        .k = 1,
        .dot = if (w.ttype == .bf16) simd_api.dotBf16F32 else simd_api.dotF16F32,
    } });
}



// ---------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------

/// Load a 1D tensor as f32: f32/f16/bf16 are widened exactly, packed types
/// go through the reference dequant.  Small vectors (norms, biases) use this.
pub fn loadTensorF32(alloc: std.mem.Allocator, g: *const gguf.File, name: []const u8) ![]f32 {
    const t = g.findTensor(name) orelse return error.MissingTensor;
    const n: usize = @intCast(t.nElems());
    const out = try alloc.alloc(f32, n);
    errdefer alloc.free(out);
    const data = try g.tensorData(t);
    switch (t.ttype) {
        .f32 => @memcpy(out, @as([*]const f32, @ptrCast(@alignCast(data)))[0..n]),
        .f16 => {
            const src: [*]const u16 = @ptrCast(@alignCast(data));
            for (0..n) |i| out[i] = @floatCast(@as(f16, @bitCast(src[i])));
        },
        .bf16 => {
            // BF16 is the high 16 bits of an f32: widen by shifting into the
            // top half of the significand (exact, no rounding).
            const src: [*]const u16 = @ptrCast(@alignCast(data));
            for (0..n) |i| out[i] = @as(f32, @bitCast(@as(u32, @intCast(src[i])) << 16));
        },
        .q8_0 => try quant.dequantizeQ8_0(data, out),
        // Packed types: walk the tensor in the type's own blocks, so the
        // framing comes from the layout table instead of a per-type table.
        else => {
            const deq = dequantRowFnFor(t.ttype) orelse return error.UnsupportedTensorType;
            const be = gguf.blockElems(t.ttype);
            const bb = gguf.blockBytes(t.ttype);
            if (n % be != 0) return error.NotMultipleOfBlock;
            var b: usize = 0;
            while (b < n / be) : (b += 1) {
                deq(data[b * bb ..][0..bb], out[b * be ..][0..be]);
            }
        },
    }
    return out;
}


/// Zero-copy view of a quantized 2D weight; geometry comes from the GGUF
/// layout table (see gguf.QuantRow).
fn quantRowOf(g: *const gguf.File, t: *const gguf.Tensor) backend.LoadError!QuantRow {
    if (!t.ttype.isKnown()) return error.UnsupportedTensorType;
    const data = g.tensorData(t) catch return error.MissingTensor;
    return QuantRow.init(t.*, data);
}

/// Load a 2D linear weight: every type stays in its native packed layout as a
/// zero-copy view into the GGUF mapping, `.f32` included.
///
/// f16/bf16 used to be expanded to f32 here, which doubled the resident
/// footprint of a BF16 model (2 B/elem on disk -> 4 B/elem in RAM) and made
/// every BF16 matvec a pure f32 dot; the CUDA backend inherited the same
/// waste because it uploads what `loadLinear` returns.  They are now
/// `QuantRow`s with the GGUF row framing they actually use (256-element
/// row-blocks, 1 element per 2-byte block -- see `gguf.rowBlockElems`), and
/// the C kernels `f16_q8_0`/`bf16_q8_0` decode each element on the fly inside
/// the dot.  `.f32` tensors are the same deal: the tensor bytes are a
/// `[]const f32` view of the mapping (the GGUF format pads every tensor to a
/// 32-byte alignment, which covers the 4-byte f32 alignment), and the f32
/// dot kernel reads through it.  The 1-D `loadTensorF32` tensors are the
/// exception -- they are expanded in place (softplus / -exp(A) on `ssm_a`),
/// so they keep an owned copy.
fn loadLinear(g: *const gguf.File, name: []const u8) backend.LoadError!LinearW {
    const t = g.findTensor(name) orelse return error.MissingTensor;
    switch (t.ttype) {
        .q8_0, .q4_0, .q4_1, .q4_k, .q5_k, .q6_k, .q3_k, .iq4_xs, .iq4_nl, .iq3_s, .iq3_xxs, .iq2_s, .iq2_xxs, .q2_k, .iq2_xs, .iq1_s, .iq1_m, .f16, .bf16 => {
            return .{ .quant = try quantRowOf(g, t) };
        },
        .f32 => {
            const n: usize = @intCast(t.nElems());
            const data = g.tensorData(t) catch return error.MissingTensor;
            // Zero-copy: the mapping is read-only and outlives this view.
            return .{ .f32 = @as([*]const f32, @ptrCast(@alignCast(data)))[0..n] };
        },
        else => return error.UnsupportedTensorType,
    }
}

/// FP8 E4M3 单字节转 f32（与 host_ops.c 的 host_e4m3_value 一致）。
fn f8e4m3ToF32(v: u8) f32 {
    const sign: u32 = @as(u32, v >> 7) << 31;
    const exp: u32 = (v >> 3) & 0xf;
    const mant: u32 = v & 0x7;
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        return @bitCast(sign | (@as(u32, 127 - 6) << 23) | (mant << 20));
    }
    return @bitCast(sign | ((exp + 127 - 7) << 23) | (mant << 20));
}

/// 从统一模型源读取一个张量并拓宽成 f32（等价于历史 GGUF 路径的
/// `loadTensorF32`，但经由 ModelSource 的张量视图，不区分存储格式）。
pub fn loadTensorF32View(alloc: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded, name: []const u8) ![]f32 {
    const tv = (try loaded.tensor(alloc, name)) orelse return error.MissingTensor;
    return loaded.tensorToF32(alloc, tv);
}

/// 从统一模型源读取二维权重为 `LinearW`。BF16/F16 保持原生 2 字节（按 GGUF 的
/// 256 元素 row-block 布局喂给现有 w16 kernel），F32 直接作为 f32 视图，
/// 量化类型按 `QuantRow` 视图。
pub fn loadLinearView(alloc: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded, name: []const u8) backend.LoadError!LinearW {
    const tv = (loaded.tensor(alloc, name) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.MissingTensor => error.MissingTensor,
        else => error.UnsupportedTensorType,
    }) orelse return error.MissingTensor;
    if (tv.dims.len < 2) return error.UnsupportedTensorType;
    const cols: usize = @intCast(tv.dims[0]);
    if (cols == 0) return error.UnsupportedTensorType;
    const n_elems: usize = tv.nElems();
    switch (tv.ttype) {
        .q8_0, .q4_0, .q4_1, .q4_k, .q5_k, .q6_k, .q3_k, .iq4_xs, .iq4_nl, .iq3_s, .iq3_xxs, .iq2_s, .iq2_xxs, .q2_k, .iq2_xs, .iq1_s, .iq1_m, .f16, .bf16 => {
            return .{ .quant = QuantRow{
                .data = tv.data,
                .ttype = tv.ttype,
                .rows = n_elems / cols,
                .blocks_per_row = cols / gguf.rowBlockElems(tv.ttype),
            } };
        },
        .f32 => return .{ .f32 = @as([*]const f32, @ptrCast(@alignCast(tv.data.ptr)))[0..n_elems] },
        else => return error.UnsupportedTensorType,
    }
}

// ---------------------------------------------------------------------------
// Backend state + Exec implementation
// ---------------------------------------------------------------------------

/// Dequantize one row of `w` into `dst` (len == w.cols()).
///
/// Q8_0 takes the short path: its rows ARE a plain run of 32-element blocks
/// (`rowBlockElems(.q8_0) == 32`, the only type whose row-block unit is its
/// native block), so `dequantizeQ8_0` decodes the whole row in one call, with
/// size validation.  Going through the generic loop would be correct too --
/// `dequantRowFnFor(.q8_0)` is registered precisely so the row-block walk can
/// serve every packed type, see `engine.refErrF64` -- but one call over 34-byte
/// blocks is cheaper than one call per 32 elements and it keeps the
/// `row.len % 256 != 0` question off the table for the widest Q8_0 tensors.
///
/// `dequantRowFn` is the one-256-element-row-block reference: it loops `0..8`
/// over 8 x 32-element sub-blocks and writes exactly 256 floats.  A row wider
/// than 256 elements therefore has to be fed block by block -- handing the
/// whole row to one call fills only the first 256 entries and leaves the rest
/// of `dst` untouched.  That is a real case: the q4_0/q4_1/iq4_nl
/// 32-element-block types are still framed as 256-element row-blocks by GGUF,
/// so they reach this with cols > 256 (e.g. 1024).
pub fn dequantRowInto(dst: []f32, w: QuantRow, row: usize) void {
    if (w.ttype == .q8_0) {
        quant.dequantizeQ8_0(w.row(row), dst) catch unreachable;
        return;
    }
    const deq = dequantRowFnFor(w.ttype) orelse unreachable;
    // One call per 256-element row-block: `deq` consumes 8 x 32-element
    // sub-blocks and emits exactly `rbe` floats.  Walk `blocks_per_row`
    // (the row-block unit), NOT `rowBlocks()` (the type's own block unit,
    // which for q4_0 is 8x larger).
    const rbe = w.rowBlockElems();
    const blk = w.blockBytes();
    const per_rb = rbe / w.blockElems(); // 32-element blocks per row-block
    const src = w.row(row);
    var b: usize = 0;
    while (b < w.blocks_per_row) : (b += 1) {
        // `dst` must be narrowed to EXACTLY one row-block: `deq` asserts
        // `out.len == rbe`, and a slice running to the end of a wide row would
        // trip that assert on every type whose row-block is 256 (i.e. every
        // type except q8_0, which returns above).
        deq(src[b * per_rb * blk ..], dst[b * rbe ..][0..rbe]);
    }
}

/// Dequantized K/V rows for quantized-KV attention: one f32 row of K and of
/// V per cached token, so `attnDecodeKv` can run the f32 attention oracle
/// unchanged over the byte-packed cache.  Grown by `ensure`; the CPU backend
/// sizes it in `vAllocKv` (the only call that knows `max_seq`).
pub const KvDequantScratch = struct {
    k: []f32 = &.{},
    v: []f32 = &.{},

    pub fn ensure(self: *KvDequantScratch, alloc: std.mem.Allocator, rows: usize) anyerror!void {
        if (self.k.len >= rows) return;
        if (self.k.len > 0) alloc.free(self.k);
        if (self.v.len > 0) alloc.free(self.v);
        self.k = try alloc.alloc(f32, rows);
        self.v = try alloc.alloc(f32, rows);
    }
};

/// Quantize `rows` f32 rows (each `kv_dim` wide, row-major in `src`) into
/// `dst` starting at row `slot`, per `kv_type`.  `dst` is the layer's WHOLE
/// k/v region: an f32 view over the backend's byte allocation
/// (`len = ceil(bytes/4)`), so this does the byte math — f32 is the plain
/// f32 row copy, the packed formats go through the C kernels (the q8_0
/// quantize is the weight-side `quantize_q8_0`).  Public so the row
/// addressing is testable without a live backend; `vKvAppend` is a thin
/// wrapper over it.
pub fn kvAppendRows(
    kv_type: backend.KvType,
    dst: Buf, src: Buf, slot: usize, kv_dim: usize, rows: usize,
) void {
    const src_f: [*]const f32 = src.slice().ptr;
    const dst_f: [*]f32 = dst.slice().ptr;
    const dst_b: [*]u8 = @ptrCast(dst_f);
    const row_bytes = backend.kvRowBytes(kv_dim, kv_type);
    for (0..rows) |r| {
        const s = src_f[r * kv_dim ..][0..kv_dim];
        const df = dst_f + (slot + r) * kv_dim;
        const db = dst_b + (slot + r) * row_bytes;
        switch (kv_type) {
            .f32 => @memcpy(df[0..kv_dim], s),
            .f16 => c_kernels.kvQuantF16(kv_dim, s.ptr, db),
            .q8_0 => c_kernels.quantizeQ8_0(kv_dim, s.ptr, db),
            .q4_0 => c_kernels.kvQuantQ4_0(kv_dim, s.ptr, db),
        }
    }
}

/// Dequant-on-read attention over a byte-packed KV cache in format
/// `kv_type`: rows `[0, slot]` of `kcache_b` / `vcache_b` (each
/// `kvRowBytes(kv_dim, kv_type)` bytes per row, row-major) are expanded into
/// f32 rows in `scratch.k` / `scratch.v` by the C kernels
/// (`wk_kv_dequant_f16/q8_0/q4_0`), then the f32 oracle
/// (`ew.bufAttnDecode`, the same loop as `ew.bufAttnDecode`'s
/// `attnDecodeKernel`) runs over those rows — so only the K/V reads change
/// from the f32 path.
///
/// `scratch` must already hold at least `(slot+1)*kv_dim` rows: on the CPU
/// backend `vAllocKv` sized it (the only call that knows `max_seq`), and a
/// vtable slot cannot surface an allocation failure mid-attention.
pub fn attnDecodeKv(
    kv_type: backend.KvType,
    q: Buf, gate: Buf, kcache_b: [*]const u8, vcache_b: [*]const u8,
    att: Buf, gout: Buf, slot: usize, window: usize, heads: usize, gqa: usize, hd: usize,
    kv_dim: usize, scale: f32, scratch: *KvDequantScratch,
) void {
    const total = slot + 1;
    const first: usize = if (window == 0 or window >= total) 0 else total - window;
    const need = total * kv_dim;
    std.debug.assert(scratch.k.len >= need and scratch.v.len >= need);
    const row_bytes = backend.kvRowBytes(kv_dim, kv_type);
    // 只反量化窗口内的行（`first..total`），写进 scratch 的同一行号处，
    // 让下面的 attention 核仍以行号 t 索引。
    for (first..total) |t| {
        const kb = kcache_b + t * row_bytes;
        const vb = vcache_b + t * row_bytes;
        const kr = scratch.k[t * kv_dim ..][0..kv_dim].ptr;
        const vr = scratch.v[t * kv_dim ..][0..kv_dim].ptr;
        switch (kv_type) {
            .f32 => unreachable, // f32 KV never reaches here (vAttnDecode branches)
            .f16 => {
                c_kernels.kvDequantF16(kv_dim, kb, kr);
                c_kernels.kvDequantF16(kv_dim, vb, vr);
            },
            .q8_0 => {
                c_kernels.kvDequantQ8_0(kv_dim, kb, kr);
                c_kernels.kvDequantQ8_0(kv_dim, vb, vr);
            },
            .q4_0 => {
                c_kernels.kvDequantQ4_0(kv_dim, kb, kr);
                c_kernels.kvDequantQ4_0(kv_dim, vb, vr);
            },
        }
    }
    ew.bufAttnDecodeWindow(q, gate, Buf.wrap(scratch.k), Buf.wrap(scratch.v), att, gout,
        slot, window, heads, gqa, hd, kv_dim, scale);
}

const LoraEntry = struct {
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a: []f32, // [rank][in_dim]
    b: []f32, // [out_dim][rank]
};

pub const CpuBackend = struct {
    alloc: std.mem.Allocator,
    g: *const gguf.File,
    /// 非 GGUF 来源（目前是 safetensors 目录）的模型源；GGUF 走 `g`。
    source: ?*const model_source.ModelSource.Loaded = null,
    /// `sample` 的返回值。CPU 侧采样是普通调用，没有 D2H 要搬家，所以
    /// `vSample` 存下结果、`vSampledToken` 原样交回（`backend.zig` 的
    /// `VTable.sampledToken` 说明了这个拆分存在的理由）。
    sampled: u32 = 0,
    /// 草稿链单步：构建回调（由引擎登记）+ 最近一次的 `(argmax, p)`。
    draft_build: ?*const fn (opctx: *anyopaque, g: backend.StepCtx) void = null,
    draft_build_ctx: ?*anyopaque = null,
    draft_tok: u32 = 0,
    draft_p: f32 = 1.0,
    pool: ?*pool_mod.Pool = null,
    /// Q8_0 activation scratch for one token.
    q8: []u8 = &.{},
    /// Q8_K activation scratch for one token.
    q8k: []u8 = &.{},
    /// Batched scratch for a K-token prefill chunk.
    q8K: []u8 = &.{},
    q8kK: []u8 = &.{},
    /// Every region handed out by `allocBuf`, so `freeScratch` releases them
    /// together with the matvec scratch.  The engine never frees a region
    /// individually; a device backend keeps the same contract (all regions
    /// released by `freeScratch`).
    bufs: std.ArrayList([]f32) = .empty,
    /// 已加载的 LoRA 旁路。所有条目由 `freeScratch` 统一回收，也可由
    /// `vFreeLora` 单独释放（先从列表移除，避免重复释放）。
    lora_entries: std.ArrayList(*LoraEntry) = .empty,
    /// LoRA 计算的 [rank] 临时向量。
    lora_scratch: []f32 = &.{},
    /// KV cache storage format for this load (`setKvType` before the first
    /// `allocKv`, one per model load): `allocKv` sizes, `kvAppend` writes,
    /// `attnDecode`/`attnChunk` read the cache in this layout.  f32 is the
    /// historical layout; f16/q8_0/q4_0 are byte-packed rows (see
    /// `backend.kvRowBytes`).
    kv_type: backend.KvType = .f32,
    /// Dequantized K/V rows for quantized-KV attention, sized in `vAllocKv`.
    kv_scratch: KvDequantScratch = .{},

    pub fn init(alloc: std.mem.Allocator, g: *const gguf.File) CpuBackend {
        // Bind the dispatch tables to the widest ISA tier this CPU supports
        // (CPUID + XGETBV).  Idempotent; before this the pointers are the
        // baseline scalar implementations.
        simd.init();
        return .{ .alloc = alloc, .g = g };
    }

    /// 从统一模型源创建 CPU 后端（引擎只经 ModelSource 加载张量，不需要 gguf.File）。
    pub fn initWithLoaded(alloc: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded) CpuBackend {
        simd.init();
        return .{ .alloc = alloc, .g = undefined, .source = loaded };
    }

    /// 兼容旧调用：保留 gguf.File 与可选 ModelSource。
    pub fn initFromSource(alloc: std.mem.Allocator, g: *const gguf.File, source: *const model_source.ModelSource.Loaded) CpuBackend {
        var self = init(alloc, g);
        self.source = source;
        return self;
    }

    pub fn exec(self: *CpuBackend) backend.Exec {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub fn deinit(self: *CpuBackend) void {
        self.freeScratch();
        if (self.pool) |p| pool_mod.deinit(p, self.alloc);
        self.pool = null;
    }

    /// Set the KV cache format (one per model load, before the first
    /// `allocKv`).  The CUDA backend forwards its own value to this
    /// embedded CPU fallback.
    pub fn setKvType(self: *CpuBackend, t: backend.KvType) void {
        self.kv_type = t;
    }

    fn freeScratch(self: *CpuBackend) void {
        const a = self.alloc;
        for ([_]*[]u8{ &self.q8, &self.q8k, &self.q8K, &self.q8kK }) |p| {
            if (p.len > 0) a.free(p.*);
            p.* = &.{};
        }
        for ([_]*[]f32{ &self.kv_scratch.k, &self.kv_scratch.v }) |p| {
            if (p.len > 0) a.free(p.*);
            p.* = &.{};
        }
        for (self.bufs.items) |s| a.free(s);
        self.bufs.clearAndFree(a);
        for (self.lora_entries.items) |e| {
            a.free(e.a);
            a.free(e.b);
            a.destroy(e);
        }
        self.lora_entries.clearAndFree(a);
        if (self.lora_scratch.len > 0) a.free(self.lora_scratch);
        self.lora_scratch = &.{};
    }

    // ---- vtable targets -----------------------------------------------------

    fn vLoadLinear(ctx: *anyopaque, name: []const u8) backend.LoadError!LinearW {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        if (self.source) |src| return loadLinearView(self.alloc, src, name);
        return loadLinear(self.g, name);
    }

    fn vFreeLinear(ctx: *anyopaque, w: LinearW) void {
        _ = ctx;
        _ = w;
        // Zero-copy views into the mapping; nothing to release.
    }

    fn vInvalidateGraphs(ctx: *anyopaque) void {
        _ = ctx; // CPU 后端没有显式图。
    }

    fn vLoadLora(ctx: *anyopaque, lora: backend.LoraWeight) anyerror!backend.LoraHandle {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        const a = self.alloc;
        if (lora.rank == 0 or lora.in_dim == 0 or lora.out_dim == 0) return error.InvalidLora;
        if (lora.a.len < lora.rank * lora.in_dim or lora.b.len < lora.out_dim * lora.rank) return error.InvalidLora;
        const a_len = lora.rank * lora.in_dim;
        const b_len = lora.out_dim * lora.rank;
        const a_copy = try a.alloc(f32, a_len);
        errdefer a.free(a_copy);
        @memcpy(a_copy, lora.a[0..a_len]);
        const b_copy = try a.alloc(f32, b_len);
        errdefer a.free(b_copy);
        @memcpy(b_copy, lora.b[0..b_len]);
        if (self.lora_scratch.len < lora.rank) {
            if (self.lora_scratch.len > 0) a.free(self.lora_scratch);
            self.lora_scratch = try a.alloc(f32, lora.rank);
        }
        const e = try a.create(LoraEntry);
        errdefer a.destroy(e);
        e.* = .{
            .rank = lora.rank,
            .in_dim = lora.in_dim,
            .out_dim = lora.out_dim,
            .scale = lora.scale,
            .a = a_copy,
            .b = b_copy,
        };
        try self.lora_entries.append(a, e);
        return .{
            .ptr = e,
            .rank = lora.rank,
            .in_dim = lora.in_dim,
            .out_dim = lora.out_dim,
            .scale = lora.scale,
        };
    }

    fn vFreeLora(ctx: *anyopaque, h: backend.LoraHandle) void {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        const raw = h.ptr orelse return;
        const a = self.alloc;
        const e: *LoraEntry = @ptrCast(@alignCast(raw));
        var found = false;
        for (self.lora_entries.items, 0..) |item, i| {
            if (item == e) {
                _ = self.lora_entries.orderedRemove(i);
                found = true;
                break;
            }
        }
        if (!found) return;
        a.free(e.a);
        a.free(e.b);
        a.destroy(e);
    }

    fn vLoraApply(g: backend.StepCtx, ctx: *anyopaque, h: backend.LoraHandle, out: Buf, x: Buf, tokens: usize) void {
        _ = g;
        const raw = h.ptr orelse return;
        if (tokens == 0) return;
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        const e: *LoraEntry = @ptrCast(@alignCast(raw));
        if (x.len % tokens != 0 or out.len % tokens != 0) return;
        const xs = x.len / tokens;
        const os = out.len / tokens;
        if (xs < e.in_dim or os < e.out_dim) return;
        if (self.lora_scratch.len < e.rank) return;
        host_ops.wk_host_lora_apply_f32(
            out.slice().ptr,
            x.slice().ptr,
            e.a.ptr,
            e.b.ptr,
            @intCast(tokens),
            @intCast(e.in_dim),
            @intCast(e.out_dim),
            @intCast(e.rank),
            e.scale,
            @intCast(xs),
            @intCast(os),
            self.lora_scratch.ptr,
        );
    }

    fn vAllocScratch(ctx: *anyopaque, max_cols: usize) anyerror!void {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        const a = self.alloc;
        if (self.q8k.len == 0) self.q8k = try a.alloc(u8, q8kScratchBytes(max_cols));
        if (self.q8.len == 0) self.q8 = try a.alloc(u8, q8ScratchBytes(max_cols));
        // Sizing guard: the scratch is sized from the config, so verify it
        // really covers the widest matvec input before the first matvec runs.
        // Without this a sizing miss is an out-of-bounds write inside a
        // kernel instead of a named load-time error.
        try checkQ8Scratch(self.q8, max_cols);
    }

    fn vAllocScratchK(ctx: *anyopaque, max_cols: usize, k: usize) anyerror!void {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        const a = self.alloc;
        if (self.q8kK.len < q8kScratchBytes(max_cols) * k) {
            if (self.q8kK.len > 0) a.free(self.q8kK);
            self.q8kK = try a.alloc(u8, q8kScratchBytes(max_cols) * k);
        }
        if (self.q8K.len < q8ScratchBytes(max_cols) * k) {
            if (self.q8K.len > 0) a.free(self.q8K);
            self.q8K = try a.alloc(u8, q8ScratchBytes(max_cols) * k);
        }
    }

    fn vFreeScratch(ctx: *anyopaque) void {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        self.freeScratch();
    }

    /// `g.ctl.rows` 行、每行 `row_elems` 个 f32（见 `VTable.copyRowsCtl`）。
    /// CPU 后端里控制块是普通值，直接按它算长度。
    fn vCopyRowsCtl(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, row_elems: usize) void {
        _ = ctx;
        const n = @as(usize, g.ctl.rows) * row_elems;
        std.debug.assert(n <= dst.len and n <= src.len);
        @memcpy(dst.slice()[0..n], src.slice()[0..n]);
    }

    /// 图活跃时行号取控制块的 `tok[0]`：调用方先 `graphBegin` 再调本槽，嵌入
    /// 是 span 内的第一个 op，重放时嵌的才是当步的 token。直通图（CPU 的常态）
    /// 仍用实参 `row`。
    fn vDequantRow(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, w: QuantRow, row: usize) void {
        _ = ctx;
        const r: usize = if (g.phase == .record) g.ctl.tok[0] else row;
        dequantRowInto(dst.slice(), w, r);
    }

    /// `g.ctl.tok[r]` 那几行展开进连续排布的 `dst`（见 `VTable.dequantRows`）。
    /// CPU 后端里控制块就是一个普通值，没有 capture 问题。
    fn vDequantRows(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, w: QuantRow) void {
        _ = ctx;
        const cols = w.cols();
        const rows: usize = g.ctl.rows;
        std.debug.assert(dst.len >= rows * cols);
        if (g.tok_list.len != 0) {
            std.debug.assert(g.tok_list.len >= rows);
            for (0..rows) |r| {
                dequantRowInto(dst.slice()[r * cols ..][0..cols], w, g.tok_list[r]);
            }
            return;
        }
        for (0..rows) |r| {
            dequantRowInto(dst.slice()[r * cols ..][0..cols], w, g.ctl.tok[r]);
        }
    }

    fn vMatvec(g: backend.StepCtx, ctx: *anyopaque, out: Buf, w: LinearW, x: Buf) void {
        _ = g;
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        switch (w) {
            .f32 => |m| matvecF32(out.slice(), m, x.slice(), self.pool),
            .quant => |q| matvecQuant(out.slice(), q, x.slice(), self.q8k, self.q8, self.pool),
        }
    }

    fn vMatvecBatchK(g: backend.StepCtx, ctx: *anyopaque, out: Buf, w: LinearW, xK: Buf, k: usize) void {
        _ = g;
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        matvecBatchK(out.slice(), w, xK.slice(), k, self.q8K, self.q8kK, self.pool);
    }

    /// The CPU `Buf` is a host slice allocated from the backend's allocator;
    /// every region is recorded so `freeScratch` releases all of them.
    fn vAllocBuf(ctx: *anyopaque, len: usize) anyerror!Buf {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        const s = try self.alloc.alloc(f32, len);
        self.bufs.append(self.alloc, s) catch return error.OutOfMemory;
        return Buf.wrap(s);
    }

    /// `VTable.setKvType`: one format per model load, set before the first
    /// `allocKv`.
    fn vSetKvType(ctx: *anyopaque, t: backend.KvType) void {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        self.kv_type = t;
    }

    /// `VTable.allocKv`: one layer's K and V, `max_seq` rows of `kv_dim`
    /// elements in `kv_type`.  The returned `Buf`s are f32 views over the
    /// byte allocation (`len = ceil(bytes/4)`); only this backend interprets
    /// the bytes.  Both regions go into `bufs` so `freeScratch` releases
    /// them, and the quantized-attention scratch is sized here — this call
    /// is the only one that knows `max_seq`, and `attnDecodeKv` cannot
    /// allocate.
    fn vAllocKv(ctx: *anyopaque, kv_dim: usize, max_seq: usize) anyerror!backend.KvRegion {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        const bytes = backend.kvRowBytes(kv_dim, self.kv_type) * max_seq;
        const flen = (bytes + 3) / 4;
        // Allocate the f32-aligned size (last <= 3 bytes are padding) so the
        // `[]f32` view below is exactly the allocation.
        const total = 4 * flen;
        const kb = self.alloc.alignedAlloc(u8, .of(f32), total) catch return error.OutOfMemory;
        const vb = self.alloc.alignedAlloc(u8, .of(f32), total) catch {
            self.alloc.free(kb);
            return error.OutOfMemory;
        };
        if (self.kv_type != .f32) {
            try self.kv_scratch.ensure(self.alloc, max_seq * kv_dim);
        }
        const kview: []f32 = @as([*]f32, @ptrCast(@alignCast(kb.ptr)))[0..flen];
        const vview: []f32 = @as([*]f32, @ptrCast(@alignCast(vb.ptr)))[0..flen];
        self.bufs.append(self.alloc, kview) catch {
            self.alloc.free(kb);
            self.alloc.free(vb);
            return error.OutOfMemory;
        };
        self.bufs.append(self.alloc, vview) catch {
            // kview is already tracked: untrack it, then free both regions
            // (freeing the f32 views releases the underlying u8 allocations).
            _ = self.bufs.pop();
            self.alloc.free(kview);
            self.alloc.free(vview);
            return error.OutOfMemory;
        };
        return .{ .k = Buf.wrap(kview), .v = Buf.wrap(vview) };
    }

    /// `VTable.kvAppend`: see `kvAppendRows`.
    fn vKvAppend(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, slot: usize, kv_dim: usize, rows: usize) void {
        _ = g;
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        kvAppendRows(self.kv_type, dst, src, slot, kv_dim, rows);
    }

    fn vSetThreads(ctx: *anyopaque, io: Io, nt: usize) void {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        self.pool = pool_mod.init(io, self.alloc, nt) catch null; // serial if spawn fails
        pool_mod.prof = prof;
        pool_mod.prof_io = io;
        prof_io = io;
    }

    fn vProfPhase(ctx: *anyopaque, on: bool) void {
        _ = ctx;
        pool_mod.prof_phase = on;
    }

    fn vProfReset(ctx: *anyopaque) void {
        _ = ctx;
        pool_mod.profReset();
    }

    /// End of the prefill loop.  The pool profiler already separates prefill
    /// from decode through `prof_phase` sampling, so nothing to do -- this hook
    /// exists for the CUDA backend's GPU-side window.
    fn vProfPrefillEnd(ctx: *anyopaque) void {
        _ = ctx;
    }

    /// The explicit-compute-graph hooks.  The CPU runs straight-line code: there
    /// is nothing to capture and nothing to replay, so `graphBegin` hands back
    /// the pass-through graph (`ptr == null`) and every op ignores its `g`.
    /// CPU 后端没有图：`hasGraph` 恒 false，录制/发布/launch 全是空操作。
    /// 引擎因此走"永远直通"那条路，与改动前逐 bit 相同。
    fn vHasGraph(ctx: *anyopaque, slot: u8) bool {
        _ = ctx;
        _ = slot;
        return false;
    }

    fn vBeginRecord(ctx: *anyopaque, slot: u8, ctl: backend.GraphCtl) backend.StepCtx {
        _ = ctx;
        return .{ .kind = .decode, .slot = slot, .ctl = ctl };
    }

    fn vEndRecord(ctx: *anyopaque, slot: u8) void {
        _ = ctx;
        _ = slot;
    }

    fn vPublishCtl(ctx: *anyopaque, slot: u8, ctl: backend.GraphCtl) void {
        _ = ctx;
        _ = slot;
        _ = ctl;
    }

    fn vLaunch(ctx: *anyopaque, slot: u8) void {
        _ = ctx;
        _ = slot;
    }

    fn vName(ctx: *anyopaque) []const u8 {
        _ = ctx;
        return "cpu";
    }

    fn vDescribe(ctx: *anyopaque) []const u8 {
        _ = ctx;
        return @tagName(simd.tier);
    }

    fn vSetTier(ctx: *anyopaque, tier_name: []const u8) void {
        _ = ctx;
        setSimdTier(tier_name);
    }

    fn vReportProfile(ctx: *anyopaque) void {
        _ = ctx;
        profReportMatvec();
    }

    /// `Exec.profReport`: the CPU backend's complete one-shot dump is its
    /// per-(ttype, rows) matvec table, which `reportProfile` already prints
    /// (the pool's `PROF-P` line is emitted by the engine/pool itself).
    fn vProfReport(ctx: *anyopaque) void {
        _ = ctx;
        profReportMatvec();
    }

    // ---- elementwise / state slots ------------------------------------------
    //
    // The CPU `Buf` is a host slice, so each target is the engine's historical
    // Zig kernel, reached through src/backends/cpu/elementwise.zig.  `ctx` is unused: these
    // kernels need no backend state, which is why a composing backend (the CUDA
    // trampoline) can hand out these same targets unchanged.

    fn vRmsnorm(g: backend.StepCtx, ctx: *anyopaque, out: Buf, x: Buf, w: Buf, eps: f32) void {
        _ = g;
        _ = ctx;
        ew.bufRmsnorm(out, x, w, eps);
    }

    /// Row-batched rmsnorm: `rows` independent rows of `w.len`.  Spelled as the
    /// loop over consecutive spans, i.e. literally the per-row calls the engine
    /// used to make, so the CPU path stays bit-identical to it and this slot
    /// cannot diverge from `vRmsnorm` on any single row.
    fn vRmsnormRows(g: backend.StepCtx, ctx: *anyopaque, out: Buf, x: Buf, w: Buf, rows: usize, eps: f32) void {
        _ = g;
        _ = ctx;
        const n = w.len;
        std.debug.assert(out.len == rows * n and x.len == rows * n);
        for (0..rows) |r| ew.bufRmsnorm(out.span(r * n, n), x.span(r * n, n), w, eps);
    }

    fn vRope64(g: backend.StepCtx, ctx: *anyopaque, x: Buf, pos: u32, base: f32) void {
        _ = g;
        _ = ctx;
        ew.bufRope64(x, pos, base);
    }

    /// Row-batched rope64: `rows` tokens `pos..pos+rows-1`, each `heads * hd`
    /// floats wide.
    ///
    /// RoPE applies to the FIRST 64 dimensions of EACH head, not to the first
    /// 64 dimensions of the row: `bufRope64` rotates one head's leading 64
    /// floats (`applyRope64`, `half = 32`).  So a row of `heads * hd` floats
    /// needs `heads` calls, one per head -- calling it once per ROW would
    /// rotate head 0 and leave every other head untouched, which is silent
    /// (the values stay finite and plausible) and was this function's bug until
    /// the DSpine draft's stage-3 A/B surfaced it: with `heads = 32` only 64 of
    /// 4096 q values came out rotated, and the CPU and CUDA paths disagreed on
    /// exactly the heads after the first.
    ///
    /// Kept as the per-head loop (rather than one vectorised pass) because it is
    /// the reference the device kernel is checked against.
    fn vRope64Rows(g: backend.StepCtx, ctx: *anyopaque, x: Buf, pos: u32, base: f32, rows_in: usize, heads: usize, hd: usize) void {
        if (g.rope_position) |axes| {
            std.debug.assert(rows_in == 1);
            ht_mrope64(x.ptr, heads, hd, &axes, base);
            return;
        }
        _ = ctx;
        const row_len = heads * hd;
        std.debug.assert(row_len != 0 and x.len % row_len == 0 and x.len / row_len == rows_in);
        std.debug.assert(hd >= 64);
        for (0..rows_in) |r| {
            const tpos = pos + @as(u32, @intCast(r));
            for (0..heads) |h|
                ew.bufRope64(x.span(r * row_len + h * hd, hd), tpos, base);
        }
    }

    /// RoPE over `rotary_dim` of each head.  `rotary_dim == 64` takes the same
    /// per-head call as `vRope64Rows`, so the two are bit-identical there.
    fn vRopeRows(g: backend.StepCtx, ctx: *anyopaque, x: Buf, pos: u32, base: f32, rows_in: usize, heads: usize, hd: usize, rotary_dim: usize) void {
        _ = g;
        _ = ctx;
        const row_len = heads * hd;
        std.debug.assert(row_len != 0 and x.len % row_len == 0 and x.len / row_len == rows_in);
        std.debug.assert(hd >= rotary_dim and rotary_dim >= 2);
        for (0..rows_in) |r| {
            const tpos = pos + @as(u32, @intCast(r));
            for (0..heads) |h|
                ew.bufRope(x.span(r * row_len + h * hd, hd), tpos, base, rotary_dim);
        }
    }

    fn vRopeRowsPairs(g: backend.StepCtx, ctx: *anyopaque, x: Buf, pos: u32, base: f32, rows_in: usize, heads: usize, hd: usize, rotary_dim: usize) void {
        _ = g;
        _ = ctx;
        const row_len = heads * hd;
        std.debug.assert(row_len != 0 and x.len % row_len == 0 and x.len / row_len == rows_in);
        std.debug.assert(hd >= rotary_dim and rotary_dim >= 2);
        for (0..rows_in) |r| {
            const tpos = pos + @as(u32, @intCast(r));
            for (0..heads) |h|
                ew.bufRopePairs(x.span(r * row_len + h * hd, hd), tpos, base, rotary_dim);
        }
    }

    fn vL2norm(g: backend.StepCtx, ctx: *anyopaque, x: Buf) void {
        _ = g;
        _ = ctx;
        ew.bufL2norm(x);
    }

    /// Row-batched l2norm: `rows` independent rows of `n`.  Loop over the same
    /// per-row calls as `vL2norm` (see `vRmsnormRows` for why the loop shape of
    /// this slot is load-bearing on the CPU path).
    fn vL2normRows(g: backend.StepCtx, ctx: *anyopaque, x: Buf, n: usize) void {
        _ = g;
        _ = ctx;
        std.debug.assert(n != 0 and x.len % n == 0);
        var r: usize = 0;
        while (r < x.len) : (r += n) ew.bufL2norm(x.span(r, n));
    }

    /// Oracle for `matvecPair`: literally two `matvec` calls.  The fused device
    /// path must produce exactly these bytes, so writing the oracle as anything
    /// other than the pair would defeat the purpose.
    fn vMatvecPair(g: backend.StepCtx, ctx: *anyopaque, out: Buf, a: backend.LinearW, b: backend.LinearW, x: Buf) void {
        const r = out.len / 2;
        vMatvec(g, ctx, out.span(0, r), a, x);
        vMatvec(g, ctx, out.span(r, r), b, x);
    }

    fn vScaleVec(g: backend.StepCtx, ctx: *anyopaque, x: Buf, s: f32) void {
        _ = g;
        _ = ctx;
        ew.bufScaleVec(x, s);
    }

    fn vSoftcap(g: backend.StepCtx, ctx: *anyopaque, x: Buf, cap: f32) void {
        _ = g;
        _ = ctx;
        if (cap > 0 and x.len > 0) host_ops.wk_host_softcap(x.slice().ptr, @intCast(x.len), cap);
    }

    /// Oracle for `l2normQkScale`: literally the three calls it replaces, in
    /// the same order.  Keeping it as the composition (rather than a fused
    /// scalar loop) is the point -- the test asserts the device kernel agrees
    /// with the un-fused semantics, so writing the oracle any other way would
    /// hide a drift in either of them.
    fn vL2normQkScale(g: backend.StepCtx, ctx: *anyopaque, x: Buf, nk: usize, kd: usize, k_offset: usize, qscale: f32) void {
        const nb = nk * kd;
        std.debug.assert(nk != 0 and kd != 0);
        std.debug.assert(k_offset >= nb and x.len >= k_offset + nb);
        vL2normRows(g, ctx, x.span(0, nb), kd);
        vL2normRows(g, ctx, x.span(k_offset, nb), kd);
        vScaleVec(g, ctx, x.span(0, nb), qscale);
    }

    fn vSiluInPlace(g: backend.StepCtx, ctx: *anyopaque, x: Buf) void {
        _ = g;
        _ = ctx;
        ew.bufSiluInPlace(x);
    }

    fn vMulSilu(g: backend.StepCtx, ctx: *anyopaque, out: Buf, gate: Buf) void {
        _ = g;
        _ = ctx;
        ew.bufMulSilu(out, gate);
    }

    fn vMulSigmoid(g: backend.StepCtx, ctx: *anyopaque, out: Buf, gate: Buf) void {
        _ = ctx;
        _ = g;
        ew.bufMulSigmoid(out, gate);
    }

    fn vSoftmax(g: backend.StepCtx, ctx: *anyopaque, x: Buf) void {
        _ = ctx;
        _ = g;
        ew.bufSoftmax(x);
    }

    fn vAddResid(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, src: Buf) void {
        _ = ctx;
        _ = g;
        ew.bufAddResid(dst, src);
    }

    fn vSwiglu(g: backend.StepCtx, ctx: *anyopaque, gate: Buf, up: Buf) void {
        _ = ctx;
        _ = g;
        ew.bufSwiglu(gate, up);
    }

    fn vConvStep(g: backend.StepCtx, ctx: *anyopaque, conv: Buf, y: Buf, wconv: Buf, k: usize) void {
        _ = ctx;
        _ = g;
        ew.bufConvStep(conv, y, wconv, k);
    }

    fn vGdnStep(g: backend.StepCtx, ctx: *anyopaque, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf, gamma: f32, beta: f32, vd: usize) void {
        _ = ctx;
        _ = g;
        ew.bufGdnStep(state, k, v, q, km, delta, out, gamma, beta, vd);
    }

    /// Batched `gdnStep`: the `heads` single-row calls, in order, on the same
    /// per-head views.  This IS the reference for the device kernel -- the
    /// arithmetic is `bufGdnStep`'s unchanged, so a bit-identical result to the
    /// engine's old `for (0..nv) exec.gdnStep(...)` loop is the acceptance test,
    /// not a hope.
    ///
    /// The kv-head mapping `kh = h % nk` lives here because it is the loop's
    /// semantics, not a batching detail: on this model nv (48) > nk (16), so
    /// each k/q row is visited 3 times and `gdnStep` reads `q`/`k` but never
    /// writes them, making the repetition a plain re-read.  (Contrast
    /// `l2norm`, which the engine must apply once per repeat because it is not
    /// idempotent.)
    fn vGdnStepRows(g: backend.StepCtx, ctx: *anyopaque, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
                    gamma: Buf, beta: Buf, heads: usize, nk: usize, kd: usize, vd: usize) void {
        _ = ctx;
        _ = g;
        if (heads == 0 or vd == 0 or nk == 0) return;
        // Both are per-head coefficient regions (`gdnGamma`'s output and its
        // in-place sigmoid(b)); the vtable contract is "at least `heads` long".
        std.debug.assert(gamma.len >= heads and beta.len >= heads);
        const gam = gamma.slice();
        const b = beta.slice();
        for (0..heads) |h| {
            const kh = h % nk;
            ew.bufGdnStep(
                state.span(h * kd * vd, kd * vd),
                k.span(kh * kd, kd),
                v.span(h * vd, vd),
                q.span(kh * kd, kd),
                km.span(h * vd, vd),
                delta.span(h * vd, vd),
                out.span(h * vd, vd),
                gam[h],
                b[h],
                vd,
            );
        }
    }

    fn vAttnDecode(g: backend.StepCtx, ctx: *anyopaque, q: Buf, gate: Buf, kcache: Buf, vcache: Buf, att: Buf,
                   gout: Buf, slot: usize, heads: usize, gqa: usize, hd: usize,
                   kv_dim: usize, scale: f32) void {
        vAttnDecodeWindow(g, ctx, q, gate, kcache, vcache, att, gout, slot, 0, heads, gqa, hd, kv_dim, scale);
    }

    fn vCopyRowsStrided(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, rows: usize, width: usize, dst_stride: usize) void {
        _ = g;
        _ = ctx;
        const d = dst.slice();
        const s = src.slice();
        for (0..rows) |r| {
            @memcpy(d[r * dst_stride ..][0..width], s[r * width ..][0..width]);
        }
    }

    fn vRingWrite(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, pos: usize, rows: usize, width: usize, cap: usize) void {
        _ = g;
        _ = ctx;
        const d = dst.slice();
        const s = src.slice();
        for (0..rows) |r| {
            const slot = (pos + r) % cap;
            @memcpy(d[slot * width ..][0..width], s[r * width ..][0..width]);
        }
    }

    fn vTokenConv(g: backend.StepCtx, ctx: *anyopaque, out: Buf, hidden: Buf, coeff: Buf, base: Buf, rows: usize, hidden_size: usize, kernel: usize, groups: usize, side: usize) void {
        _ = g;
        _ = ctx;
        const o = out.slice();
        const h = hidden.slice();
        const co = coeff.slice();
        const ba = base.slice();
        const group_size = hidden_size / groups;
        const per_tok = 2 * kernel * groups;
        for (0..rows) |p| {
            const taps = @min(kernel, p + 1);
            for (0..hidden_size) |c| {
                var acc: f32 = 0;
                const grp = c / group_size;
                for (0..taps) |tap| {
                    const w = co[p * per_tok + side * kernel * groups + tap * groups + grp] +
                        ba[side * kernel * hidden_size + tap * hidden_size + c];
                    acc += w * h[(p - tap) * hidden_size + c];
                }
                o[p * hidden_size + c] = acc;
            }
        }
    }

    fn vAttnBlock(g: backend.StepCtx, ctx: *anyopaque, q: Buf, kcache: Buf, vcache: Buf, out: Buf, pos0: usize, rows: usize, window: usize, ring_cap: usize, heads: usize, gqa: usize, hd: usize, kv_dim: usize, scale: f32) void {
        _ = g;
        _ = ctx;
        const qs = q.slice();
        const ks = kcache.slice();
        const vs = vcache.slice();
        const os = out.slice();
        const row_len = heads * hd;
        const vis_end = pos0 + rows;
        for (0..rows) |t| {
            const p1 = pos0 + t;
            const start = if (window > 0 and p1 + 1 > window) p1 + 1 - window else 0;
            const n = vis_end - start;
            for (0..heads) |h| {
                const kvh = h / gqa;
                const scores = std.heap.page_allocator.alloc(f32, n) catch continue;
                defer std.heap.page_allocator.free(scores);
                var peak: f32 = -std.math.inf(f32);
                for (0..n) |ti| {
                    const key = start + ti;
                    const slot = if (ring_cap > 0) key % ring_cap else key;
                    var dot: f32 = 0;
                    for (0..hd) |j| {
                        dot += qs[t * row_len + h * hd + j] * ks[slot * kv_dim + kvh * hd + j];
                    }
                    scores[ti] = dot * scale;
                    peak = @max(peak, scores[ti]);
                }
                var mass: f32 = 0;
                for (scores) |*sc| {
                    sc.* = @exp(sc.* - peak);
                    mass += sc.*;
                }
                for (0..hd) |j| {
                    var acc: f32 = 0;
                    for (0..n) |ti| {
                        const key = start + ti;
                        const slot = if (ring_cap > 0) key % ring_cap else key;
                        acc += scores[ti] / mass * vs[slot * kv_dim + kvh * hd + j];
                    }
                    os[t * row_len + h * hd + j] = acc;
                }
            }
        }
    }

    fn vAttnDecodeWindow(g: backend.StepCtx, ctx: *anyopaque, q: Buf, gate: Buf, kcache: Buf, vcache: Buf, att: Buf,
                         gout: Buf, slot: usize, window: usize, heads: usize, gqa: usize, hd: usize,
                         kv_dim: usize, scale: f32) void {
        _ = g;
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        switch (self.kv_type) {
            // f32 KV: the historical oracle loop, byte-exact (window=0) / windowed.
            .f32 => ew.bufAttnDecodeWindow(q, gate, kcache, vcache, att, gout, slot, window, heads, gqa, hd, kv_dim, scale),
            // Byte-packed KV: dequant the visible rows into `kv_scratch` (C
            // kernels), then the SAME oracle loop over the dequantized rows.
            else => attnDecodeKv(
                self.kv_type, q, gate,
                @ptrCast(kcache.slice().ptr), @ptrCast(vcache.slice().ptr),
                att, gout, slot, window, heads, gqa, hd, kv_dim, scale, &self.kv_scratch),
        }
    }

    /// CPU oracle for `VTable.gdnStepRowsChunk`: literally `rows` successive
    /// `gdnStepRows` calls, each on the next slice of every strided operand.
    ///
    /// The per-row slices are exactly what the engine's old
    /// `while (t < k) forwardGdnCore(...)` loop passed, so a device kernel that
    /// fuses the loop has something meaningful to be compared against instead
    /// of a copy checked against a copy.
    fn vGdnStepRowsChunk(g: backend.StepCtx, ctx: *anyopaque, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
                         gamma: Buf, beta: Buf, heads: usize, nk: usize, kd: usize, vd: usize,
                         rows: usize, k_stride: usize, v_stride: usize, q_stride: usize) void {
        if (heads == 0 or vd == 0 or nk == 0) return;
        for (0..rows) |t| {
            vGdnStepRows(g, ctx,
                state,
                k.span(t * k_stride, nk * kd),
                v.span(t * v_stride, heads * vd),
                q.span(t * q_stride, nk * kd),
                km.span(t * heads * vd, heads * vd),
                delta.span(t * heads * vd, heads * vd),
                out.span(t * heads * vd, heads * vd),
                gamma.span(t * heads, heads),
                beta.span(t * heads, heads),
                heads, nk, kd, vd);
        }
    }

    /// CPU 参照实现 for `VTable.gdnStepRowsSnap`: 与 `vGdnStepRowsChunk` 相同的
    /// 逐行 `gdnStepRows`，外加每行结束后拷一份 state（槽 `r-1` = 第 r 行之后）。
    /// 拷贝发生在**两行之间**，这正是设备内核必须复现的性质。
    fn vGdnStepRowsSnap(g: backend.StepCtx, ctx: *anyopaque, state: Buf, k: Buf, v: Buf, q: Buf, km: Buf, delta: Buf, out: Buf,
                        gamma: Buf, beta: Buf, snap: Buf, heads: usize, nk: usize, kd: usize, vd: usize,
                        rows: usize, k_stride: usize, v_stride: usize, q_stride: usize) void {
        if (heads == 0 or vd == 0 or nk == 0) return;
        const per = heads * kd * vd;
        for (0..rows) |t| {
            vGdnStepRows(g, ctx,
                state,
                k.span(t * k_stride, nk * kd),
                v.span(t * v_stride, heads * vd),
                q.span(t * q_stride, nk * kd),
                km.span(t * heads * vd, heads * vd),
                delta.span(t * heads * vd, heads * vd),
                out.span(t * heads * vd, heads * vd),
                gamma.span(t * heads, heads),
                beta.span(t * heads, heads),
                heads, nk, kd, vd);
            if (snap.len >= (t + 1) * per) {
                // The fallback is a plain host copy, so the two regions MUST be
                // disjoint: `snap` is the snapshot area, `state` is the running
                // state.  A caller that hands the same memory for both (which a
                // re-pointed `state` view used to do) hits a debug-build panic
                // here and silently corrupts ONE region in a release build.
                std.debug.assert(!bufsOverlap(snap, state));
                @memcpy(snap.slice()[t * per ..][0..per], state.slice()[0..per]);
            }
        }
    }

    /// Whether two backend regions share any byte.  Used by the snapshot oracle to
/// turn "the caller handed overlapping views" into a named failure instead of an
/// `@memcpy arguments alias` panic (or a silent in-place memmove in release).
fn bufsOverlap(a: Buf, b: Buf) bool {
    if (a.len == 0 or b.len == 0) return false;
    const ab = @intFromPtr(a.ptr);
    const bb = @intFromPtr(b.ptr);
    return ab < bb + b.len * @sizeOf(f32) and bb < ab + a.len * @sizeOf(f32);
}

/// CPU oracle for `VTable.attnChunk`: literally the per-row `attnDecode`
    /// calls the engine made before the chunk slot existed, in the same order.
    /// Keeping the naive loop here is what makes a device implementation's
    /// comparison meaningful instead of a copy checked against a copy.
    fn vAttnChunk(g: backend.StepCtx, ctx: *anyopaque, q: Buf, gate: Buf, kcache: Buf, vcache: Buf, att: Buf,
                  gout: Buf, slot0: usize, rows: usize, heads: usize, gqa: usize,
                  hd: usize, kv_dim: usize, scale: f32) void {
        vAttnChunkWindow(g, ctx, q, gate, kcache, vcache, att, gout, slot0, rows, 0, heads, gqa, hd, kv_dim, scale);
    }

    fn vAttnChunkWindow(g: backend.StepCtx, ctx: *anyopaque, q: Buf, gate: Buf, kcache: Buf, vcache: Buf, att: Buf,
                        gout: Buf, slot0: usize, rows: usize, window: usize, heads: usize, gqa: usize,
                        hd: usize, kv_dim: usize, scale: f32) void {
        const row_len = heads * hd;
        var r: usize = 0;
        while (r < rows) : (r += 1) {
            vAttnDecodeWindow(g, ctx,
                q.span(r * row_len, row_len),
                gate.span(r * row_len, row_len),
                kcache, vcache, att,
                gout.span(r * row_len, row_len),
                slot0 + r, window, heads, gqa, hd, kv_dim, scale);
        }
    }

    fn vGdnGamma(g: backend.StepCtx, ctx: *anyopaque, a_raw: Buf, b_raw: Buf, ssm_a: Buf, dt_bias: Buf, gamma: Buf, nv: usize) void {
        _ = ctx;
        _ = g;
        ew.bufGdnGamma(a_raw, b_raw, ssm_a, dt_bias, gamma, nv);
    }

    /// CPU oracle for `VTable.gdnPrefillCore`: literally the per-token calls the
    /// engine used to make, in the same order.  A device backend must reproduce
    /// these numbers; keeping this as the naive loop is what makes that a
    /// meaningful comparison rather than a copy against a copy.
    fn vGdnPrefillCore(g: backend.StepCtx, ctx: *anyopaque, qkv: Buf, conv: Buf, wconv: Buf, ab: Buf,
        ssm_a: Buf, dt_bias: Buf, gamma: Buf, tokens: usize, conv_dim: usize,
        ab_a_offset: usize, ab_b_offset: usize, ab_stride: usize,
        gamma_stride: usize, kq_dim: usize, nv: usize, nk: usize, kd: usize,
        conv_k: usize, eps: f32) void {
        _ = ctx;
        _ = g;
        const qscale = 1.0 / @sqrt(@as(f32, @floatFromInt(kd)));
        var t: usize = 0;
        while (t < tokens) : (t += 1) {
            const qkv_t = qkv.span(t * conv_dim, conv_dim);
            // 1. causal conv + silu over this token's whole conv_dim row.
            ew.bufConvStep(conv, qkv_t, wconv, conv_k);
            // 2. beta (in place) + gamma for this token's heads.
            ew.bufGdnGamma(
                ab.span(ab_a_offset + t * ab_stride, nv),
                ab.span(ab_b_offset + t * ab_stride, nv),
                ssm_a,
                dt_bias,
                gamma.span(t * gamma_stride, nv),
                nv,
            );
            // 3. l2norm(q), l2norm(k), then q *= qscale -- per HEAD, one pass.
            //
            // This must match `Exec.l2normQkScale`, which is what the serial
            // `forwardGdn` uses: that slot normalises `nk` rows of `kd` floats
            // each (`vL2normRows`), NOT the whole `nk*kd` run as one row.
            // `bufL2norm` on the full span divides by `sqrt(sum over 2048)` and
            // multiplies every element by it, which is `sqrt(nk)` times too
            // small for each of the `nk` heads -- a pure magnitude error that
            // leaves the output finite and plausible.
            //
            // This used to be one `bufL2norm` over the whole span, repeated
            // `nk_reps = nv/nk` times; both the span and the repeat were wrong.
            if (nk != 0 and nv % nk == 0) {
                var h: usize = 0;
                while (h < nk) : (h += 1) ew.bufL2norm(qkv_t.span(h * kd, kd));
                h = 0;
                while (h < nk) : (h += 1) ew.bufL2norm(qkv_t.span(kq_dim + h * kd, kd));
                var j: usize = 0;
                while (j < kq_dim) : (j += kd) ew.bufScaleVec(qkv_t.span(j, kd), qscale);
            }
        }
        _ = eps; // the CPU l2norm pins its own eps, exactly as `Exec.l2norm` does
    }

    fn vCopyRange(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, src: Buf) void {
        _ = ctx;
        _ = g;
        ew.bufCopyRange(dst, src);
    }

    /// KV append.  Host memory has no captured schedule, so the slot is
    /// irrelevant here and this is `copyRange` (see `VTable.copyRangeSlot`).
    fn vCopyRangeSlot(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, src: Buf, slot: usize) void {
        _ = slot;
        CpuBackend.vCopyRange(g, ctx, dst, src);
    }

    /// Host regions on this backend, so the split is the plain per-head copy
    /// (`ew.bufDeinterleaveQG`); it exists as a slot only so a device backend
    /// can replace `2*heads` launches with one.
    fn vDeinterleaveQG(g: backend.StepCtx, ctx: *anyopaque, dst_q: Buf, dst_gate: Buf, src: Buf, heads: usize, hd: usize) void {
        _ = ctx;
        _ = g;
        ew.bufDeinterleaveQG(dst_q, dst_gate, src, heads, hd);
    }

    /// CPU oracle for `VTable.deinterleaveQGStrided`: the per-row calls, in row
    /// order.  Pure move, so this is exact, not approximate.
    fn vDeinterleaveQGStrided(g: backend.StepCtx, ctx: *anyopaque, dst_q: Buf, dst_gate: Buf, src: Buf,
                              heads: usize, hd: usize, tokens: usize) void {
        const row_len = heads * hd;
        var t: usize = 0;
        while (t < tokens) : (t += 1) {
            vDeinterleaveQG(g, ctx,
                dst_q.span(t * row_len, row_len),
                dst_gate.span(t * row_len, row_len),
                src.span(t * 2 * row_len, 2 * row_len),
                heads, hd);
        }
    }

    fn vCopyFromHost(g: backend.StepCtx, ctx: *anyopaque, dst: Buf, src: []const f32) void {
        _ = ctx;
        _ = g;
        ew.bufCopyFromHost(dst, src);
    }

    /// Host slices on this backend, so the "copy" is a plain memcpy (and for
    /// the `beta`/`gamma` scalars, the very same region the caller reads).
    fn vCopyOut(g: backend.StepCtx, ctx: *anyopaque, dst: []f32, src: Buf) void {
        _ = ctx;
        _ = g;
        std.debug.assert(dst.len <= src.len);
        @memcpy(dst, src.slice()[0..dst.len]);
    }

    fn vZeroBuf(g: backend.StepCtx, ctx: *anyopaque, buf: Buf) void {
        _ = ctx;
        _ = g;
        @memset(buf.slice(), 0);
    }

    fn vArgmax(g: backend.StepCtx, ctx: *anyopaque, logits: Buf) u32 {
        _ = ctx;
        _ = g;
        return ew.bufArgmax(logits);
    }

    /// Host logits are free to read, so the probability costs one extra pass and
    /// the CPU is a genuine reference for it rather than a "1.0, disabled"
    /// placeholder.
    fn vArgmaxConf(g: backend.StepCtx, ctx: *anyopaque, logits: Buf, p: *f32) u32 {
        _ = g;
        const row = logits.slice();
        if (row.len == 0) {
            p.* = 1.0;
            return 0;
        }
        var best: f32 = -std.math.inf(f32);
        var bi: u32 = 0;
        for (row, 0..) |v, i| {
            if (v > best) {
                best = v;
                bi = @intCast(i);
            }
        }
        var sum: f64 = 0;
        for (row) |v| sum += @exp(@as(f64, v - best));
        p.* = if (sum > 0) @floatCast(1.0 / sum) else 1.0;
        // 草稿链的结果要从这里交回去：`vDraftPick` 读的是这两个字段，而
        // `vDraftStep` 只是把构建跑一遍。CUDA 侧是 `dArgmaxConf` 写的，两边
        // 对称 —— 少写一边的表现就是草稿 token 恒 0、置信度恒 1.0（实测：
        // CPU 后端上 MTP 接受率 0%，而 CUDA 正常）。
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        self.draft_tok = bi;
        self.draft_p = p.*;
        return bi;
    }

    /// CPU oracle for `VTable.argmaxRows`: the same `bufArgmax` per row.  Host
    /// memory has no read-back cost, so this is literally the loop the device
    /// slot replaces -- which is what makes the comparison meaningful.
    fn vArgmaxRows(g: backend.StepCtx, ctx: *anyopaque, logits: Buf, rows: usize, out: []u32) void {
        _ = ctx;
        _ = g;
        const vocab = logits.len / rows;
        std.debug.assert(vocab * rows == logits.len and out.len >= rows);
        for (0..rows) |r| out[r] = ew.bufArgmax(logits.span(r * vocab, vocab));
    }

    fn vSample(g: backend.StepCtx, ctx: *anyopaque, logits: Buf, scratch: Buf, sp: *sampler.Sampler) u32 {
        _ = g;
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        self.sampled = ew.bufSample(logits, scratch, sp);
        return self.sampled;
    }

    fn vSampledToken(ctx: *anyopaque, sp: *sampler.Sampler) u32 {
        _ = sp;
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        return self.sampled;
    }

    /// 草稿链一步（CPU 没有图）：直通构建一遍，`argmaxConf` 就地算出结果。
    fn vDraftStep(ctx: *anyopaque, slot: u8, ctl: backend.GraphCtl) void {
        _ = slot;
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        const build = self.draft_build orelse return;
        build(self.draft_build_ctx orelse return, .{ .kind = .draft, .ctl = ctl });
    }

    fn vDraftPick(ctx: *anyopaque, p: *f32) u32 {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        p.* = self.draft_p;
        return self.draft_tok;
    }

    fn vProbeDump(ctx: *anyopaque, out: []f32) usize {
        _ = ctx;
        _ = out;
        return 0;
    }

    fn vProbeRecord(ctx: *anyopaque, src: backend.Buf) void {
        _ = ctx;
        _ = src;
    }

    fn vSetDraftBuild(ctx: *anyopaque, build: ?*const fn (opctx: *anyopaque, g: backend.StepCtx) void, opctx: *anyopaque) void {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        self.draft_build = build;
        self.draft_build_ctx = opctx;
    }

    /// Load a 1-D f32 weight vector by name and hand back a `Buf` over the
    /// widened copy.  The CPU backend keeps the copy in its own allocator and
    /// the `Buf` is a plain host slice; the CUDA backend overrides this to
    /// upload the same widened bytes to the device and hand back the device
    /// region (see `backend_cuda.zig` `vLoadVecF32`).  `loadTensorF32` is the
    /// single widening/dequant definition, so the CPU path is byte-identical
    /// to the historical engine that called it directly.
    fn vLoadVecF32(ctx: *anyopaque, name: []const u8) backend.LoadError!Buf {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        // `loadTensorF32` can surface a wide error set (every GGUF read error
        // plus `NotMultipleOfBlock` and the allocator's).  Fold it into the
        // backend's `LoadError`: missing tensor and OOM keep their names; every
        // other failure (bad magic, unexpected EOF, a row that is not a whole
        // block, ...) means "this tensor is unusable as a 1-D vector", which
        // is reported as unsupported rather than silently truncated.
        const s = (if (self.source) |src| loadTensorF32View(self.alloc, src, name) else loadTensorF32(self.alloc, self.g, name)) catch |err| {
            return switch (err) {
                error.MissingTensor => error.MissingTensor,
                error.OutOfMemory => error.OutOfMemory,
                else => error.UnsupportedTensorType,
            };
        };
        return Buf.wrap(s);
    }

    fn vFreeVec(ctx: *anyopaque, v: Buf) void {
        const self: *CpuBackend = @ptrCast(@alignCast(ctx));
        if (v.len == 0) return; // `Buf.empty` sentinel: nothing was allocated.
        self.alloc.free(v.slice());
    }

    /// `pub` so a backend that composes (rather than replaces) the CPU
    /// implementation -- see `backend_cuda.zig`'s trampoline stage -- can hand
    /// out the CPU vtable unchanged.  Every target is a free function that
    /// recovers `*CpuBackend` from `ctx`, so the vtable works for any `ctx`
    /// that really points at a `CpuBackend`.
    pub const vtable = backend.Exec.VTable{
        .loadLinear = vLoadLinear,
        .freeLinear = vFreeLinear,
        .loadLora = vLoadLora,
        .freeLora = vFreeLora,
        .invalidateGraphs = vInvalidateGraphs,
        .allocScratch = vAllocScratch,
        .allocScratchK = vAllocScratchK,
        .freeScratch = vFreeScratch,
        .copyRowsCtl = vCopyRowsCtl,
        .copyRowsStrided = vCopyRowsStrided,
        .ringWrite = vRingWrite,
        .tokenConv = vTokenConv,
        .attnBlock = vAttnBlock,
        .dequantRow = vDequantRow,
        .dequantRows = vDequantRows,
        .matvec = vMatvec,
        .matvecPair = vMatvecPair,
        .matvecBatchK = vMatvecBatchK,
        .loraApply = vLoraApply,
        .rmsnorm = vRmsnorm,
        .rmsnormRows = vRmsnormRows,
        .rope64 = vRope64,
        .rope64Rows = vRope64Rows,
        .ropeRows = vRopeRows,
        .ropeRowsPairs = vRopeRowsPairs,
        .l2norm = vL2norm,
        .l2normRows = vL2normRows,
        .scaleVec = vScaleVec,
        .softcap = vSoftcap,
        .l2normQkScale = vL2normQkScale,
        .siluInPlace = vSiluInPlace,
        .mulSilu = vMulSilu,
        .mulSigmoid = vMulSigmoid,
        .softmax = vSoftmax,
        .addResid = vAddResid,
        .swiglu = vSwiglu,
        .convStep = vConvStep,
        .gdnStep = vGdnStep,
        .gdnStepRows = vGdnStepRows,
        .gdnStepRowsChunk = vGdnStepRowsChunk,
        .gdnStepRowsSnap = vGdnStepRowsSnap,
        .loadVecF32 = vLoadVecF32,
        .freeVec = vFreeVec,
        .allocBuf = vAllocBuf,
        .setKvType = vSetKvType,
        .allocKv = vAllocKv,
        .kvAppend = vKvAppend,
        .attnDecode = vAttnDecode,
        .attnDecodeWindow = vAttnDecodeWindow,
        .attnChunk = vAttnChunk,
        .attnChunkWindow = vAttnChunkWindow,
        .gdnGamma = vGdnGamma,
        .gdnPrefillCore = vGdnPrefillCore,
        .copyRange = vCopyRange,
        .copyRangeSlot = vCopyRangeSlot,
        .deinterleaveQG = vDeinterleaveQG,
        .deinterleaveQGStrided = vDeinterleaveQGStrided,
        .copyFromHost = vCopyFromHost,
        .copyOut = vCopyOut,
        .zeroBuf = vZeroBuf,
        .argmax = vArgmax,
        .argmaxConf = vArgmaxConf,
        .argmaxRows = vArgmaxRows,
        .sample = vSample,
        .sampledToken = vSampledToken,
        // 草稿链：CPU 后端没有图，"一步"就是直通构建一遍。构建回调由引擎
        // 登记（见 `VTable.setDraftBuild`），结果由 `vDraftPick` 交回。
        .draftStep = vDraftStep,
        .draftStepDirect = vDraftStep,
        .draftPick = vDraftPick,
        .setDraftBuild = vSetDraftBuild,
        .probeRecord = vProbeRecord,
        .probeDump = vProbeDump,
        .hasGraph = vHasGraph,
        .beginRecord = vBeginRecord,
        .endRecord = vEndRecord,
        .publishCtl = vPublishCtl,
        .launch = vLaunch,
        .setThreads = vSetThreads,
        .profPhase = vProfPhase,
        .profReset = vProfReset,
        .profPrefillEnd = vProfPrefillEnd,
        .name = vName,
        .describe = vDescribe,
        .setTier = vSetTier,
        .reportProfile = vReportProfile,
        .profReport = vProfReport,
    };
};

// ---------------------------------------------------------------------------
// SIMD tier selection
// ---------------------------------------------------------------------------

/// Force a SIMD tier (WUKONG_SIMD_TIER).  Unknown names are ignored so a typo
/// leaves the auto-detected tier in place instead of failing the run.
pub fn setSimdTier(tier_name: []const u8) void {
    const t: simd.Tier = if (std.mem.eql(u8, tier_name, "baseline"))
        .baseline
    else if (std.mem.eql(u8, tier_name, "avx2"))
        .avx2
    else if (std.mem.eql(u8, tier_name, "avx512"))
        .avx512
    else if (std.mem.eql(u8, tier_name, "avx512vnni"))
        .avx512vnni
    else if (std.mem.eql(u8, tier_name, "avx512vbmi"))
        .avx512vbmi
    else
        return;
    simd.force_tier = t;
}

// ---------------------------------------------------------------------------
// Tests: these exercise the kernels, not the model, so they live with the
// kernels (they were in engine.zig before the backend split).
// ---------------------------------------------------------------------------

test "matvecQuant Q8_0 matches f32 matvec on dequantized weights" {
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    const rows = 5;
    const cols = 96; // 3 blocks
    var wq: [rows * cols / q8_0_block_elems * q8_0_block_bytes]u8 = undefined;
    var wf: [rows * cols]f32 = undefined;
    var x: [cols]f32 = undefined;

    // random f32 weights, quantize to Q8_0 blocks, keep f32 dequant copy
    for (0..rows * cols / q8_0_block_elems) |blk| {
        var f32blk: [q8_0_block_elems]f32 = undefined;
        for (&f32blk) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
        try quant.quantizeQ8_0(&f32blk, wq[blk * q8_0_block_bytes ..][0..q8_0_block_bytes]);
        try quant.dequantizeQ8_0(wq[blk * q8_0_block_bytes ..][0..q8_0_block_bytes], wf[blk * q8_0_block_elems ..][0..q8_0_block_elems]);
    }
    for (&x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    const w: QuantRow = .{ .data = &wq, .ttype = .q8_0, .rows = rows, .blocks_per_row = cols / q8_0_block_elems };
    var out_q8: [rows]f32 = undefined;
    var q8scratch: [cols / q8_0_block_elems * q8_0_block_bytes]u8 = undefined;
    var q8kscratch: [q8kScratchBytes(cols)]u8 = undefined;
    matvecQuant(&out_q8, w, &x, &q8kscratch, &q8scratch, null);

    // reference: f32 matvec over dequantized weights AND dequantized x
    // (the q8 path necessarily quantizes x, so feed the same values in)
    var xq: [cols]f32 = undefined;
    for (0..cols / q8_0_block_elems) |blk| {
        try quant.dequantizeQ8_0(q8scratch[blk * q8_0_block_bytes ..][0..q8_0_block_bytes], xq[blk * q8_0_block_elems ..][0..q8_0_block_elems]);
    }
    var out_f32: [rows]f32 = undefined;
    matvecF32(&out_f32, &wf, &xq, null);

    for (out_q8, out_f32) |a, b| {
        // same math (i32 exact per block vs f32 accumulate): tiny rounding only
        try std.testing.expectApproxEqAbs(b, a, @abs(b) * 1e-5 + 1e-4);
    }
}

test "matvecQuant Q8_0 zero x gives zero out" {
    const cols = 32;
    var wq: [2 * q8_0_block_bytes]u8 = undefined;
    const wvals = [3]f32{ 1, 2, 3 } ++ @as([29]f32, @splat(0));
    try quant.quantizeQ8_0(&wvals, wq[0..q8_0_block_bytes]);
    try quant.quantizeQ8_0(&wvals, wq[q8_0_block_bytes..]);
    var x: [cols]f32 = @splat(0);
    var out: [2]f32 = undefined;
    var scratch: [q8_0_block_bytes]u8 = undefined;
    var kscratch: [q8kScratchBytes(cols)]u8 = undefined;
    matvecQuant(&out, .{ .data = &wq, .ttype = .q8_0, .rows = 2, .blocks_per_row = 1 }, &x, &kscratch, &scratch, null);
    try std.testing.expectEqual(@as(f32, 0), out[0]);
    try std.testing.expectEqual(@as(f32, 0), out[1]);
}

test "q8_0 dequantize: hand-computed block" {
    var data: [q8_0_block_bytes]u8 = @splat(0);
    std.mem.writeInt(u16, data[0..2], @bitCast(@as(f16, 1.5)), .little);
    const zeros: [27]i8 = @splat(0);
    const qs = [5]i8{ 0, 1, -1, 32, -128 } ++ zeros;
    for (qs, 0..) |q, i| data[2 + i] = @bitCast(q);
    var out: [32]f32 = undefined;
    try quant.dequantizeQ8_0(&data, &out);
    try std.testing.expectEqual(@as(f32, 0), out[0]);
    try std.testing.expectEqual(@as(f32, 1.5), out[1]);
    try std.testing.expectEqual(@as(f32, -1.5), out[2]);
    try std.testing.expectEqual(@as(f32, 48.0), out[3]);
    try std.testing.expectEqual(@as(f32, -192.0), out[4]);
}

test "q8_0 dequantize rejects bad sizes" {
    var data: [2 * q8_0_block_bytes]u8 = @splat(0);
    var out: [33]f32 = undefined;
    try std.testing.expectError(error.NotMultipleOfBlock, quant.dequantizeQ8_0(&data, &out));
    var out2: [64]f32 = undefined;
    try std.testing.expectError(error.SizeMismatch, quant.dequantizeQ8_0(data[0 .. 2 * q8_0_block_bytes - 1], &out2));
}

test "matvecF32 2x3 hand computed" {
    const m = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const x = [_]f32{ 7, 8, 9 };
    var out: [2]f32 = undefined;
    matvecF32(&out, &m, &x, null);
    try std.testing.expectEqual(@as(f32, 50), out[0]);
    try std.testing.expectEqual(@as(f32, 122), out[1]);
}

test "matvecQuant Q4_0: 256-framed 32-block type matches rowDotQ4_0" {
    // Regression: q4_0 reports blockElems == 32 but GGUF frames its rows as
    // 256-element row-blocks, so `blocks_per_row` is cols/256 while the
    // activation is a Q8_0 (34 B / 32 elems) buffer over the whole row.  Two
    // bugs lived here: an assert demanding bpr == cols/32 (8x too large), and
    // dequantizing only the first 256 elements of a wider row.  Q8_0 alone
    // covers neither, because q8_0 really does have 32-element row-blocks.
    const cols = 256; // exactly one 256-element row-block
    const rows = 1;

    var wq: [rows * 8 * 18]u8 = undefined;
    var x: [cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.25 - 0.75;
    for (0..8) |b| {
        // f16 d, then 16 bytes of packed nibbles; vary per block so a wrong
        // stride or activation window cannot silently match.
        const bits: u16 = @bitCast(@as(f16, 0.0625));
        wq[b * 18 + 0] = @truncate(bits);
        wq[b * 18 + 1] = @truncate(bits >> 8);
        for (0..16) |j| wq[b * 18 + 2 + j] = @truncate(j *% 37 +% b *% 11 +% 5);
    }

    const w: QuantRow = .{ .data = &wq, .ttype = .q4_0, .rows = rows, .blocks_per_row = cols / 256 };
    try std.testing.expectEqual(cols, w.cols());

    var out: [rows]f32 = undefined;
    var q8scratch: [q8ScratchBytes(cols)]u8 = undefined;
    var q8kscratch: [q8kScratchBytes(cols)]u8 = undefined;
    matvecQuant(&out, w, &x, &q8kscratch, &q8scratch, null);

    // The kernel quantizes x to Q8_0; the scalar reference does not, so the
    // two differ by the activation's quantization noise (measured ~0.2% here).
    const ref = quant.rowDotQ4_0(&wq, &x);
    try std.testing.expectApproxEqAbs(ref, out[0], @abs(ref) * 5e-3 + 5e-3);
}

test "dequantRowInto q4_0: every 256-element row-block of a wide row is written" {
    // Regression: `dequantRowFn` writes exactly 256 floats (it loops 0..8 over
    // 8 x 32-element sub-blocks).  Handing a whole 512-element row to one call
    // leaves the second half of the destination untouched -- silent garbage in
    // token embeddings, and on a real 1024-wide model row three quarters of
    // every embedding row stays zero.  Q8_0 has its own path, so a Q8_0-only
    // suite cannot see this.
    const cols = 512; // two 256-element row-blocks
    var wq: [16 * 18]u8 = undefined; // 16 x 32-element blocks
    for (0..16) |b| {
        const bits: u16 = @bitCast(@as(f16, 0.0625));
        wq[b * 18 + 0] = @truncate(bits);
        wq[b * 18 + 1] = @truncate(bits >> 8);
        for (0..16) |j| wq[b * 18 + 2 + j] = @truncate(j *% 13 +% b *% 7 +% 3);
    }

    const w: QuantRow = .{ .data = &wq, .ttype = .q4_0, .rows = 1, .blocks_per_row = cols / 256 };
    try std.testing.expectEqual(cols, w.cols());

    var out: [cols]f32 = @splat(0);
    dequantRowInto(&out, w, 0);

    // The second row-block must be written, not left at the 0 sentinel.
    try std.testing.expect(out[cols - 1] != 0);
    // ...and it must equal a direct 256-element dequant of those same bytes.
    var direct: [256]f32 = undefined;
    dequantRowFnFor(.q4_0).?(wq[8 * 18 ..], &direct);
    for (0..256) |i| try std.testing.expectEqual(direct[i], out[256 + i]);
}

test "gdnPrefillCore equals the per-token primitive sequence" {
    // The whole point of the prefill prelude is that it is CODE MOTION: the same
    // calls, made once for the chunk instead of once per token.  So the oracle
    // for it is literally the per-token loop, and this test pins that equality.
    //
    // Shapes are the 27B GDN geometry shrunk to something a test can hold:
    // nv = 6 value heads, nk = 2 k heads (deliberately nv != nk: an older
    // version of the prelude looped `nv/nk` l2norm passes here, and this shape
    // is what caught it), kd = 4.
    // conv_k is pinned at 4, the only width `ew.convStep` implements.
    const nv: usize = 6;
    const nk: usize = 2;
    const kd: usize = 4;
    const tokens: usize = 5;
    const conv_k: usize = 4;
    const kq_dim = nk * kd;
    const conv_dim = 2 * kq_dim + nv * kd;
    const ab_stride = nv;
    const ab_a_offset: usize = 0;
    const ab_b_offset = tokens * ab_stride;

    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();

    // qkv, the conv history (one token long: conv_k - 1 + 1), weights and the
    // a/b projections.  Two independent copies so the batched run cannot see
    // what the serial run wrote.
    var qkv_batch: [tokens * conv_dim]f32 = undefined;
    var qkv_serial: [tokens * conv_dim]f32 = undefined;
    for (&qkv_batch, 0..) |*v, i| {
        v.* = rand.float(f32) * 2.0 - 1.0;
        qkv_serial[i] = v.*;
    }
    // The conv history is `conv_k - 1` slots per channel, so 3 * conv_dim floats.
    var conv_batch: [3 * conv_dim]f32 = undefined;
    var conv_serial: [3 * conv_dim]f32 = undefined;
    for (&conv_batch, 0..) |*v, i| {
        v.* = rand.float(f32) * 2.0 - 1.0;
        conv_serial[i] = v.*;
    }
    var wconv: [conv_dim * conv_k]f32 = undefined;
    for (&wconv) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
    var ab_batch: [2 * tokens * ab_stride]f32 = undefined;
    var ab_serial: [2 * tokens * ab_stride]f32 = undefined;
    for (&ab_batch, 0..) |*v, i| {
        v.* = rand.float(f32) * 2.0 - 1.0;
        ab_serial[i] = v.*;
    }
    var ssm_a: [nv]f32 = undefined;
    var dt_bias: [nv]f32 = undefined;
    for (&ssm_a) |*v| v.* = -(rand.float(f32) * 2.0 + 0.1);
    for (&dt_bias) |*v| v.* = rand.float(f32) * 3.0 - 1.0;
    var gamma_batch: [tokens * ab_stride]f32 = @splat(std.math.nan(f32));
    var gamma_serial: [tokens * ab_stride]f32 = @splat(std.math.nan(f32));

    const ctx: *anyopaque = undefined;
    CpuBackend.vGdnPrefillCore(.{}, ctx, Buf.wrap(&qkv_batch), Buf.wrap(&conv_batch), Buf.wrap(&wconv),
        Buf.wrap(&ab_batch), Buf.wrap(&ssm_a), Buf.wrap(&dt_bias),
        Buf.wrap(&gamma_batch), tokens, conv_dim, ab_a_offset, ab_b_offset,
        ab_stride, ab_stride, kq_dim, nv, nk, kd, conv_k, 1e-6);

    // ---- reference: exactly what `forwardGdnCore` used to do, per token ----
    const qscale = 1.0 / @sqrt(@as(f32, @floatFromInt(kd)));
    for (0..tokens) |t| {
        const qkv_t = qkv_serial[t * conv_dim ..][0..conv_dim];
        ew.bufConvStep(Buf.wrap(&conv_serial), Buf.wrap(qkv_t), Buf.wrap(&wconv), conv_k);
        ew.bufGdnGamma(
            Buf.wrap(ab_serial[ab_a_offset + t * ab_stride ..][0..nv]),
            Buf.wrap(ab_serial[ab_b_offset + t * ab_stride ..][0..nv]),
            Buf.wrap(&ssm_a),
            Buf.wrap(&dt_bias),
            Buf.wrap(gamma_serial[t * ab_stride ..][0..nv]),
            nv,
        );
        // Per HEAD, one pass -- what `Exec.l2normQkScale` does: `nk` rows of
        // `kd`, not one row of `nk*kd`.
        var hh: usize = 0;
        while (hh < nk) : (hh += 1) ew.bufL2norm(Buf.wrap(qkv_t[hh * kd ..][0..kd]));
        hh = 0;
        while (hh < nk) : (hh += 1) ew.bufL2norm(Buf.wrap(qkv_t[kq_dim + hh * kd ..][0..kd]));
        var jj: usize = 0;
        while (jj < kq_dim) : (jj += kd) ew.bufScaleVec(Buf.wrap(qkv_t[jj..][0..kd]), qscale);
    }

    // The batched path must be bit-identical here: every underlying primitive is
    // per-row independent and the conv walks the tokens in the same ascending
    // order, so there is no reassociation to tolerate.
    try std.testing.expectEqualSlices(f32, &qkv_serial, &qkv_batch);
    try std.testing.expectEqualSlices(f32, &conv_serial, &conv_batch);
    try std.testing.expectEqualSlices(f32, &gamma_serial, &gamma_batch);
    try std.testing.expectEqualSlices(f32, &ab_serial, &ab_batch);
}

test "matvecBatchK equals k single matvec calls" {
    // There was no test here at all, which is how the batched prefill broke
    // silently: `forwardChunk` disagrees with `forwardLogits` by 17.5 in the
    // max logit on the 0.8B model (see `WUKONG_SPEC_TAPS`), and on a 17-token
    // prompt that flips the FIRST sampled token.  `WUKONG_NO_BATCH` produces
    // the correct stream, which points at this operator or its scratch.
    //
    // Contract: `matvecBatchK(out, w, xK, k)` must produce, for every token t,
    // exactly what `matvec(out[t*rows..], w, xK[t*cols..])` produces.  Both
    // quantize the activation the same way (`actQ8_0` over the same row), so
    // the comparison is exact, not approximate.
    const cols = 256;
    const rows = 2;
    const k = 3;

    // Q8_0: 34-byte blocks, one block per 32 elements -> 8 blocks per row.
    var wq: [rows * cols / 32 * 34]u8 = undefined;
    for (0..rows) |r| {
        for (0..cols / 32) |b| {
            const off = (r * (cols / 32) + b) * 34;
            const bits: u16 = @bitCast(@as(f16, 0.03125) * @as(f16, @floatFromInt(1 + b)));
            wq[off] = @truncate(bits);
            wq[off + 1] = @truncate(bits >> 8);
            for (0..32) |j| {
                // Vary per (r, b, j) so a wrong row/block/token stride shows up.
                const q: i8 = @intCast(@as(i32, @intCast((j * 7 + b * 13 + r * 29) % 17)) - 8);
                wq[off + 2 + j] = @bitCast(q);
            }
        }
    }
    const w: QuantRow = .{ .data = &wq, .ttype = .q8_0, .rows = rows, .blocks_per_row = cols / 32 };
    try std.testing.expectEqual(cols, w.cols());

    // Distinct activations per token: a stride bug that reuses token 0's row
    // would otherwise compare equal.
    var xK: [k * cols]f32 = undefined;
    for (0..k) |t| {
        for (0..cols) |c| {
            xK[t * cols + c] = @as(f32, @floatFromInt((c * 3 + t * 31) % 23)) * 0.125 - 1.0;
        }
    }

    var batch: [k * rows]f32 = undefined;
    var q8K: [q8ScratchBytes(cols) * k]u8 = undefined;
    var q8kK: [q8kScratchBytes(cols) * k]u8 = undefined;
    matvecBatchK(&batch, .{ .quant = w }, &xK, k, &q8K, &q8kK, null);

    var single: [k * rows]f32 = undefined;
    for (0..k) |t| {
        var one: [rows]f32 = undefined;
        matvecQuant(&one, w, xK[t * cols ..][0..cols], &q8kK, &q8K, null);
        for (0..rows) |r| single[t * rows + r] = one[r];
    }

    for (0..k * rows) |i| {
        if (batch[i] != single[i]) {
            std.debug.print("matvecBatchK[{d}] = {e}, single = {e}\n", .{ i, batch[i], single[i] });
            return error.BatchDisagreesWithSingle;
        }
    }
}

extern fn ht_mrope64(x: [*]f32, heads: usize, hd: usize, pos: *const [3]u32, base: f32) void;

test "图像交错 RoPE 跨头、频段和旋转尾部对拍" {
    var data: [160]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const before = data;
    const pos = [3]u32{ 9, 12, 17 };
    ht_mrope64(&data, 2, 80, &pos, 10000000);
    for (0..2) |h| for (0..80) |i| {
        const j = i % 32;
        const theta = @as(f64, @floatFromInt(pos[j % 3])) * std.math.pow(f64, 1e7, -@as(f64, @floatFromInt(j)) / 32);
        const a: f64 = before[h * 80 + j];
        const b: f64 = before[h * 80 + j + 32];
        const expected = if (i < 32) a * @cos(theta) - b * @sin(theta) else if (i < 64) a * @sin(theta) + b * @cos(theta) else before[h * 80 + i];
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(expected)), data[h * 80 + i], 0.0002);
    };
}

pub fn canReadRow(kind: gguf.TensorType) bool {
    return switch (kind) {
        .f32, .bf16, .f16, .q8_0 => true,
        else => dequantRowFnFor(kind) != null,
    };
}
pub const MatvecContext = struct {
    a: std.mem.Allocator,
    workers: ?*pool_mod.Pool,
    act: []u8,
    /// 批量专家路径的激活暂存：最多 16 个专家，每个一份量化激活。
    act_multi: []u8,
    pub fn init(a: std.mem.Allocator, io: std.Io, threads: usize, cols: usize) !MatvecContext {
        simd.init();
        const act = try a.alloc(u8, q8kScratchBytes(cols) + 34);
        errdefer a.free(act);
        const max_act = @max(q8ScratchBytes(cols), q8kScratchBytes(cols));
        const act_multi = try a.alloc(u8, 16 * max_act);
        errdefer a.free(act_multi);
        return .{ .a = a, .act = act, .act_multi = act_multi, .workers = try pool_mod.init(io, a, if (threads == 0) 8 else threads) };
    }
    pub fn deinit(o: *MatvecContext) void {
        if (o.workers) |w| pool_mod.deinit(w, o.a);
        o.a.free(o.act);
        o.a.free(o.act_multi);
    }
};
pub fn parallelMap(o: *MatvecContext, ctx: *anyopaque, run: *const fn (*anyopaque, usize) void, count: usize, min_chunk: usize) void {
    if (count == 0) return;
    pool_mod.parallel(o.workers, .{ .map = .{ .ctx = ctx, .run = run, .count = count, .min_chunk = min_chunk } });
}
pub fn readWeightRow(m: backend.Matrix, dst: []f32, id: usize) void {
    if (m.kind == .iq4_nl and c_kernels.cpuHasAvx2() and c_kernels.cpuHasF16c()) {
        const blocks = m.cols / gguf.blockElems(.iq4_nl);
        const offset = id * blocks * gguf.blockBytes(.iq4_nl);
        std.debug.assert(dst.len == m.cols);
        c_kernels.dequant_iq4_nl_avx2(dst.ptr, m.bytes[offset..].ptr, blocks);
        return;
    }
    const rb = m.bytes.len / m.planes / m.rows;
    const data = m.bytes[id * rb ..][0..rb];
    switch (m.kind) {
        .f32 => @memcpy(dst, std.mem.bytesAsSlice(f32, data)),
        .f16, .bf16 => for (dst, std.mem.bytesAsSlice(u16, data)) |*v, b| {
            v.* = if (m.kind == .f16) @as(f16, @bitCast(b)) else @bitCast(@as(u32, b) << 16);
        },
        else => {
            const elems = gguf.rowBlockElems(m.kind);
            const whole = dst.len / elems;
            if (whole != 0) dequantRowInto(dst[0 .. whole * elems], .{ .data = data, .ttype = m.kind, .rows = 1, .blocks_per_row = whole }, 0);
            if (dst.len % elems != 0) {
                // 128 列行只占半个 256 元素计算块。只拷本行的物理块，避免读到下一行。
                const rb_bytes = elems / gguf.blockElems(m.kind) * gguf.blockBytes(m.kind);
                var padded: [256]u8 = @splat(0);
                var values: [256]f32 = undefined;
                const tail = data[whole * rb_bytes ..];
                @memcpy(padded[0..tail.len], tail);
                dequantRowFnFor(m.kind).?(padded[0..rb_bytes], &values);
                @memcpy(dst[whole * elems ..], values[0 .. dst.len % elems]);
            }
        },
    }
}
test "IQ4_NL 物理行覆盖短行、跨计算块和非对齐行首" {
    const max_cols = 288;
    var storage: [1 + 2 * (max_cols / 32) * 18]u8 = undefined;
    for ([_]usize{ 32, 128, 256, max_cols }) |cols| {
        const rb = cols / 32 * 18;
        const data = storage[1..][0 .. 2 * rb];
        @memset(data[0..rb], 0);
        for (0..cols / 32) |b| {
            const block = data[rb + b * 18 ..][0..18];
            const scales = [_]u16{ 0x3c00, 0xb400, 0x0001, 0x8000 };
            std.mem.writeInt(u16, block[0..2], scales[b % scales.len], .little);
            for (block[2..], 0..) |*v, i| v.* = @truncate((i + b) * 29);
        }
        const m = backend.Matrix{ .kind = .iq4_nl, .planes = 1, .rows = 2, .cols = cols, .bytes = data };
        var actual: [max_cols]f32 = undefined;
        readWeightRow(m, actual[0..cols], 1);
        for (0..cols) |i| {
            const block = data[rb + i / 32 * 18 ..][0..18];
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, block[0..2], .little))));
            const pair = block[2 + i % 16];
            const code = if (i % 32 < 16) pair & 15 else pair >> 4;
            const expected = d * @as(f32, @floatFromInt(quant.kvalues_iq4nl[code]));
            try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(actual[i])));
        }
    }
}
pub fn matvecPlane(o: *MatvecContext, m: backend.Matrix, dst: []f32, x: []const f32, offset: usize) void {
    const rows = dst.len;
    const n = m.cols;
    const data = m.bytes[offset..];
    if (m.kind == .f32) {
        matvecF32(dst, std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(data[0 .. rows * n * 4]))), x, o.workers);
        return;
    }
    if (m.kind == .bf16 or m.kind == .f16) {
        pool_mod.parallel(o.workers, .{ .w16 = .{ .out = dst.ptr, .data = data, .x = x.ptr, .x_len = n, .cols = n, .rows = rows, .k = 1, .dot = if (m.kind == .bf16) simd_api.dotBf16F32 else simd_api.dotF16F32 } });
        return;
    }
    const row_block = gguf.rowBlockElems(m.kind);
    if (m.kind != .nvfp4 and n % row_block == 0) {
        matvecQuant(dst, .{ .data = data, .ttype = m.kind, .rows = rows, .blocks_per_row = n / row_block }, x, o.act, o.act, o.workers);
        return;
    }
    // NVFP4 的 64 元素物理块使用 Q8_0 激活；其余短行也按物理块计数。
    const dot = switch (m.kind) {
        .nvfp4 => simd.d32row.nvfp4_q8_0,
        .q4_0 => simd.d32row.q4_0_q8_0,
        .q5_0 => simd.d32row.q5_0_q8_0,
        .iq4_nl => simd.d32row.iq4_nl_q8_0,
        // Q2_0 的 64 元素块跨两个 Q8_0 激活块；640 列的 down 投影走这里。
        .q2_0 => simd.d32row.q2_0_q8_0,
        else => unreachable,
    };
    simd.actQ8_0(n, x.ptr, o.act.ptr);
    pool_mod.parallel(o.workers, .{ .quantN = .{ .act_block = .b32, .out = dst.ptr, .data = data, .act = o.act.ptr, .act_len = o.act.len, .blk_bytes = gguf.blockBytes(m.kind), .blk_elems = gguf.blockElems(m.kind), .bpr = n / 256, .cols = n, .rows = rows, .k = 1, .dot32 = dot, .dot256 = undefined } });
}

fn matvecExpertsFallback(o: *MatvecContext, m: backend.Matrix, planes: []const usize, xs: []const []const f32, out: []f32) void {
    const stride = m.bytes.len / m.planes;
    for (planes, 0..) |p, i| matvecPlane(o, m, out[i * m.rows ..][0..m.rows], xs[if (xs.len == 1) 0 else i], p * stride);
}

/// 一个层里多个专家的同一种投影合并成一次 pool 任务。
/// `xs.len == 1` 表示所有专家共用同一输入（gate/up）；否则每个专家一份。
/// 输出按专家优先排列：`out[e * m.rows + r]`。
pub fn matvecExperts(o: *MatvecContext, m: backend.Matrix, planes: []const usize, xs: []const []const f32, out: []f32) void {
    matvecExpertsImpl(o, m, planes, xs, out, null);
}
pub fn matvecExpertsGrouped(o: *MatvecContext, m: backend.Matrix, planes: []const usize, xs: []const []const f32, out: []f32, groups: ?[]const usize) void {
    matvecExpertsImpl(o, m, planes, xs, out, groups);
}
fn matvecExpertsImpl(o: *MatvecContext, m: backend.Matrix, planes: []const usize, xs: []const []const f32, out: []f32, groups: ?[]const usize) void {
    const count = planes.len;
    std.debug.assert(count > 0 and out.len == count * m.rows);
    std.debug.assert(xs.len == 1 or xs.len == count);
    const n = m.cols;
    const family = actFamily(m.kind);
    const use_b32 = family == .q8_0 and n % gguf.blockElems(m.kind) == 0;
    const use_b256 = family == .q8_k and n % gguf.blockElems(m.kind) == 0;
    const dot32: ?simd_api.Dot32 = if (use_b32) switch (m.kind) {
        .q8_0 => simd.d32row.q8_0_q8_0,
        .q4_0 => simd.d32row.q4_0_q8_0,
        .q4_1 => simd.d32row.q4_1_q8_0,
        .iq4_nl => simd.d32row.iq4_nl_q8_0,
        .q5_0 => simd.d32row.q5_0_q8_0,
        .q5_1 => simd.d32row.q5_1_q8_0,
        .q1_0 => simd.d32row.q1_0_q8_0,
        .q2_0 => simd.d32row.q2_0_q8_0,
        .mxfp4 => simd.d32row.mxfp4_q8_0,
        .nvfp4 => simd.d32row.nvfp4_q8_0,
        .f16 => simd.d32row.f16_q8_0,
        .bf16 => simd.d32row.bf16_q8_0,
        else => null,
    } else null;
    const dot256: ?simd_api.Dot256 = if (use_b256) switch (m.kind) {
        .q2_k => simd.d256.q2_k_q8_k,
        .q3_k => simd.d256.q3_k_q8_k,
        .q4_k => simd.d256.q4_k_q8_k,
        .q5_k => simd.d256.q5_k_q8_k,
        .q6_k => simd.d256.q6_k_q8_k,
        .iq2_xxs => simd.diq.iq2_xxs_q8_k,
        .iq2_xs => simd.diq.iq2_xs_q8_k,
        .iq2_s => simd.diq.iq2_s_q8_k,
        .iq3_xxs => simd.diq.iq3_xxs_q8_k,
        .iq3_s => simd.diq.iq3_s_q8_k,
        .iq1_s => simd.diq.iq1_s_q8_k,
        .iq1_m => simd.diq.iq1_m_q8_k,
        .iq4_xs => simd.diq.iq4_xs_q8_k,
        else => null,
    } else null;
    if ((!use_b32 or dot32 == null) and (!use_b256 or dot256 == null)) {
        matvecExpertsFallback(o, m, planes, xs, out);
        return;
    }
    const act_len = if (use_b32) q8ScratchBytes(n) else q8kScratchBytes(n);
    if (count * act_len > o.act_multi.len) {
        const replacement = o.a.alloc(u8, count * act_len) catch {
            matvecExpertsFallback(o, m, planes, xs, out);
            return;
        };
        o.a.free(o.act_multi);
        o.act_multi = replacement;
    }
    const shared = xs.len == 1;
    const nact = if (shared) 1 else count;
    for (0..nact) |i| {
        const src = xs[if (shared) 0 else i];
        const dst = o.act_multi[i * act_len ..][0..act_len];
        if (use_b32) simd.actQ8_0(n, src.ptr, dst.ptr) else simd.actQ8_K(n, src.ptr, dst.ptr);
    }
    pool_mod.parallel(o.workers, .{ .quant_experts = .{
        .act_block = if (use_b32) .b32 else .b256,
        .out = out.ptr,
        .data = m.bytes,
        .planes = planes.ptr,
        .stride = m.bytes.len / m.planes,
        .act = o.act_multi.ptr,
        .act_len = if (shared) 0 else act_len,
        .groups = if (groups) |g| g.ptr else null,
        .group_count = if (groups) |g| g.len - 1 else 0,
        .blk_bytes = gguf.blockBytes(m.kind),
        .blk_elems = gguf.blockElems(m.kind),
        .bpr = n / gguf.rowBlockElems(m.kind),
        .cols = n,
        .rows = m.rows,
        .count = count,
        .iq3_xxs_multi = groups != null and m.kind == .iq3_xxs and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_MULTI") orelse "1", "1")),
        .iq3_s_multi = groups != null and m.kind == .iq3_s and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_MULTI") orelse "1", "1")),
        .iq4_xs_multi = groups != null and m.kind == .iq4_xs and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma(),
        .q4_k_multi = groups != null and m.kind == .q4_k and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma(),
        .iq3_xxs_rows4 = m.kind == .iq3_xxs and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_ROWS4") orelse "1", "1")),
        .iq3_s_rows4 = m.kind == .iq3_s and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_ROWS4") orelse "1", "1")),
        .dot32 = dot32 orelse undefined,
        .dot256 = dot256 orelse undefined,
    } });
}

pub fn matvecExperts2(o: *MatvecContext, m0: backend.Matrix, m1: backend.Matrix, planes: []const usize, x: []const f32, out0: []f32, out1: []f32) void {
    const count = planes.len;
    std.debug.assert(out0.len == count * m0.rows and out1.len == count * m1.rows);
    if (m0.kind != m1.kind or m0.cols != m1.cols or m0.rows != m1.rows) {
        const shared = [_][]const f32{x};
        matvecExperts(o, m0, planes, &shared, out0);
        matvecExperts(o, m1, planes, &shared, out1);
        return;
    }
    const n = m0.cols;
    const family = actFamily(m0.kind);
    const use_b32 = family == .q8_0 and n % gguf.blockElems(m0.kind) == 0;
    const use_b256 = family == .q8_k and n % gguf.blockElems(m0.kind) == 0;
    const dot32: ?simd_api.Dot32 = if (use_b32) switch (m0.kind) {
        .q8_0 => simd.d32row.q8_0_q8_0,
        .q4_0 => simd.d32row.q4_0_q8_0,
        .q4_1 => simd.d32row.q4_1_q8_0,
        .iq4_nl => simd.d32row.iq4_nl_q8_0,
        .q5_0 => simd.d32row.q5_0_q8_0,
        .q5_1 => simd.d32row.q5_1_q8_0,
        .q1_0 => simd.d32row.q1_0_q8_0,
        .q2_0 => simd.d32row.q2_0_q8_0,
        .mxfp4 => simd.d32row.mxfp4_q8_0,
        .nvfp4 => simd.d32row.nvfp4_q8_0,
        .f16 => simd.d32row.f16_q8_0,
        .bf16 => simd.d32row.bf16_q8_0,
        else => null,
    } else null;
    const dot256: ?simd_api.Dot256 = if (use_b256) switch (m0.kind) {
        .q2_k => simd.d256.q2_k_q8_k,
        .q3_k => simd.d256.q3_k_q8_k,
        .q4_k => simd.d256.q4_k_q8_k,
        .q5_k => simd.d256.q5_k_q8_k,
        .q6_k => simd.d256.q6_k_q8_k,
        .iq2_xxs => simd.diq.iq2_xxs_q8_k,
        .iq2_xs => simd.diq.iq2_xs_q8_k,
        .iq2_s => simd.diq.iq2_s_q8_k,
        .iq3_xxs => simd.diq.iq3_xxs_q8_k,
        .iq3_s => simd.diq.iq3_s_q8_k,
        .iq1_s => simd.diq.iq1_s_q8_k,
        .iq1_m => simd.diq.iq1_m_q8_k,
        .iq4_xs => simd.diq.iq4_xs_q8_k,
        else => null,
    } else null;
    const act_len = if (use_b32) q8ScratchBytes(n) else q8kScratchBytes(n);
    const no_dot = (!use_b32 or dot32 == null) and (!use_b256 or dot256 == null);
    if (no_dot or act_len > o.act_multi.len) {
        const shared = [_][]const f32{x};
        matvecExperts(o, m0, planes, &shared, out0);
        matvecExperts(o, m1, planes, &shared, out1);
        return;
    }
    const dst = o.act_multi[0..act_len];
    if (use_b32) simd.actQ8_0(n, x.ptr, dst.ptr) else simd.actQ8_K(n, x.ptr, dst.ptr);
    pool_mod.parallel(o.workers, .{ .quant_experts2 = .{
        .act_block = if (use_b32) .b32 else .b256,
        .out0 = out0.ptr,
        .data0 = m0.bytes,
        .stride0 = m0.bytes.len / m0.planes,
        .out1 = out1.ptr,
        .data1 = m1.bytes,
        .stride1 = m1.bytes.len / m1.planes,
        .planes = planes.ptr,
        .act = o.act_multi.ptr,
        .blk_bytes = gguf.blockBytes(m0.kind),
        .blk_elems = gguf.blockElems(m0.kind),
        .bpr = n / gguf.rowBlockElems(m0.kind),
        .cols = n,
        .rows = m0.rows,
        .count = count,
        .iq3_xxs_rows4 = m0.kind == .iq3_xxs and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_ROWS4") orelse "1", "1")),
        .iq3_s_rows4 = m0.kind == .iq3_s and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_ROWS4") orelse "1", "1")),
        .dot32 = dot32 orelse undefined,
        .dot256 = dot256 orelse undefined,
    } });
}


pub fn decodeHostIq3(kind: u8, src: []const u8, dst: []u8, blocks: usize) void {
    c_kernels.decodeIq3Dec(kind, src, dst, blocks);
}

fn ensureActMulti(o: *MatvecContext, needed: usize) bool {
    if (o.act_multi.len >= needed) return true;
    const replacement = o.a.alloc(u8, needed) catch return false;
    o.a.free(o.act_multi);
    o.act_multi = replacement;
    return true;
}

/// 预解码 4-bit IQ3 权重上的单投影 matvec（`dec` 与 `m.planes` 个专家对应）。
/// `dec_kind` 1=IQ3_XXS LUT，2=IQ3_S LUT；不支持时返回 false 由调用方回退。
pub fn matvecExpertsDec(o: *MatvecContext, m: backend.Matrix, dec: []const u8, planes: []const usize, xs: []const []const f32, out: []f32, dec_kind: u8) bool {
    if (dec_kind == 0 or !c_kernels.cpuHasAvx2() or !c_kernels.cpuHasFma()) return false;
    const count = planes.len;
    if (count == 0 or out.len != count * m.rows or (xs.len != 1 and xs.len != count)) return false;
    const n = m.cols;
    if (n % 256 != 0) return false;
    const bpr = n / 256;
    const plane_dec = m.rows * bpr * 140;
    if (dec.len < plane_dec * m.planes) return false;
    const act_len = q8kScratchBytes(n);
    if (!ensureActMulti(o, count * act_len)) return false;
    const shared = xs.len == 1;
    const nact = if (shared) 1 else count;
    for (0..nact) |i| {
        const src = xs[if (shared) 0 else i];
        const dst = o.act_multi[i * act_len ..][0..act_len];
        simd.actQ8_K(n, src.ptr, dst.ptr);
    }
    pool_mod.parallel(o.workers, .{ .quant_experts = .{
        .act_block = .b256,
        .out = out.ptr,
        .data = dec,
        .planes = planes.ptr,
        .stride = plane_dec,
        .act = o.act_multi.ptr,
        .act_len = if (shared) 0 else act_len,
        .blk_bytes = 140,
        .blk_elems = 256,
        .bpr = bpr,
        .cols = n,
        .rows = m.rows,
        .count = count,
        .dec_kind = dec_kind,
        .dot32 = undefined,
        .dot256 = undefined,
    } });
    return true;
}

/// 与 matvecExperts2 对应：gate/up 两个投影共用输入，都走预解码格式。
pub fn matvecExperts2Dec(o: *MatvecContext, m0: backend.Matrix, dec0: []const u8, m1: backend.Matrix, dec1: []const u8, planes: []const usize, x: []const f32, out0: []f32, out1: []f32, dec_kind: u8) bool {
    if (dec_kind == 0 or !c_kernels.cpuHasAvx2() or !c_kernels.cpuHasFma()) return false;
    const count = planes.len;
    if (count == 0 or out0.len != count * m0.rows or out1.len != count * m1.rows) return false;
    if (m0.kind != m1.kind or m0.cols != m1.cols or m0.rows != m1.rows) return false;
    const n = m0.cols;
    if (n % 256 != 0) return false;
    const bpr = n / 256;
    const plane_dec = m0.rows * bpr * 140;
    if (dec0.len < plane_dec * m0.planes or dec1.len < plane_dec * m0.planes) return false;
    const act_len = q8kScratchBytes(n);
    if (!ensureActMulti(o, act_len)) return false;
    simd.actQ8_K(n, x.ptr, o.act_multi.ptr);
    pool_mod.parallel(o.workers, .{ .quant_experts2 = .{
        .act_block = .b256,
        .out0 = out0.ptr,
        .data0 = dec0,
        .stride0 = plane_dec,
        .out1 = out1.ptr,
        .data1 = dec1,
        .stride1 = plane_dec,
        .planes = planes.ptr,
        .act = o.act_multi.ptr,
        .blk_bytes = 140,
        .blk_elems = 256,
        .bpr = bpr,
        .cols = n,
        .rows = m0.rows,
        .count = count,
        .dec_kind = dec_kind,
        .dot32 = undefined,
        .dot256 = undefined,
    } });
    return true;
}

fn matvecExperts2BatchFallback(o: *MatvecContext, m0: backend.Matrix, m1: backend.Matrix, planes: []const usize, token_rows: []const usize, x: []const f32, out0: []f32, out1: []f32) void {
    for (planes, token_rows, 0..) |plane, token, j| {
        const one = [_]usize{plane};
        matvecExperts2(o, m0, m1, &one, x[token * m0.cols ..][0..m0.cols], out0[j * m0.rows ..][0..m0.rows], out1[j * m1.rows ..][0..m1.rows]);
    }
}

// 每个 token 的激活量化一次，整层所有冷专家的 gate/up 共用一次线程池任务。
pub fn matvecExperts2Batch(o: *MatvecContext, m0: backend.Matrix, m1: backend.Matrix, planes: []const usize, token_rows: []const usize, x: []const f32, out0: []f32, out1: []f32, groups: ?[]const usize) void {
    const count = planes.len;
    std.debug.assert(token_rows.len == count and x.len % m0.cols == 0);
    std.debug.assert(out0.len == count * m0.rows and out1.len == count * m1.rows);
    if (m0.kind != m1.kind or m0.cols != m1.cols or m0.rows != m1.rows) {
        for (planes, token_rows, 0..) |plane, token, j| {
            const one = [_]usize{plane};
            matvecExperts2(o, m0, m1, &one, x[token * m0.cols ..][0..m0.cols], out0[j * m0.rows ..][0..m0.rows], out1[j * m1.rows ..][0..m1.rows]);
        }
        return;
    }
    const n = m0.cols;
    const family = actFamily(m0.kind);
    const use_b32 = family == .q8_0 and n % gguf.blockElems(m0.kind) == 0;
    const use_b256 = family == .q8_k and n % gguf.blockElems(m0.kind) == 0;
    const dot32: ?simd_api.Dot32 = if (use_b32) switch (m0.kind) {
        .q8_0 => simd.d32row.q8_0_q8_0,
        .q4_0 => simd.d32row.q4_0_q8_0,
        .q4_1 => simd.d32row.q4_1_q8_0,
        .iq4_nl => simd.d32row.iq4_nl_q8_0,
        .q5_0 => simd.d32row.q5_0_q8_0,
        .q5_1 => simd.d32row.q5_1_q8_0,
        .q1_0 => simd.d32row.q1_0_q8_0,
        .q2_0 => simd.d32row.q2_0_q8_0,
        .mxfp4 => simd.d32row.mxfp4_q8_0,
        .nvfp4 => simd.d32row.nvfp4_q8_0,
        .f16 => simd.d32row.f16_q8_0,
        .bf16 => simd.d32row.bf16_q8_0,
        else => null,
    } else null;
    const dot256: ?simd_api.Dot256 = if (use_b256) switch (m0.kind) {
        .q2_k => simd.d256.q2_k_q8_k,
        .q3_k => simd.d256.q3_k_q8_k,
        .q4_k => simd.d256.q4_k_q8_k,
        .q5_k => simd.d256.q5_k_q8_k,
        .q6_k => simd.d256.q6_k_q8_k,
        .iq2_xxs => simd.diq.iq2_xxs_q8_k,
        .iq2_xs => simd.diq.iq2_xs_q8_k,
        .iq2_s => simd.diq.iq2_s_q8_k,
        .iq3_xxs => simd.diq.iq3_xxs_q8_k,
        .iq3_s => simd.diq.iq3_s_q8_k,
        .iq1_s => simd.diq.iq1_s_q8_k,
        .iq1_m => simd.diq.iq1_m_q8_k,
        .iq4_xs => simd.diq.iq4_xs_q8_k,
        else => null,
    } else null;
    const act_len = if (use_b32) q8ScratchBytes(n) else q8kScratchBytes(n);
    const no_dot = (!use_b32 or dot32 == null) and (!use_b256 or dot256 == null);
    const input_count = x.len / n;
    const required = std.math.mul(usize, input_count, act_len) catch {
        matvecExperts2BatchFallback(o, m0, m1, planes, token_rows, x, out0, out1);
        return;
    };
    if (!no_dot and required > o.act_multi.len) {
        const replacement = o.a.alloc(u8, required) catch {
            matvecExperts2BatchFallback(o, m0, m1, planes, token_rows, x, out0, out1);
            return;
        };
        o.a.free(o.act_multi);
        o.act_multi = replacement;
    }
    if (no_dot) {
        for (planes, token_rows, 0..) |plane, token, j| {
            const one = [_]usize{plane};
            matvecExperts2(o, m0, m1, &one, x[token * m0.cols ..][0..m0.cols], out0[j * m0.rows ..][0..m0.rows], out1[j * m1.rows ..][0..m1.rows]);
        }
        return;
    }
    for (0..input_count) |i| {
        const dst = o.act_multi[i * act_len ..][0..act_len];
        const input = x[i * n ..][0..n];
        if (use_b32) simd.actQ8_0(n, input.ptr, dst.ptr) else simd.actQ8_K(n, input.ptr, dst.ptr);
    }
    pool_mod.parallel(o.workers, .{ .quant_experts2 = .{
        .act_block = if (use_b32) .b32 else .b256,
        .out0 = out0.ptr,
        .data0 = m0.bytes,
        .stride0 = m0.bytes.len / m0.planes,
        .out1 = out1.ptr,
        .data1 = m1.bytes,
        .stride1 = m1.bytes.len / m1.planes,
        .planes = planes.ptr,
        .act = o.act_multi.ptr,
        .act_rows = token_rows.ptr,
        .act_len = act_len,
        .groups = if (groups) |g| g.ptr else null,
        .group_count = if (groups) |g| g.len - 1 else 0,
        .iq2s_multi = groups != null and m0.kind == .iq2_s and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ2S_MULTI") orelse "1", "1")),
        .iq3_xxs_multi = groups != null and m0.kind == .iq3_xxs and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_MULTI") orelse "1", "1")),
        .iq3_s_multi = groups != null and m0.kind == .iq3_s and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_MULTI") orelse "1", "1")),
        .iq4_xs_multi = groups != null and m0.kind == .iq4_xs and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma(),
        .q4_k_multi = groups != null and m0.kind == .q4_k and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma(),
        .iq3_xxs_rows4 = m0.kind == .iq3_xxs and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_ROWS4") orelse "1", "1")),
        .iq3_s_rows4 = m0.kind == .iq3_s and c_kernels.cpuHasAvx2() and c_kernels.cpuHasFma() and (@import("builtin").is_test or std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_CPU_IQ3_ROWS4") orelse "1", "1")),
        .blk_bytes = gguf.blockBytes(m0.kind),
        .blk_elems = gguf.blockElems(m0.kind),
        .bpr = n / gguf.rowBlockElems(m0.kind),
        .cols = n,
        .rows = m0.rows,
        .count = count,
        .dot32 = dot32 orelse undefined,
        .dot256 = dot256 orelse undefined,
    } });
}

pub fn mulMatVecId(o: *MatvecContext, m: backend.Matrix, ids: []const c_int, x: backend.Buf, y: backend.Buf) void {    const repeat = ids.len / (x.len / m.cols);
    const stride = m.bytes.len / m.planes;
    for (ids, 0..) |id, slot| {
        const input = x.span(slot / repeat * m.cols, m.cols);
        matvecPlane(o, m, y.span(slot * m.rows, m.rows).slice(), input.slice(), stride * @as(usize, @intCast(id)));
    }
}

pub fn situRows(pair: backend.Buf, y: backend.Buf, scales: []const f32, beta: f32, limit: f32) void {
    const width = y.len / scales.len;
    for (scales, 0..) |scale, i| {
        const row = pair.span(i * 2 * width, 2 * width);
        @import("host_ops.zig").wk_host_situ(row.ptr, y.ptr + i * width, @intCast(width), scale, beta, limit);
    }
}
pub fn weightedSumRows(x: backend.Buf, y: backend.Buf, scales: []const f32, top: usize) void {
    const width = x.len / scales.len;
    @memset(y.slice(), 0);
    for (scales, 0..) |scale, i| @import("host_ops.zig").wk_host_axpy(y.ptr + i / top * width, x.ptr + i * width, @intCast(width), scale);
}

test "专家双投影批量与两次单投影逐元素一致" {
    const a = std.testing.allocator;
    const cols = 640;
    const rows = 4;
    const planes = 3;
    const blocks = cols / 64;
    var bytes: [planes * rows * blocks * 18]u8 = undefined;
    for (&bytes, 0..) |*v, i| v.* = @truncate(i * 29 + 7);
    for (0..planes * rows * blocks) |b| {
        bytes[b * 18] = 0x00;
        bytes[b * 18 + 1] = 0x3c;
    }
    var x: [cols]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast((i * 17) % 101)) - 50);
    const m = backend.Matrix{ .kind = .q2_0, .cols = cols, .rows = rows, .planes = planes, .bytes = &bytes };
    var o = try MatvecContext.init(a, std.testing.io, 4, cols);
    defer o.deinit();
    const ids = [_]usize{ 2, 0, 1, 2 };
    const shared = [_][]const f32{&x};
    var single0: [ids.len * rows]f32 = undefined;
    var single1: [ids.len * rows]f32 = undefined;
    matvecExperts(&o, m, &ids, &shared, &single0);
    matvecExperts(&o, m, &ids, &shared, &single1);
    var both0: [ids.len * rows]f32 = undefined;
    var both1: [ids.len * rows]f32 = undefined;
    matvecExperts2(&o, m, m, &ids, &x, &both0, &both1);
    try std.testing.expectEqualSlices(f32, &single0, &both0);
    try std.testing.expectEqualSlices(f32, &single1, &both1);
}

test "跨 token 专家双投影和大批次逐项等于原路径" {
    const a = std.testing.allocator;
    const cols = 640;
    const rows = 4;
    const experts = 3;
    const tokens = 20;
    const routes = 30;
    const blocks = cols / 64;
    var bytes: [experts * rows * blocks * 18]u8 = undefined;
    for (&bytes, 0..) |*v, i| v.* = @truncate(i * 29 + 7);
    for (0..experts * rows * blocks) |j| { bytes[j * 18] = 0; bytes[j * 18 + 1] = 0x3c; }
    var inputs: [tokens * cols]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast((i * 17) % 101)) - 50);
    var ids: [routes]usize = undefined;
    var token_rows: [routes]usize = undefined;
    var xs: [routes][]const f32 = undefined;
    for (0..routes) |i| { ids[i] = i / 10; token_rows[i] = (i * 11) % tokens; xs[i] = inputs[token_rows[i] * cols ..][0..cols]; }
    const m = backend.Matrix{ .kind = .q2_0, .cols = cols, .rows = rows, .planes = experts, .bytes = &bytes };
    var o = try MatvecContext.init(a, std.testing.io, 4, cols);
    defer o.deinit();
    var gate: [routes * rows]f32 = undefined;
    var up: [routes * rows]f32 = undefined;
    var down: [routes * rows]f32 = undefined;
    matvecExperts2Batch(&o, m, m, &ids, &token_rows, &inputs, &gate, &up, &.{ 0, 10, 20, 30 });
    matvecExpertsGrouped(&o, m, &ids, &xs, &down, &.{ 0, 10, 20, 30 });
    for (0..routes) |i| {
        const one = [_]usize{ids[i]};
        var ref_gate: [rows]f32 = undefined;
        var ref_up: [rows]f32 = undefined;
        matvecExperts2(&o, m, m, &one, xs[i], &ref_gate, &ref_up);
        try std.testing.expectEqualSlices(f32, &ref_gate, gate[i * rows ..][0..rows]);
        try std.testing.expectEqualSlices(f32, &ref_up, up[i * rows ..][0..rows]);
        try std.testing.expectEqualSlices(f32, &ref_gate, down[i * rows ..][0..rows]);
    }
}

test "跨 token IQ3 专家使用 Q8_K 激活与逐项计算一致" {
    const a = std.testing.allocator;
    const cols = 256;
    const rows = 4;
    const experts = 3;
    const tokens = 20;
    const routes = 30;
    const file = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "testdata/udtest/IQ3_XXS.bin", a, .limited(64 << 10));
    defer a.free(file);
    const bytes = file[0 .. experts * rows * gguf.blockBytes(.iq3_xxs)];
    const m = backend.Matrix{ .kind = .iq3_xxs, .cols = cols, .rows = rows, .planes = experts, .bytes = bytes };
    var inputs: [tokens * cols]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast((i * 17) % 101)) - 50);
    var ids: [routes]usize = undefined;
    var token_rows: [routes]usize = undefined;
    for (0..routes) |i| { ids[i] = i / 10; token_rows[i] = (i * 11) % tokens; }
    var o = try MatvecContext.init(a, std.testing.io, 4, cols);
    defer o.deinit();
    var gate: [routes * rows]f32 = undefined;
    var up: [routes * rows]f32 = undefined;
    matvecExperts2Batch(&o, m, m, &ids, &token_rows, &inputs, &gate, &up, &.{ 0, 10, 20, 30 });
    for (0..routes) |i| {
        const one = [_]usize{ids[i]};
        var ref_gate: [rows]f32 = undefined;
        var ref_up: [rows]f32 = undefined;
        matvecExperts2(&o, m, m, &one, inputs[token_rows[i] * cols ..][0..cols], &ref_gate, &ref_up);
        try std.testing.expectEqualSlices(f32, &ref_gate, gate[i * rows ..][0..rows]);
        try std.testing.expectEqualSlices(f32, &ref_up, up[i * rows ..][0..rows]);
    }
}

test "IQ2_S 多 token 共享解码与逐项计算一致" {
    const a = std.testing.allocator;
    const cols = 2560;
    const rows = 4;
    const experts = 3;
    const tokens = 20;
    const routes = 30;
    const blocks = cols / 256;
    const block_bytes = comptime gguf.blockBytes(.iq2_s);
    var bytes: [experts * rows * blocks * block_bytes]u8 = undefined;
    for (&bytes, 0..) |*v, i| v.* = @truncate(i * 29 + 7);
    for (0..experts * rows * blocks) |j| { bytes[j * block_bytes] = 0; bytes[j * block_bytes + 1] = 0x3c; }
    const m = backend.Matrix{ .kind = .iq2_s, .cols = cols, .rows = rows, .planes = experts, .bytes = &bytes };
    var inputs: [tokens * cols]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast((i * 17) % 101)) - 50);
    var ids: [routes]usize = undefined;
    var token_rows: [routes]usize = undefined;
    for (0..routes) |i| { ids[i] = i / 10; token_rows[i] = (i * 11) % tokens; }
    var o = try MatvecContext.init(a, std.testing.io, 4, cols);
    defer o.deinit();
    var gate: [routes * rows]f32 = undefined;
    var up: [routes * rows]f32 = undefined;
    matvecExperts2Batch(&o, m, m, &ids, &token_rows, &inputs, &gate, &up, &.{ 0, 10, 20, 30 });
    for (0..routes) |i| {
        const one = [_]usize{ids[i]};
        var ref_gate: [rows]f32 = undefined;
        var ref_up: [rows]f32 = undefined;
        matvecExperts2(&o, m, m, &one, inputs[token_rows[i] * cols ..][0..cols], &ref_gate, &ref_up);
        try std.testing.expectEqualSlices(f32, &ref_gate, gate[i * rows ..][0..rows]);
        try std.testing.expectEqualSlices(f32, &ref_up, up[i * rows ..][0..rows]);
    }
}

test "128 列 IQ4_NL 行读取最后一个物理块" {    var bytes: [2 * 4 * 18]u8 = @splat(0);
    for (0..8) |i| {
        bytes[18 * i + 1] = 0x3c;
        @memset(bytes[18 * i + 2 ..][0..16], @as(u8, @intCast(i)) * 0x11);
    }
    const m = backend.Matrix{ .kind = .iq4_nl, .cols = 128, .rows = 2, .planes = 1, .bytes = &bytes };
    var out: [128]f32 = undefined;
    m.row(&out, 1);
    for (out, 0..) |v, i| try std.testing.expectEqual(@as(f32, @floatFromInt(@import("../../iq_tables.zig").kvalues_iq4nl[4 + i / 32])), v);
}

test "CPU backend LoRA：加载、叠加、释放与标量参照一致" {
    const a = std.testing.allocator;
    var dummy_g: gguf.File = undefined;
    var be = CpuBackend.init(a, &dummy_g);
    defer be.deinit();
    const ex = be.exec();
    const in_dim = 4;
    const out_dim = 3;
    const rank = 2;
    const tokens = 2;
    const a_vals = [_]f32{ 0.5, -0.25, 0.125, 0.75, -0.5, 0.25, 0.375, -0.125 };
    const b_vals = [_]f32{ 0.2, -0.1, 0.3, 0.05, -0.4, 0.15 };
    const handle = try ex.loadLora(.{
        .rank = rank,
        .scale = 1.5,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .a = &a_vals,
        .b = &b_vals,
    });
    defer ex.freeLora(handle);

    const x_vals = [_]f32{ 1.0, -2.0, 0.5, 3.0, -1.0, 0.25, 2.0, -0.5 };
    const init_out = [_]f32{ 0.1, -0.2, 0.3, -0.4, 0.5, -0.6 };
    const x = try ex.allocBuf(x_vals.len);
    const out = try ex.allocBuf(init_out.len);
    ex.copyFromHost(.direct, x, &x_vals);
    ex.copyFromHost(.direct, out, &init_out);
    ex.loraApply(.direct, handle, out, x, tokens);
    var got: [tokens * out_dim]f32 = undefined;
    ex.copyOut(.direct, &got, out);

    for (0..tokens) |t| {
        for (0..out_dim) |o| {
            var acc: f32 = 0;
            for (0..rank) |r| {
                var dot_acc: f32 = 0;
                for (0..in_dim) |i| dot_acc += x_vals[t * in_dim + i] * a_vals[r * in_dim + i];
                acc += dot_acc * b_vals[o * rank + r];
            }
            try std.testing.expectApproxEqAbs(init_out[t * out_dim + o] + 1.5 * acc, got[t * out_dim + o], 2e-6);
        }
    }

    try std.testing.expectError(error.InvalidLora, ex.loadLora(.{
        .rank = 0,
        .scale = 1,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .a = &a_vals,
        .b = &b_vals,
    }));
}
