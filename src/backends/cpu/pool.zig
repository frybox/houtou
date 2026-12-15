//! Row-level parallel matvec pool.
//!
//! The engine's linear layers are `out[r] = dot(row r)`.  Rows are
//! independent, so splitting the row loop across worker threads does not
//! change the order of the per-row summation -> every `out[r]` is
//! bit-identical to the serial path, and generation output is identical.
//!
//! Protocol: the main thread quantizes the activation ONCE (shared, read-only
//! by all rows), publishes a task (gen + slot), bumps the `wake` futex word once
//! and issues ONE `Io.futexWake` for all workers, then claims row chunks itself.
//! Workers snapshot the task and claim chunks with `fetchAdd` until the row
//! range is exhausted, incrementing a completion count.  The main thread
//! spin-waits for the completion count (it is doing useful work while claiming,
//! so the spin is productive).
//! Workers park on the `wake` futex when idle -- never busy-wait.  A single
//! futex syscall per publish replaces the old n-1 `sem.post()` calls, which all
//! serialised on one mutex/cond while main was computing (measured ~23 ms/token
//! at threads 24).

const std = @import("std");
const Io = std.Io;
const simd_api = @import("x86/simd_api.zig");
const simd = @import("x86/simd_dispatch.zig");
const c_kernels = @import("x86/c_kernels.zig");

const RowDotScalar = *const fn (row: []const u8, x: []const f32) f32;

// ---- TEMP(bytes): per-kernel-family weight bytes read, driven from pool tasks.
// `stat_on` gates the fetchAdd calls.  The counters live here (not inside the
// tier modules) because `runRows` is the single point that sees every row's
// slice length, and main can reach them via `qwen35.pool`.  Atomic because
// runRows runs on worker threads.
pub var stat_on: bool = false;
pub var stat256: std.atomic.Value(i64) = .init(0);
pub var stat32: std.atomic.Value(i64) = .init(0);
pub var statsc: std.atomic.Value(i64) = .init(0);
pub var statq8: std.atomic.Value(i64) = .init(0);
pub var statf32: std.atomic.Value(i64) = .init(0);

pub const StatSnap = struct { k256: i64, k32: i64, ksc: i64, kq8: i64, kf32: i64 };

pub fn snapshot() StatSnap {
    return .{
        .k256 = stat256.load(.acquire),
        .k32 = stat32.load(.acquire),
        .ksc = statsc.load(.acquire),
        .kq8 = statq8.load(.acquire),
        .kf32 = statf32.load(.acquire),
    };
}

pub fn reset() void {
    stat256.store(0, .release);
    stat32.store(0, .release);
    statsc.store(0, .release);
    statq8.store(0, .release);
    statf32.store(0, .release);
}

// ---------------------------------------------------------------------------
// Prof hooks: three-segment timing of one parallel() call.  Active only when
// `prof` and `prof_phase` are both set by the engine (WUKONG_PROF); when off,
// parallel() executes exactly the same code as before.  Only the main thread
// touches these counters, so no synchronisation is needed.
pub var prof: bool = false;
pub var prof_io: Io = undefined;
/// engine flips this true at decode start; only then do we accumulate.
pub var prof_phase: bool = false;
pub var prof_pub: f64 = 0; // chunk calc + slot publish + the single futexWake
pub var prof_slot: f64 = 0; // subset of pub: chunk calc + slot stores + gen store
pub var prof_post: f64 = 0; // subset of pub: wake store + one futexWake syscall
pub var prof_main: f64 = 0; // main thread's own runRows
pub var prof_tail: f64 = 0; // main thread spin-wait for worker finish
pub var prof_calls: usize = 0; // parallel() calls that went through the pool
pub var prof_serial: usize = 0;
pub var prof_serial_ns: f64 = 0; // serial fallback inside parallel() (small matvecs)
pub var prof_post_only: bool = false; // microprobe mode: parallel() does no compute
/// per-rows attribution: which matvec sizes pay the publish/tail cost.
const rb_n = 16;
var rb_rows: [rb_n]usize = std.mem.zeroes([rb_n]usize);
var rb_calls: [rb_n]usize = std.mem.zeroes([rb_n]usize);
var rb_pub: [rb_n]f64 = std.mem.zeroes([rb_n]f64);
var rb_main: [rb_n]f64 = std.mem.zeroes([rb_n]f64);
var rb_tail: [rb_n]f64 = std.mem.zeroes([rb_n]f64);

fn rbIdx(rows: usize) usize {
    var i: usize = 0;
    while (i < rb_n) : (i += 1) {
        if (rb_rows[i] == rows) return i;
    }
    i = 0;
    while (i < rb_n) : (i += 1) {
        if (rb_rows[i] == 0) {
            rb_rows[i] = rows;
            return i;
        }
    }
    return 0; // overflow: lump into entry 0
}

pub fn profReset() void {
    prof_pub = 0;
    prof_slot = 0;
    prof_post = 0;
    prof_main = 0;
    prof_tail = 0;
    prof_calls = 0;
    prof_serial = 0;
    prof_serial_ns = 0;
    for (0..rb_n) |i| {
        rb_rows[i] = 0;
        rb_calls[i] = 0;
        rb_pub[i] = 0;
        rb_main[i] = 0;
        rb_tail[i] = 0;
    }
}

/// Cost of one Io.Clock.Timestamp.now(prof_io, .awake) read, ns.
pub fn profClockNs() f64 {
    const t0 = Io.Clock.Timestamp.now(prof_io, .awake);
    var i: usize = 0;
    while (i < 1000) : (i += 1) _ = Io.Clock.Timestamp.now(prof_io, .awake);
    return @as(f64, @floatFromInt(t0.durationTo(Io.Clock.Timestamp.now(prof_io, .awake)).raw.nanoseconds)) / 1000.0;
}

pub fn profReport() void {
    const cal = profClockNs();
    std.debug.print("PROF-P calls={d} pub={d:.2}ms [slot={d:.2}ms post={d:.2}ms] main={d:.2}ms tail={d:.2}ms serialcalls={d} serialms={d:.2}ms clock_read={d:.3}us postonly={d}\n", .{
        prof_calls, prof_pub / 1e6, prof_slot / 1e6, prof_post / 1e6, prof_main / 1e6, prof_tail / 1e6,
        prof_serial, prof_serial_ns / 1e6, cal / 1e3, @intFromBool(prof_post_only),
    });
    // per matvec size (rows of the published task) attribution, pub+tail desc
    var ord: [rb_n]usize = undefined;
    var cnt: usize = 0;
    var qi: usize = 0;
    while (qi < rb_n) : (qi += 1) {
        if (rb_calls[qi] > 0) {
            ord[cnt] = qi;
            cnt += 1;
        }
    }
    var k: usize = 0;
    while (k < cnt) : (k += 1) {
        var best = k;
        var j = k + 1;
        while (j < cnt) : (j += 1) {
            const a = rb_pub[ord[j]] + rb_tail[ord[j]];
            const b = rb_pub[ord[best]] + rb_tail[ord[best]];
            if (a > b) best = j;
        }
        const tmp = ord[k];
        ord[k] = ord[best];
        ord[best] = tmp;
    }
    for (ord[0..cnt]) |i| std.debug.print("PROF-R rows={d} calls={d} pub={d:.2}ms main={d:.2}ms tail={d:.2}ms\n", .{
        rb_rows[i], rb_calls[i], rb_pub[i] / 1e6, rb_main[i] / 1e6, rb_tail[i] / 1e6,
    });
}

pub const Task = union(enum) {
    /// One family for every quantized matvec whose activation block width is
    /// 32 or 256 elements -- i.e. every type this engine can dot.  Which of the
    /// two shapes is picked depends ONLY on the activation block width, which
    /// is a property of the weight block format, never a per-type whitelist:
    ///
    ///   * 32-element blocks (Q4_0/Q4_1/IQ4_NL/Q5_0/Q5_1/Q1_0/Q2_0/MXFP4/
    ///     NVFP4/Q8_0/F16/BF16) -> Q8_0 activation (34 B / 32 elems) and a
    ///     32-block row kernel.  Q8_0 weights are just the member of this
    ///     family whose kernel is q8_0_q8_0: nothing about the activation
    ///     quantizer or the dot call is different for them, which is why they
    ///     used to have their own variant and no longer do.
    ///   * 256-element blocks (K/IQ types) -> Q8_K activation (292 B / 256
    ///     elems) and a 256-block C dot.
    ///
    /// Both shapes call their kernel ONCE PER ROW over the whole row
    /// (`n = cols`), never once per block: the C kernels walk all their own
    /// blocks internally (kernels32.c: `nb = n / 32`), so a per-block caller
    /// loop is pure call overhead -- see the removed `.quant32` variant.
    ///
    /// `k` is the number of tokens batched into one task (1 = single token).
    /// The virtual row index `r` covers `rows * k` work units: token
    /// `tok = r / rows`, row `rr = r % rows`, output slot `out[tok*rows + rr]`,
    /// activation slot `base[tok * len ..]`.  The per-row inner call is the
    /// exact same kernel with the exact same arguments as for k = 1, so every
    /// out[tok*rows+rr] is bit-identical to the serial per-token matvec.
    quantN: struct {
        /// 32: Q8_0 activation in `act` (34 B/32 elems).
        /// 256: Q8_K activation in `act` (292 B/256 elems).
        act_block: enum { b32, b256 },
        out: [*]f32,
        data: []const u8,
        act: [*]const u8,
        /// Packed activation bytes per token (0 = size it from bpr, which only
        /// works for the 32-block shape; the 256-block caller always sets it).
        act_len: usize,
        /// Bytes of one weight block (34 for Q8_0, 144 for Q4_K, ...).
        blk_bytes: usize,
        /// Elements of one weight block (32 or 256).
        blk_elems: usize,
        /// Weight blocks per row as the GGUF row frames them: cols/256 for
        /// every framed type, cols/32 for Q8_0 (which has no 256 framing).
        bpr: usize,
        /// Elements per row.  Spelled out instead of derived from `bpr`,
        /// because `bpr`'s unit (32 or 256) is exactly the thing that varies.
        cols: usize,
        rows: usize,
        k: usize,
        dot32: simd_api.Dot32,
        dot256: simd_api.Dot256,
    },
    /// 一个层里多个专家的同一种投影（gate / up / down）合并成一次 pool
    /// 任务：虚拟行 `r` 覆盖 `count * rows`，专家 `e = r / rows`、行
    /// `rr = r % rows`，权重从 `data + e*stride` 起。`act_len == 0` 表示
    /// 所有专家共用同一份量化激活（gate/up 的输入相同），否则每个专家
    /// 在 `act + e*act_len` 有自己的一份（down 的输入各不相同）。
    quant_experts: struct {
        act_block: enum { b32, b256 },
        out: [*]f32,
        data: []const u8,
        /// 每个专家在 `data` 里的平面号（长度 = count）。
        planes: [*]const usize,
        /// 一个专家平面的字节数。
        stride: usize,
        act: [*]const u8,
        act_len: usize,
        // 非空时按专家分组，同一权重行连续用于多个 token。
        groups: ?[*]const usize = null,
        group_count: usize = 0,
        blk_bytes: usize,
        blk_elems: usize,
        bpr: usize,
        cols: usize,
        rows: usize,
        count: usize,
        // 非 0 时权重是主机预解码的 4-bit IQ3 格式（1=XXS, 2=S）。
        dec_kind: u8 = 0,
        // 同一专家的多行输入可复用权重解码的多 token 内核（仅 AVX2+FMA）。
        iq3_xxs_multi: bool = false,
        iq3_s_multi: bool = false,
        iq4_xs_multi: bool = false,
        q4_k_multi: bool = false,
        // 解码期同专家连续 4 行共用激活的行批处理内核。
        iq3_xxs_rows4: bool = false,
        iq3_s_rows4: bool = false,
        dot32: simd_api.Dot32,
        dot256: simd_api.Dot256,
    },
    /// 两个同形状专家投影（gate/up）合并成一次任务：虚拟行前一半是第一
    /// 个张量，后一半是第二个；两者共用同一份量化输入。
    quant_experts2: struct {
        act_block: enum { b32, b256 },
        out0: [*]f32,
        data0: []const u8,
        stride0: usize,
        out1: [*]f32,
        data1: []const u8,
        stride1: usize,
        planes: [*]const usize,
        act: [*]const u8,
        // 可选的专家到 token 输入映射；为空时所有专家共用一个输入。
        act_rows: ?[*]const usize = null,
        act_len: usize = 0,
        groups: ?[*]const usize = null,
        group_count: usize = 0,
        // 仅在 AVX2/FMA 和分组输入同时满足时启用。
        iq2s_multi: bool = false,
        iq3_xxs_multi: bool = false,
        iq3_s_multi: bool = false,
        iq4_xs_multi: bool = false,
        q4_k_multi: bool = false,
        iq3_xxs_rows4: bool = false,
        iq3_s_rows4: bool = false,
        blk_bytes: usize,
        blk_elems: usize,
        bpr: usize,
        cols: usize,
        rows: usize,
        count: usize,
        dec_kind: u8 = 0,
        dot32: simd_api.Dot32,
        dot256: simd_api.Dot256,
    },
    /// 逐元素回调：`count` 个独立任务，主线程和 worker 一起领取。
    /// 用于 GDN 这类按头独立、但每头工作很小的循环。
    map: struct {
        ctx: *anyopaque,
        run: *const fn (*anyopaque, usize) void,
        count: usize,
        min_chunk: usize = 16,
    },
    /// Zig scalar per-block reference (`quant.rowDotXXX` against the f32
    /// activation): the oracle the SIMD kernels are checked against, and the
    /// fallback for IQ types that have no C dot.
    quant_scalar: struct {
        out: [*]f32,
        data: []const u8,
        x: [*]const f32,
        x_len: usize,
        row_bytes: usize,
        bpr: usize,
        rows: usize,
        k: usize,
        dot: RowDotScalar,
    },
    /// Unquantized f32 rows.
    f32: struct {
        out: [*]f32,
        mat: []const f32,
        x: [*]const f32,
        x_len: usize,
        cols: usize,
        rows: usize,
        k: usize,
    },
    /// f16/bf16 weights kept in their 2-byte form, read against f32
    /// activations.  `dot` (`dotBf16F32`/`dotF16F32`) expands each element
    /// inside the kernel, so the summed values are the exact same f32 numbers
    /// the materialized f32 copy held -- no activation quantization, so a row's
    /// result matches the materialized path bit-for-bit.  Half the memory
    /// traffic and no expanded copy.
    w16: struct {
        out: [*]f32,
        data: []const u8,
        x: [*]const f32,
        x_len: usize,
        cols: usize,
        rows: usize,
        k: usize,
        dot: simd_api.DotF32,
    },
};

pub const Slot = struct {
    task: ?Task = null,
    next: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(usize) = .init(0),
    chunks: usize = 0,
    chunk: usize = 1,
    rows: usize = 0,
};

pub const slots_n = 16;

pub const Pool = struct {
    io: Io,
    /// kept for API/compat; the hot wake-up path uses `wake` (one futex) instead
    /// of `n-1` `sem.post()` calls on a shared mutex/cond.
    sem: Io.Semaphore = .{},
    /// global task generation; the active slot is slots[gen % slots_n]
    gen: std.atomic.Value(u64) = .init(0),
    /// futex word for worker wake-ups.  Monotonic mod 2^32: `@truncate(gen)` is
    /// stored here, so every publish changes it -> a worker that read the old
    /// value cannot sleep (the kernel check `*ptr == expected` fails).
    wake: std.atomic.Value(u32) = .init(0),
    slots: [slots_n]Slot = std.mem.zeroes([slots_n]Slot),
    threads: []std.Thread = &.{},
    n: usize = 1,
    closed: std.atomic.Value(bool) = .init(false),
    /// 空闲 worker 在进 futex 前的自旋次数；解码 GPU 阶段较长时会白耗功耗。
    spin_limit: usize = 500_000,
};

fn rowsOf(t: Task) usize {
    return switch (t) {
        .quantN => |q| q.rows * q.k,
        .quant_experts => |q| q.rows * (if (q.groups != null) q.group_count else q.count),
        .quant_experts2 => |q| 2 * q.rows * (if (q.groups != null) q.group_count else q.count),
        .map => |q| q.count,
        .quant_scalar => |q| q.rows * q.k,
        .f32 => |q| q.rows * q.k,
        .w16 => |q| q.rows * q.k,
    };
}

/// Minimum virtual-row count worth splitting across the pool (same threshold
/// as the serial path, applied to `rows * k`).
fn minParallelRows(t: Task) usize {
    // 回调任务通常每个单元更重（一个 attention 头、一次 norm），
    // 4 个单元就值得分给 worker；矩阵行仍按 256 行起并行。
    return switch (t) {
        .map => 4,
        else => 256,
    };
}

/// Compute rows [lo, hi) of a published task.  Row loop order within the chunk
/// is ascending, and each row's inner summation is unchanged -> bit-identical
/// to the serial path.
fn runRows(t: Task, lo: usize, hi: usize) void {
    switch (t) {
        .quantN => |q| switch (q.act_block) {
            // 32-element block weights against a Q8_0 activation.  ONE kernel
            // call per row over the whole row width (`n = cols`): the C kernel
            // loops `nb = n/32` blocks internally (kernels32.c:377), so this is
            // the same summation it would do, minus the per-block call.
            .b32 => {
                const n = q.cols;
                // `bpr` is in 256-element row-blocks for the framed 32-block
                // types (q4_0 = 8x18, q4_1 = 8x20, iq4_nl = 8x18) but in plain
                // 32-element blocks for Q8_0, so derive the row bytes from
                // cols, the one unambiguous width.
                const rb = n * q.blk_bytes / q.blk_elems;
                var r = lo;
                while (r < hi) : (r += 1) {
                    const tok = r / q.rows;
                    const rr = r % q.rows;
                    const wrow = q.data[rr * rb ..][0..rb];
                    if (stat_on) _ = stat32.fetchAdd(@intCast(rb), .monotonic);
                    q.out[tok * q.rows + rr] = q.dot32(n, wrow.ptr, q.act + tok * q.act_len);
                }
            },
            // 256-element block weights against a Q8_K activation: one C dot
            // over the whole row (`n = cols`, kernel loops bpr blocks itself).
            .b256 => {
                const n = q.cols;
                const rb = q.bpr * q.blk_bytes;
                var r = lo;
                while (r < hi) : (r += 1) {
                    const tok = r / q.rows;
                    const rr = r % q.rows;
                    const wrow = q.data[rr * rb ..][0..rb];
                    if (stat_on) _ = stat256.fetchAdd(@intCast(rb), .monotonic);
                    q.out[tok * q.rows + rr] = q.dot256(n, wrow.ptr, q.act + tok * q.act_len);
                }
            },
        },
        .quant_experts => |q| {
            if (q.dec_kind != 0) {
                const rb = q.bpr * 140;
                var r = lo;
                while (r < hi) {
                    const group = r / q.rows;
                    const rr0 = r - group * q.rows;
                    const group_end = @min(hi, r + (q.rows - rr0));
                    const first = if (q.groups) |groups| groups[group] else group;
                    const last = if (q.groups) |groups| groups[group + 1] else group + 1;
                    const base = q.planes[first] * q.stride;
                    var rr = rr0;
                    while (r < group_end) {
                        const wrow = q.data[base + rr * rb ..];
                        @prefetch(wrow.ptr + rb, .{ .rw = .read, .locality = 2, .cache = .data });
                        if (q.cols <= 512 and rr + 4 <= q.rows and group_end - r >= 4) {
                            for (first..last) |e| {
                                const activation = q.act + if (q.act_len == 0) 0 else e * q.act_len;
                                c_kernels.dotIq3DecRows4(q.dec_kind, q.cols, wrow.ptr, rb, activation, q.out + e * q.rows + rr);
                            }
                            r += 4;
                            rr += 4;
                            continue;
                        }
                        for (first..last) |e| {
                            const activation = q.act + if (q.act_len == 0) 0 else e * q.act_len;
                            q.out[e * q.rows + rr] = c_kernels.dotIq3Dec(q.dec_kind, q.cols, wrow.ptr, activation);
                        }
                        r += 1;
                        rr += 1;
                    }
                }
                return;
            }
            // 行字节与点积/比例分支提到循环外；同一组内按连续行推进，
            // 避免每行做一次除法和一次 blk_bytes/blk_elems 除法。
            const rb: usize = if (q.act_block == .b256) q.bpr * q.blk_bytes else q.cols * q.blk_bytes / q.blk_elems;
            const dot256 = q.dot256;
            const dot32 = q.dot32;
            var r = lo;
            while (r < hi) {
                const group = r / q.rows;
                const rr0 = r - group * q.rows;
                const group_end = @min(hi, r + (q.rows - rr0));
                const first = if (q.groups) |groups| groups[group] else group;
                const last = if (q.groups) |groups| groups[group + 1] else group + 1;
                const plane = q.planes[first];
                const base = plane * q.stride;
                var rr = rr0;
                while (r < group_end) {
                    const wrow = q.data[base + rr * rb ..];
                    @prefetch(wrow.ptr + rb, .{ .rw = .read, .locality = 2, .cache = .data });
                    if ((q.iq3_xxs_multi or q.iq3_s_multi or q.iq4_xs_multi or q.q4_k_multi) and last - first > 1 and q.act_len != 0) {
                        if (stat_on) _ = stat256.fetchAdd(@intCast(rb * (last - first)), .monotonic);
                        var e = first;
                        while (e < last) {
                            const n = @min(4, last - e);
                            var activations: [4][*]const u8 = undefined;
                            var values: [4]f32 = undefined;
                            for (0..n) |j| activations[j] = q.act + (e + j) * q.act_len;
                            if (q.iq3_xxs_multi)
                                c_kernels.dotIq3XxsMulti(q.cols, wrow.ptr, &activations, &values, n)
                            else if (q.iq3_s_multi)
                                c_kernels.dotIq3SMulti(q.cols, wrow.ptr, &activations, &values, n)
                            else if (q.iq4_xs_multi)
                                c_kernels.dotIq4XsMulti(q.cols, wrow.ptr, &activations, &values, n)
                            else
                                c_kernels.dotQ4KMulti(q.cols, wrow.ptr, &activations, &values, n);
                            for (0..n) |j| q.out[(e + j) * q.rows + rr] = values[j];
                            e += n;
                        }
                    } else if ((q.iq3_xxs_rows4 or q.iq3_s_rows4) and q.cols <= 512 and rr + 4 <= q.rows and group_end - r >= 4) {
                        if (stat_on) _ = stat256.fetchAdd(@intCast(4 * rb * (last - first)), .monotonic);
                        for (first..last) |e| {
                            const activation = q.act + if (q.act_len == 0) 0 else e * q.act_len;
                            const dst = q.out + e * q.rows + rr;
                            if (q.iq3_xxs_rows4)
                                c_kernels.dotIq3XxsRows4(q.cols, wrow.ptr, rb, activation, dst)
                            else
                                c_kernels.dotIq3SRows4(q.cols, wrow.ptr, rb, activation, dst);
                        }
                        r += 4;
                        rr += 4;
                        continue;
                    } else if (q.act_block == .b256) {
                        if (stat_on) _ = stat256.fetchAdd(@intCast(rb * (last - first)), .monotonic);
                        for (first..last) |e| {
                            const activation = q.act + if (q.act_len == 0) 0 else e * q.act_len;
                            q.out[e * q.rows + rr] = dot256(q.cols, wrow.ptr, activation);
                        }
                    } else {
                        if (stat_on) _ = stat32.fetchAdd(@intCast(rb * (last - first)), .monotonic);
                        for (first..last) |e| {
                            const activation = q.act + if (q.act_len == 0) 0 else e * q.act_len;
                            q.out[e * q.rows + rr] = dot32(q.cols, wrow.ptr, activation);
                        }
                    }
                    r += 1;
                    rr += 1;
                }
            }
        },
        .quant_experts2 => |q| {
            if (q.dec_kind != 0) {
                const seg = q.rows * (if (q.groups != null) q.group_count else q.count);
                const rb = q.bpr * 140;
                var r = lo;
                while (r < hi) {
                    const second = r >= seg;
                    const sbase = if (second) seg else 0;
                    const s_end = if (second) 2 * seg else seg;
                    const rr0 = r - sbase;
                    const group = rr0 / q.rows;
                    const r_in_group = rr0 - group * q.rows;
                    const group_end = @min(@min(hi, s_end), r + (q.rows - r_in_group));
                    const first = if (q.groups) |groups| groups[group] else group;
                    const last = if (q.groups) |groups| groups[group + 1] else group + 1;
                    const data = if (second) q.data1 else q.data0;
                    const stride = if (second) q.stride1 else q.stride0;
                    const out = if (second) q.out1 else q.out0;
                    const base = q.planes[first] * stride;
                    var rr = r_in_group;
                    while (r < group_end) {
                        const wrow = data[base + rr * rb ..];
                        @prefetch(wrow.ptr + rb, .{ .rw = .read, .locality = 2, .cache = .data });
                        if (q.cols <= 512 and rr + 4 <= q.rows and group_end - r >= 4) {
                            for (first..last) |e| {
                                const activation = q.act + if (q.act_rows) |rows| rows[e] * q.act_len else 0;
                                c_kernels.dotIq3DecRows4(q.dec_kind, q.cols, wrow.ptr, rb, activation, out + e * q.rows + rr);
                            }
                            r += 4;
                            rr += 4;
                            continue;
                        }
                        for (first..last) |e| {
                            const activation = q.act + if (q.act_rows) |rows| rows[e] * q.act_len else 0;
                            out[e * q.rows + rr] = c_kernels.dotIq3Dec(q.dec_kind, q.cols, wrow.ptr, activation);
                        }
                        r += 1;
                        rr += 1;
                    }
                }
                return;
            }
            const seg = q.rows * (if (q.groups != null) q.group_count else q.count);
            const rb: usize = if (q.act_block == .b256) q.bpr * q.blk_bytes else q.cols * q.blk_bytes / q.blk_elems;
            const dot256 = q.dot256;
            const dot32 = q.dot32;
            var r = lo;
            while (r < hi) {
                const second = r >= seg;
                const sbase = if (second) seg else 0;
                const s_end = if (second) 2 * seg else seg;
                const rr0 = r - sbase;
                const group = rr0 / q.rows;
                const r_in_group = rr0 - group * q.rows;
                const group_end = @min(@min(hi, s_end), r + (q.rows - r_in_group));
                const first = if (q.groups) |groups| groups[group] else group;
                const last = if (q.groups) |groups| groups[group + 1] else group + 1;
                const plane = q.planes[first];
                const data = if (second) q.data1 else q.data0;
                const stride = if (second) q.stride1 else q.stride0;
                const out = if (second) q.out1 else q.out0;
                const base = plane * stride;
                var rr = r_in_group;
                while (r < group_end) {
                    const wrow = data[base + rr * rb ..];
                    @prefetch(wrow.ptr + rb, .{ .rw = .read, .locality = 2, .cache = .data });
                    if ((q.iq3_xxs_multi or q.iq3_s_multi or q.iq2s_multi or q.iq4_xs_multi or q.q4_k_multi) and last - first > 1 and q.act_rows != null) {
                        var e = first;
                        while (e < last) {
                            const n = @min(4, last - e);
                            var activations: [4][*]const u8 = undefined;
                            var values: [4]f32 = undefined;
                            for (0..n) |j| activations[j] = q.act + q.act_rows.?[e + j] * q.act_len;
                            if (q.iq3_xxs_multi)
                                c_kernels.dotIq3XxsMulti(q.cols, wrow.ptr, &activations, &values, n)
                            else if (q.iq3_s_multi)
                                c_kernels.dotIq3SMulti(q.cols, wrow.ptr, &activations, &values, n)
                            else if (q.iq4_xs_multi)
                                c_kernels.dotIq4XsMulti(q.cols, wrow.ptr, &activations, &values, n)
                            else if (q.q4_k_multi)
                                c_kernels.dotQ4KMulti(q.cols, wrow.ptr, &activations, &values, n)
                            else
                                c_kernels.dotIq2SMulti(q.cols, wrow.ptr, &activations, &values, n);
                            for (0..n) |j| out[(e + j) * q.rows + rr] = values[j];
                            if (stat_on) _ = stat256.fetchAdd(@intCast(n * rb), .monotonic);
                            e += n;
                        }
                    } else if ((q.iq3_xxs_rows4 or q.iq3_s_rows4) and q.cols <= 512 and rr + 4 <= q.rows and group_end - r >= 4) {
                        if (stat_on) _ = stat256.fetchAdd(@intCast(4 * rb * (last - first)), .monotonic);
                        for (first..last) |e| {
                            const activation = q.act + if (q.act_rows) |rows| rows[e] * q.act_len else 0;
                            const dst = out + e * q.rows + rr;
                            if (q.iq3_xxs_rows4)
                                c_kernels.dotIq3XxsRows4(q.cols, wrow.ptr, rb, activation, dst)
                            else
                                c_kernels.dotIq3SRows4(q.cols, wrow.ptr, rb, activation, dst);
                        }
                        r += 4;
                        rr += 4;
                        continue;
                    } else if (q.act_block == .b256) {
                        if (stat_on) _ = stat256.fetchAdd(@intCast(rb * (last - first)), .monotonic);
                        for (first..last) |e| {
                            const activation = q.act + if (q.act_rows) |rows| rows[e] * q.act_len else 0;
                            out[e * q.rows + rr] = dot256(q.cols, wrow.ptr, activation);
                        }
                    } else {
                        if (stat_on) _ = stat32.fetchAdd(@intCast(rb * (last - first)), .monotonic);
                        for (first..last) |e| {
                            const activation = q.act + if (q.act_rows) |rows| rows[e] * q.act_len else 0;
                            out[e * q.rows + rr] = dot32(q.cols, wrow.ptr, activation);
                        }
                    }
                    r += 1;
                    rr += 1;
                }
            }
        },
        .map => |q| {
            var r = lo;
            while (r < hi) : (r += 1) q.run(q.ctx, r);
        },
        .quant_scalar => |q| {
            var r = lo;
            while (r < hi) : (r += 1) {
                const tok = r / q.rows;
                const rr = r % q.rows;
                const xs = q.x[tok * q.x_len ..];
                var acc: f32 = 0;
                for (0..q.bpr) |b| {
                    const blk = q.data[(rr * q.bpr + b) * q.row_bytes ..];
                    if (stat_on) _ = statsc.fetchAdd(@intCast(q.row_bytes), .monotonic);
                    acc += q.dot(blk[0..q.row_bytes], xs[b * 256 .. b * 256 + 256]);
                }
                q.out[tok * q.rows + rr] = acc;
            }
        },
        .f32 => |q| {
            // One C call per row over the whole width.  The scalar `for (rowv,
            // xs)` loop this replaces was the entire cost of BF16/f16/f32
            // models (BF16 decode measured 1.5 tok/s single-thread with the
            // pool idle at 16 threads): 3.4e9 scalar FMAs per token that the
            // compiler cannot vectorise because it must preserve the exact
            // summation order.  `dotF32` accumulates in 4 independent YMM
            // lanes (AVX2+FMA) and folds them at the end -- see
            // src/backends/cpu/x86/kernels_f32.c.  `dotBf16F32` expands bf16
            // weights on the fly instead of reading a pre-widened f32 copy, so
            // a bf16 row costs half the memory traffic.
            var r = lo;
            while (r < hi) : (r += 1) {
                const tok = r / q.rows;
                const rr = r % q.rows;
                const xs = q.x[tok * q.x_len ..];
                if (stat_on) _ = statf32.fetchAdd(@intCast(q.cols * 4), .monotonic);
                q.out[tok * q.rows + rr] = simd_api.dotF32(
                    @intCast(q.cols),
                    @ptrCast(q.mat.ptr + rr * q.cols),
                    @ptrCast(xs),
                );
            }
        },
        .w16 => |q| {
            // One C call per row: bf16/f16 weights stay in 2-byte form and are
            // expanded inside the dot (kernels_f32.c).  The activation is the
            // engine's own f32 vector -- NOT a Q8_0/Q8_K quantization -- because
            // bf16->f32 is exact, so this row's sum is the same set of f32
            // products the materialized-f32 path summed, and the result matches
            // it bit-for-bit.  Reading 2 B/elem instead of 4 is why decode is
            // faster as well as why the expanded copy is gone.
            var r = lo;
            while (r < hi) : (r += 1) {
                const tok = r / q.rows;
                const rr = r % q.rows;
                const xs = q.x[tok * q.x_len ..];
                if (stat_on) _ = statf32.fetchAdd(@intCast(q.cols * 2), .monotonic);
                q.out[tok * q.rows + rr] = q.dot(
                    @intCast(q.cols),
                    q.data.ptr + rr * q.cols * 2,
                    @ptrCast(xs),
                );
            }
        },
    }
}

fn workerMain(pool: *Pool) void {
    var seen: u64 = 0;
    while (true) {
        const g = pool.gen.load(.acquire);
        if (g == seen) {
            // 解码的每个专家阶段只有几十微秒到数百微秒，频繁 park 到 futex
            // 再唤醒 31 个 worker 的开销会超过计算本身。先短暂自旋等待任务
            // 发布，仍无任务再进入 futex 睡眠，兼顾延迟和空闲时的 CPU 占用。
            var spins: usize = 0;
            while (spins < pool.spin_limit) : (spins += 1) {
                std.atomic.spinLoopHint();
                if (pool.gen.load(.acquire) != seen) break;
            }
            if (pool.gen.load(.acquire) != seen) continue;
            // park on the futex.  Read the wake word FIRST, then sleep.  The
            // expected value is @truncate(seen) -- the generation this worker
            // has consumed -- not the freshly loaded word: if the main thread
            // publishes between the two loads, we see wake != @truncate(seen)
            // and skip the sleep, re-checking gen on the next iteration.  If it
            // publishes after our load and before the syscall, the kernel's
            // `*ptr == expected` check fails -> futexWait returns at once.
            const w = pool.wake.load(.acquire);
            if (w == @as(u32, @truncate(seen))) pool.io.futexWaitUncancelable(u32, &pool.wake.raw, w);
            continue; // spurious wake / this wake was for a gen already consumed
        }
        seen = g;
        if (pool.closed.load(.acquire)) return; // deinit() published the close sentinel
        const slot = &pool.slots[g % slots_n];
        const t = slot.task.?;
        const rows = rowsOf(t);
        const chunk = slot.chunk;
        while (true) {
            const lo = slot.next.fetchAdd(chunk, .acq_rel);
            if (lo >= rows) break;
            var hi = lo + chunk;
            if (hi > rows) hi = rows;
            runRows(t, lo, hi);
            _ = slot.done.fetchAdd(1, .acq_rel);
        }
    }
}

pub fn init(io: Io, alloc: std.mem.Allocator, n: usize) !*Pool {
    const pool = try alloc.create(Pool);
    pool.* = .{ .io = io, .n = n };
    if (@import("../../process_env.zig").get("WUKONG_CPU_SPIN")) |v|
        pool.spin_limit = std.fmt.parseInt(usize, v, 10) catch pool.spin_limit;
    if (n <= 1) return pool;
    pool.threads = try alloc.alloc(std.Thread, n - 1);
    var i: usize = 0;
    while (i < n - 1) : (i += 1) {
        // the worker parks on the `wake` futex; no work is published until
        // the first `parallel` call, so spawning here is safe.
        pool.threads[i] = try std.Thread.spawn(.{}, workerMain, .{pool});
    }
    return pool;
}

pub fn deinit(self: *Pool, alloc: std.mem.Allocator) void {
    if (self.n <= 1) {
        alloc.destroy(self);
        return;
    }
    // close: workers see the closed flag on the next generation bump and exit
    self.closed.store(true, .release);
    const g = self.gen.load(.monotonic) + 1;
    self.gen.store(g, .release);
    // bump the wake word and wake every parked worker exactly once
    self.wake.store(@truncate(g), .release);
    self.io.futexWake(u32, &self.wake.raw, @intCast(self.n - 1));
    for (self.threads) |t| t.join();
    alloc.free(self.threads);
    alloc.destroy(self);
}

/// Run a matvec task across the pool.  `pool.n` threads participate: the main
/// thread claims chunks too.  Falls back to the serial loop when there is no
/// pool / one thread / too few rows to be worth splitting.
pub fn parallel(pool: ?*Pool, t: Task) void {
    const rows = rowsOf(t);
    const p = pool orelse {
        runRows(t, 0, rows);
        return;
    };
    if (p.n <= 1 or p.closed.load(.acquire) or rows < minParallelRows(t)) {
        if (prof and prof_phase) {
            const ts = Io.Clock.Timestamp.now(p.io, .awake);
            runRows(t, 0, rows);
            prof_serial_ns += @as(f64, @floatFromInt(ts.durationTo(Io.Clock.Timestamp.now(p.io, .awake)).raw.nanoseconds));
            prof_serial += 1;
        } else {
            runRows(t, 0, rows);
        }
        return;
    }
    // segment clocks (main thread only; zero-cost when prof is off)
    const prof_on = prof and prof_phase;
    const t0 = if (prof_on) Io.Clock.Timestamp.now(p.io, .awake) else @as(Io.Clock.Timestamp, undefined);

    // chunk: aim for ~4 chunks per thread, bounded to keep atomics cheap
    const per: usize = 4 * p.n;
    var chunk = rows / per;
    const min_chunk = switch (t) {
        .map => |task| task.min_chunk,
        .quant_experts, .quant_experts2 => 16,
        else => 16,
    };
    const fixed16 = switch (t) {
        .quant_experts, .quant_experts2 => true,
        else => false,
    };
    chunk = @max(chunk, min_chunk);
    if (chunk > 256) chunk = 256;
    // 输出按行连续写回；分块起点对齐到 16 个 float（一个 cache line），
    // 避免相邻线程写同一行缓冲时的伪共享。专家任务固定 16 行，降低尾延迟。
    chunk = std.mem.alignForward(usize, chunk, 16);
    if (fixed16) chunk = 16;
    if (chunk > 256) chunk = 256;
    const chunks = (rows + chunk - 1) / chunk;

    // publish into the slot for the next generation; old slots keep their
    // (exhausted) claim counters so a lagging worker from the previous task
    // never touches a reset slot.
    const g = p.gen.load(.monotonic) + 1;
    const slot = &p.slots[g % slots_n];
    slot.task = t;
    slot.next.store(0, .monotonic);
    slot.done.store(0, .monotonic);
    slot.chunks = chunks;
    slot.chunk = chunk;
    slot.rows = rows;
    p.gen.store(g, .release);
    const t0b = if (prof_on) Io.Clock.Timestamp.now(p.io, .awake) else @as(Io.Clock.Timestamp, undefined);
    // one futex wake-up for all n-1 workers (replaces n-1 sem.post()).  The wake
    // word must change on every publish, so that a worker which read it before
    // this store cannot fall asleep (`*ptr == expected` fails).
    p.wake.store(@truncate(g), .release);
    p.io.futexWake(u32, &p.wake.raw, @intCast(p.n - 1));

    // main participates
    const t1 = if (prof_on) Io.Clock.Timestamp.now(p.io, .awake) else @as(Io.Clock.Timestamp, undefined);
    if (prof_post_only) {
        // timing probe: main skips all compute and the tail wait, so pub is
        // measured with no main-thread memory pressure.  Output is garbage.
        if (prof_on) prof_pub += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds));
        if (prof_on) prof_slot += @as(f64, @floatFromInt(t0.durationTo(t0b).raw.nanoseconds));
        if (prof_on) prof_post += @as(f64, @floatFromInt(t0b.durationTo(t1).raw.nanoseconds));
        prof_calls += 1;
        return;
    }
    while (true) {
        const lo = slot.next.fetchAdd(chunk, .acq_rel);
        if (lo >= rows) break;
        var hi = lo + chunk;
        if (hi > rows) hi = rows;
        runRows(t, lo, hi);
        _ = slot.done.fetchAdd(1, .acq_rel);
    }
    const t2 = if (prof_on) Io.Clock.Timestamp.now(p.io, .awake) else @as(Io.Clock.Timestamp, undefined);
    while (slot.done.load(.acquire) < chunks) {
        var spins: usize = 0;
        while (slot.done.load(.acquire) < chunks and spins < 100_000) : (spins += 1) {
            std.atomic.spinLoopHint();
        }
        if (slot.done.load(.acquire) < chunks) std.Thread.yield() catch {};
    }
    if (prof_on) {
        const t3 = Io.Clock.Timestamp.now(p.io, .awake);
        const ri = rbIdx(rows);
        prof_pub += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds));
        prof_slot += @as(f64, @floatFromInt(t0.durationTo(t0b).raw.nanoseconds));
        prof_post += @as(f64, @floatFromInt(t0b.durationTo(t1).raw.nanoseconds));
        prof_main += @as(f64, @floatFromInt(t1.durationTo(t2).raw.nanoseconds));
        prof_tail += @as(f64, @floatFromInt(t2.durationTo(t3).raw.nanoseconds));
        prof_calls += 1;
        rb_calls[ri] += 1;
        rb_pub[ri] += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds));
        rb_main[ri] += @as(f64, @floatFromInt(t1.durationTo(t2).raw.nanoseconds));
        rb_tail[ri] += @as(f64, @floatFromInt(t2.durationTo(t3).raw.nanoseconds));
    }
}
