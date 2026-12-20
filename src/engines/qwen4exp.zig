//! Qwen4 MoE 与 Flash-Next 的 GGUF 文本主干，对应 llama.cpp 的 qwen4exp.cpp。
const std = @import("std");
const gguf = @import("../gguf.zig");
const model_source = @import("../model_source.zig");
const backend = @import("../backend.zig");
const common = @import("common.zig");
const ops = backend.host_ops;
const A = std.mem.Allocator;
const Bytes = []const u8;
const Matrix = backend.Matrix;
const Sampler = @import("../sampler.zig").Sampler;
extern fn f32_dot_f32(c_int, [*]const f32, [*]const f32) f32;
extern fn wk_selected_swiglu(gate: [*]const u8, up: [*]const u8, stride: usize, x: [*]const f32, q: [*]u8, out: [*]f32, cols: c_int, rows: c_int, kind: c_int, ids: [*]const c_int, count: c_int, repeat: c_int, stream: ?*anyopaque) c_int;
extern fn wk_grouped_experts(w: [*]const u8, stride: usize, x: [*]const f32, out: [*]f32, cols: c_int, rows: c_int, ids: [*]const c_int, count: c_int, repeat: c_int, experts: c_int, kind: c_int, q: [*]u8, scratch: [*]c_int, stream: ?*anyopaque) c_int;
extern fn wk_grouped_swiglu(gate_w: [*]const u8, up_w: [*]const u8, down_w: [*]const u8, gu_stride: usize, down_stride: usize, x: [*]const f32, out: [*]f32, cols: c_int, hidden: c_int, rows: c_int, ids: [*]const c_int, count: c_int, repeat: c_int, experts: c_int, gu_type: c_int, down_type: c_int, gate: [*]f32, up: [*]f32, q: [*]u8, scratch: [*]c_int, stream: ?*anyopaque) c_int;
extern fn wk_expert_tile_ints(count: c_int, experts: c_int, kind: c_int) c_int;
extern fn wk_grouped_gate_up_swiglu(gate: [*]const u8, up: [*]const u8, gu_stride: usize, x: [*]const f32, q: [*]u8, swiglu: [*]f32, cols: c_int, hidden: c_int, ids: [*]const c_int, tok_map: [*]const c_int, count: c_int, experts: c_int, n_tokens: c_int, gu_type: c_int, scratch: [*]c_int, q_ready: c_int, stream: ?*anyopaque) c_int;
extern fn wk_grouped_down_prefill(w: [*]const u8, stride: usize, x: [*]const f32, out: [*]f32, cols: c_int, rows: c_int, ids: [*]const c_int, pos: ?[*]const c_int, count: c_int, experts: c_int, kind: c_int, q: [*]u8, scratch: [*]c_int, stream: ?*anyopaque) c_int;
extern fn wk_launch_quantize_q8_K(x: ?[*]const f32, q: ?*anyopaque, nblocks: c_int, stream: ?*anyopaque) c_int;
extern fn wk_histogram_ids(ids: [*]const c_int, count: c_int, experts: c_int, hist: [*]c_uint, stream: ?*anyopaque) c_int;
extern fn cudaMemsetAsync(dst: ?*anyopaque, value: c_int, count: usize, stream: ?*anyopaque) c_int;
extern fn cudaMemcpy(dst: ?*anyopaque, src: ?*const anyopaque, count: usize, kind: c_int) c_int;
extern fn cudaMemGetInfo(free: *usize, total: *usize) c_int;
// 没有 grouped 模板的量化类型（Q2_0 down）走通用逐槽点积内核。
extern fn wk_graph_indexed(w: [*]const u8, stride: usize, x: [*]f32, q: [*]f32, out: [*]f32, cols: c_int, rows: c_int, kind: c_int, ids: [*]f32, count: c_int, repeat: c_int, stream: ?*anyopaque) c_int;
// 页锁存的主机暂存区：专家权重来自 mmap（可分页），直接 putBytesAsync 只有
// 2 GB/s 量级；先拷进锁页缓冲再异步上传，双缓冲可把主机拷贝与 PCIe 重叠。
extern fn cudaHostAlloc(ptr: *?*anyopaque, size: usize, flags: c_uint) c_int;
extern fn cudaFreeHost(ptr: ?*anyopaque) c_int;
extern fn cudaHostRegister(ptr: *const anyopaque, size: usize, flags: c_uint) c_int;
extern fn cudaHostUnregister(ptr: *const anyopaque) c_int;
extern fn cudaGetLastError() c_int;
extern fn cudaGetErrorString(rc: c_int) [*:0]const u8;
extern "c" fn madvise(address: *anyopaque, length: usize, advice: c_int) c_int;
extern fn cudaEventCreateWithFlags(event: *?*anyopaque, flags: c_uint) c_int;
extern fn cudaEventRecord(event: ?*anyopaque, stream: ?*anyopaque) c_int;
extern fn cudaEventSynchronize(event: ?*anyopaque) c_int;
extern fn cudaEventQuery(event: ?*anyopaque) c_int;
extern fn cudaEventDestroy(event: ?*anyopaque) c_int;
extern fn cudaEventElapsedTime(ms: *f32, start: ?*anyopaque, end: ?*anyopaque) c_int;
extern fn cudaStreamCreateWithFlags(stream: *?*anyopaque, flags: c_uint) c_int;
extern fn cudaStreamDestroy(stream: ?*anyopaque) c_int;
extern fn cudaStreamSynchronize(stream: ?*anyopaque) c_int;
extern fn cudaStreamWaitEvent(stream: ?*anyopaque, event: ?*anyopaque, flags: c_uint) c_int;
extern fn cudaMemcpyAsync(dst: *anyopaque, src: *const anyopaque, size: usize, kind: c_int, stream: ?*anyopaque) c_int;
extern fn wk_launch_gdn_step_rows(state: ?[*]f32, state_stride: c_int, k: ?[*]const f32, k_stride: c_int, v: ?[*]const f32, v_stride: c_int, q: ?[*]const f32, q_stride: c_int, km: ?[*]f32, delta: ?[*]f32, out: ?[*]f32, gamma: ?[*]const f32, beta: ?[*]const f32, heads: c_int, nk: c_int, kd: c_int, vd: c_int, stream: ?*anyopaque) c_int;
extern fn wk_launch_hc_gate_v2(x: ?[*]const f32, gate: ?[*]const f32, y: ?[*]f32, d: c_int, streams: c_int, stream: ?*anyopaque) c_int;
extern fn wk_launch_attn_decode(q: ?[*]const f32, gate: ?[*]const f32, k: ?[*]const f32, v: ?[*]const f32, att: ?[*]f32, out: ?[*]f32, slot: c_int, heads: c_int, gqa: c_int, hd: c_int, kv_dim: c_int, scale: f32, kv_kind: c_int, stream: ?*anyopaque) c_int;
fn ci(x: usize) c_int {
    return @intCast(x);
}
fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

fn inject(res: [*]f32, value: [*]const f32, gates: [*]const f32, width: usize, streams: usize) void {
    for (0..streams) |s| {
        const gain = 2 * sigmoid(gates[s] / @as(f32, @floatFromInt(streams)));
        ops.wk_host_axpy(res + s * width, value, ci(width), gain);
    }
}

fn applyPle(res: [*]f32, key: [*]f32, value: [*]const f32, kn: [*]const f32, qn: [*]const f32, cn: [*]const f32, weights: [*]const f32, history: [*]f32, tmp: [*]f32, width: usize, streams: usize, taps: usize, dilation: usize, pos: usize, eps: f32) void {
    const n = ci(width);
    for (0..streams) |s| {
        const off = s * width;
        ops.wk_host_rms_norm(tmp, res + off, qn + off, n, eps);
        ops.wk_host_rms_norm(key + off, key + off, kn + off, n, eps);
        const dot = f32_dot_f32(n, key + off, tmp) / @sqrt(@as(f32, @floatFromInt(width)));
        const gate = sigmoid(if (dot == 0) 0 else std.math.copysign(@sqrt(@max(@abs(dot), 1e-6)), dot));
        ops.wk_host_scale_copy(tmp, value, n, gate);
        ops.wk_host_rms_norm(key + off, tmp, cn + off, n, eps);
        ops.wk_host_conv_silu(key + off, key + off, history, weights + off * taps, n, ci(width * streams), ci(off), ci(pos), ci(taps), ci(dilation));
        ops.wk_host_axpy(tmp, key + off, n, 1);
        ops.wk_host_axpy(res + off, tmp, n, 1);
    }
}

const AttnHead = struct {
    out: [*]f32,
    q: [*]const f32,
    ck: [*]const f32,
    cv: [*]const f32,
    bk: [*]const f32,
    bv: [*]const f32,
    scores: [*]f32,
    past: usize,
    block: usize,
    heads: usize,
    kv: usize,
    dim: usize,
    fn run(p: *anyopaque, h: usize) void {
        const s: *@This() = @ptrCast(@alignCast(p));
        const n = s.past + s.block;
        const stride = s.kv * s.dim;
        const off = (h / (s.heads / s.kv)) * s.dim;
        const sc = s.scores + h * n;
        var peak: f32 = -std.math.inf(f32);
        for (0..n) |t| {
            const k = if (t < s.past) s.ck + t * stride else s.bk + (t - s.past) * stride;
            sc[t] = f32_dot_f32(ci(s.dim), s.q + h * s.dim, k + off) / @sqrt(@as(f32, @floatFromInt(s.dim)));
            peak = @max(peak, sc[t]);
        }
        var sum: f32 = 0;
        for (0..n) |t| {
            sc[t] = @exp(sc[t] - peak);
            sum += sc[t];
        }
        const row = s.out + h * s.dim;
        @memset(row[0..s.dim], 0);
        for (0..n) |t| {
            const v = if (t < s.past) s.cv + t * stride else s.bv + (t - s.past) * stride;
            ops.wk_host_axpy(row, v + off, ci(s.dim), sc[t] / sum);
        }
    }
};

const GdnConv = struct {
    out: [*]f32,
    x: [*]const f32,
    history: [*]f32,
    w: [*]const f32,
    width: usize,
    offset: usize,
    pos: usize,
    taps: usize,
    dilation: usize,
    fn run(p: *anyopaque, i: usize) void {
        const s: *@This() = @ptrCast(@alignCast(p));
        const ch = s.offset + i;
        const span = (s.taps - 1) * s.dilation;
        const cur = s.x[i];
        const wc = s.w + i * s.taps;
        var acc = cur * wc[s.taps - 1];
        if (span != 0) {
            for (0..s.taps - 1) |j| acc += wc[j] * s.history[((s.pos + j * s.dilation) % span) * s.width + ch];
            s.history[(s.pos % span) * s.width + ch] = cur;
        }
        s.out[i] = acc * sigmoid(acc);
    }
};

const GdnHead = struct {
    out: [*]f32,
    qkv: [*]f32,
    z: [*]const f32,
    ba: [*]const f32,
    dt: [*]const f32,
    decay: [*]const f32,
    norm: [*]const f32,
    state: [*]f32,
    gamma: [*]const f32,
    beta: [*]const f32,
    dim: usize,
    nk: usize,
    nv: usize,
    eps: f32,
    /// 一列 (head, j) 的递推：列与列之间完全独立。
    fn column(p: *anyopaque, r: usize) void {
        const s: *@This() = @ptrCast(@alignCast(p));
        const h = r / s.dim;
        const j = r % s.dim;
        const kh = h % s.nk;
        const g = s.gamma[h];
        const b = s.beta[h];
        const col = s.state + (h * s.dim + j) * s.dim;
        const k = s.qkv + (s.nk + kh) * s.dim;
        const q = s.qkv + kh * s.dim;
        const v = s.qkv + (2 * s.nk + h) * s.dim;
        const delta = b * (v[j] - g * f32_dot_f32(ci(s.dim), col, k));
        for (0..s.dim) |i| col[i] = g * col[i] + delta * k[i];
        s.out[h * s.dim + j] = f32_dot_f32(ci(s.dim), col, q) / @sqrt(@as(f32, @floatFromInt(s.dim)));
    }
    fn normGate(p: *anyopaque, h: usize) void {
        const s: *@This() = @ptrCast(@alignCast(p));
        const y = s.out + h * s.dim;
        ops.wk_host_rms_norm(y, y, s.norm, ci(s.dim), s.eps);
        ops.wk_host_mul_sigmoid(y, s.z + h * s.dim, ci(s.dim));
    }
};

const GdnDev = struct {
    o: *backend.MatvecContext,
    qkv: [*]f32,
    out: [*]f32,
    km: [*]f32,
    delta: [*]f32,
    gb: [*]f32,
    state: [*]f32,
};

fn applyRecurrent(out: [*]f32, qkv: [*]f32, z: [*]const f32, ba: [*]const f32, dt: [*]const f32, decay: [*]const f32, weights: [*]const f32, norm: [*]const f32, history: [*]f32, state: [*]f32, pos: usize, taps: usize, dim: usize, nk: usize, nv: usize, eps: f32, pool: *backend.MatvecContext, dev: ?GdnDev) !void {
    const channels = ci((2 * nk + nv) * dim);
    const tc = if (prof_on) nowNs() else 0;
    var conv_ctx = GdnConv{ .out = qkv, .x = qkv, .history = history, .w = weights, .width = @intCast(channels), .offset = 0, .pos = pos, .taps = taps, .dilation = 1 };
    pool.parallelMap(&conv_ctx, GdnConv.run, @intCast(channels));
    if (prof_on) prof_conv_ns += nowNs() - tc;
    for (0..2 * nk) |h| {
        const x = qkv + h * dim;
        ops.wk_host_scale_copy(x, x, ci(dim), 1 / @sqrt(f32_dot_f32(ci(dim), x, x) + eps));
    }
    // 转换器按交错顺序存放值头，见 qwen4exp.cpp 的线性注意力路径。
    // 递推的列之间独立，按 (head, column) 展平后交给线程池。
    std.debug.assert(nv <= 128);
    var gamma_buf: [128]f32 = undefined;
    var beta_buf: [128]f32 = undefined;
    for (0..nv) |h| {
        const alpha = ba[nv + h] + dt[h];
        gamma_buf[h] = @exp(decay[h] * (@max(alpha, 0) + std.math.log1p(@exp(-@abs(alpha)))));
        beta_buf[h] = sigmoid(ba[h]);
    }
    var ctx = GdnHead{ .out = out, .qkv = qkv, .z = z, .ba = ba, .dt = dt, .decay = decay, .norm = norm, .state = state, .gamma = &gamma_buf, .beta = &beta_buf, .dim = dim, .nk = nk, .nv = nv, .eps = eps };
    const th = if (prof_on) nowNs() else 0;
    if (dev) |d| {
        if (comptime !backend.cuda_built) return error.CudaNotBuilt;
        // GDN state 常驻设备：上传 qkv + gamma/beta，递推在 CUDA 上完成。
        const ch: usize = @intCast(channels);
        try d.o.copyToDevice(@ptrCast(d.qkv), std.mem.sliceAsBytes(qkv[0..ch]));
        var gb: [256]f32 = undefined;
        @memcpy(gb[0..nv], gamma_buf[0..nv]);
        @memcpy(gb[nv .. 2 * nv], beta_buf[0..nv]);
        try d.o.copyToDevice(@ptrCast(d.gb), std.mem.sliceAsBytes(gb[0 .. 2 * nv]));
        const rc = wk_launch_gdn_step_rows(d.state, @intCast(dim * dim), d.qkv + nk * dim, @intCast(dim), d.qkv + 2 * nk * dim, @intCast(dim), d.qkv, @intCast(dim), d.km, d.delta, d.out, d.gb, d.gb + nv, @intCast(nv), @intCast(nk), @intCast(dim), @intCast(dim), null);
        if (rc != 0) return error.CudaMatvecFailed;
        try d.o.copyFromDevice(std.mem.sliceAsBytes(out[0 .. nv * dim]), @ptrCast(d.out));
        // GDN kernel 输出的是 S^T q 的原始点积；主机路径在这里除以 sqrt(dim)。
        const inv = 1 / @sqrt(@as(f32, @floatFromInt(dim)));
        for (out[0 .. nv * dim]) |*v| v.* *= inv;
    } else {
        pool.parallelMap(&ctx, GdnHead.column, nv * dim);
    }
    pool.parallelMap(&ctx, GdnHead.normGate, nv);
    if (prof_on) prof_gdn_head_ns += nowNs() - th;
}

const Model = model_source.ModelSource.Loaded;

fn uint(M: *const Model, comptime key: Bytes) !usize {
    const x = M.infoUint(key) orelse return error.MissingConfig;
    if (x == 0 or x > std.math.maxInt(i32)) return error.InvalidConfig;
    return @intCast(x);
}
fn arr(a: A, M: *const Model, comptime key: Bytes) ![]u64 {
    return (try M.infoUintList(a, key)) orelse return error.MissingConfig;
}
/// 递推层标记。Flash-Next 的 GGUF 省略了 `attention.recurrent_layers`，
/// 此时由 `compress_ratios` 推导：0 是 GDN 递推层，非零是 full attention。
/// 35B 文件同时带两种表示，逐层完全一致（含末层 MTP 块）。
fn recurrentLayers(a: A, M: *const Model, ratios: []const u64, all: usize) ![]u64 {
    if (try M.infoUintList(a, "attention.recurrent_layers")) |r| return r;
    const out = try a.alloc(u64, all);
    fillRecurrent(ratios, out);
    return out;
}
/// 把 `compress_ratios` 翻译成递推层标记：0 → GDN(1)，非零 → full attention(0)。
fn fillRecurrent(ratios: []const u64, out: []u64) void {
    std.debug.assert(out.len == ratios.len);
    for (out, ratios) |*v, ratio| v.* = @intFromBool(ratio == 0);
}
/// 显存是否放得下“全部稠密权重 + 全部路由专家”。放不下时专家留在主机。
fn fitsResidentExperts(available: usize, weight_bytes: usize) bool {
    const reserve: usize = 1536 << 20;
    return weight_bytes <= available -| reserve;
}
fn zeros(a: A, n: usize) ![]f32 {
    const x = try a.alloc(f32, n);
    @memset(x, 0);
    return x;
}
var prof_on: bool = false;
var prof_io: std.Io = undefined;
var prof_dense_ns: u64 = 0;
var prof_expert_ns: u64 = 0;
var prof_expert_bytes: usize = 0;
var prof_tokens: usize = 0;
var prof_total_ns: u64 = 0;
var prof_hc_ns: u64 = 0;
var prof_hc_norm_ns: u64 = 0;
var prof_hc_gate_ns: u64 = 0;
var prof_mixer_ns: u64 = 0;
var prof_gdn_ns: u64 = 0;
var prof_conv_ns: u64 = 0;
var prof_gdn_head_ns: u64 = 0;
var prof_attn_ns: u64 = 0;
var prof_ple_ns: u64 = 0;
// 设备批量路径（CudaGraph）的分段计时；仅在 WUKONG_QWEN4_PROF 下同步后累加。
var cg_pre_ns: u64 = 0;
var cg_mix_ns: u64 = 0;
var cg_post_ns: u64 = 0;
var cg_ffn_ns: u64 = 0;
var cg_expert_ns: u64 = 0;
var cg_expert_cpu_ns: u64 = 0;
var cg_expert_sync_ns: u64 = 0;
var cg_expert_hot: u64 = 0;
var cg_expert_cold: u64 = 0;
var cg_layer_hot: [64]u64 = @splat(0);
var cg_layer_cold: [64]u64 = @splat(0);
var cg_layer_cpu_ns: [64]u64 = @splat(0);
var cg_layer_swaps: [64]u64 = @splat(0);
var cg_swaps: u64 = 0;
var cg_swap_bytes: u64 = 0;
var cg_stage_experts: u64 = 0;
var cg_stage_bytes: u64 = 0;
var cg_expert_get_ns: u64 = 0;
var cg_cpu_gate_ns: u64 = 0;
var cg_cpu_swiglu_ns: u64 = 0;
var cg_cpu_down_ns: u64 = 0;
var cg_input_ns: u64 = 0;
var cg_run_ns: u64 = 0;
var cg_token_ns: u64 = 0;
var cg_frames: u64 = 0;
var cgw_get_ns: u64 = 0;
var cg_hotfill_ns: u64 = 0;
var cg_fillcache_ns: u64 = 0;
var cg_q8pack_ns: u64 = 0;
var prom_ring_n: usize = 0;
var prom_direct_n: usize = 0;
var prom_sync_ns: u64 = 0;
var prom_memcpy_ns: u64 = 0;
var cgw_upload_ns: u64 = 0;
var cgw_wave_ns: u64 = 0;
var cgw_cpu_ns: u64 = 0;
var cgw_merge_ns: u64 = 0;
var cgp_routes_ns: u64 = 0;
var cgp_prep_ns: u64 = 0;
var cgp_hot_ns: u64 = 0;
var cgp_up_ns: u64 = 0;
var cgp_comp_ns: u64 = 0;
var cgp_wave_ns: u64 = 0;
var cgp_lpre_ns: u64 = 0;
var cgp_lmix_ns: u64 = 0;
var cgp_lpost_ns: u64 = 0;
var cgp_lffn_ns: u64 = 0;
var cgp_lin_in_ns: u64 = 0;
var cgp_lin_st_ns: u64 = 0;
var cgp_lin_delta_ns: u64 = 0;
var cgp_lin_out_ns: u64 = 0;
var cgp_attn_qkv_ns: u64 = 0;
var cgp_attn_kv_ns: u64 = 0;
var cgp_attn_core_ns: u64 = 0;
var cgp_attn_out_ns: u64 = 0;
var cgp_sel_ns: u64 = 0;
var cgp_idx_ns: u64 = 0;
var cgp_input_ns: u64 = 0;
var cgp_ffn_dense_ns: u64 = 0;
var cgp_ffn_expert_ns: u64 = 0;
// 仅 WUKONG_QWEN4_PROF：用 CUDA event 测量单行解码每层 dense / shared / hot / merge 的 GPU 时间。
var trace_ev: [7]?*anyopaque = .{ null, null, null, null, null, null, null };
var trace_dense_ns: u64 = 0;
var trace_shared_ns: u64 = 0;
var trace_hot_ns: u64 = 0;
var trace_merge_ns: u64 = 0;
var trace_gap_ns: u64 = 0;
// 仅 WUKONG_QWEN4_PROF：MTP 轮次的草稿/验证/补算阶段耗时。
var mtp_draft_ns: u64 = 0;
var mtp_verify_ns: u64 = 0;
var mtp_accept_ns: u64 = 0;
var mtp_draft_input_ns: u64 = 0;
var mtp_draft_run_ns: u64 = 0;
var mtp_draft_token_ns: u64 = 0;
var mtp_accept_input_ns: u64 = 0;
var mtp_accept_run_ns: u64 = 0;

fn nowNs() u64 {
    return @intCast(std.Io.Clock.Timestamp.now(prof_io, .awake).raw.nanoseconds);
}
fn traceMark(stream: ?*anyopaque, idx: usize) void {
    if (!prof_on) return;
    if (trace_ev[idx] == null) {
        var ev: ?*anyopaque = null;
        if (cudaEventCreateWithFlags(&ev, 0) != 0) return;
        trace_ev[idx] = ev;
    }
    _ = cudaEventRecord(trace_ev[idx], stream);
}

fn projected(a: A, o: *backend.MatvecContext, m: Matrix, x: []const f32, plane: usize) ![]f32 {
    const t = if (prof_on) nowNs() else 0;
    defer if (prof_on) {
        prof_dense_ns += nowNs() - t;
    };
    const y = try a.alloc(f32, m.rows);
    try m.apply(o, y, x, plane);
    return y;
}
fn rms(x: []f32, y: []const f32, w: []const f32, eps: f32) void {
    ops.wk_host_rms_norm(x.ptr, y.ptr, w.ptr, ci(x.len), eps);
}
/// 张量视图（GGUF 顺序维度：[cols, rows(, planes)]）→ backend.Matrix。
fn matrixFromView(o: *backend.MatvecContext, tv: model_source.TensorView, cols: usize, rows: usize, planes: usize, upload: bool) !Matrix {
    if (tv.dims.len != (if (planes == 1) @as(usize, 2) else 3) or tv.dims[0] != cols or tv.dims[1] != rows or (planes > 1 and tv.dims[2] != planes)) return error.InvalidMatrixShape;
    switch (tv.ttype) {
        .f32, .bf16, .f16, .q8_0, .nvfp4, .q4_0, .q5_0, .iq4_nl, .q4_k, .q5_k, .q6_k, .iq2_s, .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .iq4_xs, .q2_k, .q3_k, .q2_0 => {},
        else => return error.UnsupportedMatrixType,
    }
    const be = gguf.blockElems(tv.ttype);
    if (cols % be != 0) return error.InvalidMatrixShape;
    const need = (cols / be) * gguf.blockBytes(tv.ttype) * rows * planes;
    if (tv.data.len < need) return error.InvalidMatrixShape;
    const data = tv.data[0..need];
    const dev = if (upload) try o.upload(data) else null;
    return .{ .bytes = data, .cols = cols, .rows = rows, .planes = planes, .kind = tv.ttype, .device = dev };
}

// ---------------------------------------------------------------------------
// 多卡流水线：按显存动态划分层区间（纯函数，带单测）
// ---------------------------------------------------------------------------

/// 单层权重字节数：所有上传到设备的矩阵字节（含专家平面）之和。
fn matrixBytes(m: Matrix) usize {
    return m.bytes.len;
}
fn layerDeviceBytes(w: *const Layer) usize {
    var total: usize = 0;
    for ([_]*const Matrix{ &w.pre.up, &w.pre.down.a, &w.router, &w.experts.a, &w.down, &w.sg, &w.su, &w.sd }) |m| total += matrixBytes(m.*);
    if (w.pre.down.b) |*m| total += matrixBytes(m.*);
    if (w.post.down.b) |*m| total += matrixBytes(m.*);
    total += matrixBytes(w.post.up);
    total += matrixBytes(w.post.down.a);
    switch (w.mixer) {
        .linear => |*l| {
            total += matrixBytes(l.qkvz.a);
            if (l.qkvz.b) |*m| total += matrixBytes(m.*);
            total += matrixBytes(l.ba.a);
            if (l.ba.b) |*m| total += matrixBytes(m.*);
            total += matrixBytes(l.out);
        },
        .attn => |*at| {
            total += matrixBytes(at.q) + matrixBytes(at.k) + matrixBytes(at.v) + matrixBytes(at.out) +
                matrixBytes(at.iq) + matrixBytes(at.ik);
        },
    }
    if (w.experts.b) |*up| total += matrixBytes(up.*);
    // 每层的小向量（norm/conv 等）在 Graph 中按 f32 上传，也计入。
    total += (w.pre.norm.len + w.post.norm.len + w.shared_gate.len) * @sizeOf(f32);
    switch (w.mixer) {
        .linear => |l| total += (l.conv.len + l.norm.len + l.dt.len + l.decay.len) * @sizeOf(f32),
        .attn => |at| total += (at.qn.len + at.kn.len + at.iqn.len + at.ikn.len) * @sizeOf(f32),
    }
    return total;
}

/// 一个流水线 stage：一个设备（`dev < 0` 表示 CPU/host）及其连续层区间。
pub const StageSpan = struct {
    /// 设备下标（对应调用方传入的显存容量数组）；-1 表示 host。
    dev: i32,
    begin: usize,
    end: usize,
};

pub const StagePlan = struct {
    /// 长度 = 设备数；有效前缀为 `spans[0..span_count]`。
    spans: []StageSpan,
    span_count: usize,
    /// 全部层是否都能放在设备上；否则 `host_begin` 起的剩余层归 host stage。
    all_on_devices: bool,
    host_begin: usize,
};

/// 把总预算 `budget` 按容量比例分给单卡（用 128 位乘法避免 64 位溢出）。
fn scaledAllow(budget: usize, cap: usize, max_cap: usize) usize {
    if (max_cap == 0) return cap;
    const t: u128 = @as(u128, budget) * @as(u128, cap) / @as(u128, max_cap);
    return @min(cap, @max(@as(usize, 1), @as(usize, @intCast(@min(t, @as(u128, cap))))));
}

fn stagePlanTry(layer_bytes: []const usize, caps: []const usize, allow: []const usize, out: []StageSpan) ?usize {
    const n = layer_bytes.len;
    const nd = caps.len;
    for (out) |*s| s.* = .{ .dev = -1, .begin = 0, .end = 0 };
    var layer: usize = 0;
    var stage: usize = 0;
    for (0..nd) |d| {
        const start = layer;
        var used: usize = 0;
        while (layer < n) {
            const b = layer_bytes[layer];
            if (used + b > allow[d] or used + b > caps[d]) break;
            used += b;
            layer += 1;
        }
        if (layer > start) {
            out[stage] = .{ .dev = @intCast(d), .begin = start, .end = layer };
            stage += 1;
        }
    }
    if (layer != n) return null;
    return stage;
}

/// 按层字节和每设备可用显存规划连续层区间。
///
/// 先按容量比例做均衡：二分查找每个容量单元允许的字节预算 `T`，设备 `d`
/// 的可用预算为 `T * caps[d] / max_cap`（等容量卡即每卡 `T`），贪心顺序装入。
/// 若全部层无法装入设备，则按满容量贪心装入前缀，剩余层返回给 host stage
///（`all_on_devices = false`，`host_begin` 指向第一个放到 host 的层）。
/// 返回的 `spans` 覆盖所有设备 stage；host stage 由调用方以 `[host_begin, n)`
/// 追加。
pub fn planStages(a: A, layer_bytes: []const usize, caps: []const usize) !StagePlan {
    const n = layer_bytes.len;
    const nd = caps.len;
    if (n == 0) return error.InvalidConfig;
    const spans = try a.alloc(StageSpan, nd);
    errdefer a.free(spans);
    for (spans) |*sp| sp.* = .{ .dev = -1, .begin = 0, .end = 0 };
    var max_cap: usize = 0;
    var total_cap: usize = 0;
    var total_bytes: usize = 0;
    for (caps) |c| {
        max_cap = @max(max_cap, c);
        total_cap +|= c;
    }
    for (layer_bytes) |b| total_bytes +|= b;
    const allow = try a.alloc(usize, nd);
    defer a.free(allow);
    if (nd != 0 and total_cap >= total_bytes) {
        // 二分最小预算，使全部层可装入。
        var lo: usize = 1;
        var hi: usize = total_bytes;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            for (0..nd) |d| allow[d] = scaledAllow(mid, caps[d], max_cap);
            if (stagePlanTry(layer_bytes, caps, allow, spans) != null) hi = mid else lo = mid + 1;
        }
        for (0..nd) |d| allow[d] = scaledAllow(lo, caps[d], max_cap);
        if (stagePlanTry(layer_bytes, caps, allow, spans)) |count| {
            return .{ .spans = spans, .span_count = count, .all_on_devices = true, .host_begin = n };
        }
    }
    // 放不下全部：满容量贪心装入前缀，其余层归 host。
    @memcpy(allow, caps);
    var count: usize = 0;
    {
        const n_layers = layer_bytes.len;
        var layer: usize = 0;
        for (0..nd) |d| {
            const start = layer;
            var used: usize = 0;
            while (layer < n_layers) {
                const b = layer_bytes[layer];
                if (used + b > caps[d]) break;
                used += b;
                layer += 1;
            }
            if (layer > start) {
                spans[count] = .{ .dev = @intCast(d), .begin = start, .end = layer };
                count += 1;
            }
        }
    }
    const host_begin: usize = if (count > 0) spans[count - 1].end else 0;
    return .{ .spans = spans, .span_count = count, .all_on_devices = host_begin == n, .host_begin = host_begin };
}

/// 加载第 `i` 层的全部权重。`offload=true` 时矩阵只留主机视图（CPU 冷专家 /
/// host stage）；否则通过 `l.o` 上传到该 stage 的设备。
const LayerDims = struct {
    d: usize,
    hc: usize,
    rank: usize,
    ne: usize,
    ff: usize,
    sf: usize,
    conv: usize,
    nv: usize,
    dim: usize,
    taps: usize,
    heads: usize,
    hd: usize,
    kv: usize,
    ih: usize,
    idim: usize,
    budget: usize,
};

fn loadLayer(l: Loader, dm: LayerDims, i: usize, ratio: u64, is_recur: bool, offload: bool) !Layer {
    var w: Layer = undefined;
    w.dec_a = null;
    w.dec_up = null;
    w.dec_down = null;
    var buf: [40]u8 = undefined;
    var l2 = l;
    l2.base = if (l.nextn) try std.fmt.bufPrint(&buf, "blk.{d}.nextn.", .{i}) else try std.fmt.bufPrint(&buf, "blk.{d}.", .{i});
    w.pre = try HC.load(l2, "hc_attn", dm.d, dm.hc, dm.rank, false);
    w.post = try HC.load(l2, "hc_ffn", dm.d, dm.hc, dm.rank, false);
    w.router = try l2.matrix("ffn_gate_inp.weight", dm.d, dm.ne, 1);
    w.experts = if (offload)
        try l2.pairHost("ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps", dm.d, dm.ff, dm.ff, dm.ne)
    else
        try l2.pair("ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps", dm.d, dm.ff, dm.ff, dm.ne);
    w.down = if (offload) try l2.matrixHost("ffn_down_exps.weight", dm.ff, dm.d, dm.ne) else try l2.matrix("ffn_down_exps.weight", dm.ff, dm.d, dm.ne);
    w.shared_gate = try l2.vec("ffn_gate_inp_shexp.weight", dm.d);
    w.sg = try l2.matrix("ffn_gate_shexp.weight", dm.d, dm.sf, 1);
    w.su = try l2.matrix("ffn_up_shexp.weight", dm.d, dm.sf, 1);
    w.sd = try l2.matrix("ffn_down_shexp.weight", dm.sf, dm.d, 1);
    if (is_recur) {
        w.mixer = .{
            .linear = .{
                .qkvz = try l2.pair("attn_qkv_gate", "attn_qkv", "attn_gate", dm.d, dm.conv, dm.nv * dm.dim, 1),
                .ba = try l2.pair("ssm_beta_alpha", "ssm_beta", "ssm_alpha", dm.d, dm.nv, dm.nv, 1),
                .out = try l2.matrix("ssm_out.weight", dm.nv * dm.dim, dm.d, 1),
                .conv = try l2.vec("ssm_conv1d.weight", dm.conv * dm.taps),
                .dt = try l2.vec("ssm_dt.bias", dm.nv),
                .decay = try l2.vec("ssm_a", dm.nv),
                .norm = try l2.vec("ssm_norm.weight", dm.dim),
            },
        };
    } else {
        if (ratio < 2 or dm.budget % ratio != 0) return error.InvalidConfig;
        w.mixer = .{
            .attn = .{
                .ratio = ratio,
                .q = try l2.matrix("attn_q.weight", dm.d, 2 * dm.heads * dm.hd, 1),
                .k = try l2.matrix("attn_k.weight", dm.d, dm.kv * dm.hd, 1),
                .v = try l2.matrix("attn_v.weight", dm.d, dm.kv * dm.hd, 1),
                .out = try l2.matrix("attn_output.weight", dm.heads * dm.hd, dm.d, 1),
                .qn = try l2.vec("attn_q_norm.weight", dm.hd),
                .kn = try l2.vec("attn_k_norm.weight", dm.hd),
                .iq = try l2.matrix("indexer.q_proj.weight", dm.d, dm.ih * dm.idim, 1),
                .ik = try l2.matrix("indexer.k_proj.weight", dm.d, dm.idim, 1),
                .iqn = try l2.vec("indexer.q_norm.weight", dm.idim),
                .ikn = try l2.vec("indexer.k_norm.weight", dm.idim),
            },
        };
    }
    return w;
}

/// 引擎与模型存储格式之间的唯一接口：按 GGUF 逻辑张量名取值，
/// GGUF 分片与 HF safetensors 的差异（命名映射、权重重排、拼接/拆分）
/// 都在 model_source 的适配层里完成。
const Loader = struct {
    a: A,
    o: *backend.MatvecContext,
    loaded: *const model_source.ModelSource.Loaded,
    base: Bytes = "",
    /// 加载 `blk.N.nextn.*`（MTP 草稿层）时置位：层前缀变为 `blk.N.nextn.`。
    nextn: bool = false,

    fn find(l: Loader, name: Bytes) !?model_source.TensorView {
        var buf: [160]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ l.base, name });
        return try l.loaded.tensor(l.a, key);
    }
    fn src(l: Loader, name: Bytes) !model_source.TensorView {
        return try l.find(name) orelse error.MissingTensor;
    }
    fn matrix(l: Loader, name: Bytes, n: usize, m: usize, planes: usize) !Matrix {
        return l.matrixWithUpload(name, n, m, planes, true);
    }
    /// 与 `matrix` 相同，但只保留主机视图，不申请显存。
    fn matrixHost(l: Loader, name: Bytes, n: usize, m: usize, planes: usize) !Matrix {
        return l.matrixWithUpload(name, n, m, planes, false);
    }
    fn matrixWithUpload(l: Loader, name: Bytes, n: usize, m: usize, planes: usize, upload: bool) !Matrix {
        const tv = try l.src(name);
        return matrixFromView(l.o, tv, n, m, planes, upload);
    }
    fn vec(l: Loader, name: Bytes, n: usize) ![]const f32 {
        const tv = try l.src(name);
        if (tv.nElems() != n) return error.InvalidVectorShape;
        return try l.loaded.tensorToF32(l.a, tv);
    }
    fn pair(l: Loader, comptime fused: Bytes, comptime first: Bytes, comptime second: Bytes, n: usize, p: usize, q: usize, planes: usize) !Pair {
        if (try l.find(fused ++ ".weight") != null) return .{ .a = try l.matrix(fused ++ ".weight", n, p + q, planes), .split = p };
        return .{ .a = try l.matrix(first ++ ".weight", n, p, planes), .b = try l.matrix(second ++ ".weight", n, q, planes), .split = p };
    }
    /// 专家对留在主机：两个投影都不上传显存。
    fn pairHost(l: Loader, comptime fused: Bytes, comptime first: Bytes, comptime second: Bytes, n: usize, p: usize, q: usize, planes: usize) !Pair {
        if (try l.find(fused ++ ".weight") != null) return .{ .a = try l.matrixHost(fused ++ ".weight", n, p + q, planes), .split = p };
        return .{ .a = try l.matrixHost(first ++ ".weight", n, p, planes), .b = try l.matrixHost(second ++ ".weight", n, q, planes), .split = p };
    }
};

const HcGate = struct {
    y: [*]f32,
    x: [*]const f32,
    gate: [*]const f32,
    n: usize,
    streams: usize,
    fn run(p: *anyopaque, i: usize) void {
        const s: *@This() = @ptrCast(@alignCast(p));
        var acc: f32 = 0;
        for (0..s.streams) |k| acc += s.x[k * s.n + i] * sigmoid(s.gate[k * s.n + i]);
        s.y[i] = acc / @as(f32, @floatFromInt(s.streams));
    }
};

pub const Pair = struct {
    a: Matrix,
    b: ?Matrix = null,
    split: usize,
    fn apply(p: Pair, a: A, o: *backend.MatvecContext, x: []const f32, plane: usize) ![]f32 {
        if (p.b) |b| {
            const y = try a.alloc(f32, p.a.rows + b.rows);
            try p.a.apply(o, y[0..p.split], x, plane);
            try b.apply(o, y[p.split..], x, plane);
            return y;
        }
        return projected(a, o, p.a, x, plane);
    }
};

fn planeBytes(m: Matrix) usize {
    return m.bytes.len / m.planes;
}

/// 激活量化缓冲的字节上界（q8_K 每 256 元素 292 B），换算成 f32 槽数。
fn quantScratchFloats(count: usize, cols: usize) usize {
    const blocks = (cols + 255) / 256;
    return (count * blocks * 292 + 3) / 4 + 16;
}

fn expertTileInts(count: usize, experts: usize, kind: c_int) usize {
    if (comptime backend.cuda_built) return @intCast(@max(1, wk_expert_tile_ints(@intCast(count), @intCast(experts), kind)));
    return 1;
}

/// 一个专家平面的设备视图：`base` 里按槽号紧凑排列。
fn cacheView(m: Matrix, base: [*]u8, slots: usize) Matrix {
    const plane = planeBytes(m);
    return .{
        .bytes = m.bytes[0 .. plane * slots],
        .device = base,
        .cols = m.cols,
        .rows = m.rows,
        .planes = slots,
        .kind = m.kind,
    };
}

const AdaptSwapReq = struct {
    layer_id: u16,
    expert: u16,
    slot: u16,
};

const CacheLayer = struct {
    gate: Matrix,
    up: ?Matrix = null,
    down: Matrix,
    /// `expert -> 槽号`，-1 表示未驻留。
    slot_of: []i16,
    /// 路由命中计数：达到阈值才换入，避免把只出现一次的冷专家搬上卡。
    heat: []u16,
    /// 衰减后的频率分数（半衰期 128 token），用于按频率选择换出受害者。
    crf: []f32,
    /// 最近一次更新 `crf` 的 token 序号。
    crf_tick: []u32,
    /// `槽号 -> 专家`，用于自适应换出时找到受害者。
    slot_expert: []i16,
    /// `槽号 -> 已排入拷贝流、等待下一个 token 激活的专家`（-1 表示无）。
    /// 换入延后一个 token 才映射到 `slot_of`，拷贝与当前 token 的计算重叠。
    pending_expert: []i16,
    /// `槽号 -> 最近一次被路由的 token 序号`，越小越该换出。
    slot_age: []u32,
    /// `专家 -> 最近一次被换出的 token 序号`，用于冷却期避免来回抖动。
    evict_tick: []u32,
    // 常驻槽之后预留给批量预填充临时使用的槽。
    resident_capacity: usize,
    next: usize = 0,
};

/// 更新一个专家的路由热度：累计次数用于换入门槛与 profile，
/// 衰减分数用于自适应换槽的频率分级。
fn touchExpert(c: *CacheLayer, expert: usize, tick: u32) void {
    const prev = c.crf_tick[expert];
    const dt: u32 = if (tick > prev) tick - prev else 0;
    const decay: f32 = if (dt == 0) 1.0 else @exp2(-@as(f32, @floatFromInt(dt)) / 128.0);
    c.crf[expert] = c.crf[expert] * decay + 1.0;
    c.crf_tick[expert] = tick;
    if (c.heat[expert] < std.math.maxInt(u16)) c.heat[expert] += 1;
}

/// 预填充用的热度是 527 个 token 累积的；解码开始前清掉频率计数，否则
/// 解码分布漂移时旧热专家的 crf 会把槽位永久钉死（自适应换槽几乎不发生）。
/// 槽位映射本身保留，随后按解码期的实际频率重新学习。
fn resetAdaptiveCounts(e: *Engine) void {
    const ec = e.cache orelse return;
    for (ec.layers) |*c| {
        @memset(c.heat, 0);
        @memset(c.crf, 0);
        @memset(c.crf_tick, 0);
        @memset(c.evict_tick, 0);
        @memset(c.slot_age, 0);
        @memset(c.pending_expert, -1);
    }
    e.tick = 0;
}

fn activatePendingSwaps(c: *CacheLayer, tick: u32) void {
    for (c.pending_expert, 0..) |*p, slot| {
        if (p.* < 0) continue;
        const expert: usize = @intCast(p.*);
        c.slot_of[expert] = @intCast(slot);
        c.slot_expert[slot] = p.*;
        c.slot_age[slot] = tick;
        p.* = -1;
    }
}

fn layerHasPending(c: *const CacheLayer) bool {
    for (c.pending_expert) |p| if (p >= 0) return true;
    return false;
}

/// 热专家槽：VRAM 里按层保存最近/最热专家的 gate/up/down 平面。
/// 槽满后新的专家不再换入，直接交给 CPU 计算（温专家）。
const ExpertCache = struct {
    layers: []CacheLayer,
    /// 同一专家被路由多少次后才换入显存。
    promote_at: u16 = 2,
    /// 预填充阶段只统计热度、不换入；预填充结束后按热度一次性填槽。
    calibrate: bool = true,
    ids_host: []c_int,
    ids_dev: [*]c_int,
    x_dev: [*]f32,
    x_cap: usize,
    swiglu: [*]f32,
    down_out: [*]f32,
    q: [*]u8,
    scratch: [*]c_int,
    scratch_ints: usize,
    max_count: usize,
};
pub const HC = struct {
    norm: []const f32,
    down: Pair,
    up: Matrix,
    fn load(l: Loader, comptime prefix: Bytes, d: usize, hc: usize, r: usize, head: bool) !HC {
        return .{
            .norm = try l.vec(prefix ++ "_norm.weight", d * hc),
            .up = try l.matrix(prefix ++ "_up.weight", r, d * hc, 1),
            .down = if (head) .{ .a = try l.matrix(prefix ++ "_down.weight", d * hc, r, 1), .split = r } else try l.pair(prefix ++ "_down_inject", prefix ++ "_down", prefix ++ "_inject", d * hc, r, hc, 1),
        };
    }
    fn mix(h: HC, a: A, e: *Engine, o: *backend.MatvecContext, res: []const f32) !struct { x: []f32, inject: []const f32 } {
        const tn = if (prof_on) nowNs() else 0;
        const xn = try a.alloc(f32, res.len);
        for (0..e.hc) |s| {
            const i = s * e.d;
            rms(xn[i..][0..e.d], res[i..][0..e.d], h.norm[i..][0..e.d], e.eps);
        }
        if (prof_on) prof_hc_norm_ns += nowNs() - tn;
        const lo = try h.down.apply(a, o, xn, 0);
        ops.wk_host_silu_div(lo.ptr, ci(h.down.split), @floatFromInt(e.hc));
        const x = try a.alloc(f32, e.d);
        const tg = if (prof_on) nowNs() else 0;
        if (o.* == .cuda and e.hc_xn_dev != null) {
            if (comptime backend.cuda_built) {
                try o.copyToDevice(@ptrCast(e.hc_xn_dev.?), std.mem.sliceAsBytes(xn));
                try o.applyToDevice(h.up, lo[0..h.down.split], e.hc_gates_dev.?);
                if (wk_launch_hc_gate_v2(e.hc_xn_dev.?, e.hc_gates_dev.?, e.hc_y_dev.?, ci(e.d), ci(e.hc), null) != 0) return error.CudaMatvecFailed;
                try o.copyFromDevice(std.mem.sliceAsBytes(x), @ptrCast(e.hc_y_dev.?));
            } else return error.CudaNotBuilt;
        } else {
            const gates = try projected(a, o, h.up, lo[0..h.down.split], 0);
            var gate_ctx = HcGate{ .y = x.ptr, .x = xn.ptr, .gate = gates.ptr, .n = e.d, .streams = e.hc };
            const pool: *backend.MatvecContext = if (e.host_o) |*hp| hp else o;
            pool.parallelMap(&gate_ctx, HcGate.run, e.d);
        }
        if (prof_on) prof_hc_gate_ns += nowNs() - tg;
        return .{ .x = x, .inject = lo[h.down.split..] };
    }
};
pub const Linear = struct { qkvz: Pair, ba: Pair, out: Matrix, conv: []const f32, dt: []const f32, decay: []const f32, norm: []const f32 };
pub const Attn = struct { q: Matrix, k: Matrix, v: Matrix, out: Matrix, qn: []const f32, kn: []const f32, iq: Matrix, ik: Matrix, iqn: []const f32, ikn: []const f32, ratio: usize };
pub const Layer = struct {
    pre: HC,
    post: HC,
    mixer: union(enum) { linear: Linear, attn: Attn },
    router: Matrix,
    experts: Pair,
    down: Matrix,
    shared_gate: []const f32,
    sg: Matrix,
    su: Matrix,
    sd: Matrix,
    /// 主机预解码的 IQ3 4-bit 权重视图（仅 CPU 冷专家使用，GPU 仍用原始字节）。
    dec_a: ?[]const u8 = null,
    dec_up: ?[]const u8 = null,
    dec_down: ?[]const u8 = null,
};
fn iq3DecKind(kind: gguf.TensorType) u8 {
    return switch (kind) {
        .iq3_xxs => 1,
        .iq3_s => 2,
        else => 0,
    };
}
pub const Ple = struct { layer: usize, table: Matrix, scale: f32, mul: []const u64, sizes: []const u64, offsets: []const u64, per: usize, eos: u32, taps: usize, key: Matrix, value: Matrix, kn: []const f32, qn: []const f32, cn: []const f32, conv: []const f32 };
const State = struct { hist: []f32 = &.{}, delta: []f32 = &.{}, delta_dev: ?[*]f32 = null, keys: []u8 = &.{}, values: []u8 = &.{}, pooled: []f32 = &.{}, partial: []f32 = &.{} };
fn mapFile(io: std.Io, path: Bytes) !std.Io.File.MemoryMap {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    // ngram 表可能与其他权重同片，按需调页可避免映射时预读整张表。
    return f.createMemoryMap(io, .{ .len = @intCast((try f.stat(io)).size), .populate = false, .protection = .{ .read = true } });
}
fn shortPrefillEnabled() bool {
    return !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_SHORT_PREFILL") orelse "1", "0");
}

const ExpertHostRange = struct {
    start: usize,
    end: usize,

    fn lessThan(_: void, lhs: ExpertHostRange, rhs: ExpertHostRange) bool {
        return lhs.start < rhs.start;
    }
};

pub const Engine = struct {
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    /// 统一模型源（GGUF 或 safetensors 目录），引擎不区分存储格式。
    loaded: *model_source.ModelSource.Loaded = undefined,
    o: backend.MatvecContext,
    /// 专家留在主机时使用；稠密权重仍由 `o`（CUDA）计算。
    host_o: ?backend.MatvecContext = null,
    vram_budget: ?*backend.VramBudget = null,
    low_vram: bool = false,
    cache: ?ExpertCache = null,
    /// 按最大上下文预先占住的会话显存：生成前释放给本轮图/会话使用，
    /// 结束后立即重新占回，避免热专家槽或其它进程抢占导致生成中途 OOM。
    ctx_reserve: ?[*]u8 = null,
    ctx_reserve_bytes: usize = 0,
    /// 全体热专家槽共用一块连续设备分配；整块申请/释放避免上百次 cudaMalloc。
    cache_slab: ?[*]u8 = null,
    cache_slab_bytes: usize = 0,
    /// 预填充专家波次上传槽：整层复用同一份设备缓冲，不占热专家槽预算。
    stage_base: ?[*]u8 = null,
    stage_gate_dev: ?[*]u8 = null,
    stage_up_dev: ?[*]u8 = null,
    stage_down_dev: ?[*]u8 = null,
    stage_gate_stride: usize = 0,
    stage_up_stride: usize = 0,
    stage_down_stride: usize = 0,
    stage_slot_bytes: usize = 0,
    stage_slots: usize = 0,
    /// 长提示预填充的整层专家权重双缓冲（两块，按层交替）及异步预取流/事件。
    pf_stream: ?*anyopaque = null,
    pf_buf: ?[*]u8 = null,
    pf_region: usize = 0,
    pf_gate_off: usize = 0,
    pf_up_off: usize = 0,
    pf_down_off: usize = 0,
    pf_ready: [2]?*anyopaque = .{ null, null },
    pf_used: [2]?*anyopaque = .{ null, null },
    pf_used_valid: [2]bool = .{ false, false },
    pf_active: bool = false,
    /// 流式预填充期间的每层专家路由计数（设备端），结束后用于填热专家槽。
    heat_dev: ?[*]u8 = null,
    heat_planes: usize = 0,
    pinned_expert_ranges: []const ExpertHostRange = &.{},
    expert_arena: ?[]align(2 << 20) u8 = null,
    /// 预解码 IQ3 主机权重区（`decodeHostIq3` 分配，随 unpin 释放）。
    decoded_iq3: ?[]u8 = null,
    prompt_cache: bool = false,
    suffix_ngram: usize = 0,
    /// 稠密 q8_0 权重是否已被原地重排为紧凑布局（下一次预填充前需恢复）。
    dense_packed: bool = false,
    /// 解码自适应换槽：每 token 的预算与 token 序号。
    adapt_swaps: u16 = 0,
    adapt_at: u16 = 3,
    adapt_crf: f32 = 0,
    adapt_margin: f32 = 2.0,
    adapt_unpinned: bool = true,
    adapt_cooldown: u32 = 0,
    adapt_left: u16 = 0,
    tick: u32 = 0,
    /// 双缓冲锁页暂存区与各自的完成事件。
    stage_pin: ?[]u8 = null,
    stage_pin_events: [8]?*anyopaque = .{ null, null, null, null, null, null, null, null },
    pin_cursor: u3 = 0,
    /// GDN 设备递推的常驻 scratch（CUDA 时分配）。
    gdn_qkv_dev: ?[*]f32 = null,
    gdn_out_dev: ?[*]f32 = null,
    gdn_km_dev: ?[*]f32 = null,
    gdn_delta_dev: ?[*]f32 = null,
    gdn_gb_dev: ?[*]f32 = null,
    hc_xn_dev: ?[*]f32 = null,
    hc_gates_dev: ?[*]f32 = null,
    hc_y_dev: ?[*]f32 = null,
    attn_k_dev: ?[*]f32 = null,
    attn_v_dev: ?[*]f32 = null,
    attn_q_dev: ?[*]f32 = null,
    attn_gate_dev: ?[*]f32 = null,
    attn_out_dev: ?[*]f32 = null,
    attn_att_dev: ?[*]f32 = null,
    // ---- 多卡流水线：stage 设备、层区间与各自的 MatvecContext ----
    /// 每个 stage 的 CUDA 设备号；<0 表示 CPU/host stage。为空表示单设备原路径。
    stage_dev: []c_int = &.{},
    stage_begin: []usize = &.{},
    stage_end: []usize = &.{},
    /// 每个 stage 的上下文（stage 0 即 `e.o`；host stage 指向 CPU 上下文）。
    stage_ctx: []*backend.MatvecContext = &.{},
    /// 本引擎拥有、需在 deinit 释放的 stage 上下文（stage 1..N-1）。
    stage_owned: []*backend.MatvecContext = &.{},
    /// 测试用：多卡路径预填充末块把末行 logits 拷到这个主机缓冲。
    staged_logits_out: ?[]f32 = null,
    /// CLI `--no-stage`：关闭多卡流水线，走单设备/专家 offload 路径。
    no_stage: bool = false,
    /// CLI `--batch-k`：预填充批宽上限（token 数）；null 按默认规则。
    batch_k: ?usize = null,
    sampler: Sampler,
    limit: usize,
    eos: u32,
    d: usize,
    hc: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    rd: usize,
    nk: usize,
    nv: usize,
    dim: usize,
    taps: usize,
    ih: usize,
    idim: usize,
    budget: usize,
    top: usize,
    eps: f32,
    theta: f32,
    expert_scale: f32,
    kt: backend.KvType,
    embed: Matrix,
    head: Matrix,
    final: HC,
    layers: []Layer,
    ple: ?Ple,
    nextn: ?struct { layer: Layer, proj: Matrix, enorm: []const f32, hnorm: []const f32, final: HC } = null,
    pub fn load(e: *Engine, parent: A, path: Bytes, io: std.Io, threads: usize, kind: backend.Kind, kt: backend.KvType, want_mtp: bool) !void {
        return e.loadWithVram(parent, path, io, threads, kind, kt, want_mtp, null, null, false, null);
    }

    /// 初始化后端上下文：显存预算、MatvecContext，以及 CUDA 路径需要的
    /// 主机并行池与设备暂存缓冲。
    /// 返回专家是否需要卸载到主机（仅 CUDA 且权重装不下时）。
    fn initMatvec(e: *Engine, a: A, io: std.Io, threads: usize, kind: backend.Kind, wide: usize, conv: usize, ff: usize, sf: usize, vocab: usize, ne: usize, max_vram: ?usize, weight_bytes: usize) !bool {
        if (max_vram) |limit| {
            if (limit <= backend.VramBudget.runtime_reserve) return error.VramLimitExceeded;
            e.vram_budget = try a.create(backend.VramBudget);
            e.vram_budget.?.* = .{ .limit = limit };
        }
        e.o = try backend.MatvecContext.initWithBudget(a, io, kind, threads, @max(wide, conv, ff, sf, e.nv * e.dim, e.heads * e.hd), @max(vocab, conv + e.nv * e.dim, wide, ne, 2 * ff), e.vram_budget);
        errdefer e.o.deinit();
        const cuda = kind == .cuda and backend.cuda_built;
        const available = if (cuda) e.availableVram() else 0;
        e.low_vram = cuda and available <= (8 << 30);
        const offload = cuda and !fitsResidentExperts(available, weight_bytes);
        if (cuda) std.debug.print("[qwen4exp] CUDA 可用预算 {d} MiB，路由专家{s}\n", .{
            available >> 20, if (offload) "使用 CPU/GPU 混合放置" else "全部驻留显卡",
        });
        if (cuda) {
            // 即使专家全部驻留，GDN/HC 的主机并行循环也需要一个 CPU 线程池。
            // 专家卸载到 CPU 时需要更高的内存并行度；仅自动模式选取最多 32 个线程，
            // 显式 --threads 始终优先。其他执行路径继续沿用原来的默认值。
            const host_threads = if (offload and threads == 0)
                @min(std.Thread.getCpuCount() catch 8, 32)
            else
                threads;
            e.host_o = try backend.initCpuMatvec(a, io, host_threads, wide);
            errdefer if (e.host_o) |*h| h.deinit();
            e.gdn_qkv_dev = @ptrCast(@alignCast(try e.o.allocDevice(conv * @sizeOf(f32))));
            e.gdn_out_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.nv * e.dim * @sizeOf(f32))));
            e.gdn_km_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.nv * e.dim * @sizeOf(f32))));
            e.gdn_delta_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.nv * e.dim * @sizeOf(f32))));
            e.gdn_gb_dev = @ptrCast(@alignCast(try e.o.allocDevice(2 * e.nv * @sizeOf(f32))));
            e.hc_xn_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.hc * e.d * @sizeOf(f32))));
            e.hc_gates_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.hc * e.d * @sizeOf(f32))));
            e.hc_y_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.d * @sizeOf(f32))));
            const aw = e.kv * e.hd;
            const aq = e.heads * e.hd;
            e.attn_k_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.budget * aw * @sizeOf(f32))));
            e.attn_v_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.budget * aw * @sizeOf(f32))));
            e.attn_q_dev = @ptrCast(@alignCast(try e.o.allocDevice(aq * @sizeOf(f32))));
            e.attn_gate_dev = @ptrCast(@alignCast(try e.o.allocDevice(aq * @sizeOf(f32))));
            e.attn_out_dev = @ptrCast(@alignCast(try e.o.allocDevice(aq * @sizeOf(f32))));
            e.attn_att_dev = @ptrCast(@alignCast(try e.o.allocDevice(e.budget * @sizeOf(f32))));
        }
        return offload;
    }

    pub fn loadWithVram(e: *Engine, parent: A, path: Bytes, io: std.Io, threads: usize, kind: backend.Kind, kt: backend.KvType, want_mtp: bool, max_vram: ?usize, context_size: ?u32, no_stage: bool, batch_k: ?usize) !void {
        return e.loadVramImpl(parent, path, io, threads, kind, kt, want_mtp, max_vram, context_size, no_stage, batch_k, null, null);
    }
    /// 测试/调试用：显式指定 stage 设备列表（覆盖自动探测）。
    /// `host_from` 非 null 时强制该层起的余层归 host stage（测试 host stage）。
    pub fn loadWithStageDevices(e: *Engine, parent: A, path: Bytes, io: std.Io, threads: usize, kind: backend.Kind, kt: backend.KvType, want_mtp: bool, context_size: ?u32, devices: []const c_int, host_from: ?usize) !void {
        return e.loadVramImpl(parent, path, io, threads, kind, kt, want_mtp, null, context_size, false, null, devices, host_from);
    }
    fn loadVramImpl(e: *Engine, parent: A, path: Bytes, io: std.Io, threads: usize, kind: backend.Kind, kt: backend.KvType, want_mtp: bool, max_vram: ?usize, context_size: ?u32, no_stage: bool, batch_k: ?usize, devices_override: ?[]const c_int, host_from_override: ?usize) !void {
        e.no_stage = no_stage;
        e.batch_k = batch_k;
        if (max_vram != null and (kind != .cuda or !backend.cuda_built)) return error.UnsupportedVramLimit;
        e.nextn = null;
        e.stage_dev = &.{};
        e.stage_begin = &.{};
        e.stage_end = &.{};
        e.stage_ctx = &.{};
        e.stage_owned = &.{};
        e.staged_logits_out = null;
        e.host_o = null;
        e.vram_budget = null;
        e.low_vram = false;
        e.cache = null;
        e.ctx_reserve = null;
        e.ctx_reserve_bytes = 0;
        e.cache_slab = null;
        e.cache_slab_bytes = 0;
        e.stage_base = null;
        e.stage_gate_dev = null;
        e.stage_up_dev = null;
        e.stage_down_dev = null;
        e.stage_gate_stride = 0;
        e.stage_up_stride = 0;
        e.stage_down_stride = 0;
        e.stage_slot_bytes = 0;
        e.stage_slots = 0;
        e.pf_stream = null;
        e.pf_buf = null;
        e.pf_region = 0;
        e.pf_gate_off = 0;
        e.pf_up_off = 0;
        e.pf_down_off = 0;
        e.pf_ready = .{ null, null };
        e.pf_used = .{ null, null };
        e.pf_used_valid = .{ false, false };
        e.pf_active = false;
        e.heat_dev = null;
        e.heat_planes = 0;
        e.pinned_expert_ranges = &.{};
        e.expert_arena = null;
        e.decoded_iq3 = null;
        e.dense_packed = false;
        e.prompt_cache = false;
        e.suffix_ngram = 0;
        e.adapt_left = 0;
        e.tick = 0;
        e.stage_pin = null;
        e.stage_pin_events = @splat(null);
        e.pin_cursor = 0;
        e.gdn_qkv_dev = null;
        e.gdn_out_dev = null;
        e.gdn_km_dev = null;
        e.gdn_delta_dev = null;
        e.gdn_gb_dev = null;
        e.hc_xn_dev = null;
        e.hc_gates_dev = null;
        e.hc_y_dev = null;
        e.attn_k_dev = null;
        e.attn_v_dev = null;
        e.attn_q_dev = null;
        e.attn_gate_dev = null;
        e.attn_out_dev = null;
        e.attn_att_dev = null;
        e.arena = .init(parent);
        errdefer e.arena.deinit();
        const a = e.arena.allocator();
        e.io = io;
        e.kt = kt;
        e.ple = null;
        const loaded_source = try model_source.load(a, io, path);
        const loaded_ptr = try a.create(model_source.ModelSource.Loaded);
        loaded_ptr.* = loaded_source;
        e.loaded = loaded_ptr;
        errdefer e.loaded.deinit(io);
        const M: *const Model = loaded_ptr;
        if (!M.isArch("qwen4exp")) return error.UnsupportedArchitecture;
        e.d = try uint(M, "embedding_length");
        e.hc = try uint(M, "hyper_connection.count");
        const rank = try uint(M, "hyper_connection.low_rank");
        e.heads = try uint(M, "attention.head_count");
        e.kv = try uint(M, "attention.head_count_kv");
        e.hd = try uint(M, "attention.key_length");
        e.rd = try uint(M, "rope.dimension_count");
        e.nk = try uint(M, "ssm.group_count");
        e.nv = try uint(M, "ssm.time_step_rank");
        e.dim = try uint(M, "ssm.state_size");
        e.taps = try uint(M, "ssm.conv_kernel");
        e.ih = try uint(M, "attention.indexer.head_count");
        e.idim = try uint(M, "attention.indexer.key_length");
        e.budget = try uint(M, "attention.indexer.top_k");
        e.top = try uint(M, "expert_used_count");
        const ne = try uint(M, "expert_count");
        const ff = try uint(M, "expert_feed_forward_length");
        const sf = try uint(M, "expert_shared_feed_forward_length");
        e.eps = @floatCast(M.infoFloat("attention.layer_norm_rms_epsilon") orelse return error.MissingConfig);
        e.theta = @floatCast(M.infoFloat("rope.freq_base") orelse return error.MissingConfig);
        e.expert_scale = @floatCast(M.infoFloat("expert_weights_scale") orelse 1);
        e.eos = M.stopTokenId() orelse return error.MissingConfig;
        const model_limit = try uint(M, "context_length");
        e.limit = model_limit;
        if (context_size) |size| {
            if (size == 0 or size > model_limit) return error.ContextLengthExceeded;
            e.limit = size;
        }
        const all = try uint(M, "block_count");
        const mtp = M.infoUint("nextn_predict_layers") orelse 0;
        const ratios = try arr(a, M, "attention.compress_ratios");
        const recur = try recurrentLayers(a, M, ratios, all);
        if (mtp >= all or recur.len != all or ratios.len != all or e.hc < 2 or e.top > ne or e.rd % 2 != 0 or e.rd > @min(e.idim, e.hd) or e.heads % e.kv != 0 or e.nv % e.nk != 0 or !backend.kvTypeFits(e.hd * e.kv, kt)) return error.InvalidConfig;
        const vocab: usize = @intCast(M.vocabSize() orelse return error.MissingConfig);
        if (vocab <= e.eos) return error.InvalidConfig;
        const wide = e.hc * e.d;
        const conv = (2 * e.nk + e.nv) * e.dim;
        const weight_bytes = M.weightBytes("per_layer_token_embd.weight");
        const trunk = all - mtp;
        const dims = LayerDims{ .d = e.d, .hc = e.hc, .rank = rank, .ne = ne, .ff = ff, .sf = sf, .conv = conv, .nv = e.nv, .dim = e.dim, .taps = e.taps, .heads = e.heads, .hd = e.hd, .kv = e.kv, .ih = e.ih, .idim = e.idim, .budget = e.budget };
        // 多卡流水线：>=2 张可见 CUDA 卡且可用时，按显存动态划分层区间。
        if (backend.cuda_built) {
            if (try e.planStagedLoad(a, io, M, dims, ratios, recur, trunk, mtp, want_mtp, kt, model_limit, context_size, max_vram, devices_override, host_from_override)) |plan| {
                try e.loadStaged(a, io, threads, M, dims, .{
                    .ratios = ratios,
                    .recur = recur,
                    .mtp = mtp,
                    .want_mtp = want_mtp,
                    .vocab = vocab,
                    .wide = wide,
                    .conv = conv,
                    .ff = ff,
                    .sf = sf,
                    .ne = ne,
                    .rank = rank,
                    .trunk = trunk,
                }, kt, plan);
                return;
            }
        }
        const offload = try e.initMatvec(a, io, threads, kind, wide, conv, ff, sf, vocab, ne, max_vram, weight_bytes);
        var l = Loader{ .a = a, .o = &e.o, .loaded = M };
        // 小显存下从主机读取命中的词嵌入行，把整表省下的显存给热专家。
        // 卸载专家时词嵌入留在主机：每 token 只读一行，省下的显存全部给热专家槽。
        const upload_embed = kind == .cuda and backend.cuda_built and !offload;
        e.embed = try l.matrixWithUpload("token_embd.weight", e.d, vocab, 1, upload_embed);
        if (!e.embed.canReadRow()) return error.UnsupportedEmbedding;
        e.head = try l.matrix(if (try l.find("output.weight") != null) "output.weight" else "token_embd.weight", e.d, vocab, 1);
        e.final = try HC.load(l, "output_hc", e.d, e.hc, rank, true);
        // 专家卸载时 MTP 层在主机侧，但其余解码路径已支持：默认启用，
        // 可用 WUKONG_QWEN4_MTP_OFFLOAD=0 做 A/B 关闭。
        const use_mtp = want_mtp and kind == .cuda and backend.cuda_built and mtp == 1 and
            (!offload or !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_MTP_OFFLOAD") orelse "1", "0"));
        const layers = try a.alloc(Layer, trunk + @intFromBool(use_mtp));
        e.layers = layers[0..trunk];
        for (layers, 0..) |*w, i| {
            w.* = try loadLayer(l, dims, i, ratios[i], recur[i] != 0, offload);
        }
        if (use_mtp) {
            var buf: [40]u8 = undefined;
            l.base = try std.fmt.bufPrint(&buf, "blk.{d}.nextn.", .{trunk});
            if (layers[trunk].mixer != .attn) return error.InvalidConfig;
            e.nextn = .{ .layer = layers[trunk], .proj = try l.matrix("eh_proj.weight", 2 * e.d, e.d, 1), .enorm = try l.vec("enorm.weight", e.d), .hnorm = try l.vec("hnorm.weight", wide), .final = try HC.load(l, "hc_head", e.d, e.hc, rank, true) };
        }
        if (try M.infoUintList(a, "ple.layers")) |ids| {
            if (ids.len != 1 or ids[0] >= e.layers.len) return error.InvalidConfig;
            l.base = "";
            const s = try l.src("per_layer_token_embd.weight");
            const width = try uint(M, "embedding_length_per_layer_input");
            if (s.dims.len != 2 or s.dims[0] != width) return error.InvalidMatrixShape;
            const rows: usize = @intCast(s.dims[1]);
            const table: Matrix = if (s.ttype == .f8_e4m3) .{ .bytes = s.data, .cols = width, .rows = rows, .planes = 1, .kind = .f8_e4m3 } else try matrixFromView(&e.o, s, width, rows, 1, false);
            if (table.kind != .f8_e4m3 and !table.canReadRow()) return error.UnsupportedEmbedding;
            const scale = if (try l.find("per_layer_token_embd.scale") != null) (try l.vec("per_layer_token_embd.scale", 1))[0] else 1;
            const sizes = try arr(a, M, "ple.head_vocab_sizes");
            const offsets = try arr(a, M, "ple.head_offsets");
            const mul = try arr(a, M, "ple.layer_multipliers");
            const per = try uint(M, "ple.heads_per_ngram");
            const taps = try uint(M, "ple.conv_kernel");
            if (mul.len != try uint(M, "ple.ngram_size") or mul.len < 2 or sizes.len != (mul.len - 1) * per or offsets.len != sizes.len or sizes.len * width != e.d) return error.InvalidConfig;
            for (sizes, offsets) |sz, off| if (sz == 0 or off > table.rows or sz > table.rows - off) return error.InvalidConfig;
            var buf: [40]u8 = undefined;
            l.base = try std.fmt.bufPrint(&buf, "blk.{d}.", .{ids[0]});
            e.ple = .{
                .layer = ids[0],
                .scale = scale,
                .mul = mul,
                .sizes = sizes,
                .offsets = offsets,
                .table = table,
                .per = per,
                .eos = @intCast(M.infoUint("ple.eos_token_id") orelse return error.InvalidConfig),
                .taps = taps,
                .key = try l.matrix("ple_key.weight", e.d, wide, 1),
                .value = try l.matrix("ple_value.weight", e.d, e.d, 1),
                .kn = try l.vec("ple_norm_key.weight", wide),
                .qn = try l.vec("ple_norm_query.weight", wide),
                .cn = try l.vec("ple_norm_conv.weight", wide),
                .conv = try l.vec("ple_conv1d.weight", wide * taps),
            };
        }
        if (offload and backend.cuda_built) {
            try e.pinExpertMappings(a);
            if (e.expert_arena == null) _ = try e.copyExpertArena(a);
            e.prompt_cache = std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_PROMPT_CACHE") orelse "0", "1");
            e.decodeHostIq3();
        }
        errdefer if (backend.cuda_built) e.unpinExpertMappings();
        if (want_mtp and e.nextn == null and e.o == .cuda and backend.cuda_built) {
            if (@import("../process_env.zig").get("WUKONG_QWEN4_SUFFIX_DRAFT")) |value| {
                e.suffix_ngram = std.fmt.parseInt(usize, value, 10) catch return error.InvalidSuffixLength;
                if (e.suffix_ngram > CudaGraph.max_suffix_match) return error.InvalidSuffixLength;
            }
        }
        errdefer e.deinitStage();
        try e.initCache(a);
        if (offload and e.cache == null) std.debug.print("[qwen4exp] 热专家槽：0\n", .{});
    }


    // -----------------------------------------------------------------------
    // 多卡流水线：规划与加载
    // -----------------------------------------------------------------------

    /// 单层 KV/状态缓存的配置级字节估算（规划用，不依赖已加载的 Layer）。
    fn stagedLayerCacheBytes(e: *const Engine, is_recur: bool, ratio: usize, cap: usize, kt: backend.KvType) usize {
        if (is_recur) {
            const state = e.nv * e.dim * e.dim;
            const hist = (e.taps - 1) * (2 * e.nk + e.nv) * e.dim;
            return align256(state * 4) + align256(hist * 4);
        }
        const kv_row = backend.kvRowBytes(e.hd * e.kv, kt);
        const nfloats = (cap * kv_row + 3) / 4;
        var total = align256(nfloats * 4) * 2;
        if (cap > e.budget) {
            total += align256(cap * e.idim * 4);
            total += align256((cap / ratio) * e.idim * 4);
        }
        return total;
    }

    /// 图临时区峰值估算（配置级，用于规划显存预留）。
    fn stagedScratchBytes(e: *const Engine, batch: usize, ff: usize, sf: usize) usize {
        const n = @max(batch, 1);
        const mix = n * e.d * e.hc * 4 + n * e.d * 8;
        const splits = @min(@as(usize, 33), @max(@as(usize, 2), 768 / n));
        const qg = n * 2 * e.heads * e.hd * 4;
        const partial = n * e.heads * splits * (e.hd + 2) * 4;
        const attn = 2 * qg + partial + n * e.d * 8 + n * e.idim * 8;
        const moe = n * e.top * (e.d + ff) * 4 + n * e.d * 8 + n * sf * 16;
        const shared = n * sf * 16;
        const peak = @max(@max(mix, attn), @max(moe, shared));
        return peak + align256(32 << 20);
    }

    /// 预填充批宽（多卡 staged 路径）；`--batch-k` 可覆盖默认 512。
    fn stagedBatch(e: *const Engine) usize {
        const want: usize = e.batch_k orelse 512;
        return @max(@as(usize, 1), @min(@min(want, e.limit), CudaGraph.max_batch));
    }

    const StagedPlan = struct {
        devs: []c_int,
        begin: []usize,
        end: []usize,
        /// 末设备是否还放得下 MTP 草稿层（权重 + 草稿缓存 + verify 快照）。
        mtp: bool = false,
    };

    /// 判断是否启用多卡流水线并规划层区间。返回 null 表示走单设备原路径。
    /// 仅在 CUDA、无 --max-vram、可见设备 >= 2 且至少一层能放到设备上时启用。
    fn planStagedLoad(
        e: *Engine,
        a: A,
        io: std.Io,
        M: *const Model,
        dims: LayerDims,
        ratios: []const u64,
        recur: []const u64,
        trunk: usize,
        mtp_count: u64,
        want_mtp: bool,
        kt: backend.KvType,
        model_limit: usize,
        context_size: ?u32,
        max_vram: ?usize,
        devices_override: ?[]const c_int,
        host_from_override: ?usize,
    ) !?StagedPlan {
        if (comptime !backend.cuda_built) return null;
        if (max_vram != null) return null;
        if (e.no_stage) return null;
        // deviceInfo() 会临时切换当前线程设备；返回前恢复为 0（单设备路径假设设备 0）。
        defer _ = backend.selectCudaDevice(0);
        const ndev = backend.cudaDeviceCount();
        if (ndev == 0) return null;
        var dev_list: std.ArrayList(c_int) = .empty;
        defer dev_list.deinit(a);
        if (devices_override) |ov| {
            for (ov) |d| if (d < 0 or d >= @as(c_int, @intCast(ndev))) return error.InvalidConfig;
            try dev_list.appendSlice(a, ov);
        } else {
            // 设备选择统一交给 CUDA_VISIBLE_DEVICES：可见设备号即 0..ndev-1，
            // 不再另设模型专属的设备列表环境变量。
            for (0..ndev) |i| try dev_list.append(a, @intCast(i));
        }
        if (dev_list.items.len < 2) return null;
        // 多卡路径的上下文上限：--ctx-size 或默认 8192。
        var cap: usize = @min(model_limit, @as(usize, 8192));
        if (context_size) |cs| {
            if (cs == 0 or cs > model_limit) return error.ContextLengthExceeded;
            cap = cs;
        }
        if (cap == 0) return error.InvalidConfig;
        const batch = @max(@as(usize, 1), @min(cap, CudaGraph.max_batch));

        // 用临时 CPU 上下文与临时 arena 量出每种层签名（递推/注意力、压缩比）
        // 的权重字节数，随后释放临时副本。
        var sz_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer sz_arena.deinit();
        const sz_a = sz_arena.allocator();
        var dummy = try backend.initCpuMatvec(sz_a, io, 1, 1);
        defer dummy.deinit();
        const lsz = Loader{ .a = sz_a, .o = &dummy, .loaded = M };
        var sigs: [32]u64 = undefined;
        var sig_bytes: [32]usize = undefined;
        var nsig: usize = 0;
        const layer_w_bytes = try a.alloc(usize, trunk);
        for (0..trunk) |i| {
            const ratio: usize = @intCast(ratios[i]);
            const is_recur = recur[i] != 0;
            const sig: u64 = if (is_recur) 0xFFFF_FFFF else @intCast(ratio);
            var found: ?usize = null;
            for (0..nsig) |j| {
                if (sigs[j] == sig) {
                    found = sig_bytes[j];
                    break;
                }
            }
            if (found == null) {
                const w = try loadLayer(lsz, dims, i, ratios[i], is_recur, true);
                found = layerDeviceBytes(&w);
                if (nsig < sigs.len) {
                    sigs[nsig] = sig;
                    sig_bytes[nsig] = found.?;
                    nsig += 1;
                }
            }
            layer_w_bytes[i] = found.?;
        }
        const plan_bytes = try a.alloc(usize, trunk);
        for (0..trunk) |i| {
            const ratio: usize = @intCast(ratios[i]);
            const cache = e.stagedLayerCacheBytes(recur[i] != 0, ratio, cap, kt);
            plan_bytes[i] = layer_w_bytes[i] + cache;
        }
        const reserve = (512 << 20) + stagedScratchBytes(e, batch, dims.ff, dims.sf) + (64 << 20);
        const caps = try a.alloc(usize, dev_list.items.len);
        defer a.free(caps);
        for (dev_list.items, 0..) |d, i| {
            const info = backend.cudaDeviceInfo(d) orelse {
                caps[i] = 0;
                continue;
            };
            caps[i] = if (info.free > reserve) info.free - reserve else 0;
        }
        const plan = try planStages(a, plan_bytes, caps);
        if (plan.span_count == 0) {
            a.free(plan.spans);
            return null;
        }
        var span_count = plan.span_count;
        var host_begin = plan.host_begin;
        var all_on_devices = plan.all_on_devices;
        if (host_from_override) |hf| {
            if (hf == 0 or hf >= trunk) return error.InvalidConfig;
            // 截断到 host_from：其后的层强制归 host stage。
            var keep: usize = 0;
            while (keep < span_count and plan.spans[keep].begin < hf) : (keep += 1) {
                plan.spans[keep].end = @min(plan.spans[keep].end, hf);
            }
            span_count = keep;
            if (span_count == 0) return error.InvalidConfig;
            host_begin = hf;
            all_on_devices = false;
        }
        const has_host = !all_on_devices;
        const n_stages = span_count + @intFromBool(has_host);
        const devs = try a.alloc(c_int, n_stages);
        const begin = try a.alloc(usize, n_stages);
        const end = try a.alloc(usize, n_stages);
        for (0..span_count) |k| {
            devs[k] = dev_list.items[@intCast(plan.spans[k].dev)];
            begin[k] = plan.spans[k].begin;
            end[k] = plan.spans[k].end;
        }
        if (has_host) {
            devs[n_stages - 1] = -1;
            begin[n_stages - 1] = host_begin;
            end[n_stages - 1] = trunk;
        }
        e.limit = cap;
        var mtp_ok = false;
        if (want_mtp and mtp_count == 1 and !has_host and span_count != 0) {
            // 草稿层只放末设备：检查该卡在已规划层之外能否再放下草稿层权重、
            // 草稿缓存、verify 快照（所有递推层的 state/hist 备份）与历史缓冲。
            const last_span = plan.spans[span_count - 1];
            const dev_idx: usize = @intCast(last_span.dev);
            var used: usize = 0;
            for (last_span.begin..last_span.end) |i| used += plan_bytes[i];
            var lsz_nextn = lsz;
            lsz_nextn.nextn = true;
            const wnext = try loadLayer(lsz_nextn, dims, trunk, ratios[trunk], recur[trunk] != 0, true);
            var extra: usize = layerDeviceBytes(&wnext) + 2 * dims.d * dims.d * 2 + 3 * dims.d * dims.hc * 4;
            extra += e.stagedLayerCacheBytes(recur[trunk] != 0, ratios[trunk], cap, kt);
            for (0..trunk) |i| {
                if (recur[i] != 0) {
                    const st = e.nv * dims.dim * dims.dim;
                    const hist = (dims.taps - 1) * (2 * e.nk + dims.nv) * dims.dim;
                    extra += (st + hist) * 4;
                }
            }
            if (used + extra <= caps[dev_idx]) mtp_ok = true;
        }
        return .{ .devs = devs, .begin = begin, .end = end, .mtp = mtp_ok };
    }

    /// 多卡流水线加载：按 stage 把层权重上传到各自的卡；放不下的余层以 host
    /// stage 形式加载（CPU 权重，device=null）。embed 放首卡，head/final 放
    /// 末 stage，PLE 的 key/value 放 PLE 层所在 stage（ngram 表留主机）。
    fn loadStaged(
        e: *Engine,
        a: A,
        io: std.Io,
        threads: usize,
        M: *const Model,
        dims: LayerDims,
        L: struct {
            ratios: []const u64,
            recur: []const u64,
            mtp: u64,
            want_mtp: bool,
            vocab: usize,
            wide: usize,
            conv: usize,
            ff: usize,
            sf: usize,
            ne: usize,
            rank: usize,
            trunk: usize,
        },
        kt: backend.KvType,
        plan: StagedPlan,
    ) !void {
        _ = kt;
        const n_stages = plan.devs.len;
        e.stage_dev = plan.devs;
        e.stage_begin = plan.begin;
        e.stage_end = plan.end;
        e.stage_ctx = try a.alloc(*backend.MatvecContext, n_stages);
        var owned: std.ArrayList(*backend.MatvecContext) = .empty;
        errdefer {
            for (owned.items) |c| c.deinit();
        }
        // stage 0 上下文：e.o（绑定首个设备）
        _ = backend.selectCudaDevice(e.stage_dev[0]);
        _ = try e.initMatvec(a, io, threads, .cuda, L.wide, L.conv, L.ff, L.sf, L.vocab, L.ne, null, 0);
        e.stage_ctx[0] = &e.o;
        const cols_ctx = @max(L.wide, @max(L.conv, @max(L.ff, @max(L.sf, @max(e.nv * e.dim, e.heads * e.hd)))));
        const rows_ctx = @max(L.vocab, @max(L.conv + e.nv * e.dim, @max(L.wide, @max(L.ne, 2 * L.ff))));
        for (1..n_stages) |k| {
            if (e.stage_dev[k] >= 0) {
                _ = backend.selectCudaDevice(e.stage_dev[k]);
                const ctx = try a.create(backend.MatvecContext);
                ctx.* = try backend.MatvecContext.initWithBudget(a, io, .cuda, threads, cols_ctx, rows_ctx, null);
                try owned.append(a, ctx);
                e.stage_ctx[k] = ctx;
            } else {
                // host stage 用 CPU 上下文（独立线程池）；若 host_o 已存在则复用。
                if (e.host_o == null) e.host_o = try backend.initCpuMatvec(a, io, threads, L.wide);
                e.stage_ctx[k] = &e.host_o.?;
            }
        }
        e.stage_owned = try owned.toOwnedSlice(a);
        errdefer {
            for (e.stage_owned) |c| c.deinit();
            e.stage_owned = &.{};
        }

        // 上传各 stage 的层权重
        const trunk = L.trunk;
        const layers = try a.alloc(Layer, trunk);
        e.layers = layers;
        for (0..n_stages) |k| {
            const dev = e.stage_dev[k];
            if (dev >= 0) _ = backend.selectCudaDevice(dev);
            const lk = Loader{ .a = a, .o = e.stage_ctx[k], .loaded = M };
            for (e.stage_begin[k]..e.stage_end[k]) |i| {
                layers[i] = try loadLayer(lk, dims, i, L.ratios[i], L.recur[i] != 0, dev < 0);
            }
        }

        // 设备 0：embed；末 stage：head/final
        _ = backend.selectCudaDevice(e.stage_dev[0]);
        var l0 = Loader{ .a = a, .o = &e.o, .loaded = M };
        e.embed = try l0.matrixWithUpload("token_embd.weight", e.d, L.vocab, 1, true);
        if (!e.embed.canReadRow()) return error.UnsupportedEmbedding;
        const last_k = n_stages - 1;
        if (e.stage_dev[last_k] >= 0) _ = backend.selectCudaDevice(e.stage_dev[last_k]);
        var ll = Loader{ .a = a, .o = e.stage_ctx[last_k], .loaded = M };
        e.head = try ll.matrix(if (try ll.find("output.weight") != null) "output.weight" else "token_embd.weight", e.d, L.vocab, 1);
        e.final = try HC.load(ll, "output_hc", e.d, e.hc, L.rank, true);

        // MTP 草稿层（nextn）放末设备 stage：权重、eh_proj、enorm/hnorm 与 hc_head。
        if (plan.mtp and L.want_mtp and L.mtp == 1 and e.stage_dev[last_k] >= 0) {
            var lm = Loader{ .a = a, .o = e.stage_ctx[last_k], .loaded = M, .nextn = true };
            const ml = try loadLayer(lm, dims, trunk, L.ratios[trunk], L.recur[trunk] != 0, false);
            if (ml.mixer != .attn) return error.InvalidConfig;
            var mbase: [40]u8 = undefined;
            lm.base = try std.fmt.bufPrint(&mbase, "blk.{d}.nextn.", .{trunk});
            e.nextn = .{
                .layer = ml,
                .proj = try lm.matrix("eh_proj.weight", 2 * e.d, e.d, 1),
                .enorm = try lm.vec("enorm.weight", e.d),
                .hnorm = try lm.vec("hnorm.weight", L.wide),
                .final = try HC.load(lm, "hc_head", e.d, e.hc, L.rank, true),
            };
            std.debug.print("[qwen4exp] MTP 草稿层在末 stage dev{d}（{d} 层 + eh_proj）\n", .{ e.stage_dev[last_k], trunk });
        }

        // PLE：表留主机，key/value 与数学向量在 PLE 层所在 stage
        if (try M.infoUintList(a, "ple.layers")) |ids| {
            if (ids.len != 1 or ids[0] >= trunk) return error.InvalidConfig;
            const ple_layer: usize = ids[0];
            const pk_stage = e.stageOfLayer(ple_layer);
            if (e.stage_dev[pk_stage] >= 0) _ = backend.selectCudaDevice(e.stage_dev[pk_stage]);
            var lp = Loader{ .a = a, .o = e.stage_ctx[pk_stage], .loaded = M };
            lp.base = "";
            const s = try lp.src("per_layer_token_embd.weight");
            const width = try uint(M, "embedding_length_per_layer_input");
            if (s.dims.len != 2 or s.dims[0] != width) return error.InvalidMatrixShape;
            const rows: usize = @intCast(s.dims[1]);
            const table: Matrix = if (s.ttype == .f8_e4m3) .{ .bytes = s.data, .cols = width, .rows = rows, .planes = 1, .kind = .f8_e4m3 } else try matrixFromView(&e.o, s, width, rows, 1, false);
            if (table.kind != .f8_e4m3 and !table.canReadRow()) return error.UnsupportedEmbedding;
            const scale = if (try lp.find("per_layer_token_embd.scale") != null) (try lp.vec("per_layer_token_embd.scale", 1))[0] else 1;
            const sizes = try arr(a, M, "ple.head_vocab_sizes");
            const offsets = try arr(a, M, "ple.head_offsets");
            const mul = try arr(a, M, "ple.layer_multipliers");
            const per = try uint(M, "ple.heads_per_ngram");
            const taps = try uint(M, "ple.conv_kernel");
            if (mul.len != try uint(M, "ple.ngram_size") or mul.len < 2 or sizes.len != (mul.len - 1) * per or offsets.len != sizes.len or sizes.len * width != e.d) return error.InvalidConfig;
            for (sizes, offsets) |sz, off| if (sz == 0 or off > table.rows or sz > table.rows - off) return error.InvalidConfig;
            var buf: [40]u8 = undefined;
            lp.base = try std.fmt.bufPrint(&buf, "blk.{d}.", .{ple_layer});
            e.ple = .{
                .layer = ple_layer,
                .scale = scale,
                .mul = mul,
                .sizes = sizes,
                .offsets = offsets,
                .table = table,
                .per = per,
                .eos = @intCast(M.infoUint("ple.eos_token_id") orelse return error.InvalidConfig),
                .taps = taps,
                .key = try lp.matrix("ple_key.weight", e.d, L.wide, 1),
                .value = try lp.matrix("ple_value.weight", e.d, e.d, 1),
                .kn = try lp.vec("ple_norm_key.weight", L.wide),
                .qn = try lp.vec("ple_norm_query.weight", L.wide),
                .cn = try lp.vec("ple_norm_conv.weight", L.wide),
                .conv = try lp.vec("ple_conv1d.weight", L.wide * taps),
            };
        }
        std.debug.print("[qwen4exp] 多卡流水线 {d} stage（ctx={d}）：", .{ n_stages, e.limit });
        for (0..n_stages) |k| {
            std.debug.print(" dev{d}:[{d},{d})", .{ e.stage_dev[k], e.stage_begin[k], e.stage_end[k] });
        }
        std.debug.print("\n", .{});
    }

    fn hostTotalPhysicalMemory() usize {
        if (comptime @import("builtin").os.tag == .windows) {
            const Status = extern struct {
                length: u32,
                memory_load: u32,
                total_phys: u64,
                avail_phys: u64,
                total_page_file: u64,
                avail_page_file: u64,
                total_virtual: u64,
                avail_virtual: u64,
                avail_extended_virtual: u64,
            };
            const Extern = struct {
                extern "kernel32" fn GlobalMemoryStatusEx(status: *Status) callconv(.winapi) c_int;
            };
            var status: Status = undefined;
            @memset(std.mem.asBytes(&status), 0);
            status.length = @sizeOf(Status);
            if (Extern.GlobalMemoryStatusEx(&status) != 0) return @intCast(status.total_phys);
        }
        return 0;
    }

    fn pinExpertMappings(e: *Engine, a: A) !void {
        const env_budget = @import("../process_env.zig").get("WUKONG_QWEN4_PIN_EXPERTS_MIB");
        var budget: usize = 0;
        if (env_budget) |value| {
            budget = std.math.mul(usize, std.fmt.parseInt(usize, value, 10) catch return error.InvalidExpertPinBudget, 1 << 20) catch
                return error.InvalidExpertPinBudget;
        } else {
            // 把路由专家权重注册为锁页内存：换槽/波次上传可直接异步 DMA，
            // CPU 冷专家读取也免去可分页映射的页故障。小内存机器按物理内存
            // 四分之一封顶；32 GiB 机器上整模型专家约 13.6 GiB，留够系统与
            // 会话锁页缓冲后可以全部锁页（实测 14 GiB 注册可行），这样层优先
            // 分组预填充的逐层预取流能对全部 40 层走锁页直传。
            var total: usize = 0;
            for (0..e.cacheLayerCount()) |li| {
                const w = e.cacheLayerAt(li);
                total += w.experts.a.bytes.len;
                if (w.experts.b) |up| total += up.bytes.len;
                total += w.down.bytes.len;
            }
            var cap = std.math.add(usize, total, 64 << 20) catch return;
            if (e.low_vram) {
                const phys = hostTotalPhysicalMemory();
                // 32 GiB 以上允许到物理内存 45%（本机 14.4 GiB，刚好覆盖全部
                // 专家）；更小的机器仍保留 1/4 上限，避免驱动为锁页额外分配的
                // 主机内部缓冲区耗尽内存。
                if (phys != 0) {
                    const cap_limit = if (phys >= (30 << 30))
                        (phys * 45) / 100
                    else
                        (phys / 4) -| (512 << 20);
                    cap = @min(cap, cap_limit);
                }
            }
            budget = cap;
        }
        if (budget == 0) return;
        if (@import("builtin").os.tag == .linux and
            std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_PIN_ARENA") orelse "0", "1"))
        {
            if (try e.pinExpertArena(a, budget)) return;
        }
        const page = std.heap.pageSize();
        const ranges = try a.alloc(ExpertHostRange, e.cacheLayerCount() * 3);
        var count: usize = 0;
        // GGUF 的专家张量按"所有层的 gate/up"再"所有层的 down"排布，若按
        // 地址顺序截取预算，会只锁住 gate/up 而没有一层完整，导致
        // expertLayerPinned 恒假。这里按层选择，整层三张量都在预算内才收录，
        // 让换槽/波次上传可以走真正的锁页直传。
        var used: usize = 0;
        for (0..e.cacheLayerCount()) |li| {
            const w = e.cacheLayerAt(li);
            const up = w.experts.b orelse continue;
            var layer_ranges: [3]ExpertHostRange = undefined;
            var layer_count: usize = 0;
            var layer_bytes: usize = 0;
            var ok = true;
            for ([_]Matrix{ w.experts.a, up, w.down }) |m| {
                const start = @intFromPtr(m.bytes.ptr);
                const end = start + m.bytes.len;
                var found = false;
                for (e.loaded.fileMappings()) |mapping| {
                    const map_start = @intFromPtr(mapping.memory.ptr);
                    if (start < map_start or end > map_start + mapping.memory.len) continue;
                    const rs = std.mem.alignBackward(usize, start, page);
                    const re = std.mem.alignForward(usize, end, page);
                    layer_ranges[layer_count] = .{ .start = rs, .end = re };
                    layer_count += 1;
                    layer_bytes += re - rs;
                    found = true;
                    break;
                }
                if (!found) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            if (used + layer_bytes + 4 * page > budget) break;
            for (layer_ranges[0..layer_count]) |r| {
                ranges[count] = r;
                count += 1;
            }
            used += layer_bytes;
        }
        // 相邻张量可能共用末尾页，合并页区间以免重复注册同一页。
        std.mem.sort(ExpertHostRange, ranges[0..count], {}, ExpertHostRange.lessThan);
        var merged: usize = 0;
        for (ranges[0..count]) |range| {
            if (merged != 0 and range.start < ranges[merged - 1].end) {
                ranges[merged - 1].end = @max(ranges[merged - 1].end, range.end);
            } else {
                ranges[merged] = range;
                merged += 1;
            }
        }
        const portable = 0x01;
        const read_only = 0x08;
        const started = std.Io.Clock.Timestamp.now(e.io, .awake);
        var pinned: usize = 0;
        var bytes: usize = 0;
        var last_error: c_int = 0;
        for (ranges[0..merged]) |range| {
            const size = @min(range.end - range.start, budget - bytes);
            if (size == 0) break;
            const rc = cudaHostRegister(@ptrFromInt(range.start), size, portable | read_only);
            if (rc != 0) {
                last_error = rc;
                _ = cudaGetLastError();
                break;
            }
            ranges[pinned] = .{ .start = range.start, .end = range.start + size };
            pinned += 1;
            bytes += size;
        }
        e.pinned_expert_ranges = ranges[0..pinned];
        const elapsed = started.durationTo(std.Io.Clock.Timestamp.now(e.io, .awake)).raw.nanoseconds;
        std.debug.print("[qwen4exp] CUDA 注册专家权重 {d} MiB，{d}/{d} 段，耗时 {d:.2} s，状态 {d}\n", .{
            bytes >> 20, pinned, merged, @as(f64, @floatFromInt(elapsed)) / 1e9, last_error,
        });
    }

    fn pinExpertArena(e: *Engine, a: A, budget: usize) !bool {
        const Copy = struct {
            matrix: *Matrix,
            offset: usize,
        };
        const CopyWork = struct {
            bytes: []u8,
            copies: []const Copy,
            fn run(raw: *anyopaque, index: usize) void {
                const work: *@This() = @ptrCast(@alignCast(raw));
                const copy = work.copies[index];
                const source = copy.matrix.bytes;
                @memcpy(work.bytes[copy.offset..][0..source.len], source);
            }
        };
        const started = std.Io.Clock.Timestamp.now(e.io, .awake);
        const copies = try a.alloc(Copy, e.layers.len * 3);
        defer a.free(copies);
        var used: usize = 0;
        var count: usize = 0;
        for (e.layers) |*w| {
            const up = if (w.experts.b) |*m| m else return false;
            for ([_]*Matrix{ &w.experts.a, up, &w.down }) |m| {
                copies[count] = .{ .matrix = m, .offset = used };
                count += 1;
                used = std.mem.alignForward(usize, used + m.bytes.len, 64);
            }
        }
        const huge_page = 2 << 20;
        const bytes = std.mem.alignForward(usize, used, huge_page);
        if (bytes == 0 or bytes > budget) return false;
        const registered = try a.alloc(ExpertHostRange, 1);
        const allocator = std.heap.page_allocator;
        const data = allocator.alignedAlloc(u8, .fromByteUnits(huge_page), bytes) catch return false;
        var keep = false;
        defer if (!keep) allocator.free(data);
        // 先申请透明大页，再并行填充；保留原有张量布局和量化字节。
        const madv_hugepage = 14;
        if (madvise(data.ptr, bytes, madv_hugepage) != 0) return false;
        var work: CopyWork = .{ .bytes = data, .copies = copies[0..count] };
        e.host_o.?.parallelMapWithMinChunk(&work, CopyWork.run, count, 1);
        const rc = cudaHostRegister(data.ptr, bytes, 1);
        if (rc != 0) {
            _ = cudaGetLastError();
            std.debug.print("[qwen4exp] 主机专家区注册失败，状态 {d}，改用 GGUF 映射\n", .{rc});
            return false;
        }
        for (copies[0..count]) |copy| copy.matrix.bytes = data[copy.offset..][0..copy.matrix.bytes.len];
        e.expert_arena = data;
        keep = true;
        const start = @intFromPtr(data.ptr);
        registered[0] = .{ .start = start, .end = start + bytes };
        e.pinned_expert_ranges = registered;
        const elapsed = started.durationTo(std.Io.Clock.Timestamp.now(e.io, .awake)).raw.nanoseconds;
        std.debug.print("[qwen4exp] CUDA 注册连续主机专家区 {d} MiB，复制及注册耗时 {d:.2} s\n",
            .{ bytes >> 20, @as(f64, @floatFromInt(elapsed)) / 1e9 });
        return true;
    }

    /// 把路由专家权重整体复制到匿名主机内存。低显存机器上专家直接从
    /// GGUF 文件映射读取，Windows 的 standby 文件缓存装不下 13 GiB 专家时
    /// 会反复从磁盘换入；匿名内存不会被文件缓存回收。需要 WUKONG_QWEN4_EXPERT_ARENA=1。
    fn copyExpertArena(e: *Engine, a: A) !bool {
        if (@import("builtin").is_test) return false;
        const env = @import("../process_env.zig").get("WUKONG_QWEN4_EXPERT_ARENA") orelse "0";
        if (!std.mem.eql(u8, env, "1")) return false;
        const Copy = struct {
            matrix: *Matrix,
            offset: usize,
        };
        const CopyWork = struct {
            bytes: []align(2 << 20) u8,
            copies: []const Copy,
            fn run(raw: *anyopaque, index: usize) void {
                const work: *@This() = @ptrCast(@alignCast(raw));
                const copy = work.copies[index];
                @memcpy(work.bytes[copy.offset..][0..copy.matrix.bytes.len], copy.matrix.bytes);
            }
        };
        const started = std.Io.Clock.Timestamp.now(e.io, .awake);
        const copies = try a.alloc(Copy, e.layers.len * 3);
        defer a.free(copies);
        var used: usize = 0;
        var count: usize = 0;
        for (e.layers) |*w| {
            const up = if (w.experts.b) |*m| m else return false;
            for ([_]*Matrix{ &w.experts.a, up, &w.down }) |m| {
                copies[count] = .{ .matrix = m, .offset = used };
                count += 1;
                used = std.mem.alignForward(usize, used + m.bytes.len, 64);
            }
        }
        const huge_page = 2 << 20;
        const bytes = std.mem.alignForward(usize, used, huge_page);
        if (bytes == 0) return false;
        const allocator = std.heap.page_allocator;
        const data = allocator.alignedAlloc(u8, .fromByteUnits(huge_page), bytes) catch |err| {
            std.debug.print("[qwen4exp] 主机专家区分配失败 {d} MiB: {s}，保留 GGUF 映射\n", .{ bytes >> 20, @errorName(err) });
            return false;
        };
        var keep = false;
        defer if (!keep) allocator.free(data);
        var work: CopyWork = .{ .bytes = data, .copies = copies[0..count] };
        if (e.host_o) |*h| h.parallelMapWithMinChunk(&work, CopyWork.run, count, 1) else for (0..count) |i| CopyWork.run(&work, i);
        for (copies[0..count]) |copy| copy.matrix.bytes = data[copy.offset..][0..copy.matrix.bytes.len];
        e.expert_arena = data;
        keep = true;
        const elapsed = started.durationTo(std.Io.Clock.Timestamp.now(e.io, .awake)).raw.nanoseconds;
        std.debug.print("[qwen4exp] 主机专家区 {d} MiB，复制耗时 {d:.2} s\n",
            .{ bytes >> 20, @as(f64, @floatFromInt(elapsed)) / 1e9 });
        return true;
    }

    fn unpinExpertMappings(e: *Engine) void {
        for (e.pinned_expert_ranges) |range| _ = cudaHostUnregister(@ptrFromInt(range.start));
        e.pinned_expert_ranges = &.{};
        if (e.expert_arena) |arena| std.heap.page_allocator.free(arena);
        e.expert_arena = null;
        if (e.decoded_iq3) |buf| std.heap.page_allocator.free(buf);
        e.decoded_iq3 = null;
    }

    /// 启动时把主机侧 IQ3_S 专家权重预解码为 4-bit LUT 格式（约 1.43 倍
    /// 原始体积）。只影响 CPU 冷专家路径，GPU 热/波次槽仍使用原始量化字节。
    fn decodeHostIq3(e: *Engine) void {
        const env = @import("../process_env.zig");
        // 默认关闭：3.3 GiB 主机缓冲会挤占页缓存，启动多约 6 s 且拖慢预填充；
        // 需要 CPU 冷专家加速时可显式设 1（仅 IQ3_S down）或 2（再加 IQ3_S gate/up）。
        const level: usize = if (env.get("WUKONG_QWEN4_DECODE_IQ3")) |v|
            std.fmt.parseInt(usize, v, 10) catch 0
        else
            0;
        if (level == 0 or e.layers.len == 0) return;
        const DecTask = struct {
            src: []const u8,
            dst: []u8,
            kind: u8,
            blocks: usize,
        };
        const DecRun = struct {
            tasks: []DecTask,
            fn run(raw: *anyopaque, idx: usize) void {
                const self: *@This() = @ptrCast(@alignCast(raw));
                const t = self.tasks[idx];
                backend.decodeHostIq3(t.kind, t.src, t.dst, t.blocks);
            }
        };
        var total: usize = 0;
        for (e.layers) |w| {
            if (w.experts.a.device != null) continue;
            if (level >= 1 and w.down.device == null and w.down.kind == .iq3_s) {
                const blocks = w.down.planes * w.down.rows * (w.down.cols / 256);
                total += blocks * backend.iq3_dec_block_bytes;
            }
            if (level >= 2 and w.experts.a.kind == .iq3_s and w.experts.b != null and
                w.experts.b.?.kind == .iq3_s and w.experts.b.?.device == null)
            {
                const ba = w.experts.a.planes * w.experts.a.rows * (w.experts.a.cols / 256);
                const bu = w.experts.b.?.planes * w.experts.b.?.rows * (w.experts.b.?.cols / 256);
                total += (ba + bu) * backend.iq3_dec_block_bytes;
            }
        }
        if (total == 0) return;
        const started = std.Io.Clock.Timestamp.now(e.io, .awake);
        const buf = std.heap.page_allocator.alloc(u8, total) catch {
            std.debug.print("[qwen4exp] IQ3 预解码缓冲 {d} MiB 分配失败，跳过\n", .{total >> 20});
            return;
        };
        e.decoded_iq3 = buf;
        var tasks: [64]DecTask = undefined;
        var ntasks: usize = 0;
        var off: usize = 0;
        for (e.layers) |*w| {
            if (w.experts.a.device != null) continue;
            if (level >= 1 and w.down.device == null and w.down.kind == .iq3_s) {
                const blocks = w.down.planes * w.down.rows * (w.down.cols / 256);
                const n = blocks * backend.iq3_dec_block_bytes;
                const dst = buf[off..][0..n];
                off += n;
                w.dec_down = dst;
                tasks[ntasks] = .{ .src = w.down.bytes, .dst = dst, .kind = iq3DecKind(w.down.kind), .blocks = blocks };
                ntasks += 1;
            }
            if (level >= 2 and w.experts.a.kind == .iq3_s and w.experts.b != null and
                w.experts.b.?.kind == .iq3_s and w.experts.b.?.device == null)
            {
                inline for (.{ 0, 1 }) |which| {
                    const m = if (which == 0) w.experts.a else w.experts.b.?;
                    const blocks = m.planes * m.rows * (m.cols / 256);
                    const n = blocks * backend.iq3_dec_block_bytes;
                    const dst = buf[off..][0..n];
                    off += n;
                    if (which == 0) w.dec_a = dst else w.dec_up = dst;
                    tasks[ntasks] = .{ .src = m.bytes, .dst = dst, .kind = iq3DecKind(m.kind), .blocks = blocks };
                    ntasks += 1;
                }
            }
        }
        std.debug.assert(off == total and ntasks <= tasks.len);
        var run = DecRun{ .tasks = tasks[0..ntasks] };
        if (e.host_o) |*ho|
            ho.parallelMapWithMinChunk(&run, DecRun.run, ntasks, 1)
        else
            for (0..ntasks) |i| DecRun.run(&run, i);
        const elapsed = started.durationTo(std.Io.Clock.Timestamp.now(e.io, .awake)).raw.nanoseconds;
        std.debug.print("[qwen4exp] IQ3 预解码 {d} 个矩阵，{d} MiB，耗时 {d:.2} s\n", .{ ntasks, total >> 20, @as(f64, @floatFromInt(elapsed)) / 1e9 });
    }

    fn expertMatrixPinned(e: *const Engine, m: Matrix) bool {
        const addr = @intFromPtr(m.bytes.ptr);
        for (e.pinned_expert_ranges) |range| {
            if (addr < range.start) return false;
            if (addr + m.bytes.len <= range.end) return true;
        }
        return false;
    }

    fn expertLayerPinned(e: *const Engine, w: Layer) bool {
        const up = w.experts.b orelse return false;
        return e.expertMatrixPinned(w.experts.a) and e.expertMatrixPinned(up) and e.expertMatrixPinned(w.down);
    }

    fn availableVram(e: *const Engine) usize {
        return backend.availableDeviceBytes(e.vram_budget);
    }
    /// 是否启用多卡流水线（stage_dev 为空 = 单设备原路径）。
    pub fn isStaged(e: *const Engine) bool {
        return e.stage_dev.len != 0;
    }
    fn stageCtx(e: *Engine, k: usize) *backend.MatvecContext {
        return e.stage_ctx[k];
    }
    fn stageOfLayer(e: *const Engine, li: usize) usize {
        for (e.stage_begin, 0..) |b, k| {
            if (li >= b and li < e.stage_end[k]) return k;
        }
        return e.stage_end.len - 1;
    }

    fn expertsOffloaded(e: *const Engine) bool {
        return e.o == .cuda and e.layers[0].experts.a.device == null;
    }
    /// 专家缓存覆盖主干 40 层与 NextN 层；MTP 层也要有独立槽元数据，
    /// 否则它的解码路径会误用第 0 层的槽映射。
    fn cacheLayerCount(e: *const Engine) usize {
        return e.layers.len + @intFromBool(e.nextn != null);
    }
    fn cacheLayerAt(e: *const Engine, index: usize) Layer {
        if (index < e.layers.len) return e.layers[index];
        return e.nextn.?.layer;
    }
    fn freeStageSlots(e: *Engine) void {
        if (comptime !backend.cuda_built) return;
        if (e.stage_base) |base| {
            e.o.freeDevice(base);
            e.stage_base = null;
        }
        e.stage_gate_dev = null;
        e.stage_up_dev = null;
        e.stage_down_dev = null;
        e.stage_gate_stride = 0;
        e.stage_up_stride = 0;
        e.stage_down_stride = 0;
        e.stage_slot_bytes = 0;
        e.stage_slots = 0;
        for (&e.stage_pin_events) |*ev| if (ev.*) |x| {
            _ = cudaEventDestroy(x);
            ev.* = null;
        };
        if (e.stage_pin) |pin| {
            _ = cudaFreeHost(pin.ptr);
            e.stage_pin = null;
        }
    }

    /// 预填充波次使用的专家上传槽。整层复用同一份缓冲，所以显存开销只有
    /// 一层的槽数；与热专家缓存分开，避免把热槽预算挪走。UD 量化逐层类型
    /// 不同，槽跨距按全部层的最大平面取，层内视图再按自己的类型解释。
    fn initStage(e: *Engine, reserve: usize) !void {
        if (e.layers.len == 0) return;
        // low_vram 批次现在按 2048 路由，128 个波次槽可把更多冷专家交给 GPU，
        // 避免 CPU 并行路径成为长提示预填充瓶颈。
        const default_slots: usize = 128;
        const requested = if (@import("../process_env.zig").get("WUKONG_QWEN4_STAGE_SLOTS")) |v|
            std.fmt.parseInt(usize, v, 10) catch default_slots
        else
            default_slots;
        if (requested == 0) return;
        var gate_stride: usize = 0;
        var up_stride: usize = 0;
        var down_stride: usize = 0;
        // 含 NextN 层的 Q4_K 专家平面：MTP 预填充追赶也会走同一批波次槽。
        for (0..e.cacheLayerCount()) |li| {
            const lw = e.cacheLayerAt(li);
            const up = lw.experts.b orelse return;
            if (lw.experts.a.cols != e.layers[0].experts.a.cols or lw.experts.a.rows != e.layers[0].experts.a.rows) return;
            gate_stride = @max(gate_stride, planeBytes(lw.experts.a));
            up_stride = @max(up_stride, planeBytes(up));
            down_stride = @max(down_stride, planeBytes(lw.down));
        }
        const slot_bytes = gate_stride + up_stride + down_stride;
        if (slot_bytes == 0) return;
        const slots = @min(requested, e.layers[0].experts.a.planes, (e.availableVram() -| reserve) / slot_bytes);
        if (slots == 0) return;
        var pin_ptr: ?*anyopaque = null;
        if (cudaHostAlloc(&pin_ptr, slot_bytes * 8, 0) != 0 or pin_ptr == null) return;
        var events = [8]?*anyopaque{ null, null, null, null, null, null, null, null };
        var ready = false;
        defer if (!ready) {
            for (events) |ev| if (ev != null) {
                _ = cudaEventDestroy(ev);
            };
            _ = cudaFreeHost(pin_ptr);
        };
        for (&events) |*ev| if (cudaEventCreateWithFlags(ev, 2) != 0) return;
        const need = slots * slot_bytes;
        const base = e.o.allocDevice(need) catch |err| switch (err) {
            error.VramLimitExceeded, error.CudaOutOfMemory => return,
            else => return err,
        };
        ready = true;
        e.stage_base = @ptrCast(base);
        e.stage_gate_dev = @ptrCast(base);
        e.stage_up_dev = @ptrCast(base + gate_stride);
        e.stage_down_dev = @ptrCast(base + gate_stride + up_stride);
        e.stage_gate_stride = gate_stride;
        e.stage_up_stride = up_stride;
        e.stage_down_stride = down_stride;
        e.stage_slot_bytes = slot_bytes;
        e.stage_slots = slots;
        e.stage_pin = @as([*]u8, @ptrCast(pin_ptr.?))[0 .. slot_bytes * 8];
        e.stage_pin_events = events;
        std.debug.print("[qwen4exp] 预填充专家波次槽 {d} 个，约 {d} MiB，槽跨距 {d}\n", .{ slots, need >> 20, slot_bytes });
    }

    fn deinitStage(e: *Engine) void {
        if (comptime !backend.cuda_built) return;
        for (e.stage_pin_events) |ev| if (ev != null) {
            _ = cudaEventDestroy(ev);
        };
        if (e.stage_pin) |pin| _ = cudaFreeHost(pin.ptr);
    }

    fn cacheSlabBytes(e: *Engine, slots: usize) usize {
        var total: usize = 0;
        for (0..e.cacheLayerCount()) |li| {
            const w = e.cacheLayerAt(li);
            total += std.mem.alignForward(usize, planeBytes(w.experts.a) * slots, 256);
            if (w.experts.b) |b| total += std.mem.alignForward(usize, planeBytes(b) * slots, 256);
            total += std.mem.alignForward(usize, planeBytes(w.down) * slots, 256);
        }
        return total;
    }

    fn bindCacheSlab(e: *Engine, cache: *ExpertCache, slots: usize, resident: usize, base: [*]u8) void {
        var off: usize = 0;
        for (cache.layers, 0..) |*c, li| {
            const w = e.cacheLayerAt(li);
            const gp = planeBytes(w.experts.a);
            c.gate = cacheView(w.experts.a, base + off, slots);
            off += std.mem.alignForward(usize, gp * slots, 256);
            if (w.experts.b) |b| {
                const up = planeBytes(b);
                if (c.up) |*view| {
                    view.* = cacheView(b, base + off, slots);
                }
                off += std.mem.alignForward(usize, up * slots, 256);
            }
            const dp = planeBytes(w.down);
            c.down = cacheView(w.down, base + off, slots);
            off += std.mem.alignForward(usize, dp * slots, 256);
            c.resident_capacity = resident;
        }
    }
    fn align256(n: usize) usize {
        return std.mem.alignForward(usize, @max(n, 1), 256);
    }
    fn maxPrefillBatchFor(e: *const Engine, cap: usize) usize {
        if (e.expertsOffloaded()) {
            if (e.low_vram) return 528;
            return @max(@as(usize, 512), @min(cap, 8192));
        }
        return @max(@as(usize, 1024), @min(cap, 4096));
    }
    fn attentionCacheBytes(e: *const Engine, w: Layer, cap: usize, batch: usize) usize {
        const kv_row = backend.kvRowBytes(e.hd * e.kv, e.kt);
        const nfloats = (cap * kv_row + 3) / 4;
        var total = align256(nfloats * 4) * 2;
        if (cap > e.budget) {
            const at = w.mixer.attn;
            // 索引器原始键只在当前批宽内完成池化，按 max(batch, ratio) 行环形缓存即可，
            // 不必为整个上下文保留 cap 行。
            const raw_rows = @min(cap, @max(batch, at.ratio));
            total += align256(raw_rows * e.idim * 4);
            total += align256((cap / at.ratio) * e.idim * 4);
        }
        return total;
    }
    fn linearCacheBytes(e: *const Engine, verify: bool) usize {
        const state = e.nv * e.dim * e.dim;
        const hist = (e.taps - 1) * (2 * e.nk + e.nv) * e.dim;
        var total = align256(state * 4) + align256(hist * 4);
        if (verify) total += align256(state * 4) + align256(hist * 4);
        return total;
    }
    fn scratchBytesFor(e: *const Engine, batch: usize) usize {
        const n = @max(batch, 1);
        const mix = n * e.d * e.hc * 4 + n * e.d * 8;
        const splits = @min(@as(usize, 33), @max(@as(usize, 2), 768 / n));
        const qg = n * 2 * e.heads * e.hd * 4;
        const partial = n * e.heads * splits * (e.hd + 2) * 4;
        const attn = 2 * qg + partial + n * e.d * 8 + n * e.idim * 8;
        var moe: usize = 0;
        var shared: usize = 0;
        for (e.layers) |w| {
            const hidden = w.experts.a.rows;
            const cand = n * e.top * (e.d + hidden) * 4 + n * e.d * 8 + n * w.sg.rows * 16;
            moe = @max(moe, cand);
            shared = @max(shared, n * w.sg.rows * 16);
        }
        const peak = @max(@max(mix, attn), @max(moe, shared));
        return peak + align256(32 << 20);
    }
    fn sessionVramBytes(e: *const Engine, cap: usize, batch: usize, verify: bool) usize {
        var total: usize = 0;
        for (e.layers) |w| {
            total += switch (w.mixer) {
                .attn => attentionCacheBytes(e, w, cap, batch),
                .linear => linearCacheBytes(e, verify),
            };
        }
        if (e.nextn) |m| total += attentionCacheBytes(e, m.layer, cap, batch);
        const capacity = @max(batch, if (verify) @as(usize, 8) else 2);
        const wide = e.d * e.hc;
        if (e.nextn != null) total += align256((capacity + 1) * wide * 4);
        total += align256(capacity * e.d * 4) * 2;
        if (e.expertsOffloaded()) total += align256(capacity * e.top * 4);
        total += align256(capacity * e.d * 4);
        if (e.ple) |p| {
            const ph = (p.taps - 1) * p.mul.len * e.d * e.hc;
            total += align256(ph * 4);
            if (verify) total += align256(ph * 4);
        }
        total += scratchBytesFor(e, batch);
        return total + align256(128 << 20);
    }
    /// 加载完成后按最大上下文计算并实际占住会话显存；显存放不下时下调 e.limit。
    fn reserveContextMemory(e: *Engine) !void {
        if (comptime !backend.cuda_built) return;
        if (e.o != .cuda) return;
        if (e.isStaged()) return; // 多卡路径按 stage 各自分配，不做整机会话预留
        const verify = e.nextn != null or e.suffix_ngram != 0;
        // 卸载路径给热专家缓存与图临时区留 900 MiB：MTP 开启后线性层要保存
        // verify 快照、NextN 层要额外分配 KV，1200 MiB 会把 32K 上限压到 30K
        // 以下，1000 MiB 又让 64K q8 KV 只剩几十 token 余量；解码前还会按
        // 真实空闲显存动态扩容热专家槽。
        const margin: usize = if (e.expertsOffloaded()) (900 << 20) else (768 << 20);
        const free0 = e.availableVram();
        if (free0 <= margin) return error.CudaOutOfMemory;
        const usable = free0 - margin;
        var limit = e.limit;
        if (sessionVramBytes(e, limit, maxPrefillBatchFor(e, limit), verify) > usable) {
            var lo: usize = 1;
            var hi: usize = limit;
            while (lo < hi) {
                const mid = (lo + hi + 1) / 2;
                if (sessionVramBytes(e, mid, maxPrefillBatchFor(e, mid), verify) <= usable) lo = mid else hi = mid - 1;
            }
            if (lo < 2) return error.CudaOutOfMemory;
            std.debug.print("[qwen4exp] 按最大上下文预留会话显存：上下文上限 {d} -> {d}（可用 {d} MiB）\n", .{ e.limit, lo, usable >> 20 });
            e.limit = lo;
            limit = lo;
        }
        var reserve = sessionVramBytes(e, limit, maxPrefillBatchFor(e, limit), verify);
        var tries: usize = 0;
        while (tries < 10) : (tries += 1) {
            if (e.o.allocDevice(reserve)) |ptr| {
                e.ctx_reserve = ptr;
                e.ctx_reserve_bytes = reserve;
                std.debug.print("[qwen4exp] 上下文预留 {d} MiB（上限 {d} tokens，预填充批宽 {d}）\n", .{ reserve >> 20, limit, maxPrefillBatchFor(e, limit) });
                return;
            } else |_| {
                if (limit <= 1024) break;
                limit = (limit * 3) / 4;
                e.limit = limit;
                reserve = sessionVramBytes(e, limit, maxPrefillBatchFor(e, limit), verify);
            }
        }
        return error.CudaOutOfMemory;
    }
    fn releaseContextReserve(e: *Engine) void {
        if (comptime !backend.cuda_built) return;
        if (e.o != .cuda) return;
        if (e.ctx_reserve) |ptr| {
            e.o.freeDevice(ptr);
            e.ctx_reserve = null;
        }
    }
    fn restoreContextReserve(e: *Engine) void {
        if (comptime !backend.cuda_built) return;
        if (e.o != .cuda or e.ctx_reserve != null or e.ctx_reserve_bytes == 0) return;
        if (e.o.allocDevice(e.ctx_reserve_bytes)) |ptr| {
            e.ctx_reserve = ptr;
        } else |_| {
            std.debug.print("[qwen4exp] 警告：上下文预留 {d} MiB 未能重新占回（可能被其它进程占用）\n", .{e.ctx_reserve_bytes >> 20});
        }
    }

    fn initCache(e: *Engine, a: A) !void {
        if (comptime !backend.cuda_built) return;
        if (!e.expertsOffloaded()) {
            try e.reserveContextMemory();
            return;
        }
        const reserve_mib: usize = if (@import("../process_env.zig").get("WUKONG_QWEN4_EXPERT_RESERVE_MIB")) |value|
            std.fmt.parseInt(usize, value, 10) catch return error.InvalidExpertCacheReserve
        else if (e.low_vram)
            // 原地 q8 重排后运行时只需预留图 scratch 与 KV；256 MiB 实测
            // 足够 527 token 提示（scratch 峰值约 160 MiB），省下的预算全部
            // 给热专家槽（每层 40 个），解码热命中与吞吐都更好。
            256
        else
            1024;
        const reserve = std.math.mul(usize, @max(256, reserve_mib), 1 << 20) catch return error.InvalidExpertCacheReserve;
        try e.initStage(reserve);
        try e.reserveContextMemory();
        const free = e.availableVram();
        if (free <= reserve) return;
        // 默认把余量做成热专家槽；显存更小的机器按实际余量缩小。
        // WUKONG_QWEN4_EXPERT_CACHE_MIB=0 可关闭，正数则限上限。
        var budget = free - reserve;
        if (@import("../process_env.zig").get("WUKONG_QWEN4_EXPERT_CACHE_MIB")) |v| {
            const mib = std.fmt.parseInt(usize, v, 10) catch 0;
            if (mib == 0) return;
            const want = std.math.mul(usize, mib, 1 << 20) catch return error.InvalidExpertCacheReserve;
            budget = @min(budget, want);
        } else {
            // 非长提示路径不做 suspend/resume 动态收缩，加载期默认封顶 12 GiB，
            // 给会话/KV 与短提示预填充缓冲留足余量。
            budget = @min(budget, @as(usize, 12288) << 20);
        }
        var per_slot: usize = 0;
        for (0..e.cacheLayerCount()) |li| {
            const w = e.cacheLayerAt(li);
            per_slot += planeBytes(w.experts.a);
            if (w.experts.b) |b| per_slot += planeBytes(b);
            per_slot += planeBytes(w.down);
        }
        if (per_slot == 0) return;
        const total_slots = @min(e.layers[0].experts.a.planes, budget / per_slot);
        if (total_slots == 0) return;
        // 临时槽包含在既定显存预算内，实验开关关闭时不改变原缓存布局。
        const stage_requested = if (std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_HYBRID_BATCH") orelse "0", "1"))
            std.fmt.parseInt(usize, @import("../process_env.zig").get("WUKONG_QWEN4_STAGE_SLOTS") orelse "0", 10) catch 0
        else 0;
        const stage_slots = @min(@min(stage_requested, 64), total_slots / 4);
        const slots = total_slots - stage_slots;
        const max_count: usize = 16;
        var max_ff: usize = 0;
        var max_cols: usize = e.d;
        for (0..e.cacheLayerCount()) |li| {
            const w = e.cacheLayerAt(li);
            max_ff = @max(max_ff, w.experts.split);
            max_cols = @max(max_cols, w.experts.a.cols);
        }
        var scratch_ints: usize = 1;
        for (0..e.cacheLayerCount()) |li| {
            const w = e.cacheLayerAt(li);
            scratch_ints = @max(scratch_ints, expertTileInts(max_count, w.experts.a.planes, @intCast(@intFromEnum(w.experts.a.kind))));
            if (w.experts.b) |b| scratch_ints = @max(scratch_ints, expertTileInts(max_count, b.planes, @intCast(@intFromEnum(b.kind))));
            scratch_ints = @max(scratch_ints, expertTileInts(max_count, w.down.planes, @intCast(@intFromEnum(w.down.kind))));
        }
        const ids_host = try a.alloc(c_int, max_count);
        const ids_dev: [*]c_int = @ptrCast(@alignCast(try e.o.allocDevice(max_count * @sizeOf(c_int))));
        const x_dev: [*]f32 = @ptrCast(@alignCast(try e.o.allocDevice(max_cols * @sizeOf(f32))));
        const swiglu: [*]f32 = @ptrCast(@alignCast(try e.o.allocDevice(max_count * max_ff * @sizeOf(f32))));
        const down_out: [*]f32 = @ptrCast(@alignCast(try e.o.allocDevice(max_count * e.d * @sizeOf(f32))));
        const q: [*]u8 = try e.o.allocDevice(64 << 10);
        const scratch: [*]c_int = @ptrCast(@alignCast(try e.o.allocDevice(scratch_ints * @sizeOf(c_int))));
        const cls = try a.alloc(CacheLayer, e.cacheLayerCount());
        // 槽元数据留到 256 个，长提示恢复阶段可以按真实空闲显存扩到超过
        // 加载期 12 GiB 默认预算的槽数；设备权重缓冲仍只按初始 total_slots 分配。
        const meta_slots = @min(e.layers[0].experts.a.planes, @max(total_slots, 256));
        const slab_bytes = cacheSlabBytes(e, total_slots);
        const slab = try e.o.allocDevice(slab_bytes);
        e.cache_slab = slab;
        e.cache_slab_bytes = slab_bytes;
        for (cls, 0..) |*c, li| {
            const w = e.cacheLayerAt(li);
            if (w.experts.b) |b| c.up = cacheView(b, slab, total_slots);
            c.slot_of = try a.alloc(i16, w.experts.a.planes);
            @memset(c.slot_of, -1);
            c.heat = try a.alloc(u16, w.experts.a.planes);
            @memset(c.heat, 0);
            c.crf = try a.alloc(f32, w.experts.a.planes);
            @memset(c.crf, 0);
            c.crf_tick = try a.alloc(u32, w.experts.a.planes);
            @memset(c.crf_tick, 0);
            c.slot_expert = try a.alloc(i16, meta_slots);
            @memset(c.slot_expert, -1);
            c.pending_expert = try a.alloc(i16, meta_slots);
            @memset(c.pending_expert, -1);
            c.slot_age = try a.alloc(u32, meta_slots);
            @memset(c.slot_age, 0);
            c.evict_tick = try a.alloc(u32, w.experts.a.planes);
            @memset(c.evict_tick, 0);
            c.resident_capacity = slots;
            c.next = 0;
        }
        var cache_tmp = ExpertCache{
            .layers = cls,
            .ids_host = &.{},
            .ids_dev = undefined,
            .x_dev = undefined,
            .x_cap = 0,
            .swiglu = undefined,
            .down_out = undefined,
            .q = undefined,
            .scratch = undefined,
            .scratch_ints = 0,
            .max_count = 0,
        };
        bindCacheSlab(e, &cache_tmp, total_slots, slots, slab);
        var promote_at: u16 = 2;
        if (@import("../process_env.zig").get("WUKONG_QWEN4_EXPERT_PROMOTE")) |pv| {
            promote_at = std.fmt.parseInt(u16, pv, 10) catch 2;
        }
        e.adapt_swaps = if (@import("../process_env.zig").get("WUKONG_QWEN4_ADAPT_SWAPS")) |v|
            (std.fmt.parseInt(u16, v, 10) catch 128)
        else
            // 解码首 token 前会清空预填充累积的频率计数；128 的预算让缓存能
            // 在前几轮 token 内收敛到解码分布。频率余量（adapt_margin）负责
            // 阻止后期抖动，所以这里不需要人为压小预算。
            128;
        e.adapt_at = if (@import("../process_env.zig").get("WUKONG_QWEN4_ADAPT_AT")) |v|
            (std.fmt.parseInt(u16, v, 10) catch 3)
        else
            3;
        e.adapt_crf = if (@import("../process_env.zig").get("WUKONG_QWEN4_ADAPT_CRF")) |v|
            (std.fmt.parseFloat(f32, v) catch 0)
        else
            0;
        e.adapt_cooldown = if (@import("../process_env.zig").get("WUKONG_QWEN4_ADAPT_COOLDOWN")) |v|
            (std.fmt.parseInt(u32, v, 10) catch 0)
        else
            0;
        e.adapt_margin = if (@import("../process_env.zig").get("WUKONG_QWEN4_ADAPT_MARGIN")) |v|
            (std.fmt.parseFloat(f32, v) catch 2.0)
        else
            2.0;
        e.adapt_unpinned = std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_ADAPT_UNPINNED") orelse "1", "1");
        e.cache = .{
            .layers = cls,
            .promote_at = promote_at,
            .ids_host = ids_host,
            .ids_dev = ids_dev,
            .x_dev = x_dev,
            .x_cap = max_cols,
            .swiglu = swiglu,
            .down_out = down_out,
            .q = q,
            .scratch = scratch,
            .scratch_ints = @intCast(scratch_ints),
            .max_count = max_count,
        };
        if (@import("../process_env.zig").get("WUKONG_QWEN4_EXPERT_PROFILE")) |path| {
            try e.fillFromProfile(a, path);
        }
        std.debug.print("[qwen4exp] 热专家槽：每层 {d} 个，临时槽 {d} 个，共约 {d} MiB；命中 {d} 次后换入；scratch={d}\n", .{ slots, stage_slots, budget >> 20, promote_at, scratch_ints });
    }

    fn promote(e: *Engine, layer: usize, expert: usize, slot: usize) !void {
        const c = &e.cache.?.layers[layer];
        const w = e.cacheLayerAt(layer);
        const gp = planeBytes(w.experts.a);
        try e.o.copyToDevice(c.gate.device.? + slot * gp, w.experts.a.bytes[expert * gp ..][0..gp]);
        if (w.experts.b) |b| {
            const up = planeBytes(b);
            try e.o.copyToDevice(c.up.?.device.? + slot * up, b.bytes[expert * up ..][0..up]);
        }
        const dp = planeBytes(w.down);
        try e.o.copyToDevice(c.down.device.? + slot * dp, w.down.bytes[expert * dp ..][0..dp]);
        c.slot_of[expert] = @intCast(slot);
        if (slot < c.slot_expert.len) {
            c.slot_expert[slot] = @intCast(expert);
            c.slot_age[slot] = e.tick;
        }
    }

    /// 异步把专家权重排入 `stream`。优先拷进 8 槽锁页环再发 DMA，使主机拷贝
    /// 与传输重叠；环槽仍忙且 `wait_ring=false` 时直接从 GGUF 映射异步拷贝，
    /// 不阻塞调用线程。目标槽的数据与后续同流算子保持顺序。
    fn promoteAsync(e: *Engine, stream: ?*anyopaque, layer: usize, expert: usize, slot: usize, wait_ring: bool) !void {
        // CPU 构建不链接 libcudart；编译期拦下，避免把 CUDA 运行时符号带进 CPU 可执行文件。
        if (comptime !backend.cuda_built) return error.CudaNotBuilt;
        const c = &e.cache.?.layers[layer];
        const w = e.cacheLayerAt(layer);
        const gp = planeBytes(w.experts.a);
        const up_bytes = if (w.experts.b) |b| planeBytes(b) else 0;
        const dp = planeBytes(w.down);
        const total = gp + up_bytes + dp;
        // 已注册锁页的 GGUF 专家页可直接由 DMA 读取，省掉一次主机内存拷贝，
        // 也让上传真正异步，能和 GPU 计算/CPU 专家并行。
        if (expertLayerPinned(e, w)) {
            if (cudaMemcpyAsync(c.gate.device.? + slot * gp, w.experts.a.bytes[expert * gp ..].ptr, gp, 1, stream) != 0)
                return error.CudaUploadFailed;
            if (w.experts.b) |b| if (cudaMemcpyAsync(c.up.?.device.? + slot * up_bytes, b.bytes[expert * up_bytes ..].ptr, up_bytes, 1, stream) != 0)
                return error.CudaUploadFailed;
            if (cudaMemcpyAsync(c.down.device.? + slot * dp, w.down.bytes[expert * dp ..].ptr, dp, 1, stream) != 0)
                return error.CudaUploadFailed;
            c.slot_of[expert] = @intCast(slot);
            if (slot < c.slot_expert.len) {
                c.slot_expert[slot] = @intCast(expert);
                c.slot_age[slot] = e.tick;
            }
            return;
        }
        if (e.stage_pin) |pin| {
            const sb = e.stage_slot_bytes;
            if (sb != 0 and pin.len >= 8 * sb and total <= sb) {
                const idx = e.pin_cursor;
                const ev = e.stage_pin_events[idx];
                var use_ring = true;
                if (ev) |event| {
                    const ts = if (prof_on) nowNs() else 0;
                    if (wait_ring) {
                        if (cudaEventSynchronize(event) != 0) use_ring = false;
                    } else if (cudaEventQuery(event) != 0) {
                        use_ring = false;
                    }
                    if (ts != 0) prom_sync_ns += nowNs() - ts;
                }
                if (use_ring) {
                    prom_ring_n += 1;
                    const tc = if (prof_on) nowNs() else 0;
                    e.pin_cursor = @intCast((@as(usize, idx) + 1) % 8);
                    const at = @as(usize, idx) * sb;
                    @memcpy(pin[at..][0..gp], w.experts.a.bytes[expert * gp ..][0..gp]);
                    if (w.experts.b) |b| @memcpy(pin[at + gp ..][0..up_bytes], b.bytes[expert * up_bytes ..][0..up_bytes]);
                    @memcpy(pin[at + gp + up_bytes ..][0..dp], w.down.bytes[expert * dp ..][0..dp]);
                    if (tc != 0) prom_memcpy_ns += nowNs() - tc;
                    if (cudaMemcpyAsync(c.gate.device.? + slot * gp, pin[at..].ptr, gp, 1, stream) != 0)
                        return error.CudaUploadFailed;
                    if (w.experts.b != null) if (cudaMemcpyAsync(c.up.?.device.? + slot * up_bytes, pin[at + gp ..].ptr, up_bytes, 1, stream) != 0)
                        return error.CudaUploadFailed;
                    if (cudaMemcpyAsync(c.down.device.? + slot * dp, pin[at + gp + up_bytes ..].ptr, dp, 1, stream) != 0)
                        return error.CudaUploadFailed;
                    if (ev) |event| _ = cudaEventRecord(event, stream);
                    c.slot_of[expert] = @intCast(slot);
                    if (slot < c.slot_expert.len) {
                        c.slot_expert[slot] = @intCast(expert);
                        c.slot_age[slot] = e.tick;
                    }
                    return;
                }
            }
        }
        prom_direct_n += 1;
        if (cudaMemcpyAsync(c.gate.device.? + slot * gp, w.experts.a.bytes[expert * gp ..].ptr, gp, 1, stream) != 0)
            return error.CudaUploadFailed;
        if (w.experts.b) |b| {
            const up = planeBytes(b);
            if (cudaMemcpyAsync(c.up.?.device.? + slot * up, b.bytes[expert * up ..].ptr, up, 1, stream) != 0)
                return error.CudaUploadFailed;
        }
        if (cudaMemcpyAsync(c.down.device.? + slot * dp, w.down.bytes[expert * dp ..].ptr, dp, 1, stream) != 0)
            return error.CudaUploadFailed;
        c.slot_of[expert] = @intCast(slot);
        if (slot < c.slot_expert.len) {
            c.slot_expert[slot] = @intCast(expert);
            c.slot_age[slot] = e.tick;
        }
    }

    /// 从 STRP v1 专家热度文件预填槽位（与 Strata 的 --expert-profile 同格式）。
    /// 文件存在时不再用 prompt 校准，省掉请求内 8GB 的首次搬运。
    fn fillFromProfile(e: *Engine, a: A, path: Bytes) !void {
        const data = std.Io.Dir.cwd().readFileAlloc(e.io, path, a, .limited(64 << 20)) catch |err| {
            std.debug.print("[qwen4exp] 读取专家 profile 失败 {s}: {s}，退回 prompt 校准\n", .{ path, @errorName(err) });
            return;
        };
        if (data.len < 24 or !std.mem.eql(u8, data[0..4], "STRP")) {
            std.debug.print("[qwen4exp] 专家 profile 头无效，退回 prompt 校准\n", .{});
            return;
        }
        const version = std.mem.readInt(u32, data[4..8], .little);
        const nl = std.mem.readInt(u32, data[8..12], .little);
        const ne = std.mem.readInt(u32, data[12..16], .little);
        const n_ranked = std.mem.readInt(u32, data[20..24], .little);
        const layers_n: u32 = @intCast(e.layers.len);
        const experts_n: u32 = @intCast(e.layers[0].experts.a.planes);
        if (version != 1 or nl != layers_n or ne != experts_n) {
            std.debug.print("[qwen4exp] 专家 profile 与模型不匹配，退回 prompt 校准\n", .{});
            return;
        }
        const cache = &e.cache.?;
        var filled: usize = 0;
        const limit: usize = @min(@as(usize, n_ranked), (data.len - 24) / 4);
        for (0..limit) |i| {
            const off: usize = 24 + i * 4;
            const l: usize = std.mem.readInt(u16, data[off..][0..2], .little);
            const ex: usize = std.mem.readInt(u16, data[off + 2 ..][0..2], .little);
            if (l >= e.layers.len or ex >= e.layers[0].experts.a.planes) continue;
            const c = &cache.layers[l];
            if (c.next >= c.resident_capacity) continue;
            const slot = c.next;
            c.next += 1;
            try e.promoteAsync(null, l, ex, slot, true);
            filled += 1;
        }
        if (filled != 0) _ = cudaStreamSynchronize(null);
        cache.calibrate = false;
        std.debug.print("[qwen4exp] 从 profile 预填 {d} 个专家槽\n", .{filled});
    }

    /// 返回专家所在的设备槽；槽已满返回 null（该专家走 CPU）。
    fn slotFor(e: *Engine, layer: usize, expert: usize) !?usize {
        const c = &e.cache.?.layers[layer];
        touchExpert(c, expert, e.tick);
        if (c.slot_of[expert] >= 0) return @intCast(c.slot_of[expert]);
        // 预填充阶段只收集热度，预填充结束后由 fillCache 一次性填槽，
        // 避免把只出现一两次的专家逐个搬上卡（实测会把 16 token 的
        // 生成拖到 7 tok/s）。
        if (e.cache.?.calibrate) return null;
        if (c.heat[expert] < e.cache.?.promote_at) return null;
        if (c.next >= c.resident_capacity) return null;
        const slot = c.next;
        c.next += 1;
        try e.promote(layer, expert, slot);
        return slot;
    }

    /// 长提示预填充期间临时归还热专家槽显存，给大批路由缓冲让出空间；
    /// 槽元数据保留，预填充结束后由 resumeExpertCache 按原槽数重新分配并填槽。
    fn cleanupPrefillStream(e: *Engine) void {
        if (comptime !backend.cuda_built) return;
        if (e.pf_stream) |st| _ = cudaStreamSynchronize(st);
        for (e.pf_ready) |ev| { if (ev != null) _ = cudaEventDestroy(ev); }
        for (e.pf_used) |ev| { if (ev != null) _ = cudaEventDestroy(ev); }
        e.pf_ready = .{ null, null };
        e.pf_used = .{ null, null };
        if (e.pf_stream) |st| _ = cudaStreamDestroy(st);
        e.pf_stream = null;
        if (e.pf_buf) |base| {
            e.o.freeDevice(base);
            e.pf_buf = null;
        }
        e.pf_used_valid = .{ false, false };
        e.pf_active = false;
        if (e.heat_dev) |h| {
            e.o.freeDevice(h);
            e.heat_dev = null;
        }
        e.heat_planes = 0;
    }
    fn harvestPrefillHeat(e: *Engine) !void {
        if (comptime !backend.cuda_built) return;
        const hdev = e.heat_dev orelse return;
        const cache = if (e.cache) |*c| c else return;
        const planes = e.heat_planes;
        if (planes == 0) return;
        const a = std.heap.page_allocator;
        const host = try a.alloc(u32, e.layers.len * planes);
        defer a.free(host);
        if (cudaMemcpy(@ptrCast(host.ptr), @ptrCast(hdev), host.len * 4, 2) != 0) return error.CudaUploadFailed;
        for (0..e.layers.len) |li| {
            const c = &cache.layers[li];
            const n = @min(c.heat.len, planes);
            for (0..n) |ex| {
                const add = host[li * planes + ex];
                if (add != 0) {
                    const sum = @as(u32, c.heat[ex]) + add;
                    c.heat[ex] = @intCast(@min(sum, @as(u32, std.math.maxInt(u16))));
                }
            }
        }
    }
    fn suspendExpertCache(e: *Engine) !void {
        if (comptime !backend.cuda_built) return;
        const cache = if (e.cache) |*c| c else return;
        if (e.cache_slab) |base| {
            e.o.freeDevice(base);
            e.cache_slab = null;
            e.cache_slab_bytes = 0;
        }
        for (cache.layers) |*c| {
            c.gate.device = null;
            if (c.up) |*u| u.device = null;
            c.down.device = null;
            @memset(c.slot_of, -1);
            @memset(c.slot_expert, -1);
            @memset(c.pending_expert, -1);
            @memset(c.slot_age, 0);
            c.next = 0;
        }
        var max_gate: usize = 0;
        var max_up: usize = 0;
        var max_down: usize = 0;
        for (e.layers) |w| {
            const up = w.experts.b orelse return;
            max_gate = @max(max_gate, planeBytes(w.experts.a) * w.experts.a.planes);
            max_up = @max(max_up, planeBytes(up) * up.planes);
            max_down = @max(max_down, planeBytes(w.down) * w.down.planes);
        }
        const region = std.mem.alignForward(usize, max_gate + max_up + max_down, 256);
        if (region == 0) return;
        const base = try e.o.allocDevice(region * 2);
        e.pf_buf = @ptrCast(base);
        e.pf_region = region;
        e.pf_gate_off = 0;
        e.pf_up_off = max_gate;
        e.pf_down_off = max_gate + max_up;
        errdefer e.cleanupPrefillStream();
        var max_planes: usize = 0;
        for (e.layers) |w| max_planes = @max(max_planes, w.experts.a.planes);
        const heat_bytes = e.layers.len * max_planes * @sizeOf(u32);
        if (heat_bytes != 0) {
            const hdev = try e.o.allocDevice(heat_bytes);
            if (cudaMemsetAsync(hdev, 0, heat_bytes, null) != 0) return error.CudaExpertUploadFailed;
            if (cudaStreamSynchronize(null) != 0) return error.CudaExpertUploadFailed;
            e.heat_dev = @ptrCast(hdev);
            e.heat_planes = max_planes;
        }
        var st: ?*anyopaque = null;
        if (cudaStreamCreateWithFlags(&st, 1) != 0) return error.CudaStreamCreateFailed;
        e.pf_stream = st;
        for (0..2) |i| {
            if (cudaEventCreateWithFlags(&e.pf_ready[i], 2) != 0) return error.CudaEventCreateFailed;
            if (cudaEventCreateWithFlags(&e.pf_used[i], 2) != 0) return error.CudaEventCreateFailed;
        }
        e.pf_used_valid = .{ false, false };
        e.pf_active = true;
    }
    fn prefetchLayer(e: *Engine, layer_id: usize, wait_prev: bool) !void {
        if (comptime !backend.cuda_built) return;
        if (!e.pf_active) return;
        const w = e.layers[layer_id];
        const up = w.experts.b orelse return error.InvalidConfig;
        const half = layer_id & 1;
        const st = e.pf_stream orelse return error.CudaStreamCreateFailed;
        if (wait_prev and e.pf_used_valid[half]) {
            if (cudaStreamWaitEvent(st, e.pf_used[half].?, 0) != 0) return error.CudaExpertUploadFailed;
        }
        const base = e.pf_buf.? + half * e.pf_region;
        const gp = planeBytes(w.experts.a);
        const gb = gp * w.experts.a.planes;
        const ub = planeBytes(up) * up.planes;
        const db = planeBytes(w.down) * w.down.planes;
        if (w.experts.a.bytes.len < gb or up.bytes.len < ub or w.down.bytes.len < db) return error.InvalidConfig;
        if (cudaMemcpyAsync(base + e.pf_gate_off, w.experts.a.bytes.ptr, gb, 1, st) != 0 or
            cudaMemcpyAsync(base + e.pf_up_off, up.bytes.ptr, ub, 1, st) != 0 or
            cudaMemcpyAsync(base + e.pf_down_off, w.down.bytes.ptr, db, 1, st) != 0)
            return error.CudaExpertUploadFailed;
        if (cudaEventRecord(e.pf_ready[half].?, st) != 0) return error.CudaExpertUploadFailed;
    }
    fn startPrefillChunk(e: *Engine) !void {
        if (comptime !backend.cuda_built) return;
        if (!e.pf_active) return;
        try e.prefetchLayer(0, true);
        if (e.layers.len > 1) try e.prefetchLayer(1, true);
    }
    fn resumeExpertCache(e: *Engine, max_bytes: usize) !void {
        e.cleanupPrefillStream();
        const cache = if (e.cache) |*c| c else return;
        // 预填充结束后按当前真实空闲显存决定恢复多少热槽：长提示的 KV 与会话
        // 缓冲随上下文增长，固定按加载时空闲显存拍满会在恢复阶段 OOM。
        var per_slot: usize = 0;
        for (0..e.cacheLayerCount()) |li| {
            const w = e.cacheLayerAt(li);
            per_slot += planeBytes(w.experts.a);
            if (w.experts.b) |b| per_slot += planeBytes(b);
            per_slot += planeBytes(w.down);
        }
        if (per_slot == 0) return;
        var free_mem: usize = 0;
        var total_mem: usize = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) != 0) return error.CudaUploadFailed;
        const margin: usize = 384 << 20;
        var fit = if (free_mem > margin) (free_mem - margin) / per_slot else 0;
        if (max_bytes != std.math.maxInt(usize)) fit = @min(fit, max_bytes / per_slot);
        for (cache.layers) |c| fit = @min(fit, c.slot_expert.len);
        if (fit == 0) return error.CudaOutOfMemory;
        if (cache.layers[0].gate.device != null) return;
        const slab_bytes = cacheSlabBytes(e, fit);
        const slab = try e.o.allocDevice(slab_bytes);
        e.cache_slab = slab;
        e.cache_slab_bytes = slab_bytes;
        bindCacheSlab(e, cache, fit, fit, slab);
    }
    /// 预填充结束后按当前真实空闲显存扩容热专家槽。会话已按实际上下文
    /// 分配，且预填充临时区已归还，空出来的显存可以用来覆盖更多常驻专家；
    /// 旧槽内容清空后由紧随其后的 fillCache 按整段提示词热度重新填满。
    fn expandExpertCache(e: *Engine, max_bytes: usize) !void {
        if (comptime !backend.cuda_built) return;
        const cache = if (e.cache) |*c| c else return;
        if (cache.layers.len == 0 or cache.layers[0].gate.device == null) return;
        const old_slots = cache.layers[0].resident_capacity;
        var per_slot: usize = 0;
        for (0..cache.layers.len) |li| {
            const w = e.cacheLayerAt(li);
            per_slot += planeBytes(w.experts.a);
            if (w.experts.b) |b| per_slot += planeBytes(b);
            per_slot += planeBytes(w.down);
        }
        if (per_slot == 0) return;
        var free_mem: usize = 0;
        var total_mem: usize = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) != 0) return error.CudaUploadFailed;
        free_mem +|= e.cache_slab_bytes;
        const margin: usize = 128 << 20;
        var fit = if (free_mem > margin) (free_mem - margin) / per_slot else 0;
        if (max_bytes != std.math.maxInt(usize)) fit = @min(fit, max_bytes / per_slot);
        for (cache.layers) |c| fit = @min(fit, c.slot_expert.len);
        if (fit <= old_slots) return;
        if (e.cache_slab) |base| {
            e.o.freeDevice(base);
            e.cache_slab = null;
            e.cache_slab_bytes = 0;
        }
        for (cache.layers) |*c| {
            c.gate.device = null;
            if (c.up) |*u| u.device = null;
            c.down.device = null;
            @memset(c.slot_of, -1);
            @memset(c.slot_expert, -1);
            @memset(c.pending_expert, -1);
            @memset(c.slot_age, 0);
            c.next = 0;
            c.resident_capacity = 0;
        }
        var attempt = fit;
        while (true) {
            const slab_bytes = cacheSlabBytes(e, attempt);
            if (e.o.allocDevice(slab_bytes)) |slab| {
                e.cache_slab = slab;
                e.cache_slab_bytes = slab_bytes;
                bindCacheSlab(e, cache, attempt, attempt, slab);
                cache.calibrate = true;
                std.debug.print("[qwen4exp] 热专家槽扩容：每层 {d} -> {d} 个（空闲 {d} MiB）\n", .{ old_slots, attempt, free_mem >> 20 });
                return;
            } else |_| {
                if (attempt == old_slots) return error.CudaOutOfMemory;
                if (attempt <= old_slots) {
                    if (old_slots == 0) return error.CudaOutOfMemory;
                    attempt = old_slots;
                } else {
                    attempt = old_slots + (attempt - old_slots) / 2;
                    if (attempt <= old_slots) attempt = old_slots;
                }
            }
        }
    }
    /// 用预填充阶段统计的热度填满专家槽，然后关闭校准。
    fn fillCache(e: *Engine, a: A, count: usize, stream: ?*anyopaque) !void {
        // 同上：专家槽缓存只存在于 CUDA 路径，CPU 构建不应引用 cudaMemcpyAsync。
        if (comptime !backend.cuda_built) return;
        const cache = &(e.cache orelse return);
        if (!cache.calibrate) return;
        cache.calibrate = false;
        // 极短生成不值得付预填成本，也不在解码中懒换入。
        if (count < 8) {
            cache.promote_at = std.math.maxInt(u16);
            return;
        }
        const ne = e.layers[0].experts.a.planes;
        const used = try a.alloc(bool, ne);
        defer a.free(used);
        const picked = try a.alloc(usize, ne);
        defer a.free(picked);
        var covered: u64 = 0;
        var routed: u64 = 0;
        // 两条拷贝流并行排入热专家上传，提高 PCIe 队列深度（单流约 22 GB/s）。
        var second: ?*anyopaque = null;
        if (stream != null) {
            if (cudaStreamCreateWithFlags(&second, 1) != 0) second = null;
        }
        defer if (second) |s2| {
            _ = cudaStreamSynchronize(s2);
            _ = cudaStreamDestroy(s2);
        };
        for (0..cache.layers.len) |li| {
            const w = e.cacheLayerAt(li);
            const c = &cache.layers[li];
            var layer_routes: u64 = 0;
            for (c.heat) |h| layer_routes += h;
            routed += layer_routes;
            if (c.next >= c.resident_capacity) {
                for (c.slot_expert[0..@min(c.next, c.slot_expert.len)]) |key| {
                    if (key >= 0) covered += c.heat[@intCast(key)];
                }
                continue;
            }
            // 预填充可能只填了部分槽：保留已常驻专家并补满其余槽。
            @memset(used, false);
            for (c.slot_of, 0..) |slot, ex| if (slot >= 0) {
                used[ex] = true;
                covered += c.heat[ex];
            };
            var np: usize = 0;
            while (c.next + np < c.resident_capacity) {
                var best: usize = ne;
                var best_h: u16 = 0;
                for (0..ne) |ex| {
                    if (used[ex] or c.heat[ex] == 0) continue;
                    if (best == ne or c.heat[ex] > best_h) {
                        best = ex;
                        best_h = c.heat[ex];
                    }
                }
                if (best == ne) break;
                used[best] = true;
                covered += c.heat[best];
                picked[np] = best;
                np += 1;
            }
            if (np == 0) continue;
            const base_slot = c.next;
            c.next += np;
            if (!e.expertLayerPinned(w)) {
                for (picked[0..np], 0..) |ex, j| {
                    const slot = base_slot + j;
                    const st = if (second != null and ((li + slot) & 1) == 0) second else stream;
                    try e.promoteAsync(st, li, ex, slot, true);
                }
                continue;
            }
            // 按专家号排序后，相邻专家在源权重与目标槽里都连续，可合并成单次
            // 大块 DMA，减少数千次小拷贝的提交开销。
            std.mem.sort(usize, picked[0..np], {}, std.sort.asc(usize));
            for (picked[0..np], 0..) |ex, j| {
                const slot = base_slot + j;
                c.slot_of[ex] = @intCast(slot);
                if (slot < c.slot_expert.len) {
                    c.slot_expert[slot] = @intCast(ex);
                    c.slot_age[slot] = e.tick;
                }
            }
            const gp = planeBytes(w.experts.a);
            const up_w = w.experts.b;
            const ub = if (up_w) |b| planeBytes(b) else 0;
            const dp = planeBytes(w.down);
            var start: usize = 0;
            var run_no: usize = 0;
            while (start < np) : (run_no += 1) {
                var end = start + 1;
                while (end < np and picked[end] == picked[end - 1] + 1) end += 1;
                const cnt = end - start;
                const first_ex = picked[start];
                const first_slot = base_slot + start;
                const st = if (second != null and (run_no & 1) == 0) second else stream;
                if (cudaMemcpyAsync(c.gate.device.? + first_slot * gp, w.experts.a.bytes[first_ex * gp ..].ptr, cnt * gp, 1, st) != 0)
                    return error.CudaExpertUploadFailed;
                if (up_w) |b| {
                    if (cudaMemcpyAsync(c.up.?.device.? + first_slot * ub, b.bytes[first_ex * ub ..].ptr, cnt * ub, 1, st) != 0)
                        return error.CudaExpertUploadFailed;
                }
                if (cudaMemcpyAsync(c.down.device.? + first_slot * dp, w.down.bytes[first_ex * dp ..].ptr, cnt * dp, 1, st) != 0)
                    return error.CudaExpertUploadFailed;
                start = end;
            }
        }
        if (stream == null) _ = cudaStreamSynchronize(null);
        if (routed != 0) std.debug.print("[qwen4exp] 热专家槽覆盖预填充路由 {d:.1}%（{d}/{d}）\n", .{ 100.0 * @as(f64, @floatFromInt(covered)) / @as(f64, @floatFromInt(routed)), covered, routed });
    }

    /// 把当前常驻槽按热度导出成 STRP v1，下一次用
    /// `WUKONG_QWEN4_EXPERT_PROFILE` 在加载阶段预填，与 Strata 的
    /// `--expert-profile` 同一用途：预填充之前就把热门专家放进显存。
    fn saveProfile(e: *Engine, path: []const u8) !void {
        const cache = e.cache orelse return;
        if (cache.calibrate) return;
        const ne = e.layers[0].experts.a.planes;
        const a = std.heap.page_allocator;
        var cap: usize = 0;
        for (cache.layers) |c| cap += c.resident_capacity;
        const data = try a.alloc(u8, 24 + cap * 4);
        defer a.free(data);
        @memset(data, 0);
        @memcpy(data[0..4], "STRP");
        std.mem.writeInt(u32, data[4..8], 1, .little);
        std.mem.writeInt(u32, data[8..12], @intCast(e.layers.len), .little);
        std.mem.writeInt(u32, data[12..16], @intCast(ne), .little);
        const used = try a.alloc(bool, ne);
        defer a.free(used);
        var off: usize = 24;
        var ranked: usize = 0;
        for (cache.layers[0..e.layers.len], 0..) |c, li| {
            @memset(used, false);
            var k: usize = 0;
            while (k < c.resident_capacity) : (k += 1) {
                var best: usize = ne;
                var best_h: u16 = 0;
                for (0..ne) |ex| {
                    if (used[ex] or c.heat[ex] == 0) continue;
                    if (best == ne or c.heat[ex] > best_h) {
                        best = ex;
                        best_h = c.heat[ex];
                    }
                }
                if (best == ne) break;
                used[best] = true;
                std.mem.writeInt(u16, data[off..][0..2], @intCast(li), .little);
                std.mem.writeInt(u16, data[off + 2 ..][0..2], @intCast(best), .little);
                off += 4;
                ranked += 1;
            }
        }
        std.mem.writeInt(u32, data[20..24], @intCast(ranked), .little);
        try std.Io.Dir.cwd().writeFile(e.io, .{ .sub_path = path, .data = data[0..off] });
        std.debug.print("[qwen4exp] 已保存专家 profile：{d} 项 -> {s}\n", .{ ranked, path });
    }

    /// 热专家整层一次算完：gate/up+SwiGLU 一次发射，down 一次发射，
    /// 只在两端各一次 H2D/D2H。当前 down 仅支持 IQ4_NL（其余类型由调用方
    /// 退回逐专家路径）。
    /// 异步发射热专家的整层计算；结果在 `gpuResidentWait` 里一次性取回。
    fn gpuResidentLaunch(e: *Engine, layer: usize, x: []const f32, slots: []const usize) !void {
        if (comptime backend.cuda_built) return gpuResidentLaunchImpl(e, layer, x, slots);
        return error.CudaNotBuilt;
    }
    fn gpuResidentWait(e: *Engine, out: []f32) !void {
        try e.o.copyFromDevice(std.mem.sliceAsBytes(out), @ptrCast(e.cache.?.down_out));
    }
    fn gpuResidentLaunchImpl(e: *Engine, layer: usize, x: []const f32, slots: []const usize) !void {
        const cache = &e.cache.?;
        const c = &cache.layers[layer];
        const w = e.layers[layer];
        const count = slots.len;
        if (count == 0 or count > cache.max_count) return error.InvalidConfig;
        for (slots, 0..) |s, j| cache.ids_host[j] = @intCast(s);
        e.o.copyToDevice(@ptrCast(cache.ids_dev), std.mem.sliceAsBytes(cache.ids_host[0..count])) catch |err| {
            std.debug.print("[qwen4exp] 上传槽号失败 count={d} err={s}\n", .{ count, @errorName(err) });
            return err;
        };
        try e.o.copyToDevice(@ptrCast(cache.x_dev), std.mem.sliceAsBytes(x));
        const f = w.experts.split;
        const stride = planeBytes(w.experts.a);
        const row_bytes = w.experts.a.cols * gguf.blockBytes(w.experts.a.kind) / gguf.blockElems(w.experts.a.kind);
        const gate = c.gate.device.?;
        const up = if (c.up) |u| u.device.? else gate + f * row_bytes;
        const kind: c_int = @intCast(@intFromEnum(w.experts.a.kind));
        const rc0 = wk_selected_swiglu(gate, up, stride, cache.x_dev, cache.q, cache.swiglu, @intCast(w.experts.a.cols), @intCast(f), kind, cache.ids_dev, @intCast(count), @intCast(count), null);
        if (rc0 != 0) {
            std.debug.print("[qwen4exp] selected_swiglu rc={d} count={d} kind={d}\n", .{ rc0, count, kind });
            return error.CudaMatvecFailed;
        }
        const dk: c_int = @intCast(@intFromEnum(w.down.kind));
        const rc = wk_grouped_experts(c.down.device.?, planeBytes(w.down), cache.swiglu, cache.down_out, @intCast(w.down.cols), @intCast(w.down.rows), cache.ids_dev, @intCast(count), 1, @intCast(w.down.planes), dk, cache.q, cache.scratch, null);
        if (rc != 0) {
            std.debug.print("[qwen4exp] down grouped rc={d} count={d} kind={d}\n", .{ rc, count, dk });
            return error.CudaMatvecFailed;
        }
    }

    pub fn deinit(e: *Engine) void {
        if (e.host_o) |*h| h.deinit();
        if (backend.cuda_built) e.cleanupPrefillStream();
        e.ctx_reserve = null;
        e.ctx_reserve_bytes = 0;
        for (e.stage_owned) |ctx| ctx.deinit();
        e.stage_owned = &.{};
        e.o.deinit();
        e.deinitStage();
        if (backend.cuda_built) e.unpinExpertMappings();
        e.loaded.deinit(e.io);
        e.arena.deinit();
    }
    fn attention(e: *Engine, a: A, w: Attn, s: *State, x: []const f32, pos: usize, o: *backend.MatvecContext) ![]f32 {
        const ratio = w.ratio;
        const pools = (pos + 1) / ratio;
        const keep = @min(pools, e.budget / ratio);
        const tail = (pos + 1) % ratio;
        const ik = try projected(a, o, w.ik, x, 0);
        ops.wk_host_axpy(s.partial.ptr, ik.ptr, ci(e.idim), 1 / @as(f32, @floatFromInt(ratio)));
        if (tail == 0) {
            const p = s.pooled[(pools - 1) * e.idim ..][0..e.idim];
            rms(p, s.partial, w.ikn, e.eps);
            ops.wk_host_rope_neox(p.ptr, 1, ci(e.rd), ci(pos + 1 - ratio), e.theta);
            @memset(s.partial, 0);
        }
        const selected = try a.alloc(c_int, keep);
        if (keep < pools) {
            const iq = try projected(a, o, w.iq, x, 0);
            for (0..e.ih) |h| {
                const q = iq[h * e.idim ..][0..e.idim];
                rms(q, q, w.iqn, e.eps);
                ops.wk_host_rope_neox(q.ptr, 1, ci(e.rd), ci(pos), e.theta);
            }
            const scores = try a.alloc(f32, pools);
            ops.wk_host_relu_dot_scores(scores.ptr, iq.ptr, s.pooled.ptr, ci(pools), ci(e.ih), ci(e.idim));
            ops.wk_host_topk_softmax(scores.ptr, ci(pools), selected.ptr, (try a.alloc(f32, keep)).ptr, ci(keep));
        } else for (selected, 0..) |*j, i| j.* = ci(i);
        const qg = try projected(a, o, w.q, x, 0);
        const k = try projected(a, o, w.k, x, 0);
        const v = try projected(a, o, w.v, x, 0);
        const width = e.kv * e.hd;
        const rb = backend.kvRowBytes(width, e.kt);
        for (0..e.kv) |h| {
            const key = k[h * e.hd ..][0..e.hd];
            rms(key, key, w.kn, e.eps);
            ops.wk_host_rope_neox(key.ptr, 1, ci(e.rd), ci(pos), e.theta);
        }
        ops.storeKV(e.kt, s.keys[pos * rb ..][0..rb], k);
        ops.storeKV(e.kt, s.values[pos * rb ..][0..rb], v);
        const n = keep * ratio + tail;
        const keys = try a.alloc(f32, n * width);
        const values = try a.alloc(f32, n * width);
        for (0..n) |j| {
            const idx = if (j < keep * ratio) @as(usize, @intCast(selected[j / ratio])) * ratio + j % ratio else pools * ratio + j - keep * ratio;
            ops.unpackKV(e.kt, s.keys[idx * rb ..][0..rb], keys[j * width ..][0..width]);
            ops.unpackKV(e.kt, s.values[idx * rb ..][0..rb], values[j * width ..][0..width]);
        }
        const q = try a.alloc(f32, e.heads * e.hd);
        const gate = try a.alloc(f32, q.len);
        for (0..e.heads) |h| {
            const z = q[h * e.hd ..][0..e.hd];
            rms(z, qg[2 * h * e.hd ..][0..e.hd], w.qn, e.eps);
            ops.wk_host_rope_neox(z.ptr, 1, ci(e.rd), ci(pos), e.theta);
            @memcpy(gate[h * e.hd ..][0..e.hd], qg[(2 * h + 1) * e.hd ..][0..e.hd]);
        }
        const y = try a.alloc(f32, q.len);
        // 未满池的尾部可使 n 超过已分配的 budget；过界时走主机注意力，
        // 同时避开 CUDA decode 内核的 8192 行上限。
        if (o.* == .cuda and e.attn_k_dev != null and n <= e.budget and n <= 8192) {
            if (comptime backend.cuda_built) {
                try o.copyToDevice(@ptrCast(e.attn_k_dev.?), std.mem.sliceAsBytes(keys));
                try o.copyToDevice(@ptrCast(e.attn_v_dev.?), std.mem.sliceAsBytes(values));
                try o.copyToDevice(@ptrCast(e.attn_q_dev.?), std.mem.sliceAsBytes(q));
                try o.copyToDevice(@ptrCast(e.attn_gate_dev.?), std.mem.sliceAsBytes(gate));
                const rc = wk_launch_attn_decode(e.attn_q_dev.?, e.attn_gate_dev.?, e.attn_k_dev.?, e.attn_v_dev.?, e.attn_att_dev.?, e.attn_out_dev.?, @intCast(n - 1), ci(e.heads), ci(e.heads / e.kv), ci(e.hd), ci(width), 1 / @sqrt(@as(f32, @floatFromInt(e.hd))), -1, null);
                if (rc != 0) return error.CudaMatvecFailed;
                try o.copyFromDevice(std.mem.sliceAsBytes(y), @ptrCast(e.attn_out_dev.?));
            } else return error.CudaNotBuilt;
        } else {
            const scores = try a.alloc(f32, e.heads * n);
            var attn_ctx = AttnHead{ .out = y.ptr, .q = q.ptr, .ck = keys.ptr, .cv = values.ptr, .bk = keys.ptr, .bv = values.ptr, .scores = scores.ptr, .past = n, .block = 0, .heads = e.heads, .kv = e.kv, .dim = e.hd };
            const pool: *backend.MatvecContext = if (e.host_o) |*hp| hp else o;
            pool.parallelMap(&attn_ctx, AttnHead.run, e.heads);
            ops.wk_host_mul_sigmoid(y.ptr, gate.ptr, ci(y.len));
        }
        return projected(a, o, w.out, y, 0);
    }
    fn forward(e: *Engine, session: A, state: []State, history: []const u32, ple_hist: []f32, logits: ?[]f32) !void {
        return e.forwardRange(session, state, history, ple_hist, logits, &e.o, null, 0, e.layers.len);
    }
    /// 按层区间运行主机前向：`o` 为该段权重所在上下文（host stage 用 CPU
    /// `host_o`）。`res_buf` 非 null 时作为进入该段时的残差流（多卡 stage 间
    /// 交接）；`logits` 仅当 `end_l == e.layers.len` 时写出。
    fn forwardRange(e: *Engine, session: A, state: []State, history: []const u32, ple_hist: []f32, logits: ?[]f32, o: *backend.MatvecContext, res_buf: ?[]f32, begin: usize, end_l: usize) !void {
        const pos = history.len - 1;
        const tok = history[pos];
        if (prof_on) prof_tokens += 1;
        const t_forward = if (prof_on) nowNs() else 0;
        const wide = e.d * e.hc;
        if (tok >= e.embed.rows and res_buf == null) return error.InvalidToken;
        const res = if (res_buf) |rb| rb else blk: {
            const rr = try session.alloc(f32, wide);
            e.embed.row(rr[0..e.d], tok);
            for (1..e.hc) |i| @memcpy(rr[i * e.d ..][0..e.d], rr[0..e.d]);
            break :blk rr;
        };
        var work = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer work.deinit();
        for (e.layers[begin..end_l], state, begin..) |w, *s, i| {
            _ = work.reset(.retain_capacity);
            const a = work.allocator();
            if (e.ple) |p| {
                if (i == p.layer) {
                    const t_ple = if (prof_on) nowNs() else 0;
                    const emb = try a.alloc(f32, e.d);
                    const indices = try a.alloc(usize, p.sizes.len);
                    readPleRow(p, emb, indices, history);
                    const k = try projected(a, o, p.key, emb, 0);
                    const v = try projected(a, o, p.value, emb, 0);
                    applyPle(res.ptr, k.ptr, v.ptr, p.kn.ptr, p.qn.ptr, p.cn.ptr, p.conv.ptr, ple_hist.ptr, (try a.alloc(f32, e.d)).ptr, e.d, e.hc, p.taps, p.mul.len, pos, e.eps);
                    if (prof_on) prof_ple_ns += nowNs() - t_ple;
                }
            }
            const t_hc0 = if (prof_on) nowNs() else 0;
            const pre = try w.pre.mix(a, e, o, res);
            if (prof_on) prof_hc_ns += nowNs() - t_hc0;
            const t_mix = if (prof_on) nowNs() else 0;
            const host_pool = if (e.host_o) |*h| h else o;
            const out = switch (w.mixer) {
                .linear => |l| out: {
                    const tg = if (prof_on) nowNs() else 0;
                    const qz = try l.qkvz.apply(a, o, pre.x, 0);
                    const ba = try l.ba.apply(a, o, pre.x, 0);
                    const y = try a.alloc(f32, e.nv * e.dim);
                    const gdn_dev: ?GdnDev = if (s.delta_dev) |sd| .{
                        .o = o,
                        .qkv = e.gdn_qkv_dev.?,
                        .out = e.gdn_out_dev.?,
                        .km = e.gdn_km_dev.?,
                        .delta = e.gdn_delta_dev.?,
                        .gb = e.gdn_gb_dev.?,
                        .state = sd,
                    } else null;
                    try applyRecurrent(y.ptr, qz.ptr, qz[l.qkvz.split..].ptr, ba.ptr, l.dt.ptr, l.decay.ptr, l.conv.ptr, l.norm.ptr, s.hist.ptr, s.delta.ptr, pos, e.taps, e.dim, e.nk, e.nv, e.eps, host_pool, gdn_dev);
                    const r = try projected(a, o, l.out, y, 0);
                    if (prof_on) prof_gdn_ns += nowNs() - tg;
                    break :out r;
                },
                .attn => |at| blk: {
                    const ta = if (prof_on) nowNs() else 0;
                    const r = try e.attention(a, at, s, pre.x, pos, o);
                    if (prof_on) prof_attn_ns += nowNs() - ta;
                    break :blk r;
                },
            };
            if (prof_on) prof_mixer_ns += nowNs() - t_mix;
            inject(res.ptr, out.ptr, pre.inject.ptr, e.d, e.hc);
            const t_hc1 = if (prof_on) nowNs() else 0;
            const post = try w.post.mix(a, e, o, res);
            if (prof_on) prof_hc_ns += nowNs() - t_hc1;
            const x = post.x;
            const router = try projected(a, o, w.router, x, 0);
            const ids = try a.alloc(c_int, e.top);
            const weights = try a.alloc(f32, e.top);
            ops.wk_host_topk_softmax(router.ptr, ci(router.len), ids.ptr, weights.ptr, ci(e.top));
            const sg = try projected(a, o, w.sg, x, 0);
            const su = try projected(a, o, w.su, x, 0);
            ops.wk_host_swiglu(sg.ptr, su.ptr, ci(sg.len));
            const sum = try projected(a, o, w.sd, sg, 0);
            const g = f32_dot_f32(ci(e.d), w.shared_gate.ptr, x.ptr);
            const shared_weight = 1 / (1 + @exp(-g));
            const mixed = try zeros(a, e.d);
            ops.wk_host_axpy(mixed.ptr, sum.ptr, ci(e.d), shared_weight);
            const tex = if (prof_on) nowNs() else 0;
            var expert_bytes: usize = 0;
            if (o.* == .cuda and w.experts.a.device == null) {
                const count = ids.len;
                const f = w.experts.split;
                const gpu_slots = try a.alloc(usize, count);
                const gpu_w = try a.alloc(f32, count);
                const cpu_planes = try a.alloc(usize, count);
                const cpu_w = try a.alloc(f32, count);
                var ng: usize = 0;
                var nc: usize = 0;
                for (ids, weights) |id, weight| {
                    const plane: usize = @intCast(id);
                    if (e.cache != null) {
                        if (try e.slotFor(i, plane)) |slot| {
                            gpu_slots[ng] = slot;
                            gpu_w[ng] = weight;
                            ng += 1;
                            continue;
                        }
                    }
                    cpu_planes[nc] = plane;
                    cpu_w[nc] = weight;
                    nc += 1;
                }
                var blob = planeBytes(w.experts.a);
                if (w.experts.b) |b| blob += planeBytes(b);
                blob += planeBytes(w.down);
                expert_bytes += (ng + nc) * blob;
                // 热专家：IQ4_NL down 异步发射，CPU 算温专家的同时 GPU
                // 在跑；Q2_0 只有 3 层，退回逐专家同步路径。
                var gpu_async: ?[]f32 = null;
                if (ng != 0) {
                    const c = &e.cache.?.layers[i];
                    if (w.down.kind == .iq4_nl) {
                        const gpu_out = try a.alloc(f32, ng * e.d);
                        try e.gpuResidentLaunch(i, x, gpu_slots[0..ng]);
                        gpu_async = gpu_out;
                    } else {
                        const gpu_pair = Pair{ .a = c.gate, .b = c.up, .split = f };
                        for (gpu_slots[0..ng], gpu_w[0..ng]) |slot, weight| {
                            const pair = try gpu_pair.apply(a, o, x, slot);
                            ops.wk_host_swiglu(pair.ptr, pair[f..].ptr, ci(f));
                            const y = try projected(a, o, c.down, pair[0..f], slot);
                            ops.wk_host_axpy(mixed.ptr, y.ptr, ci(e.d), weight * e.expert_scale);
                        }
                    }
                }
                // 温专家：CPU 批量算，三次 pool 任务覆盖整层。
                if (nc != 0) {
                    const host = &e.host_o.?;
                    const shared = [_][]const f32{x};
                    const down_out = try a.alloc(f32, nc * e.d);
                    const xs = try a.alloc([]const f32, nc);
                    const planes = cpu_planes[0..nc];
                    if (w.experts.b) |up| {
                        const gate = try a.alloc(f32, nc * f);
                        const u = try a.alloc(f32, nc * f);
                        host.matvecExperts2(w.experts.a, up, planes, x, gate, u);
                        for (0..nc) |j| {
                            ops.wk_host_swiglu(gate[j * f ..].ptr, u[j * f ..].ptr, ci(f));
                            xs[j] = gate[j * f ..][0..f];
                        }
                    } else {
                        const both = try a.alloc(f32, nc * 2 * f);
                        host.matvecExperts(w.experts.a, planes, &shared, both);
                        for (0..nc) |j| {
                            const row = both[j * 2 * f ..][0 .. 2 * f];
                            ops.wk_host_swiglu(row.ptr, row[f..].ptr, ci(f));
                            xs[j] = row[0..f];
                        }
                    }
                    host.matvecExperts(w.down, planes, xs, down_out);
                    for (cpu_w[0..nc], 0..) |weight, j| ops.wk_host_axpy(mixed.ptr, down_out[j * e.d ..].ptr, ci(e.d), weight * e.expert_scale);
                }
                if (gpu_async) |gpu_out| {
                    try e.gpuResidentWait(gpu_out);
                    for (gpu_w[0..ng], 0..) |weight, j| ops.wk_host_axpy(mixed.ptr, gpu_out[j * e.d ..].ptr, ci(e.d), weight * e.expert_scale);
                }
            } else for (ids, weights) |id, weight| {
                const plane: usize = @intCast(id);
                const pair = try w.experts.apply(a, o, x, plane);
                const f = w.experts.split;
                ops.wk_host_swiglu(pair.ptr, pair[f..].ptr, ci(f));
                const y = try projected(a, o, w.down, pair[0..f], plane);
                ops.wk_host_axpy(mixed.ptr, y.ptr, ci(e.d), weight * e.expert_scale);
            }
            if (prof_on) {
                prof_expert_ns += nowNs() - tex;
                prof_expert_bytes += expert_bytes;
            }
            inject(res.ptr, mixed.ptr, post.inject.ptr, e.d, e.hc);
        }
        if (logits) |dst| {
            if (end_l == e.layers.len) {
                _ = work.reset(.retain_capacity);
                const end = try e.final.mix(work.allocator(), e, o, res);
                try e.head.apply(o, dst, end.x, 0);
            }
        }
        if (prof_on) prof_total_ns += nowNs() - t_forward;
    }
    fn initState(e: *Engine, mem: A, cap: usize) !struct { layers: []State, ple_history: []f32 } {
        const st = try mem.alloc(State, e.layers.len);
        @memset(st, .{});
        errdefer e.deinitState(st);
        for (st, e.layers) |*s, w| {
            switch (w.mixer) {
                .linear => {
                    s.hist = try zeros(mem, (e.taps - 1) * (2 * e.nk + e.nv) * e.dim);
                    s.delta = try zeros(mem, e.nv * e.dim * e.dim);
                    if (e.o == .cuda and backend.cuda_built and e.dim == 128) {
                        const bytes = e.nv * e.dim * e.dim * @sizeOf(f32);
                        s.delta_dev = @ptrCast(@alignCast(try e.o.allocDevice(bytes)));
                        try e.o.zeroDevice(@ptrCast(s.delta_dev.?), bytes);
                    }
                },
                .attn => |at| {
                    const bytes = cap * backend.kvRowBytes(e.kv * e.hd, e.kt);
                    s.keys = try mem.alloc(u8, bytes);
                    s.values = try mem.alloc(u8, bytes);
                    s.pooled = try mem.alloc(f32, cap / at.ratio * e.idim);
                    s.partial = try zeros(mem, e.idim);
                },
            }
        }
        const ph = try zeros(mem, if (e.ple) |p| (p.taps - 1) * p.mul.len * e.hc * e.d else 0);
        return .{ .layers = st, .ple_history = ph };
    }
    /// 主机 stage 的状态初始化（无设备分配）：覆盖层区间 [begin, end)。
    fn initStateRange(e: *Engine, mem: A, cap: usize, begin: usize, end: usize) !struct { layers: []State, ple_history: []f32 } {
        const st = try mem.alloc(State, end - begin);
        @memset(st, .{});
        for (st, e.layers[begin..end]) |*s, w| {
            switch (w.mixer) {
                .linear => {
                    s.hist = try zeros(mem, (e.taps - 1) * (2 * e.nk + e.nv) * e.dim);
                    s.delta = try zeros(mem, e.nv * e.dim * e.dim);
                },
                .attn => |at| {
                    const bytes = cap * backend.kvRowBytes(e.kv * e.hd, e.kt);
                    s.keys = try mem.alloc(u8, bytes);
                    s.values = try mem.alloc(u8, bytes);
                    s.pooled = try mem.alloc(f32, cap / at.ratio * e.idim);
                    s.partial = try zeros(mem, e.idim);
                },
            }
        }
        const ph = try zeros(mem, if (e.ple) |p| (p.taps - 1) * p.mul.len * e.hc * e.d else 0);
        return .{ .layers = st, .ple_history = ph };
    }
    fn deinitState(e: *Engine, st: []State) void {
        if (e.o != .cuda) return;
        for (st) |s| if (s.delta_dev) |p| e.o.freeDevice(@ptrCast(p));
    }
    pub fn generate(e: *Engine, a: A, prompt: []const u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque) !common.GenResult {
        return e.generateRows(a, prompt, &.{}, 0, n, progress, ctx, null);
    }
    pub fn generateRows(e: *Engine, a: A, prompt: []const u32, rows: []const common.InputRow, next: u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !common.GenResult {
        _ = next;
        if (rows.len != 0) return error.UnsupportedImageInput;
        if (prompt.len == 0 or prompt.len >= e.limit) return error.ContextLengthExceeded;
        const count = @min(n, e.limit - prompt.len);
        const cap = prompt.len + count;
        prof_on = @import("../process_env.zig").get("WUKONG_QWEN4_PROF") != null;
        if (prof_on) {
            prof_io = e.io;
            prof_dense_ns = 0;
            prof_expert_ns = 0;
            prof_expert_bytes = 0;
            prof_tokens = 0;
            prof_total_ns = 0;
        }
        // 预算内走全因果注意力，超过预算时按查询选择已完成的池。
        // 宿主专家模型（24 GB 卡上的 Flash-Next）默认走设备批量前向：
        // 逐 token 的主机前向无法复用量化激活，预填充会慢一个数量级。
        if (backend.cuda_built and e.isStaged()) return CudaGraph.generateStaged(e, a, prompt, count, n, progress, ctx, halt);
        const hybrid_ok = e.nextn != null or !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_HYBRID_BATCH") orelse "1", "0");
        const had_reserve = backend.cuda_built and e.o == .cuda and e.ctx_reserve != null;
        if (had_reserve) e.releaseContextReserve();
        defer if (had_reserve) e.restoreContextReserve();
        if (backend.cuda_built and e.o == .cuda and (!e.expertsOffloaded() or hybrid_ok) and e.budget <= 8192 and e.layers[0].router.rows <= 8192 and !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_NO_BATCH") orelse "0", "1"))
            return CudaGraph.generate(e, a, prompt, count, n, progress, ctx, halt);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const mem = arena.allocator();
        const state = try e.initState(mem, cap);
        defer e.deinitState(state.layers);
        const tokens = try mem.alloc(u32, cap);
        @memcpy(tokens[0..prompt.len], prompt);
        const logits = try mem.alloc(f32, e.embed.rows);
        const scratch = try mem.alloc(f32, logits.len);
        var step = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer step.deinit();
        const start = std.Io.Clock.Timestamp.now(e.io, .awake);
        for (0..prompt.len) |i| {
            _ = step.reset(.retain_capacity);
            try e.forward(step.allocator(), state.layers, tokens[0 .. i + 1], state.ple_history, if (i + 1 == prompt.len) logits else null);
        }
        try e.fillCache(a, count, null);
        const mid = std.Io.Clock.Timestamp.now(e.io, .awake);
        if (prof_on) std.debug.print("[qwen4exp-batch] get={d:.1}ms upload={d:.1}ms wave={d:.1}ms cpu={d:.1}ms merge={d:.1}ms hotfill={d:.1}ms fillcache={d:.1}ms q8pack={d:.1}ms prom(ring={d} direct={d} sync={d:.1}ms memcpy={d:.1}ms)\n", .{ @as(f64, @floatFromInt(cgw_get_ns)) / 1e6, @as(f64, @floatFromInt(cgw_upload_ns)) / 1e6, @as(f64, @floatFromInt(cgw_wave_ns)) / 1e6, @as(f64, @floatFromInt(cgw_cpu_ns)) / 1e6, @as(f64, @floatFromInt(cgw_merge_ns)) / 1e6, @as(f64, @floatFromInt(cg_hotfill_ns)) / 1e6, @as(f64, @floatFromInt(cg_fillcache_ns)) / 1e6, @as(f64, @floatFromInt(cg_q8pack_ns)) / 1e6, prom_ring_n, prom_direct_n, @as(f64, @floatFromInt(prom_sync_ns)) / 1e6, @as(f64, @floatFromInt(prom_memcpy_ns)) / 1e6 });
        if (prof_on) std.debug.print("[qwen4exp-gprefill] routes={d:.1}ms prep={d:.1}ms hot={d:.1}ms upload={d:.1}ms compute={d:.1}ms wave={d:.1}ms | layer pre={d:.1}ms mix={d:.1}ms post={d:.1}ms ffn={d:.1}ms\n", .{ @as(f64, @floatFromInt(cgp_routes_ns)) / 1e6, @as(f64, @floatFromInt(cgp_prep_ns)) / 1e6, @as(f64, @floatFromInt(cgp_hot_ns)) / 1e6, @as(f64, @floatFromInt(cgp_up_ns)) / 1e6, @as(f64, @floatFromInt(cgp_comp_ns)) / 1e6, @as(f64, @floatFromInt(cgp_wave_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lpre_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lmix_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lpost_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lffn_ns)) / 1e6 });
        if (prof_on) std.debug.print("[qwen4exp-gprefill2] lin in={d:.1}ms st={d:.1}ms delta={d:.1}ms out={d:.1}ms | attn qkv={d:.1}ms kv={d:.1}ms core={d:.1}ms (sel={d:.1} idx={d:.1}) out={d:.1}ms | ffn dense={d:.1}ms expert={d:.1}ms | input={d:.1}ms\n", .{ @as(f64, @floatFromInt(cgp_lin_in_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lin_st_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lin_delta_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lin_out_ns)) / 1e6, @as(f64, @floatFromInt(cgp_attn_qkv_ns)) / 1e6, @as(f64, @floatFromInt(cgp_attn_kv_ns)) / 1e6, @as(f64, @floatFromInt(cgp_attn_core_ns)) / 1e6, @as(f64, @floatFromInt(cgp_sel_ns)) / 1e6, @as(f64, @floatFromInt(cgp_idx_ns)) / 1e6, @as(f64, @floatFromInt(cgp_attn_out_ns)) / 1e6, @as(f64, @floatFromInt(cgp_ffn_dense_ns)) / 1e6, @as(f64, @floatFromInt(cgp_ffn_expert_ns)) / 1e6, @as(f64, @floatFromInt(cgp_input_ns)) / 1e6 });
        var produced: usize = 0;
        var eos = false;
        while (produced < count) {
            const id = e.sampler.sample(logits, scratch);
            if (id == e.eos) {
                eos = true;
                break;
            }
            tokens[prompt.len + produced] = id;
            produced += 1;
            if (progress) |cb| cb(ctx, id);
            if (halt) |h| if (h.*) break;
            if (produced < count) {
                _ = step.reset(.retain_capacity);
                try e.forward(step.allocator(), state.layers, tokens[0 .. prompt.len + produced], state.ple_history, logits);
            }
        }
        const ms = @as(f64, @floatFromInt(mid.durationTo(std.Io.Clock.Timestamp.now(e.io, .awake)).raw.nanoseconds)) / 1e6;
        if (prof_on) {
            const dense_ms = @as(f64, @floatFromInt(prof_dense_ns)) / 1e6;
            const expert_ms = @as(f64, @floatFromInt(prof_expert_ns)) / 1e6;
            const gbs = if (prof_expert_ns != 0) @as(f64, @floatFromInt(prof_expert_bytes)) / @as(f64, @floatFromInt(prof_expert_ns)) else 0;
            const hc_ms = @as(f64, @floatFromInt(prof_hc_ns)) / 1e6;
            const hc_norm_ms = @as(f64, @floatFromInt(prof_hc_norm_ns)) / 1e6;
            const hc_gate_ms = @as(f64, @floatFromInt(prof_hc_gate_ns)) / 1e6;
            const mix_ms = @as(f64, @floatFromInt(prof_mixer_ns)) / 1e6;
            const ple_ms = @as(f64, @floatFromInt(prof_ple_ns)) / 1e6;
            const total_ns = @as(f64, @floatFromInt(prof_total_ns)) / 1e6;
            const gdn_ms = @as(f64, @floatFromInt(prof_gdn_ns)) / 1e6;
            const conv_ms = @as(f64, @floatFromInt(prof_conv_ns)) / 1e6;
            const head_ms = @as(f64, @floatFromInt(prof_gdn_head_ns)) / 1e6;
            const attn_ms = @as(f64, @floatFromInt(prof_attn_ns)) / 1e6;
            std.debug.print("[qwen4exp-prof] forwards={d} fwd_total={d:.1}ms dense={d:.1}ms expert={d:.1}ms ({d:.1} GB/s) hc={d:.1}ms (norm={d:.1} gate={d:.1}) mixer={d:.1}ms (gdn={d:.1} conv={d:.1} heads={d:.1} attn={d:.1}) ple={d:.1}ms other={d:.1}ms\n", .{ prof_tokens, total_ns, dense_ms, expert_ms, gbs, hc_ms, hc_norm_ms, hc_gate_ms, mix_ms, gdn_ms, conv_ms, head_ms, attn_ms, ple_ms, total_ns - dense_ms - expert_ms - hc_ms - mix_ms - ple_ms });
        }
        return .{
            .tokens = try a.dupe(u32, tokens[prompt.len..][0..produced]),
            .prefill_ms = @as(f64, @floatFromInt(start.durationTo(mid).raw.nanoseconds)) / 1e6,
            .decode_ms = ms,
            .ms_per_token = if (produced > 0) ms / @as(f64, @floatFromInt(produced)) else 0,
            .hit_eos = eos,
            .hit_context_limit = count < n and produced == count,
        };
    }
};
// 当前词元属于本窗口；仅前驱 EOS 截断更早历史，乘法按 uint64 回绕。
pub fn readPleRow(p: Ple, emb: []f32, indices: []usize, history: []const u32) void {
    hashRows(indices, history, p.eos, p.mul, p.sizes, p.offsets, p.per);
    for (indices, 0..) |id, h| {
        const row = emb[h * p.table.cols ..][0..p.table.cols];
        if (p.table.kind == .f8_e4m3) ops.wk_host_decode_e4m3fn(row.ptr, p.table.bytes[id * p.table.cols ..].ptr, ci(row.len), p.scale) else {
            p.table.row(row, id);
            if (p.scale != 1) ops.wk_host_scale_copy(row.ptr, row.ptr, ci(row.len), p.scale);
        }
    }
}
fn hashRows(out: []usize, history: []const u32, eos: u32, mul: []const u64, sizes: []const u64, offsets: []const u64, per: usize) void {
    var hash = @as(u64, history[history.len - 1]) *% mul[0];
    var cut = false;
    for (1..mul.len) |j| {
        const t = if (!cut and j < history.len) history[history.len - 1 - j] else eos;
        cut = t == eos;
        hash ^= @as(u64, t) *% mul[j];
        for ((j - 1) * per..j * per) |h| out[h] = @intCast(offsets[h] + hash % sizes[h]);
    }
}

/// 设备侧批量前向。主机只提供词嵌入、哈希表命中行和采样控制。
/// 投机草稿数上限（1..4）。MTP 启用时由环境变量指定，默认 3。
fn specDraftCount(e: *const Engine) usize {
    if (e.nextn == null) return 0;
    const env = @import("../process_env.zig").get("WUKONG_QWEN4_SPEC_DRAFTS") orelse "3";
    const parsed = std.fmt.parseInt(usize, env, 10) catch 3;
    return @min(@max(parsed, 1), 4);
}

const CudaGraph = struct {
    const rg = backend.row_graph;
    const G = rg.Graph;
    const V = rg.Vec;
    const max_batch = 32768;
    const short_prefill_limit = 256;
    const grouped_prefill_min = 512;
    const suffix_verify_rows: usize = 8;
    const max_suffix_match: usize = 64;

    /// 在已知上下文里找最长的重复后缀，同长度取最近的一次。
    /// 只返回当时已经出现的后续词元，实际生成仍由主干验证。
    fn suffixDraft(history: []const u32, min_match: usize, limit: usize, eos: u32) []const u32 {
        if (min_match == 0 or limit == 0 or history.len <= min_match) return &.{};
        const min_suffix = history[history.len - min_match ..];
        var best_len = min_match - 1;
        var best: []const u32 = &.{};
        var end = history.len - 1;
        while (end >= min_match) : (end -= 1) {
            if (!std.mem.eql(u32, min_suffix, history[end - min_match .. end])) continue;
            var len = min_match;
            const max_len = @min(end, max_suffix_match);
            while (len < max_len and history[end - len - 1] == history[history.len - len - 1]) : (len += 1) {}
            if (len <= best_len) continue;
            const continuation = history[end..][0..@min(limit, history.len - end)];
            const words = continuation[0 .. std.mem.indexOfScalar(u32, continuation, eos) orelse continuation.len];
            if (words.len == 0) continue;
            best_len = len;
            best = words;
            if (len == max_suffix_match) break;
        }
        return best;
    }

    fn prefillBatch(e: *Engine, prompt_len: usize) !usize {
        const limit = if (e.batch_k) |value|
            value
        else if (e.expertsOffloaded() and e.low_vram)
            // 小显存也要加宽到 2048：528 token 批次下每个专家平均只有约 16 条
            // 路由，64 槽面板 tile 只填满四分之一，而且 32K/64K 要重复上传
            // 数十次整层专家。2048 时均摊约 64 条路由正好填满面板 tile，同时
            // 把 chunk 数与专家上传量降到约 1/4～1/6；临时缓冲峰值已在
            // hybridExpertsBatch 中通过复用 cpu_dev 折叠。
            2048
        else if (e.expertsOffloaded())
            // 大批预填充：分组内核按专家复用权重，批宽越大每个专家被路由的行数
            // 越多、每块的专家权重上传次数越少。但与 Strata 对照默认保持
            // 8192 token/chunk，避免靠加宽 chunk 减少整模型 PCIe 重传次数。
            if (prompt_len >= 1024) @min(prompt_len, 8192) else 512
        else if (prompt_len >= 8192 and e.hc == 4 and e.d == 2048)
            rg.preferredLongBatch()
        else if (prompt_len < 2048)
            1024
        else blk: {
            // 大块预填充让同一专家在批内被更多路由复用，4K 提示从
            // 4×1024 提到单批 4096 实测 176 -> 260 tok/s。上限按剩余
            // 显存收缩，避免小显存机器把路由缓冲放大到 OOM。
            const per_token = @max(1, e.top * e.d * @sizeOf(f32) * 6);
            const free = e.availableVram();
            const reserve: usize = 2 << 30;
            const fit = if (free > reserve) (free - reserve) / per_token else 1024;
            break :blk @min(@min(prompt_len, 4096), @max(@as(usize, 1024), fit));
        };
        if (limit == 0 or limit > max_batch) return error.InvalidBatchSize;
        return @min(prompt_len, limit);
    }
    const Phase = enum { prompt, last, decode, verify, draft, catch_up, accepted_draft, restore };
    const Cache = struct { raw: V = &.{}, pool: V = &.{}, k: V = &.{}, v: V = &.{}, hist: V = &.{}, state: V = &.{}, before_hist: V = &.{}, before_state: V = &.{} };

    fn vec(g: *G, x: []const f32) !V {
        return g.upload(std.mem.sliceAsBytes(x));
    }
    fn uploadNorm(g: *G, h: HC) !HC {
        var w = h;
        w.norm = try vec(g, w.norm);
        return w;
    }
    fn uploadLayer(g: *G, src: Layer) !Layer {
        var w = src;
        w.pre = try uploadNorm(g, w.pre);
        w.post = try uploadNorm(g, w.post);
        w.shared_gate = try vec(g, w.shared_gate);
        switch (w.mixer) {
            .linear => |*l| {
                l.conv = try vec(g, l.conv);
                l.norm = try vec(g, l.norm);
                l.dt = try vec(g, l.dt);
                l.decay = try vec(g, l.decay);
            },
            .attn => |*at| {
                at.qn = try vec(g, at.qn);
                at.kn = try vec(g, at.kn);
                at.ikn = try vec(g, at.ikn);
                at.iqn = try vec(g, at.iqn);
            },
        }
        return w;
    }
    fn zero(g: *G, n: usize) !V {
        const v = try g.alloc(@max(n, 1));
        try g.clear(v);
        return v;
    }
    fn cache(g: *G, e: *Engine, w: Layer, cap: usize, snap_count: usize, batch: usize) !Cache {
        return switch (w.mixer) {
            .attn => |at| blk: {
                const n = (cap * backend.kvRowBytes(e.hd * e.kv, e.kt) + 3) / 4;
                const raw_rows = @min(cap, @max(batch, at.ratio));
                break :blk .{
                    .k = try g.alloc(n),
                    .v = try g.alloc(n),
                    .raw = if (cap > e.budget) try g.alloc(raw_rows * e.idim) else &.{},
                    .pool = if (cap > e.budget) try g.alloc(cap / at.ratio * e.idim) else &.{},
                };
            },
            .linear => blk: {
                const n = e.nv * e.dim * e.dim;
                const hist = (e.taps - 1) * (2 * e.nk + e.nv) * e.dim;
                break :blk .{
                    .state = try zero(g, n),
                    .hist = try zero(g, hist),
                    .before_state = if (snap_count != 0) try g.alloc(n) else &.{},
                    .before_hist = if (snap_count != 0) try g.alloc(@max(hist, 1)) else &.{},
                };
            },
        };
    }
    fn segment(g: *G, x: V, stride: usize, off: usize, n: usize) !V {
        const rows = x.len / stride;
        if (rows == 1 or n == stride) return x[off..][0 .. rows * n];
        const out = g.tmp(rows * n);
        try g.copyRows(out, n, x[off..], stride, n, rows);
        return out;
    }
    fn pair(g: *G, p: Pair, x: V) ![2]V {
        if (p.b) |second| return g.projections(2, .{ p.a, second }, .{ x, x });
        return g.projSegments(p.a, x, p.a.rows, p.split);
    }
    const ShortExpertUpload = struct {
        stream: ?*anyopaque = null,
        ready: ?*anyopaque = null,

        fn init() !ShortExpertUpload {
            var result: ShortExpertUpload = .{};
            if (cudaStreamCreateWithFlags(&result.stream, 1) != 0) return error.CudaStreamCreateFailed;
            errdefer _ = cudaStreamDestroy(result.stream);
            if (cudaEventCreateWithFlags(&result.ready, 2) != 0) return error.CudaEventCreateFailed;
            return result;
        }

        fn deinit(upload: ShortExpertUpload) void {
            _ = cudaStreamSynchronize(upload.stream);
            _ = cudaEventDestroy(upload.ready);
            _ = cudaStreamDestroy(upload.stream);
        }

        fn put(upload: ShortExpertUpload, dst: [*]u8, src: []const u8) !void {
            if (cudaMemcpyAsync(dst, src.ptr, src.len, 1, upload.stream) != 0) return error.CudaExpertUploadFailed;
        }

        fn waitOnGraph(upload: ShortExpertUpload, g: *G) !void {
            if (cudaEventRecord(upload.ready, upload.stream) != 0 or cudaStreamWaitEvent(g.rawStream(), upload.ready, 0) != 0)
                return error.CudaExpertUploadFailed;
        }
    };

    const ShortExpertBuffers = struct {
        routes: []c_int,
        ids: []c_int,
        positions: []u32,
        cpu_positions: []u32,
        cpu_values: []f32,

        fn init(count: usize, width: usize) !ShortExpertBuffers {
            var memory: ?*anyopaque = null;
            if (cudaHostAlloc(&memory, count * (width + 4) * @sizeOf(u32), 0) != 0)
                return error.CudaExpertBuffersFailed;
            const data: [*]u32 = @ptrCast(@alignCast(memory orelse return error.CudaExpertBuffersFailed));
            return .{
                .routes = @as([*]c_int, @ptrCast(data))[0..count],
                .ids = @as([*]c_int, @ptrCast(data + count))[0..count],
                .positions = (data + 2 * count)[0..count],
                .cpu_positions = (data + 3 * count)[0..count],
                .cpu_values = @as([*]f32, @ptrCast(data + 4 * count))[0 .. count * width],
            };
        }

        fn deinit(buffers: ShortExpertBuffers, g: *G) void {
            g.sync() catch {};
            _ = cudaFreeHost(buffers.routes.ptr);
        }
    };

    /// 预填充分批时的双缓冲上传通道：计算流按半区消费波次时，拷贝流同时
    /// 把下一波专家装进另一半，把 PCIe 传输与 GPU 计算重叠起来。
    const WaveUpload = struct {
        stream: ?*anyopaque = null,
        copied: [2]?*anyopaque = .{ null, null },
        done: [2]?*anyopaque = .{ null, null },

        fn init() !WaveUpload {
            var u: WaveUpload = .{};
            if (cudaStreamCreateWithFlags(&u.stream, 1) != 0) return error.CudaStreamCreateFailed;
            errdefer _ = cudaStreamDestroy(u.stream);
            for (&u.copied) |*ev| if (cudaEventCreateWithFlags(ev, 2) != 0) return error.CudaEventCreateFailed;
            for (&u.done) |*ev| if (cudaEventCreateWithFlags(ev, 2) != 0) return error.CudaEventCreateFailed;
            return u;
        }
        fn deinit(u: WaveUpload) void {
            if (u.stream != null) _ = cudaStreamSynchronize(u.stream);
            for (u.copied) |ev| {
                if (ev != null) _ = cudaEventDestroy(ev);
            }
            for (u.done) |ev| {
                if (ev != null) _ = cudaEventDestroy(ev);
            }
            if (u.stream != null) _ = cudaStreamDestroy(u.stream);
        }
    };

    /// 会话内复用的单线程任务执行器：批量预填充每层都要把 CPU 冷专家与
    /// GPU 热专家重叠，避免每层反复创建线程。
    const SessionWorker = struct {
        io: std.Io,
        mutex: std.Io.Mutex = .init,
        work_cond: std.Io.Condition = .init,
        done_cond: std.Io.Condition = .init,
        ctx: *anyopaque = undefined,
        task: ?*const fn (*anyopaque) void = null,
        busy: bool = false,
        stop: bool = false,
        thread: ?std.Thread = null,

        fn threadMain(w: *SessionWorker) void {
            w.mutex.lockUncancelable(w.io);
            while (true) {
                while (w.task == null and !w.stop) w.work_cond.waitUncancelable(w.io, &w.mutex);
                if (w.stop) {
                    w.mutex.unlock(w.io);
                    return;
                }
                const task = w.task.?;
                const ctx = w.ctx;
                w.task = null;
                w.mutex.unlock(w.io);
                task(ctx);
                w.mutex.lockUncancelable(w.io);
                w.busy = false;
                w.done_cond.signal(w.io);
            }
        }

        fn submit(w: *SessionWorker, ctx: *anyopaque, task: *const fn (*anyopaque) void) bool {
            if (w.thread == null) {
                w.thread = std.Thread.spawn(.{}, threadMain, .{w}) catch return false;
            }
            w.mutex.lockUncancelable(w.io);
            defer w.mutex.unlock(w.io);
            if (w.busy) return false;
            w.ctx = ctx;
            w.task = task;
            w.busy = true;
            w.work_cond.signal(w.io);
            return true;
        }

        fn wait(w: *SessionWorker) void {
            w.mutex.lockUncancelable(w.io);
            defer w.mutex.unlock(w.io);
            while (w.busy) w.done_cond.waitUncancelable(w.io, &w.mutex);
        }

        fn deinit(w: *SessionWorker) void {
            if (w.thread) |thread| {
                w.mutex.lockUncancelable(w.io);
                w.stop = true;
                w.work_cond.signal(w.io);
                w.mutex.unlock(w.io);
                thread.join();
                w.thread = null;
            }
        }
    };

    const DensePlan = struct {
        x: V,
        shared: V,
        shared_gate: V,
        gates: V,
        ids: V,
        weights: V,
        end_cursor: usize,
    };
    const SharedDense = struct { shared: V, shared_gate: V };
    const RouterDense = struct { x: V, gates: V, ids: V, weights: V };

    fn adaptCopyTask(raw: *anyopaque) void {
        const s: *Session = @ptrCast(@alignCast(raw));
        s.runAdaptCopies();
    }
    const Session = struct {
        e: *Engine,
        layers: []Layer,
        caches: []Cache,
        final: HC,
        ple: ?Ple,
        nextn: @FieldType(Engine, "nextn"),
        draft_cache: Cache,
        embeddings: V,
        tok_map: V,
        packed_inputs: V = &.{},
        ple_rows: V,
        ple_hist: V,
        ple_before: V,
        hidden: V,
        shifted_hidden: V,
        outputs: V,
        fixture_logits: V = &.{},
        host_logits: []f32,
        sample_work: []f32,
        /// 单行解码用的锁页主机缓冲：路由、输入、两路输出与掩码。
        pin_routes: ?[]c_int = null,
        pin_inputs: ?[]f32 = null,
        pin_result: ?[]f32 = null,
        pin_cpu: ?[]f32 = null,
        pin_mask: ?[]u32 = null,
        pin_slots: ?[]c_int = null,
        pin_stage_ids: ?[]c_int = null,
        pin_stage_pos: ?[]u32 = null,
        /// 路由元数据打包缓冲（[槽号][位置]），一次 H2D 代替三次小拷贝。
        pin_meta: ?[]u32 = null,
        /// 多行预填充的主机输入缓冲（锁页），每批一次 D2H。
        pin_batch: ?[]f32 = null,
        /// 预填充波次专家整波次的锁页暂存（stage_slots 个槽）：先用主机线程池
        /// 并行拷入，再逐矩阵异步 DMA，避免主线程逐专家串行 memcpy。
        wave_pin: ?[]u8 = null,
        wave_event: ?*anyopaque = null,
        short_upload: ?ShortExpertUpload = null,
        short_buffers: ?ShortExpertBuffers = null,
        short_prefill: bool = false,
        short_cpu_scratch: ?std.heap.ArenaAllocator = null,
        short_route_scratch: ?std.heap.ArenaAllocator = null,
        /// 每层专家执行复用的主机临时区，避免每 token/层走 page_allocator。
        expert_arena: std.heap.ArenaAllocator,
        worker: SessionWorker,
        wave_upload: ?CudaGraph.WaveUpload = null,
        chunk_pos_host: []c_int = &.{},
        /// 未锁页层的延迟换入请求：由后台线程完成锁页拷贝并排入拷贝流。
        adapt_requests: [16]AdaptSwapReq = undefined,
        adapt_request_count: usize = 0,
        adapt_job_submitted: bool = false,
        adapt_copy_stream: ?*anyopaque = null,
        adapt_ring_cursor: usize = 0,
        cap: usize,
        rows: usize = 1,
        phase: Phase = .prompt,
        position: usize = 0,
        pending_token: ?u32 = null,
        pending_token_row: usize = 0,
        stage_count: usize = 0,
        stage_bytes: usize = 0,
        stage_ns: u64 = 0,
        pool_end: ?usize = null,
        /// 层优先分组预填充：组内分块残留、设备控制块与当前分块偏移。
        group_active: bool = false,
        group_res: V = &.{},
        group_ctl: V = &.{},
        group_super_ctl: V = &.{},
        group_orig_ctl: V = &.{},
        group_ctl_stride: usize = 0,
        group_base_rows: usize = 0,
        group_chunk_idx: usize = 0,
        group_super: usize = 1,
        group_attn_stride: usize = 0,
        attn_pos_dev: V = &.{},
        /// 分组 MTP 追赶：超块的 shifted hidden 直接取 group_res 的前一行，
        /// 首行用 catchup_prev（上一组末行），避免拷贝整块隐藏状态。
        catchup_src: V = &.{},
        catchup_tail: V = &.{},
        catchup_prev: V = &.{},
        prefill_row_off: usize = 0,
        /// 分组内每条流只在首块等待本层预取、在末块记录释放并预取后两层。
        group_pf_first: bool = true,
        group_pf_last: bool = true,
        slots: [][std.enums.values(Phase).len]rg.Slot,
        // ---- 多卡流水线 stage 视图 ----
        pipe_begin: usize = 0,
        pipe_idx: usize = 0,
        pipe_count: usize = 1,
        pipe_mode: bool = false,
        /// 该 stage 是否启用 MTP 草稿（仅末 stage 且整条流水线就绪）。
        mtp_on: bool = false,
        hidden_in: V = &.{},
        hidden_out: V = &.{},
        /// 末 stage 的末行 logits 持久缓冲（采样前写入，测试可读回）。
        staged_logits: V = &.{},
        /// 解码期按层录制的稠密前缀图，避免每 token 重发每层数十个小 kernel。
        dense_enabled: bool = false,
        dense_base: usize = 0,
        dense_exec: []?*anyopaque = &.{},
        dense_shared: []?*anyopaque = &.{},
        dense_plan: []DensePlan = &.{},
        /// MTP 验证批的稠密前缀与共享专家图，按行数（2..max_verify_rows）分块，
        /// 每层一组，与单词元 decode 图分开。
        vdense_base: usize = 0,
        vdense_exec: []?*anyopaque = &.{},
        vdense_shared: []?*anyopaque = &.{},
        vdense_plan: []DensePlan = &.{},
        dense_slots: usize = 0,
        vdense_rows: usize = 0,
        /// 投机草稿数（1..4）与最大验证行数（草稿数 + 锚点）。
        spec_drafts: usize = 1,
        max_verify_rows: usize = 2,
        /// 草稿链第二步起的隐藏输入，以及当前草稿是否读取它。
        draft_h: V = &.{},
        draft_chain: bool = false,
        pending_shared_exec: ?*anyopaque = null,
        fn plainTemperature(e: *const Engine) bool {
            return e.sampler.top_k == 0 and (e.sampler.top_p <= 0 or e.sampler.top_p >= 1);
        }

        fn init(e: *Engine, a: A, g: *G, cap: usize, batch: usize) !Session {
            return initRange(e, a, g, cap, batch, 0, e.layers.len);
        }
        fn initRange(e: *Engine, a: A, g: *G, cap: usize, batch: usize, begin: usize, end: usize) !Session {
            const suffix = e.suffix_ngram != 0 and e.sampler.temperature <= 0;
            const spec_drafts: usize = if (e.nextn != null) specDraftCount(e) else 0;
            const max_verify_rows: usize = if (spec_drafts != 0) spec_drafts + 1 else 2;
            const capacity = @max(batch, if (spec_drafts != 0) max_verify_rows else if (suffix) suffix_verify_rows else 2);
            // 单行解码与多行验证共用锁页小缓冲：验证一次有 rows*top 条路由，
            // 不能按批宽分配（batch=2048 时会把锁页区放大到数百 MiB）。
            const pin_rows = if (e.nextn != null) @min(capacity, max_verify_rows) else @min(capacity, @as(usize, 2));
            const counts = pin_rows * e.top;
            // 只有第 0 行快照：任何部分接受都退回“只推进锚点”，故不必为每个
            // 草稿行额外保存状态矩阵。
            const snap_layers: usize = 1;
            var pin_routes: ?[]c_int = null;
            var pin_inputs: ?[]f32 = null;
            var pin_result: ?[]f32 = null;
            var pin_cpu: ?[]f32 = null;
            var pin_mask: ?[]u32 = null;
            var pin_slots: ?[]c_int = null;
            var pin_stage_ids: ?[]c_int = null;
            var pin_stage_pos: ?[]u32 = null;
            var pin_meta: ?[]u32 = null;
            var pin_batch: ?[]f32 = null;
            var wave_pin: ?[]u8 = null;
            var wave_event: ?*anyopaque = null;
            errdefer releasePinned(pin_routes, pin_batch);
            errdefer if (wave_pin) |p| {
                _ = cudaFreeHost(p.ptr);
            };
            errdefer if (wave_event) |ev| {
                _ = cudaEventDestroy(ev);
            };
            if (backend.cuda_built and e.expertsOffloaded() and e.stage_slots != 0 and e.stage_slot_bytes != 0) {
                const bytes = std.math.mul(usize, e.stage_slots, e.stage_slot_bytes) catch 0;
                var ptr: ?*anyopaque = null;
                if (bytes != 0 and cudaHostAlloc(&ptr, bytes, 0) == 0 and ptr != null) {
                    wave_pin = @as([*]u8, @ptrCast(ptr.?))[0..bytes];
                    if (cudaEventCreateWithFlags(&wave_event, 2) != 0) wave_event = null;
                }
            }
            if (backend.cuda_built and e.expertsOffloaded()) {
                const d = e.d;
                var batch_ptr: ?*anyopaque = null;
                if (cudaHostAlloc(&batch_ptr, capacity * d * 4, 0) == 0 and batch_ptr != null)
                    pin_batch = @as([*]f32, @ptrCast(@alignCast(batch_ptr.?)))[0 .. capacity * d];
                const bytes = (counts + d + counts * d * 3 + counts + counts + counts + counts + 2 * counts) * 4;
                var ptr: ?*anyopaque = null;
                if (cudaHostAlloc(&ptr, bytes, 2) == 0 and ptr != null) {
                    const raw: [*]u8 = @ptrCast(ptr.?);
                    var off: usize = 0;
                    pin_routes = @as([*]c_int, @ptrCast(@alignCast(raw + off)))[0..counts];
                    off += counts * 4;
                    pin_inputs = @as([*]f32, @ptrCast(@alignCast(raw + off)))[0..d];
                    off += d * 4;
                    pin_result = @as([*]f32, @ptrCast(@alignCast(raw + off)))[0 .. counts * d];
                    off += counts * d * 4;
                    pin_cpu = @as([*]f32, @ptrCast(@alignCast(raw + off)))[0 .. counts * d * 2];
                    off += counts * d * 2 * 4;
                    pin_mask = @as([*]u32, @ptrCast(@alignCast(raw + off)))[0..counts];
                    off += counts * 4;
                    pin_slots = @as([*]c_int, @ptrCast(@alignCast(raw + off)))[0..counts];
                    off += counts * 4;
                    pin_stage_ids = @as([*]c_int, @ptrCast(@alignCast(raw + off)))[0..counts];
                    off += counts * 4;
                    pin_stage_pos = @as([*]u32, @ptrCast(@alignCast(raw + off)))[0..counts];
                    off += counts * 4;
                    pin_meta = @as([*]u32, @ptrCast(@alignCast(raw + off)))[0 .. counts * 2];
                    off += counts * 2 * 4;
                    std.debug.assert(off == bytes);
                }
            }
            const slots = try a.alloc([std.enums.values(Phase).len]rg.Slot, capacity);
            @memset(slots, @splat(.{}));
            const dense_enabled = backend.cuda_built and e.o == .cuda and e.expertsOffloaded() and
                e.suffix_ngram == 0 and
                !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_DENSE_GRAPH") orelse "1", "0");
            const range_len = end - begin;
            // MTP 草稿层只挂在覆盖末层的 stage 上（单设备路径 end == e.layers.len）。
            var nextn = if (end == e.layers.len) e.nextn else null;
            // 末尾多留一格给 NextN/MTP 草稿层复用同一套稠密前缀图机制。
            const dense_slots = range_len + @intFromBool(nextn != null);
            const dense_exec = try a.alloc(?*anyopaque, dense_slots);
            @memset(dense_exec, null);
            const dense_shared = try a.alloc(?*anyopaque, dense_slots);
            @memset(dense_shared, null);
            const dense_plan = try a.alloc(DensePlan, dense_slots);
            const vdense_rows = if (nextn != null) max_verify_rows - 1 else 1;
            const vdense_len = vdense_rows * dense_slots;
            const vdense_exec = try a.alloc(?*anyopaque, vdense_len);
            @memset(vdense_exec, null);
            const vdense_shared = try a.alloc(?*anyopaque, vdense_len);
            @memset(vdense_shared, null);
            const vdense_plan = try a.alloc(DensePlan, vdense_len);
            const verify_snaps: usize = if (e.nextn != null or suffix) snap_layers else 0;
            const layers = try a.alloc(Layer, range_len);
            const caches = try a.alloc(Cache, range_len);
            for (e.layers[begin..end], layers, caches) |src, *w, *c| {
                w.* = try uploadLayer(g, src);
                c.* = try cache(g, e, src, cap, verify_snaps, batch);
            }
            var dc = Cache{};
            if (nextn) |*m| {
                m.layer = try uploadLayer(g, m.layer);
                dc = try cache(g, e, m.layer, cap, 0, batch);
                m.final = try uploadNorm(g, m.final);
                m.hnorm = try vec(g, m.hnorm);
                m.enorm = try vec(g, m.enorm);
            }
            var ple = e.ple;
            var ph: V = &.{};
            var backup: V = &.{};
            if (ple) |*p| {
                p.kn = try vec(g, p.kn);
                p.qn = try vec(g, p.qn);
                p.cn = try vec(g, p.cn);
                p.conv = try vec(g, p.conv);
                ph = try zero(g, (p.taps - 1) * p.mul.len * e.d * e.hc);
                if (e.nextn != null or suffix) backup = try g.alloc(ph.len);
            }
            // 前驱行紧接本批主干输出。草稿的右移输入可直接取同一缓冲区的前 n 行。
            const wide = e.d * e.hc;
            const history: V = if (nextn != null) try g.alloc((capacity + 1) * wide) else &.{};
            if (nextn != null) try g.clear(history[0..wide]);
            const host_vocab = if (e.sampler.temperature > 0 and !plainTemperature(e)) e.head.rows else 0;
            const tok_map: V = if (backend.cuda_built and e.o == .cuda and e.expertsOffloaded()) blk: {
                const count = capacity * e.top;
                const v = try g.alloc(count);
                const tmp = try a.alloc(u32, count);
                for (0..count) |i| tmp[i] = @intCast(i / e.top);
                try g.put(v, std.mem.sliceAsBytes(tmp));
                break :blk v;
            } else &.{};
            const out_rows = if (e.nextn != null) max_verify_rows else if (suffix) suffix_verify_rows else 2;
            const outputs_len = @max(@max(out_rows * 3, out_rows), out_rows * host_vocab);
            return .{
                .e = e,
                .layers = layers,
                .caches = caches,
                .final = try uploadNorm(g, e.final),
                .ple = ple,
                .nextn = nextn,
                .draft_cache = dc,
                .slots = slots,
                .embeddings = try g.alloc(capacity * e.d),
                .tok_map = tok_map,
                .ple_rows = try g.alloc(capacity * e.d),
                .ple_hist = ph,
                .ple_before = backup,
                .hidden = if (nextn != null) history[wide..] else &.{},
                .shifted_hidden = if (nextn != null) history[0 .. capacity * wide] else &.{},
                .outputs = try g.alloc(outputs_len),
                .dense_slots = dense_slots,
                .vdense_rows = vdense_rows,
                .spec_drafts = spec_drafts,
                .max_verify_rows = max_verify_rows,
                .draft_h = if (nextn != null) try g.alloc(wide) else &.{},
                .host_logits = try a.alloc(f32, host_vocab),
                .sample_work = try a.alloc(f32, host_vocab),
                .pin_routes = pin_routes,
                .pin_inputs = pin_inputs,
                .pin_result = pin_result,
                .pin_cpu = pin_cpu,
                .pin_mask = pin_mask,
                .pin_slots = pin_slots,
                .pin_stage_ids = pin_stage_ids,
                .pin_stage_pos = pin_stage_pos,
                .pin_meta = pin_meta,
                .dense_enabled = dense_enabled,
                .dense_exec = dense_exec,
                .dense_shared = dense_shared,
                .dense_plan = dense_plan,
                .vdense_exec = vdense_exec,
                .vdense_shared = vdense_shared,
                .vdense_plan = vdense_plan,
                .pin_batch = pin_batch,
                .wave_upload = if (backend.cuda_built and e.expertsOffloaded()) CudaGraph.WaveUpload.init() catch null else null,
                .chunk_pos_host = if (backend.cuda_built) try a.alloc(c_int, cap / 512 + 4) else &.{},
                .wave_pin = wave_pin,
                .wave_event = wave_event,
                .expert_arena = .init(std.heap.page_allocator),
                .worker = .{ .io = e.io },
                .adapt_copy_stream = g.copyStream(),
                .pipe_begin = begin,
                .cap = cap,
            };
        }
        fn releasePinned(routes: ?[]c_int, batch: ?[]f32) void {
            if (routes) |r| _ = cudaFreeHost(r.ptr);
            if (batch) |b| _ = cudaFreeHost(b.ptr);
        }

        fn deinit(s: *Session, g: *G) void {
            s.worker.deinit();
            g.sync() catch {};
            if (s.wave_upload) |wu| wu.deinit();
            s.expert_arena.deinit();
            if (s.pin_routes != null or s.pin_batch != null)
                releasePinned(s.pin_routes, s.pin_batch);
            if (s.wave_pin) |p| _ = cudaFreeHost(p.ptr);
            if (s.wave_event) |ev| _ = cudaEventDestroy(ev);
        }

        /// 后台线程执行未锁页专家的换入：并行主线程继续 CPU 冷专家计算。
        fn runAdaptCopies(s: *Session) void {
            const e = s.e;
            const ec = e.cache orelse return;
            const stream = s.adapt_copy_stream orelse return;
            const sb = e.stage_slot_bytes;
            for (s.adapt_requests[0..s.adapt_request_count]) |req| {
                const layer_id: usize = req.layer_id;
                if (layer_id >= e.cacheLayerCount()) continue;
                const c = &ec.layers[layer_id];
                const w = e.cacheLayerAt(layer_id);
                const up = w.experts.b orelse continue;
                const gp = planeBytes(w.experts.a);
                const ub = planeBytes(up);
                const dp = planeBytes(w.down);
                const expert: usize = req.expert;
                const slot: usize = req.slot;
                if (e.expertLayerPinned(w)) {
                    // 锁页权重直接由拷贝流 DMA，不做主机拷贝。
                    if (cudaMemcpyAsync(c.gate.device.? + slot * gp, w.experts.a.bytes[expert * gp ..].ptr, gp, 1, stream) != 0 or
                        cudaMemcpyAsync(c.up.?.device.? + slot * ub, up.bytes[expert * ub ..].ptr, ub, 1, stream) != 0 or
                        cudaMemcpyAsync(c.down.device.? + slot * dp, w.down.bytes[expert * dp ..].ptr, dp, 1, stream) != 0)
                    {
                        continue;
                    }
                    continue;
                }
                const pin = e.stage_pin orelse continue;
                if (sb == 0 or pin.len < 8 * sb or gp + ub + dp > sb) continue;
                const idx = s.adapt_ring_cursor;
                if (e.stage_pin_events[idx]) |ev| {
                    if (cudaEventQuery(ev) != 0) _ = cudaEventSynchronize(ev);
                }
                s.adapt_ring_cursor = (idx + 1) % 8;
                const at = idx * sb;
                @memcpy(pin[at..][0..gp], w.experts.a.bytes[expert * gp ..][0..gp]);
                @memcpy(pin[at + gp ..][0..ub], up.bytes[expert * ub ..][0..ub]);
                @memcpy(pin[at + gp + ub ..][0..dp], w.down.bytes[expert * dp ..][0..dp]);
                if (cudaMemcpyAsync(c.gate.device.? + slot * gp, pin[at..].ptr, gp, 1, stream) != 0 or
                    cudaMemcpyAsync(c.up.?.device.? + slot * ub, pin[at + gp ..].ptr, ub, 1, stream) != 0 or
                    cudaMemcpyAsync(c.down.device.? + slot * dp, pin[at + gp + ub ..].ptr, dp, 1, stream) != 0)
                {
                    continue;
                }
                if (e.stage_pin_events[idx]) |ev| _ = cudaEventRecord(ev, stream);
            }
        }
        /// 预填充结束后把全部稠密 q8_0 权重原地重排成紧凑布局（供解码/草稿复用）。
        fn warmQ8Pack(s: *Session, g: *G) !void {
            const Warm = struct {
                fn hc(g2: *G, h: HC) !void {
                    try g2.packQ8InPlace(h.down.a);
                    if (h.down.b) |b| try g2.packQ8InPlace(b);
                    try g2.packQ8InPlace(h.up);
                }
                fn layer(g2: *G, w: Layer) !void {
                    try hc(g2, w.pre);
                    try hc(g2, w.post);
                    switch (w.mixer) {
                        .linear => |l| {
                            try g2.packQ8InPlace(l.qkvz.a);
                            if (l.qkvz.b) |b| try g2.packQ8InPlace(b);
                            try g2.packQ6KSoA(l.qkvz.a);
                            if (l.qkvz.b) |b| try g2.packQ6KSoA(b);
                            try g2.packQ8InPlace(l.ba.a);
                            if (l.ba.b) |b| try g2.packQ8InPlace(b);
                            try g2.packQ8InPlace(l.out);
                        },
                        .attn => |at| {
                            try g2.packQ8InPlace(at.q);
                            try g2.packQ8InPlace(at.k);
                            try g2.packQ8InPlace(at.v);
                            try g2.packQ8InPlace(at.out);
                        },
                    }
                    try g2.packQ8InPlace(w.sg);
                    try g2.packQ8InPlace(w.su);
                    try g2.packQ8InPlace(w.sd);
                }
            };
            for (s.layers) |w| try Warm.layer(g, w);
            // 末层 output_hc 的 up 矩阵在 projectedSigmoidMean 里直接按原始
            // q8_0 布局读取（cols=256 的 wk_project_q8_gate_mean），不能原地
            // 重排；它只有 ~4 MiB，跳过不影响显存预算。
            if (s.nextn) |m| try Warm.layer(g, m.layer);
            try g.packQ6KSoA(s.e.head);
            try g.sync();
        }
        /// 上一轮 generate 做过原地重排时，从主机映射恢复原始 q8_0 布局供本轮预填充使用。
        fn restoreRawQ8Pack(s: *Session, g: *G) !void {
            const Restore = struct {
                fn hc(g2: *G, h: HC) !void {
                    try g2.restoreRawQ8(h.down.a);
                    if (h.down.b) |b| try g2.restoreRawQ8(b);
                    try g2.restoreRawQ8(h.up);
                }
                fn layer(g2: *G, w: Layer) !void {
                    try hc(g2, w.pre);
                    try hc(g2, w.post);
                    switch (w.mixer) {
                        .linear => |l| {
                            try g2.restoreRawQ8(l.qkvz.a);
                            if (l.qkvz.b) |b| try g2.restoreRawQ8(b);
                            try g2.restoreRawQ6K(l.qkvz.a);
                            if (l.qkvz.b) |b| try g2.restoreRawQ6K(b);
                            try g2.restoreRawQ8(l.ba.a);
                            if (l.ba.b) |b| try g2.restoreRawQ8(b);
                            try g2.restoreRawQ8(l.out);
                        },
                        .attn => |at| {
                            try g2.restoreRawQ8(at.q);
                            try g2.restoreRawQ8(at.k);
                            try g2.restoreRawQ8(at.v);
                            try g2.restoreRawQ8(at.out);
                        },
                    }
                    try g2.restoreRawQ8(w.sg);
                    try g2.restoreRawQ8(w.su);
                    try g2.restoreRawQ8(w.sd);
                }
            };
            for (s.layers) |w| try Restore.layer(g, w);
            if (s.nextn) |m| try Restore.layer(g, m.layer);
            try g.restoreRawQ6K(s.e.head);
            try g.sync();
        }

        fn norm(s: *Session, g: *G, x: V, w: []const f32, d: usize) !V {
            const y = g.tmp(x.len);
            try g.streamNorm(y, x, w, d, s.e.eps);
            return y;
        }
        fn mix(s: *Session, g: *G, h: HC, res: V) ![2]V {
            const e = s.e;
            const scale = 1 / @as(f32, @floatFromInt(e.hc));
            const rows = res.len / (e.hc * e.d);
            const inject_ok = if (h.down.b) |inj| inj.kind == .f32 and inj.rows == e.hc and inj.rows <= 4 and inj.cols == h.down.a.cols else true;
            if (inject_ok and g.canProjectNorm(h.down.a, h.up, rows, e.d, e.hc)) {
                const inverse = g.tmp(rows * e.hc);
                const np = try g.projectNormParts(h.down.a, res, h.norm, inverse, e.eps);
                const projection = np.proj;
                const parts = try g.scaledSiluSplit(projection, h.down.a.rows, h.down.split, scale);
                const inj_out = if (h.down.b) |inj| blk: {
                    const outv = g.tmp(rows * e.hc);
                    try g.hcInjectNormBf16(np.normed, inj, outv, rows, e.hc, e.d);
                    break :blk outv;
                } else parts[1];
                return .{ try g.fusedGateNorm(h.up, parts[0], np.normed, e.d, e.hc), inj_out };
            }
            const packed_fused = h.down.b == null and rows <= 2 and h.down.a.kind == .q8_0 and h.up.kind == .q8_0 and
                h.down.split == 256 and h.down.a.rows == h.down.split + e.hc and
                h.down.a.cols == e.hc * e.d and h.up.cols == h.down.split and h.up.rows == e.hc * e.d;
            if (packed_fused and e.d == 2048 and g.canPackQ8(h.down.a)) {
                const nq = try g.streamNormQ8(res, h.norm, e.d, e.eps);
                const xn = nq.xn;
                const projection = (try g.projQ8PackedPretok(h.down.a, nq.q, h.down.a.cols, rows)) orelse
                    try g.proj(h.down.a, xn, h.down.a.rows);
                const silu = try g.scaledSiluQ8(projection, h.down.a.rows, h.down.split, scale);
                return .{ try g.projectedSigmoidMeanQ8(h.up, silu.q, xn, e.d, rows), silu.tail };
            }
            const xn = try s.norm(g, res, h.norm, e.d);
            if (packed_fused) {
                const projection = try g.proj(h.down.a, xn, h.down.a.rows);
                const silu = try g.scaledSiluQ8(projection, h.down.a.rows, h.down.split, scale);
                return .{ try g.projectedSigmoidMeanQ8(h.up, silu.q, xn, e.d, rows), silu.tail };
            }
            const p = if (h.down.b != null) blk: {
                const parts = try pair(g, h.down, xn);
                _ = try g.scaledSiluSplit(parts[0], h.down.split, h.down.split, scale);
                break :blk parts;
            } else try g.scaledSiluSplit(try g.proj(h.down.a, xn, h.down.a.rows), h.down.a.rows, h.down.split, scale);
            return .{ try g.projectedSigmoidMean(h.up, p[0], xn, e.d, e.hc), p[1] };
        }
        fn mixInject(s: *Session, g: *G, h: HC, res: V, y: V, gate: V) !struct { x: V, inject: V } {
            const e = s.e;
            const scale = 1 / @as(f32, @floatFromInt(e.hc));
            const rows = res.len / (e.hc * e.d);
            const packed_fused = h.down.b == null and rows <= 2 and h.down.a.kind == .q8_0 and h.up.kind == .q8_0 and
                h.down.split == 256 and h.down.a.rows == h.down.split + e.hc and
                h.down.a.cols == e.hc * e.d and h.up.cols == h.down.split and h.up.rows == e.hc * e.d;
            if (packed_fused and e.d == 2048 and g.canPackQ8(h.down.a)) {
                const nq = try g.streamNormQ8Inject(res, y, gate, h.norm, e.hc, e.eps, scale, 2);
                const xn = nq.xn;
                const projection = (try g.projQ8PackedPretok(h.down.a, nq.q, h.down.a.cols, rows)) orelse
                    try g.proj(h.down.a, xn, h.down.a.rows);
                const silu = try g.scaledSiluQ8(projection, h.down.a.rows, h.down.split, scale);
                return .{ .x = try g.projectedSigmoidMeanQ8(h.up, silu.q, xn, e.d, rows), .inject = silu.tail };
            }
            try s.inject(g, res, y, gate);
            const r = try s.mix(g, h, res);
            return .{ .x = r[0], .inject = r[1] };
        }
        fn inject(s: *Session, g: *G, res: V, x: V, gate: V) !void {
            try g.gatedAdd(res, x, gate, s.e.d, s.e.hc, 1 / @as(f32, @floatFromInt(s.e.hc)), 2);
        }
        fn conv(s: *Session, g: *G, x: V, hist: V, before: V, w: []const f32, width: usize, taps: usize, dil: usize) !V {
            if (s.phase == .verify) {
                // 多行验证统一一次算完；只保存第 0 行之后的快照，足够锚点回退。
                if (s.rows >= 2 and x.len == s.rows * width and hist.len != 0 and before.len >= hist.len) {
                    try g.dilatedConvVerify(x, hist, before, null, w, width, taps, dil, s.rows, false);
                    return x;
                }
                _ = try g.dilatedConv(x[0..width], hist, w, width, taps, dil, 0);
                try g.copy(before, hist);
                _ = try g.dilatedConv(x[width..], hist, w, width, taps, dil, 1);
                return x;
            }
            return g.dilatedConv(x, hist, w, width, taps, dil, 0);
        }
        fn embedLayer(s: *Session, g: *G, p: Ple, res: V) !void {
            const e = s.e;
            const x = s.ple_rows[s.prefill_row_off * e.d ..][0 .. s.rows * e.d];
            const k, const v = try g.projections(2, .{ p.key, p.value }, .{ x, x });
            const gate = try g.signedDotGate(try s.norm(g, res, p.qn, e.d), try s.norm(g, k, p.kn, e.d), v, e.d, e.hc);
            const cn = try s.norm(g, gate, p.cn, e.d);
            const convolved = try s.conv(g, cn, s.ple_hist, s.ple_before, p.conv, e.d * e.hc, p.taps, p.mul.len);
            try g.add(gate, convolved);
            try g.add(res, gate);
        }
        fn linear(s: *Session, g: *G, l: Linear, c: Cache, x: V) !V {
            const e = s.e;
            const n = e.nk * e.dim;
            const v = e.nv * e.dim;
            const width = 2 * n + v;
            const lp = prof_on and g.isRecording() and s.rows > 1 and @import("../process_env.zig").get("WUKONG_QWEN4_PPROF") != null;
            var lt: u64 = if (lp) nowNs() else 0;
            const qz = try pair(g, l.qkvz, x);
            const ba = try pair(g, l.ba, x);
            if (lt != 0) { try g.sync(); cgp_lin_in_ns += nowNs() - lt; lt = nowNs(); }
            const convolved = try s.conv(g, qz[0], c.hist, c.before_hist, l.conv, width, e.taps, 1);
            // 卷积行中的 Q、K 头连续，可一起原地归一化；递推直接跨行读取同一份 QKV。
            try g.l2Strided(convolved, width, 2 * e.nk, e.dim, e.eps);
            const gamma = try g.decayRows(ba[1], ba[0], l.decay, l.dt);
            if (lt != 0) { try g.sync(); cgp_lin_st_ns += nowNs() - lt; lt = nowNs(); }
            const y = try g.deltaRowsStrided(c.state, convolved, convolved[n..], convolved[2 * n ..], gamma, ba[0], if (s.phase == .verify) c.before_state else null, e.dim, e.nk, e.nv, width, width);
            if (lt != 0) { try g.sync(); cgp_lin_delta_ns += nowNs() - lt; lt = nowNs(); }
            if (s.rows <= 2 and g.canPackQ8(l.out)) {
                const q = try g.normMulSigmoidQ8(y, qz[1], l.norm, e.dim, e.nv * e.dim, e.eps);
                if (try g.projQ8PackedPretok(l.out, q, e.nv * e.dim, s.rows)) |out| return out;
            }
            try g.normMulSigmoid(y, qz[1], l.norm, e.dim, e.eps);
            const projected_out = try g.proj(l.out, y, l.out.rows);
            if (lt != 0) { try g.sync(); cgp_lin_out_ns += nowNs() - lt; }
            return projected_out;
        }
        fn attention(s: *Session, g: *G, w: Attn, c: Cache, x: V, kv_only: bool) !V {
            const e = s.e;
            const lp = prof_on and g.isRecording() and s.rows > 1 and @import("../process_env.zig").get("WUKONG_QWEN4_PPROF") != null;
            var lt: u64 = if (lp) nowNs() else 0;
            var k: V = undefined;
            var v: V = undefined;
            var qg_opt: ?V = null;
            var ik_opt: ?V = null;
            var iq_opt: ?V = null;
            if (kv_only) {
                if (c.raw.len != 0) {
                    const kv = try g.projections(3, .{ w.k, w.v, w.ik }, .{ x, x, x });
                    k = kv[0];
                    v = kv[1];
                    ik_opt = kv[2];
                } else {
                    const kv = try g.projections(2, .{ w.k, w.v }, .{ x, x });
                    k = kv[0];
                    v = kv[1];
                }
            } else if (c.raw.len != 0) {
                // q/k/v 与索引 q/k 共用同一输入与列宽：合并成一次 BF16 转换与发射。
                const all = try g.projections(5, .{ w.q, w.k, w.v, w.ik, w.iq }, .{ x, x, x, x, x });
                qg_opt = all[0];
                k = all[1];
                v = all[2];
                ik_opt = all[3];
                iq_opt = all[4];
            } else {
                const qkv = try g.projections(3, .{ w.q, w.k, w.v }, .{ x, x, x });
                qg_opt = qkv[0];
                k = qkv[1];
                v = qkv[2];
            }
            if (lt != 0) { try g.sync(); cgp_attn_qkv_ns += nowNs() - lt; lt = nowNs(); }
            const rb = backend.kvRowBytes(e.kv * e.hd, e.kt);
            const kind: c_int = switch (e.kt) {
                .f32 => -1,
                .f16 => 0,
                .q8_0 => 1,
                .q4_0 => 2,
            };
            try g.norm(k, k, w.kn, e.hd, e.eps);
            try g.ropePrefix(k, e.hd, e.rd, e.kv, e.theta);
            try g.store(k, c.k, rb, kind, s.cap, s.rows);
            try g.store(v, c.v, rb, kind, s.cap, s.rows);
            if (c.raw.len != 0) {
                const ik = ik_opt.?;
                // raw 只按批宽环形缓存最近若干行；池化在同一批内消费完即可。
                const raw_cap = c.raw.len / e.idim;
                try g.store(ik, c.raw, e.idim * 4, -1, raw_cap, s.rows);
                try g.poolKeys(c.raw, c.pool, w.ikn, w.ratio, e.rd, e.eps, e.theta, s.rows);
            }
            if (lt != 0) { try g.sync(); cgp_attn_kv_ns += nowNs() - lt; lt = nowNs(); }
            if (kv_only) return &.{};
            const qg = qg_opt.?;
            const q, const gate = try g.segmentPair(qg, 2 * e.hd, e.hd);
            try g.norm(q, q, w.qn, e.hd, e.eps);
            try g.ropePrefix(q, e.hd, e.rd, e.heads, e.theta);
            const y = if (c.raw.len != 0) blk: {
                const iq = iq_opt.?;
                if (lt != 0) { try g.sync(); cgp_attn_core_ns += nowNs() - lt; lt = nowNs(); }
                try g.norm(iq, iq, w.iqn, e.idim, e.eps);
                try g.ropePrefix(iq, e.idim, e.rd, e.ih, e.theta);
                const pools = if (s.pool_end) |end| end / w.ratio else c.pool.len / e.idim;
                const rows = s.rows;
                const attn_chunk: usize = 1024;
                if (rows > attn_chunk and s.phase != .decode) {
                    // 大批 QSA 打分按 1024 行分块，避免 rows*capPool 的分数矩阵
                    // 在 128K 上下文下占掉数 GiB 临时显存；位置基址逐块预置在设备上。
                    const nchunks = (rows + attn_chunk - 1) / attn_chunk;
                    const pos_dev = g.tmp(nchunks);
                    if (!s.group_active and g.recording) {
                        for (0..nchunks) |ci_| s.chunk_pos_host[ci_] = @intCast(s.position + ci_ * attn_chunk);
                        try g.putAsync(pos_dev, std.mem.sliceAsBytes(s.chunk_pos_host[0..nchunks]));
                    }
                    const y_all = g.tmp(rows * e.heads * e.hd);
                    var off: usize = 0;
                    while (off < rows) {
                        const chunk = @min(attn_chunk, rows - off);
                        const mark_c = g.cursor;
                        const iq_c = iq[off * e.idim * e.ih ..][0 .. chunk * e.idim * e.ih];
                        const q_c = q[off * e.heads * e.hd ..][0 .. chunk * e.heads * e.hd];
                        const gate_c = gate[off * e.heads * e.hd ..][0 .. chunk * e.heads * e.hd];
                        const pos_c: [*]f32 = if (s.group_active)
                            @ptrCast(s.attn_pos_dev.ptr + s.group_chunk_idx * s.group_attn_stride + off / attn_chunk)
                        else
                            @ptrCast(pos_dev.ptr + (off / attn_chunk));
                        var ts: u64 = if (lp) nowNs() else 0;
                        const ids_c = try g.selectPools(iq_c, c.pool, e.idim, e.ih, w.ratio, e.budget / w.ratio, pools, pos_c);
                        if (ts != 0) { try g.sync(); cgp_sel_ns += nowNs() - ts; ts = nowNs(); }
                        const y_c = try g.indexedAttention(q_c, gate_c, c.k, c.v, ids_c, e.heads, e.kv, e.hd, w.ratio, e.budget, kind, pos_c);
                        if (ts != 0) { try g.sync(); cgp_idx_ns += nowNs() - ts; }
                        try g.copy(y_all[off * e.heads * e.hd ..][0 .. chunk * e.heads * e.hd], y_c);
                        g.cursor = mark_c;
                        off += chunk;
                    }
                    break :blk y_all;
                }
                var ts: u64 = if (lp) nowNs() else 0;
                // 解码/验证的小批会录进固定图；打分步长必须用池容量而不是
                // 当前可见池数，否则后续 token 的 pos 增长会越界写 scratch。
                const score_cap = if (s.rows <= 2 or s.phase == .verify) @max(@as(usize, 1), c.pool.len / e.idim) else pools;
                const ids = try g.selectPools(iq, c.pool, e.idim, e.ih, w.ratio, e.budget / w.ratio, score_cap, null);
                if (ts != 0) { try g.sync(); cgp_sel_ns += nowNs() - ts; ts = nowNs(); }
                const idx_out = try g.indexedAttention(q, gate, c.k, c.v, ids, e.heads, e.kv, e.hd, w.ratio, e.budget, kind, null);
                if (ts != 0) { try g.sync(); cgp_idx_ns += nowNs() - ts; }
                break :blk idx_out;
            } else if (e.hd % 32 != 0 or (kind == 0 and e.hd == 256 and e.heads == 16 and e.kv == 2)) try g.indexedAttention(q, gate, c.k, c.v, &.{}, e.heads, e.kv, e.hd, 1, s.cap, kind, null) else try g.causalAttention(q, gate, c.k, c.v, e.heads, e.kv, e.hd, kind);
            if (lt != 0) { try g.sync(); cgp_attn_core_ns += nowNs() - lt; lt = nowNs(); }
            const aout = try g.proj(w.out, y, w.out.rows);
            if (lt != 0) { try g.sync(); cgp_attn_out_ns += nowNs() - lt; }
            return aout;
        }
        const ExpertActivations = struct {
            gate: []f32,
            up: []const f32,
            outputs: [][]const f32,
            width: usize,

            fn run(raw: *anyopaque, row: usize) void {
                const act: *ExpertActivations = @ptrCast(@alignCast(raw));
                const pos = row * act.width;
                ops.wk_host_swiglu(act.gate[pos..].ptr, act.up[pos..].ptr, ci(act.width));
                act.outputs[row] = act.gate[pos..][0..act.width];
            }
        };

        // 将整批冷路由按专家归组；输入按 token 量化一次，gate/up 与 down
        // 分别只提交一次线程池任务，避免每个 token 重复唤醒线程池。
        fn cpuExpertsBatch(s: *Session, w: Layer, layer_cache: ?*CacheLayer, routes: []const c_int, host_inputs: []const f32, cpu_result: []f32, placement: ?[]const ExpertPlacement, compact_pos: ?[]u32) !void {
            const e = s.e;
            const scratch = if (compact_pos != null and (s.phase == .last or s.phase == .prompt))
                if (s.short_cpu_scratch) |*arena| arena else null
            else
                null;
            const a = if (scratch) |arena| arena.allocator() else s.expert_arena.allocator();
            defer if (scratch) |arena| {
                _ = arena.reset(.retain_capacity);
            };
            const d = e.d;
            const f = w.experts.split;
            const counts = try a.alloc(usize, w.experts.a.planes);
            defer a.free(counts);
            const offsets = try a.alloc(usize, counts.len + 1);
            defer a.free(offsets);
            @memset(counts, 0);
            for (routes, 0..) |route, pos| {
                if (placement) |paths| if (paths[pos] != .cpu) continue;
                const expert: usize = @intCast(route);
                if (layer_cache) |c| if (c.slot_of[expert] >= 0) continue;
                counts[expert] += 1;
            }
            offsets[0] = 0;
            for (counts, 0..) |number, i| offsets[i + 1] = offsets[i] + number;
            const cold = offsets[counts.len];
            if (cold == 0) return;
            const groups = try a.alloc(usize, counts.len + 1);
            defer a.free(groups);
            var group_count: usize = 0;
            for (counts, 0..) |number, expert| if (number != 0) {
                groups[group_count] = offsets[expert];
                group_count += 1;
            };
            groups[group_count] = cold;
            const reuse = @import("builtin").is_test or std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_CPU_REUSE") orelse "1", "1");
            const group_rows: ?[]const usize = if (reuse) groups[0 .. group_count + 1] else null;
            const positions = try a.alloc(usize, cold);
            defer a.free(positions);
            const planes = try a.alloc(usize, cold);
            defer a.free(planes);
            const token_rows = try a.alloc(usize, cold);
            defer a.free(token_rows);
            @memcpy(counts, offsets[0..counts.len]);
            for (routes, 0..) |route, pos| {
                if (placement) |paths| if (paths[pos] != .cpu) continue;
                const expert: usize = @intCast(route);
                if (layer_cache) |c| if (c.slot_of[expert] >= 0) continue;
                const j = counts[expert];
                positions[j] = pos;
                planes[j] = expert;
                token_rows[j] = pos / e.top;
                counts[expert] += 1;
            }
            const gate = try a.alloc(f32, try std.math.mul(usize, cold, f));
            defer a.free(gate);
            const up = try a.alloc(f32, gate.len);
            defer a.free(up);
            const down_len = try std.math.mul(usize, cold, d);
            const down = if (compact_pos != null) cpu_result[0..down_len] else try a.alloc(f32, down_len);
            defer if (compact_pos == null) a.free(down);
            const xs = try a.alloc([]const f32, cold);
            defer a.free(xs);
            const host = &e.host_o.?;
            const ctiming = prof_on and s.rows == 1;
            const tbatch = if (ctiming) nowNs() else 0;
            host.matvecExperts2Batch(w.experts.a, w.experts.b.?, planes, token_rows, host_inputs, gate, up, group_rows);
            if (tbatch != 0) cg_cpu_gate_ns += nowNs() - tbatch;
            const tact = if (ctiming) nowNs() else 0;
            var activations: ExpertActivations = .{ .gate = gate, .up = up, .outputs = xs, .width = f };
            if (compact_pos != null and cold >= 32 and (s.phase == .last or s.phase == .prompt)) {
                host.parallelMapWithMinChunk(&activations, ExpertActivations.run, cold, 4);
            } else for (0..cold) |j| ExpertActivations.run(&activations, j);
            if (tact != 0) cg_cpu_swiglu_ns += nowNs() - tact;
            const tdown = if (ctiming) nowNs() else 0;
            host.matvecExpertsGrouped(w.down, planes, xs, down, group_rows);
            if (tdown != 0) cg_cpu_down_ns += nowNs() - tdown;
            if (compact_pos) |cp| {
                for (positions, 0..) |pos, j| cp[j] = @intCast(pos);
            } else for (positions, 0..) |pos, j| @memcpy(cpu_result[pos * d ..][0..d], down[j * d ..][0..d]);
        }
        // 实验性混合执行：设备路由后在主机区分驻留和未驻留专家。
        // 驻留专家先排队到 GPU，CPU 同时处理其余专家，最后合并输出。
        fn downGroupedSupported(kind: gguf.TensorType) bool {
            return switch (kind) {
                .iq4_nl, .iq3_xxs, .iq3_s, .iq4_xs, .q4_k, .iq2_s, .iq2_xxs, .iq2_xs => true,
                else => false,
            };
        }
        fn groupedPrefillGateKind(kind: gguf.TensorType) bool {
            return switch (kind) {
                .iq2_s, .iq3_xxs, .iq3_s, .iq4_xs, .q4_k, .iq2_xxs, .iq2_xs => true,
                else => false,
            };
        }
        fn groupedPrefillDownKind(kind: gguf.TensorType) bool {
            return switch (kind) {
                .iq4_nl, .q2_0, .iq3_xxs, .iq3_s, .iq4_xs, .iq2_s, .iq2_xxs, .iq2_xs, .q4_k => true,
                else => false,
            };
        }
    /// 解码期的自适应换槽：槽满时按频率分级的最近最少使用换出一个常驻专家，
    /// 把新专家的权重异步拷进该槽。调用方保证受害者槽本 token 未被路由。
    fn adaptSlot(s: *Session, g: *G, w: Layer, layer_id: usize, expert: usize) !?usize {
        _ = g;
        const e = s.e;
        if (e.adapt_left == 0 or e.adapt_swaps == 0) return null;
        const c = &(e.cache orelse return null).layers[layer_id];
        // 同一专家可能在同一轮或相邻层重复命中；已经在拷贝队列里的不再重复换入。
        for (c.pending_expert) |p| if (p >= 0 and @as(usize, @intCast(p)) == expert) return null;
        var slot: usize = undefined;
        if (c.next < c.resident_capacity) {
            slot = c.next;
            c.next += 1;
        } else {
            if (c.resident_capacity == 0) return null;
            var victim: usize = 0;
            var best_score: f32 = -1.0;
            var have_victim = false;
            for (0..c.resident_capacity) |sidx| {
                const age_slot = c.slot_age[sidx];
                if (age_slot == e.tick) continue; // 本 token 已用过，不能换出。
                const key = c.slot_expert[sidx];
                if (key < 0) {
                    victim = sidx;
                    have_victim = true;
                    break;
                }
                const ex: usize = @intCast(key);
                const age: u32 = if (e.tick >= age_slot) e.tick - age_slot else 0;
                const crf = if (ex < c.crf.len) c.crf[ex] else 0;
                // 与 llama.cpp 的 MoE cache 相同：按频率 class 缩放年龄，
                // 低频槽更容易被淘汰，同时保留 LRU 的时间因素。
                // floor(log2(crf)) 直接取 f32 指数，避免每槽调用 log2/exp2。
                const crf_bits: u32 = if (crf > 1.0) @bitCast(crf) else 0;
                const crf_exp: i32 = @as(i32, @intCast((crf_bits >> 23) & 0xFF)) - 127;
                const class: u32 = if (crf_exp <= 0) 0 else if (crf_exp >= 7) 7 else @intCast(crf_exp);
                const score = @as(f32, @floatFromInt(age)) / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(class)));
                if (!have_victim or score > best_score) {
                    victim = sidx;
                    best_score = score;
                    have_victim = true;
                }
            }
            // 本 token 用过的槽 age 已被抬到 tick，正常不会成为受害者；
            // 真遇到全用过时宁可放弃换入也不破坏本层已映射的行。
            if (!have_victim) return null;
            if (c.slot_expert[victim] >= 0) {
                const old: usize = @intCast(c.slot_expert[victim]);
                // 只有候选专家最近的频率明显高于受害者才值得付出一次上传，
                // 否则缓存会围绕相近频率的专家来回抖动。
                if (c.crf[expert] < c.crf[old] * e.adapt_margin) return null;
            }
            slot = victim;
        }
        const gp = planeBytes(w.experts.a);
        const up = w.experts.b orelse return null;
        const ub = planeBytes(up);
        const dp = planeBytes(w.down);
        const total = gp + ub + dp;
        const sb = e.stage_slot_bytes;
        // 换入是延迟一个 token 生效的：请求交给后台线程，锁页层直接发
        // DMA、未锁页层先拷进锁页环；当前 token 仍按冷专家走 CPU 路径。
        if (s.adapt_request_count >= s.adapt_requests.len) return null;
        if (!e.expertLayerPinned(w) and (e.stage_pin == null or sb == 0 or total > sb)) return null;
        if (c.slot_expert[slot] >= 0) {
            const old: usize = @intCast(c.slot_expert[slot]);
            c.slot_of[old] = -1;
            c.evict_tick[old] = e.tick;
        }
        s.adapt_requests[s.adapt_request_count] = .{
            .layer_id = @intCast(layer_id),
            .expert = @intCast(expert),
            .slot = @intCast(slot),
        };
        s.adapt_request_count += 1;
        c.pending_expert[slot] = @intCast(expert);
        c.slot_expert[slot] = @intCast(expert);
        c.slot_age[slot] = e.tick;
        e.adapt_left -= 1;
        if (prof_on) {
            cg_swaps += 1;
            cg_swap_bytes += total;
            if (layer_id < cg_layer_swaps.len) cg_layer_swaps[layer_id] += 1;
        }
        return null;
    }

        fn expertKindsSupported(w: Layer) bool {
            const gate_ok = switch (w.experts.a.kind) {
                .iq3_xxs, .iq3_s, .iq4_xs, .q4_k, .iq2_s => true,
                else => false,
            };
            const down_ok = switch (w.down.kind) {
                .iq4_nl, .iq3_xxs, .iq3_s, .iq4_xs, .q4_k, .iq2_s, .iq2_xxs, .iq2_xs, .q2_0 => true,
                else => false,
            };
            return gate_ok and down_ok;
        }
        fn hybridExperts(s: *Session, g: *G, w: Layer, layer_id: usize, x: V, ids: V) !V {
            // 多行批次（验证/预填充）无论波次槽是否已释放都走批量路径：
            // 它复用锁页输入与按专家归组，避免逐行分配和可分页拷贝。
            if (s.rows > 1 and w.experts.b != null and expertKindsSupported(w))
                return s.hybridExpertsBatch(g, w, layer_id, x, ids);
            // 分组预填充的最后一块可能只有 1 行；它仍须走整层预取流，
            // 否则该层不会记录 pf_used/预取下一层，双缓冲会被陈旧权重破坏。
            if (s.group_active and s.e.pf_active and g.recording and layer_id < s.layers.len and
                w.experts.b != null and
                s.e.stage_gate_dev != null and s.e.cache != null and expertKindsSupported(w) and
                w.experts.a.kind == w.experts.b.?.kind and
                groupedPrefillGateKind(w.experts.a.kind) and groupedPrefillDownKind(w.down.kind) and
                w.experts.a.cols % 256 == 0 and w.experts.a.rows % 16 == 0 and w.down.rows % 16 == 0)
                return s.hybridExpertsBatchStream(g, w, layer_id, x, ids);
            return s.hybridExpertsSingle(g, w, layer_id, x, ids);
        }
        fn hybridExpertsSingle(s: *Session, g: *G, w: Layer, layer_id: usize, x: V, ids: V) !V {
            const e = s.e;
            const n = s.rows;
            const k = e.top;
            const d = e.d;
            const f = w.experts.split;
            const count = n * k;
            if (k > 16) return error.InvalidConfig;
            if (s.adapt_job_submitted) {
                s.worker.wait();
                s.adapt_job_submitted = false;
            }
            s.adapt_request_count = 0;
            const c: ?*CacheLayer = if (e.cache) |*expert_cache| &expert_cache.layers[layer_id] else null;
            const has_cache = if (c) |layer_cache| layer_cache.next > 0 or !g.recording else false;
            const device_merge = has_cache and !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_DEVICE_MERGE") orelse "1", "0");
            const compact = device_merge and (@import("builtin").is_test or std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_GPU_COMPACT") orelse "1", "1"));
            // 热槽号与路由位置共用一个设备临时区，一次 H2D 拷完，省掉 Windows
            // WDDM 上一次小 cudaMemcpyAsync 的数十微秒开销。
            const meta_buf: V = if (compact) g.tmp(2 * count) else &.{};
            const mapped: V = if (compact) meta_buf[count .. 2 * count] else g.tmp(count);
            const out = g.tmp(count * d);
            const device_mask: V = if (device_merge and !compact) g.tmp(count) else &.{};
            const device_positions: V = if (compact) meta_buf[0..count] else &.{};
            const packed_input: V = if (compact) g.tmp(count * d) else &.{};
            var hot_count: usize = if (g.recording) 0 else count;
            const a = s.expert_arena.allocator();
            _ = s.expert_arena.reset(.retain_capacity);
            var staged: [64]usize = undefined;
            var staged_count: usize = 0;
            defer if (c) |layer_cache| {
                for (staged[0..staged_count]) |expert| layer_cache.slot_of[expert] = -1;
            };
            // 单行解码的这几块每层都要同步往返一次；用锁页缓冲让 D2H/H2D
            // 走真正的异步通道，避免 5 次小拷贝把每层拖到 0.5 ms。
            const pinned = g.recording and n == 1 and s.pin_routes != null and count <= s.pin_routes.?.len;
            // 紧凑路径一次拷 [位置][槽号] 两个数组；槽号直接放在锁页位置缓冲
            // 后半段，保证两段在内存里相邻（验证批会扩大 pin_mask 容量）。
            const pin_pair = pinned and compact and s.pin_mask != null and s.pin_mask.?.len >= 2 * count;
            // 解码期把一部分冷专家经 PCIe 异步上传到预填充波次槽，在 GPU 上
            // 计算，与 CPU 线程池的剩余冷专家并行。需要已注册锁页的专家映射
            // 才能零拷贝异步 DMA，否则仍全部走 CPU。
            const stage_percent: usize = if (n == 1 and device_merge and compact and e.stage_gate_dev != null and
                e.stage_up_dev != null and e.stage_down_dev != null and e.stage_slots > 0 and
                s.pin_stage_ids != null and s.pin_stage_pos != null and
                w.experts.b != null and e.expertLayerPinned(w) and expertKindsSupported(w) and
                w.experts.a.kind == w.experts.b.?.kind and
                w.experts.a.bytes.len >= e.stage_slot_bytes and w.experts.b.?.bytes.len >= e.stage_slot_bytes and
                w.down.bytes.len >= e.stage_slot_bytes)
                (std.fmt.parseInt(usize, @import("../process_env.zig").get("WUKONG_QWEN4_DECODE_STAGE") orelse "0", 10) catch 0)
            else
                0;
            const stage_capable = stage_percent != 0;
            const split_mode = n == 1 and compact and device_merge and pinned and !stage_capable and count <= 16;
            const stage_ids_dev: V = if (stage_capable) g.tmp(count) else &.{};
            const stage_pos_dev: V = if (stage_capable) g.tmp(count) else &.{};
            var stage_route_pos: [16]u32 = undefined;
            var stage_route_expert: [16]usize = undefined;
            var stage_cold: usize = 0;
            var stage_chosen: usize = 0;
            var staged_mask: u32 = 0;
            var base_slots: [16]c_int = undefined;
            var base_pos: [16]u32 = undefined;
            var swap_slots: [16]c_int = undefined;
            var swap_pos: [16]u32 = undefined;
            var base_n: usize = 0;
            var swap_n: usize = 0;
            var swaps_here: bool = false;
            var split_at: usize = if (g.recording) 0 else count;
            const routes: []c_int = if (!g.recording) &.{} else if (pinned) s.pin_routes.?[0..count] else try a.alloc(c_int, count);
            defer if (g.recording and !pinned) a.free(routes);
            const slots: []c_int = if (!g.recording)
                &.{}
            else if (pin_pair)
                @as([*]c_int, @ptrCast(s.pin_mask.?.ptr))[count .. 2 * count]
            else if (pinned)
                s.pin_slots.?[0..count]
            else
                try a.alloc(c_int, count);
            defer if (g.recording and !pinned) a.free(slots);
            const host_inputs: []f32 = if (!g.recording) &.{} else if (pinned) s.pin_inputs.?[0 .. n * d] else try a.alloc(f32, n * d);
            defer if (g.recording and !pinned) a.free(host_inputs);
            const result: []f32 = if (!g.recording or device_merge) &.{} else if (pinned) s.pin_result.?[0 .. count * d] else try a.alloc(f32, count * d);
            defer if (g.recording and !device_merge and !pinned) a.free(result);
            // 双缓冲：本层的 CPU 结果上传与下一层的计算重叠，换到另一半时
            // 上上层那次拷贝早已被流消费完。
            const cpu_result: []f32 = if (!g.recording) &.{} else if (pinned) s.pin_cpu.?[(layer_id & 1) * count * d ..][0 .. count * d] else try a.alloc(f32, count * d);
            defer if (g.recording and !pinned) a.free(cpu_result);
            const host_mask: []u32 = if (!g.recording or !device_merge or compact) &.{} else if (pinned) s.pin_mask.?[0..count] else try a.alloc(u32, count);
            defer if (g.recording and device_merge and !compact and !pinned) a.free(host_mask);
            const host_positions: []u32 = if (!g.recording or !compact) &.{} else if (pinned) s.pin_mask.?[0..count] else try a.alloc(u32, count);
            defer if (g.recording and compact and !pinned) a.free(host_positions);
            const cpu_pos_host: []u32 = if (compact and pinned) @as([*]u32, @ptrCast(s.pin_result.?.ptr))[(layer_id & 1) * count ..][0..count] else &.{};
            if (g.recording) {
                // 输入与路由一起排入同一流后只同步一次；随后 GPU 热专家与
                // CPU 冷专家可以并行，不再等热专家算完才开始 CPU。
                const tget = if (prof_on) nowNs() else 0;
                const pending_shared = s.pending_shared_exec;
                s.pending_shared_exec = null;
                if (pending_shared) |shared_exec| {
                    try g.getAsync(std.mem.sliceAsBytes(host_inputs), x);
                    try g.getAsync(std.mem.sliceAsBytes(routes), ids);
                    try g.recordRoute();
                    traceMark(g.rawStream(), 0);
                    // 共享专家不依赖路由：排在读回后面的独立小图，与主机选定
                    // 路由和 CPU 冷专家并行执行。
                    try G.launchGraph(g, shared_exec);
                    traceMark(g.rawStream(), 1);
                    try g.waitRoute();
                } else {
                    try g.getAsync(std.mem.sliceAsBytes(host_inputs), x);
                    try g.get(std.mem.sliceAsBytes(routes), ids);
                    traceMark(g.rawStream(), 0);
                    traceMark(g.rawStream(), 1);
                }
                if (tget != 0) cg_expert_get_ns += nowNs() - tget;
                // 仅将本批被反复使用的冷专家换入预留槽；阈值用于摊薄 PCIe
                // 传输开销，可通过环境变量调整，默认不启用临时槽。
                if (c) |layer_cache| if (has_cache and n > 1 and layer_cache.gate.planes > layer_cache.resident_capacity) {
                    const counts = try a.alloc(usize, layer_cache.slot_of.len);
                    defer a.free(counts);
                    @memset(counts, 0);
                    for (routes) |route| {
                        if (route < 0 or @as(usize, @intCast(route)) >= counts.len) return error.InvalidExpert;
                        const expert: usize = @intCast(route);
                        if (layer_cache.slot_of[expert] < 0) counts[expert] += 1;
                    }
                    const min_hits = std.fmt.parseInt(usize, @import("../process_env.zig").get("WUKONG_QWEN4_STAGE_MIN_HITS") orelse "8", 10) catch 8;
                    const room = @min(layer_cache.gate.planes - layer_cache.resident_capacity, staged.len);
                    for (0..room) |j| {
                        var best: usize = counts.len;
                        var best_count: usize = @max(min_hits, 1) - 1;
                        for (counts, 0..) |hits, expert| if (hits > best_count) {
                            best = expert;
                            best_count = hits;
                        };
                        if (best == counts.len) break;
                        const started = std.Io.Clock.Timestamp.now(e.io, .awake);
                        const slot = layer_cache.resident_capacity + j;
                        if (@import("builtin").is_test or std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_STAGE_ASYNC") orelse "0", "1")) {
                            const gp = planeBytes(w.experts.a);
                            try g.putBytesAsync(layer_cache.gate.device.? + slot * gp, w.experts.a.bytes[best * gp ..][0..gp]);
                            if (w.experts.b) |up| {
                                const size = planeBytes(up);
                                try g.putBytesAsync(layer_cache.up.?.device.? + slot * size, up.bytes[best * size ..][0..size]);
                            }
                            const dp = planeBytes(w.down);
                            try g.putBytesAsync(layer_cache.down.device.? + slot * dp, w.down.bytes[best * dp ..][0..dp]);
                            layer_cache.slot_of[best] = @intCast(slot);
                        } else try e.promoteAsync(g.rawStream(), layer_id, best, slot, false);
                        const elapsed = started.durationTo(std.Io.Clock.Timestamp.now(e.io, .awake)).raw.nanoseconds;
                        s.stage_ns += @intCast(@max(elapsed, 0));
                        s.stage_count += 1;
                        s.stage_bytes += planeBytes(w.experts.a) + (if (w.experts.b) |up| planeBytes(up) else @as(usize, 0)) + planeBytes(w.down);
                        staged[staged_count] = best;
                        staged_count += 1;
                        counts[best] = 0;
                    }
                };
                for (routes, 0..) |route, j| {
                    if (route < 0 or @as(usize, @intCast(route)) >= w.experts.a.planes) return error.InvalidExpert;
                    var swapped_now = false;
                    var slot: i16 = if (c) |layer_cache| blk: {
                        // 设备批量路径不经过 slotFor，热专家槽由这里的路由直方图决定：
                        // 预填充只累计热度，生成前统一 fillCache；生成中命中足够多次
                        // 且还有空槽时懒换入。
                        const lc = layer_cache;
                        const expert: usize = @intCast(route);
                        touchExpert(lc, expert, e.tick);
                        if (lc.slot_of[expert] < 0 and !e.cache.?.calibrate and
                            lc.heat[expert] >= e.cache.?.promote_at and lc.next < lc.resident_capacity)
                        {
                            const fresh = lc.next;
                            lc.next += 1;
                            try e.promoteAsync(g.rawStream(), layer_id, expert, fresh, false);
                        }
                        break :blk lc.slot_of[expert];
                    } else -1;
                    if (slot < 0) {
                        if (c) |lc| {
                            // 槽已满时按 LRU 换入反复出现的专家。本 token 用过的槽
                            // slot_age 已被抬到 tick，不会被选中。
                            const expert: usize = @intCast(route);
                            const evicted = lc.evict_tick[expert];
                            const cooled = e.tick >= evicted and e.tick - evicted >= e.adapt_cooldown;
                            // 未锁页的专家换入交给后台线程拷入锁页环；锁页层直接
                            // 在拷贝流上发 DMA。当前 token 仍按冷专家计算，下一
                            // token 开始前统一激活，避免主计算流等传输。
                            if (!e.cache.?.calibrate and lc.heat[expert] >= e.adapt_at and
                                lc.crf[expert] >= e.adapt_crf and cooled and
                                (e.adapt_unpinned or e.expertLayerPinned(w)))
                            {
                                if (try s.adaptSlot(g, w, layer_id, expert)) |fresh| {
                                    slot = @intCast(fresh);
                                    swapped_now = true;
                                    swaps_here = true;
                                }
                            }
                        }
                    }
                    if (slot >= 0) {
                        if (c) |lc| lc.slot_age[@intCast(slot)] = e.tick;
                    }
                    if (prof_on) {
                        if (slot >= 0) {
                            cg_expert_hot += 1;
                            if (layer_id < cg_layer_hot.len) cg_layer_hot[layer_id] += 1;
                        } else {
                            cg_expert_cold += 1;
                            if (layer_id < cg_layer_cold.len) cg_layer_cold[layer_id] += 1;
                        }
                    }
                    if (compact) {
                        if (slot >= 0) {
                            if (split_mode) {
                                if (swapped_now) {
                                    swap_slots[swap_n] = slot;
                                    swap_pos[swap_n] = @intCast(j);
                                    swap_n += 1;
                                } else {
                                    base_slots[base_n] = slot;
                                    base_pos[base_n] = @intCast(j);
                                    base_n += 1;
                                }
                            } else {
                                slots[hot_count] = slot;
                                host_positions[hot_count] = @intCast(j);
                                hot_count += 1;
                            }
                        } else if (stage_capable and stage_cold < 16) {
                            stage_route_pos[stage_cold] = @intCast(j);
                            stage_route_expert[stage_cold] = @intCast(route);
                            stage_cold += 1;
                        }
                    } else {
                        slots[j] = if (slot >= 0) slot else 0;
                        if (device_merge) host_mask[j] = @intFromBool(slot >= 0);
                    }
                }
                if (split_mode) {
                    for (base_slots[0..base_n], base_pos[0..base_n]) |slot_id, pos| {
                        slots[hot_count] = slot_id;
                        host_positions[hot_count] = pos;
                        hot_count += 1;
                    }
                    split_at = hot_count;
                    for (swap_slots[0..swap_n], swap_pos[0..swap_n]) |slot_id, pos| {
                        slots[hot_count] = slot_id;
                        host_positions[hot_count] = pos;
                        hot_count += 1;
                    }
                }
                if (swaps_here) try g.recordCopy();
                if (stage_capable and stage_cold != 0) {
                    const frac = @min(stage_percent, 100);
                    var want = (stage_cold * frac + 50) / 100;
                    if (want == 0 and frac != 0) want = 1;
                    stage_chosen = @min(want, @min(stage_cold, @min(e.stage_slots, @min(16, count))));
                    for (0..stage_chosen) |sidx| {
                        staged_mask |= @as(u32, 1) << @intCast(stage_route_pos[sidx]);
                    }
                }
                if (has_cache and (!compact or hot_count != 0)) {
                    if (compact and pinned) {
                        const raw_meta: [*]const u8 = @ptrCast(s.pin_mask.?.ptr);
                        try g.putAsync(meta_buf, raw_meta[0 .. 2 * count * 4]);
                    } else {
                        try g.putAsync(mapped, std.mem.sliceAsBytes(slots[0..if (compact) hot_count else count]));
                        if (compact) try g.putAsync(device_positions, std.mem.sliceAsBytes(host_positions[0..hot_count]));
                    }
                }
                if (device_merge) {
                    // 冷结果以整批上传；热结果保留设备内存，避免整批 D2H。
                    if (hot_count < count) {
                        @memset(cpu_result, 0);
                        if (!compact) try g.putAsync(device_mask, std.mem.sliceAsBytes(host_mask));
                    }
                }
            }
            var gpu_values: ?V = null;
            var swap_values: ?V = null;
            if (s.adapt_request_count != 0) {
                if (s.worker.submit(s, adaptCopyTask)) {
                    s.adapt_job_submitted = true;
                } else {
                    s.runAdaptCopies();
                    s.adapt_request_count = 0;
                }
            }
            traceMark(g.rawStream(), 2);
            if (has_cache and (!compact or hot_count > 0)) {
                const layer_cache = c.?;
                if (split_mode and g.recording and swap_n != 0) {
                    // 基础热专家不等拷贝流：先发射它们的计算，与换槽 DMA 并行。
                    if (base_n != 0) {
                        const base_input = packed_input[0 .. base_n * d];
                        try g.gatherRoutedRows(base_input, x, device_positions[0..base_n], d, k);
                        gpu_values = try hotGroup(g, layer_cache, base_input, mapped[0..base_n], 1, f);
                    }
                    try g.waitCopy();
                    const sw_input = packed_input[split_at * d .. hot_count * d];
                    try g.gatherRoutedRows(sw_input, x, device_positions[split_at..hot_count], d, k);
                    swap_values = try hotGroup(g, layer_cache, sw_input, mapped[split_at..hot_count], 1, f);
                } else {
                    if (swaps_here and g.recording) try g.waitCopy();
                    if (n == 1 and compact) {
                        // 单 token 的所有路由共享同一份激活：直接用 x，由
                        // repeat=hot_count 让量化 kernel 只跑一次，省掉 gather。
                        gpu_values = try hotGroup(g, layer_cache, x, mapped[0..hot_count], hot_count, f);
                    } else {
                        const gpu_input = if (compact) packed_input[0 .. hot_count * d] else x;
                        const gpu_ids = if (compact) mapped[0..hot_count] else mapped;
                        if (compact) try g.gatherRoutedRows(gpu_input, x, device_positions[0..hot_count], d, k);
                        const repeat: usize = if (compact) 1 else k;
                        gpu_values = try hotGroup(g, layer_cache, gpu_input, gpu_ids, repeat, f);
                    }
                }
            }
            var staged_values: ?V = null;
            if (stage_capable) {
                const slot_bytes = e.stage_slot_bytes;
                const up = w.experts.b.?;
                const sg = Matrix{ .bytes = w.experts.a.bytes[0..slot_bytes], .device = e.stage_gate_dev, .cols = w.experts.a.cols, .rows = w.experts.a.rows, .planes = 1, .kind = w.experts.a.kind };
                const su = Matrix{ .bytes = up.bytes[0..slot_bytes], .device = e.stage_up_dev, .cols = up.cols, .rows = up.rows, .planes = 1, .kind = up.kind };
                const sd = Matrix{ .bytes = w.down.bytes[0..slot_bytes], .device = e.stage_down_dev, .cols = w.down.cols, .rows = w.down.rows, .planes = 1, .kind = w.down.kind };
                if (g.recording and stage_chosen != 0) {
                    const id_host = s.pin_stage_ids.?[0..stage_chosen];
                    const pos_host = s.pin_stage_pos.?[0..stage_chosen];
                    for (0..stage_chosen) |sidx| {
                        id_host[sidx] = @intCast(sidx);
                        pos_host[sidx] = stage_route_pos[sidx];
                    }
                    if (prof_on) {
                        cg_stage_experts += stage_chosen;
                        for (0..stage_chosen) |_| {
                            cg_stage_bytes += planeBytes(w.experts.a) + planeBytes(up) + planeBytes(w.down);
                        }
                    }
                    try g.putAsync(stage_ids_dev[0..stage_chosen], std.mem.sliceAsBytes(id_host));
                    try g.putAsync(stage_pos_dev[0..stage_chosen], std.mem.sliceAsBytes(pos_host));
                    const gbase = e.stage_gate_dev.?;
                    const ubase = e.stage_up_dev.?;
                    const dbase = e.stage_down_dev.?;
                    const gp = planeBytes(w.experts.a);
                    const ub = planeBytes(up);
                    const dp = planeBytes(w.down);
                    for (0..stage_chosen) |sidx| {
                        const expert = stage_route_expert[sidx];
                        const dst = sidx * slot_bytes;
                        try g.putBytesAsync(gbase + dst, w.experts.a.bytes[expert * gp ..][0..gp]);
                        try g.putBytesAsync(ubase + dst, up.bytes[expert * ub ..][0..ub]);
                        try g.putBytesAsync(dbase + dst, w.down.bytes[expert * dp ..][0..dp]);
                    }
                }
                const nst = if (g.recording) stage_chosen else @min(count, @min(e.stage_slots, @min(16, count)));
                if (nst != 0) {
                    if (try g.indexedSwiGLU(sg, su, sd, x, stage_ids_dev[0..nst], nst)) |sw| staged_values = sw;
                }
            }
            // 预分配覆盖不同实际批宽选用不同 kernel 时的最坏临时区。
            if (compact) _ = g.tmp(count * d);
            traceMark(g.rawStream(), 3);
            if (!g.recording) return out;
            const gate_buf = try a.alloc(f32, k * 2 * f);
            const up_buf = try a.alloc(f32, k * f);
            const down_buf = try a.alloc(f32, k * d);
            const host = &e.host_o.?;
            const t_cpu = if (prof_on) nowNs() else 0;
            // 多行批次默认按专家归组批量算：逐 token 调用会把同一份激活
            // 重复量化，并让线程池每次只处理十个专家。
            const batch_cpu = n > 1 and w.experts.b != null and !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_CPU_BATCH") orelse "1", "0");
            // 紧凑解码路径把 CPU 冷结果按写出顺序存在锁页主机缓冲里，由 GPU
            // 直接经 UVA 读取散射，省掉每层一次 64 KiB H2D 拷贝及其 WDDM 主机开销。
            const cpu_compact = compact and pinned and !batch_cpu;
            var cpu_written: usize = 0;
            if (batch_cpu) {
                try s.cpuExpertsBatch(w, c, routes, host_inputs, cpu_result, null, null);
            } else for (0..n) |row| {
                var planes: [16]usize = undefined;
                var positions: [16]usize = undefined;
                var xs: [16][]const f32 = undefined;
                var nc: usize = 0;
                for (0..k) |j| {
                    const at = row * k + j;
                    if (staged_mask & (@as(u32, 1) << @intCast(at)) != 0) continue;
                    const route: usize = @intCast(routes[at]);
                    if (c) |layer_cache| if (layer_cache.slot_of[route] >= 0) continue;
                    planes[nc] = route;
                    positions[nc] = at;
                    nc += 1;
                }
                if (nc == 0) continue;
                const input = host_inputs[row * d ..][0..d];
                if (w.experts.b) |up| {
                    const tg = if (t_cpu != 0) nowNs() else 0;
                    const dec_ok = if (w.dec_a != null and w.dec_up != null)
                        host.matvecExperts2Dec(w.experts.a, w.dec_a.?, up, w.dec_up.?, planes[0..nc], input, gate_buf[0 .. nc * f], up_buf[0 .. nc * f], iq3DecKind(w.experts.a.kind))
                    else
                        false;
                    if (!dec_ok) host.matvecExperts2(w.experts.a, up, planes[0..nc], input, gate_buf[0 .. nc * f], up_buf[0 .. nc * f]);
                    if (tg != 0) cg_cpu_gate_ns += nowNs() - tg;
                    const ts = if (t_cpu != 0) nowNs() else 0;
                    for (0..nc) |j| {
                        ops.wk_host_swiglu(gate_buf[j * f ..].ptr, up_buf[j * f ..].ptr, ci(f));
                        xs[j] = gate_buf[j * f ..][0..f];
                    }
                    if (ts != 0) cg_cpu_swiglu_ns += nowNs() - ts;
                } else {
                    const shared = [_][]const f32{input};
                    const tg = if (t_cpu != 0) nowNs() else 0;
                    host.matvecExperts(w.experts.a, planes[0..nc], &shared, gate_buf[0 .. nc * 2 * f]);
                    if (tg != 0) cg_cpu_gate_ns += nowNs() - tg;
                    const ts = if (t_cpu != 0) nowNs() else 0;
                    for (0..nc) |j| {
                        const pair_rows = gate_buf[j * 2 * f ..][0 .. 2 * f];
                        ops.wk_host_swiglu(pair_rows.ptr, pair_rows[f..].ptr, ci(f));
                        xs[j] = pair_rows[0..f];
                    }
                    if (ts != 0) cg_cpu_swiglu_ns += nowNs() - ts;
                }
                const td = if (t_cpu != 0) nowNs() else 0;
                const down_dec_ok = if (w.dec_down) |dec|
                    host.matvecExpertsDec(w.down, dec, planes[0..nc], xs[0..nc], down_buf[0 .. nc * d], iq3DecKind(w.down.kind))
                else
                    false;
                if (!down_dec_ok) host.matvecExperts(w.down, planes[0..nc], xs[0..nc], down_buf[0 .. nc * d]);
                if (td != 0) cg_cpu_down_ns += nowNs() - td;
                if (cpu_compact) {
                    for (0..nc) |j| {
                        @memcpy(cpu_result[cpu_written * d ..][0..d], down_buf[j * d ..][0..d]);
                        cpu_pos_host[cpu_written] = @intCast(positions[j]);
                        cpu_written += 1;
                    }
                } else for (0..nc) |j| @memcpy(cpu_result[positions[j] * d ..][0..d], down_buf[j * d ..][0..d]);
            }
            if (t_cpu != 0) {
                const dt = nowNs() - t_cpu;
                cg_expert_cpu_ns += dt;
                if (layer_id < cg_layer_cpu_ns.len) cg_layer_cpu_ns[layer_id] += dt;
            }
            if (device_merge) {
                if (hot_count == count and swap_values == null) {
                    // 全部路由都在常驻槽里：结果本来就在设备上，直接搬回输出。
                    try g.copy(out, gpu_values orelse return error.InvalidConfig);
                } else {
                    // 锁页双缓冲时用 putAsync：上传由同一条流排在 maskedRows
                    // 之前，不需要在这里排空整层 GPU 流水；否则只能同步上传，
                    // 因为普通堆缓冲在函数返回后就会被释放。
                    if (hot_count < count) {
                        if (cpu_compact) {
                            if (cpu_written != 0) {
                                const cpu_src: V = @as([*]f32, @ptrCast(cpu_result.ptr))[0 .. cpu_written * d];
                                const cpu_pos_dev: V = @as([*]f32, @ptrCast(cpu_pos_host.ptr))[0..cpu_written];
                                try g.scatterRoutedRows(out, cpu_src, cpu_pos_dev, d);
                            }
                        } else if (pinned) try g.putAsync(out, std.mem.sliceAsBytes(cpu_result)) else try g.put(out, std.mem.sliceAsBytes(cpu_result));
                    }
                    if (gpu_values) |v| {
                        if (compact) {
                            const base_end = if (split_mode) split_at else hot_count;
                            try g.scatterRoutedRows(out, v, device_positions[0..base_end], d);
                        } else try g.maskedRows(out, v, device_mask, d);
                    }
                    if (swap_values) |v| try g.scatterRoutedRows(out, v, device_positions[split_at..hot_count], d);
                    if (staged_values) |v| try g.scatterRoutedRows(out, v, stage_pos_dev[0..stage_chosen], d);
                }
            } else {
                if (gpu_values) |v| try g.get(std.mem.sliceAsBytes(result), v);
                for (routes, 0..) |route, j| {
                    const hot = if (c) |layer_cache| layer_cache.slot_of[@intCast(route)] >= 0 else false;
                    if (!hot) @memcpy(result[j * d ..][0..d], cpu_result[j * d ..][0..d]);
                }
                try g.put(out, std.mem.sliceAsBytes(result));
            }
            traceMark(g.rawStream(), 4);
            return out;
        }
        const ExpertPlacement = enum { cpu, resident, staged };

        const CpuExpertBatchJob = struct {
            session: *Session,
            weights: Layer,
            routes: []const c_int,
            inputs: []const f32,
            result: []f32,
            placement: []const ExpertPlacement,
            positions: []u32,
            status: anyerror!void = {},
            elapsed_ns: u64 = 0,

            fn run(job: *CpuExpertBatchJob) void {
                const started = if (prof_on) nowNs() else 0;
                job.status = job.session.cpuExpertsBatch(job.weights, null, job.routes, job.inputs, job.result, job.placement, job.positions);
                if (started != 0) job.elapsed_ns = nowNs() - started;
            }

            fn runTask(raw: *anyopaque) void {
                const job: *CpuExpertBatchJob = @ptrCast(@alignCast(raw));
                job.run();
            }
        };

        /// 一波专家路由在设备上算完并散射回 `out` 的对应位置。
        /// 缓冲全部由调用方按整层最大路由数分配，`prepare` 阶段也会计入峰值。
        fn gpuRouteWave(g: *G, gate_w: Matrix, up_w: Matrix, down_w: Matrix, gate_stride: usize, up_stride: usize, down_stride: usize, x: V, packed_in: V, ids_dev: V, pos_dev: V, tok_dev: V, host_ids: []const c_int, host_pos: []const u32, host_tok: []const c_int, out: V, top: usize, scratch: []f32, q_gu: []f32, q_down: []f32, swiglu: []f32, value: []f32, meta_dev: ?V, meta_host: ?[]u32) !void {
            // gate/up 同形状同类型，wk_selected_swiglu 只收一个跨距。
            std.debug.assert(gate_stride == up_stride);
            const tw = if (prof_on) nowNs() else 0;
            defer if (tw != 0) {
                cgw_wave_ns += nowNs() - tw;
            };
            const d = gate_w.cols;
            const wc = host_ids.len;
            std.debug.assert(wc > 0 and host_pos.len == wc and host_tok.len == wc);
            std.debug.assert(swiglu.len >= wc * gate_w.rows and value.len >= wc * down_w.rows);
            if (g.recording) {
                const kind: c_int = @intCast(@intFromEnum(gate_w.kind));
                const dk: c_int = @intCast(@intFromEnum(down_w.kind));
                const grouped_gu = wc >= 64 and down_w.cols % 256 == 0 and downGroupedSupported(gate_w.kind) and downGroupedSupported(down_w.kind) and
                    gate_w.kind == up_w.kind and gate_w.planes == up_w.planes and gate_w.planes == down_w.planes;
                var ids = ids_dev;
                var pos = pos_dev;
                if (grouped_gu) {
                    try g.putAsync(ids_dev[0..wc], std.mem.sliceAsBytes(host_ids));
                    try g.putAsync(pos_dev[0..wc], std.mem.sliceAsBytes(host_pos));
                    try g.putAsync(tok_dev[0..wc], std.mem.sliceAsBytes(host_tok));
                } else if (meta_dev != null and meta_host != null and
                    meta_host.?.len >= 2 * wc and meta_dev.?.len >= 2 * wc)
                {
                    // 少量路由只需要槽号与位置：打包进同一块锁页缓冲，一次 H2D。
                    const ms = meta_host.?;
                    for (host_ids, 0..) |v, i| ms[i] = @bitCast(v);
                    for (host_pos, 0..) |v, i| ms[wc + i] = v;
                    try g.putAsync(meta_dev.?[0..2 * wc], std.mem.sliceAsBytes(ms[0..2 * wc]));
                    ids = meta_dev.?[0..wc];
                    pos = meta_dev.?[wc..2 * wc];
                } else {
                    try g.putAsync(ids_dev[0..wc], std.mem.sliceAsBytes(host_ids));
                    try g.putAsync(pos_dev[0..wc], std.mem.sliceAsBytes(host_pos));
                }
                if (grouped_gu) {
                    // 激活按 token 行只量化一次（hybridExpertsBatch 已写入 q_gu），
                    // 路由行通过 tok_dev 间接取同一行，避免 gather 与按路由重定量化。
                    const rc = wk_grouped_gate_up_swiglu(gate_w.device.?, up_w.device.?, gate_stride, @ptrCast(x.ptr), @as([*]u8, @ptrCast(q_gu.ptr)), swiglu.ptr, ci(gate_w.cols), ci(gate_w.rows), @ptrCast(ids.ptr), @ptrCast(tok_dev.ptr), ci(wc), ci(gate_w.planes), ci(1), kind, @ptrCast(scratch.ptr), ci(1), g.rawStream());
                    if (rc != 0) return error.CudaMatvecFailed;
                    const rc2 = wk_grouped_down_prefill(down_w.device.?, down_stride, swiglu.ptr, value.ptr, ci(down_w.cols), ci(down_w.rows), @ptrCast(ids.ptr), null, ci(wc), ci(down_w.planes), dk, @ptrCast(q_down.ptr), @ptrCast(scratch.ptr), g.rawStream());
                    if (rc2 != 0) return error.CudaMatvecFailed;
                } else {
                    try g.gatherRoutedRows(packed_in[0 .. wc * d], x, pos[0..wc], d, top);
                    const rc = wk_selected_swiglu(gate_w.device.?, up_w.device.?, gate_stride, packed_in.ptr, @ptrCast(q_gu.ptr), swiglu.ptr, ci(gate_w.cols), ci(gate_w.rows), kind, @ptrCast(ids.ptr), ci(wc), 1, g.rawStream());
                    if (rc != 0) return error.CudaMatvecFailed;
                    const rc2 = if (wc >= 64 and downGroupedSupported(down_w.kind))
                        wk_grouped_experts(down_w.device.?, down_stride, swiglu.ptr, value.ptr, ci(down_w.cols), ci(down_w.rows), @ptrCast(ids.ptr), ci(wc), 1, ci(down_w.planes), dk, @ptrCast(q_down.ptr), @ptrCast(scratch.ptr), g.rawStream())
                    else
                        // 少量路由直接逐槽点积。Q2_0 也使用此路径。
                        wk_graph_indexed(down_w.device.?, down_stride, swiglu.ptr, q_down.ptr, value.ptr, ci(down_w.cols), ci(down_w.rows), dk, @ptrCast(ids.ptr), ci(wc), 1, g.rawStream());
                    if (rc2 != 0) return error.CudaMatvecFailed;
                }
                try g.scatterRoutedRows(out, value[0 .. wc * down_w.rows], pos[0..wc], d);
            }
        }
        /// 根据最后一块提示词的实际路由补热槽。当前层接下来直接使用新槽，
        /// 同一专家无需先上传到波次槽、再为解码上传一次。
        fn refreshPromptCache(s: *Session, g: *G, w: Layer, c: *CacheLayer, routes: []const c_int, counts: []usize) !void {
            if (c.resident_capacity == 0) return;
            const a = std.heap.page_allocator;
            const ranking = try a.alloc(usize, counts.len);
            defer a.free(ranking);
            const keep = try a.alloc(bool, counts.len);
            defer a.free(keep);
            @memset(keep, false);
            @memset(counts, 0);
            for (routes) |route| {
                if (route < 0 or @as(usize, @intCast(route)) >= counts.len) return error.InvalidExpert;
                counts[@intCast(route)] += 1;
            }
            for (ranking, 0..) |*expert, index| expert.* = index;
            const Rank = struct {
                counts: []const usize,
                slots: []const i16,
                fn hotter(rank: @This(), lhs: usize, rhs: usize) bool {
                    if (rank.counts[lhs] != rank.counts[rhs]) return rank.counts[lhs] > rank.counts[rhs];
                    const lhs_cached = rank.slots[lhs] >= 0;
                    const rhs_cached = rank.slots[rhs] >= 0;
                    if (lhs_cached != rhs_cached) return lhs_cached;
                    return lhs < rhs;
                }
            };
            std.mem.sort(usize, ranking, Rank{ .counts = counts, .slots = c.slot_of }, Rank.hotter);
            const hottest = ranking[0..@min(c.resident_capacity, ranking.len)];
            for (hottest) |expert| {
                if (counts[expert] == 0) break;
                keep[expert] = true;
            }
            const up = w.experts.b orelse return error.InvalidConfig;
            const cu = c.up orelse return error.InvalidConfig;
            var victim: usize = 0;
            for (hottest) |expert| {
                if (!keep[expert]) break;
                if (c.slot_of[expert] >= 0) continue;
                const slot = if (c.next < c.resident_capacity) c.next else blk: {
                    while (victim < c.resident_capacity and c.slot_expert[victim] >= 0 and
                        keep[@intCast(c.slot_expert[victim])]) : (victim += 1)
                    {}
                    if (victim == c.resident_capacity) return error.InvalidConfig;
                    break :blk victim;
                };
                if (c.slot_expert[slot] >= 0) c.slot_of[@intCast(c.slot_expert[slot])] = -1;
                c.slot_expert[slot] = -1;
                for ([_]Matrix{ w.experts.a, up, w.down }, [_]Matrix{ c.gate, cu, c.down }) |src, dst| {
                    const stride = planeBytes(src);
                    try g.putBytesAsync(dst.device.? + slot * stride, src.bytes[expert * stride ..][0..stride]);
                }
                c.slot_expert[slot] = @intCast(expert);
                c.slot_of[expert] = @intCast(slot);
                c.slot_age[slot] = s.e.tick;
                if (slot == c.next) c.next += 1;
            }
        }

        /// 预填充的专家执行：热专家走常驻槽，冷专家按波次上传到整层复用的
        /// 波次槽，全部路由都在设备上算完；CPU 只兜底没有进波次的路由。
        /// 路由次数相同的专家使用相同估价。按频次从高到低分给上传流，
        /// 一直分到预计的 CPU 与 DMA 较慢一侧不能再缩短。
        fn balanceShortExperts(counts: []usize, rows: usize, slots: usize, histogram: []usize) void {
            @memset(histogram, 0);
            // 成本模型可通过环境变量微调（仅为 A/B 调试）：CPU 处理一次路由
            // 记 cpu_scale，单个专家固定开销 cpu_base；GPU 处理一个专家记 gpu_w。
            const env = @import("../process_env.zig");
            const gpu_w: f32 = if (env.get("WUKONG_QWEN4_BAL_GPU")) |v| std.fmt.parseFloat(f32, v) catch 4.0 else 4.0;
            const cpu_scale: f32 = if (env.get("WUKONG_QWEN4_BAL_CPU_SCALE")) |v| std.fmt.parseFloat(f32, v) catch 1.0 else 1.0;
            const cpu_base: f32 = if (env.get("WUKONG_QWEN4_BAL_CPU_BASE")) |v| std.fmt.parseFloat(f32, v) catch 2.0 else 2.0;
            var cpu_cost: f32 = 0;
            for (counts) |hits| {
                if (hits == 0) continue;
                histogram[hits] += 1;
                cpu_cost += cpu_scale * @as(f32, @floatFromInt(hits)) + cpu_base;
            }
            var gpu_cost: f32 = 0;
            var selected: usize = 0;
            var boundary = rows;
            var boundary_selected: usize = 0;
            while (boundary != 0) : (boundary -= 1) {
                boundary_selected = 0;
                while (boundary_selected < histogram[boundary]) : (boundary_selected += 1) {
                    const next_cpu = cpu_cost - (cpu_scale * @as(f32, @floatFromInt(boundary)) + cpu_base);
                    const next_gpu = gpu_cost + gpu_w;
                    if (selected == slots or @max(next_cpu, next_gpu) >= @max(cpu_cost, gpu_cost)) break;
                    cpu_cost = next_cpu;
                    gpu_cost = next_gpu;
                    selected += 1;
                }
                if (boundary_selected != histogram[boundary]) break;
            }
            for (counts) |*hits| {
                if (hits.* > boundary) continue;
                if (hits.* == boundary and boundary_selected > 0) {
                    boundary_selected -= 1;
                } else {
                    hits.* = 0;
                }
            }
        }

        fn hybridExpertsBatch(s: *Session, g: *G, w: Layer, layer_id: usize, x: V, ids: V) !V {
            const e = s.e;
            const n = s.rows;
            const k = e.top;
            const d = e.d;
            const count = n * k;
            const up_w = w.experts.b orelse return error.InvalidConfig;
            if (k > 16 or count == 0) return error.InvalidConfig;
            const kinds_ok = w.experts.a.kind == up_w.kind and groupedPrefillGateKind(w.experts.a.kind) and
                groupedPrefillDownKind(w.down.kind) and w.experts.a.cols % 256 == 0 and
                w.experts.a.rows % 16 == 0 and w.down.rows % 16 == 0 and
                !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_GROUPED_PREFILL") orelse "1", "0");
            // 整层权重已由预取流停在显存双缓冲里时可直接走分组计算，不再
            // 依赖波次槽；长提示分组预填充会提前归还波次槽以给临时区腾显存。
            if (kinds_ok and e.pf_active and layer_id < s.layers.len and e.pf_buf != null and
                e.expertLayerPinned(w) and n >= 1)
                return s.hybridExpertsBatchStream(g, w, layer_id, x, ids);
            const grouped_ok = n >= CudaGraph.grouped_prefill_min and s.wave_upload != null and s.pin_batch != null and
                e.stage_gate_dev != null and e.stage_slots >= 2 and e.cache != null and e.expertLayerPinned(w) and kinds_ok;
            if (grouped_ok) {
                // 预取流只覆盖主干层；NextN 层走波次槽分组路径，不能读 trunk
                // 的 pf_buf 半区。
                return s.hybridExpertsBatchGrouped(g, w, layer_id, x, ids);
            }
            const out = g.tmp(count * d);
            // cpu_dev 在 CPU 结果上传前是空闲的：GPU 路径把它同时当作
            // 少量路由回退的 packed_rows 与 down 输出 value（同流串行，互不重叠），
            // 省掉两份 count*d 临时区（batch=2048 时约 256 MiB）。
            const cpu_dev = g.tmp(count * d);
            const route_ids = g.tmp(count);
            const route_pos = g.tmp(count);
            const route_tok = g.tmp(count);
            // 少量路由的槽号与位置可打包成一次 H2D；该区不参与 CPU 散射。
            const route_meta = g.tmp(2 * count);
            // 量化缓冲按 q8_K 上界（292 B / 256 元素）分配；32 元素块的
            // q8_0 激活（IQ4_NL down）也装得下。
            const q_gu = g.tmp(quantScratchFloats(count, w.experts.a.cols));
            const q_down = g.tmp(quantScratchFloats(count, w.down.cols));
            // gate/up 面板内核按 64 路由槽铺 tile，scratch 同时要覆盖它和 down 的
            // grouped_iq 布局（后者按类型宽度 32/16）。
            const panel_tiles = @min(count, count / 64 + @max(w.experts.a.planes, w.down.planes));
            const panel_ints: c_int = @intCast(1 + panel_tiles * 65);
            const scratch_len: usize = @intCast(@max(1, @max(wk_expert_tile_ints(ci(count), ci(w.down.planes), @intCast(@intFromEnum(w.down.kind))), panel_ints)));
            const scratch = g.tmp(scratch_len);
            const swiglu_buf = g.tmp(count * w.experts.a.rows);
            if (!g.recording) return out;
            const a = s.expert_arena.allocator();
            _ = s.expert_arena.reset(.retain_capacity);
            // 草稿/单词解码可能已把换入拷贝排进常驻线程；等它结束再复用请求表。
            if (s.adapt_job_submitted) {
                s.worker.wait();
                s.adapt_job_submitted = false;
            }
            s.adapt_request_count = 0;
            const c: ?*CacheLayer = if (e.cache) |*expert_cache| &expert_cache.layers[layer_id] else null;
            const short_buffers = if (s.phase == .last or s.phase == .prompt) s.short_buffers else null;
            // 验证批（n=2）复用单行解码的锁页元数据/结果缓冲：WDDM 上
            // 可分页的小 H2D/D2H 每次都会串行等待，40 层累计可达数毫秒。
            const pinned_experts = short_buffers == null and
                s.pin_routes != null and s.pin_slots != null and s.pin_mask != null and
                s.pin_stage_ids != null and s.pin_stage_pos != null and s.pin_cpu != null and
                s.pin_routes.?.len >= count and s.pin_slots.?.len >= count and
                s.pin_mask.?.len >= count and s.pin_stage_ids.?.len >= count and
                s.pin_stage_pos.?.len >= count and s.pin_cpu.?.len >= count * d;
            const routes = if (short_buffers) |buf| buf.routes[0..count] else if (pinned_experts) s.pin_routes.?[0..count] else try a.alloc(c_int, count);
            defer if (short_buffers == null and !pinned_experts) a.free(routes);
            const pinned_inputs = s.pin_batch != null and s.pin_batch.?.len >= n * d;
            const host_inputs = if (pinned_inputs) s.pin_batch.?[0 .. n * d] else try a.alloc(f32, n * d);
            defer if (!pinned_inputs) a.free(host_inputs);
            const cpu_result = if (short_buffers) |buf| buf.cpu_values[0 .. count * d] else if (pinned_experts) s.pin_cpu.?[0 .. count * d] else try a.alloc(f32, count * d);
            defer if (short_buffers == null and !pinned_experts) a.free(cpu_result);
            const placement = try a.alloc(ExpertPlacement, count);
            defer a.free(placement);
            const host_ids = if (short_buffers) |buf| buf.ids[0..count] else if (pinned_experts) s.pin_slots.?[0..count] else try a.alloc(c_int, count);
            defer if (short_buffers == null and !pinned_experts) a.free(host_ids);
            const host_pos = if (short_buffers) |buf| buf.positions[0..count] else if (pinned_experts) s.pin_mask.?[0..count] else try a.alloc(u32, count);
            defer if (short_buffers == null and !pinned_experts) a.free(host_pos);
            const host_tok = if (pinned_experts) s.pin_stage_ids.?[0..count] else try a.alloc(c_int, count);
            defer if (!pinned_experts) a.free(host_tok);
            const cpu_pos = if (short_buffers) |buf| buf.cpu_positions[0..count] else if (pinned_experts) s.pin_stage_pos.?[0..count] else try a.alloc(u32, count);
            defer if (short_buffers == null and !pinned_experts) a.free(cpu_pos);
            const counts = try a.alloc(usize, w.experts.a.planes);
            defer a.free(counts);
            const wave_of = try a.alloc(i32, w.experts.a.planes);
            defer a.free(wave_of);
            const tg = if (prof_on) nowNs() else 0;
            const pending_shared = s.pending_shared_exec;
            s.pending_shared_exec = null;
            var inputs_ready = false;
            if (pending_shared) |shared_exec| {
                // 共享专家不依赖路由：排在读回之后，与主机选路和 CPU 冷专家并行。
                try g.getAsync(std.mem.sliceAsBytes(routes), ids);
                try g.getAsync(std.mem.sliceAsBytes(host_inputs), x);
                try g.recordRoute();
                try G.launchGraph(g, shared_exec);
                try g.waitRoute();
                inputs_ready = true;
            } else {
                try g.get(std.mem.sliceAsBytes(routes), ids);
            }
            if (tg != 0) {
                cgw_get_ns += nowNs() - tg;
                if (trace_ev[5] != null and trace_ev[6] != null) {
                    var ms: f32 = 0;
                    if (cudaEventElapsedTime(&ms, trace_ev[5], trace_ev[6]) == 0)
                        trace_dense_ns += @intFromFloat(@max(ms, 0) * 1e6);
                }
            }
            @memset(placement, .cpu);
            // 常驻热专家先收集到同一波次。
            var hot: usize = 0;
            if (c) |lc| {
                // 预填充批次直接把本层出现最多的专家灌进空的热专家槽：
                // 首个批次就能在 GPU 上算掉大部分路由，槽位随后被生成阶段复用。
                // 之前校准阶段槽位一直空着，预填充只能依赖 32 个波次槽。
                const pref_env = std.fmt.parseInt(usize, @import("../process_env.zig").get("WUKONG_QWEN4_PREFILL_HOT_SLOTS") orelse "0", 10) catch 0;
                const pref_cap = if (pref_env == 0 or pref_env > lc.resident_capacity) lc.resident_capacity else pref_env;
                if ((s.phase == .prompt or s.phase == .last) and n > 1 and lc.next < pref_cap) {
                    @memset(counts, 0);
                    for (routes) |route| {
                        if (route < 0 or @as(usize, @intCast(route)) >= counts.len) return error.InvalidExpert;
                        counts[@intCast(route)] += 1;
                    }
                    const used = try a.alloc(bool, counts.len);
                    defer a.free(used);
                    for (lc.slot_of, 0..) |slot, i| used[i] = slot >= 0;
                    var picked: [64]usize = undefined;
                    var npicked: usize = 0;
                    while (lc.next + npicked < pref_cap and npicked < picked.len) {
                        var best: usize = counts.len;
                        var best_hits: usize = 0;
                        for (counts, 0..) |hits, ex| if (!used[ex] and hits > best_hits) {
                            best = ex;
                            best_hits = hits;
                        };
                        if (best == counts.len) break;
                        used[best] = true;
                        picked[npicked] = best;
                        npicked += 1;
                    }
                    const thf = if (prof_on) nowNs() else 0;
                    if (npicked != 0) {
                        const gp = planeBytes(w.experts.a);
                        const up = w.experts.b.?;
                        const up_bytes = planeBytes(up);
                        const dp = planeBytes(w.down);
                        const sb = e.stage_slot_bytes;
                        if (e.expertLayerPinned(w)) {
                            // 已注册为锁页的专家页可直接由 DMA 读取，省掉主机拷贝。
                            for (picked[0..npicked]) |ex| {
                                const slot = lc.next;
                                lc.next += 1;
                                if (cudaMemcpyAsync(lc.gate.device.? + slot * gp, w.experts.a.bytes[ex * gp ..].ptr, gp, 1, g.rawStream()) != 0 or
                                    cudaMemcpyAsync(lc.up.?.device.? + slot * up_bytes, up.bytes[ex * up_bytes ..].ptr, up_bytes, 1, g.rawStream()) != 0 or
                                    cudaMemcpyAsync(lc.down.device.? + slot * dp, w.down.bytes[ex * dp ..].ptr, dp, 1, g.rawStream()) != 0)
                                    return error.CudaUploadFailed;
                                lc.slot_of[ex] = @intCast(slot);
                                lc.slot_expert[slot] = @intCast(ex);
                                lc.slot_age[slot] = e.tick;
                                prom_direct_n += 1;
                            }
                        } else if (e.stage_pin != null and e.host_o != null and sb != 0 and
                            gp + up_bytes + dp <= sb and e.stage_pin.?.len >= 8 * sb)
                        {
                            const HotCopy = struct {
                                pin: []u8,
                                sb: usize,
                                layer_w: Layer,
                                experts: []const usize,
                                const splits = 16;
                                fn run(raw: *anyopaque, idx: usize) void {
                                    const self: *@This() = @ptrCast(@alignCast(raw));
                                    const lw = self.layer_w;
                                    const uw = lw.experts.b.?;
                                    const gpb = planeBytes(lw.experts.a);
                                    const ub = planeBytes(uw);
                                    const dpb = planeBytes(lw.down);
                                    const per_expert = 3 * splits;
                                    const ex_i = idx / per_expert;
                                    const rem = idx % per_expert;
                                    const which = rem / splits;
                                    const part = rem % splits;
                                    const ex = self.experts[ex_i];
                                    const total = gpb + ub + dpb;
                                    const src: [*]const u8 = if (which == 0)
                                        lw.experts.a.bytes.ptr + ex * gpb
                                    else if (which == 1)
                                        uw.bytes.ptr + ex * ub
                                    else
                                        lw.down.bytes.ptr + ex * dpb;
                                    const base: usize = if (which == 0) 0 else if (which == 1) gpb else gpb + ub;
                                    const size: usize = if (which == 0) gpb else if (which == 1) ub else dpb;
                                    const lo = part * size / splits;
                                    const hi = (part + 1) * size / splits;
                                    _ = total;
                                    @memcpy(self.pin[ex_i * self.sb + base + lo ..][0 .. hi - lo], src[lo..hi]);
                                }
                            };
                            const pin = e.stage_pin.?;
                            var base: usize = 0;
                            var batch_no: usize = 0;
                            while (base < npicked) : (batch_no += 1) {
                                const nb: usize = @min(@as(usize, 4), npicked - base);
                                const off = (batch_no & 1) * 4;
                                // 双缓冲：本批写另一半锁页槽，与上一批 DMA 重叠。
                                for (0..nb) |j| {
                                    if (e.stage_pin_events[off + j]) |ev| {
                                        _ = cudaEventSynchronize(ev);
                                    }
                                }
                                const batch_pin = pin[off * sb ..];
                                var work = HotCopy{ .pin = batch_pin, .sb = sb, .layer_w = w, .experts = picked[base..][0..nb] };
                                // 每专家拆成 3×16 个子块，任务数足够多才能绕过 pool 的 16 行对齐，
                                // 让 8 个线程并行承担 mmap 页故障与拷贝。
                                const tasks = nb * 3 * HotCopy.splits;
                                if (e.host_o) |*ho| ho.parallelMapWithMinChunk(&work, HotCopy.run, tasks, 1) else for (0..tasks) |j| HotCopy.run(&work, j);
                                for (0..nb) |j| {
                                    const ex = picked[base + j];
                                    const slot = lc.next;
                                    lc.next += 1;
                                    const at = j * sb;
                                    if (cudaMemcpyAsync(lc.gate.device.? + slot * gp, batch_pin[at..].ptr, gp, 1, g.rawStream()) != 0 or
                                        cudaMemcpyAsync(lc.up.?.device.? + slot * up_bytes, batch_pin[at + gp ..].ptr, up_bytes, 1, g.rawStream()) != 0 or
                                        cudaMemcpyAsync(lc.down.device.? + slot * dp, batch_pin[at + gp + up_bytes ..].ptr, dp, 1, g.rawStream()) != 0)
                                        return error.CudaUploadFailed;
                                    if (e.stage_pin_events[off + j]) |ev| _ = cudaEventRecord(ev, g.rawStream());
                                    lc.slot_of[ex] = @intCast(slot);
                                    lc.slot_expert[slot] = @intCast(ex);
                                    lc.slot_age[slot] = e.tick;
                                    prom_ring_n += 1;
                                }
                                base += nb;
                            }
                        } else {
                            for (picked[0..npicked]) |ex| {
                                const slot = lc.next;
                                lc.next += 1;
                                try e.promoteAsync(g.rawStream(), layer_id, ex, slot, true);
                            }
                        }
                    }
                    if (thf != 0) cg_hotfill_ns += nowNs() - thf;
                }
                if (e.prompt_cache and s.phase == .last and n >= 128 and e.expertLayerPinned(w))
                    try s.refreshPromptCache(g, w, lc, routes, counts);
                for (routes, 0..) |route, pos| {
                    if (route < 0 or @as(usize, @intCast(route)) >= lc.slot_of.len) return error.InvalidExpert;
                    const expert: usize = @intCast(route);
                    touchExpert(lc, expert, e.tick);
                    if (lc.slot_of[expert] < 0 and !e.cache.?.calibrate and
                        lc.heat[expert] >= e.cache.?.promote_at and lc.next < lc.resident_capacity)
                    {
                        const fresh = lc.next;
                        lc.next += 1;
                        try e.promoteAsync(g.rawStream(), layer_id, expert, fresh, false);
                    }
                    // 槽已满时按 LRU/频率自适应换入解码期反复命中的冷专家。
                    // 换入延迟到下一轮生效，本轮仍走 CPU 冷路径。
                    if (lc.slot_of[expert] < 0) {
                        const evicted = lc.evict_tick[expert];
                        const cooled = e.tick >= evicted and e.tick - evicted >= e.adapt_cooldown;
                        if (!e.cache.?.calibrate and lc.heat[expert] >= e.adapt_at and
                            lc.crf[expert] >= e.adapt_crf and cooled and
                            (e.adapt_unpinned or e.expertLayerPinned(w)))
                        {
                            _ = try s.adaptSlot(g, w, layer_id, expert);
                        }
                    }
                    const slot = lc.slot_of[expert];
                    if (slot >= 0) {
                        // 本轮已经用到的槽不能被换出，拷贝流写入不能和本层计算冲突。
                        if (slot < lc.slot_age.len) lc.slot_age[@intCast(slot)] = e.tick;
                        host_ids[hot] = slot;
                        host_pos[hot] = @intCast(pos);
                        host_tok[hot] = @intCast(pos / k);
                        placement[pos] = .resident;
                        hot += 1;
                    }
                }
                if (s.adapt_request_count != 0) {
                    // 锁页专家只是把 DMA 排上拷贝流，主机代价很小；换下一轮激活。
                    s.runAdaptCopies();
                    s.adapt_request_count = 0;
                }
            }
            if (prof_on) {
                cg_expert_hot += hot;
                cg_expert_cold += count - hot;
            }
            // 先把路由分完。CPU 读取固定的掩码，GPU 提交波次时只改自己的计数和槽映射。
            @memset(counts, 0);
            const stage_available = e.stage_gate_dev != null;
            const configured_hits = std.fmt.parseInt(usize, @import("../process_env.zig").get("WUKONG_QWEN4_STAGE_MIN_HITS") orelse "8", 10) catch 8;
            // 路由足够多的专家才值得上传。门槛为零时仍只上传本批用到的专家。
            const direct_dma = e.expertLayerPinned(w);
            const suffix_verify = s.phase == .verify and e.suffix_ngram != 0 and direct_dma;
            // 小批验证尽量避免冷专家的激活读回，同时保留稀疏路由的 CPU 并行路径。
            const balanced = (s.phase == .prompt or s.phase == .last) and
                (std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_BALANCE") orelse "1", "1"));
            const min_hits = if (balanced) 1 else @max(1, if (suffix_verify) @min(configured_hits, 3) else configured_hits);
            if (stage_available) {
                for (routes, placement) |route, place| {
                    if (place == .resident) continue;
                    if (route < 0 or @as(usize, @intCast(route)) >= counts.len) return error.InvalidExpert;
                    counts[@intCast(route)] += 1;
                }
                if (balanced) {
                    const histogram = try a.alloc(usize, n + 1);
                    defer a.free(histogram);
                    balanceShortExperts(counts, n, e.stage_slots, histogram);
                }
            }
            var cpu_rows = count - hot;
            if (stage_available) {
                for (routes, placement) |route, *place| {
                    if (place.* == .resident or counts[@intCast(route)] < min_hits) continue;
                    place.* = .staged;
                    cpu_rows -= 1;
                }
            }
            const stage_selected: ?[]usize = if (e.stage_gate_dev != null) try a.alloc(usize, e.stage_slots) else null;
            // 平衡后的预填充波次最多一波。趁主机线程池尚未被 CPU 专家占用，
            // 先把整波专家并行拷入锁页暂存区，之后只需异步 DMA 与 GPU 计算，
            // CSV 拷贝不再落在主线程上串行执行。
            var wave_pin_ready = false;
            if (stage_available and balanced and !direct_dma and s.wave_pin != null and s.wave_event != null) {
              if (stage_selected) |sel| {
                var nsel: usize = 0;
                for (counts, 0..) |hits, expert| {
                    if (hits < min_hits or nsel == e.stage_slots) continue;
                    sel[nsel] = expert;
                    nsel += 1;
                }
                if (nsel != 0) {
                    if (s.wave_event) |ev| _ = cudaEventSynchronize(ev);
                    const WaveCopy = struct {
                        pin: []u8,
                        slot_bytes: usize,
                        gate_stride: usize,
                        up_stride: usize,
                        layer_w: Layer,
                        experts: []const usize,
                        const splits = 8;
                        fn run(raw: *anyopaque, idx: usize) void {
                            const self: *@This() = @ptrCast(@alignCast(raw));
                            const lw = self.layer_w;
                            const uw = lw.experts.b.?;
                            const gpb = planeBytes(lw.experts.a);
                            const ub = planeBytes(uw);
                            const dpb = planeBytes(lw.down);
                            const per_expert = 3 * splits;
                            const ex_i = idx / per_expert;
                            const rem = idx % per_expert;
                            const which = rem / splits;
                            const part = rem % splits;
                            const ex = self.experts[ex_i];
                            const size: usize = if (which == 0) gpb else if (which == 1) ub else dpb;
                            const lo = part * size / splits;
                            const hi = (part + 1) * size / splits;
                            const src: [*]const u8 = if (which == 0)
                                lw.experts.a.bytes.ptr + ex * gpb
                            else if (which == 1)
                                uw.bytes.ptr + ex * ub
                            else
                                lw.down.bytes.ptr + ex * dpb;
                            const base = ex_i * self.slot_bytes +
                                (if (which == 0) 0 else if (which == 1) self.gate_stride else self.gate_stride + self.up_stride) + lo;
                            @memcpy(self.pin[base..][0 .. hi - lo], src[lo..hi]);
                        }
                    };
                    const pin = s.wave_pin.?;
                    var work = WaveCopy{
                        .pin = pin,
                        .slot_bytes = e.stage_slot_bytes,
                        .gate_stride = e.stage_gate_stride,
                        .up_stride = e.stage_up_stride,
                        .layer_w = w,
                        .experts = sel[0..nsel],
                    };
                    const tasks = nsel * 3 * WaveCopy.splits;
                    if (e.host_o) |*ho| {
                        ho.parallelMapWithMinChunk(&work, WaveCopy.run, tasks, 1);
                    } else {
                        for (0..tasks) |j| WaveCopy.run(&work, j);
                    }
                    wave_pin_ready = true;
                }
              }
            }

            var job: CpuExpertBatchJob = .{
                .session = s,
                .weights = w,
                .routes = routes,
                .inputs = host_inputs,
                .result = cpu_result,
                .placement = placement,
                .positions = cpu_pos,
            };
            var worker_started = false;
            // 读回激活会等待同一条 CUDA 流。把它排在专家上传和 kernel 之前，
            // 避免读回把本层流水排空。CPU 任务交给会话常驻线程，与随后
            // 排入的 GPU 波次并行；出错返回也要等它结束再释放输入和结果。
            defer if (worker_started) s.worker.wait();
            if (cpu_rows != 0) {
                const ti = if (prof_on) nowNs() else 0;
                if (!inputs_ready) try g.get(std.mem.sliceAsBytes(host_inputs), x);
                if (ti != 0) cgw_get_ns += nowNs() - ti;
                if (cpu_rows < count) worker_started = s.worker.submit(&job, CpuExpertBatchJob.runTask);
            }
            // 设备专家波次共用同一份按 token 量化的激活；路由行只存 token 下标。
            if (g.recording) try s.groupedQuantizeActivation(g, x, q_gu, n, w.experts.a.cols);

            if (hot != 0) {
                const lc = c.?;
                const lu = lc.up orelse return error.InvalidConfig;
                try gpuRouteWave(g, lc.gate, lu, lc.down, planeBytes(lc.gate), planeBytes(lu), planeBytes(lc.down), x, cpu_dev, route_ids, route_pos, route_tok, host_ids[0..hot], host_pos[0..hot], host_tok[0..hot], out, k, scratch, q_gu, q_down, swiglu_buf, cpu_dev, route_meta, s.pin_meta);
            }
            // 冷专家分批上传，复用各层共用的波次槽。
            if (e.stage_gate_dev) |gbase| {
                const ubase = e.stage_up_dev orelse return error.InvalidConfig;
                const dbase = e.stage_down_dev orelse return error.InvalidConfig;
                const slots = e.stage_slots;
                const sg = Matrix{ .bytes = w.experts.a.bytes[0 .. planeBytes(w.experts.a) * slots], .device = gbase, .cols = w.experts.a.cols, .rows = w.experts.a.rows, .planes = slots, .kind = w.experts.a.kind };
                const su = Matrix{ .bytes = up_w.bytes[0 .. planeBytes(up_w) * slots], .device = ubase, .cols = up_w.cols, .rows = up_w.rows, .planes = slots, .kind = up_w.kind };
                const sd = Matrix{ .bytes = w.down.bytes[0 .. planeBytes(w.down) * slots], .device = dbase, .cols = w.down.cols, .rows = w.down.rows, .planes = slots, .kind = w.down.kind };
                std.debug.assert(slots > 0);
                const selected = stage_selected orelse return error.InvalidConfig;
                const gate_plane = planeBytes(w.experts.a);
                const up_plane = planeBytes(up_w);
                const down_plane = planeBytes(w.down);
                // 读回本层路由已等完上一层。首波可在独立流上传，后续波次
                // 复用同一设备缓冲，按计算流顺序覆盖。
                var first_upload = if (direct_dma and (s.phase == .last or s.phase == .prompt)) s.short_upload else null;
                var submitted = hot;
                var use_wave_pin = wave_pin_ready;
                while (true) {
                    @memset(wave_of, -1);
                    var picked: usize = 0;
                    for (counts, 0..) |hits, expert| {
                        if (hits < min_hits or picked == slots) continue;
                        wave_of[expert] = @intCast(picked);
                        selected[picked] = expert;
                        picked += 1;
                    }
                    if (picked == 0) break;
                    const from_wave_pin = use_wave_pin;
                    use_wave_pin = false;
                    const tu = if (prof_on) nowNs() else 0;
                    const slot_bytes = e.stage_slot_bytes;
                    const pin = e.stage_pin.?;
                    var pin_idx: usize = 0;
                    for (selected[0..picked], 0..) |expert, slot| {
                        const gate_src = w.experts.a.bytes[expert * gate_plane ..][0..gate_plane];
                        const up_src = up_w.bytes[expert * up_plane ..][0..up_plane];
                        const down_src = w.down.bytes[expert * down_plane ..][0..down_plane];
                        const dst = slot * slot_bytes;
                        if (from_wave_pin) {
                            const wp = s.wave_pin.?;
                            const pbase = slot * slot_bytes;
                            try g.putBytesAsync(gbase + dst, wp[pbase..][0..gate_plane]);
                            try g.putBytesAsync(ubase + dst, wp[pbase + e.stage_gate_stride ..][0..up_plane]);
                            try g.putBytesAsync(dbase + dst, wp[pbase + e.stage_gate_stride + e.stage_up_stride ..][0..down_plane]);
                        } else if (first_upload) |upload| {
                            try upload.put(gbase + dst, gate_src);
                            try upload.put(ubase + dst, up_src);
                            try upload.put(dbase + dst, down_src);
                        } else if (direct_dma) {
                            // 注册的 GGUF 权重在整个会话内只读，可直接 DMA，只传实际矩阵字节。
                            try g.putBytesAsync(gbase + dst, gate_src);
                            try g.putBytesAsync(ubase + dst, up_src);
                            try g.putBytesAsync(dbase + dst, down_src);
                        } else {
                            // 主机暂存区复用前，须等本槽上一次的上传完成。
                            if (e.stage_pin_events[pin_idx]) |ev| _ = cudaEventSynchronize(ev);
                            const buf = pin[pin_idx * slot_bytes ..][0..slot_bytes];
                            @memcpy(buf[0..gate_plane], gate_src);
                            @memcpy(buf[e.stage_gate_stride ..][0..up_plane], up_src);
                            @memcpy(buf[e.stage_gate_stride + e.stage_up_stride ..][0..down_plane], down_src);
                            try g.putBytesAsync(gbase + dst, buf);
                            _ = cudaEventRecord(e.stage_pin_events[pin_idx], g.rawStream());
                            pin_idx = (pin_idx + 1) & 7;
                        }
                        counts[expert] = 0;
                        s.stage_count += 1;
                        s.stage_bytes += gate_plane + up_plane + down_plane;
                    }
                    if (from_wave_pin) {
                        if (s.wave_event) |ev| _ = cudaEventRecord(ev, g.rawStream());
                    }
                    if (first_upload) |upload| {
                        try upload.waitOnGraph(g);
                        first_upload = null;
                    }
                    if (tu != 0) cgw_upload_ns += nowNs() - tu;
                    var wc: usize = 0;
                    for (routes, placement, 0..) |route, place, pos| {
                        if (place != .staged) continue;
                        const slot = wave_of[@intCast(route)];
                        if (slot < 0) continue;
                        host_ids[submitted + wc] = slot;
                        host_pos[submitted + wc] = @intCast(pos);
                        host_tok[submitted + wc] = @intCast(pos / k);
                        wc += 1;
                    }
                    // 每波保留独立主机切片，锁页元数据在 CUDA 消费前不被覆盖。
                    if (wc != 0) try gpuRouteWave(g, sg, su, sd, e.stage_slot_bytes, e.stage_slot_bytes, e.stage_slot_bytes, x, cpu_dev, route_ids, route_pos, route_tok, host_ids[submitted..][0..wc], host_pos[submitted..][0..wc], host_tok[submitted..][0..wc], out, k, scratch, q_gu, q_down, swiglu_buf, cpu_dev, null, null);
                    submitted += wc;
                }
            }
            if (cpu_rows != 0) {
                if (worker_started) {
                    s.worker.wait();
                    worker_started = false;
                } else {
                    job.run();
                }
                try job.status;
                cgw_cpu_ns += job.elapsed_ns;
                const tm = if (prof_on) nowNs() else 0;
                // 锁页主机缓冲已映射（cudaHostAllocMapped）：GPU 直接按路由
                // 下标读取 CPU 结果散射，省掉每层两次小 H2D 的 WDDM 同步。
                if (pinned_experts) {
                    const cpu_src: V = @as([*]f32, @ptrCast(cpu_result.ptr))[0 .. cpu_rows * d];
                    const cpu_pos_v: V = @as([*]f32, @ptrCast(cpu_pos.ptr))[0..cpu_rows];
                    try g.scatterRoutedRows(out, cpu_src, cpu_pos_v, d);
                } else {
                    try g.putAsync(cpu_dev[0 .. cpu_rows * d], std.mem.sliceAsBytes(cpu_result[0 .. cpu_rows * d]));
                    try g.putAsync(route_pos[0..cpu_rows], std.mem.sliceAsBytes(cpu_pos[0..cpu_rows]));
                    try g.scatterRoutedRows(out, cpu_dev[0 .. cpu_rows * d], route_pos[0..cpu_rows], d);
                }
                if (tm != 0) cgw_merge_ns += nowNs() - tm;
            }
            return out;
        }
        /// 整层专家权重已由预取流放进显存双缓冲：路由设备表直接分组，无需主机
        /// 逐路由回读或分波次；三层投影都落在同一份连续专家权重上。
        fn hybridExpertsBatchStream(s: *Session, g: *G, w: Layer, layer_id: usize, x: V, ids: V) !V {
            const e = s.e;
            const n = s.rows;
            const k = e.top;
            const d = e.d;
            const hidden = w.experts.a.rows;
            const count = n * k;
            const out = g.tmp(count * d);
            const swiglu_buf = g.tmp(count * hidden);
            const q_gu = g.tmp(quantScratchFloats(n, w.experts.a.cols));
            // down 投影对 IQ 家族用 q8_K（292 B / 256 元素），不能按 q8_0
            // 的 34 B / 32 元素估算，否则量化写入会越界覆盖后方的 tiles 表。
            const q_down = g.tmp(quantScratchFloats(count, w.down.cols));
            const scratch = g.tmp(count * 2 + w.experts.a.planes * 70 + 256);
            if (!g.recording) return out;
            const up = w.experts.b orelse return error.InvalidConfig;
            const half = layer_id & 1;
            if (s.group_pf_first and cudaStreamWaitEvent(g.rawStream(), e.pf_ready[half].?, 0) != 0) return error.CudaExpertUploadFailed;
            try s.groupedQuantizeActivation(g, x, q_gu, n, w.experts.a.cols);
            const sample_idx: c_int = @intCast(@intFromEnum(w.experts.a.kind));
            const down_idx: c_int = @intCast(@intFromEnum(w.down.kind));
            const planes = w.experts.a.planes;
            const gp = planeBytes(w.experts.a);
            const upg = planeBytes(up);
            if (gp != upg) return error.InvalidConfig;
            const base = e.pf_buf.? + half * e.pf_region;
            const ids_c: [*]const c_int = @ptrCast(ids.ptr);
            const tok_c: [*]const c_int = @ptrCast(s.tok_map.ptr);
            if (e.heat_dev) |hb| {
                const off = layer_id * e.heat_planes;
                const hp: [*]c_uint = @ptrCast(@alignCast(hb + off * 4));
                if (wk_histogram_ids(ids_c, ci(count), ci(planes), hp, g.rawStream()) != 0)
                    return error.CudaMatvecFailed;
            }
            const rc = wk_grouped_gate_up_swiglu(base + e.pf_gate_off, base + e.pf_up_off, gp,
                @ptrCast(x.ptr), @ptrCast(q_gu.ptr), @ptrCast(swiglu_buf.ptr),
                ci(w.experts.a.cols), ci(hidden), ids_c, tok_c,
                ci(count), ci(planes), ci(n), sample_idx, @ptrCast(scratch.ptr), ci(1), g.rawStream());
            if (rc != 0) return error.CudaMatvecFailed;
            const rc2 = wk_grouped_down_prefill(base + e.pf_down_off, planeBytes(w.down),
                @ptrCast(swiglu_buf.ptr), @ptrCast(out.ptr), ci(hidden), ci(d),
                ids_c, null, ci(count), ci(planes), down_idx,
                @ptrCast(q_down.ptr), @ptrCast(scratch.ptr), g.rawStream());
            if (rc2 != 0) return error.CudaMatvecFailed;
            if (s.group_pf_last) {
                if (cudaEventRecord(e.pf_used[half].?, g.rawStream()) != 0) return error.CudaExpertUploadFailed;
                e.pf_used_valid[half] = true;
                if (layer_id + 2 < e.layers.len) try e.prefetchLayer(layer_id + 2, true);
            }
            return out;
        }
        /// 大批预填充的专家执行：路由按专家归组后走 tensor-core 分组点阵，
        /// 激活按 token 只量化一次；常驻槽与波次槽的权重读取都按专家复用。
        /// 波次槽分两半双缓冲，拷贝流把下一波权重与当前计算重叠。
        fn hybridExpertsBatchGrouped(s: *Session, g: *G, w: Layer, layer_id: usize, x: V, ids: V) !V {
            const e = s.e;
            const n = s.rows;
            const k = e.top;
            const d = e.d;
            const hidden = w.experts.a.rows;
            const count = n * k;
            const out = g.tmp(count * d);
            const swiglu_buf = g.tmp(count * hidden);
            const q_gu = g.tmp(quantScratchFloats(n, w.experts.a.cols));
            // 同上：down 的 SwiGLU 输入按 q8_K 量化（292 B / 256 元素）。
            const q_down = g.tmp(quantScratchFloats(count, w.down.cols));
            // 分组槽位表：对任意宽度/专家数都留足上界（width 最小为 8）。
            const scratch = g.tmp(count * 2 + w.experts.a.planes * 70 + 256);
            const dev_ids = g.tmp(count);
            const dev_pos = g.tmp(count);
            const dev_tok = g.tmp(count);
            if (!g.recording) return out;
            const pprof = prof_on and @import("../process_env.zig").get("WUKONG_QWEN4_PPROF") != null;

            const ec = &(e.cache orelse return error.InvalidConfig);
            const lc = &ec.layers[layer_id];
            const up_w = w.experts.b orelse return error.InvalidConfig;
            const a = s.expert_arena.allocator();
            _ = s.expert_arena.reset(.retain_capacity);

            const pin_bytes = std.mem.sliceAsBytes(s.pin_batch.?);
            const need_bytes = count * 5 * @sizeOf(c_int);
            if (pin_bytes.len < need_bytes) return error.InvalidConfig;
            const base_ptr = pin_bytes.ptr;
            const host_routes: []c_int = @as([*]c_int, @ptrCast(@alignCast(base_ptr)))[0..count];
            const host_ids: []c_int = @as([*]c_int, @ptrCast(@alignCast(base_ptr + count * 4)))[0..count];
            const host_pos: []u32 = @as([*]u32, @ptrCast(@alignCast(base_ptr + count * 8)))[0..count];
            const host_tok: []c_int = @as([*]c_int, @ptrCast(@alignCast(base_ptr + count * 12)))[0..count];
            const bucket: []c_int = @as([*]c_int, @ptrCast(@alignCast(base_ptr + count * 16)))[0..count];

            const tr0 = if (pprof) nowNs() else 0;
            try g.get(std.mem.sliceAsBytes(host_routes), ids);
            if (tr0 != 0) cgp_routes_ns += nowNs() - tr0;
            const tp0 = if (pprof) nowNs() else 0;
            const planes = w.experts.a.planes;
            const counts = try a.alloc(usize, planes);
            defer a.free(counts);
            const offsets = try a.alloc(usize, planes + 1);
            defer a.free(offsets);
            const cursor = try a.alloc(usize, planes);
            defer a.free(cursor);
            const experts_list = try a.alloc(usize, planes);
            defer a.free(experts_list);
            @memset(counts, 0);
            var hot_n: usize = 0;
            for (host_routes, 0..) |route, i| {
                if (route < 0 or @as(usize, @intCast(route)) >= planes) return error.InvalidExpert;
                const ex: usize = @intCast(route);
                touchExpert(lc, ex, e.tick);
                const slot = lc.slot_of[ex];
                if (slot >= 0) {
                    host_ids[hot_n] = slot;
                    host_pos[hot_n] = @intCast(i);
                    host_tok[hot_n] = @intCast(i / k);
                    hot_n += 1;
                } else counts[ex] += 1;
            }
            offsets[0] = 0;
            for (counts, 0..) |c, ex| offsets[ex + 1] = offsets[ex] + c;
            @memcpy(cursor, offsets[0..planes]);
            for (host_routes, 0..) |route, i| {
                const ex: usize = @intCast(route);
                if (lc.slot_of[ex] >= 0) continue;
                bucket[cursor[ex]] = @intCast(i);
                cursor[ex] += 1;
            }
            var nexp: usize = 0;
            for (0..planes) |ex| if (counts[ex] > 0 and lc.slot_of[ex] < 0) {
                experts_list[nexp] = ex;
                nexp += 1;
            };
            const half_slots = e.stage_slots / 2;
            const nwaves = if (nexp == 0) 0 else (nexp + half_slots - 1) / half_slots;
            const wave_start = try a.alloc(usize, nwaves + 1);
            defer a.free(wave_start);
            const wave_count = try a.alloc(usize, nwaves + 1);
            defer a.free(wave_count);
            const wave_picked = try a.alloc(usize, nwaves + 1);
            defer a.free(wave_picked);
            var wr = hot_n;
            for (0..nwaves) |wi| {
                wave_start[wi] = wr;
                wave_picked[wi] = @min(half_slots, nexp - wi * half_slots);
                for (0..wave_picked[wi]) |j| {
                    const ex = experts_list[wi * half_slots + j];
                    for (bucket[offsets[ex]..offsets[ex + 1]]) |route_i| {
                        host_ids[wr] = @intCast(j);
                        host_pos[wr] = @intCast(route_i);
                        host_tok[wr] = @divTrunc(route_i, @as(c_int, @intCast(k)));
                        wr += 1;
                    }
                }
                wave_count[wi] = wr - wave_start[wi];
            }
            wave_start[nwaves] = wr;
            if (wr != count) return error.InvalidConfig;

            try s.groupedQuantizeActivation(g, x, q_gu, n, w.experts.a.cols);
            if (tp0 != 0) cgp_prep_ns += nowNs() - tp0;

            const sample_idx: c_int = @intCast(@intFromEnum(w.experts.a.kind));
            const down_idx: c_int = @intCast(@intFromEnum(w.down.kind));

            // 常驻槽：热专家权重已经在显存常驻槽里，直接分组计算。
            if (hot_n != 0) {
                try g.putAsync(dev_ids[0..hot_n], std.mem.sliceAsBytes(host_ids[0..hot_n]));
                try g.putAsync(dev_pos[0..hot_n], std.mem.sliceAsBytes(host_pos[0..hot_n]));
                try g.putAsync(dev_tok[0..hot_n], std.mem.sliceAsBytes(host_tok[0..hot_n]));
                const stride_gu = planeBytes(lc.gate);
                const stride_d = planeBytes(lc.down);
                const th0 = if (pprof) nowNs() else 0;
                const rc = wk_grouped_gate_up_swiglu(lc.gate.device.?, lc.up.?.device.?, stride_gu, @ptrCast(x.ptr), @ptrCast(q_gu.ptr), @ptrCast(swiglu_buf.ptr), ci(w.experts.a.cols), ci(hidden), @ptrCast(dev_ids.ptr), @ptrCast(dev_tok.ptr), ci(hot_n), ci(lc.resident_capacity), ci(n), sample_idx, @ptrCast(scratch.ptr), ci(1), g.rawStream());
                if (rc != 0) return error.CudaMatvecFailed;
                const rc2 = wk_grouped_down_prefill(lc.down.device.?, stride_d, @ptrCast(swiglu_buf.ptr), @ptrCast(out.ptr), ci(hidden), ci(d), @ptrCast(dev_ids.ptr), @ptrCast(dev_pos.ptr), ci(hot_n), ci(lc.resident_capacity), down_idx, @ptrCast(q_down.ptr), @ptrCast(scratch.ptr), g.rawStream());
                if (rc2 != 0) return error.CudaMatvecFailed;
                if (th0 != 0) { try g.sync(); cgp_hot_ns += nowNs() - th0; }
                s.stage_count += 0;
            }

            if (nwaves == 0) return out;
            const twave0 = if (pprof) nowNs() else 0;
            const u = &s.wave_upload.?;
            const slot_bytes = e.stage_slot_bytes;
            const gate_plane = planeBytes(w.experts.a);
            const up_plane = planeBytes(up_w);
            const down_plane = planeBytes(w.down);
            const UploadIssue = struct {
                fn issue(eng: *Engine, upw: Matrix, layer_w: Layer, upload: *CudaGraph.WaveUpload, wi: usize, half: usize, half_slots_v: usize, slot_bytes_v: usize, gate_plane_v: usize, up_plane_v: usize, down_plane_v: usize, list: []const usize) !void {
                    const gbase = eng.stage_gate_dev.?;
                    const ubase = eng.stage_up_dev.?;
                    const dbase = eng.stage_down_dev.?;
                    const hbase = half * half_slots_v;
                    for (0..@min(half_slots_v, list.len - wi * half_slots_v)) |j| {
                        const ex = list[wi * half_slots_v + j];
                        const global_slot = hbase + j;
                        const dst_off = global_slot * slot_bytes_v;
                        const gs = layer_w.experts.a.bytes[ex * gate_plane_v ..][0..gate_plane_v];
                        const us = upw.bytes[ex * up_plane_v ..][0..up_plane_v];
                        const ds = layer_w.down.bytes[ex * down_plane_v ..][0..down_plane_v];
                        if (cudaMemcpyAsync(gbase + dst_off, gs.ptr, gate_plane_v, 1, upload.stream) != 0 or
                            cudaMemcpyAsync(ubase + dst_off, us.ptr, up_plane_v, 1, upload.stream) != 0 or
                            cudaMemcpyAsync(dbase + dst_off, ds.ptr, down_plane_v, 1, upload.stream) != 0)
                            return error.CudaExpertUploadFailed;
                    }
                    if (cudaEventRecord(upload.copied[half], upload.stream) != 0) return error.CudaExpertUploadFailed;
                }
            };
            // 先排入第 0 波，随后每轮在计算前把下一波排入另一半。
            try UploadIssue.issue(e, up_w, w, u, 0, 0, half_slots, slot_bytes, gate_plane, up_plane, down_plane, experts_list);
            for (0..nwaves) |wi| {
                if (wi + 1 < nwaves) {
                    const next_half = (wi + 1) & 1;
                    if (wi + 1 >= 2) {
                        if (cudaStreamWaitEvent(u.stream, u.done[next_half], 0) != 0) return error.CudaExpertUploadFailed;
                    }
                    const tw0 = if (pprof) nowNs() else 0;
                    try UploadIssue.issue(e, up_w, w, u, wi + 1, next_half, half_slots, slot_bytes, gate_plane, up_plane, down_plane, experts_list);
                    if (tw0 != 0) cgp_up_ns += nowNs() - tw0;
                }
                const half = wi & 1;
                if (pprof and wi == 0) {
                    // 串行测量首波拷贝时间；其余波次仍保留重叠以观察计算耗时。
                    if (cudaStreamSynchronize(u.stream) != 0) return error.CudaExpertUploadFailed;
                }
                if (cudaStreamWaitEvent(g.rawStream(), u.copied[half], 0) != 0) return error.CudaExpertUploadFailed;
                const wc = wave_count[wi];
                const st = wave_start[wi];
                const picked = wave_picked[wi];
                try g.putAsync(dev_ids[0..wc], std.mem.sliceAsBytes(host_ids[st..][0..wc]));
                try g.putAsync(dev_pos[0..wc], std.mem.sliceAsBytes(host_pos[st..][0..wc]));
                try g.putAsync(dev_tok[0..wc], std.mem.sliceAsBytes(host_tok[st..][0..wc]));
                const hbase_off = half * half_slots * slot_bytes;
                const gbase = e.stage_gate_dev.? + hbase_off;
                const ubase = e.stage_up_dev.? + hbase_off;
                const dbase = e.stage_down_dev.? + hbase_off;
                const tc0 = if (pprof) nowNs() else 0;
                const rc = wk_grouped_gate_up_swiglu(gbase, ubase, slot_bytes, @ptrCast(x.ptr), @ptrCast(q_gu.ptr), @ptrCast(swiglu_buf.ptr), ci(w.experts.a.cols), ci(hidden), @ptrCast(dev_ids.ptr), @ptrCast(dev_tok.ptr), ci(wc), ci(picked), ci(n), sample_idx, @ptrCast(scratch.ptr), ci(1), g.rawStream());
                if (rc != 0) return error.CudaMatvecFailed;
                const rc2 = wk_grouped_down_prefill(dbase, slot_bytes, @ptrCast(swiglu_buf.ptr), @ptrCast(out.ptr), ci(hidden), ci(d), @ptrCast(dev_ids.ptr), @ptrCast(dev_pos.ptr), ci(wc), ci(picked), down_idx, @ptrCast(q_down.ptr), @ptrCast(scratch.ptr), g.rawStream());
                if (rc2 != 0) return error.CudaMatvecFailed;
                if (tc0 != 0) { try g.sync(); cgp_comp_ns += nowNs() - tc0; }
                if (cudaEventRecord(u.done[half], g.rawStream()) != 0) return error.CudaExpertUploadFailed;
                s.stage_count += picked;
                s.stage_bytes += picked * (gate_plane + up_plane + down_plane);
            }
            if (twave0 != 0) cgp_wave_ns += nowNs() - twave0;
            return out;
        }
        fn groupedQuantizeActivation(s: *Session, g: *G, x: V, q: V, n: usize, cols: usize) !void {
            _ = s;
            const rc = wk_launch_quantize_q8_K(@ptrCast(x.ptr), @ptrCast(q.ptr), ci(n * (cols / 256)), g.rawStream());
            if (rc != 0) return error.CudaMatvecFailed;
        }
        /// 预填充结束后把按整批宽分配的嵌入/PLE 输入缓冲缩到解码单行，
        /// 释放出的显存由 resumeExpertCache 转成更多常驻专家槽。
        fn shrinkPrefillBuffers(s: *Session, g: *G) !void {
            const e = s.e;
            // MTP 的验证批要写锚点 + spec_drafts 行输入，后缀草稿最多 suffix_verify_rows 行。
            const keep_rows: usize = if (e.nextn != null) s.max_verify_rows else if (e.suffix_ngram != 0) suffix_verify_rows else 1;
            if (s.embeddings.len > keep_rows * e.d) {
                g.free(s.embeddings);
                s.embeddings = try g.alloc(keep_rows * e.d);
            }
            if (s.ple_rows.len > keep_rows * e.d) {
                g.free(s.ple_rows);
                s.ple_rows = try g.alloc(keep_rows * e.d);
            }
            if (s.packed_inputs.len != 0) {
                g.free(s.packed_inputs);
                s.packed_inputs = &.{};
            }
        }
        fn releasePrefillStage(s: *Session) void {
            if (s.wave_pin) |p| {
                _ = cudaFreeHost(p.ptr);
                s.wave_pin = null;
            }
            if (s.wave_event) |ev| {
                _ = cudaEventDestroy(ev);
                s.wave_event = null;
            }
        }
        fn hotGroup(g: *G, layer_cache: *CacheLayer, gpu_input: V, gpu_ids: V, repeat: usize, f: usize) !V {
            if (layer_cache.up) |up| {
                if (try g.indexedSwiGLU(layer_cache.gate, up, layer_cache.down, gpu_input, gpu_ids, repeat)) |sw| return sw;
            }
            const both = try g.indexed(layer_cache.gate, gpu_input, gpu_ids, repeat);
            const gate, const up = if (layer_cache.up) |u| .{ both, try g.indexed(u, gpu_input, gpu_ids, repeat) } else .{ try segment(g, both, 2 * f, 0, f), try segment(g, both, 2 * f, f, f) };
            try g.swiglu(gate, up);
            return try g.indexed(layer_cache.down, gate, gpu_ids, 1);
        }
        fn ffnSharedDense(s: *Session, g: *G, w: Layer, x: V) !SharedDense {
            const e = s.e;
            const sg, const su = try g.projections(2, .{ w.sg, w.su }, .{ x, x });
            var shared: V = undefined;
            if (s.rows <= 2 and g.canPackQ8(w.sd)) {
                // 与稠密分支一致：把 SwiGLU 与 q8_0 量化融合成一步，少一次
                // kernel 启动和 f32 中间结果往返。
                const q = try g.swigluQ8(sg, su, w.sd.cols);
                shared = (try g.projQ8PackedPretok(w.sd, q, w.sd.cols, s.rows)) orelse blk: {
                    try g.swiglu(sg, su);
                    break :blk try g.proj(w.sd, sg, w.sd.rows);
                };
            } else {
                try g.swiglu(sg, su);
                shared = try g.proj(w.sd, sg, w.sd.rows);
            }
            const m = backend.Matrix{ .cols = e.d, .rows = 1, .planes = 1, .bytes = &.{}, .kind = .f32, .device = @ptrCast(@constCast(w.shared_gate.ptr)) };
            const shared_gate = try g.proj(m, x, 1);
            return .{ .shared = shared, .shared_gate = shared_gate };
        }
        fn ffnRouterDense(s: *Session, g: *G, w: Layer, x: V, gates: V) !RouterDense {
            const e = s.e;
            const logits = try g.proj(w.router, x, w.router.rows);
            const ids = g.tmp(s.rows * e.top);
            const weights = g.tmp(ids.len);
            try g.topkSoftmax(logits, ids, weights, e.top, e.expert_scale);
            return .{ .x = x, .gates = gates, .ids = ids, .weights = weights };
        }
        fn ffnDense(s: *Session, g: *G, w: Layer, x: V, gates: V) !DensePlan {
            const e = s.e;
            const sg, const su = try g.projections(2, .{ w.sg, w.su }, .{ x, x });
            var shared: V = undefined;
            if (s.rows <= 2 and g.canPackQ8(w.sd)) {
                const q = try g.swigluQ8(sg, su, w.sd.cols);
                shared = (try g.projQ8PackedPretok(w.sd, q, w.sd.cols, s.rows)) orelse blk: {
                    try g.swiglu(sg, su);
                    break :blk try g.proj(w.sd, sg, w.sd.rows);
                };
            } else {
                try g.swiglu(sg, su);
                shared = try g.proj(w.sd, sg, w.sd.rows);
            }
            const m = backend.Matrix{ .cols = e.d, .rows = 1, .planes = 1, .bytes = &.{}, .kind = .f32, .device = @ptrCast(@constCast(w.shared_gate.ptr)) };
            var shared_gate: V = undefined;
            var logits: V = undefined;
            if (try g.routerGate(w.router, m, x)) |fused| {
                shared_gate = fused.gate;
                logits = fused.logits;
            } else {
                shared_gate = try g.proj(m, x, 1);
                logits = try g.proj(w.router, x, w.router.rows);
            }
            const ids = g.tmp(s.rows * e.top);
            const weights = g.tmp(ids.len);
            try g.topkSoftmax(logits, ids, weights, e.top, e.expert_scale);
            return .{ .x = x, .shared = shared, .shared_gate = shared_gate, .gates = gates, .ids = ids, .weights = weights, .end_cursor = g.cursor };
        }
        fn ffnExpertMerge(s: *Session, g: *G, w: Layer, layer_id: usize, p: DensePlan, res: V) !void {
            const e = s.e;
            const value = blk: {
                if (e.o == .cuda and w.experts.a.device == null) {
                    const te = if (prof_on and g.isRecording() and s.rows == 1) nowNs() else 0;
                    const v = try s.hybridExperts(g, w, layer_id, p.x, p.ids);
                    if (te != 0) {
                        const ts = nowNs();
                        try g.sync();
                        const t2 = nowNs();
                        cg_expert_sync_ns += t2 - ts;
                        cg_expert_ns += t2 - te;
                        if (trace_ev[0] != null and trace_ev[1] != null and trace_ev[2] != null and trace_ev[3] != null and trace_ev[4] != null) {
                            var ms: f32 = 0;
                            if (cudaEventElapsedTime(&ms, trace_ev[0], trace_ev[1]) == 0) trace_shared_ns += @intFromFloat(@max(ms, 0) * 1e6);
                            if (cudaEventElapsedTime(&ms, trace_ev[1], trace_ev[2]) == 0) trace_gap_ns += @intFromFloat(@max(ms, 0) * 1e6);
                            if (cudaEventElapsedTime(&ms, trace_ev[2], trace_ev[3]) == 0) trace_hot_ns += @intFromFloat(@max(ms, 0) * 1e6);
                            if (cudaEventElapsedTime(&ms, trace_ev[3], trace_ev[4]) == 0) trace_merge_ns += @intFromFloat(@max(ms, 0) * 1e6);
                        }
                        if (s.phase == .decode and trace_ev[5] != null and trace_ev[6] != null) {
                            var ms: f32 = 0;
                            if (cudaEventElapsedTime(&ms, trace_ev[5], trace_ev[6]) == 0) trace_dense_ns += @intFromFloat(@max(ms, 0) * 1e6);
                        }
                    }
                    break :blk v;
                }
                if (w.experts.b) |up| if (try g.indexedSwiGLU(w.experts.a, up, w.down, p.x, p.ids, e.top)) |out| break :blk out;
                const both = try g.indexed(w.experts.a, p.x, p.ids, e.top);
                // 融合 gate/up 矩阵：直接按行切半做 SwiGLU，省去两次 2D 拷贝。
                const gate = if (w.experts.b) |u| gate_blk: {
                    const up = try g.indexed(u, p.x, p.ids, e.top);
                    try g.swiglu(both, up);
                    break :gate_blk both;
                } else try g.swigluSplit(both, 2 * w.experts.split, w.experts.split);
                break :blk try g.indexed(w.down, gate, p.ids, 1);
            };
            try g.weightedGatedAdd(res, value, p.weights, p.shared, p.shared_gate, p.gates, e.d);
        }
        fn ffn(s: *Session, g: *G, w: Layer, layer_id: usize, x: V, res: V, gates: V) !void {
            const e = s.e;
            const par = s.rows <= 2 and e.o == .cuda and w.experts.a.device != null and
                w.router.kind == .f32 and w.router.cols == e.d and w.router.rows >= 64 and e.d % 4 == 0 and
                w.sg.kind == .q8_0 and w.su.kind == .q8_0 and w.sd.kind == .q8_0 and
                w.sg.cols == w.sd.rows and w.sg.rows == w.sd.cols and w.su.cols == w.sg.cols and w.su.rows == w.sg.rows and
                g.canPackQ8(w.sg) and g.canPackQ8(w.su) and g.canPackQ8(w.sd);
            if (!par) {
                const lp = prof_on and g.isRecording() and s.rows > 1 and @import("../process_env.zig").get("WUKONG_QWEN4_PPROF") != null;
                var lt: u64 = if (lp) nowNs() else 0;
                const p = try s.ffnDense(g, w, x, gates);
                if (lt != 0) { try g.sync(); cgp_ffn_dense_ns += nowNs() - lt; lt = nowNs(); }
                try s.ffnExpertMerge(g, w, layer_id, p, res);
                if (lt != 0) { try g.sync(); cgp_ffn_expert_ns += nowNs() - lt; }
                return;
            }
            const m_gate = backend.Matrix{ .cols = e.d, .rows = 1, .planes = 1, .bytes = &.{}, .kind = .f32, .device = @ptrCast(@constCast(w.shared_gate.ptr)) };
            g.keep_temps = true;
            try g.parallelFork();
            // 分支 A（并行流）：共享专家全链路，独立于路由与稀疏专家。
            const sg, const su = try g.projections(2, .{ w.sg, w.su }, .{ x, x });
            const q_sd = try g.swigluQ8(sg, su, w.sd.cols);
            const shared = (try g.projQ8PackedPretok(w.sd, q_sd, w.sd.cols, s.rows)).?;
            g.parallelToMain();
            // 分支 B（主流程）：路由、top-k 与稀疏专家。
            var shared_gate: V = undefined;
            var logits: V = undefined;
            if (try g.routerGate(w.router, m_gate, x)) |fused| {
                shared_gate = fused.gate;
                logits = fused.logits;
            } else {
                shared_gate = try g.proj(m_gate, x, 1);
                logits = try g.proj(w.router, x, w.router.rows);
            }
            const ids = g.tmp(s.rows * e.top);
            const weights = g.tmp(ids.len);
            try g.topkSoftmax(logits, ids, weights, e.top, e.expert_scale);
            const value = blk: {
                if (w.experts.b) |up| if (try g.indexedSwiGLU(w.experts.a, up, w.down, x, ids, e.top)) |out| break :blk out;
                const both = try g.indexed(w.experts.a, x, ids, e.top);
                const gate = if (w.experts.b) |u| gate_blk: {
                    const up = try g.indexed(u, x, ids, e.top);
                    try g.swiglu(both, up);
                    break :gate_blk both;
                } else try g.swigluSplit(both, 2 * w.experts.split, w.experts.split);
                break :blk try g.indexed(w.down, gate, ids, 1);
            };
            try g.parallelJoin();
            g.keep_temps = false;
            try g.weightedGatedAdd(res, value, weights, shared, shared_gate, gates, e.d);
        }
        fn densePrefixRouter(s: *Session, g: *G, w: Layer, c: Cache, res: V) !RouterDense {
            const mark = g.cursor;
            const pre = try s.mix(g, w.pre, res);
            const y = switch (w.mixer) {
                .linear => |l| try s.linear(g, l, c, pre[0]),
                .attn => |at| try s.attention(g, at, c, pre[0], false),
            };
            try s.inject(g, res, y, pre[1]);
            g.cursor = mark;
            const post = try s.mix(g, w.post, res);
            return try s.ffnRouterDense(g, w, post[0], post[1]);
        }
        /// 录制/重放一层的稠密前缀（mixer+HC+router）与独立共享专家图。
        /// 返回 false 表示当前 scratch 基址不匹配或捕获退化，调用方走逐节点路径。
        fn denseGraphLayer(s: *Session, g: *G, w: Layer, c: Cache, layer_id: usize, res: V,
            exec: []?*anyopaque, shared_arr: []?*anyopaque, plans: []DensePlan, base_ptr: *usize) !bool
        {
            const base = @intFromPtr(g.base);
            if (exec[layer_id] != null and shared_arr[layer_id] != null) {
                if (base_ptr.* != base) return false;
                const plan = plans[layer_id];
                if (prof_on) traceMark(g.rawStream(), 5);
                try G.launchGraph(g, exec[layer_id].?);
                if (prof_on) traceMark(g.rawStream(), 6);
                s.pending_shared_exec = shared_arr[layer_id];
                g.cursor = plan.end_cursor;
                try s.ffnExpertMerge(g, w, layer_id, plan, res);
                return true;
            }
            if (exec[layer_id] != null or (base_ptr.* != 0 and base_ptr.* != base)) return false;
            // 先等上一层完成再开始捕获，图捕获不能嵌套在已有异步队列里。
            try g.sync();
            try g.graphs.ensureUnusedCapacity(g.a, 2);
            try G.beginCapture(g);
            const ro = s.densePrefixRouter(g, w, c, res) catch |err| {
                G.cancelCapture(g);
                return err;
            };
            const exec_opt = G.endCapture(g) catch |err| return err;
            if (exec_opt) |ea| {
                try G.beginCapture(g);
                const sh = s.ffnSharedDense(g, w, ro.x) catch |err| {
                    G.cancelCapture(g);
                    return err;
                };
                const shared_opt = G.endCapture(g) catch |err| return err;
                if (shared_opt) |eb| {
                    const plan = DensePlan{
                        .x = ro.x,
                        .shared = sh.shared,
                        .shared_gate = sh.shared_gate,
                        .gates = ro.gates,
                        .ids = ro.ids,
                        .weights = ro.weights,
                        .end_cursor = g.cursor,
                    };
                    exec[layer_id] = ea;
                    shared_arr[layer_id] = eb;
                    plans[layer_id] = plan;
                    base_ptr.* = base;
                    g.graphs.appendAssumeCapacity(ea);
                    g.graphs.appendAssumeCapacity(eb);
                    try G.launchGraph(g, ea);
                    s.pending_shared_exec = eb;
                    g.cursor = plan.end_cursor;
                    try s.ffnExpertMerge(g, w, layer_id, plan, res);
                    return true;
                }
            }
            return false;
        }
        fn layer(s: *Session, g: *G, w: Layer, c: Cache, layer_id: usize, res: V, kv_only: bool) !void {
            if (s.dense_enabled and g.isRecording() and !kv_only and layer_id < s.dense_exec.len) {
                if ((s.phase == .decode or s.phase == .draft) and s.rows == 1) {
                    if (try s.denseGraphLayer(g, w, c, layer_id, res, s.dense_exec, s.dense_shared, s.dense_plan, &s.dense_base)) return;
                } else if (s.phase == .verify and s.rows >= 2 and s.rows <= s.max_verify_rows) {
                    const off = (s.rows - 2) * s.dense_slots;
                    const len = s.dense_slots;
                    if (try s.denseGraphLayer(g, w, c, layer_id, res, s.vdense_exec[off..][0..len], s.vdense_shared[off..][0..len], s.vdense_plan[off..][0..len], &s.vdense_base)) return;
                }
            }
            const mark = g.cursor;
            const timed = prof_on and g.isRecording() and s.rows == 1;
            var t0: u64 = 0;
            if (timed) t0 = nowNs();
            const lprof = prof_on and g.isRecording() and s.rows > 1 and @import("../process_env.zig").get("WUKONG_QWEN4_PPROF") != null;
            var lt: u64 = if (lprof) nowNs() else 0;
            const pre = try s.mix(g, w.pre, res);
            if (timed) {
                try g.sync();
                cg_pre_ns += nowNs() - t0;
                t0 = nowNs();
            }
            if (lt != 0) { try g.sync(); cgp_lpre_ns += nowNs() - lt; lt = nowNs(); }
            const last_only = s.short_prefill and s.phase == .last and s.rows > 1 and s.nextn == null and !s.e.prompt_cache and layer_id + 1 == s.layers.len;
            const y = switch (w.mixer) {
                .linear => |l| try s.linear(g, l, c, pre[0]),
                .attn => |at| try s.attention(g, at, c, pre[0], kv_only),
            };
            if (timed) {
                try g.sync();
                cg_mix_ns += nowNs() - t0;
                t0 = nowNs();
            }
            if (lt != 0) { try g.sync(); cgp_lmix_ns += nowNs() - lt; lt = 0; }
            if (kv_only) return;
            if (last_only) {
                // 末层已经更新全批的注意力及循环状态，采样仅消费末行。
                const rows = s.rows;
                const last = res[(rows - 1) * s.e.d * s.e.hc ..];
                const last_mixed = y[(rows - 1) * s.e.d ..];
                const last_gates = pre[1][(rows - 1) * (pre[1].len / rows) ..];
                try s.inject(g, last, last_mixed, last_gates);
                g.cursor = mark;
                s.rows = 1;
                defer s.rows = rows;
                const post = try s.mix(g, w.post, last);
                return s.ffn(g, w, layer_id, post[0], last, post[1]);
            }
            if (lprof) lt = nowNs();
            var post_x: V = undefined;
            var post_inject: V = undefined;
            if (s.rows <= 2) {
                const post = try s.mixInject(g, w.post, res, y, pre[1]);
                post_x = post.x;
                post_inject = post.inject;
            } else {
                // 大批预填充在注入残差后即可复用 mixer 的整段临时区：pre/y
                // 不再需要，重置游标能显著降低逐层的 scratch 峰值。
                try s.inject(g, res, y, pre[1]);
                g.cursor = mark;
                const r = try s.mix(g, w.post, res);
                post_x = r[0];
                post_inject = r[1];
            }
            if (timed) {
                try g.sync();
                cg_post_ns += nowNs() - t0;
                t0 = nowNs();
            }
            if (lt != 0) { try g.sync(); cgp_lpost_ns += nowNs() - lt; lt = nowNs(); }
            try s.ffn(g, w, layer_id, post_x, res, post_inject);
            if (timed) {
                try g.sync();
                cg_ffn_ns += nowNs() - t0;
            }
            if (lt != 0) { try g.sync(); cgp_lffn_ns += nowNs() - lt; }
        }
        fn build(s: *Session, g: *G) !void {
            const e = s.e;
            const d = e.d;
            const wide = d * e.hc;
            const n = s.rows;
            if (s.phase == .restore) {
                for (s.caches) |c| if (c.state.len != 0) {
                    try g.copy(c.state, c.before_state);
                    try g.copy(c.hist, c.before_hist);
                };
                if (s.ple != null) try g.copy(s.ple_hist, s.ple_before);
                return;
            }
            // 接受后的补算使用验证行一的嵌入与行零的主干隐藏状态，单独录图以固定这两个行地址。
            const accepted_draft = s.phase == .accepted_draft;
            const emb = if (accepted_draft) s.embeddings[d..][0 .. n * e.d] else s.embeddings[s.prefill_row_off * d ..][0 .. n * d];
            // 设备 gather 只读控制块第 0 行；accepted_draft 使用主机上传的第 1 行
            // （已接受的草稿 token），不能经 gather 覆盖。
            if (e.embed.device != null and (s.phase == .decode or s.phase == .draft)) {
                const gathered = try g.gatherRow(e.embed, g.ctl, if (s.phase == .draft) s.prefill_row_off else 0);
                try g.copy(emb, gathered);
            }
            const cache_only = accepted_draft or s.phase == .catch_up;
            const drafting = s.phase == .draft or cache_only;
            var res: V = undefined;
            if (drafting) {
                const m = s.nextn.?;
                // MTP 的 hnorm 是对整个 hc*n_embd 残差做一次 RMSNorm（llama.cpp graph_mtp 的注释），
                // 与层内按流分组的 HC norm 不同；width 传 wide 即 streams == 1 的全局归一化。
                const hn = blk: {
                    if (!accepted_draft and s.phase == .catch_up and s.catchup_src.len != 0)
                        break :blk try s.norm(g, s.catchup_src[0 .. n * wide], m.hnorm, wide);
                    if (!accepted_draft and s.phase == .catch_up and s.catchup_tail.len != 0) {
                        const out = g.tmp(n * wide);
                        try g.streamNorm(out[0..wide], s.catchup_prev[0..wide], m.hnorm, wide, e.eps);
                        if (n > 1) try g.streamNorm(out[wide..], s.catchup_tail[0 .. (n - 1) * wide], m.hnorm, wide, e.eps);
                        break :blk out;
                    }
                    const src = if (accepted_draft)
                        s.hidden[0 .. n * wide]
                    else if (s.phase == .draft and s.draft_chain)
                        s.draft_h
                    else
                        s.shifted_hidden[0 .. n * wide];
                    break :blk try s.norm(g, src, m.hnorm, wide);
                };
                const en = g.tmp(emb.len);
                try g.norm(en, emb, m.enorm, d, e.eps);
                const cat = g.tmp(2 * n * wide);
                try g.broadcastRows(cat, en, hn, d, e.hc);
                res = try g.proj(m.proj, cat, d);
                // NextN 在所有缓存层里排在主干之后，避免误用第 0 层的槽映射。
                try s.layer(g, m.layer, s.draft_cache, e.layers.len, res, cache_only);
                if (cache_only) return;
                if (s.phase == .draft) {
                    // 多步草稿链：下一步的 h 输入来自本层 MTP 残差（res_hc）。
                    try g.copy(s.draft_h, res[0..wide]);
                }
            } else {
                res = if (s.nextn != null) s.hidden[0 .. n * wide] else g.tmp(n * wide);
                try g.broadcastRows(res, emb, null, d, e.hc);
                const mark = g.cursor;
                for (s.layers, s.caches, 0..) |w, c, i| {
                    if (s.ple) |p| if (i == p.layer) {
                        try s.embedLayer(g, p, res);
                        g.cursor = mark;
                    };
                    // 普通提示词的中间批次只需留下末层状态；草稿追赶还要读取每行的主干输出。
                    const cache_only_layer = i + 1 == s.layers.len and s.phase == .prompt and s.nextn == null;
                    try s.layer(g, w, c, i, res, cache_only_layer);
                    g.cursor = mark;
                }
                if (s.phase == .prompt) return;
            }
            const x = (try s.mix(g, if (drafting) s.nextn.?.final else s.final, if (s.phase == .verify) res else res[(n - 1) * wide ..]))[0];
            const logits = try g.proj(e.head, x, e.head.rows);
            try s.finishLogits(g, logits, drafting, n);
        }
        /// 多卡流水线 stage 的构建：首 stage 由嵌入（或 PLE 行）开始、中间 stage
        /// 从 `hidden_in` 读入、末 stage 写出 `hidden_out` 或完成 final HC + head
        /// 与末行采样。各 stage 的层、缓存与权重都绑定在自己的 `g` 上。
        /// MTP 草稿层单步（stage 路径）。`mode`: 0 = 草稿推断（输出 logits），
        /// 1 = 接受后的草稿追赶（emb 行 1 + hidden 行 0，只写草稿 KV），
        /// 2 = 预填充块的草稿追赶（全部 emb 行 + shifted_hidden，只写草稿 KV）。
        /// 与单设备 `build()` 的 drafting 分支逐行对应。
        fn stagedDraft(s: *Session, g: *G, mode: u2) !void {
            const e = s.e;
            const d = e.d;
            const wide = d * e.hc;
            const n = s.rows;
            const m = s.nextn orelse return error.InvalidPhase;
            const accepted_draft = mode == 1;
            const cache_only = mode != 0;
            const emb = if (accepted_draft) s.embeddings[d..][0 .. d] else s.embeddings[s.prefill_row_off * d ..][0 .. n * d];
            // mode 0 的嵌入由主机在末 stage 上传（e.embed 只上传在 stage 0，跨设备不可读）。
            const hn = try s.norm(g, if (accepted_draft) s.hidden[0..wide] else s.shifted_hidden[0 .. n * wide], m.hnorm, wide);
            const en = g.tmp(emb.len);
            try g.norm(en, emb, m.enorm, d, e.eps);
            const cat = g.tmp(2 * n * wide);
            try g.broadcastRows(cat, en, hn, d, e.hc);
            var res = try g.proj(m.proj, cat, d);
            try s.layer(g, m.layer, s.draft_cache, 0, res, cache_only);
            if (cache_only) return;
            const x = (try s.mix(g, m.final, res[(n - 1) * wide ..]))[0];
            const logits = try g.proj(e.head, x, e.head.rows);
            try s.finishLogits(g, logits, true, n);
        }
        fn buildStaged(s: *Session, g: *G) !void {
            const e = s.e;
            const d = e.d;
            const wide = d * e.hc;
            const n = s.rows;
            // 拒绝草稿后把递推状态/卷积历史回滚到 verify 第 0 行之后（与 build() 一致）。
            if (s.phase == .restore) {
                for (s.caches) |c| {
                    if (c.state.len != 0) {
                        try g.copy(c.state, c.before_state);
                        try g.copy(c.hist, c.before_hist);
                    }
                }
                if (s.ple != null and s.ple_before.len != 0) try g.copy(s.ple_hist, s.ple_before);
                return;
            }
            if (s.phase == .draft or s.phase == .accepted_draft or s.phase == .catch_up) {
                try s.stagedDraft(g, if (s.phase == .draft) 0 else if (s.phase == .accepted_draft) 1 else 2);
                return;
            }
            const has_nextn = s.mtp_on and s.nextn != null;
            var res: V = undefined;
            if (s.pipe_idx == 0) {
                const emb = s.embeddings[s.prefill_row_off * d ..][0 .. n * d];
                if (e.embed.device != null and s.phase == .decode) {
                    const gathered = try g.gather(e.embed, g.ctl);
                    try g.copy(emb, gathered);
                }
                res = if (has_nextn) s.hidden[0 .. n * wide] else g.tmp(n * wide);
                try g.broadcastRows(res, emb, null, d, e.hc);
            } else if (has_nextn and s.pipe_idx + 1 == s.pipe_count) {
                // 末 stage 有 MTP 时主干残差直接写进 `hidden`（与 `shifted_hidden` 共享
                // 历史缓冲的右移视图），供草稿追赶/下一轮草稿读取。
                res = s.hidden[0 .. n * wide];
                try g.copy(res, s.hidden_in[0 .. n * wide]);
            } else {
                res = g.tmp(n * wide);
                try g.copy(res, s.hidden_in[0 .. n * wide]);
            }
            const mark = g.cursor;
            for (s.layers, s.caches, 0..) |w, c, i| {
                const global = s.pipe_begin + i;
                if (s.ple) |p| if (global == p.layer) {
                    try s.embedLayer(g, p, res);
                    g.cursor = mark;
                };
                try s.layer(g, w, c, i, res, false);
                g.cursor = mark;
            }
            if (s.pipe_idx + 1 < s.pipe_count) {
                try g.copy(s.hidden_out[0 .. n * wide], res);
                return;
            }
            if (s.phase == .verify) {
                // 两行都产出 logits（行 0 = 锚点行预测，行 1 = 草稿行预测）。
                const x = (try s.mix(g, s.final, res))[0];
                const logits = try g.proj(e.head, x, e.head.rows);
                try s.finishLogits(g, logits, false, n);
                return;
            }
            const x = (try s.mix(g, s.final, res[(n - 1) * wide ..]))[0];
            const logits = try g.proj(e.head, x, e.head.rows);
            const row = logits[0..e.head.rows];
            if (s.staged_logits.len == e.head.rows) try g.copy(s.staged_logits, row);
            if (e.sampler.temperature > 0) {
                try g.sample(row, false, plainTemperature(e));
                try g.copy(s.outputs[0..3], g.field("token_out").ptr[0..3]);
            } else {
                try g.argmaxRows(row, e.head.rows, s.outputs[0..1]);
            }
            if (has_nextn and (s.phase == .prompt or s.phase == .last)) {
                // 预填充块的草稿 KV 追赶：用主机上传的嵌入行与右移残差行跑 MTP 层。
                try s.stagedDraft(g, 2);
                try g.persist(s.shifted_hidden[0..wide], res[(n - 1) * wide ..][0..wide]);
            }
        }
        fn finishLogits(s: *Session, g: *G, logits: V, drafting: bool, n: usize) !void {
            const e = s.e;
            if (@import("builtin").is_test and s.fixture_logits.len != 0) {
                try g.copy(s.fixture_logits, logits[logits.len - e.head.rows ..]);
                return;
            }
            if (!drafting and e.sampler.temperature > 0) {
                const plain_temperature = plainTemperature(e);
                // 带过滤器的多行采样沿用主机路径，避免重复扫描整张词表。
                if (!plain_temperature and n > 1) {
                    try g.copy(s.outputs[0..logits.len], logits);
                    return;
                }
                const result = g.field("token_out").ptr[0..3];
                for (0..logits.len / e.head.rows) |row| {
                    if (row > 0) try g.copy(g.field("rng_lo").ptr[0..2], result[1..3]);
                    try g.sample(logits[row * e.head.rows ..][0..e.head.rows], false, plain_temperature);
                    try g.copy(s.outputs[row * 3 ..][0..3], result);
                }
            } else {
                try g.argmaxRows(logits, e.head.rows, s.outputs[0 .. logits.len / e.head.rows]);
            }
        }
        /// 为层优先分组预填充扩大组内输入缓冲并按组预留残留与控制块。
        fn preparePrefillGroup(s: *Session, g: *G, group_chunks: usize, super_chunks: usize, total_chunks: usize, batch: usize, wide: usize) !void {
            const e = s.e;
            s.group_orig_ctl = g.ctl;
            s.group_base_rows = s.embeddings.len / e.d;
            const need_rows = group_chunks * batch;
            if (s.embeddings.len < need_rows * e.d) {
                if (s.embeddings.len != 0) g.free(s.embeddings);
                s.embeddings = try g.alloc(need_rows * e.d);
            }
            if (s.ple_rows.len < need_rows * e.d) {
                if (s.ple_rows.len != 0) g.free(s.ple_rows);
                s.ple_rows = try g.alloc(need_rows * e.d);
            }
            const need_map = need_rows * e.top;
            if (s.tok_map.len < need_map) {
                if (s.tok_map.len != 0) g.free(s.tok_map);
                s.tok_map = try g.alloc(need_map);
                const tmp = try std.heap.page_allocator.alloc(u32, need_map);
                defer std.heap.page_allocator.free(tmp);
                for (tmp, 0..) |*v, i| v.* = @intCast(i / e.top);
                try g.put(s.tok_map, std.mem.sliceAsBytes(tmp));
            }
            s.group_res = try g.alloc(group_chunks * batch * wide);
            s.group_ctl_stride = std.mem.alignForward(usize, @sizeOf(backend.GraphCtl), 64) / 4;
            s.group_ctl = try g.alloc(total_chunks * s.group_ctl_stride);
            s.group_super_ctl = try g.alloc(total_chunks * s.group_ctl_stride);
            s.group_super = super_chunks;
            // QSA 分块注意力在每个 1024 行子块都读位置基址；层优先调度会交替
            // 处理不同分块，位置表按全提示一次预置在设备上，避免每层重传。
            // 合并成超块后每个层调用可跨多个 batch 分块，步长按超块最大行数。
            const per_chunk = (super_chunks * batch + 1023) / 1024;
            s.group_attn_stride = per_chunk;
            s.attn_pos_dev = try g.alloc(total_chunks * per_chunk);
            const positions = try std.heap.page_allocator.alloc(u32, total_chunks * per_chunk);
            defer std.heap.page_allocator.free(positions);
            for (0..total_chunks) |c| for (0..per_chunk) |k| {
                positions[c * per_chunk + k] = @intCast(c * batch + k * 1024);
            };
            try g.put(s.attn_pos_dev, std.mem.sliceAsBytes(positions));
            s.group_active = true;
        }
        /// 预填充后归还组内缓冲并恢复输入缓冲与原始控制块。
        fn releasePrefillGroup(s: *Session, g: *G) !void {
            if (!s.group_active) return;
            const e = s.e;
            g.ctl = s.group_orig_ctl;
            if (s.group_res.len != 0) {
                g.free(s.group_res);
                s.group_res = &.{};
            }
            if (s.group_ctl.len != 0) {
                g.free(s.group_ctl);
                s.group_ctl = &.{};
            }
            if (s.group_super_ctl.len != 0) {
                g.free(s.group_super_ctl);
                s.group_super_ctl = &.{};
            }
            if (s.attn_pos_dev.len != 0) {
                g.free(s.attn_pos_dev);
                s.attn_pos_dev = &.{};
            }
            const base = s.group_base_rows * e.d;
            if (base != 0 and s.embeddings.len > base) {
                g.free(s.embeddings);
                s.embeddings = try g.alloc(base);
            }
            if (base != 0 and s.ple_rows.len > base) {
                g.free(s.ple_rows);
                s.ple_rows = try g.alloc(base);
            }
            s.prefill_row_off = 0;
            s.group_pf_first = true;
            s.group_pf_last = true;
            s.group_super = 1;
            s.group_active = false;
        }
        const GroupLayerCtx = struct {
            s: *Session,
            layer_id: usize,
            res: V,
            emb: V,
            kv_only: bool,
            fn run(ctx: *@This(), gg: *G) !void {
                const ss = ctx.s;
                const e = ss.e;
                const mark = gg.cursor;
                if (ctx.layer_id == 0) try gg.broadcastRows(ctx.res, ctx.emb, null, e.d, e.hc);
                if (ss.ple) |p| if (ctx.layer_id == p.layer) {
                    try ss.embedLayer(gg, p, ctx.res);
                    gg.cursor = mark;
                };
                try ss.layer(gg, ss.layers[ctx.layer_id], ss.caches[ctx.layer_id], ctx.layer_id, ctx.res, ctx.kv_only);
                gg.cursor = mark;
            }
        };
        /// 为分组单层调用测量临时区峰值：按混合器类型与压缩比各取一层、
        /// PLE 层与末行头投影，不再遍历全部层。
        fn buildGroupSizing(s: *Session, g: *G) !void {
            const e = s.e;
            const n = s.rows;
            const wide = e.d * e.hc;
            const res = g.tmp(n * wide);
            g.cursor = 0;
            var picks: [8]usize = undefined;
            var np: usize = 0;
            var seen: [32]bool = @splat(false);
            var overflow = false;
            for (s.layers, 0..) |w, li| {
                const sig: usize = switch (w.mixer) {
                    .linear => 0,
                    .attn => |a| 1 + @min(a.ratio, 30),
                };
                if (seen[sig]) continue;
                seen[sig] = true;
                if (np < picks.len) {
                    picks[np] = li;
                    np += 1;
                } else overflow = true;
            }
            if (!overflow) {
                if (s.ple) |p| {
                    var found = false;
                    for (picks[0..np]) |li| if (li == p.layer) {
                        found = true;
                    };
                    if (!found and np < picks.len) {
                        picks[np] = p.layer;
                        np += 1;
                    }
                }
            }
            const Trace = struct {
                fn one(ss: *Session, gg: *G, li: usize, r: V) !void {
                    const mark = gg.cursor;
                    if (ss.ple) |p| if (li == p.layer) {
                        try ss.embedLayer(gg, p, r);
                        gg.cursor = mark;
                    };
                    try ss.layer(gg, ss.layers[li], ss.caches[li], li, r, false);
                    gg.cursor = mark;
                }
            };
            if (overflow) {
                for (0..s.layers.len) |li| try Trace.one(s, g, li, res);
            } else for (picks[0..np]) |li| try Trace.one(s, g, li, res);
            const mark = g.cursor;
            const x = (try s.mix(g, s.final, res[(n - 1) * wide ..]))[0];
            _ = try g.proj(e.head, x, e.head.rows);
            g.cursor = mark;
        }
        const GroupSizingCtx = struct {
            s: *Session,
            n0: usize,
            n1: usize,
            fn run(ctx: *@This(), g: *G) !void {
                const s = ctx.s;
                const old = g.batch_tokens;
                const shapes = [2]usize{ ctx.n0, ctx.n1 };
                const count: usize = if (ctx.n0 == ctx.n1) 1 else 2;
                for (shapes[0..count]) |n| {
                    g.batch_tokens = n;
                    s.rows = n;
                    s.position = 0;
                    s.pool_end = n;
                    s.prefill_row_off = 0;
                    g.cursor = 0;
                    try s.buildGroupSizing(g);
                }
                g.batch_tokens = old;
            }
        };
        const GroupTailCtx = struct {
            s: *Session,
            res: V,
            fn run(ctx: *@This(), gg: *G) !void {
                const ss = ctx.s;
                const e = ss.e;
                const wide = e.d * e.hc;
                const n = ss.rows;
                const x = (try ss.mix(gg, ss.final, ctx.res[(n - 1) * wide ..]))[0];
                const logits = try gg.proj(e.head, x, e.head.rows);
                try ss.finishLogits(gg, logits, false, n);
            }
        };
        fn run(s: *Session, g: *G, phase: Phase, pos: usize, n: usize) !void {
            if (prof_on and phase == .decode) cg_frames += 1;
            if (phase == .decode) {
                s.e.tick +%= 1;
                s.e.adapt_left = s.e.adapt_swaps;
                if (s.adapt_job_submitted) {
                    s.worker.wait();
                    s.adapt_job_submitted = false;
                }
                if (s.e.cache) |ec| {
                    var any = false;
                    for (ec.layers) |c| {
                        if (layerHasPending(&c)) {
                            any = true;
                            break;
                        }
                    }
                    if (any) {
                        // 上一 token 排入拷贝流的换入专家已在这个 token 的
                        // 计算期间传完；这里再确认一次后一次性激活映射。
                        try g.syncCopyStream();
                        for (ec.layers) |*c| activatePendingSwaps(c, s.e.tick);
                    }
                }
            }
            const state = s.e.sampler.state;
            const ctl = backend.GraphCtl{
                .pos = @intCast(pos),
                .kv_slot = @intCast(pos),
                .rope_base_bits = @bitCast(s.e.theta),
                .vocab = @intCast(s.e.head.rows),
                .temperature_bits = @bitCast(s.e.sampler.temperature),
                .top_k = @intCast(s.e.sampler.top_k),
                .top_p_bits = @bitCast(s.e.sampler.top_p),
                .rng_lo = @bitCast(@as(u32, @truncate(state))),
                .rng_hi = @bitCast(@as(u32, @truncate(state >> 32))),
            };
            try g.putAsync(g.ctl, std.mem.asBytes(&ctl));
            if (s.pending_token) |pending| {
                try g.setToken(s.pending_token_row, pending);
                s.pending_token = null;
            }
            s.position = pos;
            try s.runAtCurrentPosition(g, phase, n);
        }
        fn runAtCurrentPosition(s: *Session, g: *G, phase: Phase, n: usize) !void {
            s.phase = phase;
            s.rows = n;
            // 长提示只运行少数几个批次，直接提交可省去数千个节点的录制和实例化成本。
            if (s.e.expertsOffloaded() or (n >= 128 and (phase == .last or phase == .prompt or phase == .catch_up))) {
                // 直发批次只需给末行之前完整的池打分。可重放图的位置由设备控制块决定。
                s.pool_end = s.position + n;
                defer s.pool_end = null;
                if ((phase == .decode or phase == .draft or phase == .accepted_draft) and n == 1)
                    return g.runDirectCached(n, s, build);
                if (phase == .accepted_draft and n > 1) return g.runDirectCachedAdraft(n, s, build);
                if (phase == .verify and n >= 2 and n <= s.max_verify_rows) return g.runDirectCachedVerify(n, s, build);
                return g.runDirect(n, s, build);
            }
            try g.run(&s.slots[n - 1][@backingInt(phase)], s, build);
        }
        /// 在给定控制块下运行本 stage 的 `n` 行前向（`phase` 区分 prompt/last/decode）。
        fn runStaged(s: *Session, g: *G, phase: Phase, pos: usize, n: usize) !void {
            s.position = pos;
            s.phase = phase;
            s.rows = n;
            if (s.pipe_idx == 0) {
                if (s.pending_token) |pending| {
                    try g.setToken(s.pending_token_row, pending);
                    s.pending_token = null;
                }
            } else s.pending_token = null;
            if (phase == .decode and n == 1) {
                // 解码每 token 复用同一张图：首次录制后重放，消除每层几百个小内核的发射间隙。
                // 捕获图里的池数固定为全容量（`pool_end` 留空），可见池由控制块位置决定，
                // 避免首次录制的 pos 把池数烘进图里。
                return g.run(&s.slots[n - 1][@backingInt(phase)], s, buildStaged);
            }
            if (n >= 128) {
                s.pool_end = pos + n;
                defer s.pool_end = null;
                return g.runDirect(n, s, buildStaged);
            }
            return g.run(&s.slots[n - 1][@backingInt(phase)], s, buildStaged);
        }
        fn inputs(s: *Session, g: *G, tokens: []const u32, pos: usize, n: usize, dst_row: usize, emb: []f32, ple: []f32, indices: []usize) !void {
            const e = s.e;
            if (e.embed.device != null and n == 1) {
                if (tokens[pos] >= e.embed.rows) return error.InvalidToken;
                s.pending_token = tokens[pos];
                s.pending_token_row = dst_row;
            }
            // 两张只读表都按量化行存储时，先在主机只拷贝原始块，合为一次传输，
            // 再在设备上反量化；避免每 token 在主机的标量反量化。
            if (s.ple) |p| {
                const embed_ok = e.embed.kind == .q6_k or e.embed.kind == .iq4_nl or e.embed.kind == .q8_0;
                const table_ok = p.table.kind == .iq4_nl or p.table.kind == .q6_k or p.table.kind == .q8_0;
                if (n >= 128 and p.scale == 1 and embed_ok and table_ok and
                    p.table.cols * p.sizes.len == e.d and e.embed.cols == e.d)
                {
                    const eb = gguf.blockElems(e.embed.kind);
                    const tb = gguf.blockElems(p.table.kind);
                    if (e.d % eb == 0 and p.table.cols % tb == 0) {
                        const rb = e.d / eb * gguf.blockBytes(e.embed.kind);
                        const hb = p.table.cols / tb * gguf.blockBytes(p.table.kind);
                        const bytes = n * rb;
                        const split = std.mem.alignForward(usize, bytes, 4);
                        const ple_bytes = n * p.sizes.len * hb;
                        const packed_rows = std.mem.sliceAsBytes(emb)[0 .. split + ple_bytes];
                        @memset(packed_rows[bytes..split], 0);
                        const words = (packed_rows.len + 3) / 4;
                        if (s.packed_inputs.len < words) s.packed_inputs = try g.alloc(words);
                        if (n >= 256 and p.sizes.len <= 64 and e.host_o != null) {
                            for (tokens[pos..][0..n]) |id| if (id >= e.embed.rows) return error.InvalidToken;
                            const PackJob = struct {
                                tokens: []const u32,
                                pos: usize,
                                split: usize,
                                rb: usize,
                                hb: usize,
                                embed_bytes: []const u8,
                                table_bytes: []const u8,
                                packed_bytes: []u8,
                                p: Ple,
                                fn run(raw: *anyopaque, r: usize) void {
                                    const j: *@This() = @ptrCast(@alignCast(raw));
                                    const id: usize = j.tokens[j.pos + r];
                                    @memcpy(j.packed_bytes[r * j.rb ..][0..j.rb], j.embed_bytes[id * j.rb ..][0..j.rb]);
                                    var local: [64]usize = undefined;
                                    const local_indices = local[0..j.p.sizes.len];
                                    hashRows(local_indices, j.tokens[0 .. j.pos + r + 1], j.p.eos, j.p.mul, j.p.sizes, j.p.offsets, j.p.per);
                                    const base = j.split + r * j.p.sizes.len * j.hb;
                                    for (local_indices, 0..) |idx, h| {
                                        @memcpy(j.packed_bytes[base + h * j.hb ..][0..j.hb], j.table_bytes[idx * j.hb ..][0..j.hb]);
                                    }
                                }
                            };
                            var job = PackJob{
                                .tokens = tokens,
                                .pos = pos,
                                .split = split,
                                .rb = rb,
                                .hb = hb,
                                .embed_bytes = e.embed.bytes,
                                .table_bytes = p.table.bytes,
                                .packed_bytes = packed_rows,
                                .p = p,
                            };
                            e.host_o.?.parallelMapWithMinChunk(@ptrCast(&job), PackJob.run, n, 8);
                        } else {
                            for (tokens[pos..][0..n], 0..) |id, r| {
                                if (id >= e.embed.rows) return error.InvalidToken;
                                @memcpy(packed_rows[r * rb ..][0..rb], e.embed.bytes[@as(usize, id) * rb ..][0..rb]);
                                hashRows(indices, tokens[0 .. pos + r + 1], p.eos, p.mul, p.sizes, p.offsets, p.per);
                                const base = split + r * p.sizes.len * hb;
                                for (indices, 0..) |idx, h| {
                                    @memcpy(packed_rows[base + h * hb ..][0..hb], p.table.bytes[idx * hb ..][0..hb]);
                                }
                            }
                        }
                        try g.put(s.packed_inputs, packed_rows);
                        try g.dequantizeRows(e.embed.kind, s.embeddings[dst_row * e.d ..][0 .. n * e.d], s.packed_inputs[0 .. (bytes + 3) / 4]);
                        try g.dequantizeRows(p.table.kind, s.ple_rows[dst_row * e.d ..][0 .. n * e.d], s.packed_inputs[split / 4 ..][0 .. (ple_bytes + 3) / 4]);
                        return;
                    }
                }
            }
            for (0..n) |r| {
                const id = tokens[pos + r];
                if (id >= e.embed.rows) return error.InvalidToken;
                e.embed.row(emb[r * e.d ..][0..e.d], id);
                if (s.ple) |p| readPleRow(p, ple[r * e.d ..][0..e.d], indices, tokens[0 .. pos + r + 1]);
            }
            // 直接排入同一条流，避免每个 token 的两次 g.put 同步往返。
            try g.putAsync(s.embeddings[dst_row * e.d ..][0 .. n * e.d], std.mem.sliceAsBytes(emb[0 .. n * e.d]));
            if (s.ple != null) try g.putAsync(s.ple_rows[dst_row * e.d ..][0 .. n * e.d], std.mem.sliceAsBytes(ple[0 .. n * e.d]));
        }
        const Sample = extern struct {
            token: u32,
            rng_lo: u32,
            rng_hi: u32,

            fn consume(result: Sample, sampler: *Sampler) u32 {
                sampler.state = (@as(u64, result.rng_hi) << 32) | result.rng_lo;
                return result.token;
            }
        };

        fn sampleHost(s: *Session, g: *G, row: usize) !u32 {
            const vocab = s.host_logits.len;
            try g.get(std.mem.sliceAsBytes(s.host_logits), s.outputs[row * vocab ..][0..vocab]);
            return s.e.sampler.sample(s.host_logits, s.sample_work);
        }

        fn token(s: *Session, g: *G) !u32 {
            if (s.phase != .draft and s.e.sampler.temperature > 0) {
                if (s.host_logits.len != 0 and s.rows > 1) return s.sampleHost(g, 0);
                var result: Sample = undefined;
                try g.get(std.mem.asBytes(&result), s.outputs[0..3]);
                return result.consume(&s.e.sampler);
            }
            var id: u32 = undefined;
            try g.get(std.mem.asBytes(&id), s.outputs[0..1]);
            return id;
        }
    };

    fn generate(e: *Engine, a: A, prompt: []const u32, count: usize, requested: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !common.GenResult {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const mem = arena.allocator();
        var g = try G.initWithBudget(mem, e.vram_budget);
        defer g.deinit();
        const cap = prompt.len + count;
        cg_pre_ns = 0;
        cg_mix_ns = 0;
        cg_post_ns = 0;
        cg_ffn_ns = 0;
        cg_expert_ns = 0;
        cg_expert_cpu_ns = 0;
        cg_expert_sync_ns = 0;
        cg_expert_hot = 0;
        cg_expert_cold = 0;
        cg_layer_hot = @splat(0);
        cg_layer_cold = @splat(0);
        cg_layer_cpu_ns = @splat(0);
        cg_layer_swaps = @splat(0);
        cg_swaps = 0;
        cg_swap_bytes = 0;
        cg_stage_experts = 0;
        cg_stage_bytes = 0;
        cg_expert_get_ns = 0;
        cg_cpu_gate_ns = 0;
        cg_cpu_swiglu_ns = 0;
        cg_cpu_down_ns = 0;
        cg_input_ns = 0;
        cg_run_ns = 0;
        cg_token_ns = 0;
        cg_frames = 0;
        cgw_get_ns = 0;
        cg_hotfill_ns = 0;
        cg_fillcache_ns = 0;
        cg_q8pack_ns = 0;
        prom_ring_n = 0;
        prom_direct_n = 0;
        prom_sync_ns = 0;
        prom_memcpy_ns = 0;
        cgw_upload_ns = 0;
        cgw_wave_ns = 0;
        cgw_cpu_ns = 0;
        cgw_merge_ns = 0;
        cgp_routes_ns = 0;
        cgp_prep_ns = 0;
        cgp_hot_ns = 0;
        cgp_up_ns = 0;
        cgp_comp_ns = 0;
        cgp_wave_ns = 0;
        cgp_lpre_ns = 0;
        cgp_lmix_ns = 0;
        cgp_lpost_ns = 0;
        cgp_lffn_ns = 0;
        cgp_lin_in_ns = 0;
        cgp_lin_st_ns = 0;
        cgp_lin_delta_ns = 0;
        cgp_lin_out_ns = 0;
        cgp_attn_qkv_ns = 0;
        cgp_attn_kv_ns = 0;
        cgp_attn_core_ns = 0;
        cgp_attn_out_ns = 0;
        cgp_sel_ns = 0;
        cgp_idx_ns = 0;
        cgp_input_ns = 0;
        cgp_ffn_dense_ns = 0;
        cgp_ffn_expert_ns = 0;
        trace_dense_ns = 0;
        trace_shared_ns = 0;
        trace_hot_ns = 0;
        trace_merge_ns = 0;
        trace_gap_ns = 0;
        mtp_draft_ns = 0;
        mtp_verify_ns = 0;
        mtp_accept_ns = 0;
        mtp_draft_input_ns = 0;
        mtp_draft_run_ns = 0;
        mtp_draft_token_ns = 0;
        mtp_accept_input_ns = 0;
        mtp_accept_run_ns = 0;
        const batch = try prefillBatch(e, prompt.len);
        const total_chunks = (prompt.len + batch - 1) / batch;
        // 层优先分组预填充要整层专家双缓冲与分组残留，必须归还热槽；主干全部
        // 锁页时才能用逐层预取流，否则回退到逐 chunk 路径。
        const all_trunk_pinned = e.layers.len != 0 and e.expertLayerPinned(e.layers[e.layers.len - 1]);
        var cache_suspended = backend.cuda_built and e.o == .cuda and e.expertsOffloaded() and e.cache != null and
            ((e.nextn == null and batch >= 8192) or
            (total_chunks >= 2 and prompt.len > short_prefill_limit and all_trunk_pinned)) and
            !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_SUSPEND_CACHE") orelse "1", "0");
        // 32K 及以下提示的填槽耗时直接落在预填充窗口里，默认封顶 12 GiB；
        // 更长上下文用自适应上限尽量利用剩余显存，解码省下更多 CPU 冷路由。
        const cache_bytes_limit: usize = if (prompt.len <= 32768) @as(usize, 12288) << 20 else std.math.maxInt(usize);
        if (cache_suspended) try e.suspendExpertCache();
        errdefer {
            if (cache_suspended) {
                g.sync() catch {};
                e.resumeExpertCache(cache_bytes_limit) catch {};
            }
        }
        // 分组预填充只用整层预取流；主干层不走波次槽，提前归还这部分显存
        // 让更大的超块临时区留在 6 GiB 卡内，避免 WDDM 换页拖慢预填充。
        const keep_decode_stage = !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_DECODE_STAGE") orelse "0", "0");
        if (cache_suspended and !keep_decode_stage and e.pf_active and total_chunks >= 2 and prompt.len > short_prefill_limit)
            e.freeStageSlots();
        var s = try Session.init(e, mem, &g, cap, batch);
        defer s.deinit(&g);
        s.short_prefill = prompt.len >= 2 and prompt.len <= short_prefill_limit and e.pinned_expert_ranges.len != 0 and
            e.stage_gate_dev != null and shortPrefillEnabled();
        if (s.short_prefill) {
            g.short_attention_splits = 3;
            s.short_upload = ShortExpertUpload.init() catch null;
            s.short_buffers = ShortExpertBuffers.init(batch * e.top, e.d) catch null;
            s.short_cpu_scratch = .init(std.heap.page_allocator);
            s.short_route_scratch = .init(std.heap.page_allocator);
        }
        defer if (s.short_cpu_scratch) |*scratch| scratch.deinit();
        defer if (s.short_route_scratch) |*scratch| scratch.deinit();
        defer if (s.short_upload) |upload| upload.deinit();
        defer if (s.short_buffers) |buffers| buffers.deinit(&g);
        const tokens = try mem.alloc(u32, cap + 8);
        @memcpy(tokens[0..prompt.len], prompt);
        const suffix_ngram = if (e.sampler.temperature <= 0) e.suffix_ngram else 0;
        const emb = try mem.alloc(f32, @max(@max(batch, if (suffix_ngram != 0) suffix_verify_rows else 2), s.max_verify_rows) * e.d);
        const ple = try mem.alloc(f32, emb.len);
        const indices = try mem.alloc(usize, if (e.ple) |p| p.sizes.len else 0);
        const wide = e.d * e.hc;
        if (comptime backend.cuda_built) {
            if (e.o == .cuda) {
                if (e.dense_packed) {
                    try s.restoreRawQ8Pack(&g);
                    e.dense_packed = false;
                }
            }
        }
        const env_group_chunks = @import("../process_env.zig").get("WUKONG_QWEN4_GROUP_CHUNKS");
        // 长上下文 KV 与临时区叠加后 6 GiB 卡余量变小：32K/64K 用两分块一组
        // 把组缓冲减半，仍在超块内合并两层以保留专家面板收益。
        const group_chunks_default: usize = if (prompt.len <= 20000) 4 else 2;
        const group_chunks_req = if (env_group_chunks) |v| std.fmt.parseInt(usize, v, 10) catch group_chunks_default else group_chunks_default;
        const group_chunks_max = @min(total_chunks, @max(1, group_chunks_req));
        const env_group_super = @import("../process_env.zig").get("WUKONG_QWEN4_GROUP_SUPER");
        const group_super_req = if (env_group_super) |v| std.fmt.parseInt(usize, v, 10) catch 2 else 2;
        const group_super = @min(group_chunks_max, @max(1, group_super_req));
        const use_group = cache_suspended and e.pf_active and total_chunks >= 2 and !s.short_prefill;
        const mtp_ctl: V = if (use_group and s.nextn != null) try g.alloc(@sizeOf(backend.GraphCtl) / 4 + 16) else &.{};
        const mtp_prev: V = if (use_group and s.nextn != null) try g.alloc(wide) else &.{};
        if (mtp_prev.len != 0) try g.clear(mtp_prev);
        var group_ctls: []backend.GraphCtl = &.{};
        var super_ctls: []backend.GraphCtl = &.{};
        if (use_group) {
            try s.preparePrefillGroup(&g, group_chunks_max, group_super, total_chunks, batch, wide);
            group_ctls = try mem.alloc(backend.GraphCtl, total_chunks);
            const rng_state = e.sampler.state;
            for (0..total_chunks) |ci_| {
                const pos_i = ci_ * batch;
                const n_i = @min(batch, prompt.len - pos_i);
                group_ctls[ci_] = .{
                    .pos = @intCast(pos_i),
                    .kv_slot = @intCast(pos_i),
                    .attn_slot = @intCast(pos_i + n_i - 1),
                    .rows = @intCast(n_i),
                    .rope_base_bits = @bitCast(e.theta),
                    .vocab = @intCast(e.head.rows),
                    .temperature_bits = @bitCast(e.sampler.temperature),
                    .top_k = @intCast(e.sampler.top_k),
                    .top_p_bits = @bitCast(e.sampler.top_p),
                    .rng_lo = @bitCast(@as(u32, @truncate(rng_state))),
                    .rng_hi = @bitCast(@as(u32, @truncate(rng_state >> 32))),
                };
                try g.putAsync(s.group_ctl[ci_ * s.group_ctl_stride ..][0 .. @sizeOf(backend.GraphCtl) / 4], std.mem.asBytes(&group_ctls[ci_]));
            }
            if (group_super > 1) {
                // 合并相邻分块成超块：同一层一次处理更多 token，专家分组槽位更满；
                // 控制块按超块起始分块下标索引，避免覆盖末层逐分块使用的控制块。
                super_ctls = try mem.alloc(backend.GraphCtl, total_chunks);
                var gstart: usize = 0;
                while (gstart < total_chunks) : (gstart += group_chunks_max) {
                    const gcount = @min(group_chunks_max, total_chunks - gstart);
                    var ci_: usize = 0;
                    while (ci_ < gcount) : (ci_ += group_super) {
                        const start_chunk = gstart + ci_;
                        const pos_i = start_chunk * batch;
                        const n_i = @min(group_super * batch, prompt.len - pos_i);
                        super_ctls[start_chunk] = .{
                            .pos = @intCast(pos_i),
                            .kv_slot = @intCast(pos_i),
                            .attn_slot = @intCast(pos_i + n_i - 1),
                            .rows = @intCast(n_i),
                            .rope_base_bits = @bitCast(e.theta),
                            .vocab = @intCast(e.head.rows),
                            .temperature_bits = @bitCast(e.sampler.temperature),
                            .top_k = @intCast(e.sampler.top_k),
                            .top_p_bits = @bitCast(e.sampler.top_p),
                            .rng_lo = @bitCast(@as(u32, @truncate(rng_state))),
                            .rng_hi = @bitCast(@as(u32, @truncate(rng_state >> 32))),
                        };
                        try g.putAsync(s.group_super_ctl[start_chunk * s.group_ctl_stride ..][0 .. @sizeOf(backend.GraphCtl) / 4], std.mem.asBytes(&super_ctls[start_chunk]));
                    }
                }
            }
        }
        // cuBLAS 句柄创建与首个分块形状的临时区规划属于会话/库准备，
        // 与 Strata 预热 GEMM 库同样放在预填充计时之前。
        if (comptime backend.cuda_built) if (e.o == .cuda and batch >= 1024) try g.initDense();
        if (use_group) {
            // 组内只可能出现超块满宽与最后一个较短超块两种宽度；两种形状一起
            // 测量，保证复用临时区时不会因分支差异越界。
            const super_full = @min(prompt.len, group_super * batch);
            const rem_super = prompt.len % (group_super * batch);
            const super_last = if (rem_super == 0) super_full else rem_super;
            s.phase = .prompt;
            var size_ctx = Session.GroupSizingCtx{ .s = &s, .n0 = super_full, .n1 = super_last };
            try g.prepareDirect(super_full, &size_ctx, Session.GroupSizingCtx.run);
            s.pool_end = null;
        }
        const start = std.Io.Clock.Timestamp.now(e.io, .awake);
        if (!use_group and batch >= 128 and prompt.len / batch >= 4) g.beginReadOnlyProjections();
        var pos: usize = 0;
        if (use_group) {
            var gpos: usize = 0;
            while (gpos < prompt.len) {
                const rem_chunks = (prompt.len - gpos + batch - 1) / batch;
                const gc = @min(group_chunks_max, rem_chunks);
                if (cache_suspended) try e.startPrefillChunk();
                const in_prof = prof_on and @import("../process_env.zig").get("WUKONG_QWEN4_PPROF") != null;
                // 首个分块的输入打包不可避免；其余分块在第一层计算排入后逐个打包，
                // 让主机打包与 GPU 计算重叠（每次上传仍与计算同流有序）。
                var t_in: u64 = 0;
                if (in_prof) { try g.sync(); t_in = nowNs(); }
                {
                    const n0 = @min(batch, prompt.len - gpos);
                    try s.inputs(&g, tokens, gpos, n0, 0, emb, ple, indices);
                }
                if (t_in != 0) { try g.sync(); cgp_input_ns += nowNs() - t_in; }
                for (0..s.layers.len) |li| {
                    const last_layer = li + 1 == s.layers.len;
                    if (group_super > 1 and !last_layer) {
                        // 多个相邻 batch 分块合成一个超块后一次构建该层：专家路由
                        // 更多，64 槽面板的填充率提高，同时减少逐层重复发射。
                        const group_rows_end = @min(prompt.len, gpos + gc * batch);
                        var ci_: usize = 0;
                        while (ci_ < gc) : (ci_ += group_super) {
                            const pos_c = gpos + ci_ * batch;
                            const n_c = @min(group_super * batch, group_rows_end - pos_c);
                            if (li == 0) {
                                var off: usize = 0;
                                while (off < n_c) {
                                    const pack_n = @min(batch, n_c - off);
                                    if (!(ci_ == 0 and off == 0)) {
                                        if (in_prof) t_in = nowNs();
                                        try s.inputs(&g, tokens, pos_c + off, pack_n, ci_ * batch + off, emb, ple, indices);
                                        if (in_prof) { try g.sync(); cgp_input_ns += nowNs() - t_in; }
                                    }
                                    off += pack_n;
                                }
                            }
                            s.rows = n_c;
                            s.position = pos_c;
                            s.pool_end = pos_c + n_c;
                            s.prefill_row_off = ci_ * batch;
                            s.phase = .prompt;
                            s.group_pf_first = ci_ == 0;
                            s.group_pf_last = ci_ + group_super >= gc;
                            const chunk_idx = gpos / batch + ci_;
                            s.group_chunk_idx = chunk_idx;
                            g.ctl = s.group_super_ctl[chunk_idx * s.group_ctl_stride ..][0 .. @sizeOf(backend.GraphCtl) / 4];
                            const res = s.group_res[ci_ * batch * wide ..][0 .. n_c * wide];
                            const emb_slice = s.embeddings[ci_ * batch * e.d ..][0 .. n_c * e.d];
                            var group_ctx = Session.GroupLayerCtx{
                                .s = &s,
                                .layer_id = li,
                                .res = res,
                                .emb = emb_slice,
                                .kv_only = false,
                            };
                            try g.runDirectCached(n_c, &group_ctx, Session.GroupLayerCtx.run);
                        }
                        continue;
                    }
                    for (0..gc) |ci_| {
                        const pos_c = gpos + ci_ * batch;
                        const n_c = @min(batch, prompt.len - pos_c);
                        if (li == 0 and ci_ != 0) {
                            if (in_prof) t_in = nowNs();
                            try s.inputs(&g, tokens, pos_c, n_c, ci_ * batch, emb, ple, indices);
                            if (in_prof) { try g.sync(); cgp_input_ns += nowNs() - t_in; }
                        }
                        const is_final_chunk = pos_c + n_c == prompt.len;
                        s.rows = n_c;
                        s.position = pos_c;
                        s.pool_end = pos_c + n_c;
                        s.prefill_row_off = ci_ * batch;
                        s.phase = if (last_layer and is_final_chunk) .last else .prompt;
                        s.group_pf_first = ci_ == 0;
                        s.group_pf_last = ci_ + 1 == gc;
                        const chunk_idx = gpos / batch + ci_;
                        s.group_chunk_idx = chunk_idx;
                        g.ctl = s.group_ctl[chunk_idx * s.group_ctl_stride ..][0 .. @sizeOf(backend.GraphCtl) / 4];
                        const res = s.group_res[ci_ * batch * wide ..][0 .. n_c * wide];
                        const emb_slice = s.embeddings[ci_ * batch * e.d ..][0 .. n_c * e.d];
                        var group_ctx = Session.GroupLayerCtx{
                            .s = &s,
                            .layer_id = li,
                            .res = res,
                            .emb = emb_slice,
                            .kv_only = last_layer and !is_final_chunk,
                        };
                        try g.runDirectCached(n_c, &group_ctx, Session.GroupLayerCtx.run);
                    }
                }
                if (s.nextn != null) {
                    // 主干该组全部层已算完：按 chunk 顺序补跑 MTP 层缓存，
                    // 用 group_res 的最终残差构造 shifted hidden（前一 token）。
                    // 超块模式下把组内相邻分块合并成一次追赶，首块之前的隐藏
                    // 状态由 mtp_prev 提供，其余行直接在 group_res 里前移一行。
                    const group_rows_end = @min(prompt.len, gpos + gc * batch);
                    const catch_super = if (group_super > 1) group_super else 1;
                    var ci_: usize = 0;
                    while (ci_ < gc) : (ci_ += catch_super) {
                        const pos_c = gpos + ci_ * batch;
                        const n_c = @min(catch_super * batch, group_rows_end - pos_c);
                        const row_off = ci_ * batch;
                        const chunk_idx = gpos / batch + ci_;
                        const res = s.group_res[row_off * wide ..][0 .. n_c * wide];
                        var ctl = backend.GraphCtl{
                            .pos = @intCast(pos_c),
                            .kv_slot = @intCast(pos_c),
                            .attn_slot = @intCast(pos_c + n_c - 1),
                            .rows = @intCast(n_c),
                            .rope_base_bits = @bitCast(e.theta),
                            .vocab = @intCast(e.head.rows),
                        };
                        try g.putAsync(mtp_ctl[0 .. @sizeOf(backend.GraphCtl) / 4], std.mem.asBytes(&ctl));
                        g.ctl = mtp_ctl[0 .. @sizeOf(backend.GraphCtl) / 4];
                        s.rows = n_c;
                        s.position = pos_c;
                        s.pool_end = pos_c + n_c;
                        s.prefill_row_off = row_off;
                        s.group_chunk_idx = chunk_idx;
                        s.phase = .catch_up;
                        if (row_off == 0) {
                            if (n_c == 1) {
                                s.catchup_src = mtp_prev[0..wide];
                                s.catchup_tail = &.{};
                            } else {
                                s.catchup_src = &.{};
                                s.catchup_prev = mtp_prev[0..wide];
                                s.catchup_tail = s.group_res[0 .. (n_c - 1) * wide];
                            }
                        } else {
                            s.catchup_src = s.group_res[(row_off - 1) * wide ..][0 .. n_c * wide];
                            s.catchup_tail = &.{};
                        }
                        try s.runAtCurrentPosition(&g, .catch_up, n_c);
                        s.pool_end = null;
                        s.catchup_src = &.{};
                        s.catchup_tail = &.{};
                        s.catchup_prev = &.{};
                        try g.persist(mtp_prev, res[(n_c - 1) * wide ..][0..wide]);
                    }
                }
                s.pool_end = null;
                const group_end = gpos + gc * batch;
                if (group_end >= prompt.len) {
                    const last_idx = gc - 1;
                    const pos_last = gpos + last_idx * batch;
                    const n_last = @min(batch, prompt.len - pos_last);
                    s.rows = n_last;
                    s.position = pos_last;
                    s.phase = .last;
                    s.pool_end = pos_last + n_last;
                    s.prefill_row_off = last_idx * batch;
                    const chunk_idx = gpos / batch + last_idx;
                    g.ctl = s.group_ctl[chunk_idx * s.group_ctl_stride ..][0 .. @sizeOf(backend.GraphCtl) / 4];
                    const res = s.group_res[last_idx * batch * wide ..][0 .. n_last * wide];
                    var tail_ctx = Session.GroupTailCtx{ .s = &s, .res = res };
                    try g.runDirectCached(n_last, &tail_ctx, Session.GroupTailCtx.run);
                    s.pool_end = null;
                }
                gpos = @min(prompt.len, group_end);
            }
            pos = prompt.len;
        } else {
            while (pos < prompt.len) {
                const n = @min(batch, prompt.len - pos);
                if (cache_suspended) try e.startPrefillChunk();
                const in_prof = prof_on and @import("../process_env.zig").get("WUKONG_QWEN4_PPROF") != null;
                var t_in: u64 = 0;
                if (in_prof) { try g.sync(); t_in = nowNs(); }
                try s.inputs(&g, tokens, pos, n, 0, emb, ple, indices);
                if (t_in != 0) { try g.sync(); cgp_input_ns += nowNs() - t_in; }
                try s.run(&g, if (pos + n == prompt.len) .last else .prompt, pos, n);
                if (s.nextn != null) {
                    // 草稿缓存与主干读同一位置；同流顺序足以保证隐藏状态已就绪。
                    try s.runAtCurrentPosition(&g, .catch_up, n);
                    try g.persist(s.shifted_hidden[0..wide], s.hidden[(n - 1) * wide ..][0..wide]);
                }
                pos += n;
                // 多批预填的后续批次会再次用到同一批热门专家：第一批结束后按
                // 路由热度填满常驻槽，后续批次和生成直接从显存取权重。
                if (pos < prompt.len and !cache_suspended) {
                    if (e.cache) |ec| if (ec.calibrate) try e.fillCache(a, prompt.len, g.rawStream());
                }
            }
        }
        g.endReadOnlyProjections();
        // 长生成和小显存的混合模式在预填充后填入热专家，单词元基准默认跳过。
        // WUKONG_QWEN4_FILL_CACHE=0/1 可覆盖默认值。
        const fill_default: []const u8 = if (count >= 32 or (e.expertsOffloaded() and e.low_vram and count > 1)) "1" else "0";
        const fill_enabled = std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_FILL_CACHE") orelse fill_default, "1");
        if (cache_suspended) {
            try g.sync();
            try s.releasePrefillGroup(&g);
            try e.harvestPrefillHeat();
            g.releaseScratch();
            try s.shrinkPrefillBuffers(&g);
            try e.resumeExpertCache(cache_bytes_limit);
            if (fill_enabled) try e.expandExpertCache(cache_bytes_limit);
            cache_suspended = false;
        } else if (backend.cuda_built and e.o == .cuda and e.expertsOffloaded() and e.cache != null) {
            // 预填充的临时区、嵌入缓冲与波次槽在解码阶段都不再需要；
            // 归还后再按真实空闲显存扩容热专家槽，提高解码常驻命中率。
            try g.sync();
            g.releaseScratch();
            try s.shrinkPrefillBuffers(&g);
            const decode_stage = std.fmt.parseInt(usize, @import("../process_env.zig").get("WUKONG_QWEN4_DECODE_STAGE") orelse "0", 10) catch 0;
            if (decode_stage == 0) {
                e.freeStageSlots();
                s.releasePrefillStage();
            }
            if (fill_enabled) try e.expandExpertCache(cache_bytes_limit);
        }
        // 预填充只走原始 q8_0 布局；提示词处理完后原地重排成紧凑布局，省掉
        // 一份与原始权重等大的持久副本（约 1 GiB），把显存留给热专家槽。
        if (comptime backend.cuda_built) {
            if (e.o == .cuda and !std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_INPLACE_Q8") orelse "1", "0")) {
                const tpk = if (prof_on) nowNs() else 0;
                try s.warmQ8Pack(&g);
                if (tpk != 0) cg_q8pack_ns += nowNs() - tpk;
                e.dense_packed = true;
            }
        }
        if (fill_enabled) {
            const tfc = if (prof_on) nowNs() else 0;
            try e.fillCache(a, prompt.len, g.rawStream());
            if (tfc != 0) cg_fillcache_ns += nowNs() - tfc;
        }
        if (@import("../process_env.zig").get("WUKONG_QWEN4_EXPERT_PROFILE_SAVE")) |path| try e.saveProfile(path);
        resetAdaptiveCounts(e);
        var next = if (count > 0) try s.token(&g) else blk: {
            try g.sync();
            break :blk @as(u32, 0);
        };
        const mid = std.Io.Clock.Timestamp.now(e.io, .awake);
        if (prof_on) std.debug.print("[qwen4exp-batch] get={d:.1}ms upload={d:.1}ms wave={d:.1}ms cpu={d:.1}ms merge={d:.1}ms hotfill={d:.1}ms fillcache={d:.1}ms q8pack={d:.1}ms prom(ring={d} direct={d} sync={d:.1}ms memcpy={d:.1}ms)\n", .{ @as(f64, @floatFromInt(cgw_get_ns)) / 1e6, @as(f64, @floatFromInt(cgw_upload_ns)) / 1e6, @as(f64, @floatFromInt(cgw_wave_ns)) / 1e6, @as(f64, @floatFromInt(cgw_cpu_ns)) / 1e6, @as(f64, @floatFromInt(cgw_merge_ns)) / 1e6, @as(f64, @floatFromInt(cg_hotfill_ns)) / 1e6, @as(f64, @floatFromInt(cg_fillcache_ns)) / 1e6, @as(f64, @floatFromInt(cg_q8pack_ns)) / 1e6, prom_ring_n, prom_direct_n, @as(f64, @floatFromInt(prom_sync_ns)) / 1e6, @as(f64, @floatFromInt(prom_memcpy_ns)) / 1e6 });
        if (prof_on) std.debug.print("[qwen4exp-gprefill] routes={d:.1}ms prep={d:.1}ms hot={d:.1}ms upload={d:.1}ms compute={d:.1}ms wave={d:.1}ms | layer pre={d:.1}ms mix={d:.1}ms post={d:.1}ms ffn={d:.1}ms\n", .{ @as(f64, @floatFromInt(cgp_routes_ns)) / 1e6, @as(f64, @floatFromInt(cgp_prep_ns)) / 1e6, @as(f64, @floatFromInt(cgp_hot_ns)) / 1e6, @as(f64, @floatFromInt(cgp_up_ns)) / 1e6, @as(f64, @floatFromInt(cgp_comp_ns)) / 1e6, @as(f64, @floatFromInt(cgp_wave_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lpre_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lmix_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lpost_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lffn_ns)) / 1e6 });
        if (prof_on) std.debug.print("[qwen4exp-gprefill2] lin in={d:.1}ms st={d:.1}ms delta={d:.1}ms out={d:.1}ms | attn qkv={d:.1}ms kv={d:.1}ms core={d:.1}ms (sel={d:.1} idx={d:.1}) out={d:.1}ms | ffn dense={d:.1}ms expert={d:.1}ms | input={d:.1}ms\n", .{ @as(f64, @floatFromInt(cgp_lin_in_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lin_st_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lin_delta_ns)) / 1e6, @as(f64, @floatFromInt(cgp_lin_out_ns)) / 1e6, @as(f64, @floatFromInt(cgp_attn_qkv_ns)) / 1e6, @as(f64, @floatFromInt(cgp_attn_kv_ns)) / 1e6, @as(f64, @floatFromInt(cgp_attn_core_ns)) / 1e6, @as(f64, @floatFromInt(cgp_sel_ns)) / 1e6, @as(f64, @floatFromInt(cgp_idx_ns)) / 1e6, @as(f64, @floatFromInt(cgp_attn_out_ns)) / 1e6, @as(f64, @floatFromInt(cgp_ffn_dense_ns)) / 1e6, @as(f64, @floatFromInt(cgp_ffn_expert_ns)) / 1e6, @as(f64, @floatFromInt(cgp_input_ns)) / 1e6 });
        if (s.stage_count != 0) std.debug.print("[qwen4exp] 临时换入 {d} 个专家，{d:.1} MiB，{s} {d:.2} ms\n", .{ s.stage_count, @as(f64, @floatFromInt(s.stage_bytes)) / 1048576.0, if (std.mem.eql(u8, @import("../process_env.zig").get("WUKONG_QWEN4_STAGE_ASYNC") orelse "0", "1")) "提交耗时" else "耗时", @as(f64, @floatFromInt(s.stage_ns)) / 1e6 });
        // 解码/验证阶段的批量专家统计从零开始，避免混入预填充计数。
        if (prof_on) {
            cgw_get_ns = 0;
            cgw_upload_ns = 0;
            cgw_wave_ns = 0;
            cgw_cpu_ns = 0;
            cgw_merge_ns = 0;
            cg_expert_cpu_ns = 0;
            cg_expert_hot = 0;
            cg_expert_cold = 0;
            cg_layer_hot = @splat(0);
            cg_layer_cold = @splat(0);
            cg_layer_cpu_ns = @splat(0);
        }
        var produced: usize = 0;
        var rounds: usize = 0;
        var proposed: usize = 0;
        var accepted: usize = 0;
        var suffix_cooldown: usize = 0;
        var suffix_limit = suffix_verify_rows - 1;
        const pool_prof = @import("../process_env.zig").get("WUKONG_QWEN4_POOL_PROF") != null;
        if (pool_prof) {
            const pm = @import("../backends/cpu/pool.zig");
            pm.prof = true;
            pm.prof_io = e.io;
            pm.profReset();
            pm.prof_phase = true;
        }
        defer if (pool_prof) {
            const pm = @import("../backends/cpu/pool.zig");
            pm.prof_phase = false;
            pm.profReport();
        };
        // 自适应草稿长度：连续被拒时立即缩短，连续全接受再逐步拉长，
        // 避免低接受率提示词仍为每个草稿支付整批 verify 的开销。
        var active_drafts: usize = if (s.nextn != null) s.spec_drafts else 0;
        var accept_streak: usize = 0;
        generate_tokens: while (produced < count and next != e.eos) {
            tokens[pos] = next;
            produced += 1;
            if (progress) |cb| cb(ctx, next);
            if (produced == count or (halt != null and halt.?.*)) break;
            if (s.nextn == null) {
                if (suffix_cooldown != 0) {
                    suffix_cooldown -= 1;
                } else if (suffix_ngram != 0) {
                    const draft = suffixDraft(tokens[0 .. pos + 1], suffix_ngram, @min(count - produced, suffix_limit), e.eos);
                    if (draft.len != 0) {
                        const width = draft.len + 1;
                        @memcpy(tokens[pos + 1 ..][0..draft.len], draft);
                        try s.inputs(&g, tokens, pos, width, 0, emb, ple, indices);
                        try s.run(&g, .verify, pos, width);
                        var verified: [suffix_verify_rows]u32 = undefined;
                        try g.get(std.mem.sliceAsBytes(verified[0..width]), s.outputs[0..width]);
                        rounds += 1;
                        proposed += draft.len;
                        // 快照保留锚点行。整轮一致时保留整批状态，否则只提交锚点。
                        if (!std.mem.eql(u32, draft, verified[0..draft.len])) {
                            next = verified[0];
                            pos += 1;
                            try s.run(&g, .restore, pos, 1);
                            suffix_limit = @max(1, suffix_limit / 2);
                            suffix_cooldown = 2;
                            continue;
                        }
                        for (draft) |id| {
                            produced += 1;
                            accepted += 1;
                            if (progress) |cb| cb(ctx, id);
                            if (produced == count or (halt != null and halt.?.*)) break :generate_tokens;
                        }
                        if (draft.len == suffix_limit) suffix_limit = @min(suffix_verify_rows - 1, suffix_limit + 1);
                        next = verified[draft.len];
                        pos += width;
                        continue;
                    }
                }
                const tin = if (prof_on) nowNs() else 0;
                try s.inputs(&g, tokens, pos, 1, 0, emb, ple, indices);
                if (tin != 0) cg_input_ns += nowNs() - tin;
                const trun = if (prof_on) nowNs() else 0;
                try s.run(&g, .decode, pos, 1);
                if (trun != 0) cg_run_ns += nowNs() - trun;
                const ttok = if (prof_on) nowNs() else 0;
                next = try s.token(&g);
                if (ttok != 0) cg_token_ns += nowNs() - ttok;
                pos += 1;
                continue;
            }
            // MTP 轮次不走 Session.run(.decode)，这里补上换槽节拍与上一轮
            // 换入拷贝的激活；否则验证批永远只使用预填充留下的固定槽位。
            if (s.e.cache) |ec| {
                if (s.adapt_job_submitted) {
                    s.worker.wait();
                    s.adapt_job_submitted = false;
                }
                s.e.tick +%= 1;
                var any_pending = false;
                for (ec.layers) |c| if (layerHasPending(&c)) {
                    any_pending = true;
                    break;
                };
                if (any_pending) {
                    try g.syncCopyStream();
                    for (ec.layers) |*c| activatePendingSwaps(c, s.e.tick);
                }
                s.e.adapt_left = s.e.adapt_swaps;
            }
            const host_sampling = e.sampler.temperature > 0 and !Session.plainTemperature(e);
            const spec_drafts = if (host_sampling) 1 else active_drafts;
            const verify_rows = spec_drafts + 1;
            const td0 = if (prof_on) nowNs() else 0;
            var proposals: [4]u32 = undefined;
            const tdi0 = if (prof_on) nowNs() else 0;
            try s.inputs(&g, tokens, pos, 1, 0, emb, ple, indices);
            if (tdi0 != 0) mtp_draft_input_ns += nowNs() - tdi0;
            var draft_idx: usize = 0;
            while (draft_idx < spec_drafts) : (draft_idx += 1) {
                if (draft_idx != 0) {
                    // 多步草稿链：上一步采样出的草稿 token 作为本步输入。
                    tokens[pos + draft_idx] = proposals[draft_idx - 1];
                    s.prefill_row_off = draft_idx;
                    const tdi = if (prof_on) nowNs() else 0;
                    try s.inputs(&g, tokens, pos + draft_idx, 1, draft_idx, emb, ple, indices);
                    if (tdi != 0) mtp_draft_input_ns += nowNs() - tdi;
                }
                s.draft_chain = draft_idx != 0;
                const tdr = if (prof_on) nowNs() else 0;
                try s.run(&g, .draft, pos + draft_idx, 1);
                if (tdr != 0) mtp_draft_run_ns += nowNs() - tdr;
                const tdt = if (prof_on) nowNs() else 0;
                proposals[draft_idx] = try s.token(&g);
                if (tdt != 0) mtp_draft_token_ns += nowNs() - tdt;
            }
            s.prefill_row_off = 0;
            s.draft_chain = false;
            if (td0 != 0) mtp_draft_ns += nowNs() - td0;
            const tv0 = if (prof_on) nowNs() else 0;
            // 最后一个草稿 token 写入验证末行并补齐其嵌入。
            tokens[pos + spec_drafts] = proposals[spec_drafts - 1];
            try s.inputs(&g, tokens, pos + spec_drafts, 1, spec_drafts, emb, ple, indices);
            if (spec_drafts > 1) {
                // 草稿链最后一步把控制块位置推进到 pos+spec_drafts-1，需要整块回写；
                // 单草稿时草稿步位置就是 pos，沿用原路径省一次控制块上传。
                try s.run(&g, .verify, pos, verify_rows);
            } else {
                try s.runAtCurrentPosition(&g, .verify, verify_rows);
            }
            var greedy_ids: [8]u32 = undefined;
            const sampling = e.sampler.temperature > 0;
            var samples: [8]Session.Sample = undefined;
            const device_sampling = sampling and Session.plainTemperature(e);
            if (device_sampling) {
                try g.get(std.mem.sliceAsBytes(samples[0..verify_rows]), s.outputs[0 .. 3 * verify_rows]);
            } else if (!sampling) {
                try g.get(std.mem.sliceAsBytes(greedy_ids[0..verify_rows]), s.outputs[0..verify_rows]);
            }
            var accepted_n: usize = 0;
            if (device_sampling) {
                while (accepted_n < spec_drafts and samples[accepted_n].token == proposals[accepted_n]) : (accepted_n += 1) {}
                next = samples[accepted_n].consume(&e.sampler);
            } else if (sampling) {
                while (accepted_n <= spec_drafts) : (accepted_n += 1) {
                    const tok = try s.sampleHost(&g, accepted_n);
                    if (accepted_n == spec_drafts or tok != proposals[accepted_n]) {
                        next = tok;
                        break;
                    }
                }
            } else {
                while (accepted_n < spec_drafts and greedy_ids[accepted_n] == proposals[accepted_n]) : (accepted_n += 1) {}
                next = greedy_ids[accepted_n];
            }
            if (tv0 != 0) mtp_verify_ns += nowNs() - tv0;
            rounds += 1;
            proposed += spec_drafts;
            const base_pos = pos;
            if (accepted_n < spec_drafts) {
                // 部分接受时没有逐行状态快照：退回只推进锚点，下一轮把首草稿当
                // 锚点重新处理。贪心与按行采样下该 token 与第 0 行结果一致，
                // 输出序列不变，只是这一轮少提交了草稿；空间上只需一份快照。
                if (accepted_n != 0 and device_sampling) {
                    next = samples[0].consume(&e.sampler);
                } else if (accepted_n != 0 and !sampling) {
                    next = greedy_ids[0];
                }
                try g.persist(s.shifted_hidden[0..wide], s.hidden[0..wide]);
                try s.runAtCurrentPosition(&g, .restore, 1);
                pos = base_pos + 1;
                active_drafts = 1;
                accept_streak = 0;
                continue;
            }
            accepted += accepted_n;
            if (active_drafts < s.spec_drafts) {
                // 只有长时间保持全接受才重新拉长，避免在中等接受率上振荡。
                accept_streak += 1;
                if (accept_streak >= 64) {
                    active_drafts = @min(s.spec_drafts, active_drafts + 1);
                    accept_streak = 0;
                }
            }
            for (proposals[0..accepted_n]) |tok| {
                if (tok == e.eos) {
                    next = e.eos;
                    break :generate_tokens;
                }
                produced += 1;
                if (progress) |cb| cb(ctx, tok);
                if (produced == count or (halt != null and halt.?.*)) break :generate_tokens;
            }
            try g.persist(s.shifted_hidden[0..wide], s.hidden[accepted_n * wide ..][0..wide]);
            const ta0 = if (prof_on) nowNs() else 0;
            const tar = if (prof_on) nowNs() else 0;
            // 已接受的草稿行用主干隐藏重建草稿层 KV，供下一轮草稿继续使用。
            try s.run(&g, .accepted_draft, base_pos + 1, accepted_n);
            if (tar != 0) mtp_accept_run_ns += nowNs() - tar;
            if (ta0 != 0) mtp_accept_ns += nowNs() - ta0;
            pos = base_pos + accepted_n + 1;
        }
        const end = std.Io.Clock.Timestamp.now(e.io, .awake);
        const ms = @as(f64, @floatFromInt(mid.durationTo(end).raw.nanoseconds)) / 1e6;
        if (prof_on and cg_frames != 0) std.debug.print("[qwen4exp-cg] decode frames={d} pre={d:.1}ms mixer={d:.1}ms post={d:.1}ms ffn={d:.1}ms (expert={d:.1}ms cpu={d:.1}ms get={d:.1}ms sync={d:.1}ms gate={d:.1}ms swiglu={d:.1}ms down={d:.1}ms hot={d} cold={d})\n", .{ cg_frames, @as(f64, @floatFromInt(cg_pre_ns)) / 1e6, @as(f64, @floatFromInt(cg_mix_ns)) / 1e6, @as(f64, @floatFromInt(cg_post_ns)) / 1e6, @as(f64, @floatFromInt(cg_ffn_ns)) / 1e6, @as(f64, @floatFromInt(cg_expert_ns)) / 1e6, @as(f64, @floatFromInt(cg_expert_cpu_ns)) / 1e6, @as(f64, @floatFromInt(cg_expert_get_ns)) / 1e6, @as(f64, @floatFromInt(cg_expert_sync_ns)) / 1e6, @as(f64, @floatFromInt(cg_cpu_gate_ns)) / 1e6, @as(f64, @floatFromInt(cg_cpu_swiglu_ns)) / 1e6, @as(f64, @floatFromInt(cg_cpu_down_ns)) / 1e6, cg_expert_hot, cg_expert_cold });
        if (prof_on and cg_frames != 0) std.debug.print("[qwen4exp-cg] decode host input={d:.1}ms run={d:.1}ms token={d:.1}ms\n", .{ @as(f64, @floatFromInt(cg_input_ns)) / 1e6, @as(f64, @floatFromInt(cg_run_ns)) / 1e6, @as(f64, @floatFromInt(cg_token_ns)) / 1e6 });
        if (prof_on and cg_frames != 0) std.debug.print("[qwen4exp-cg] adapt swaps={d} {d:.1}MiB; staged={d} {d:.1}MiB\n", .{ cg_swaps, @as(f64, @floatFromInt(cg_swap_bytes)) / 1048576.0, cg_stage_experts, @as(f64, @floatFromInt(cg_stage_bytes)) / 1048576.0 });
        if (prof_on and cg_frames != 0) std.debug.print("[qwen4exp-cg] gpu dense={d:.1}ms shared={d:.1}ms gap={d:.1}ms hot={d:.1}ms merge={d:.1}ms\n", .{ @as(f64, @floatFromInt(trace_dense_ns)) / 1e6, @as(f64, @floatFromInt(trace_shared_ns)) / 1e6, @as(f64, @floatFromInt(trace_gap_ns)) / 1e6, @as(f64, @floatFromInt(trace_hot_ns)) / 1e6, @as(f64, @floatFromInt(trace_merge_ns)) / 1e6 });
        if (prof_on and rounds != 0) std.debug.print("[qwen4exp-mtp-gpu] dense={d:.1}ms shared={d:.1}ms gap={d:.1}ms hot={d:.1}ms merge={d:.1}ms\n", .{ @as(f64, @floatFromInt(trace_dense_ns)) / 1e6, @as(f64, @floatFromInt(trace_shared_ns)) / 1e6, @as(f64, @floatFromInt(trace_gap_ns)) / 1e6, @as(f64, @floatFromInt(trace_hot_ns)) / 1e6, @as(f64, @floatFromInt(trace_merge_ns)) / 1e6 });
        if (prof_on and rounds != 0) std.debug.print("[qwen4exp-mtp] rounds={d} draft={d:.1}ms verify={d:.1}ms accept={d:.1}ms | per-round draft={d:.1}ms verify={d:.1}ms accept={d:.1}ms | draft in={d:.1} run={d:.1} tok={d:.1} accept run={d:.1} | batch get={d:.1}ms upload={d:.1}ms wave={d:.1}ms cpu={d:.1}ms merge={d:.1}ms hot={d} cold={d}\n", .{ rounds, @as(f64, @floatFromInt(mtp_draft_ns)) / 1e6, @as(f64, @floatFromInt(mtp_verify_ns)) / 1e6, @as(f64, @floatFromInt(mtp_accept_ns)) / 1e6, @as(f64, @floatFromInt(mtp_draft_ns)) / 1e6 / @as(f64, @floatFromInt(rounds)), @as(f64, @floatFromInt(mtp_verify_ns)) / 1e6 / @as(f64, @floatFromInt(rounds)), @as(f64, @floatFromInt(mtp_accept_ns)) / 1e6 / @as(f64, @floatFromInt(rounds)), @as(f64, @floatFromInt(mtp_draft_input_ns)) / 1e6, @as(f64, @floatFromInt(mtp_draft_run_ns)) / 1e6, @as(f64, @floatFromInt(mtp_draft_token_ns)) / 1e6, @as(f64, @floatFromInt(mtp_accept_run_ns)) / 1e6, @as(f64, @floatFromInt(cgw_get_ns)) / 1e6, @as(f64, @floatFromInt(cgw_upload_ns)) / 1e6, @as(f64, @floatFromInt(cgw_wave_ns)) / 1e6, @as(f64, @floatFromInt(cgw_cpu_ns)) / 1e6, @as(f64, @floatFromInt(cgw_merge_ns)) / 1e6, cg_expert_hot, cg_expert_cold });
        if (prof_on and cg_frames != 0) {
            const lim = @min(s.layers.len, cg_layer_hot.len);
            for (0..lim) |li| std.debug.print("[qwen4exp-cg] layer {d} hot={d} cold={d} cpu={d:.1}ms swaps={d}\n", .{
                li, cg_layer_hot[li], cg_layer_cold[li],
                @as(f64, @floatFromInt(cg_layer_cpu_ns[li])) / 1e6, cg_layer_swaps[li],
            });
        }
        return .{
            .tokens = try a.dupe(u32, tokens[prompt.len..][0..produced]),
            .prefill_ms = @as(f64, @floatFromInt(start.durationTo(mid).raw.nanoseconds)) / 1e6,
            .decode_ms = ms,
            .ms_per_token = ms / @as(f64, @floatFromInt(@max(1, produced))),
            .hit_eos = count > 0 and next == e.eos,
            .hit_context_limit = count < requested and produced == count,
            .spec_rounds = rounds,
            .spec_proposed = proposed,
            .spec_accepted = accepted,
        };
    }

    // 交替录制和重放不同批宽，逐次检查末行的完整分布，覆盖池边界和 PLE 历史。
    /// 多卡流水线推理（>=2 张可见 CUDA 卡时自动启用）。
    ///
    /// 每个 stage 有自己的 CUDA Graph 与 Session（层区间、KV/GDN 缓存、权重都在
    /// 自己的设备上）。按 `batch` 分块预填充，各 stage 顺序处理同一块并把
    /// hidden（`rows × d × hc` f32）经 host 缓冲 `hres` 交给下一个 stage；
    /// 末 stage 完成 final HC + head + 末行采样。若显存不足有空余层被规划到
    /// host stage（最后一个 stage，`stage_dev < 0`），这些层在主机上按 token
    /// 依次执行（`forwardRange`）。
    const StagedRunner = struct {
        e: *Engine,
        graphs: []G,
        sessions: []Session,
        tokens: []u32,
        hres: []f32,
        emb: []f32,
        ple_buf: []f32,
        indices: []usize,
        has_host: bool,
        host_state: []State,
        host_ple_hist: []f32,
        host_logits: []f32,
        host_scratch: []f32,
        n_gpu: usize,
        n_stages: usize,
        batch: usize,
        wide: usize,
        cap: usize,
        /// 预填充流水线环深：0 = 旧同步路径；>0 = 各 stage 流按块异步交替执行。
        ring: usize = 0,
        /// 每个（stage 链接, ring 槽）一份钉住的 host 中转缓冲：`batch * wide` 个 f32。
        pin: []?*anyopaque = &.{},
        /// 每个（stage 链接, ring 槽）事件：`ev_d2h` 由 stage k 写完后记录，
        /// `ev_h2d` 由 stage k+1 读完 pin 后记录（供 ring 槽复用前等待）。
        ev_d2h: []?*anyopaque = &.{},
        ev_h2d: []?*anyopaque = &.{},
        pending_sample: Session.Sample = undefined,
        has_pending_sample: bool = false,

        fn select(dev: c_int) !void {
            if (!backend.selectCudaDevice(dev)) return error.DeviceUnavailable;
        }

        /// 分配跨 stage 流水线所需的钉住缓冲与事件；失败时不启用（保持同步路径）。
        fn initPipe(s: *StagedRunner) !bool {
            if (s.has_host or s.n_gpu < 2 or s.ring == 0) return false;
            const links = s.n_gpu - 1;
            const n = links * s.ring;
            const pin_bytes = s.batch * s.wide * 4;
            s.pin = try s.e.arena.allocator().alloc(?*anyopaque, n);
            @memset(s.pin, null);
            s.ev_d2h = try s.e.arena.allocator().alloc(?*anyopaque, n);
            @memset(s.ev_d2h, null);
            s.ev_h2d = try s.e.arena.allocator().alloc(?*anyopaque, n);
            @memset(s.ev_h2d, null);
            for (0..n) |i| {
                var p: ?*anyopaque = null;
                if (cudaHostAlloc(&p, pin_bytes, 0) != 0 or p == null) return false;
                s.pin[i] = p;
            }
            // CUDA 事件绑定创建时的设备上下文：ev_d2h[link] 在源 stage 的设备上创建
            // （由源 stage 的流记录），ev_h2d[link] 在目标 stage 的设备上创建。
            for (0..links) |k| {
                try select(s.e.stage_dev[k]);
                for (0..s.ring) |r| {
                    var ev: ?*anyopaque = null;
                    if (cudaEventCreateWithFlags(&ev, 2) != 0 or ev == null) return false;
                    s.ev_d2h[k * s.ring + r] = ev;
                }
                try select(s.e.stage_dev[k + 1]);
                for (0..s.ring) |r| {
                    var ev: ?*anyopaque = null;
                    if (cudaEventCreateWithFlags(&ev, 2) != 0 or ev == null) return false;
                    s.ev_h2d[k * s.ring + r] = ev;
                }
            }
            return true;
        }

        fn deinitPipe(s: *StagedRunner) void {
            for (s.pin) |p| {
                if (p != null) _ = cudaFreeHost(p);
            }
            for (s.ev_d2h) |ev| {
                if (ev != null) _ = cudaEventDestroy(ev);
            }
            for (s.ev_h2d) |ev| {
                if (ev != null) _ = cudaEventDestroy(ev);
            }
            s.pin = &.{};
            s.ev_d2h = &.{};
            s.ev_h2d = &.{};
        }

        fn deinit(s: *StagedRunner) void {
            s.deinitPipe();
            var k: usize = s.n_gpu;
            while (k > 0) {
                k -= 1;
                s.sessions[k].deinit(&s.graphs[k]);
                s.graphs[k].deinit();
            }
        }

        /// 预填充流水线块：与同步 `chunk` 相同的语义（每块 `n` 行、位置 `pos`），
        /// 但所有 stage 的内核与显存拷贝都以事件串起来异步排队：stage k 处理块 c
        /// 时 stage k+1 可同时处理块 c-1（经钉住 host 缓冲 `pin` 传递 hidden）。
        /// `chunk_index` 是从 0 递增的块序号（决定 ring 槽与保压等待）。
        fn chunkPipelined(s: *StagedRunner, pos: usize, n: usize, phase: Phase, chunk_index: usize) !void {
            const e = s.e;
            const wide = s.wide;
            const ring = s.ring;
            const r = chunk_index % ring;
            const bytes = n * wide * 4;
            for (0..s.n_gpu) |k| {
                try select(e.stage_dev[k]);
                const g = &s.graphs[k];
                const ss = &s.sessions[k];
                if (k == 0) {
                    const ple_here = if (e.ple) |p| (p.layer >= e.stage_begin[0] and p.layer < e.stage_end[0]) else false;
                    if (ple_here) try ss.inputs(g, s.tokens, pos, n, 0, s.emb, s.ple_buf, s.indices);
                } else {
                    // 末 stage 启用 MTP 时，预填充块与 verify 需要把嵌入行上传到该
                    // stage（草稿追赶与接受后的补算读 `embeddings`）。
                    if (k == s.n_gpu - 1 and ss.mtp_on and (phase == .prompt or phase == .last or phase == .verify))
                        try ss.inputs(g, s.tokens, pos, n, 0, s.emb, s.ple_buf, s.indices);
                    const link = (k - 1) * ring + r;
                    const rcw = cudaStreamWaitEvent(g.rawStream(), s.ev_d2h[link].?, 0);
                    if (rcw != 0) { std.debug.print("[pipe] wait k={d} rc={d} {s}\n", .{ k, rcw, cudaGetErrorString(rcw) }); return error.CudaEventWaitFailed; }
                    const pin_src: [*]const u8 = @ptrCast(s.pin[link].?);
                    try g.putAsync(ss.hidden_in[0 .. n * wide], pin_src[0..bytes]);
                    const rce = cudaEventRecord(s.ev_h2d[link].?, g.rawStream());
                    if (rce != 0) { std.debug.print("[pipe] rec h2d k={d} rc={d} {s}\n", .{ k, rce, cudaGetErrorString(rce) }); return error.CudaEventRecordFailed; }
                }
                const ctl = backend.GraphCtl{
                    .pos = @intCast(pos),
                    .kv_slot = @intCast(pos),
                    .rope_base_bits = @bitCast(e.theta),
                    .rows = @intCast(n),
                    .vocab = @intCast(e.head.rows),
                    .temperature_bits = @bitCast(e.sampler.temperature),
                    .top_k = @intCast(e.sampler.top_k),
                    .top_p_bits = @bitCast(e.sampler.top_p),
                    .rng_lo = @bitCast(@as(u32, @truncate(e.sampler.state))),
                    .rng_hi = @bitCast(@as(u32, @truncate(e.sampler.state >> 32))),
                };
                try g.putAsync(g.ctl, std.mem.asBytes(&ctl));
                try ss.runStaged(g, phase, pos, n);
                if (k + 1 < s.n_gpu) {
                    const link = k * ring + r;
                    // 复用 ring 槽前先等下一 stage 把旧数据从 pin 搬走。
                    if (chunk_index >= ring) {
                        if (cudaStreamWaitEvent(g.rawStream(), s.ev_h2d[link].?, 0) != 0) return error.CudaEventWaitFailed;
                    }
                    const pin_dst: [*]u8 = @ptrCast(s.pin[link].?);
                    const rcc = cudaMemcpyAsync(pin_dst, @ptrCast(ss.hidden_out.ptr), bytes, 2, g.rawStream());
                    if (rcc != 0) { std.debug.print("[pipe] d2h k={d} rc={d} {s}\n", .{ k, rcc, cudaGetErrorString(rcc) }); return error.CudaMemcpyFailed; }
                    const rcd = cudaEventRecord(s.ev_d2h[link].?, g.rawStream());
                    if (rcd != 0) { std.debug.print("[pipe] rec d2h k={d} rc={d} {s}\n", .{ k, rcd, cudaGetErrorString(rcd) }); return error.CudaEventRecordFailed; }
                }
            }
        }

        fn makeCtl(s: *StagedRunner, pos: usize, n: usize) backend.GraphCtl {
            const e = s.e;
            const state = e.sampler.state;
            return .{
                .pos = @intCast(pos),
                .kv_slot = @intCast(pos),
                .rope_base_bits = @bitCast(e.theta),
                .rows = @intCast(n),
                .vocab = @intCast(e.head.rows),
                .temperature_bits = @bitCast(e.sampler.temperature),
                .top_k = @intCast(e.sampler.top_k),
                .top_p_bits = @bitCast(e.sampler.top_p),
                .rng_lo = @bitCast(@as(u32, @truncate(state))),
                .rng_hi = @bitCast(@as(u32, @truncate(state >> 32))),
            };
        }

        /// 草稿步（仅末 stage）：上传草稿 token 的嵌入行，运行 MTP 层 + head，返回草稿 token。
        fn draftStep(s: *StagedRunner, pos: usize, token: u32) !u32 {
            const e = s.e;
            const k = s.n_gpu - 1;
            try select(e.stage_dev[k]);
            const g = &s.graphs[k];
            const ss = &s.sessions[k];
            // 草稿层的输入嵌入在第 0 行：embed 权重只在 stage 0 的显存里，由主机
            // 读行后上传到末 stage。
            e.embed.row(s.emb[0..e.d], token);
            try g.putAsync(ss.embeddings[0..e.d], std.mem.sliceAsBytes(s.emb[0..e.d]));
            const ctl = s.makeCtl(pos, 1);
            try g.putAsync(g.ctl, std.mem.asBytes(&ctl));
            try g.setToken(0, token);
            try ss.runStaged(g, .draft, pos, 1);
            return s.draftToken();
        }

        /// 读末 stage 的草稿 token：`.draft` 的 finishLogits 恒为 argmax，行存放 u32。
        fn draftToken(s: *StagedRunner) !u32 {
            const e = s.e;
            const k = s.n_gpu - 1;
            try select(e.stage_dev[k]);
            const g = &s.graphs[k];
            const ss = &s.sessions[k];
            var id: u32 = undefined;
            try g.get(std.mem.asBytes(&id), ss.outputs[0..1]);
            return id;
        }

        const VerifyResult = struct { first: u32, second: u32, has_second: bool };

        /// 读 verify 的两行结果：贪心读两个 argmax；温度采样时按采样器规则依次消费。
        /// 普通温度（不过滤）第 2 行的 Sample 留到接受后再消费（拒绝时不推进状态）。
        fn verifyTokens(s: *StagedRunner) !VerifyResult {
            const e = s.e;
            const k = s.n_gpu - 1;
            try select(e.stage_dev[k]);
            const g = &s.graphs[k];
            const ss = &s.sessions[k];
            if (e.sampler.temperature > 0) {
                if (Session.plainTemperature(e)) {
                    var samples: [2]Session.Sample = undefined;
                    try g.get(std.mem.asBytes(&samples), ss.outputs[0..6]);
                    const first = samples[0].consume(&e.sampler);
                    s.pending_sample = samples[1];
                    s.has_pending_sample = true;
                    return .{ .first = first, .second = 0, .has_second = false };
                }
                try g.get(std.mem.sliceAsBytes(ss.host_logits[0..e.head.rows]), ss.outputs[0..e.head.rows]);
                const first = e.sampler.sample(ss.host_logits, ss.sample_work);
                try g.get(std.mem.sliceAsBytes(ss.host_logits[0..e.head.rows]), ss.outputs[e.head.rows .. 2 * e.head.rows]);
                const second = e.sampler.sample(ss.host_logits, ss.sample_work);
                return .{ .first = first, .second = second, .has_second = true };
            }
            var ids: [2]u32 = undefined;
            try g.get(std.mem.asBytes(&ids), ss.outputs[0..2]);
            return .{ .first = ids[0], .second = ids[1], .has_second = true };
        }

        /// 接受后取第 2 行奖励词元（仅普通温度采样需要延后消费）。
        fn bonusToken(s: *StagedRunner, vr: VerifyResult) !u32 {
            if (vr.has_second) return vr.second;
            if (!s.has_pending_sample) return error.InvalidState;
            s.has_pending_sample = false;
            var result = s.pending_sample;
            return result.consume(&s.e.sampler);
        }

        /// 拒绝分支：末 stage 把 verify 行 0 的残差保存到 shifted_hidden，然后各 stage
        /// 回滚递推状态到 verify 第 0 行之后。
        fn restoreAfterReject(s: *StagedRunner, pos: usize) !void {
            const e = s.e;
            const wide = s.wide;
            const last = s.n_gpu - 1;
            try select(e.stage_dev[last]);
            try s.graphs[last].persist(s.sessions[last].shifted_hidden[0..wide], s.sessions[last].hidden[0..wide]);
            for (0..s.n_gpu) |k| {
                try select(e.stage_dev[k]);
                const g = &s.graphs[k];
                const ctl = s.makeCtl(pos, 1);
                try g.putAsync(g.ctl, std.mem.asBytes(&ctl));
                try s.sessions[k].runStaged(g, .restore, pos, 1);
            }
        }

        /// 接受分支：用 verify 行 0 残差与草稿 token 的嵌入更新草稿缓存，并把行 1 残差
        /// 保存为下一轮草稿的 shifted_hidden。
        fn acceptedDraft(s: *StagedRunner, pos: usize) !void {
            const e = s.e;
            const wide = s.wide;
            const last = s.n_gpu - 1;
            try select(e.stage_dev[last]);
            const g = &s.graphs[last];
            const ss = &s.sessions[last];
            const ctl = s.makeCtl(pos, 1);
            try g.putAsync(g.ctl, std.mem.asBytes(&ctl));
            try ss.runStaged(g, .accepted_draft, pos, 1);
            try g.persist(ss.shifted_hidden[0..wide], ss.hidden[wide..][0..wide]);
        }

        /// 运行一个 chunk（`n` 行、位置 `pos`）：所有 GPU stage 顺序执行；
        /// 末 stage 若为 host 则按 token 顺序在主机执行。
        fn chunk(s: *StagedRunner, pos: usize, n: usize, phase: Phase) !void {
            const e = s.e;
            const wide = s.wide;
            for (0..s.n_gpu) |k| {
                try select(e.stage_dev[k]);
                const g = &s.graphs[k];
                const ss = &s.sessions[k];
                const ple_here = if (e.ple) |p| (p.layer >= e.stage_begin[k] and p.layer < e.stage_end[k]) else false;
                if (k == 0 or ple_here) {
                    try ss.inputs(g, s.tokens, pos, n, 0, s.emb, s.ple_buf, s.indices);
                    if (k != 0) ss.pending_token = null;
                }
                if (k > 0) try g.putAsync(ss.hidden_in, std.mem.sliceAsBytes(s.hres[0 .. n * wide]));
                const ctl = backend.GraphCtl{
                    .pos = @intCast(pos),
                    .kv_slot = @intCast(pos),
                    .rope_base_bits = @bitCast(e.theta),
                    .rows = @intCast(n),
                    .vocab = @intCast(e.head.rows),
                    .temperature_bits = @bitCast(e.sampler.temperature),
                    .top_k = @intCast(e.sampler.top_k),
                    .top_p_bits = @bitCast(e.sampler.top_p),
                    .rng_lo = @bitCast(@as(u32, @truncate(e.sampler.state))),
                    .rng_hi = @bitCast(@as(u32, @truncate(e.sampler.state >> 32))),
                };
                try g.putAsync(g.ctl, std.mem.asBytes(&ctl));
                try ss.runStaged(g, phase, pos, n);
                if (k + 1 < s.n_stages) {
                    try g.get(std.mem.sliceAsBytes(s.hres[0 .. n * wide]), ss.hidden_out);
                }
            }
            if (s.has_host) {
                const last = s.n_stages - 1;
                const hb = e.stage_begin[last];
                const he = e.stage_end[last];
                const want_logits = phase == .last or phase == .decode;
                var work = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer work.deinit();
                for (0..n) |r| {
                    _ = work.reset(.retain_capacity);
                    const pr = pos + r;
                    const res_buf = s.hres[r * wide ..][0 .. wide];
                    const lg: ?[]f32 = if (want_logits and r + 1 == n) s.host_logits else null;
                    try e.forwardRange(work.allocator(), s.host_state, s.tokens[0 .. pr + 1], s.host_ple_hist, lg, &e.host_o.?, res_buf, hb, he);
                }
            }
        }

        fn sampleToken(s: *StagedRunner) !u32 {
            const e = s.e;
            if (s.has_host) return e.sampler.sample(s.host_logits, s.host_scratch);
            const k = s.n_gpu - 1;
            try select(e.stage_dev[k]);
            const g = &s.graphs[k];
            const ss = &s.sessions[k];
            if (e.sampler.temperature > 0) {
                var result: Session.Sample = undefined;
                try g.get(std.mem.asBytes(&result), ss.outputs[0..3]);
                return result.consume(&e.sampler);
            }
            var id: u32 = undefined;
            try g.get(std.mem.asBytes(&id), ss.outputs[0..1]);
            return id;
        }
    };

    fn generateStaged(e: *Engine, a: A, prompt: []const u32, count: usize, requested: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !common.GenResult {
        const io = e.io;
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const mem = arena.allocator();
        const n_stages = e.stage_dev.len;
        const has_host = e.stage_dev[n_stages - 1] < 0;
        const n_gpu = n_stages - @intFromBool(has_host);
        const wide = e.d * e.hc;
        const cap = prompt.len + count;
        const batch = @max(@as(usize, 1), @min(e.stagedBatch(), cap));
        const graphs = try mem.alloc(G, n_gpu);
        const sessions = try mem.alloc(Session, n_gpu);
        var runner = StagedRunner{
            .e = e,
            .graphs = graphs,
            .sessions = sessions,
            .tokens = try mem.alloc(u32, cap),
            .hres = try mem.alloc(f32, batch * wide),
            .emb = try mem.alloc(f32, batch * e.d),
            .ple_buf = try mem.alloc(f32, batch * e.d),
            .indices = try mem.alloc(usize, if (e.ple) |p| p.sizes.len else 0),
            .has_host = has_host,
            .host_state = &.{},
            .host_ple_hist = &.{},
            .host_logits = &.{},
            .host_scratch = &.{},
            .n_gpu = n_gpu,
            .n_stages = n_stages,
            .batch = batch,
            .wide = wide,
            .cap = cap,
        };
        var built: usize = 0;
        errdefer {
            var k: usize = built;
            while (k > 0) {
                k -= 1;
                sessions[k].deinit(&graphs[k]);
                graphs[k].deinit();
            }
        }
        for (0..n_gpu) |k| {
            try StagedRunner.select(e.stage_dev[k]);
            graphs[k] = try G.initWithBudget(mem, null);
            sessions[k] = try Session.initRange(e, mem, &graphs[k], cap, batch, e.stage_begin[k], e.stage_end[k]);
            sessions[k].pipe_mode = true;
            sessions[k].pipe_idx = k;
            sessions[k].pipe_count = n_stages;
            if (k > 0) sessions[k].hidden_in = try graphs[k].alloc(batch * wide);
            if (k + 1 < n_stages) sessions[k].hidden_out = try graphs[k].alloc(batch * wide);
            if (k + 1 == n_stages) sessions[k].staged_logits = try graphs[k].alloc(e.head.rows);
            built = k + 1;
            // 让 >=128 的预填充块走 cuBLAS 句柄路径（与单卡路径一致）。
            try graphs[k].initDense();
        }
        if (has_host) {
            const hb = e.stage_begin[n_stages - 1];
            const he = e.stage_end[n_stages - 1];
            const hs = try e.initStateRange(mem, cap, hb, he);
            runner.host_state = hs.layers;
            runner.host_ple_hist = hs.ple_history;
            runner.host_logits = try mem.alloc(f32, e.head.rows);
            runner.host_scratch = try mem.alloc(f32, e.head.rows);
        }
        defer runner.deinit();
        // 全设备 stage 时启用跨 stage 预填充流水线（ring 深度 2）。
        runner.ring = 2;
        const piped = try runner.initPipe();
        // MTP 推测解码：末 stage 挂草稿层（e.nextn 仅在全设备流水线加载）时启用。
        const mtp_active = piped and e.nextn != null and !has_host and n_gpu >= 2;
        if (mtp_active) sessions[n_gpu - 1].mtp_on = true;
        @memcpy(runner.tokens[0..prompt.len], prompt);

        const start = std.Io.Clock.Timestamp.now(io, .awake);
        // ---- 预填充 ----
        var pos: usize = 0;
        var chunk_index: usize = 0;
        while (pos < prompt.len) {
            const n = @min(batch, prompt.len - pos);
            const is_last = pos + n == prompt.len;
            if (piped) {
                try runner.chunkPipelined(pos, n, if (is_last) .last else .prompt, chunk_index);
            } else {
                try runner.chunk(pos, n, if (is_last) .last else .prompt);
            }
            pos += n;
            chunk_index += 1;
        }
        if (e.staged_logits_out) |outb| {
            if (has_host) {
                @memcpy(outb, runner.host_logits[0..outb.len]);
            } else {
                const k = n_gpu - 1;
                try StagedRunner.select(e.stage_dev[k]);
                try graphs[k].get(std.mem.sliceAsBytes(outb), sessions[k].staged_logits);
            }
        }
        const mid = std.Io.Clock.Timestamp.now(io, .awake);
        var next: u32 = if (count > 0) try runner.sampleToken() else 0;
        // ---- 解码 ----
        const tokens_out = try mem.alloc(u32, count);
        var produced: usize = 0;
        var eos = false;
        var rounds: usize = 0;
        var proposed: usize = 0;
        var accepted: usize = 0;
        while (produced < count and next != e.eos) {
            tokens_out[produced] = next;
            produced += 1;
            if (progress) |cb| cb(ctx, next);
            if (produced == count or (halt != null and halt.?.*)) break;
            if (pos >= e.limit) break;
            if (pos + 2 > e.limit) {
                // 上下文只剩一个位置时无法 verify 两行，退回普通单步解码。
                runner.tokens[pos] = next;
                if (piped) {
                    try runner.chunkPipelined(pos, 1, .decode, chunk_index);
                    chunk_index += 1;
                } else {
                    try runner.chunk(pos, 1, .decode);
                }
                pos += 1;
                next = try runner.sampleToken();
                continue;
            }
            if (mtp_active) {
                // ---- MTP 推测解码：1 个草稿 + 2 行 verify（与单设备 generate 周期相同）----
                runner.tokens[pos] = next;
                const proposal = try runner.draftStep(pos, next);
                runner.tokens[pos + 1] = proposal;
                try runner.chunkPipelined(pos, 2, .verify, chunk_index);
                chunk_index += 1;
                const vr = try runner.verifyTokens();
                rounds += 1;
                proposed += 1;
                pos += 1;
                // verify 行 0 的预测（锚点 token 之后的下一个词元）决定草稿是否被接受。
                next = vr.first;
                if (next != proposal) {
                    try runner.restoreAfterReject(pos);
                    continue;
                }
                accepted += 1;
                if (next == e.eos) break;
                tokens_out[produced] = next;
                produced += 1;
                if (progress) |cb| cb(ctx, next);
                if (produced == count or (halt != null and halt.?.*)) break;
                next = try runner.bonusToken(vr);
                try runner.acceptedDraft(pos);
                pos += 1;
                continue;
            }
            runner.tokens[pos] = next;
            if (piped) {
                // 解码同样用事件+钉住缓冲衔接各 stage，省去每 stage 一次主机同步。
                try runner.chunkPipelined(pos, 1, .decode, chunk_index);
                chunk_index += 1;
            } else {
                try runner.chunk(pos, 1, .decode);
            }
            pos += 1;
            next = try runner.sampleToken();
        }
        if (next == e.eos and produced < count) eos = true;
        const end = std.Io.Clock.Timestamp.now(io, .awake);
        const ms = @as(f64, @floatFromInt(mid.durationTo(end).raw.nanoseconds)) / 1e6;
        return .{
            .tokens = try a.dupe(u32, tokens_out[0..produced]),
            .prefill_ms = @as(f64, @floatFromInt(start.durationTo(mid).raw.nanoseconds)) / 1e6,
            .decode_ms = ms,
            .ms_per_token = if (produced > 0) ms / @as(f64, @floatFromInt(produced)) else 0,
            .hit_eos = eos,
            .hit_context_limit = count < requested and produced == count and pos >= e.limit,
            .spec_rounds = rounds,
            .spec_proposed = proposed,
            .spec_accepted = accepted,
        };
    }

    fn checkFixture(e: *Engine, a: A, tokens: []const u32, gold: []const u8, widths: []const usize, prompt_batches: usize, short_prefill: bool) !usize {
        var g = try G.initWithBudget(a, e.vram_budget);
        defer g.deinit();
        e.sampler = Sampler.init(.{ .temperature = 1 });
        var s = try Session.init(e, a, &g, tokens.len, tokens.len);
        defer s.deinit(&g);
        s.short_prefill = short_prefill;
        s.fixture_logits = try g.alloc(e.head.rows);
        const emb = try a.alloc(f32, tokens.len * e.d);
        const ple = try a.alloc(f32, emb.len);
        const indices = try a.alloc(usize, e.ple.?.sizes.len);
        const logits = try a.alloc(f32, e.head.rows);
        for (s.caches) |*c| if (c.state.len != 0) {
            c.before_state = try g.alloc(c.state.len);
            c.before_hist = try g.alloc(c.hist.len);
        };
        s.ple_before = try g.alloc(s.ple_hist.len);
        var pos: usize = 0;
        for (widths, 0..) |n, batch| {
            if (batch < prompt_batches) {
                try s.inputs(&g, tokens, pos, n, 0, emb, ple, indices);
                try s.run(&g, .prompt, pos, n);
                pos += n;
                continue;
            }
            if ((pos == 6 or n == CudaGraph.suffix_verify_rows) and n > 1) {
                try s.inputs(&g, tokens, pos, n, 0, emb, ple, indices);
                try s.run(&g, .verify, pos, n);
                try s.run(&g, .restore, pos + 1, 1);
                try s.inputs(&g, tokens, pos + 1, n - 1, 0, emb, ple, indices);
                try s.run(&g, if (n == 2) .decode else .last, pos + 1, n - 1);
            } else {
                try s.inputs(&g, tokens, pos, n, 0, emb, ple, indices);
                try s.run(&g, .last, pos, n);
            }
            try g.get(std.mem.sliceAsBytes(logits), s.fixture_logits);
            pos += n;
            var err: f64 = 0;
            var power: f64 = 0;
            for (logits, 0..) |v, j| {
                const off = ((pos - 1) * logits.len + j) * 4;
                const ref: f32 = @bitCast(std.mem.readInt(u32, gold[off..][0..4], .little));
                err += @as(f64, v - ref) * (v - ref);
                power += @as(f64, ref) * ref;
            }
            try std.testing.expect(err / power < 1e-5);
        }
        return s.stage_count;
    }
};

test "短批优先上传高频专家并遵守波次槽容量" {
    var counts = [_]usize{ 1, 2, 3, 4, 0 };
    var histogram: [5]usize = undefined;
    CudaGraph.Session.balanceShortExperts(&counts, 4, 2, &histogram);
    try std.testing.expectEqualSlices(usize, &.{ 0, 0, 3, 4, 0 }, &counts);
    counts = .{ 1, 2, 3, 4, 0 };
    CudaGraph.Session.balanceShortExperts(&counts, 4, 1, &histogram);
    try std.testing.expectEqualSlices(usize, &.{ 0, 0, 0, 4, 0 }, &counts);
}

test "后缀草稿优先使用最长匹配且不越过结束词元" {
    const tokens = [_]u32{ 9, 1, 2, 3, 5, 6, 99, 0, 1, 2, 3, 7, 8, 9, 1, 2, 3 };
    try std.testing.expectEqualSlices(u32, &.{ 5, 6 }, CudaGraph.suffixDraft(&tokens, 3, 3, 99));
    try std.testing.expectEqualSlices(u32, &.{}, CudaGraph.suffixDraft(&tokens, 5, 3, 99));
    try std.testing.expectEqualSlices(u32, &.{ 7, 8 }, CudaGraph.suffixDraft(tokens[7..], 3, 2, 99));
}

test "CUDA 路由行收集与散射同主机参照一致" {
    if (!backend.cuda_built) return;
    const a = std.testing.allocator;
    var g = try CudaGraph.G.init(a);
    defer g.deinit();
    const width = 257;
    const top = 2;
    var inputs: [3 * width]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const positions = [_]u32{ 5, 0, 3 };
    const x = try g.upload(std.mem.sliceAsBytes(&inputs));
    const pos = try g.upload(std.mem.sliceAsBytes(&positions));
    const gathered = try g.alloc(positions.len * width);
    const scattered = try g.alloc(6 * width);
    try g.clear(scattered);
    const Ctx = struct {
        x: CudaGraph.V, pos: CudaGraph.V, gathered: CudaGraph.V, scattered: CudaGraph.V,
        fn build(ctx: *@This(), graph: *CudaGraph.G) !void {
            try graph.gatherRoutedRows(ctx.gathered, ctx.x, ctx.pos, width, top);
            try graph.scatterRoutedRows(ctx.scattered, ctx.gathered, ctx.pos, width);
        }
    };
    var ctx = Ctx{ .x = x, .pos = pos, .gathered = gathered, .scattered = scattered };
    try g.runDirect(positions.len, &ctx, Ctx.build);
    var got: [6 * width]f32 = undefined;
    try g.get(std.mem.sliceAsBytes(&got), scattered);
    for (0..6) |r| for (0..width) |j| {
        var selected = false;
        for (positions) |v| if (v == r) { selected = true; break; };
        try std.testing.expectEqual(if (selected) inputs[(r / top) * width + j] else 0, got[r * width + j]);
    };
}

test "CUDA 掩码行选择与主机参照逐元素一致" {
    if (!backend.cuda_built) return;
    const a = std.testing.allocator;
    var g = try CudaGraph.G.init(a);
    defer g.deinit();
    const width = 257;
    var cpu: [3 * width]f32 = undefined;
    var gpu: [3 * width]f32 = undefined;
    for (&cpu, &gpu, 0..) |*c, *v, i| {
        c.* = @floatFromInt(i);
        v.* = -@as(f32, @floatFromInt(i));
    }
    const mask = [_]u32{ 0, 1, 0 };
    const dst = try g.upload(std.mem.sliceAsBytes(&cpu));
    const src = try g.upload(std.mem.sliceAsBytes(&gpu));
    const dm = try g.upload(std.mem.sliceAsBytes(&mask));
    const Ctx = struct {
        dst: CudaGraph.V, src: CudaGraph.V, mask: CudaGraph.V,
        fn build(ctx: *@This(), graph: *CudaGraph.G) !void {
            try graph.maskedRows(ctx.dst, ctx.src, ctx.mask, width);
        }
    };
    var ctx = Ctx{ .dst = dst, .src = src, .mask = dm };
    try g.runDirect(3, &ctx, Ctx.build);
    var got: [3 * width]f32 = undefined;
    try g.get(std.mem.sliceAsBytes(&got), dst);
    for (got, 0..) |value, i| try std.testing.expectEqual(if (mask[i / width] != 0) gpu[i] else cpu[i], value);
}

test "PLE 哈希保持 64 位回绕且只在前驱 EOS 截断" {
    const m = [_]u64{ 0xf000000000000007, 37, 101 };
    const sizes = [_]u64{ 97, 89 };
    const off = [_]u64{ 0, 97 };
    for ([_]struct { history: []const u32, prev: [2]u32 }{ .{ .history = &.{9}, .prev = .{ 11, 11 } }, .{ .history = &.{ 2, 11, 9 }, .prev = .{ 11, 11 } }, .{ .history = &.{ 2, 9, 11 }, .prev = .{ 9, 2 } } }) |c| {
        var ids: [2]usize = undefined;
        hashRows(&ids, c.history, 11, &m, &sizes, &off, 1);
        const prod: u64 = @truncate(@as(u128, c.history[c.history.len - 1]) * m[0]);
        const bi = prod ^ (@as(u64, c.prev[0]) * 37);
        try std.testing.expectEqual(bi % 97, ids[0]);
        try std.testing.expectEqual(97 + (bi ^ (@as(u64, c.prev[1]) * 101)) % 89, ids[1]);
    }
}
test "HC 的缩放、门控均值与逐流残差符合标量" {
    const x = [_]f32{ 2, -4, 6, 3 };
    var gate = [_]f32{ 1, 2, -1, 0 };
    const raw = gate;
    ops.wk_host_silu_div(&gate, 4, 2);
    for (raw, gate) |v, r| try std.testing.expectApproxEqAbs(v / 2 / (1 + @exp(-v / 2)), r, 1e-6);
    var y: [2]f32 = undefined;
    ops.wk_host_sigmoid_weighted_mean(&y, &x, &raw, 2, 2);
    var res = x;
    inject(&res, &y, &raw, 2, 2);
    for (0..2) |i| {
        const z = (x[i] / (1 + @exp(-raw[i])) + x[i + 2] / (1 + @exp(-raw[i + 2]))) / 2;
        try std.testing.expectApproxEqAbs(z, y[i], 1e-6);
        for (0..2) |h| try std.testing.expectApproxEqAbs(x[2 * h + i] + 2 * z / (1 + @exp(-raw[h] / 2)), res[2 * h + i], 1e-6);
    }
    ops.wk_host_mul_sigmoid(&y, &raw, 2);
    for (y, 0..) |v, i| try std.testing.expectApproxEqAbs((x[i] / (1 + @exp(-raw[i])) + x[i + 2] / (1 + @exp(-raw[i + 2]))) / 2 / (1 + @exp(-raw[i])), v, 1e-6);
}
test "QSA 排序对各头先取正部，路由只在选中专家间归一化" {
    var scores: [3]f32 = undefined;
    ops.wk_host_relu_dot_scores(&scores, &.{ 1, 0, -2, 1 }, &.{ 1, 1, 3, 0, 0, -1 }, 3, 2, 2);
    for (scores, [_]f32{ 1, 3, 0 }) |v, x| try std.testing.expectApproxEqAbs(x / @sqrt(@as(f32, 2)), v, 1e-6);
    var ids: [2]c_int = undefined;
    var w: [2]f32 = undefined;
    ops.wk_host_topk_softmax(&scores, 3, &ids, &w, 2);
    try std.testing.expectEqualSlices(c_int, &.{ 1, 0 }, &ids);
    try std.testing.expectApproxEqAbs(1 / (1 + @exp(-@sqrt(@as(f32, 2)))), w[0], 1e-6);
    try std.testing.expectApproxEqAbs(1 - w[0], w[1], 1e-6);
}
test "PLE FP8 行保留次正规数、极值、符号及独立比例" {
    var out: [6]f32 = undefined;
    ops.wk_host_decode_e4m3fn(&out, &.{ 0, 1, 0x38, 0x7e, 0xfe, 0xff }, 6, 0.5);
    try std.testing.expectEqualSlices(f32, &.{ 0, 1.0 / 1024.0, 0.5, 224, -224 }, out[0..5]);
    try std.testing.expect(std.math.isNan(out[5]));
}
test "PLE 门控与膨胀卷积保留不同词元的历史" {
    var hist = [_]f32{ 0, 0 };
    const eps: f32 = 0.25;
    const gate: f32 = 1 / (1 + @exp(-@sqrt(@as(f32, 1) / (1 + eps))));
    var prior = [_]f32{ 0, 0 };
    for ([_]f32{ 2, 3, -1, 4 }, 0..) |val, t| {
        var res = [_]f32{1};
        var key = [_]f32{1};
        var tmp: [1]f32 = undefined;
        applyPle(&res, &key, &.{val}, &.{1}, &.{1}, &.{1}, &.{ 2, 1 }, &hist, &tmp, 1, 1, 2, 2, t, eps);
        const g = val * gate;
        const norm = g / @sqrt(g * g + eps);
        const conv = 2 * prior[t % 2] + norm;
        try std.testing.expectApproxEqAbs(1 + g + conv / (1 + @exp(-conv)), res[0], 1e-5);
        prior[t % 2] = norm;
    }
}
test "GDN 输出使用 sigmoid 门并按值头独立推进状态" {
    var pool = try backend.MatvecContext.init(std.testing.allocator, std.testing.io, .cpu, 1, 1, 1);
    defer pool.deinit();
    var hist: [1]f32 = undefined;
    var state = [_]f32{ 0.1, 0.2 };
    var reference = state;
    const eps: f32 = 0.01;
    for (0..3) |t| {
        var qkv = [_]f32{ 1, -1, 2, 3 };
        const z = [_]f32{ -2, 1 };
        var y: [2]f32 = undefined;
        try applyRecurrent(&y, &qkv, &z, &.{ 0, 0, 0, 0 }, &.{ 0, 0 }, &.{ -1, -1 }, &.{ 1, 1, 1, 1 }, &.{1}, &hist, &state, t, 1, 1, 1, 2, eps, &pool, null);
        const qr: f32 = 1 / (1 + @exp(@as(f32, -1)));
        const kr: f32 = -1 / (1 + @exp(@as(f32, 1)));
        const q = qr / @sqrt(qr * qr + eps);
        const k = kr / @sqrt(kr * kr + eps);
        for (0..2) |h| {
            const v: f32 = @floatFromInt(h + 2);
            const old = reference[h] / 2;
            reference[h] = old + 0.5 * (v / (1 + @exp(-v)) - k * old) * k;
            const raw = q * reference[h];
            try std.testing.expectApproxEqAbs(reference[h], state[h], 1e-6);
            try std.testing.expectApproxEqAbs(raw / @sqrt(raw * raw + eps) / (1 + @exp(-z[h])), y[h], 1e-6);
        }
    }
}

test "压缩比例推导递推层与显式数组一致" {
    // 35B：40 个主干层 + 末层 MTP，每 4 层一个 full attention；显式数组与推导应逐层相同。
    var ratios: [41]u64 = undefined;
    for (&ratios, 0..) |*r, i| r.* = if (i % 4 == 3) 4 else 0;
    ratios[40] = 4;
    var derived: [41]u64 = undefined;
    fillRecurrent(&ratios, &derived);
    for (derived, 0..) |v, i| {
        const expect: u64 = @intFromBool(!(i % 4 == 3 or i == 40));
        try std.testing.expectEqual(expect, v);
    }
    // Flash-Next：48 层、无 MTP，同样每 4 层一个 full attention。
    var wide: [48]u64 = undefined;
    for (&wide, 0..) |*r, i| r.* = if (i % 4 == 3) 4 else 0;
    var out: [48]u64 = undefined;
    fillRecurrent(&wide, &out);
    var attention_layers: usize = 0;
    for (out) |v| attention_layers += @intFromBool(v == 0);
    try std.testing.expectEqual(@as(usize, 12), attention_layers);
    try std.testing.expectEqual(@as(u64, 0), out[3]);
    try std.testing.expectEqual(@as(u64, 1), out[2]);
}

test "24GB 卡上 35B 专家驻留设备，Flash-Next 专家留在主机" {
    const gib = 1 << 30;
    const free_24gb = 22 * gib;
    // 35B：28.7GB 文件，专家约 12.7GB，PLE 11.5GB，稠密约 4.5GB。
    try std.testing.expect(fitsResidentExperts(free_24gb, 28_700_000_000 - 11_500_000_000));
    try std.testing.expect(!fitsResidentExperts(6_000_000_000, 28_700_000_000 - 11_500_000_000));
    // Flash-Next：83.6GB 文件，专家约 51GB，PLE 28.8GB，稠密约 3.8GB。
    try std.testing.expect(!fitsResidentExperts(free_24gb, 83_600_000_000 - 28_800_000_000));
}

test "双分片主干逐位置对拍 llama.cpp 的全词表 logits，覆盖 QSA 预算和 PLE 历史" {
    const io = std.testing.io;
    const path = "testdata/qwen4/ht-q4-tiny-00001-of-00002.gguf";
    const gold = try std.Io.Dir.cwd().readFileAlloc(io, "testdata/qwen4/logits.f32", std.testing.allocator, .limited(10241));
    defer std.testing.allocator.free(gold);
    const tokens = [_]u32{ 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    try std.testing.expectEqual(tokens.len * 256 * 4, gold.len);
    for ([_]backend.Kind{ .cpu, .cuda }) |kind| {
        if (kind == .cuda and !backend.cuda_built) continue;
        var e: Engine = undefined;
        try e.load(std.testing.allocator, path, io, 1, kind, .f16, false);
        defer e.deinit();
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        if (backend.cuda_built and kind == .cuda) {
            _ = try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{ 1, 2, 3, 2, 2 }, 0, false);
            _ = try CudaGraph.checkFixture(&e, a, tokens[0..4], gold, &.{ 2, 2 }, 0, false);
            _ = try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{ 2, 2, 1, 3, 2 }, 2, false);
            _ = try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{ 2, 2, 2, 4 }, 0, false);
            _ = try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{ 2, 8 }, 0, false);
            _ = try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{ 2, 3, 5 }, 0, true);
        }
        const state = try e.initState(a, tokens.len);
        var logits: [256]f32 = undefined;
        for (0..tokens.len) |i| {
            try e.forward(a, state.layers, tokens[0 .. i + 1], state.ple_history, &logits);
            var err: f64 = 0;
            var power: f64 = 0;
            for (logits, 0..) |v, j| {
                const off = (i * 256 + j) * 4;
                const ref: f32 = @bitCast(std.mem.readInt(u32, gold[off..][0..4], .little));
                err += @as(f64, v - ref) * (v - ref);
                power += @as(f64, ref) * ref;
            }
            try std.testing.expect(err / power < 1e-5);
        }
        if (backend.cuda_built and kind == .cuda) {
            // 在原有逐 token 对照之后单独检查混合 CPU 专家路径。
            for (e.layers) |*w| {
                w.experts.a.device = null;
                if (w.experts.b) |*up| up.device = null;
                w.down.device = null;
            }
            _ = try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{ 1, 2, 3, 2, 2 }, 0, false);
            _ = try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{ 2, 2, 1, 3, 2 }, 2, false);
            // 每层只预热一个专家，覆盖一批内 GPU 命中与 CPU 未命中的合并。
            try e.initCache(a);
            for (e.layers, 0..) |_, li| {
                try e.promote(li, 0, 0);
                e.cache.?.layers[li].resident_capacity = 1;
                e.cache.?.layers[li].next = 1;
            }
            _ = try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{ 1, 2, 3, 2, 2 }, 0, false);
            // 单批十个词元会触发临时槽候选，检查结果及映射是否清理。
            try std.testing.expect((try CudaGraph.checkFixture(&e, a, &tokens, gold, &.{10}, 0, false)) > 0);
            for (e.cache.?.layers) |layer_cache| {
                try std.testing.expectEqual(@as(i16, 0), layer_cache.slot_of[0]);
                for (layer_cache.slot_of[1..]) |slot| try std.testing.expectEqual(@as(i16, -1), slot);
            }
        }
    }
}

test "CUDA 预填充一千零二十四行及尾行与 CPU 逐行前向一致" {
    if (!backend.cuda_built) return;
    const io = std.testing.io;
    const path = "testdata/qwen4/ht-q4-tiny-00001-of-00002.gguf";
    const a = std.testing.allocator;
    var cpu: Engine = undefined;
    try cpu.load(a, path, io, 1, .cpu, .f32, false);
    defer cpu.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tokens: [1025]u32 = undefined;
    var random = std.Random.DefaultPrng.init(47);
    for (&tokens) |*t| t.* = random.random().int(u8);
    const state = try cpu.initState(mem, tokens.len);
    const gold = try mem.alloc(u8, tokens.len * cpu.head.rows * 4);
    const logits = try mem.alloc(f32, cpu.head.rows);
    var row = std.heap.ArenaAllocator.init(a);
    defer row.deinit();
    for (0..tokens.len) |i| {
        try cpu.forward(row.allocator(), state.layers, tokens[0 .. i + 1], state.ple_history, logits);
        if (i >= 1023) @memcpy(gold[i * logits.len * 4 ..][0 .. logits.len * 4], std.mem.sliceAsBytes(logits));
        _ = row.reset(.retain_capacity);
    }
    var gpu: Engine = undefined;
    try gpu.load(a, path, io, 1, .cuda, .f32, false);
    defer gpu.deinit();
    _ = try CudaGraph.checkFixture(&gpu, mem, &tokens, gold, &.{ 1024, 1 }, 0, false);
    _ = try CudaGraph.checkFixture(&gpu, mem, &tokens, gold, &.{ 1024, 1 }, 1, false);
}

test "量化嵌入按词元与哈希头选行，长批上传和主机展开逐元素一致" {
    if (!backend.cuda_built) return;
    const rows = 129;
    const width = 96;
    var data: [7 * width / 32 * 18]u8 = undefined;
    for (0..data.len / 18) |b| {
        const block = data[b * 18 ..][0..18];
        std.mem.writeInt(u16, block[0..2], @bitCast(@as(f16, @floatFromInt(b + 1))), .little);
        for (block[2..], 0..) |*v, i| v.* = @truncate(b * 11 + i * 17);
    }
    var e: Engine = undefined;
    e.d = width;
    e.embed = .{ .cols = width, .rows = 7, .planes = 1, .kind = .iq4_nl, .bytes = &data };
    var p: Ple = undefined;
    p.table = .{ .cols = 32, .rows = 21, .planes = 1, .kind = .iq4_nl, .bytes = &data };
    p.eos = 6;
    p.mul = &.{ 7, 13 };
    p.sizes = &.{ 7, 7, 7 };
    p.offsets = &.{ 0, 7, 14 };
    p.per = 3;
    p.scale = 1;
    var g = try CudaGraph.G.init(std.testing.allocator);
    defer g.deinit();
    var s: CudaGraph.Session = undefined;
    s.e = &e;
    s.ple = p;
    s.packed_inputs = &.{};
    s.embeddings = try g.alloc((rows + 1) * width);
    s.ple_rows = try g.alloc(s.embeddings.len);
    var tokens: [rows + 1]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i % 7);
    var emb: [rows * width]f32 = undefined;
    var ple: [emb.len]f32 = undefined;
    var indices: [3]usize = undefined;
    try s.inputs(&g, &tokens, 1, rows, 1, &emb, &ple, &indices);
    try g.get(std.mem.asBytes(&emb), s.embeddings[width..]);
    try g.get(std.mem.asBytes(&ple), s.ple_rows[width..]);
    var expected: [width]f32 = undefined;
    for (tokens[1..], 0..) |id, r| {
        e.embed.row(&expected, id);
        try std.testing.expectEqualSlices(f32, &expected, emb[r * width ..][0..width]);
        readPleRow(p, &expected, &indices, tokens[0 .. r + 2]);
        try std.testing.expectEqualSlices(f32, &expected, ple[r * width ..][0..width]);
    }
}

test "多卡层划分按容量均衡且保持连续，放不下时余层归 host" {
    const a = std.testing.allocator;
    const gib: usize = 1 << 30;
    // 4 张等容量卡，40 层各 1.7 GiB → 每卡 10 层。
    var lb: [40]usize = @splat(1700 << 20);
    const caps4 = [_]usize{ 20 * gib, 20 * gib, 20 * gib, 20 * gib };
    const plan = try planStages(a, &lb, &caps4);
    defer a.free(plan.spans);
    try std.testing.expect(plan.all_on_devices);
    try std.testing.expectEqual(@as(usize, 4), plan.span_count);
    var total: usize = 0;
    for (plan.spans[0..plan.span_count], 0..) |sp, i| {
        try std.testing.expectEqual(@as(i32, @intCast(i)), sp.dev);
        try std.testing.expectEqual(total, sp.begin);
        total = sp.end;
        try std.testing.expectEqual(@as(usize, 10), sp.end - sp.begin);
    }
    try std.testing.expectEqual(@as(usize, 40), total);

    // 两张等容量卡各 10 GiB（约 6 层）→ 只装下前缀，余层归 host。
    const caps2 = [_]usize{ 10 * gib, 10 * gib };
    const plan2 = try planStages(a, &lb, &caps2);
    defer a.free(plan2.spans);
    try std.testing.expect(!plan2.all_on_devices);
    try std.testing.expect(plan2.span_count == 2);
    try std.testing.expectEqual(@as(usize, 6), plan2.spans[0].end - plan2.spans[0].begin);
    try std.testing.expectEqual(@as(usize, 6), plan2.spans[1].end - plan2.spans[1].begin);
    try std.testing.expectEqual(@as(usize, 12), plan2.host_begin);

    // 容量悬殊（一张 20 GiB、一张 10 GiB，总 30 GiB）：12 层 20.4 GiB 全部装下，
    // 大卡按比例多分。
    var lb_mix: [12]usize = @splat(1700 << 20);
    const caps_mix = [_]usize{ 20 * gib, 10 * gib };
    const plan3 = try planStages(a, &lb_mix, &caps_mix);
    defer a.free(plan3.spans);
    try std.testing.expect(plan3.all_on_devices);
    try std.testing.expectEqual(@as(usize, 2), plan3.span_count);
    const first = plan3.spans[0].end - plan3.spans[0].begin;
    const second = plan3.spans[1].end - plan3.spans[1].begin;
    try std.testing.expect(first > second);
    try std.testing.expectEqual(@as(usize, 12), first + second);

    // 单层超过任一卡容量：该层不可装入，前缀截断在它之前。
    var lb_big = [_]usize{ 1700 << 20, 30 * gib, 1700 << 20 };
    const caps_one = [_]usize{ 20 * gib };
    const plan4 = try planStages(a, &lb_big, &caps_one);
    defer a.free(plan4.spans);
    try std.testing.expect(!plan4.all_on_devices);
    try std.testing.expectEqual(@as(usize, 1), plan4.host_begin);
}

test "主机层区间前向与整段前向一致（多卡 host stage 拆分）" {
    const io = std.testing.io;
    const path = "testdata/qwen4/ht-q4-tiny-00001-of-00002.gguf";
    const a = std.testing.allocator;
    var e: Engine = undefined;
    try e.load(a, path, io, 1, .cpu, .f32, false);
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    const tokens = [_]u32{ 22, 23, 24, 25, 26 };
    const n = e.layers.len;
    const mid = n / 2;
    const wide = e.d * e.hc;

    const st_full = try e.initState(mem, tokens.len);
    const logits_full = try mem.alloc(f32, e.head.rows);
    for (0..tokens.len) |i| {
        try e.forward(mem, st_full.layers, tokens[0 .. i + 1], st_full.ple_history, logits_full);
    }
    const st_split = try e.initState(mem, tokens.len);
    const logits_split = try mem.alloc(f32, e.head.rows);
    var row = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer row.deinit();
    const res_buf = try row.allocator().alloc(f32, wide);
    for (0..tokens.len) |i| {
        const tok = tokens[i];
        e.embed.row(res_buf[0..e.d], tok);
        for (1..e.hc) |h| @memcpy(res_buf[h * e.d ..][0..e.d], res_buf[0..e.d]);
        _ = row.reset(.retain_capacity);
        try e.forwardRange(row.allocator(), st_split.layers[0..mid], tokens[0 .. i + 1], st_split.ple_history, null, &e.o, res_buf, 0, mid);
        _ = row.reset(.retain_capacity);
        try e.forwardRange(row.allocator(), st_split.layers[mid..], tokens[0 .. i + 1], st_split.ple_history, logits_split, &e.o, res_buf, mid, n);
        if (i + 1 == tokens.len) {
            for (logits_full, logits_split) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-5);
        }
    }
}

test "多卡流水线划分（单卡双 stage）与单卡 CUDA 一致" {
    if (!backend.cuda_built) return;
    if (backend.cudaDeviceCount() == 0) return;
    const io = std.testing.io;
    const a = std.testing.allocator;
    const path = "testdata/qwen4/ht-q4-tiny-00001-of-00002.gguf";
    const gold = try std.Io.Dir.cwd().readFileAlloc(io, "testdata/qwen4/logits.f32", a, .limited(10241));
    defer a.free(gold);
    const tokens = [_]u32{ 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    // 多卡：同一张卡上排两个 stage，验证 stage 划分、hidden 交接与小/大批路径
    var e2: Engine = undefined;
    try e2.loadWithStageDevices(a, path, io, 1, .cuda, .f16, false, null, &.{ 0, 0 }, null);
    defer e2.deinit();
    e2.sampler = Sampler.init(.{});
    try std.testing.expect(e2.isStaged());
    try std.testing.expect(e2.stage_dev.len == 2);
    try std.testing.expectEqual(e2.layers.len, e2.stage_end[e2.stage_end.len - 1]);
    try std.testing.expectEqual(@as(usize, 0), e2.stage_begin[0]);

    const out = try a.alloc(f32, e2.head.rows);
    defer a.free(out);
    e2.staged_logits_out = out;
    for ([_]usize{ 5, 10 }) |len| {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        @memset(out, 0);
        _ = try e2.generateRows(arena.allocator(), tokens[0..len], &.{}, 0, 0, null, null, null);
        var err: f64 = 0;
        var power: f64 = 0;
        for (out, 0..) |v, j| {
            const off = ((len - 1) * 256 + j) * 4;
            const ref: f32 = @bitCast(std.mem.readInt(u32, gold[off..][0..4], .little));
            err += @as(f64, v - ref) * (v - ref);
            power += @as(f64, ref) * ref;
        }
        try std.testing.expect(err / power < 1e-5);
    }
    // 大批（>128 行）走 runDirect + cuBLAS 路径
    var arena3 = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena3.deinit();
    const big = try arena3.allocator().alloc(u32, 130);
    @memcpy(big[0..tokens.len], &tokens);
    for (tokens.len..130) |i| big[i] = @intCast(i % 32);
    @memset(out, 0);
    _ = try e2.generateRows(arena3.allocator(), big, &.{}, 0, 0, null, null, null);
    // 只需能跑通并产生有限值；与单卡逐元素对拍由小批两项覆盖。
    for (out) |v| try std.testing.expect(std.math.isFinite(v));
}

test "多卡流水线带 host 尾段（显存不足层放 CPU）与参照一致" {
    if (!backend.cuda_built) return;
    if (backend.cudaDeviceCount() == 0) return;
    const io = std.testing.io;
    const a = std.testing.allocator;
    const path = "testdata/qwen4/ht-q4-tiny-00001-of-00002.gguf";
    const gold = try std.Io.Dir.cwd().readFileAlloc(io, "testdata/qwen4/logits.f32", a, .limited(10241));
    defer a.free(gold);
    const tokens = [_]u32{ 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    // 2 层模型：stage0 放 GPU 第 0 层，第 1 层强制 host（CPU）。
    var e: Engine = undefined;
    try e.loadWithStageDevices(a, path, io, 1, .cuda, .f16, false, null, &.{ 0, 0 }, 1);
    defer e.deinit();
    e.sampler = Sampler.init(.{});
    try std.testing.expect(e.isStaged() and e.stage_dev.len == 2);
    try std.testing.expect(e.stage_dev[0] == 0 and e.stage_dev[1] < 0);
    try std.testing.expect(e.layers[0].experts.a.device != null);
    try std.testing.expect(e.layers[1].experts.a.device == null);
    const out = try a.alloc(f32, e.head.rows);
    defer a.free(out);
    e.staged_logits_out = out;
    for ([_]usize{ 5, 10 }) |len| {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        @memset(out, 0);
        _ = try e.generateRows(arena.allocator(), tokens[0..len], &.{}, 0, 0, null, null, null);
        var err: f64 = 0;
        var power: f64 = 0;
        for (out, 0..) |v, j| {
            const off = ((len - 1) * 256 + j) * 4;
            const ref: f32 = @bitCast(std.mem.readInt(u32, gold[off..][0..4], .little));
            err += @as(f64, v - ref) * (v - ref);
            power += @as(f64, ref) * ref;
        }
        try std.testing.expect(err / power < 1e-5);
    }
}
