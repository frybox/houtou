//! 行投影与状态算子的设备图。首次遍历测量临时存储，第二次遍历只录制节点。
const std = @import("std");
const b = @import("../../backend.zig");
const P = ?*anyopaque;
const F = [*]f32;
const C = ?[*]const f32;
pub const Vec = []f32;
pub const Slot = struct { exec: P = null, loop: bool = false };
extern fn wk_graph_begin_loop(P, *P, *u64) c_int;
extern fn wk_graph_verify_end(u64, F, F, c_int, F, F, c_int, P) c_int;
extern fn wk_gpu_cc() c_int;

fn kernelComputeCapability() c_int {
    if (@import("build_options").cuda_turing) return @min(705, wk_gpu_cc());
    return wk_gpu_cc();
}
extern fn wk_gpu_sm_count() c_int;

pub fn preferredLongBatch() usize {
    // 4090 D 的 114 个 SM 在 896 行批宽下能更快完成四流投影。
    return if (kernelComputeCapability() == 809 and wk_gpu_sm_count() == 114) 896 else 1024;
}
extern fn wk_dense_create(*P, P, F, usize) c_int;
extern fn wk_dense_destroy(P) void;
extern fn cublasSetWorkspace_v2(P, P, usize) c_int;
extern fn wk_dense_expand([*]const u8, F, usize, usize, c_int, P) c_int;
extern fn wk_dense_prepare_bf16(C, F, usize, P) c_int;
extern fn wk_hc_inject_norm(C, C, C, C, F, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_hc_inject_norm_bf16(C, C, F, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_projected_sigmoid_mean_bf16(F, F, F, F, c_int, c_int, c_int, F, P) c_int;
extern fn wk_pack_gate_weights(F, F, c_int, c_int, P) c_int;
extern fn wk_norm_to_bf16(F, C, F, F, c_int, c_int, c_int, f32, P) c_int;
extern fn wk_project_q8_gate_mean([*]const u8, F, F, F, c_int, c_int, P) c_int;
extern fn wk_project_q8_gate_mean_cols([*]const u8, F, F, F, c_int, c_int, c_int, P) c_int;
extern fn wk_project_q8_gate_mean_q8([*]const u8, [*]const u8, F, F, c_int, c_int, c_int, P) c_int;
extern fn wk_launch_scaled_silu_q8(F, [*]u8, F, c_int, c_int, c_int, f32, c_int, P) c_int;
extern fn wk_project_f32_router_gate(F, F, F, F, F, c_int, c_int, c_int, P) c_int;
extern fn wk_q8_pack([*]const u8, [*]u8, c_int, c_int, P) c_int;
extern fn wk_q8_pack_inplace([*]u8, c_int, c_int, P) c_int;
extern fn wk_graph_q8_packed([*]const u8, F, F, c_int, c_int, [*]u8, c_int, P) c_int;
extern fn wk_graph_q8_packed_group([*]const Q8Projection, c_int, c_int, F, c_int, P) c_int;
extern fn wk_graph_q8_packed_pretok([*]const u8, [*]const u8, F, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_q6k_soa_pack_inplace([*]u8, c_int, c_int, P) c_int;
extern fn wk_launch_q6k_soa_f32([*]const u8, [*]const f32, F, c_int, c_int, [*]u8, P) c_int;
extern fn wk_launch_q6k_soa_f32_tokens([*]const u8, [*]const f32, F, c_int, c_int, [*]u8, c_int, P) c_int;
extern fn wk_graph_q6k_soa_group([*]const [*]const u8, [*]const F, [*]const c_int, c_int, c_int, C, [*]u8, P) c_int;
extern fn wk_project_q8_gate_mean_packed([*]const u8, [*]const u8, F, F, c_int, c_int, P) c_int;
extern fn wk_stream_norm_q8(F, C, F, [*]u8, c_int, c_int, f32, c_int, P) c_int;
extern fn wk_swiglu_q8(F, F, [*]u8, c_int, c_int, c_int, P) c_int;
extern fn wk_norm_mul_sigmoid_q8(F, F, C, c_int, c_int, [*]u8, f32, P) c_int;
extern fn ht_split_rows(F, F, F, c_int, c_int, c_int, P) c_int;
extern fn ht_split_interleaved(F, F, F, c_int, c_int, c_int, P) c_int;
extern fn wk_stream_norm_q8_inject(F, C, C, C, F, [*]u8, c_int, c_int, f32, f32, f32, c_int, P) c_int;
extern fn ht_dilated_conv_verify(F, F, F, ?F, C, c_int, c_int, c_int, c_int, F, c_int, c_int, P) c_int;
extern fn wk_projected_sigmoid_mean(F, F, F, F, c_int, c_int, c_int, F, C, ?F, P) c_int;
extern fn wk_dense_split_project(P, [*]const u8, F, F, F, c_int, c_int, c_int, P) c_int;
extern fn wk_dense_project_f32(P, [*]const u8, F, F, c_int, c_int, c_int) c_int;
extern fn wk_dense_project(P, [*]const u8, ?F, F, c_int, c_int, c_int, c_int, c_int, c_int, F, ?F, P) c_int;
extern fn cudaStreamCreateWithFlags(*P, c_uint) c_int;
extern fn cudaStreamDestroy(P) c_int;
extern fn cudaStreamSynchronize(P) c_int;
extern fn cudaEventCreateWithFlags(*P, c_uint) c_int;
extern fn cudaEventDestroy(P) c_int;
extern fn cudaEventRecord(P, P) c_int;
extern fn cudaEventSynchronize(P) c_int;
extern fn cudaStreamWaitEvent(P, P, c_uint) c_int;
extern fn cudaStreamBeginCapture(P, c_int) c_int;
extern fn cudaStreamEndCapture(P, *P) c_int;
extern fn cudaGraphDestroy(P) c_int;
extern fn cudaGraphInstantiateWithFlags(*P, P, u64) c_int;
extern fn cudaGraphExecDestroy(P) c_int;
extern fn cudaGraphLaunch(P, P) c_int;
const vram = @import("vram.zig");
extern fn cudaFree(P) c_int;
extern fn cudaMemcpyAsync(P, ?*const anyopaque, usize, c_int, P) c_int;
extern fn cudaMemsetAsync(P, c_int, usize, P) c_int;
extern fn cudaGetErrorString(c_int) [*:0]const u8;
const Q8Projection = extern struct { weights: [*]const u8, input: F, output: F, rows: c_int };
extern fn wk_graph_q8_group([*]const Q8Projection, c_int, c_int, F, c_int, P) c_int;
extern fn wk_graph_matvec_q6k_group([*]const [*]const u8, [*]const F, [*]const c_int, c_int, c_int, C, [*]u8, P) c_int;
extern fn wk_graph_matvec([*]const u8, F, F, c_int, c_int, c_int, F, P) c_int;
extern fn wk_graph_matvec_rows([*]const u8, F, F, c_int, c_int, c_int, F, c_int, P) c_int;
extern fn cudaMemcpy2DAsync(P, usize, ?*const anyopaque, usize, usize, usize, c_int, P) c_int;
extern fn wk_expert_tile_ints(c_int, c_int, c_int) c_int;
extern fn wk_grouped_bf16([*]const u8, usize, F, F, c_int, c_int, F, c_int, c_int, c_int, F, P) c_int;
extern fn wk_launch_quantize_q8_K(F, F, c_int, P) c_int;
extern fn wk_launch_quantize_q8_0(F, F, c_int, P) c_int;
extern fn wk_launch_mul_mat_vec_tile(*const anyopaque, *const anyopaque, [*]f32, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_grouped_swiglu([*]const u8, [*]const u8, [*]const u8, usize, usize, F, F, c_int, c_int, c_int, F, c_int, c_int, c_int, c_int, c_int, F, F, F, F, P) c_int;
extern fn wk_grouped_experts([*]const u8, usize, F, F, c_int, c_int, F, c_int, c_int, c_int, c_int, F, F, P) c_int;
extern fn wk_selected_swiglu([*]const u8, [*]const u8, usize, F, F, F, c_int, c_int, c_int, F, c_int, c_int, P) c_int;
extern fn wk_graph_indexed([*]const u8, usize, F, F, F, c_int, c_int, c_int, F, c_int, c_int, P) c_int;
extern fn wk_graph_gather_prompt(c_int, [*]const u8, F, c_int, c_int, F, F, F, c_int, F, P) c_int;
extern fn wk_graph_gather(c_int, [*]const u8, F, c_int, c_int, F, F, P) c_int;
extern fn wk_launch_rmsnorm_sigmoid128(F, F, C, c_int, f32, P) c_int;
extern fn wk_launch_rmsnorm(F, F, C, c_int, c_int, f32, P) c_int;
extern fn wk_launch_add_resid(F, F, c_int, P) c_int;
extern fn wk_graph_mix(C, ?[*]const F, C, F, F, c_int, c_int, c_int, c_int, P) c_int;
const ConvCacheRow = extern struct { input: F, history: F, weights: C, dynamic: C, cache: F };
const ClipRow = extern struct { input: F, weights: C, width: c_int, threshold: f32 };
extern fn wk_graph_prepare_attention([*]const ClipRow, [*]const ConvCacheRow, F, c_int, c_int, c_int, f32, c_int, f32, c_int, ?F, ?F, usize, P) c_int;
extern fn wk_graph_select_row(F, F, F, c_int, P) c_int;
extern fn wk_graph_verify_rows(F, F, c_int, c_int, F, F, F, P) c_int;
extern fn wk_graph_conv(F, F, C, C, c_int, c_int, c_int, c_int, ?F, usize, P) c_int;
extern fn wk_graph_clip(F, C, c_int, c_int, f32, f32, c_int, F, c_int, P) c_int;
extern fn wk_graph_rms_pair(F, F, F, c_int, f32, c_int, P) c_int;
extern fn wk_graph_dual_project_update([*]const u8, [*]const u8, F, F, F, F, c_int, c_int, P) c_int;
extern fn wk_graph_update(F, F, F, F, c_int, P) c_int;
extern fn wk_graph_route(F, C, c_int, c_int, F, F, C, C, F, f32, c_int, P) c_int;
extern fn wk_graph_situ(F, F, c_int, c_int, F, f32, f32, P) c_int;
extern fn wk_graph_conv4_add(F, C, F, F, C, C, c_int, c_int, c_int, ?F, usize, P) c_int;
extern fn wk_graph_weighted(F, F, C, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_graph_softcap(F, c_int, f32, P) c_int;
extern fn wk_graph_store(F, F, F, c_int, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_graph_relative(F, F, F, F, F, F, C, F, F, F, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_launch_argmax_buffered(F, c_int, F, F, c_int, P) c_int;
extern fn wk_launch_argmax_batch(F, c_int, c_int, F, P) c_int;
extern fn wk_launch_sample_init(*P, *P) c_int;
extern fn wk_launch_sample(F, c_int, F, P, P) c_int;
extern fn wk_launch_sample_plain(F, c_int, F, P, P) c_int;
extern fn wk_launch_swiglu(F, F, c_int, P) c_int;
extern fn wk_launch_swiglu_split(F, F, c_int, c_int, c_int, P) c_int;
extern fn wk_graph_rope(F, C, c_int, c_int, c_int, F, c_int, f32, f32, P) c_int;
extern fn wk_graph_block_attn(F, F, F, F, F, F, F, F, c_int, c_int, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_graph_gated_state(F, F, C, c_int, P) c_int;
extern fn wk_graph_scatter(F, F, F, c_int, c_int, P) c_int;
pub fn ci(x: usize) c_int {
    return @intCast(x);
}
fn check(rc: c_int) !void {
    if (rc != 0) {
        std.log.err("CUDA graph: {s}", .{cudaGetErrorString(rc)});
        return error.CudaGraphFailed;
    }
}
extern fn ht_pool_keys(F, F, C, c_int, c_int, c_int, c_int, f32, f32, F, c_int, P) c_int;
extern fn wk_launch_dequantize_row(c_int, F, F, c_int, P) c_int;
extern fn wk_launch_init_tables(P) c_int;
extern fn wk_launch_deinit_tables() void;
extern fn ht_pool_workspace(c_int, c_int, c_int) usize;
extern fn ht_select_pools(F, F, F, F, c_int, c_int, c_int, c_int, c_int, F, c_int, ?F, P, P) c_int;
extern fn ht_indexed_causal(F, F, F, F, F, ?F, F, c_int, c_int, c_int, c_int, c_int, c_int, c_int, ?F, c_int, P) c_int;
extern fn ht_stream_norm(F, F, C, c_int, c_int, c_int, f32, P) c_int;
extern fn ht_broadcast_rows(F, F, ?F, c_int, c_int, c_int, P) c_int;
extern fn ht_sigmoid_mean(F, F, F, c_int, c_int, c_int, P) c_int;
extern fn ht_weighted_gated_add_four(F, F, F, F, F, F, c_int, c_int, P) c_int;
extern fn ht_weighted_gated_add_top(F, F, F, c_int, F, F, F, c_int, c_int, c_int, P) c_int;
extern fn ht_gated_add(F, F, F, c_int, c_int, c_int, f32, f32, P) c_int;
extern fn ht_topk_softmax(F, F, F, c_int, c_int, c_int, f32, P) c_int;
extern fn wk_launch_masked_rows(F, F, F, c_int, c_int, P) c_int;
extern fn wk_launch_gather_routed_rows(F, F, F, c_int, c_int, c_int, P) c_int;
extern fn wk_launch_scatter_routed_rows(F, F, F, c_int, c_int, P) c_int;
extern fn ht_signed_dot_gate(F, F, F, F, c_int, c_int, c_int, P) c_int;
extern fn ht_dilated_conv(F, F, F, C, c_int, c_int, c_int, c_int, F, c_int, P) c_int;
extern fn ht_delta_rows(F, F, F, F, F, F, F, ?F, ?F, c_int, c_int, c_int, c_int, c_int, c_int, c_int, P) c_int;
extern fn ht_rope_prefix(F, c_int, c_int, c_int, c_int, F, f32, P) c_int;
extern fn wk_launch_scale_vec(F, f32, c_int, P) c_int;
extern fn wk_launch_scaled_silu_split(F, F, ?F, c_int, c_int, f32, c_int, P) c_int;
extern fn wk_launch_silu(F, c_int, P) c_int;
extern fn wk_launch_l2norm_strided(F, c_int, c_int, c_int, f32, c_int, c_int, P) c_int;
extern fn wk_launch_l2norm(F, c_int, c_int, f32, P) c_int;
extern fn wk_launch_mul_sigmoid(F, F, c_int, P) c_int;
extern fn wk_launch_gdn_gamma_rows(F, F, C, C, F, c_int, c_int, c_int, c_int, c_int, P) c_int;
extern fn wk_launch_attn_chunk_dyn(F, F, F, F, F, F, c_int, c_int, c_int, c_int, c_int, f32, c_int, P) c_int;
const DenseKey = struct { gate_layout: bool = false, address: usize, rows: usize, cols: usize, kind: @FieldType(b.Matrix, "kind") };
const DenseCache = struct {
    enabled: bool = false,
    requested: usize = 0,
    storage: ?Vec = null,
    expanded_workspace: bool = false,
    used: usize = 0,
    entries: std.AutoHashMapUnmanaged(DenseKey, F) = .empty,
};
pub const Graph = struct {
    a: std.mem.Allocator,
    stream: P = null,
    copy_stream: P = null,
    copy_event: P = null,
    route_event: P = null,
    allocs: std.ArrayList([]u8) = .empty,
    vram_budget: ?*vram.Budget = null,
    graphs: std.ArrayList(P) = .empty,
    recording: bool = false,
    base: F = undefined,
    scratch: ?Vec = null,
    cursor: usize = 0,
    peak: usize = 0,
    handle: u64 = 0,
    ctl: Vec = undefined,
    history_trace: ?struct { history: Vec, rows: Vec } = null,
    sample_work: P = null,
    dense: P = null,
    dense_workspace: Vec = &.{},
    dense_cache: DenseCache = .{},
    /// 原始 q8_0 权重设备指针 -> 重排后的紧凑权重缓冲（f32 元素指针）。
    q8_packed: std.AutoHashMapUnmanaged(usize, usize) = .empty,
    q8_pack_disabled: bool = false,
    q8_pack_pending: bool = false,
    /// 已原地重排成行内 SoA 的 Q6_K 稠密权重设备指针集合。
    q6_soa: std.AutoHashMapUnmanaged(usize, void) = .empty,
    /// 并行分支流与事件；仅在捕获图的期间使用。
    par_stream: P = null,
    fork_event: P = null,
    join_event: P = null,
    active_stream: ?P = null,
    /// 并行分支期间禁止临时区游标回退，避免两个流复用同一段 scratch。
    keep_temps: bool = false,
    batch_tokens: usize = std.math.maxInt(usize),
    short_attention_splits: usize = 0,
    /// 直发路径固定形状的临时区计划，避免每个 token 重走一遍测量 build。
    direct_plan_valid: bool = false,
    direct_plan_tokens: usize = 0,
    direct_plan_peak: usize = 0,
    /// 分组预填充的末块可能比计划形状窄，允许复用更宽形状的临时区计划。
    direct_plan_allow_smaller: bool = false,
    /// 两行验证批与单行解码交替执行，第二种形状单独保存临时区计划。
    direct_plan2_valid: bool = false,
    direct_plan2_tokens: usize = 0,
    direct_plan2_peak: usize = 0,
    direct_plan2_allow_smaller: bool = false,
    /// 多行验证（3..8 token）与接受后补算（accepted_draft）的直发计划缓存。
    direct_v_valid: [9]bool = @splat(false),
    direct_v_peak: [9]usize = @splat(0),
    direct_adraft_valid: [9]bool = @splat(false),
    direct_adraft_peak: [9]usize = @splat(0),
    pub fn init(a: std.mem.Allocator) !Graph {
        return initWithBudget(a, null);
    }
    pub fn initWithBudget(a: std.mem.Allocator, budget: ?*vram.Budget) !Graph {
        var g = Graph{ .a = a, .vram_budget = budget };
        errdefer g.deinit();
        try check(cudaStreamCreateWithFlags(&g.stream, 1));
        try check(cudaStreamCreateWithFlags(&g.copy_stream, 1));
        try check(cudaStreamCreateWithFlags(&g.par_stream, 1));
        try check(cudaEventCreateWithFlags(&g.copy_event, 2));
        try check(cudaEventCreateWithFlags(&g.route_event, 2));
        try check(cudaEventCreateWithFlags(&g.fork_event, 2));
        try check(cudaEventCreateWithFlags(&g.join_event, 2));
        g.ctl = try g.alloc(@sizeOf(b.GraphCtl) / 4);
        var ctl: P = @ptrCast(g.ctl.ptr);
        try check(wk_launch_sample_init(&ctl, &g.sample_work));
        return g;
    }
    pub fn deinit(g: *Graph) void {
        if (g.stream != null) _ = cudaStreamSynchronize(g.stream);
        if (g.copy_stream != null) {
            _ = cudaStreamSynchronize(g.copy_stream);
            _ = cudaStreamDestroy(g.copy_stream);
        }
        if (g.par_stream != null) {
            _ = cudaStreamSynchronize(g.par_stream);
            _ = cudaStreamDestroy(g.par_stream);
        }
        if (g.copy_event != null) _ = cudaEventDestroy(g.copy_event);
        if (g.route_event != null) _ = cudaEventDestroy(g.route_event);
        if (g.fork_event != null) _ = cudaEventDestroy(g.fork_event);
        if (g.join_event != null) _ = cudaEventDestroy(g.join_event);
        for (g.graphs.items) |v| _ = cudaGraphExecDestroy(v);
        g.endReadOnlyProjections();
        if (g.dense != null) wk_dense_destroy(g.dense);
        for (g.allocs.items) |memory| vram.free(g.vram_budget, memory);
        if (g.sample_work != null) _ = cudaFree(g.sample_work);
        if (g.stream != null) _ = cudaStreamDestroy(g.stream);
        g.allocs.deinit(g.a);
        g.q8_packed.deinit(g.a);
        g.q6_soa.deinit(g.a);
        g.graphs.deinit(g.a);
    }
    pub fn alloc(g: *Graph, n: usize) !Vec {
        const p = vram.alloc(g.vram_budget, n * 4) catch |err| retry: {
            if (g.dense_cache.storage == null or (err != error.CudaOutOfMemory and err != error.VramLimitExceeded)) return err;
            g.endReadOnlyProjections();
            break :retry try vram.alloc(g.vram_budget, n * 4);
        };
        errdefer vram.free(g.vram_budget, p);
        try g.allocs.append(g.a, p);
        return @as(F, @ptrCast(@alignCast(p.ptr)))[0..n];
    }
    /// 释放 g.alloc 返回的一块长期缓冲；用于预填充结束后回收只按批宽需要的输入区。
    pub fn free(g: *Graph, v: []const f32) void {
        const base = @intFromPtr(v.ptr);
        for (g.allocs.items, 0..) |memory, i| {
            if (@intFromPtr(memory.ptr) == base) {
                vram.free(g.vram_budget, memory);
                _ = g.allocs.swapRemove(i);
                return;
            }
        }
    }
    pub fn upload(g: *Graph, bytes: []const u8) !Vec {
        const v = try g.alloc((bytes.len + 3) / 4);
        // 图使用非阻塞流；沿同一条流上传并等待，调用方随后即可复用主机缓冲。
        try g.put(v, bytes);
        return v;
    }
    /// 查询/准备稠密 q8_0 权重的紧凑重排副本。首次在 prepare 阶段触发重排，
    /// 录制阶段只查表；内存不足或形状不满足时返回 null 并回退原始布局。
    pub fn canPackQ8(g: *Graph, m: b.Matrix) bool {
        return g.q8PackedFor(m) != null;
    }
    /// 仅查询已存在的紧凑权重，不在规划/录制阶段触发新分配。
    pub fn q8PackedPeek(g: *Graph, m: b.Matrix) ?F {
        if (g.q8_pack_disabled or m.kind != .q8_0 or m.planes != 1 or
            m.cols < 256 or m.cols % 256 != 0 or m.rows == 0) return null;
        const raw = m.device orelse return null;
        if (g.q8_packed.get(@intFromPtr(raw))) |p| return @as(F, @ptrFromInt(p));
        return null;
    }
    pub fn q8PackedFor(g: *Graph, m: b.Matrix) ?F {
        if (g.q8_pack_disabled or m.kind != .q8_0 or m.planes != 1 or
            m.cols < 256 or m.cols % 256 != 0 or m.rows == 0) return null;
        const raw = m.device orelse return null;
        const key = @intFromPtr(raw);
        if (g.q8_packed.get(key)) |p| return @as(F, @ptrFromInt(p));
        if (g.recording) return null;
        const blocks = m.cols / 32;
        const rowbytes = m.cols + 2 * blocks;
        const bytes = m.rows * rowbytes;
        const buf = g.alloc((bytes + 3) / 4) catch {
            g.q8_pack_disabled = true;
            return null;
        };
        if (wk_q8_pack(raw, @ptrCast(buf.ptr), ci(m.cols), ci(m.rows), g.stream) != 0) {
            g.q8_pack_disabled = true;
            return null;
        }
        g.q8_packed.put(g.a, key, @intFromPtr(buf.ptr)) catch {
            g.q8_pack_disabled = true;
            return null;
        };
        g.q8_pack_pending = true;
        return buf.ptr;
    }
    /// 预填充完成后把稠密 q8_0 权重原地重排成紧凑布局。
    /// 原始与紧凑布局每行字节数相同，原地重排不再额外占用一份显存；代价是
    /// 重排后原始布局失效，需要原始布局的预填充路径必须在此之前完成（或者
    /// 在下一次 generate 开始前用 restoreRawQ8 从主机映射恢复）。
    pub fn packQ8InPlace(g: *Graph, m: b.Matrix) !void {
        if (g.q8_pack_disabled or m.kind != .q8_0 or m.planes != 1 or
            m.cols < 256 or m.cols % 256 != 0 or m.rows == 0) return;
        const raw = m.device orelse return;
        const key = @intFromPtr(raw);
        if (g.q8_packed.contains(key)) return;
        try check(wk_q8_pack_inplace(raw, ci(m.cols), ci(m.rows), g.stream));
        try g.q8_packed.put(g.a, key, key);
    }
    /// 把上一轮 generate 原地重排过的稠密 q8_0 权重恢复为 GGUF 原始布局。
    pub fn restoreRawQ8(g: *Graph, m: b.Matrix) !void {
        if (m.kind != .q8_0 or m.planes != 1 or m.cols < 256 or m.cols % 256 != 0 or m.rows == 0) return;
        const raw = m.device orelse return;
        try check(cudaMemcpyAsync(@ptrCast(raw), @ptrCast(m.bytes.ptr), m.bytes.len, 1, g.stream));
    }
    /// Q6_K 稠密权重（cols=2048）原地重排成行内 SoA，供对齐 32-bit 解码。
    pub fn packQ6KSoA(g: *Graph, m: b.Matrix) !void {
        if (m.kind != .q6_k or m.planes != 1 or m.cols != 2048 or m.rows == 0) return;
        const raw = m.device orelse return;
        const key = @intFromPtr(raw);
        if (g.q6_soa.contains(key)) return;
        try check(wk_q6k_soa_pack_inplace(@ptrCast(raw), ci(m.cols), ci(m.rows), g.stream));
        try g.q6_soa.put(g.a, key, {});
    }
    pub fn restoreRawQ6K(g: *Graph, m: b.Matrix) !void {
        if (m.kind != .q6_k or m.planes != 1 or m.cols != 2048 or m.rows == 0) return;
        const raw = m.device orelse return;
        try check(cudaMemcpyAsync(@ptrCast(raw), @ptrCast(m.bytes.ptr), m.bytes.len, 1, g.stream));
    }
    fn flushQ8Packs(g: *Graph) !void {
        if (!g.q8_pack_pending) return;
        try check(cudaStreamSynchronize(g.stream));
        g.q8_pack_pending = false;
    }
    fn cur(g: *Graph) P {
        return g.active_stream orelse g.stream;
    }
    /// 在捕获图中开一个并行分支：主流行记 fork 事件，分支流等待后切到 par_stream。
    pub fn parallelFork(g: *Graph) !void {
        g.active_stream = g.par_stream;
        if (!g.recording) return;
        try check(cudaEventRecord(g.fork_event, g.stream));
        try check(cudaStreamWaitEvent(g.par_stream, g.fork_event, 0));
    }
    pub fn parallelToMain(g: *Graph) void {
        g.active_stream = null;
    }
    /// 主流行在分支流之后等待 join 事件，两个分支重新汇合。
    pub fn parallelJoin(g: *Graph) !void {
        g.active_stream = null;
        if (!g.recording) return;
        try check(cudaEventRecord(g.join_event, g.par_stream));
        try check(cudaStreamWaitEvent(g.stream, g.join_event, 0));
    }
    pub fn concatWeights(g: *Graph, parts: []const []const f32) !Vec {
        var size: usize = 0;
        for (parts) |part| size += part.len;
        const dst = try g.alloc(size);
        var offset: usize = 0;
        for (parts) |part| {
            try check(cudaMemcpyAsync(@ptrCast(dst[offset..].ptr), @ptrCast(part.ptr), part.len * 4, 3, g.stream));
            offset += part.len;
        }
        return dst;
    }
    pub fn put(g: *Graph, dst: Vec, bytes: []const u8) !void {
        try g.putAsync(dst, bytes);
        try g.sync();
    }
    /// 同一 CUDA stream 上的后续节点会自然等待这次 H2D，控制块无需主机同步。
    pub fn putAsync(g: *Graph, dst: Vec, bytes: []const u8) !void {
        try check(cudaMemcpyAsync(@ptrCast(dst.ptr), bytes.ptr, bytes.len, 1, g.stream));
    }
    /// 专家权重按字节上传，与后续专家计算在同一条流上保持顺序。
    pub fn putBytesAsync(g: *Graph, dst: [*]u8, bytes: []const u8) !void {
        try check(cudaMemcpyAsync(dst, bytes.ptr, bytes.len, 1, g.stream));
    }
    /// 在独立拷贝流上排入 H2D，供换槽/预取与计算流重叠。
    pub fn copyPutBytesAsync(g: *Graph, dst: [*]u8, bytes: []const u8) !void {
        try check(cudaMemcpyAsync(dst, bytes.ptr, bytes.len, 1, g.copy_stream));
    }
    pub fn recordCopy(g: *Graph) !void {
        try check(cudaEventRecord(g.copy_event, g.copy_stream));
    }
    pub fn waitCopy(g: *Graph) !void {
        try check(cudaStreamWaitEvent(g.stream, g.copy_event, 0));
    }
    /// 等待拷贝流上已排入的专家换槽传输完成（解码 token 开始前调用一次）。
    pub fn syncCopyStream(g: *Graph) !void {
        try check(cudaStreamSynchronize(g.copy_stream));
    }
    pub fn copyStream(g: *Graph) P {
        return g.copy_stream;
    }
    /// 只等待已排入的 D2H 路由/激活读回，不等待之后排入的共享专家计算图。
    pub fn recordRoute(g: *Graph) !void {
        try check(cudaEventRecord(g.route_event, g.stream));
    }
    pub fn waitRoute(g: *Graph) !void {
        try check(cudaEventSynchronize(g.route_event));
    }
    /// 更新常驻控制块中的 token id，后续同一 stream 的 gather 会读取新值。
    pub fn setToken(g: *Graph, row: usize, token: u32) !void {
        const offset = @offsetOf(b.GraphCtl, "tok") + row * @sizeOf(u32);
        const dst = @as([*]u8, @ptrCast(g.ctl.ptr)) + offset;
        try check(cudaMemcpyAsync(dst, @ptrCast(&token), @sizeOf(u32), 1, g.stream));
    }
    pub fn unpackIq4Nl(g: *Graph, dst: Vec, src: Vec) !void {
        const kind = @import("../../gguf.zig").TensorType.iq4_nl;
        std.debug.assert(dst.len % 32 == 0 and src.len * 4 >= dst.len / 32 * 18);
        try g.dequantizeRows(kind, dst, src);
    }
    /// 把连续排布的量化块反量化成 dst；src 只按块字节读取，长度以 dst 元素数为准。
    pub fn dequantizeRows(g: *Graph, kind: @import("../../gguf.zig").TensorType, dst: Vec, src: Vec) !void {
        try check(wk_launch_init_tables(g.stream));
        try check(wk_launch_dequantize_row(@intCast(@backingInt(kind)), src.ptr, dst.ptr, ci(dst.len), g.stream));
    }
    /// 与 `get` 相同，但只排入同一条流，由调用方随后的同步等待。
    pub fn getAsync(g: *Graph, dst: []u8, src: Vec) !void {
        try check(cudaMemcpyAsync(dst.ptr, @ptrCast(src.ptr), dst.len, 2, g.stream));
    }
    pub fn get(g: *Graph, dst: []u8, src: Vec) !void {
        try g.getAsync(dst, src);
        try g.sync();
    }
    pub fn sync(g: *Graph) !void {
        try check(cudaStreamSynchronize(g.stream));
    }
    fn weight(w: ?[]const f32) C {
        return if (w) |v| v.ptr else null;
    }
    fn prepare(g: *Graph, ctx: anytype, comptime build: anytype) !void {
        g.recording = false;
        g.cursor = 0;
        g.peak = 0;
        g.base = @ptrFromInt(4096);
        try build(ctx, g);
        // 同一会话的图只在同一条流上顺序执行。永久状态单独分配，临时区
        // 可从头复用；扩容时旧地址由 allocs 保留，已有图仍能重放。
        if (g.scratch == null or g.scratch.?.len < g.peak) {
            g.scratch = try g.alloc(@max(1, g.peak));
        }
        g.base = g.scratch.?.ptr;
        g.cursor = 0;
    }
    /// 调用方保证直到 endReadOnlyProjections 前矩阵权重与地址均保持有效。
    pub fn beginReadOnlyProjections(g: *Graph) void {
        g.dense_cache.enabled = true;
    }
    fn restoreDenseWorkspace(g: *Graph) void {
        if (!g.dense_cache.expanded_workspace) return;
        if (cublasSetWorkspace_v2(g.dense, g.dense_workspace.ptr, g.dense_workspace.len * 4) != 0) {
            wk_dense_destroy(g.dense);
            g.dense = null;
        }
        g.dense_cache.expanded_workspace = false;
    }
    pub fn endReadOnlyProjections(g: *Graph) void {
        g.restoreDenseWorkspace();
        if (g.dense_cache.storage) |v| vram.free(g.vram_budget, std.mem.sliceAsBytes(v));
        g.dense_cache.entries.deinit(g.a);
        g.dense_cache = .{};
    }
    fn reserveDenseCache(g: *Graph) !void {
        const cache = &g.dense_cache;
        if (!cache.enabled or cache.storage != null or cache.requested == 0) return;
        // 先分配必需的临时区，再从剩余显存中取最多一半；后续扩容优先于权重缓存。
        const budget = vram.available(g.vram_budget) / 2;
        const bytes = @min(cache.requested, budget) & ~@as(usize, 3);
        // 896 行的稠密投影可用更大的 cuBLAS 工作区。只用缓存预算的余量，权重优先。
        const workspace_bytes = 32 * 1024 * 1024;
        const expand = g.dense != null and g.batch_tokens == 896 and preferredLongBatch() == 896 and budget - bytes >= workspace_bytes;
        if (bytes < 256) {
            cache.enabled = false;
            return;
        }
        var extra: usize = if (expand) workspace_bytes else 0;
        const storage = vram.alloc(g.vram_budget, bytes + extra) catch |err| retry: {
            if (err != error.CudaOutOfMemory and err != error.VramLimitExceeded) return err;
            if (extra != 0) {
                extra = 0;
                if (vram.alloc(g.vram_budget, bytes)) |result| break :retry result else |second| {
                    if (second != error.CudaOutOfMemory and second != error.VramLimitExceeded) return second;
                }
            }
            cache.enabled = false;
            return;
        };
        cache.storage = @as(F, @ptrCast(@alignCast(storage.ptr)))[0 .. storage.len / 4];
        if (extra != 0 and cublasSetWorkspace_v2(g.dense, @ptrCast(storage.ptr), extra) == 0) {
            cache.expanded_workspace = true;
            cache.used = extra / 4;
        }
    }
    // 窄投影的 BF16 权重补到八行后，cuBLAS 可使用对齐的张量核路径。
    fn denseStorageRows(rows: usize) usize {
        return if (rows >= 256 and rows <= 512) std.mem.alignForward(usize, rows, 8) else rows;
    }
    fn cachedProjection(g: *Graph, m: b.Matrix, rows: usize, pack_source: ?F) !?F {
        const cache = &g.dense_cache;
        const capacity = denseStorageRows(rows) * m.cols;
        const slots = std.mem.alignForward(usize, capacity / 2, 32);
        if (!g.recording) {
            cache.requested += slots * 4;
            return null;
        }
        const storage = cache.storage orelse return null;
        const key = DenseKey{ .gate_layout = pack_source != null, .address = @intFromPtr(m.device.?), .rows = rows, .cols = m.cols, .kind = m.kind };
        if (cache.entries.get(key)) |ptr| return ptr;
        if (slots > storage.len - cache.used) return null;
        const dst = storage[cache.used..].ptr;
        try check(wk_dense_expand(m.device.?, pack_source orelse dst, rows * m.cols, capacity, @intCast(@backingInt(m.kind)), g.stream));
        if (pack_source) |src| try check(wk_pack_gate_weights(src, dst, ci(rows / 4), ci(m.cols), g.stream));
        try cache.entries.put(g.a, key, dst);
        cache.used += slots;
        return dst;
    }
    pub fn initDense(g: *Graph) !void {
        if (g.dense != null) return;
        const workspace = try g.alloc(1024 * 1024);
        g.dense_workspace = workspace;
        const rc = wk_dense_create(&g.dense, g.stream, workspace.ptr, workspace.len * 4);
        if (rc != 0) {
            std.log.err("cuBLAS 初始化失败，状态码 {d}", .{rc});
            return error.CublasInitFailed;
        }
    }
    pub fn runDirect(g: *Graph, tokens: usize, ctx: anytype, comptime build: anytype) !void {
        g.batch_tokens = tokens;
        defer g.batch_tokens = std.math.maxInt(usize);
        g.dense_cache.requested = 0;
        try g.prepare(ctx, build);
        try g.reserveDenseCache();
        g.recording = true;
        defer g.recording = false;
        try build(ctx, g);
    }
    /// 与 `runDirect` 相同，但对同一 `tokens` 复用上次测得的临时区峰值，
    /// 跳过每次的 `prepare` 测量 build。仅用于固定形状的解码路径。
    pub fn runDirectCached(g: *Graph, tokens: usize, ctx: anytype, comptime build: anytype) !void {
        g.batch_tokens = tokens;
        defer g.batch_tokens = std.math.maxInt(usize);
        g.dense_cache.requested = 0;
        const can_cache = !g.dense_cache.enabled and g.dense_cache.storage == null;
        const second = tokens == 2;
        const valid = if (second) g.direct_plan2_valid else g.direct_plan_valid;
        const plan_tokens = if (second) g.direct_plan2_tokens else g.direct_plan_tokens;
        const plan_peak = if (second) g.direct_plan2_peak else g.direct_plan_peak;
        const allow_smaller = if (second) g.direct_plan2_allow_smaller else g.direct_plan_allow_smaller;
        const shape_ok = plan_tokens == tokens or (allow_smaller and tokens <= plan_tokens);
        if (can_cache and valid and shape_ok and
            g.scratch != null and g.scratch.?.len >= plan_peak)
        {
            g.base = g.scratch.?.ptr;
            g.cursor = 0;
            g.peak = 0;
            g.recording = true;
            defer {
                std.debug.assert(g.peak <= g.scratch.?.len);
                g.recording = false;
            }
            try build(ctx, g);
            return;
        }
        try g.prepare(ctx, build);
        try g.reserveDenseCache();
        if (can_cache) {
            if (second) {
                g.direct_plan2_valid = true;
                g.direct_plan2_tokens = tokens;
                g.direct_plan2_peak = g.peak;
            } else {
                g.direct_plan_valid = true;
                g.direct_plan_tokens = tokens;
                g.direct_plan_peak = g.peak;
            }
        }
        g.recording = true;
        defer g.recording = false;
        try build(ctx, g);
    }
    fn runDirectPlanCached(g: *Graph, valid: *bool, peak: *usize, tokens: usize, ctx: anytype, comptime build: anytype) !void {
        g.batch_tokens = tokens;
        defer g.batch_tokens = std.math.maxInt(usize);
        g.dense_cache.requested = 0;
        const can_cache = !g.dense_cache.enabled and g.dense_cache.storage == null;
        if (can_cache and valid.* and g.scratch != null and g.scratch.?.len >= peak.*) {
            g.base = g.scratch.?.ptr;
            g.cursor = 0;
            g.peak = 0;
            g.recording = true;
            defer {
                std.debug.assert(g.peak <= g.scratch.?.len);
                g.recording = false;
            }
            try build(ctx, g);
            return;
        }
        try g.prepare(ctx, build);
        try g.reserveDenseCache();
        if (can_cache) {
            valid.* = true;
            peak.* = g.peak;
        }
        g.recording = true;
        defer g.recording = false;
        try build(ctx, g);
    }
    pub fn runDirectCachedVerify(g: *Graph, tokens: usize, ctx: anytype, comptime build: anytype) !void {
        if (tokens == 2) return g.runDirectCached(tokens, ctx, build);
        if (tokens < 3 or tokens > 8) return g.runDirect(tokens, ctx, build);
        return g.runDirectPlanCached(&g.direct_v_valid[tokens], &g.direct_v_peak[tokens], tokens, ctx, build);
    }
    pub fn runDirectCachedAdraft(g: *Graph, tokens: usize, ctx: anytype, comptime build: anytype) !void {
        if (tokens == 1) return g.runDirectCached(tokens, ctx, build);
        if (tokens < 1 or tokens > 8) return g.runDirect(tokens, ctx, build);
        return g.runDirectPlanCached(&g.direct_adraft_valid[tokens], &g.direct_adraft_peak[tokens], tokens, ctx, build);
    }
    /// 预测量批形状的临时区峰值并复用直发计划；层优先分组预填充在计时前
    /// 用代表性层构建测一次，之后每个单层构建都复用这块 scratch。
    pub fn prepareDirect(g: *Graph, tokens: usize, ctx: anytype, comptime build: anytype) !void {
        g.batch_tokens = tokens;
        defer g.batch_tokens = std.math.maxInt(usize);
        g.dense_cache.requested = 0;
        try g.prepare(ctx, build);
        g.direct_plan_valid = true;
        g.direct_plan_tokens = tokens;
        g.direct_plan_peak = g.peak;
        g.direct_plan_allow_smaller = true;
    }
    pub fn run(g: *Graph, slot: *Slot, ctx: anytype, comptime build: anytype) !void {
        if (slot.exec == null) {
            // 捕获的 cuBLAS 节点会保留工作区指针，录制前切回会话常驻缓冲。
            g.restoreDenseWorkspace();
            try g.prepare(ctx, build);
            try g.flushQ8Packs();
            var parent: P = null;
            defer if (parent != null) {
                _ = cudaGraphDestroy(parent);
            };
            if (slot.loop) try check(wk_graph_begin_loop(g.stream, &parent, &g.handle)) else try check(cudaStreamBeginCapture(g.stream, 2));
            g.recording = true;
            var raw: P = null;
            build(ctx, g) catch |err| {
                _ = cudaStreamEndCapture(g.stream, &raw);
                if (raw != null and parent == null) _ = cudaGraphDestroy(raw);
                g.recording = false;
                return err;
            };
            g.recording = false;
            try check(cudaStreamEndCapture(g.stream, &raw));
            defer if (parent == null) {
                _ = cudaGraphDestroy(raw);
            };
            try g.graphs.ensureUnusedCapacity(g.a, 1);
            try check(cudaGraphInstantiateWithFlags(&slot.exec, parent orelse raw, 0));
            g.graphs.appendAssumeCapacity(slot.exec);
        }
        try check(cudaGraphLaunch(slot.exec, g.stream));
    }
    pub fn isRecording(g: *const Graph) bool {
        return g.recording;
    }
    /// 在默认计算流上开始/结束一次图捕获。用于解码期把每层的稠密前缀
    /// 录成一个图，重放时一次 launch 取代数十个小 kernel。
    pub fn beginCapture(g: *Graph) !void {
        try check(cudaStreamBeginCapture(g.stream, 2));
    }
    pub fn endCapture(g: *Graph) !P {
        var raw: P = null;
        try check(cudaStreamEndCapture(g.stream, &raw));
        if (raw == null) return null;
        var exec: P = null;
        const inst = cudaGraphInstantiateWithFlags(&exec, raw, 0);
        _ = cudaGraphDestroy(raw);
        try check(inst);
        return exec;
    }
    pub fn cancelCapture(g: *Graph) void {
        var raw: P = null;
        _ = cudaStreamEndCapture(g.stream, &raw);
        if (raw != null) _ = cudaGraphDestroy(raw);
    }
    pub fn launchGraph(g: *Graph, exec: P) !void {
        try check(cudaGraphLaunch(exec, g.stream));
    }
    /// 直接调用原生 launcher 时使用图自己的流，保证与 putAsync/内核的先后顺序。
    pub fn rawStream(g: *const Graph) P {
        return g.stream;
    }
    /// 诊断用：临时区游标、峰值与已分配容量。
    /// 释放直发批次的临时区，供后续阶段（例如解码图）重新按实际峰值分配。
    pub fn releaseScratch(g: *Graph) void {
        if (g.scratch) |s| {
            const base_ptr: [*]u8 = @ptrCast(s.ptr);
            for (g.allocs.items, 0..) |memory, i| {
                if (memory.ptr == base_ptr) {
                    vram.free(g.vram_budget, memory);
                    _ = g.allocs.swapRemove(i);
                    break;
                }
            }
            g.scratch = null;
            g.base = @ptrFromInt(4096);
        }
        g.cursor = 0;
        g.peak = 0;
        g.direct_plan_valid = false;
        g.direct_plan_allow_smaller = false;
        g.direct_plan2_valid = false;
        g.direct_plan2_allow_smaller = false;
        g.direct_v_valid = @splat(false);
        g.direct_adraft_valid = @splat(false);
    }
    pub fn tmp(g: *Graph, n: usize) Vec {
        const at = g.cursor;
        g.cursor += std.mem.alignForward(usize, n, 32);
        g.peak = @max(g.peak, g.cursor);
        return (g.base + at)[0..n];
    }
    pub fn copy(g: *Graph, dst: Vec, src: Vec) !void {
        std.debug.assert(dst.len == src.len);
        if (g.recording) try check(cudaMemcpyAsync(@ptrCast(dst.ptr), @ptrCast(src.ptr), src.len * 4, 3, g.stream));
    }
    pub fn broadcastRows(g: *Graph, dst: Vec, src: Vec, pairs: ?Vec, width: usize, repeat: usize) !void {
        std.debug.assert(width > 0 and repeat > 0 and src.len % width == 0);
        const repeated = src.len * repeat;
        std.debug.assert(dst.len == repeated + if (pairs) |v| v.len else 0);
        if (pairs) |v| std.debug.assert(v.len == repeated);
        if (g.recording) try check(ht_broadcast_rows(dst.ptr, src.ptr, if (pairs) |v| v.ptr else null, ci(width), ci(repeat), ci(src.len / width), g.stream));
    }
    pub fn copyRows(g: *Graph, dst: Vec, dst_stride: usize, src: Vec, src_stride: usize, width: usize, rows: usize) !void {
        std.debug.assert((rows - 1) * dst_stride + width <= dst.len and (rows - 1) * src_stride + width <= src.len);
        if (rows == 1 or (dst_stride == width and src_stride == width)) return g.copy(dst[0 .. rows * width], src[0 .. rows * width]);
        if (g.recording) try check(cudaMemcpy2DAsync(@ptrCast(dst.ptr), dst_stride * 4, @ptrCast(src.ptr), src_stride * 4, width * 4, rows, 3, g.stream));
    }
    pub fn zero(g: *Graph, v: Vec) !void {
        if (g.recording) try g.clear(v);
    }
    pub fn clear(g: *Graph, v: Vec) !void {
        try check(cudaMemsetAsync(@ptrCast(v.ptr), 0, v.len * 4, g.stream));
    }
    pub fn proj(g: *Graph, m: b.Matrix, x: Vec, rows: usize) !Vec {
        return (try g.projSegments(m, x, rows, rows))[0];
    }
    pub fn projSegments(g: *Graph, m: b.Matrix, x: Vec, rows: usize, split: usize) ![2]Vec {
        return g.projSegmentsWithInput(m, x, rows, split, null);
    }
    fn splitProjectionSegments(g: *Graph, out: Vec, rows: usize, split: usize, tokens: usize, segments: [2]Vec) ![2]Vec {
        if (split == rows or tokens == 1) return segments;
        const left = g.tmp(tokens * split);
        const right = g.tmp(tokens * (rows - split));
        if (g.recording) try check(ht_split_rows(out.ptr, left.ptr, right.ptr, ci(rows), ci(split), ci(tokens), g.stream));
        return .{ left, right };
    }
    fn projSegmentsWithInput(g: *Graph, m: b.Matrix, x: Vec, rows: usize, split: usize, ready_input: ?Vec) ![2]Vec {
        std.debug.assert(split > 0 and split <= rows);
        const tokens = x.len / m.cols;
        std.debug.assert(x.len == tokens * m.cols and tokens > 0);
        // 小批（解码/验证，最多 8 token）使用紧凑激活内核；已原地重排的大批
        // 按 8 token 分块复用同一路径，未重排的走原始布局。
        const packed_q8 = if (m.planes == 1 and m.kind == .q8_0 and
            m.cols >= 256 and m.cols % 256 == 0)
            (if (tokens <= 8) g.q8PackedFor(m) else g.q8PackedPeek(m))
        else
            null;
        const q6_packed_any = m.kind == .q6_k and m.planes == 1 and m.cols == 2048 and
            m.device != null and g.q6_soa.contains(@intFromPtr(m.device.?));
        // $WUKONG_MVLIST：只在实际录制的那一轮打印，重放不执行主机代码，
        // 所以每个节点恰好一行，用来统计每 token 的权重流量与重复读取。
        if (g.recording) {
            if (@import("../../process_env.zig").get("WUKONG_MVLIST")) |_|
                std.debug.print("[mvl] {s} rows={d} cols={d} tokens={d}\n", .{ @tagName(m.kind), rows, m.cols, tokens });
        }
        const out = g.tmp(rows * tokens);
        const segments = [2]Vec{ out[0 .. split * tokens], out[split * tokens ..] };
        const mark = g.cursor;
        // 首次初始化 cuBLAS 的成本由长批次摊销，同一会话的短尾批次可复用句柄。
        // 多流输入会将同一词元展开为多行，冷启动门槛按实际词元数判断。
        const batch = @min(tokens, g.batch_tokens);
        // $WUKONG_QWEN4_DENSE_MODE 调试：0 默认；1 跳过 short_tile(b^T WMMA)
        // 让大行投影走整数 mmq/分块路径；2 强制 cuBLAS 批路径。
        const mode = @import("../../process_env.zig").get("WUKONG_QWEN4_DENSE_MODE") orelse "0";
        const skip_short_tile = std.mem.eql(u8, mode, "1");
        const force_cublas = std.mem.eql(u8, mode, "2");
        const dense_batch = force_cublas or batch >= 1024 or (batch == 896 and kernelComputeCapability() == 809) or (g.dense != null and tokens >= 128);
        // 长批窄投影直接输出 FP32，复用会话句柄可省去 K 切片的写回和归约。
        if (m.kind == .f32 and g.dense != null and tokens >= 128 and rows >= 1 and rows <= 512 and m.cols >= 1024 and split == rows) {
            if (g.recording and wk_dense_project_f32(g.dense, m.device.?, x.ptr, out.ptr, ci(m.cols), ci(rows), ci(tokens)) != 0)
                return error.CublasGemmFailed;
            return segments;
        }
        // 大批预填充直接走量化权重的 tensor-core 矩阵乘：Q6_K/Q8_0 稠密权重
        // 不再每次投影都展开成 BF16（展开总量约 9 GiB，24 GB 卡放不下，缓存
        // 未命中时会每层重复展开）。激活先量化成 q8_K / q8_0，与 mmq 相同。
        if (ready_input == null and split == rows and tokens >= 128 and m.planes == 1 and
            packed_q8 == null and !q6_packed_any and
            !std.mem.eql(u8, @import("../../process_env.zig").get("WUKONG_QWEN4_MMQ_DENSE") orelse "0", "0") and
            m.cols % 256 == 0 and m.cols >= 256 and (m.kind == .q6_k or (m.kind == .q8_0 and rows >= 256)) and
            (m.kind == .q6_k or tokens <= 64 * 65535))
        {
            const chunks = if (m.kind == .q8_0) (tokens + 4095) / 4096 else 1;
            const chunk_max = if (m.kind == .q8_0) @min(tokens, 4096) else tokens;
            const q_bytes: usize = if (m.kind == .q6_k)
                chunk_max * (m.cols / 256) * 292
            else
                chunk_max * (m.cols / 32) * 34;
            const q = g.tmp((q_bytes + 3) / 4 + 8);
            const kind: c_int = @intCast(@backingInt(m.kind));
            var done_tok: usize = 0;
            var ci_chunk: usize = 0;
            while (ci_chunk < chunks) : (ci_chunk += 1) {
                const tok = @min(chunk_max, tokens - done_tok);
                if (g.recording) {
                    const rc = if (m.kind == .q6_k)
                        wk_launch_quantize_q8_K(x.ptr, q.ptr, ci(tok * (m.cols / 256)), g.stream)
                    else
                        wk_launch_quantize_q8_0(x[done_tok * m.cols ..].ptr, q.ptr, ci(tok * (m.cols / 32)), g.stream);
                    if (rc != 0) return error.CudaMatvecFailed;
                    const rc2 = wk_launch_mul_mat_vec_tile(@ptrCast(m.device.?), @ptrCast(q.ptr), out[done_tok * rows ..].ptr, ci(rows), ci(m.cols), ci(tok), kind, g.stream);
                    if (rc2 != 0) return error.CudaMatvecFailed;
                }
                done_tok += tok;
            }
            if (!g.keep_temps) g.cursor = mark;
            return segments;
        }
        const dense_shape = switch (m.kind) {
            .q8_0, .q6_k, .q4_k => rows >= 256,
            .bf16 => rows >= 128 and m.cols % 2 == 0,
            else => false,
        };
        // 冷启动的短批次在对齐形状上直接用张量核，省去首次创建句柄的时间。
        const short_tile = !skip_short_tile and !dense_batch and @min(tokens, g.batch_tokens) >= 128 and m.cols % 16 == 0 and rows % 16 == 0;
        if ((dense_batch or short_tile) and dense_shape and kernelComputeCapability() >= 800 and packed_q8 == null and !q6_packed_any) {
            if (dense_batch) try g.initDense();
            // 每次最多展开 16 MiB 权重，临时区可供下一次投影复用。
            const tile_limit = @max(1, (8 * 1024 * 1024) / m.cols);
            const tile: usize = if (m.kind == .bf16) rows else @min(rows, if (short_tile) @max(16, tile_limit / 16 * 16) else tile_limit);
            const padded = if (dense_batch and m.kind != .bf16 and split == rows and tile == rows) denseStorageRows(rows) else rows;
            const tile_rows = if (padded == rows) tile else padded;
            const output = if (padded == rows) out else g.tmp(tokens * padded);
            const input = ready_input orelse g.tmp(x.len / 2);
            const weights = if (m.kind == .bf16) null else g.tmp(tile_rows * m.cols / 2).ptr;
            const cached = if (g.dense_cache.enabled and g.batch_tokens != std.math.maxInt(usize) and dense_batch and weights != null)
                try g.cachedProjection(m, rows, null)
            else
                null;
            // cuBLAS 可直接用每段的宽度作为输出行跨距；短批的 WMMA 使用原来的对齐行。
            // 后续算子可按临时区的 128 字节对齐做向量读取。
            const direct_split = dense_batch and split < rows and tokens > 1 and split * tokens % 32 == 0;
            const partials = if (ready_input != null and dense_batch and padded == 264 and m.cols == 8192 and (tokens == 896 or tokens == 1024) and split == rows and padded != rows)
                g.tmp(8 * padded * tokens).ptr
            else
                null;
            if (g.recording) {
                var expanded = cached;
                if (padded != rows and expanded == null) {
                    try check(wk_dense_expand(m.device.?, weights.?, rows * m.cols, padded * m.cols, @intCast(@backingInt(m.kind)), g.stream));
                    expanded = weights;
                }
                const kind = if (expanded != null) .bf16 else m.kind;
                const src: [*]const u8 = if (expanded) |ptr| @ptrCast(ptr) else m.device.?;
                const rc = if (partials) |partial|
                    wk_dense_split_project(g.dense, src, input.ptr, output.ptr, partial, ci(m.cols), ci(padded), ci(tokens), g.stream)
                else
                    wk_dense_project(g.dense, src, if (ready_input != null) null else x.ptr, output.ptr, ci(m.cols), ci(padded), ci(tokens), @intCast(@backingInt(kind)), ci(tile_rows), ci(if (direct_split) split else padded), input.ptr, weights, g.stream);
                if (rc != 0) {
                    std.log.err("稠密投影失败，状态码 {d}", .{rc});
                    return error.CublasGemmFailed;
                }
            }
            if (padded != rows) try g.copyRows(out, rows, output, padded, rows, tokens);
            if (!g.keep_temps) g.cursor = mark;
            if (direct_split) return segments;
        } else {
            const q = g.tmp(x.len + 64);
            if (g.recording) {
                const kind = @backingInt(m.kind);
                const q6_packed = q6_packed_any;
                if (packed_q8) |pk| {
                    var done: usize = 0;
                    while (done < tokens) {
                        const n = @min(tokens - done, 8);
                        try check(wk_graph_q8_packed(@ptrCast(pk), x[done * m.cols ..].ptr, out[done * rows ..].ptr, ci(m.cols), ci(rows), @ptrCast(q.ptr), ci(n), g.stream));
                        done += n;
                    }
                } else if (tokens == 1 and q6_packed) {
                    try check(wk_launch_q6k_soa_f32(m.device.?, x.ptr, out.ptr, ci(rows), ci(m.cols), @as([*]u8, @ptrCast(q.ptr)), g.stream));
                } else if (q6_packed) {
                    try check(wk_launch_q6k_soa_f32_tokens(m.device.?, x.ptr, out.ptr, ci(rows), ci(m.cols), @as([*]u8, @ptrCast(q.ptr)), ci(tokens), g.stream));
                } else if (tokens == 1) {
                    try check(wk_graph_matvec(m.device.?, x.ptr, out.ptr, ci(m.cols), ci(rows), @intCast(kind), q.ptr, g.stream));
                } else if (m.kind == .q8_0 and tokens <= 8 and m.cols >= 256) {
                    const group = [_]Q8Projection{.{ .weights = m.device.?, .input = x.ptr, .output = out.ptr, .rows = ci(rows) }};
                    try check(wk_graph_q8_group(&group, 1, ci(m.cols), q.ptr, ci(tokens), g.stream));
                } else {
                    try check(wk_graph_matvec_rows(m.device.?, x.ptr, out.ptr, ci(m.cols), ci(rows), @intCast(kind), q.ptr, ci(tokens), g.stream));
                }
            }
            if (!g.keep_temps) g.cursor = mark;
        }
        return try g.splitProjectionSegments(out, rows, split, tokens, segments);
    }
    pub fn projections(g: *Graph, comptime n: usize, matrices: [n]b.Matrix, inputs: [n]Vec) ![n]Vec {
        comptime std.debug.assert(n > 0 and n <= 6);
        var out: [n]Vec = undefined;
        var done: [n]bool = @splat(false);
        const cols = matrices[0].cols;
        const tokens = inputs[0].len / cols;
        // Q6_K 同输入矩阵共享一次激活量化，并把行网格拼成一次发射。
        if (tokens == 1 and cols <= 8192 and cols % 256 == 0) {
            for (0..n) |i| {
                if (done[i] or matrices[i].kind != .q6_k or matrices[i].cols != cols or inputs[i].len != cols) continue;
                const first_soa = matrices[i].device != null and g.q6_soa.contains(@intFromPtr(matrices[i].device.?));
                var ws: [6][*]const u8 = undefined;
                var os: [6]F = undefined;
                var rs: [6]c_int = undefined;
                var idx: [6]usize = undefined;
                var cnt: usize = 0;
                for (i..n) |j| {
                    if (done[j] or matrices[j].kind != .q6_k or matrices[j].cols != cols or
                        inputs[j].len != cols or inputs[j].ptr != inputs[i].ptr or matrices[j].device == null) continue;
                    if (g.q6_soa.contains(@intFromPtr(matrices[j].device.?)) != first_soa) continue;
                    out[j] = g.tmp(matrices[j].rows);
                    ws[cnt] = matrices[j].device.?;
                    os[cnt] = out[j].ptr;
                    rs[cnt] = ci(matrices[j].rows);
                    idx[cnt] = j;
                    cnt += 1;
                }
                if (cnt >= 2) {
                    for (idx[0..cnt]) |j| done[j] = true;
                    const q = g.tmp(cols / 256 * 73);
                    if (g.recording) {
                        if (first_soa and cols == 2048) {
                            try check(wk_graph_q6k_soa_group(&ws, &os, &rs, ci(cnt), ci(cols), inputs[i].ptr, @as([*]u8, @ptrCast(q.ptr)), g.stream));
                        } else {
                            try check(wk_graph_matvec_q6k_group(&ws, &os, &rs, ci(cnt), ci(cols), inputs[i].ptr, @ptrCast(q.ptr), g.stream));
                        }
                    }
                } else {
                    for (idx[0..cnt]) |j| done[j] = false;
                }
            }
        }
        var group: [6]Q8Projection = undefined;
        var packed_ptrs: [6]?F = @splat(null);
        var all_packed = tokens <= 8;
        var count: usize = 0;
        // 同一输入矩阵被多个稠密投影复用时，FP32→BF16 只转换一次。
        var prepared: [6]?Vec = @splat(null);
        if (tokens >= 128) {
            for (0..n) |i| {
                if (done[i] or prepared[i] != null) continue;
                var uses: usize = 0;
                for (0..n) |j| {
                    if (done[j] or inputs[j].ptr != inputs[i].ptr or inputs[j].len != inputs[i].len or
                        matrices[j].cols != cols or matrices[j].cols != matrices[i].cols) continue;
                    const k = matrices[j].kind;
                    if (k == .q6_k or k == .q8_0 or k == .q4_k or k == .bf16) uses += 1;
                }
                if (uses < 2) continue;
                const bf = g.tmp(inputs[i].len / 2);
                if (g.recording) try check(wk_dense_prepare_bf16(@ptrCast(inputs[i].ptr), bf.ptr, inputs[i].len, g.stream));
                for (0..n) |j| {
                    if (done[j] or inputs[j].ptr != inputs[i].ptr or inputs[j].len != inputs[i].len or
                        matrices[j].cols != cols or matrices[j].cols != matrices[i].cols) continue;
                    const k = matrices[j].kind;
                    if (k == .q6_k or k == .q8_0 or k == .q4_k or k == .bf16) prepared[j] = bf;
                }
            }
        }
        for (matrices, inputs, &out, 0..) |m, x, *dst, i| {
            if (done[i]) continue;
            if (m.kind == .q8_0 and tokens <= 8 and x.len == tokens * cols and m.cols == cols and cols >= 256) {
                dst.* = g.tmp(tokens * m.rows);
                const pk = g.q8PackedFor(m);
                if (pk == null) all_packed = false;
                packed_ptrs[count] = pk;
                if (g.recording) group[count] = .{ .weights = m.device.?, .input = x.ptr, .output = dst.ptr, .rows = ci(m.rows) };
                count += 1;
            } else dst.* = (try g.projSegmentsWithInput(m, x, m.rows, m.rows, prepared[i]))[0];
        }
        if (count != 0) {
            const mark = g.cursor;
            defer { if (!g.keep_temps) g.cursor = mark; }
            const bytes = std.mem.alignForward(usize, cols / 32 * 34, 8);
            const q = g.tmp(tokens * count * (bytes / 4));
            if (g.recording) {
                if (all_packed) {
                    for (0..count) |k| group[k].weights = @ptrCast(packed_ptrs[k].?);
                    try check(wk_graph_q8_packed_group(&group, ci(count), ci(cols), q.ptr, ci(tokens), g.cur()));
                } else {
                    try check(wk_graph_q8_group(&group, ci(count), ci(cols), q.ptr, ci(tokens), g.cur()));
                }
            }
        }
        return out;
    }
    pub fn indexedSwiGLU(g: *Graph, gate: b.Matrix, up: b.Matrix, down: b.Matrix, x: Vec, ids: Vec, repeat: usize) !?Vec {
        if (gate.planes == 0) return null;
        if (gate.kind != up.kind or gate.planes != up.planes or gate.planes != down.planes) return null;
        if (gate.bytes.len != up.bytes.len or gate.rows != up.rows or gate.cols != up.cols) return null;
        if (gate.rows != down.cols or gate.cols % 256 != 0 or down.rows % 64 != 0) return null;
        // BF16 专家（全驻留显存，如多卡流水线每卡持全部专家）：按专家分桶后
        // 逐专家 cuBLAS GEMM，权重只读一次并被桶内所有路由复用。仅直发路径可用
        // （需要把路由 ids 读回主机分桶，流捕获中不能阻塞）。
        if (gate.kind == .bf16 and up.kind == .bf16 and down.kind == .bf16 and
            g.batch_tokens != std.math.maxInt(usize) and ids.len >= 64)
        {
            return try g.indexedSwiGLUBf16(gate, up, down, x, ids, repeat);
        }
        if (ids.len <= 32) {
            // 短批路径的 gate 走 wk_selected_swiglu 的模板表，down 走逐行 indexed。
            switch (gate.kind) {
                .iq3_xxs, .iq3_s, .iq4_xs, .q4_k, .iq2_s => {},
                else => return null,
            }
            switch (down.kind) {
                .iq4_nl => if (down.cols % 32 != 0) return null,
                .q2_0 => if (down.cols % 64 != 0) return null,
                .iq3_xxs, .iq3_s, .iq4_xs, .q4_k, .iq2_s, .iq2_xxs, .iq2_xs => if (down.cols % 256 != 0) return null,
                else => return null,
            }
            const gated = g.tmp(ids.len * gate.rows);
            const mark = g.cursor;
            const q = g.tmp(x.len / 256 * 73);
            if (g.recording) try check(wk_selected_swiglu(gate.device.?, up.device.?, gate.bytes.len / gate.planes, x.ptr, q.ptr, gated.ptr, ci(gate.cols), ci(gate.rows), @intCast(@backingInt(gate.kind)), ids.ptr, ci(ids.len), ci(repeat), g.stream));
            if (!g.keep_temps) g.cursor = mark;
            return try g.indexed(down, gated, ids, 1);
        }
        // 分组路径受 wk_grouped_swiglu 的限制：gate/down 都须是 launch_grouped_iq
        // 支持的 256 元素块类型。
        switch (gate.kind) {
            .iq3_xxs, .iq3_s, .iq4_xs, .q4_k, .iq2_s, .iq2_xxs, .iq2_xs => {},
            else => return null,
        }
        switch (down.kind) {
            .iq3_xxs, .iq3_s, .iq4_xs, .q4_k, .iq2_s, .iq2_xxs, .iq2_xs => {},
            else => return null,
        }
        if (down.cols % 256 != 0) return null;
        if (ids.len < 64 or ids.len / gate.planes < 4) return null;
        const out = g.tmp(ids.len * down.rows);
        const mark = g.cursor;
        defer { if (!g.keep_temps) g.cursor = mark; }
        const gt = g.tmp(ids.len * gate.rows);
        const u = g.tmp(gt.len);
        const q = g.tmp(@max(x.len, gt.len) / 256 * 73);
        const kind: c_int = @intCast(@backingInt(gate.kind));
        const scratch = g.tmp(@intCast(wk_expert_tile_ints(ci(ids.len), ci(gate.planes), kind)));
        if (g.recording) try check(wk_grouped_swiglu(gate.device.?, up.device.?, down.device.?, gate.bytes.len / gate.planes, down.bytes.len / down.planes, x.ptr, out.ptr, ci(gate.cols), ci(gate.rows), ci(down.rows), ids.ptr, ci(ids.len), ci(repeat), ci(gate.planes), kind, @intCast(@backingInt(down.kind)), gt.ptr, u.ptr, q.ptr, scratch.ptr, g.stream));
        return out;
    }
    /// BF16 专家的直发分组：路由 ids 读回主机分桶（专家 → 路由槽列表），按桶
    /// 收集输入行做 cuBLAS GEMM（gate/up → SwiGLU → down），最后散射回路由顺序。
    /// `ids` 是 `repeat` 重复的路由槽（`n_tokens * top` 个），槽 `s` 对应 token
    /// `s / repeat`。返回 `[ids.len, down.rows]` 的设备结果（按路由槽顺序）。
    fn indexedSwiGLUBf16(g: *Graph, gate: b.Matrix, up: b.Matrix, down: b.Matrix, x: Vec, ids: Vec, repeat: usize) !?Vec {
        const e_handle = g.dense orelse return null;
        const n_route = ids.len;
        const cols = gate.cols;
        const ff = gate.rows;
        const d = down.rows;
        const experts = gate.planes;
        if (experts == 0 or repeat == 0 or n_route % repeat != 0) return null;
        // 所有 tmp 都在 prepare 与录制的两次 build 中按同样顺序分配，保证 scratch
        // 偏移一致。
        const out = g.tmp(n_route * d);
        const mark = g.cursor;
        const gx = g.tmp(n_route * cols);
        const gg = g.tmp(n_route * ff);
        const gu = g.tmp(n_route * ff);
        const yd = g.tmp(n_route * d);
        const bf_x_buf = g.tmp(n_route * cols / 2 + 1);
        const bf_u_buf = g.tmp(n_route * cols / 2 + 1);
        const bf_d_buf = g.tmp(n_route * d / 2 + 1);
        const pos_dev = g.tmp(n_route);
        if (!g.recording) {
            g.cursor = mark;
            return out;
        }
        // 读回路由 ids 并在主机分桶。
        const hids = try g.a.alloc(c_int, n_route);
        defer g.a.free(hids);
        try g.get(std.mem.sliceAsBytes(hids), ids);
        const counts = try g.a.alloc(usize, experts);
        defer g.a.free(counts);
        @memset(counts, 0);
        for (hids) |id| {
            if (id < 0 or @as(usize, @intCast(id)) >= experts) return error.InvalidExpert;
            counts[@intCast(id)] += 1;
        }
        const order = try g.a.alloc(c_int, n_route);
        defer g.a.free(order);
        var cursor = try g.a.alloc(usize, experts);
        defer g.a.free(cursor);
        var acc: usize = 0;
        for (counts, 0..) |c, ei| {
            cursor[ei] = acc;
            acc += c;
        }
        for (hids, 0..) |id, slot| {
            const ei: usize = @intCast(id);
            order[cursor[ei]] = @intCast(slot);
            cursor[ei] += 1;
        }
        try g.put(pos_dev, std.mem.sliceAsBytes(order));
        const gate_stride = gate.bytes.len / gate.planes;
        const up_stride = up.bytes.len / up.planes;
        const down_stride = down.bytes.len / down.planes;
        const kind: c_int = @intCast(@backingInt(@import("../../gguf.zig").TensorType.bf16));
        var base: usize = 0;
        for (counts, 0..) |c, ei| {
            if (c == 0) continue;
            const cnt = c;
            const x_off = base * cols;
            const ff_off = base * ff;
            const d_off = base * d;
            // 收集本专家的路由输入行（gather 按 route_slot / repeat 取 token 行）。
            try g.gatherRoutedRows(gx[x_off..][0 .. cnt * cols], x, pos_dev[base..][0..cnt], cols, repeat);
            const bf_x: F = @ptrCast(@alignCast(bf_x_buf.ptr + x_off / 2));
            if (wk_dense_project(e_handle, @ptrCast(gate.device.? + ei * gate_stride),
                gx[x_off..].ptr, gg[ff_off..].ptr, ci(cols), ci(ff), ci(cnt), kind, ci(ff), ci(ff),
                bf_x, null, g.stream) != 0) return error.CublasGemmFailed;
            const bf_u: F = @ptrCast(@alignCast(bf_u_buf.ptr + x_off / 2));
            if (wk_dense_project(e_handle, @ptrCast(up.device.? + ei * up_stride),
                gx[x_off..].ptr, gu[ff_off..].ptr, ci(cols), ci(ff), ci(cnt), kind, ci(ff), ci(ff),
                bf_u, null, g.stream) != 0) return error.CublasGemmFailed;
            try g.swiglu(gg[ff_off..][0 .. cnt * ff], gu[ff_off..][0 .. cnt * ff]);
            const bf_d: F = @ptrCast(@alignCast(bf_d_buf.ptr + d_off / 2));
            if (wk_dense_project(e_handle, @ptrCast(down.device.? + ei * down_stride),
                gg[ff_off..].ptr, yd[d_off..].ptr, ci(ff), ci(d), ci(cnt), kind, ci(d), ci(d),
                bf_d, null, g.stream) != 0) return error.CublasGemmFailed;
            base += cnt;
        }
        try g.scatterRoutedRows(out, yd, pos_dev[0..n_route], d);
        g.cursor = mark;
        return out;
    }
    /// BF16 专家矩阵的分组 GEMM（单矩阵版，设备端 `group_expert_slots<16>` 分桶）：
    /// 同一专家的 16 个路由槽共享一次权重读取，适合融合的 `ffn_gate_up_exps`
    /// 与 `down` 的大批路由。短批（ids.len < 64）回退逐路由点积。
    fn indexedBf16(g: *Graph, m: b.Matrix, x: Vec, ids: Vec, repeat: usize) !?Vec {
        const n_route = ids.len;
        const experts = m.planes;
        if (experts == 0 or repeat == 0 or n_route % repeat != 0) return null;
        if (m.device == null or m.kind != .bf16 or m.cols % 64 != 0 or m.rows % 64 != 0) return null;
        const out = g.tmp(n_route * m.rows);
        const mark = g.cursor;
        // 与 wk_grouped_bf16 的 tiles_max 上界相同：1 + min(count, count/16 + experts) 个 int。
        const tile_ints = 1 + @min(n_route, n_route / 16 + experts) * 17;
        const scratch = g.tmp(tile_ints);
        if (!g.recording) {
            g.cursor = mark;
            return out;
        }
        if (wk_grouped_bf16(m.device.?, m.bytes.len / m.planes, x.ptr, out.ptr, ci(m.cols), ci(m.rows), ids.ptr, ci(n_route), ci(repeat), ci(experts), scratch.ptr, g.stream) != 0) return error.CudaMatvecFailed;
        g.cursor = mark;
        return out;
    }

    pub fn indexed(g: *Graph, m: b.Matrix, x: Vec, ids: Vec, repeat: usize) !Vec {
        const out = g.tmp(ids.len * m.rows);
        const mark = g.cursor;
        if (g.recording) {
            if (@import("../../process_env.zig").get("WUKONG_MVLIST")) |_|
                std.debug.print("[mvl] {s} rows={d} cols={d} planes={d} ids={d} repeat={d}\n", .{ @tagName(m.kind), m.rows, m.cols, m.planes, ids.len / m.planes, repeat });
        }
        if (m.kind == .bf16 and ids.len >= 64) {
            if (try g.indexedBf16(m, x, ids, repeat)) |grouped| return grouped;
        }
        const grouped_iq = switch (m.kind) {
            .iq3_xxs, .iq2_s, .iq2_xxs, .iq2_xs => m.cols % 256 == 0,
            .iq3_s, .iq4_xs, .q4_k => m.cols % 256 == 0 and ids.len / m.planes >= 4,
            else => false,
        };
        const grouped_iq4 = m.kind == .iq4_nl and m.cols % 32 == 0;
        if ((grouped_iq or grouped_iq4 or (m.kind == .nvfp4 and m.cols % 64 == 0 and kernelComputeCapability() >= 800)) and ids.len >= 64 and m.rows % 64 == 0) {
            const kind: c_int = @intCast(@backingInt(m.kind));
            const scratch = g.tmp(@intCast(wk_expert_tile_ints(ci(ids.len), ci(m.planes), kind)));
            const q = if (grouped_iq) g.tmp(x.len / 256 * 73) else if (grouped_iq4) g.tmp((x.len / 32 * 34 + 3) / 4) else g.tmp(x.len / 2 + x.len / m.cols);
            if (g.recording) try check(wk_grouped_experts(m.device.?, m.bytes.len / m.planes, x.ptr, out.ptr, ci(m.cols), ci(m.rows), ids.ptr, ci(ids.len), ci(repeat), ci(m.planes), kind, q.ptr, scratch.ptr, g.stream));
        } else {
            const q = g.tmp(x.len + 64);
            if (g.recording) try check(wk_graph_indexed(m.device.?, m.bytes.len / m.planes, x.ptr, q.ptr, out.ptr, ci(m.cols), ci(m.rows), @intCast(@backingInt(m.kind)), ids.ptr, ci(ids.len), ci(repeat), g.stream));
        }
        if (!g.keep_temps) g.cursor = mark;
        return out;
    }
    pub fn gather(g: *Graph, m: b.Matrix, ctl: Vec) !Vec {
        return g.gatherRow(m, ctl, 0);
    }
    /// 按控制块 `tok[tok_row]` 取一行嵌入；多步草稿链每步写入不同的行号槽。
    pub fn gatherRow(g: *Graph, m: b.Matrix, ctl: Vec, tok_row: usize) !Vec {
        const out = g.tmp(m.cols);
        const mark = g.cursor;
        const scratch = g.tmp(m.cols);
        const base = ctl[tok_row..];
        if (g.recording) try check(wk_graph_gather(@intCast(@backingInt(m.kind)), m.device.?, out.ptr, ci(m.cols), ci(m.bytes.len / m.rows), base.ptr, scratch.ptr, g.stream));
        if (!g.keep_temps) g.cursor = mark;
        return out;
    }
    pub fn gatherPrompt(g: *Graph, m: b.Matrix, ids: Vec, controls: Vec, tokens: usize) !Vec {
        const out = g.tmp(tokens * m.cols);
        const mark = g.cursor;
        const offsets = g.tmp(tokens * ((m.cols + 31) / 32));
        if (g.recording) try check(wk_graph_gather_prompt(@intCast(@backingInt(m.kind)), m.device.?, out.ptr, ci(m.cols), ci(m.bytes.len / m.rows), ids.ptr, g.ctl.ptr, controls.ptr, ci(tokens), offsets.ptr, g.stream));
        if (!g.keep_temps) g.cursor = mark;
        return out;
    }
    pub fn norm(g: *Graph, out: Vec, x: Vec, w: ?[]const f32, width: usize, eps: f32) !void {
        const dw = weight(w);
        if (g.recording) try check(wk_launch_rmsnorm(out.ptr, x.ptr, dw, ci(x.len / width), ci(width), eps, g.stream));
    }
    pub fn normMulSigmoid(g: *Graph, x: Vec, gate: Vec, w: []const f32, width: usize, eps: f32) !void {
        std.debug.assert(x.len == gate.len and w.len == width and x.len % width == 0);
        if (width == 128) {
            if (g.recording) try check(wk_launch_rmsnorm_sigmoid128(x.ptr, gate.ptr, w.ptr, ci(x.len / width), eps, g.stream));
        } else {
            try g.norm(x, x, w, width, eps);
            try g.mulSigmoid(x, gate);
        }
    }
    pub fn add(g: *Graph, out: Vec, x: Vec) !void {
        if (g.recording) try check(wk_launch_add_resid(out.ptr, x.ptr, ci(x.len), g.stream));
    }
    pub fn addWeight(g: *Graph, x: Vec, w: []const f32) !void {
        const dw = weight(w);
        if (g.recording) try check(wk_launch_add_resid(x.ptr, @constCast(dw.?), ci(x.len), g.stream));
    }
    pub fn mix(g: *Graph, states: []const Vec, q: []const f32, n: usize, tokens: usize) !Vec {
        const out = g.tmp(q.len * tokens);
        const mark = g.cursor;
        defer { if (!g.keep_temps) g.cursor = mark; }
        const scores = g.tmp(states.len * tokens * (q.len / n));
        var parts: [32]F = undefined;
        // 更长的状态序列仍可按连续布局计算，图参数的大小与模型深度解耦。
        const width = n * tokens;
        const contiguous = if (states.len > parts.len) g.tmp(states.len * width) else null;
        for (states, 0..) |x, j| {
            std.debug.assert(x.len == width);
            if (contiguous) |v| try g.copy(v[j * width ..][0..width], x) else parts[j] = x.ptr;
        }
        if (g.recording) try check(wk_graph_mix(if (contiguous) |v| v.ptr else null, &parts, weight(q), out.ptr, scores.ptr, ci(n), ci(states.len), ci(q.len / n), ci(tokens), g.stream));
        return out;
    }
    fn historyRows(g: *Graph, hist: Vec) ?F {
        const t = g.history_trace orelse return null;
        return t.rows.ptr + (@intFromPtr(hist.ptr) - @intFromPtr(t.history.ptr)) / @sizeOf(f32);
    }
    pub fn conv(g: *Graph, x: Vec, hist: Vec, w: []const f32, dyn: ?Vec, taps: usize, heads: usize) !void {
        const dw = weight(w);
        if (!g.recording) return;
        try check(wk_graph_conv(x.ptr, hist.ptr, dw, if (dyn) |v| v.ptr else null, ci(w.len / taps), ci(taps), ci(heads), ci(x.len / (w.len / taps)), g.historyRows(hist), if (g.history_trace) |t| t.history.len else 0, g.stream));
    }
    const AttentionInputs = struct {
        query: [2]Vec,
        clip_weights: [2]?[]const f32,
        relative_width: usize,
        relative_threshold: f32,
        alpha: f32,
        floor: usize,
        kv: [2]Vec,
        history: [2]Vec,
        conv_weights: [2][]const f32,
        dynamic: [2]?Vec,
        cache: [2]Vec,
        taps: usize,
        kv_heads: usize,
        head_width: usize,
        row_bytes: usize,
        kv_kind: c_int,
        slots: usize,
        tokens: usize,
        threshold: f32,
        eps: f32,
    };
    pub fn prepareAttention(g: *Graph, p: AttentionInputs) !void {
        if ((p.tokens == 1 or (p.tokens <= 4 and g.history_trace != null)) and p.kv_kind == 0 and p.taps == 4 and p.head_width == 128 and p.relative_width <= 128) {
            if (g.recording) {
                var args: [2]ConvCacheRow = undefined;
                for (&args, 0..) |*arg, i| arg.* = .{ .input = p.kv[i].ptr, .history = p.history[i].ptr, .weights = weight(p.conv_weights[i]), .dynamic = weight(p.dynamic[i]), .cache = p.cache[i].ptr };
                const queries = [2]ClipRow{
                    .{ .input = p.query[0].ptr, .weights = weight(p.clip_weights[0]), .width = ci(p.head_width), .threshold = p.threshold },
                    .{ .input = p.query[1].ptr, .weights = weight(p.clip_weights[1]), .width = ci(p.relative_width), .threshold = p.relative_threshold },
                };
                try check(wk_graph_prepare_attention(&queries, &args, g.ctl.ptr, ci(p.slots), ci(p.query[0].len / p.head_width / p.tokens), ci(p.kv_heads), p.alpha, ci(p.floor), p.eps, ci(p.tokens), g.historyRows(p.history[0]), g.historyRows(p.history[1]), if (g.history_trace) |t| t.history.len else 0, g.stream));
            }
            return;
        }
        try g.clip(p.query[0], p.clip_weights[0], p.head_width, p.threshold, p.alpha, p.floor, p.tokens);
        try g.clip(p.query[1], p.clip_weights[1], p.relative_width, p.relative_threshold, p.alpha, p.floor, p.tokens);
        for (p.kv, 0..) |x, i| try g.conv(x, p.history[i], p.conv_weights[i], p.dynamic[i], p.taps, p.kv_heads);
        try g.clip(p.kv[0], null, p.head_width, p.threshold, 0, 1, p.tokens);
        try g.norm(p.kv[1], p.kv[1], null, p.head_width, p.eps);
        for (p.kv, p.cache) |x, dst| try g.store(x, dst, p.row_bytes, p.kv_kind, p.slots, p.tokens);
    }
    pub fn clip(g: *Graph, x: Vec, w: ?[]const f32, n: usize, th: f32, alpha: f32, floor: usize, tokens: usize) !void {
        const dw = weight(w);
        if (g.recording) try check(wk_graph_clip(x.ptr, dw, ci(n), ci(x.len / n / tokens), th, alpha, ci(floor), g.ctl.ptr, ci(tokens), g.stream));
    }
    pub fn normPair(g: *Graph, out: Vec, a: Vec, other: Vec, width: usize, eps: f32) !void {
        std.debug.assert(out.len == 2 * a.len and other.len == a.len);
        if (g.recording) try check(wk_graph_rms_pair(out.ptr, a.ptr, other.ptr, ci(width), eps, ci(a.len / width), g.stream));
    }
    pub fn projectUpdate(g: *Graph, dst: Vec, src: Vec, msg: Vec, gain: b.Matrix, forget: b.Matrix, code: Vec) !void {
        if (gain.kind == .f32 and forget.kind == .f32 and gain.cols == 64 and forget.cols == 64 and code.len <= 4 * 64 and code.len / 64 * gain.rows == dst.len and gain.rows == forget.rows) {
            if (g.recording) try check(wk_graph_dual_project_update(gain.device.?, forget.device.?, code.ptr, src.ptr, msg.ptr, dst.ptr, ci(gain.rows), ci(code.len / 64), g.stream));
            return;
        }
        if (dst.ptr != src.ptr) try g.copy(dst, src);
        try g.update(dst, msg, try g.proj(gain, code, gain.rows), try g.proj(forget, code, forget.rows));
    }
    pub fn update(g: *Graph, x: Vec, msg: Vec, gain: Vec, forget: Vec) !void {
        if (g.recording) try check(wk_graph_update(x.ptr, msg.ptr, gain.ptr, forget.ptr, ci(x.len), g.stream));
    }
    pub fn route(g: *Graph, x: Vec, bias: ?[]const f32, ids: Vec, ds: Vec, up: ?[]const f32, down: ?[]const f32, us: Vec, scale: f32, tokens: usize) !void {
        const db = weight(bias);
        const u = weight(up);
        const d = weight(down);
        if (g.recording) try check(wk_graph_route(x.ptr, db, ci(x.len / tokens), ci(ids.len / tokens), ids.ptr, ds.ptr, u, d, us.ptr, scale, ci(tokens), g.stream));
    }
    pub fn situ(g: *Graph, pair: Vec, w: Vec, beta: f32, limit: f32) !Vec {
        const out = g.tmp(pair.len / 2);
        if (g.recording) try check(wk_graph_situ(pair.ptr, out.ptr, ci(out.len / w.len), ci(w.len), w.ptr, beta, limit, g.stream));
        return out;
    }
    pub fn convAdd(g: *Graph, out: Vec, x: Vec, scales: ?Vec, hist: Vec, w: []const f32, residual: ?Vec, taps: usize, tokens: usize) !void {
        if ((tokens == 1 or (tokens <= 8 and g.history_trace != null)) and taps == 4 and @intFromPtr(w.ptr) % 16 == 0) {
            if (g.recording) try check(wk_graph_conv4_add(x.ptr, weight(scales), out.ptr, hist.ptr, weight(w), weight(residual), ci(out.len / tokens), if (scales) |v| ci(v.len / tokens) else 1, ci(tokens), g.historyRows(hist), if (g.history_trace) |t| t.history.len else 0, g.stream));
            return;
        }
        if (scales) |v| try g.weighted(out, x, v, tokens) else if (out.ptr != x.ptr) try g.copy(out, x);
        try g.conv(out, hist, w, null, taps, 1);
        if (residual) |v| try g.add(out, v);
    }
    /// 根据 token/top-k 路由位置收集输入，positions 在主机侧保证有效。
    pub fn gatherRoutedRows(g: *Graph, dst: Vec, src: Vec, positions: Vec, width: usize, top: usize) !void {
        std.debug.assert(dst.len == positions.len * width and src.len % width == 0 and top > 0);
        if (g.recording) try check(wk_launch_gather_routed_rows(dst.ptr, src.ptr, positions.ptr, ci(width), ci(positions.len), ci(top), g.stream));
    }
    /// 按互不重复的路由位置散射专家输出。
    pub fn scatterRoutedRows(g: *Graph, dst: Vec, src: Vec, positions: Vec, width: usize) !void {
        std.debug.assert(src.len == positions.len * width and dst.len % width == 0);
        if (g.recording) try check(wk_launch_scatter_routed_rows(dst.ptr, src.ptr, positions.ptr, ci(width), ci(positions.len), g.stream));
    }
    /// 掩码非零的行取设备来源，其余行保留已有数据。
    pub fn maskedRows(g: *Graph, dst: Vec, src: Vec, mask: Vec, width: usize) !void {
        std.debug.assert(dst.len == src.len and mask.len * width == dst.len);
        if (g.recording) try check(wk_launch_masked_rows(dst.ptr, src.ptr, mask.ptr, ci(width), ci(mask.len), g.stream));
    }
    pub fn weighted(g: *Graph, out: Vec, x: Vec, w: Vec, tokens: usize) !void {
        if (g.recording) try check(wk_graph_weighted(x.ptr, out.ptr, w.ptr, ci(out.len / tokens), ci(w.len / tokens), ci(tokens), ci(w.len / tokens), g.stream));
    }
    pub fn persist(g: *Graph, dst: Vec, src: Vec) !void {
        std.debug.assert(dst.len == src.len);
        try check(cudaMemcpyAsync(@ptrCast(dst.ptr), @ptrCast(src.ptr), src.len * 4, 3, g.stream));
    }
    pub fn streamNorm(g: *Graph, out: Vec, x: Vec, w: []const f32, d: usize, eps: f32) !void {
        if (g.recording) try check(ht_stream_norm(out.ptr, x.ptr, w.ptr, ci(d), ci(w.len / d), ci(x.len / d), eps, g.stream));
    }
    pub fn projectedSigmoidMeanQ8(g: *Graph, m: b.Matrix, q: Vec, x: Vec, width: usize, rows: usize) !Vec {
        std.debug.assert(rows >= 1 and rows <= 2 and m.kind == .q8_0 and m.cols == 256 and m.rows == 4 * width);
        const out = g.tmp(rows * width);
        if (g.q8PackedFor(m)) |pk| {
            if (g.recording) try check(wk_project_q8_gate_mean_packed(@ptrCast(pk), @ptrCast(q.ptr), x.ptr, out.ptr, ci(width), ci(rows), g.stream));
        } else if (g.recording) {
            try check(wk_project_q8_gate_mean_q8(m.device.?, @ptrCast(q.ptr), x.ptr, out.ptr, ci(width), ci(272), ci(rows), g.stream));
        }
        return out;
    }
    pub fn projectedSigmoidMean(g: *Graph, m: b.Matrix, input: Vec, x: Vec, width: usize, streams: usize) !Vec {
        const rows = input.len / m.cols;
        if (rows >= 1 and rows <= 2 and m.kind == .q8_0 and streams == 4 and m.cols >= 32 and m.cols <= 512 and m.cols % 32 == 0 and rows * m.cols == input.len and m.rows == streams * width) {
            const out = g.tmp(rows * width);
            if (g.recording) {
                if (m.cols == 256)
                    try check(wk_project_q8_gate_mean(m.device.?, input.ptr, x.ptr, out.ptr, ci(width), ci(rows), g.stream))
                else
                    try check(wk_project_q8_gate_mean_cols(m.device.?, input.ptr, x.ptr, out.ptr, ci(width), ci(m.cols), ci(rows), g.stream));
            }
            return out;
        }
        if (!g.canFuseGate(m, rows, width, streams))
            return g.sigmoidMean(x, try g.proj(m, input, m.rows), width, streams);
        return g.fusedGate(m, input, x, width, null, null);
    }
    fn canFuseGate(g: *Graph, m: b.Matrix, rows: usize, width: usize, streams: usize) bool {
        return g.batch_tokens != std.math.maxInt(usize) and rows >= 512 and rows % 64 == 0 and streams == 4 and width % 32 == 0 and m.rows == 4 * width and
            (m.cols == 256 or m.cols == 320 or m.cols == 512) and
            (m.kind == .q8_0 or m.kind == .q4_k or m.kind == .q6_k) and kernelComputeCapability() >= 800;
    }
    pub fn canProjectNorm(g: *Graph, down: b.Matrix, up: b.Matrix, rows: usize, width: usize, streams: usize) bool {
        return g.canFuseGate(up, rows, width, streams) and (width == 2048 or width == 2560) and down.cols == 4 * width and
            down.rows >= 256 and down.rows <= 512 and (down.kind == .q8_0 or down.kind == .q4_k or down.kind == .q6_k) and
            (@min(g.batch_tokens, rows) == 896 or @min(g.batch_tokens, rows) >= 1024);
    }
    pub const NormProjection = struct { proj: Vec, normed: Vec };
    pub fn projectNormParts(g: *Graph, down: b.Matrix, x: Vec, w: []const f32, inv: Vec, eps: f32) !NormProjection {
        const input = g.tmp(x.len / 2);
        const rows = x.len / down.cols;
        const streams = inv.len / rows;
        const width = down.cols / streams;
        if (g.recording) try check(wk_norm_to_bf16(x.ptr, w.ptr, inv.ptr, input.ptr, ci(rows), ci(width), ci(streams), eps, g.stream));
        const projection = (try g.projSegmentsWithInput(down, x, down.rows, down.rows, input))[0];
        return .{ .proj = projection, .normed = input };
    }
    pub fn projectNorm(g: *Graph, down: b.Matrix, x: Vec, w: []const f32, inv: Vec, eps: f32) !Vec {
        return (try g.projectNormParts(down, x, w, inv, eps)).proj;
    }
    pub fn hcInjectNorm(g: *Graph, res: Vec, nrm: []const f32, inverse: Vec, w: b.Matrix, out: Vec, rows: usize, streams: usize, width: usize) !void {
        if (g.recording) try check(wk_hc_inject_norm(res.ptr, nrm.ptr, inverse.ptr, @alignCast(@ptrCast(w.device.?)), out.ptr, ci(rows), ci(streams), ci(width), ci(w.rows), g.stream));
    }
    pub fn hcInjectNormBf16(g: *Graph, normed: Vec, w: b.Matrix, out: Vec, rows: usize, streams: usize, width: usize) !void {
        if (g.recording) try check(wk_hc_inject_norm_bf16(normed.ptr, @alignCast(@ptrCast(w.device.?)), out.ptr, ci(rows), ci(streams), ci(width), ci(w.rows), g.stream));
    }
    pub fn fusedGateNorm(g: *Graph, m: b.Matrix, input: Vec, normed: Vec, width: usize, streams: usize) !Vec {
        const rows = input.len / m.cols;
        std.debug.assert(streams == 4 and m.rows == width * streams and normed.len * 2 == rows * width * streams);
        const out = g.tmp(rows * width);
        const mark = g.cursor;
        defer { if (!g.keep_temps) g.cursor = mark; }
        const expanded = g.tmp(m.rows * m.cols / 2);
        const cache = if (g.dense_cache.enabled) try g.cachedProjection(m, m.rows, expanded.ptr) else null;
        const fragments = cache orelse g.tmp(expanded.len).ptr;
        const activation = g.tmp(input.len / 2);
        if (g.recording) {
            if (cache == null) {
                try check(wk_dense_expand(m.device.?, expanded.ptr, expanded.len * 2, expanded.len * 2, @intCast(@backingInt(m.kind)), g.stream));
                try check(wk_pack_gate_weights(expanded.ptr, fragments, ci(width), ci(m.cols), g.stream));
            }
            try check(wk_projected_sigmoid_mean_bf16(input.ptr, fragments, normed.ptr, out.ptr, ci(rows), ci(width), ci(m.cols), activation.ptr, g.stream));
        }
        return out;
    }
    pub fn fusedGate(g: *Graph, m: b.Matrix, input: Vec, x: Vec, width: usize, norm_weights: ?[]const f32, inverse: ?Vec) !Vec {
        const rows = input.len / m.cols;
        std.debug.assert(x.len == rows * width * 4 and m.rows == width * 4);
        const out = g.tmp(rows * width);
        const mark = g.cursor;
        defer { if (!g.keep_temps) g.cursor = mark; }
        const expanded = g.tmp(m.rows * m.cols / 2);
        const cache = if (g.dense_cache.enabled) try g.cachedProjection(m, m.rows, expanded.ptr) else null;
        const fragments = cache orelse g.tmp(expanded.len).ptr;
        const activation = g.tmp(input.len / 2);
        if (g.recording) {
            if (cache == null) {
                try check(wk_dense_expand(m.device.?, expanded.ptr, expanded.len * 2, expanded.len * 2, @intCast(@backingInt(m.kind)), g.stream));
                try check(wk_pack_gate_weights(expanded.ptr, fragments, ci(width), ci(m.cols), g.stream));
            }
            try check(wk_projected_sigmoid_mean(input.ptr, fragments, x.ptr, out.ptr, ci(rows), ci(width), ci(m.cols), activation.ptr, weight(norm_weights), if (inverse) |inv| inv.ptr else null, g.stream));
        }
        return out;
    }
    pub fn sigmoidMean(g: *Graph, x: Vec, gates: Vec, width: usize, streams: usize) !Vec {
        const rows = x.len / (width * streams);
        const out = g.tmp(rows * width);
        if (g.recording) try check(ht_sigmoid_mean(x.ptr, gates.ptr, out.ptr, ci(width), ci(streams), ci(rows), g.stream));
        return out;
    }
    pub fn weightedGatedAdd(g: *Graph, dst: Vec, values: Vec, weights: Vec, shared: Vec, shared_gate: Vec, gates: Vec, width: usize) !void {
        const rows = shared_gate.len;
        const streams = gates.len / rows;
        if (streams == 4 and weights.len == rows * 8) {
            if (g.recording) try check(ht_weighted_gated_add_four(dst.ptr, values.ptr, weights.ptr, shared.ptr, shared_gate.ptr, gates.ptr, ci(width), ci(rows), g.stream));
            return;
        }
        if (streams == 4 and width >= 256) {
            const top = weights.len / rows;
            if (g.recording) try check(ht_weighted_gated_add_top(dst.ptr, values.ptr, weights.ptr, ci(top), shared.ptr, shared_gate.ptr, gates.ptr, ci(width), ci(rows), ci(streams), g.stream));
            return;
        }
        const mixed = g.tmp(shared.len);
        try g.weighted(mixed, values, weights, rows);
        try g.gatedAdd(mixed, shared, shared_gate, width, 1, 1, 1);
        try g.gatedAdd(dst, mixed, gates, width, streams, 1 / @as(f32, @floatFromInt(streams)), 2);
    }
    pub fn gatedAdd(g: *Graph, dst: Vec, x: Vec, gates: Vec, width: usize, streams: usize, factor: f32, gain: f32) !void {
        if (g.recording) try check(ht_gated_add(dst.ptr, x.ptr, gates.ptr, ci(width), ci(streams), ci(x.len / width), factor, gain, g.stream));
    }
    pub fn topkSoftmax(g: *Graph, x: Vec, ids: Vec, weights: Vec, k: usize, scale: f32) !void {
        const rows = ids.len / k;
        if (g.recording) try check(ht_topk_softmax(x.ptr, ids.ptr, weights.ptr, ci(x.len / rows), ci(k), ci(rows), scale, g.stream));
    }
    pub fn signedDotGate(g: *Graph, q: Vec, k: Vec, v: Vec, width: usize, streams: usize) !Vec {
        const out = g.tmp(q.len);
        if (g.recording) try check(ht_signed_dot_gate(q.ptr, k.ptr, v.ptr, out.ptr, ci(width), ci(streams), ci(v.len / width), g.stream));
        return out;
    }
    pub fn dilatedConv(g: *Graph, x: Vec, hist: Vec, w: []const f32, width: usize, taps: usize, dilation: usize, offset: usize) !Vec {
        const rows = x.len / width;
        const out = if (rows >= 16 and rows <= 65535) g.tmp(x.len) else x;
        if (g.recording) try check(ht_dilated_conv(x.ptr, out.ptr, hist.ptr, w.ptr, ci(width), ci(taps), ci(dilation), ci(rows), g.ctl.ptr, ci(offset), g.stream));
        return out;
    }
    pub fn scaleInPlace(g: *Graph, x: Vec, factor: f32) !void {
        if (g.recording) try check(wk_launch_scale_vec(x.ptr, factor, ci(x.len), g.stream));
    }
    pub fn silu(g: *Graph, x: Vec) !void {
        if (g.recording) try check(wk_launch_silu(x.ptr, ci(x.len), g.stream));
    }
    pub const SiluQ8 = struct { q: Vec, tail: Vec };
    /// 前段做 scaled SiLU 后直接量化成 q8_0 紧凑布局，供 projectedSigmoidMeanQ8 使用。
    pub fn scaledSiluQ8(g: *Graph, x: Vec, width: usize, split: usize, scale: f32) !SiluQ8 {
        std.debug.assert(split > 0 and split <= width and split % 32 == 0 and split <= 256 and x.len % width == 0);
        const rows = x.len / width;
        const qstride = std.mem.alignForward(usize, split + split / 16, 4);
        const q = g.tmp(rows * (qstride / 4));
        const tail = g.tmp(rows * (width - split));
        if (g.recording) try check(wk_launch_scaled_silu_q8(x.ptr, @ptrCast(q.ptr), tail.ptr, ci(width), ci(split), ci(qstride), scale, ci(rows), g.stream));
        return .{ .q = q, .tail = tail };
    }
    pub const NormQ8 = struct { xn: Vec, q: Vec };
    /// 4 流 2048 宽 RMSNorm 输出 f32 与 token 拼好的 q8_0 紧凑激活。
    pub fn streamNormQ8(g: *Graph, x: Vec, w: []const f32, d: usize, eps: f32) !NormQ8 {
        std.debug.assert(d == 2048 and w.len == 4 * d and x.len % (4 * d) == 0);
        const streams = 4;
        const tokens = x.len / (4 * d);
        const rows = tokens * streams;
        if (rows > 8) return error.InvalidBatch;
        const xn = g.tmp(x.len);
        const q = g.tmp(tokens * (8704 / 4));
        if (g.recording) try check(wk_stream_norm_q8(x.ptr, w.ptr, xn.ptr, @ptrCast(q.ptr), ci(streams), ci(8704), eps, ci(rows), g.stream));
        return .{ .xn = xn, .q = q };
    }
    /// 4 流 2048 宽：先对 res 做注入更新（dst += gain*sigmoid(gate*factor)*y），
    /// 再做 RMSNorm 与 q8_0 量化，省掉一次独立 gated_add 节点。
    pub fn streamNormQ8Inject(g: *Graph, res: Vec, y: Vec, gate: Vec, w: []const f32, streams: usize, eps: f32, factor: f32, gain: f32) !NormQ8 {
        std.debug.assert(streams == 4 and w.len == 4 * 2048 and res.len % (streams * 2048) == 0);
        const tokens = res.len / (streams * 2048);
        const rows = tokens * streams;
        std.debug.assert(rows <= 8 and y.len == tokens * 2048 and gate.len == rows);
        const xn = g.tmp(res.len);
        const q = g.tmp(tokens * (8704 / 4));
        if (g.recording) try check(wk_stream_norm_q8_inject(res.ptr, y.ptr, gate.ptr, w.ptr, xn.ptr, @ptrCast(q.ptr), ci(streams), ci(8704), eps, factor, gain, ci(rows), g.cur()));
        return .{ .xn = xn, .q = q };
    }
    /// 按固定步长把连续行切成前后两段（attention 的 q 与 gate），单节点完成。
    pub fn segmentPair(g: *Graph, x: Vec, stride: usize, n: usize) ![2]Vec {
        std.debug.assert(stride == 2 * n and x.len % stride == 0);
        const rows = x.len / stride;
        const seg_a = g.tmp(rows * n);
        const seg_b = g.tmp(rows * n);
        if (g.recording) try check(ht_split_interleaved(x.ptr, seg_a.ptr, seg_b.ptr, ci(stride), ci(n), ci(rows), g.cur()));
        return .{ seg_a, seg_b };
    }
    /// 直接消费上游写好的 q8_0 紧凑激活做单个 q8_0 投影；未启用重排时返回 null。
    pub fn projQ8PackedPretok(g: *Graph, m: b.Matrix, q: Vec, cols: usize, tokens: usize) !?Vec {
        if (tokens < 1 or tokens > 2 or m.cols != cols or cols < 256 or cols % 256 != 0) return null;
        const pk = g.q8PackedFor(m) orelse return null;
        const stride = std.mem.alignForward(usize, cols / 32 * 34, 8);
        std.debug.assert(q.len * 4 >= tokens * stride);
        const out = g.tmp(tokens * m.rows);
        if (g.recording) try check(wk_graph_q8_packed_pretok(@ptrCast(pk), @ptrCast(q.ptr), out.ptr, ci(cols), ci(m.rows), ci(stride), ci(tokens), g.cur()));
        return out;
    }
    /// 逐 head 128 维 RMSNorm 乘 sigmoid 门，并把结果量化成紧凑 q8_0。
    pub fn normMulSigmoidQ8(g: *Graph, x: Vec, gate: Vec, w: []const f32, width: usize, cols: usize, eps: f32) !Vec {
        std.debug.assert(width == w.len and x.len == gate.len and cols % 256 == 0 and x.len % cols == 0);
        const tokens = x.len / cols;
        const qstride = cols + cols / 16;
        const q = g.tmp(tokens * (qstride / 4));
        if (g.recording) try check(wk_norm_mul_sigmoid_q8(x.ptr, gate.ptr, w.ptr, ci(cols), ci(tokens), @ptrCast(q.ptr), eps, g.stream));
        return q;
    }
    /// SiLU(gate)*up 后直接量化成紧凑 q8_0，供共享专家 down 投影消费。
    pub fn swigluQ8(g: *Graph, gate: Vec, up: Vec, width: usize) !Vec {
        std.debug.assert(gate.len == up.len and gate.len % width == 0 and width % 32 == 0);
        const tokens = gate.len / width;
        const qstride = width + width / 16;
        const q = g.tmp(tokens * ((qstride + 3) / 4));
        if (g.recording) try check(wk_swiglu_q8(gate.ptr, up.ptr, @ptrCast(q.ptr), ci(width), ci(tokens), ci(qstride), g.cur()));
        return q;
    }
    /// verify 多行膨胀卷积：snap_all 时逐行（末行除外）写历史快照，否则只写第 0 行之后。
    pub fn dilatedConvVerify(g: *Graph, x: Vec, hist: Vec, before: Vec, before1: ?Vec, w: []const f32, width: usize, taps: usize, dil: usize, rows: usize, snap_all: bool) !void {
        std.debug.assert(rows >= 2 and x.len == rows * width and before.len >= hist.len);
        if (before1) |bptr| std.debug.assert(bptr.len >= hist.len);
        if (snap_all) std.debug.assert(before.len >= hist.len * (rows - 1));
        if (g.recording) try check(ht_dilated_conv_verify(x.ptr, hist.ptr, before.ptr, if (before1) |bptr| bptr.ptr else null, w.ptr, ci(width), ci(taps), ci(dil), ci(rows), g.ctl.ptr, ci(0), ci(@intFromBool(snap_all)), g.cur()));
    }
    pub const RouterGate = struct { logits: Vec, gate: Vec };
    /// 路由投影与 shared 专家标量门共用一次 f32 发射；形状或对齐不满足时返回 null 走旧路径。
    pub fn routerGate(g: *Graph, router: b.Matrix, gate: b.Matrix, x: Vec) !?RouterGate {
        const cols = router.cols;
        if (router.kind != .f32 or gate.kind != .f32 or gate.rows != 1 or gate.cols != cols or
            router.planes != 1 or gate.planes != 1 or cols == 0 or x.len % cols != 0) return null;
        const tokens = x.len / cols;
        if (tokens < 1 or tokens > 2 or cols < 256 or cols % 4 != 0 or router.rows < 64) return null;
        const rp = router.device orelse return null;
        const gp = gate.device orelse return null;
        if (((@intFromPtr(rp) | @intFromPtr(gp) | @intFromPtr(x.ptr)) & 15) != 0) return null;
        const logits = g.tmp(tokens * router.rows);
        const gout = g.tmp(tokens);
        if (g.recording) try check(wk_project_f32_router_gate(@ptrCast(@alignCast(rp)), @ptrCast(@alignCast(gp)), x.ptr, logits.ptr, gout.ptr, ci(cols), ci(router.rows), ci(tokens), g.stream));
        return RouterGate{ .logits = logits, .gate = gout };
    }
    pub fn scaledSiluSplit(g: *Graph, x: Vec, width: usize, split: usize, scale: f32) ![2]Vec {
        std.debug.assert(split > 0 and split <= width and x.len % width == 0);
        const rows = x.len / width;
        const inplace = rows == 1 or split == width;
        const active = if (inplace) x[0 .. rows * split] else g.tmp(rows * split);
        const tail = if (inplace) x[active.len..] else g.tmp(rows * (width - split));
        // 连续布局的尾段已在目标位置，设备只需处理激活部分。
        const stride = if (inplace) split else width;
        if (g.recording) try check(wk_launch_scaled_silu_split(x.ptr, active.ptr, if (inplace) null else tail.ptr, ci(stride), ci(split), scale, ci(rows), g.stream));
        return .{ active, tail };
    }
    pub fn l2(g: *Graph, x: Vec, width: usize, eps: f32) !void {
        if (g.recording) try check(wk_launch_l2norm(x.ptr, ci(x.len / width), ci(width), eps, g.stream));
    }
    pub fn l2Strided(g: *Graph, x: Vec, stride: usize, heads: usize, width: usize, eps: f32) !void {
        std.debug.assert(x.len % stride == 0 and heads * width <= stride);
        if (g.recording) try check(wk_launch_l2norm_strided(x.ptr, 0, ci(heads), ci(width), eps, ci(x.len / stride), ci(stride), g.stream));
    }
    pub fn mulSigmoid(g: *Graph, x: Vec, gate: Vec) !void {
        if (g.recording) try check(wk_launch_mul_sigmoid(x.ptr, gate.ptr, ci(x.len), g.stream));
    }
    pub fn decayRows(g: *Graph, alpha: Vec, beta: Vec, decay: []const f32, dt: []const f32) !Vec {
        const out = g.tmp(alpha.len);
        const n = ci(decay.len);
        if (g.recording) try check(wk_launch_gdn_gamma_rows(alpha.ptr, beta.ptr, decay.ptr, dt.ptr, out.ptr, n, ci(alpha.len / decay.len), n, n, n, g.stream));
        return out;
    }
    pub fn deltaRows(g: *Graph, state: Vec, q: Vec, k: Vec, v: Vec, gamma: Vec, beta: Vec, snap: ?Vec, dim: usize, nk: usize, nv: usize) !Vec {
        return g.deltaRowsStrided(state, q, k, v, gamma, beta, snap, dim, nk, nv, nk * dim, nv * dim);
    }
    pub fn deltaRowsStrided(g: *Graph, state: Vec, q: Vec, k: Vec, v: Vec, gamma: Vec, beta: Vec, snap: ?Vec, dim: usize, nk: usize, nv: usize, qk_stride: usize, v_stride: usize) !Vec {
        return g.deltaRowsStrided2(state, q, k, v, gamma, beta, snap, null, dim, nk, nv, qk_stride, v_stride);
    }
    pub fn deltaRowsStrided2(g: *Graph, state: Vec, q: Vec, k: Vec, v: Vec, gamma: Vec, beta: Vec, snap: ?Vec, snap1: ?Vec, dim: usize, nk: usize, nv: usize, qk_stride: usize, v_stride: usize) !Vec {
        return g.deltaRowsStridedImpl(state, q, k, v, gamma, beta, snap, snap1, dim, nk, nv, qk_stride, v_stride, false);
    }
    /// 投机验证：每行（末行除外）后都把状态矩阵快照写入 snap 的第 r 段。
    pub fn deltaRowsStridedSnaps(g: *Graph, state: Vec, q: Vec, k: Vec, v: Vec, gamma: Vec, beta: Vec, snap: Vec, dim: usize, nk: usize, nv: usize, qk_stride: usize, v_stride: usize) !Vec {
        const rows = gamma.len / nv;
        std.debug.assert(rows >= 2 and snap.len >= state.len * (rows - 1));
        return g.deltaRowsStridedImpl(state, q, k, v, gamma, beta, snap, null, dim, nk, nv, qk_stride, v_stride, true);
    }
    fn deltaRowsStridedImpl(g: *Graph, state: Vec, q: Vec, k: Vec, v: Vec, gamma: Vec, beta: Vec, snap: ?Vec, snap1: ?Vec, dim: usize, nk: usize, nv: usize, qk_stride: usize, v_stride: usize, snap_all: bool) !Vec {
        const rows = gamma.len / nv;
        std.debug.assert(rows > 0 and (rows - 1) * qk_stride + nk * dim <= @min(q.len, k.len) and (rows - 1) * v_stride + nv * dim <= v.len);
        const out = g.tmp(rows * nv * dim);
        if (snap) |s| std.debug.assert(s.len == state.len or (snap_all and s.len >= state.len * (rows - 1)));
        if (snap1) |s| std.debug.assert(s.len == state.len);
        if (g.recording) try check(ht_delta_rows(state.ptr, q.ptr, k.ptr, v.ptr, gamma.ptr, beta.ptr, out.ptr, if (snap) |s| s.ptr else null, if (snap1) |s| s.ptr else null, ci(@intFromBool(snap_all)), ci(dim), ci(nk), ci(nv), ci(rows), ci(qk_stride), ci(v_stride), g.cur()));
        return out;
    }
    pub fn ropePrefix(g: *Graph, x: Vec, width: usize, rd: usize, heads: usize, base: f32) !void {
        if (g.recording) try check(ht_rope_prefix(x.ptr, ci(width), ci(rd), ci(heads), ci(x.len / width / heads), g.ctl.ptr, base, g.stream));
    }
    pub fn poolKeys(g: *Graph, raw: Vec, pool: Vec, w: []const f32, ratio: usize, rd: usize, eps: f32, theta: f32, rows: usize) !void {
        const raw_cap = raw.len / w.len;
        if (g.recording) try check(ht_pool_keys(raw.ptr, pool.ptr, w.ptr, ci(w.len), ci(ratio), ci(raw_cap), ci(rd), eps, theta, g.ctl.ptr, ci(rows), g.stream));
    }
    pub fn selectPools(g: *Graph, q: Vec, pool: Vec, width: usize, heads: usize, ratio: usize, keep: usize, pools: usize, pos_override: ?F) !Vec {
        const n = q.len / width / heads;
        const cap = pool.len / width;
        std.debug.assert(pools <= cap);
        const ids = g.tmp(n * keep);
        const mark = g.cursor;
        defer { if (!g.keep_temps) g.cursor = mark; }
        // 按会话容量预留临时区，避免前缀每变长一批就要扩容并保留旧分配。
        const scores = g.tmp(n * cap);
        const size = ht_pool_workspace(ci(cap), ci(keep), ci(n));
        const work = if (size > 0) g.tmp(size).ptr else null;
        const pos_ptr: F = pos_override orelse g.ctl.ptr;
        if (g.recording) try check(ht_select_pools(q.ptr, pool.ptr, scores.ptr, ids.ptr, ci(width), ci(heads), ci(ratio), ci(@max(1, pools)), ci(keep), pos_ptr, ci(n), work, g.dense, g.stream));
        return ids;
    }
    pub fn indexedAttention(g: *Graph, q: Vec, gate: Vec, k: Vec, v: Vec, ids: Vec, h: usize, kv: usize, hd: usize, ratio: usize, budget: usize, kind: c_int, pos_override: ?F) !Vec {
        const out = g.tmp(q.len);
        const rows = q.len / h / hd;
        // 大批查询已有足够多的块；扩展分片可少写、少读每片的输出和归一化统计量。
        const slice: usize = if (rows >= 128 and kind == 0 and hd == 256 and ratio == 4 and h % kv == 0 and (h / kv) % 4 == 0) 512 else 64;
        // tensor-core 内核（16 头 × 2 KV）一个块只处理 1 行，分片数按行数取：总块数落在 150~700 之间最快
        // （每 SM 驻留 2 块，约 1~3 波；再多的分片只会多写 partial 与多跑归并）。
        // q8_0 KV 在 attn.cu 中解码进同一 fp16 瓦片，因此大批量查询也走这条路径；
        // 单行 decode 保持原 generic 分片，避免改变既有的 q8 decode 行为。
        const mma = (kind == 0 or (kind == 1 and rows >= 128)) and hd == 256 and kv > 0 and h % kv == 0 and kernelComputeCapability() >= 800;
        const regular_splits: usize = if (ids.len == 0)
            if (mma and ratio == 1) @min(@as(usize, 24), @max(@as(usize, 2), 768 / rows)) else 1
        else if (mma and ratio == 4)
            @min(@as(usize, 33), @max(@as(usize, 2), 768 / rows))
        else
            @max(2, std.math.divCeil(usize, budget + ratio - 1, slice) catch unreachable);
        const splits = if (mma and g.short_attention_splits != 0 and rows >= 32 and budget <= 256 and ratio == 1 and ids.len == 0)
            @min(regular_splits, g.short_attention_splits)
        else
            regular_splits;
        const partial = if (splits > 1) g.tmp(rows * h * splits * (hd + 2)).ptr else null;
        const pos_ptr: F = pos_override orelse g.ctl.ptr;
        if (g.recording) try check(ht_indexed_causal(q.ptr, gate.ptr, k.ptr, v.ptr, out.ptr, if (ids.len != 0) ids.ptr else null, pos_ptr, ci(h), ci(kv), ci(hd), ci(ratio), ci(budget), kind, ci(rows), partial, ci(splits), g.stream));
        return out;
    }
    pub fn causalAttention(g: *Graph, q: Vec, gate: Vec, k: Vec, v: Vec, h: usize, kv: usize, hd: usize, kind: c_int) !Vec {
        const out = g.tmp(q.len);
        if (g.recording) try check(wk_launch_attn_chunk_dyn(q.ptr, gate.ptr, k.ptr, v.ptr, out.ptr, g.ctl.ptr, ci(q.len / h / hd), ci(h), ci(h / kv), ci(hd), ci(kv * hd), 1 / @sqrt(@as(f32, @floatFromInt(hd))), kind, g.stream));
        return out;
    }
    pub fn mixWeights(g: *Graph, out: Vec, x: Vec, w: []const f32, tokens: usize) !void {
        const dw = weight(w);
        if (g.recording) try check(wk_graph_weighted(x.ptr, out.ptr, dw, ci(out.len / tokens), ci(w.len), ci(tokens), 0, g.stream));
    }
    pub fn softcap(g: *Graph, x: Vec, cap: f32) !void {
        if (g.recording) try check(wk_graph_softcap(x.ptr, ci(x.len), cap, g.stream));
    }
    pub fn store(g: *Graph, x: Vec, dst: Vec, rb: usize, kind: c_int, cap: usize, tokens: usize) !void {
        if (g.recording) try check(wk_graph_store(x.ptr, dst.ptr, g.ctl.ptr, ci(x.len / tokens), ci(rb), kind, ci(cap), ci(tokens), g.stream));
    }
    pub fn relative(g: *Graph, k: Vec, v: Vec, q: Vec, rel: Vec, sink: Vec, gate: Vec, bias: []const f32, cap: usize, h: usize, kv: usize, hd: usize, rd: usize, kind: c_int, slots: usize, tokens: usize) !Vec {
        const out = g.tmp(tokens * h * hd);
        // 同一小块内的 16 个查询，其因果窗口的并集最多比单行多 15 个位置。
        const span = cap + @as(usize, if (kind == 0 and hd == 128 and rd == 16 and tokens >= 16) 15 else 0);
        const p = g.tmp(tokens * h * ((span + 31) / 32) * (hd + 2));
        const w = weight(bias);
        if (g.recording) try check(wk_graph_relative(k.ptr, v.ptr, q.ptr, rel.ptr, sink.ptr, gate.ptr, w, out.ptr, p.ptr, g.ctl.ptr, ci(cap), ci(h), ci(kv), ci(hd), ci(rd), ci(bias.len / rd), kind, ci(slots), ci(tokens), g.stream));
        return out;
    }
    pub fn sample(g: *Graph, x: Vec, greedy: bool, plain_temperature: bool) !void {
        if (g.recording) {
            if (greedy) {
                try g.argmax(x, g.field("token_out"));
            } else if (plain_temperature) {
                try check(wk_launch_sample_plain(x.ptr, ci(x.len), g.ctl.ptr, g.sample_work, g.stream));
            } else {
                try check(wk_launch_sample(x.ptr, ci(x.len), g.ctl.ptr, g.sample_work, g.stream));
            }
        }
    }
    pub fn selectRow(g: *Graph, out: Vec, rows: Vec, index: Vec) !void {
        if (g.recording) try check(wk_graph_select_row(out.ptr, rows.ptr, index.ptr, ci(out.len), g.stream));
    }
    pub fn verifyRows(g: *Graph, logits: Vec, chain: Vec, eos: u32, accepted: Vec, row: Vec, greedy: bool) !void {
        const tokens = chain.len + 1;
        const vocab = logits.len / tokens;
        const samples = g.tmp(tokens);
        const states = if (greedy) null else g.tmp(2 * tokens);
        const rng = g.field("rng_lo").ptr[0..2];
        if (states) |saved| {
            for (0..tokens) |t| {
                try g.sample(logits[t * vocab ..][0..vocab], false, false);
                try g.copy(samples[t..][0..1], g.field("token_out"));
                try g.copy(rng, g.field("rng_out_lo").ptr[0..2]);
                try g.copy(saved[t * 2 ..][0..2], rng);
            }
        } else if (g.recording) try check(wk_launch_argmax_batch(logits.ptr, ci(vocab), ci(tokens), samples.ptr, g.stream));
        if (g.recording) try check(wk_graph_verify_rows(chain.ptr, samples.ptr, ci(chain.len), @intCast(eos), accepted.ptr, row.ptr, g.field("token_out").ptr, g.stream));
        // 下一轮从首个失配行或奖励行继续，丢弃后续行的随机数消耗。
        if (states) |saved| try g.selectRow(rng, saved, row);
    }
    pub fn argmaxRows(g: *Graph, x: Vec, width: usize, out: Vec) !void {
        std.debug.assert(width > 0 and x.len == width * out.len);
        if (width <= 2048) {
            if (g.recording) try check(wk_launch_argmax_batch(x.ptr, ci(width), ci(out.len), out.ptr, g.stream));
            return;
        }
        const mark = g.cursor;
        defer { if (!g.keep_temps) g.cursor = mark; }
        // 各行在同一流上顺序提交，一份部分最大值与下标缓冲可供所有行复用。
        const work = g.tmp(1024);
        if (g.recording) for (0..out.len) |r| {
            try check(wk_launch_argmax_buffered(x[r * width ..].ptr, ci(width), out[r..].ptr, work.ptr, ci(work.len), g.stream));
        };
    }
    pub fn argmax(g: *Graph, x: Vec, out: Vec) !void {
        if (g.recording) try check(wk_launch_argmax_batch(x.ptr, ci(x.len), 1, out.ptr, g.stream));
    }
    pub fn field(g: *Graph, comptime name: []const u8) Vec {
        return g.ctl[@offsetOf(b.GraphCtl, name) / 4 ..][0..1];
    }
    pub fn swiglu(g: *Graph, x: Vec, up: Vec) !void {
        if (g.recording) try check(wk_launch_swiglu(x.ptr, up.ptr, ci(x.len), g.stream));
    }
    /// 融合 gate/up（每行 [gate, up] 相邻）的 SwiGLU：返回 rows × split 的门控结果。
    pub fn swigluSplit(g: *Graph, x: Vec, width: usize, split: usize) !Vec {
        std.debug.assert(width == 2 * split and split > 0 and x.len % width == 0);
        const rows = x.len / width;
        const out = g.tmp(rows * split);
        if (g.recording) try check(wk_launch_swiglu_split(x.ptr, out.ptr, ci(rows), ci(width), ci(split), g.stream));
        return out;
    }
    pub fn rope(g: *Graph, x: Vec, w: []const f32, hd: usize, tokens: usize, offset: usize, base: f32, eps: f32) !void {
        const dw = weight(w);
        if (g.recording) try check(wk_graph_rope(x.ptr, dw, ci(hd), ci(x.len / hd / tokens), ci(tokens), g.ctl.ptr, ci(offset), base, eps, g.stream));
    }
    pub fn scatter(g: *Graph, x: Vec, dst: Vec, width: usize) !void {
        if (g.recording) try check(wk_graph_scatter(x.ptr, dst.ptr, g.ctl.ptr, ci(width), ci(x.len), g.stream));
    }
    pub fn blockAttention(g: *Graph, q: Vec, k: Vec, v: Vec, ck: Vec, cv: Vec, cap: usize, window: usize, h: usize, kv: usize, hd: usize) !Vec {
        const out = g.tmp(q.len);
        const rows = q.len / (h * hd);
        const scores = g.tmp(rows * h * (cap + rows));
        if (g.recording) try check(wk_graph_block_attn(q.ptr, k.ptr, v.ptr, ck.ptr, cv.ptr, out.ptr, scores.ptr, g.ctl.ptr, ci(cap), ci(window), ci(rows), ci(h), ci(kv), ci(hd), g.stream));
        return out;
    }
    pub fn gatedState(g: *Graph, x: Vec, j: Vec, w: []const f32) !void {
        const dw = weight(w);
        if (g.recording) try check(wk_graph_gated_state(x.ptr, j.ptr, dw, ci(x.len), g.stream));
    }
    pub fn verifyEnd(g: *Graph, count: Vec, chain: Vec, out: Vec, eos: u32) !void {
        if (g.recording) try check(wk_graph_verify_end(g.handle, count.ptr, chain.ptr, ci(chain.len), out.ptr, g.field("token_out").ptr, @intCast(eos), g.stream));
    }
};
extern fn wk_graph_advance(F, P) c_int;
extern fn wk_graph_load_id(F, F, F, P) c_int;
pub fn advance(g: *Graph, field: Vec) !void {
    if (g.recording) try check(wk_graph_advance(field.ptr, g.stream));
}
pub fn loadId(g: *Graph, table: Vec, at: Vec, out: Vec) !void {
    if (g.recording) try check(wk_graph_load_id(table.ptr, at.ptr, out.ptr, g.stream));
}

test "重放后设备路由、专家缩放、短卷积与门控读取新输入和旧历史" {
    if (!@import("build_options").cuda_linked) return;
    const a = std.testing.allocator;
    var g = try Graph.init(a);
    defer g.deinit();
    const Case = struct {
        x: Vec,
        scores: Vec,
        ids: Vec,
        up: Vec,
        down: Vec,
        hist: Vec,
        bias_device: Vec,
        up_device: Vec,
        down_device: Vec,
        conv_device: Vec,
        const bias = [_]f32{ 0.1, -0.25, 0.05 };
        const us = [_]f32{ 1, 2, 3 };
        const ds = [_]f32{ 2, 1, 3 };
        const weights = [_]f32{ 1, 2, 3, 4, 2, 1, 3, 5 };
        fn record(c: *@This(), graph: *Graph) !void {
            try graph.route(c.scores, c.bias_device, c.ids, c.down, c.up_device, c.down_device, c.up, 8, 1);
            try graph.conv(c.x, c.hist, c.conv_device, null, 4, 1);
            try graph.update(c.x, c.up, c.up, c.down);
        }
    };
    var c = Case{ .x = try g.alloc(2), .scores = try g.alloc(3), .ids = try g.alloc(2), .up = try g.alloc(2), .down = try g.alloc(2), .hist = try g.alloc(6), .bias_device = try g.upload(std.mem.asBytes(&Case.bias)), .up_device = try g.upload(std.mem.asBytes(&Case.us)), .down_device = try g.upload(std.mem.asBytes(&Case.ds)), .conv_device = try g.upload(std.mem.asBytes(&Case.weights)) };
    try g.clear(c.hist);
    var hist: [6]f32 = @splat(0);
    var slot: Slot = .{};
    for ([_][3]f32{ .{ 1, -2, 0 }, .{ -3, 1, 2 } }) |scores| {
        var input = [_]f32{ scores[0], scores[1] };
        try g.put(c.x, std.mem.asBytes(&input));
        try g.put(c.scores, std.mem.asBytes(&scores));
        try g.run(&slot, &c, Case.record);
        var got: [2]f32 = undefined;
        var indices: [2]c_int = undefined;
        try g.get(std.mem.asBytes(&got), c.x);
        try g.get(std.mem.asBytes(&indices), c.ids);
        var sc = scores;
        var ids: [2]c_int = undefined;
        var down: [2]f32 = undefined;
        var up: [2]f32 = undefined;
        b.host_ops.wk_host_sigmoid_topk(&sc, &Case.bias, 3, 2, &ids, &down, 8);
        try std.testing.expectEqualSlices(c_int, &ids, &indices);
        for (ids, 0..) |id, i| {
            up[i] = Case.us[@intCast(id)];
            down[i] *= Case.ds[@intCast(id)];
        }
        b.host_ops.wk_host_residual_short_conv(&input, &hist, &Case.weights, null, 2, 4, 1);
        b.host_ops.wk_host_tanh_gated_update(&input, &up, &up, &down, 2);
        for (input, got) |want, v| try std.testing.expectApproxEqAbs(want, v, 2e-6);
    }
}

test "条件图分别处理首项失配、全部接受和草稿 EOS" {
    if (!@import("build_options").cuda_linked) return;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const Case = struct {
        samples: Vec,
        ids: Vec,
        out: Vec,
        count: Vec,
        fn record(c: *@This(), graph: *Graph) !void {
            try loadId(graph, c.samples, c.count, graph.field("token_out"));
            try graph.verifyEnd(c.count, c.ids, c.out, 9);
        }
    };
    var c = Case{ .samples = try g.alloc(3), .ids = try g.alloc(2), .out = try g.alloc(2), .count = try g.alloc(1) };
    var slot = Slot{ .loop = true };
    for ([_][3]u32{ .{ 3, 4, 5 }, .{ 1, 2, 7 }, .{ 1, 9, 8 } }, [_][2]u32{ .{ 1, 2 }, .{ 1, 2 }, .{ 1, 9 } }, [_]u32{ 0, 2, 2 }, [_]u32{ 3, 7, 9 }) |samples, ids, want, token| {
        try g.put(c.samples, std.mem.asBytes(&samples));
        try g.put(c.ids, std.mem.asBytes(&ids));
        try g.clear(c.count);
        try g.run(&slot, &c, Case.record);
        var got: u32 = 0;
        try g.get(std.mem.asBytes(&got), c.count);
        try std.testing.expectEqual(want, got);
        try g.get(std.mem.asBytes(&got), g.field("token_out"));
        try std.testing.expectEqual(token, got);
    }
}

test "图内按头归一化、相对偏置与环形位置按 CPU 参照重放" {
    if (!@import("build_options").cuda_linked) return;
    const a = std.testing.allocator;
    var g = try Graph.init(a);
    defer g.deinit();
    const Case = struct {
        input: Vec,
        k: Vec,
        v: Vec,
        cachek: Vec,
        cachev: Vec,
        out: Vec,
        bias_device: Vec,
        const heads = 2;
        const hd = 16;
        const rd = 2;
        const cap = 3;
        const rb = hd * 2;
        const bias = [_]f32{ 0.35, -0.2, 0.4, 0.7 };
        fn record(c: *@This(), graph: *Graph) !void {
            try graph.clip(c.input[0 .. heads * hd], null, hd, 0.8, 0.2, 1, 1);
            try graph.store(c.k, c.cachek, rb, 0, cap, 1);
            try graph.store(c.v, c.cachev, rb, 0, cap, 1);
            try graph.copy(c.out, try graph.relative(c.cachek, c.cachev, c.input[0 .. heads * hd], c.input[heads * hd ..][0 .. heads * rd], c.input[heads * (hd + rd) ..][0..heads], c.input[heads * (hd + rd + 1) ..], c.bias_device, cap, heads, 1, hd, rd, 0, cap, 1));
            try advance(graph, graph.field("pos"));
        }
    };
    const n = Case.hd * Case.heads;
    const packed_len = 2 * n + Case.heads * (Case.rd + 1);
    var c = Case{ .input = try g.alloc(packed_len), .k = try g.alloc(Case.hd), .v = try g.alloc(Case.hd), .cachek = try g.alloc(Case.cap * Case.rb / 4), .cachev = try g.alloc(Case.cap * Case.rb / 4), .out = try g.alloc(n), .bias_device = try g.upload(std.mem.asBytes(&Case.bias)) };
    try g.clear(g.ctl);
    var keys: [Case.cap * Case.rb]u8 = undefined;
    var values: [keys.len]u8 = undefined;
    var slot: Slot = .{};
    for (0..7) |pos| {
        var input: [packed_len]f32 = undefined;
        for (&input, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(pos * 11 + i)) * 0.13);
        var k: [Case.hd]f32 = undefined;
        var v: [Case.hd]f32 = undefined;
        for (&k, &v, 0..) |*key, *value, j| {
            key.* = input[j];
            value.* = input[j + 7];
        }
        try g.put(c.input, std.mem.asBytes(&input));
        try g.put(c.k, std.mem.asBytes(&k));
        try g.put(c.v, std.mem.asBytes(&v));
        try g.run(&slot, &c, Case.record);
        const at = (pos % Case.cap) * Case.rb;
        b.host_ops.storeKV(.f16, keys[at..][0..Case.rb], &k);
        b.host_ops.storeKV(.f16, values[at..][0..Case.rb], &v);
        b.host_ops.wk_host_clip_head_norm(&input, null, Case.hd, Case.heads, 0.8, 1 + 0.2 * @log(@as(f32, @floatFromInt(pos + 1))));
        var expected: [n]f32 = undefined;
        var actual: [n]f32 = undefined;
        try b.host_ops.relativeAttention(a, pos, Case.cap, .f16, Case.rb, Case.hd, &keys, &values, .{ .q = input[0..n], .rel = input[n..][0..4], .sink = input[n + 4 ..][0..2], .gate = input[n + 6 ..], .bias = &Case.bias, .kv = 1, .out = &expected });
        try g.get(std.mem.asBytes(&actual), c.out);
        for (expected, actual) |want, got| try std.testing.expectApproxEqAbs(want, got, 2e-6);
    }
}

test "残差混合与草稿块的旋转、双向注意力和 Markov 输出对拍" {
    if (!@import("build_options").cuda_linked) return;
    const ops = b.host_ops;
    const Case = struct {
        states: Vec,
        mixed: Vec,
        q: Vec,
        k: Vec,
        v: Vec,
        ck: Vec,
        cv: Vec,
        att: Vec,
        state: Vec,
        joint: Vec,
        query_device: Vec,
        normal_device: Vec,
        bias_device: Vec,
        const query = [_]f32{ 0.1, 0.5, -0.2, 0.9 };
        const normal = [_]f32{ 1, 0.3, -0.5, 1.3 };
        const bias = [_]f32{ 0.3, 0.8, -0.1, -0.2, 0.4, 0.1 };
        fn record(c: *@This(), g: *Graph) !void {
            try g.copy(c.mixed, try g.mix(&.{ c.states[0..4], c.states[4..8], c.states[8..12] }, c.query_device, 4, 1));
            try g.rope(c.q, c.normal_device, 4, 1, 1, 10000, 1e-5);
            try g.copy(c.att, try g.blockAttention(c.q, c.k, c.v, c.ck, c.cv, 4, 2, 2, 1, 4));
            try g.gatedState(c.state, c.joint, c.bias_device);
        }
    };
    const input = [_]f32{ 1, -0.2, 0.3, 0.6, 0.7, 1.3, 0.4, -0.1, 0.1, -0.3, -0.7, 0.4, -0.7, 0.4, -1.3, 2 };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const x = try g.upload(std.mem.asBytes(&input));
    var c = Case{ .states = x[0..12], .mixed = try g.alloc(4), .q = try g.alloc(16), .k = x[0..8], .v = x[8..], .ck = x, .cv = x, .att = try g.alloc(16), .state = try g.alloc(2), .joint = try g.alloc(6), .query_device = try g.upload(std.mem.asBytes(&Case.query)), .normal_device = try g.upload(std.mem.asBytes(&Case.normal)), .bias_device = try g.upload(std.mem.asBytes(&Case.bias)) };
    var slot: Slot = .{};
    for ([_]u32{ 0, 3 }) |pos| {
        var q = input;
        var state = [_]f32{ 0.2, -1 };
        var joint = [_]f32{ -0.3, 0.1, 0.3, 0.2, 0.6, -0.4 };
        try g.put(g.field("pos"), std.mem.asBytes(&pos));
        try g.put(c.q, std.mem.asBytes(&q));
        try g.put(c.state, std.mem.asBytes(&state));
        try g.put(c.joint, std.mem.asBytes(&joint));
        try g.run(&slot, &c, Case.record);
        var mixed: [4]f32 = undefined;
        var scores: [8]f32 = undefined;
        const states = [_][*]const f32{ &input, input[4..].ptr, input[8..].ptr };
        ops.wk_host_softmax_mix(&mixed, &states, 3, &Case.query, 4, &scores);
        var got: [16]f32 = undefined;
        try g.get(std.mem.sliceAsBytes(got[0..4]), c.mixed);
        for (mixed, got[0..4]) |want, v| try std.testing.expectApproxEqAbs(want, v, 1e-6);
        for (0..4) |h| ops.wk_host_rms_norm(q[h * 4 ..].ptr, q[h * 4 ..].ptr, &Case.normal, 4, 1e-5);
        ops.wk_host_rope_neox(&q, 4, 4, @intCast(pos + 1), 10000);
        const start = pos -| 1;
        var expected: [16]f32 = undefined;
        for (0..2) |r| ops.wk_host_block_attention(expected[r * 8 ..].ptr, q[r * 8 ..].ptr, input[start * 4 ..].ptr, input[start * 4 ..].ptr, @intCast(pos - start), &input, input[8..].ptr, 2, 2, 1, 4, &scores);
        try g.get(std.mem.asBytes(&got), c.att);
        for (expected, got) |want, v| try std.testing.expectApproxEqAbs(want, v, 2e-6);
        ops.wk_host_gated_state(&state, &joint, &Case.bias, 2);
        try g.get(std.mem.sliceAsBytes(got[0..2]), c.state);
        for (state, got[0..2]) |want, v| try std.testing.expectApproxEqAbs(want, v, 1e-6);
        try g.get(std.mem.sliceAsBytes(got[0..6]), c.joint);
        for (joint, got[0..6]) |want, v| try std.testing.expectApproxEqAbs(want, v, 1e-6);
    }
}

test "加载半精度向量时设备展开尾块并保留原始长度" {
    if (!@import("build_options").cuda_linked) return;
    const gguf = @import("../../gguf.zig");
    var ctx = try b.MatvecContext.init(std.testing.allocator, std.testing.io, .cuda, 1, 64, 64);
    defer ctx.deinit();
    const values = [_]f32{ 1.5, -2.25, 0, 0.125, -16 };
    for ([_]gguf.TensorType{ .f16, .bf16 }) |kind| {
        var bytes: [values.len]u16 = undefined;
        for (values, 0..) |x, i| bytes[i] = if (kind == .f16) @bitCast(@as(f16, @floatCast(x))) else @truncate(@as(u32, @bitCast(x)) >> 16);
        const device = try ctx.cuda.loadVector(std.mem.asBytes(&bytes), kind, values.len);
        var result: [values.len]f32 = undefined;
        try ctx.get(&result, .{ .ptr = @constCast(device.ptr), .len = device.len });
        try std.testing.expectEqualSlices(f32, &values, &result);
    }
}

test "BatchK 的投影、残差查询、短卷积和跨滑窗注意力匹配逐行图" {
    if (!@import("build_options").cuda_linked) return;
    const Case = struct {
        const width = 32;
        const batch = 7;
        const cap = 3;
        const slots = cap + batch - 1;
        const stride = 2 * width + 3;
        x: Vec,
        pair: Vec,
        matrix: b.Matrix,
        mix_query: Vec,
        conv_weight: Vec,
        history: Vec,
        bias: Vec,
        key: Vec,
        value: Vec,
        mixed: Vec,
        attention: Vec,
        feature_mix: Vec,
        batch_mode: bool,
        fn record(c: *@This(), g: *Graph) !void {
            const n: usize = if (c.batch_mode) batch else 1;
            var start: usize = 0;
            while (start < batch) : (start += n) {
                const mark = g.cursor;
                const x = c.x[start * width ..][0 .. n * width];
                const y = try g.proj(c.matrix, x, width);
                try g.conv(y, c.history, c.conv_weight, null, 4, 1);
                const mixed = try g.mix(&.{ x, y }, c.mix_query, width, n);
                for (0..2) |q| try g.copy(c.mixed[(q * batch + start) * width ..][0..y.len], mixed[q * y.len ..][0..y.len]);
                try g.mixWeights(c.feature_mix[start * width ..][0..y.len], c.pair[start * 2 * width ..][0 .. 2 * y.len], c.bias[0..2], n);
                const input = c.pair[start * stride ..];
                const rel = g.tmp(n * 2);
                const sink = g.tmp(n);
                const gate = g.tmp(n * width);
                try g.copyRows(rel, 2, input[width..], stride, 2, n);
                try g.copyRows(sink, 1, input[width + 2 ..], stride, 1, n);
                try g.copyRows(gate, width, input[width + 3 ..], stride, width, n);
                try g.store(x, c.key, width * 2, 0, slots, n);
                try g.store(y, c.value, width * 2, 0, slots, n);
                const out = try g.relative(c.key, c.value, y, rel, sink, gate, c.bias, cap, 1, 1, width, 2, 0, slots, n);
                try g.copy(c.attention[start * width ..][0..y.len], out);
                for (0..n) |_| try advance(g, g.field("pos"));
                if (!g.keep_temps) g.cursor = mark;
            }
        }
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const n = Case.width * Case.batch;
    var a: [n]f32 = undefined;
    for (&a, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.031);
    var w: [Case.width * 34]u8 = undefined;
    for (0..Case.width) |r| {
        const block = w[r * 34 ..][0..34];
        @memcpy(block[0..2], &[_]u8{ 0, 0x20 });
        for (block[2..], 0..) |*v, i| v.* = @truncate(i * 5 + r);
    }
    var packed_input: [Case.stride * Case.batch]f32 = undefined;
    for (&packed_input, 0..) |*v, i| v.* = a[i % n];
    var c = Case{ .matrix = .{ .kind = .q8_0, .bytes = &w, .cols = Case.width, .rows = Case.width, .planes = 1, .device = @ptrCast((try g.upload(&w)).ptr) }, .x = try g.upload(std.mem.asBytes(&a)), .pair = try g.upload(std.mem.asBytes(&packed_input)), .bias = try g.upload(std.mem.sliceAsBytes(a[0..4])), .mix_query = try g.upload(std.mem.sliceAsBytes(a[0 .. 2 * Case.width])), .conv_weight = try g.upload(std.mem.sliceAsBytes(a[0 .. 4 * Case.width])), .history = try g.alloc(3 * Case.width), .key = try g.alloc(Case.slots * Case.width / 2), .value = try g.alloc(Case.slots * Case.width / 2), .mixed = try g.alloc(2 * n), .attention = try g.alloc(n), .feature_mix = try g.alloc(n), .batch_mode = false };
    var reference: [4 * n]f32 = undefined;
    for ([_]bool{ false, true }) |batch_mode| {
        c.batch_mode = batch_mode;
        try g.clear(g.ctl);
        try g.clear(c.history);
        var slot: Slot = .{};
        try g.run(&slot, &c, Case.record);
        try g.run(&slot, &c, Case.record);
        var actual: [4 * n]f32 = undefined;
        try g.get(std.mem.sliceAsBytes(actual[0 .. 2 * n]), c.mixed);
        try g.get(std.mem.sliceAsBytes(actual[2 * n .. 3 * n]), c.attention);
        try g.get(std.mem.sliceAsBytes(actual[3 * n ..]), c.feature_mix);
        if (batch_mode) {
            for (actual, reference) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-4);
        } else reference = actual;
    }
}

test "宽 Q8_0 批量投影与标量点积一致，覆盖 K 的余块和 token 尾块" {
    if (!@import("build_options").cuda_linked) return;
    try checkQ8Rows(260, 9, 35);
    try checkQ8Rows(272, 9, 43);
    try checkQ8Rows(260, 9, 43);
    try checkQ8Rows(7, 65, 43);
    try checkQ8Rows(7, 257, 43);
    try checkQ8Rows(7, 9, 1025);
}

fn checkQ8Rows(comptime rows: usize, comptime blocks: usize, comptime tokens: usize) !void {
    const cols = blocks * 32;
    var weights: [rows * blocks * 34]u8 = undefined;
    var input: [tokens * cols]f32 = undefined;
    for (0..rows * blocks) |i| {
        const w = weights[i * 34 ..][0..34];
        const scale: f16 = @floatFromInt(1 + i % 5);
        std.mem.writeInt(u16, w[0..2], @bitCast(scale), .little);
        for (w[2..], 0..) |*v, j| v.* = @bitCast(@as(i8, @intCast((i * 7 + j * 11) % 31)) - 15);
    }
    for (&input, 0..) |*x, i| {
        const scale: f32 = @floatFromInt(1 + (i / 32) % 4);
        const q: i32 = if (i % 32 == 0) 127 else @as(i32, @intCast((i * 13) % 121)) - 60;
        x.* = scale * @as(f32, @floatFromInt(q));
    }
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const w = try g.upload(&weights);
    const x = try g.upload(std.mem.asBytes(&input));
    const out = try g.alloc(rows * tokens);
    const scratch = try g.alloc(input.len + 64);
    try check(wk_graph_matvec_rows(@ptrCast(w.ptr), x.ptr, out.ptr, cols, rows, @backingInt(@import("../../gguf.zig").TensorType.q8_0), scratch.ptr, tokens, g.stream));
    const single = try g.alloc(rows - 1);
    try check(wk_graph_matvec(@ptrCast(w.ptr), x.ptr, single.ptr, cols, rows - 1, @backingInt(@import("../../gguf.zig").TensorType.q8_0), scratch.ptr, g.stream));
    var decoded: [rows - 1]f32 = undefined;
    try g.get(std.mem.asBytes(&decoded), single);
    var result: [tokens * rows]f32 = undefined;
    try g.get(std.mem.asBytes(&result), out);
    for (0..tokens) |t| for (0..rows) |r| {
        var expected: f32 = 0;
        for (0..blocks) |k| {
            const wb = weights[(r * blocks + k) * 34 ..][0..34];
            const dw: f16 = @bitCast(std.mem.readInt(u16, wb[0..2], .little));
            for (wb[2..], input[t * cols + k * 32 ..][0..32]) |q, v| expected += @as(f32, dw) * @as(f32, @floatFromInt(@as(i8, @bitCast(q)))) * v;
        }
        if (t == 0 and r < decoded.len) try std.testing.expectEqual(expected, decoded[r]);
        try std.testing.expectEqual(expected, result[t * rows + r]);
    };
}

test "NVFP4 专家分组与标量点积一致，重用缓冲覆盖稀疏专家及不满八行的尾块" {
    if (!@import("build_options").cuda_linked or kernelComputeCapability() < 800) return;
    try checkGroupedNvfp4(8);
    try checkGroupedNvfp4(72);
    try checkGroupedNvfp4(184);
}

fn checkGroupedNvfp4(comptime count: usize) !void {
    const rows = 64;
    const cols = 320;
    const experts = 11;
    const nvfp4 = @backingInt(@import("../../gguf.zig").TensorType.nvfp4);
    const stride = rows * (cols / 64) * 36;
    var weights: [experts * stride]u8 = undefined;
    const scales = [_]u8{ 0, 3, 55, 63, 127 };
    for (0..weights.len / 36) |bidx| {
        const w = weights[bidx * 36 ..][0..36];
        for (0..4) |j| w[j] = scales[(bidx + j) % scales.len];
        for (w[4..], 0..) |*v, j| v.* = @truncate((j + bidx) * 139);
    }
    var input: [count * cols]f32 = undefined;
    for (&input, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + i / cols) % 65)) - 32)) / 16;
    // 两个指数相距很远的非零值触发 TF32 回退，其余行验证 F16 的指数恢复。
    input[0] = 0x1p-40;
    if (count > 17) input[17 * cols + 1] = 0x1p-40;
    for (input[cols .. 2 * cols]) |*v| v.* *= 0x1p20;
    for (input[2 * cols .. 3 * cols]) |*v| v.* *= 0x1p-20;
    @memset(input[3 * cols .. 4 * cols], 0);
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const w = try g.upload(&weights);
    const x = try g.upload(std.mem.asBytes(&input));
    const ids = try g.alloc(count);
    const out = try g.alloc(count * rows);
    const work = try g.alloc(@intCast(wk_expert_tile_ints(count, experts, nvfp4)));
    const packed_x = try g.alloc(input.len / 2 + count);
    for ([_]usize{ 1, 8 }) |repeat| {
        var route: [count]i32 = undefined;
        for (&route, 0..) |*v, i| v.* = @intCast(if (repeat == 1 and i % 2 == 0) 1 else (i * 7 + i / 8) % (experts - 1));
        try g.put(ids, std.mem.asBytes(&route));
        if (count == 8) {
            try check(wk_graph_indexed(@ptrCast(w.ptr), stride, x.ptr, packed_x.ptr, out.ptr, cols, rows, nvfp4, ids.ptr, count, ci(repeat), g.stream));
        } else {
            try check(wk_grouped_experts(@ptrCast(w.ptr), stride, x.ptr, out.ptr, cols, rows, ids.ptr, count, ci(repeat), experts, nvfp4, packed_x.ptr, work.ptr, g.stream));
        }
        var got: [count * rows]f32 = undefined;
        try g.get(std.mem.asBytes(&got), out);
        const values = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
        for (route, 0..) |expert, slot| for (0..rows) |r| {
            var want: f32 = 0;
            for (0..cols) |c| {
                const base = @as(usize, @intCast(expert)) * stride + (r * (cols / 64) + c / 64) * 36;
                const sub = c % 64 / 16;
                const scale: f32 = switch (weights[base + sub]) {
                    3 => 0.005859375,
                    55 => 0.9375,
                    63 => 1.875,
                    else => 0,
                };
                const pair = weights[base + 4 + sub * 8 + c % 8];
                const q = if (c % 16 < 8) pair & 15 else pair >> 4;
                const v = values[q & 7] * scale;
                want += input[slot / repeat * cols + c] * (if (q < 8) v else -v);
            }
            try std.testing.expectApproxEqAbs(want, got[slot * rows + r], 1e-4);
        };
    }
    if (count == 8) {
        // 零比例必须先消掉权重，避免大激活乘上未缩放的编码值而溢出。
        for (0..weights.len / 36) |i| {
            @memset(weights[i * 36 ..][0..4], 0);
            @memset(weights[i * 36 + 4 ..][0..32], 0x77);
        }
        @memset(&input, std.math.floatMax(f32));
        try g.put(w, &weights);
        try g.put(x, std.mem.asBytes(&input));
        try check(wk_graph_indexed(@ptrCast(w.ptr), stride, x.ptr, packed_x.ptr, out.ptr, cols, rows, nvfp4, ids.ptr, count, 1, g.stream));
        var got: [count * rows]f32 = undefined;
        try g.get(std.mem.asBytes(&got), out);
        for (got) |v| try std.testing.expectEqual(@as(f32, 0), v);
    }
}

test "IQ 专家分组投影与 Zig 标量一致，同一输入可路由到多个专家" {
    if (!@import("build_options").cuda_linked) return;
    try checkGroupedIq(2, 5, false);
    try checkGroupedIq(19, 5, false);
    try checkGroupedIq(33, 5, false);
    try checkGroupedIq(61, 5, false);
    try checkGroupedIq(67, 5, false);
    try checkGroupedIq(61, 2, false);
    try checkGroupedIq(67, 8, false);
}

test "三位和四位专家片段按行应用比例，逐块脉冲与标量精确一致" {
    if (!@import("build_options").cuda_linked) return;
    try checkGroupedIq(29, 2, true);
    try checkGroupedIq(61, 2, true);
    try checkGroupedIq(67, 8, true);
}

fn checkGroupedIq(comptime tokens: usize, comptime blocks: usize, comptime impulses: bool) !void {
    const quant = @import("../../quant_dequant.zig");
    const rows = 64;
    // 两块和八块覆盖共享码本路径，五块覆盖通用路径；各块轮换激活比例。
    const cols = blocks * 256;
    const experts = 7;
    const repeat = 4;
    const count = repeat * tokens;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    try check(wk_launch_init_tables(g.stream));
    defer wk_launch_deinit_tables();
    var input: [tokens * cols]f32 = undefined;
    for (&input, 0..) |*v, i| {
        if (impulses) {
            // 每块一个可精确量化的脉冲。以 1/8192 为单位，八块绝对值之和
            // 至多 8×127×127×32×4，小于 2^24；任一 FP32 归约顺序均精确。
            const block = i / 256 % blocks;
            const token = i / cols;
            const at = (73 * token + 31 * block) % 256;
            v.* = if (i % 256 != at) 0 else if ((token + block) % 2 == 0) 127.0 / 64.0 else -127.0 / 64.0;
            continue;
        }
        const q: i32 = if (i % 32 == 0) 127 else @as(i32, @intCast((i + i / cols * 11) % 29)) - 14;
        v.* = @as(f32, @floatFromInt(q)) / (if (i / 256 % 2 == 0) @as(f32, 64) else @as(f32, 32));
    }
    const x = try g.upload(std.mem.asBytes(&input));
    var slots: [count]i32 = undefined;
    // 偏斜分布覆盖空专家、多块热门专家以及最后一块里完全空的八槽组。
    for (&slots, 0..) |*slot, i| {
        slot.* = if (tokens == 67) @intCast(if (i < 7) i % 2 else 2 + i % 3) else @intCast((i + i / repeat) % experts);
    }
    const ids = try g.upload(std.mem.asBytes(&slots));
    const qbuf = try g.alloc(input.len / 256 * 73);
    const out = try g.alloc(rows * count);
    const T = @import("../../gguf.zig").TensorType;
    inline for (.{ T.iq3_xxs, T.iq2_s, T.iq2_xxs, T.iq2_xs, T.iq4_nl, T.iq3_s, T.iq4_xs, T.q4_k }, .{ 98, 82, 66, 74, 144, 110, 136, 144 }) |kind, bytes| {
        if (impulses and kind != .iq3_xxs and kind != .iq3_s and kind != .iq4_xs and kind != .q4_k) continue;
        const work = try g.alloc(@intCast(wk_expert_tile_ints(count, experts, @backingInt(kind))));
        const stride = rows * (cols / 256) * bytes;
        const data = try std.testing.allocator.alloc(u8, experts * stride);
        defer std.testing.allocator.free(data);
        for (0..data.len / bytes) |i| {
            const block = data[i * bytes ..][0..bytes];
            for (block, 0..) |*v, j| v.* = @truncate((i + 13 * j) * 21);
            // 同一线程的两行分别使用自己的 d，Q4_K 的最小值也随行变化。
            if (kind == .q4_k) {
                const minimum: f16 = if (impulses and (i / blocks + i % blocks) % 3 == 0) 0.0078125 else 0.015625;
                std.mem.writeInt(u16, block[2..4], @bitCast(minimum), .little);
            }
            for (0..if (kind == .iq4_nl) @as(usize, 8) else 1) |k| {
                const scale: f16 = if (impulses and (i + i / blocks) % 5 == 0) 0.0078125 else if (k % 2 == 0) 0.03125 else 0.015625;
                std.mem.writeInt(u16, block[k * 18 ..][0..2], @bitCast(scale), .little);
            }
        }
        const weight = try g.upload(data);
        if (count == 8) {
            try check(wk_graph_indexed(@ptrCast(weight.ptr), stride, x.ptr, qbuf.ptr, out.ptr, cols, rows, @backingInt(kind), ids.ptr, count, repeat, g.stream));
        } else {
            try check(wk_grouped_experts(@ptrCast(weight.ptr), stride, x.ptr, out.ptr, cols, rows, ids.ptr, count, repeat, experts, @backingInt(kind), qbuf.ptr, work.ptr, g.stream));
        }
        var got: [count * rows]f32 = undefined;
        try g.get(std.mem.asBytes(&got), out);
        for (slots, 0..) |expert, slot| for (0..rows) |row| {
            var want: f32 = 0;
            for (0..cols / 256) |bidx| {
                const w = data[@as(usize, @intCast(expert)) * stride + (row * (cols / 256) + bidx) * bytes ..][0..bytes];
                const a = input[(slot / repeat) * cols + bidx * 256 ..][0..256];
                want += switch (kind) {
                    .iq3_xxs => quant.rowDotIQ3XXS(w, a),
                    .iq2_s => quant.rowDotIQ2S(w, a),
                    .iq2_xxs => quant.rowDotIQ2XXS(w, a),
                    .iq2_xs => quant.rowDotIQ2XS(w, a),
                    .iq4_nl => quant.rowDotIQ4NL(w, a),
                    .iq3_s => quant.rowDotIQ3S(w, a),
                    .iq4_xs => quant.rowDotIQ4XS(w, a),
                    .q4_k => quant.rowDotQ4K(w, a),
                    else => unreachable,
                };
            }
            if (impulses) try std.testing.expectEqual(want, got[slot * rows + row]) else try std.testing.expectApproxEqAbs(want, got[slot * rows + row], 1e-4);
        };
    }
}

test "Q4_K 和 Q6_K 大批宽投影逐元素对拍，覆盖行尾与激活尾块" {
    if (!@import("build_options").cuda_linked) return;
    try checkLargeKRows(.q4_k);
    try checkLargeKRows(.q6_k);
}

fn checkLargeKRows(comptime kind: @import("../../gguf.zig").TensorType) !void {
    const tokens = 1025;
    const rows = 7;
    const cols = 256;
    var weights: [rows][if (kind == .q4_k) 144 else 210]u8 = undefined;
    for (&weights, 0..) |*w, r| {
        for (w, 0..) |*byte, i| byte.* = @truncate(17 * i + 3 * r);
        if (kind == .q6_k) {
            std.mem.writeInt(u16, w[208..210], @bitCast(@as(f16, 0.03125)), .little);
            continue;
        }
        std.mem.writeInt(u16, w[0..2], @bitCast(@as(f16, 0.03125)), .little);
        std.mem.writeInt(u16, w[2..4], @bitCast(@as(f16, 0.015625)), .little);
    }
    const input = try std.testing.allocator.alloc(f32, tokens * cols);
    defer std.testing.allocator.free(input);
    for (input, 0..) |*v, i| {
        const q: i32 = if (i % cols == 0) 127 else @as(i32, @intCast((i + 11 * (i / cols)) % 53)) - 26;
        v.* = @as(f32, @floatFromInt(q)) / 32;
    }
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const w = try g.upload(std.mem.asBytes(&weights));
    const x = try g.upload(std.mem.sliceAsBytes(input));
    const out = try g.alloc(tokens * rows);
    const scratch = try g.alloc(tokens * 73);
    try check(wk_graph_matvec_rows(@ptrCast(w.ptr), x.ptr, out.ptr, cols, rows, @backingInt(kind), scratch.ptr, tokens, g.stream));
    var actual: [tokens * rows]f32 = undefined;
    try g.get(std.mem.asBytes(&actual), out);
    for (0..tokens) |t| for (&weights, 0..) |*weight, r| {
        const quant = @import("../../quant_dequant.zig");
        const dot = if (kind == .q6_k) quant.rowDotQ6K else quant.rowDotQ4K;
        const want = dot(weight, input[t * cols ..][0..cols]);
        try std.testing.expectApproxEqAbs(want, actual[t * rows + r], 1e-4);
    };
}

test "BF16 稠密投影录图与重放逐元素对拍，覆盖原生 BF16、三种量化、多行块和非零尾行" {
    if (!@import("build_options").cuda_linked or kernelComputeCapability() < 800) return;
    try checkDenseGemm(.q8_0, 1025);
    try checkDenseGemm(.q6_k, 1025);
    try checkDenseGemm(.q4_k, 1025);
    try checkDenseGemm(.bf16, 1025);
    if (preferredLongBatch() == 896) try checkDenseGemm(.q8_0, 896);
}

test "宽 BF16 投影按输出通道分组时保留词元跨距、分段和尾块" {
    if (!@import("build_options").cuda_linked or kernelComputeCapability() < 800) return;
    try checkGroupedBf16(256, 8200, 4104, 513);
    try checkGroupedBf16(2048, 8200, 8192, 1024);
    try checkGroupedBf16(512, 2048, 2048, 1024);
}

fn checkGroupedBf16(cols: usize, rows: usize, split: usize, tokens: usize) !void {
    const a = std.testing.allocator;
    const weights = try a.alloc(u16, rows * cols);
    defer a.free(weights);
    @memset(weights, 0);
    for (0..rows) |r| {
        const first: u32 = @bitCast(@as(f32, @floatFromInt(r % 127)));
        const last: u32 = @bitCast(@as(f32, @floatFromInt(r / 127)));
        weights[r * cols] = @intCast(first >> 16);
        weights[r * cols + cols - 1] = @intCast(last >> 16);
    }
    const x = try a.alloc(f32, tokens * cols);
    defer a.free(x);
    @memset(x, 0);
    for (0..tokens) |t| {
        x[t * cols] = @floatFromInt(t % 43);
        x[t * cols + cols - 1] = @floatFromInt(t / 43 + 1);
    }
    var g = try Graph.init(a);
    defer g.deinit();
    const workspace = try g.alloc(1024 * 1024);
    try check(wk_dense_create(&g.dense, g.stream, workspace.ptr, workspace.len * 4));
    const matrix = try g.upload(std.mem.sliceAsBytes(weights));
    const src = try g.upload(std.mem.sliceAsBytes(x));
    const bf_input = try g.alloc(x.len / 2);
    const out = try g.alloc(rows * tokens);
    // 每行仅首尾两个系数非零，可逐元素检查整段、分组与短尾段的权重和输出地址。
    try check(wk_dense_project(g.dense, @ptrCast(matrix.ptr), src.ptr, out.ptr, ci(cols), ci(rows), ci(tokens), @backingInt(@import("../../gguf.zig").TensorType.bf16), 4096, ci(split), bf_input.ptr, null, g.stream));
    const got = try a.alloc(f32, out.len);
    defer a.free(got);
    try g.get(std.mem.sliceAsBytes(got), out);
    for (0..tokens) |t| for (0..rows) |r| {
        const want: f32 = @floatFromInt((t % 43) * (r % 127) + (t / 43 + 1) * (r / 127));
        const offset = if (r < split) t * split + r else tokens * split + t * (rows - split) + r - split;
        try std.testing.expectEqual(want, got[offset]);
    };
}

fn checkDenseGemm(comptime kind: @import("../../gguf.zig").TensorType, comptime tokens: usize) !void {
    const rows = 259;
    const cols = 512;
    const elems = comptime @import("../../gguf.zig").blockElems(kind);
    const bytes = comptime @import("../../gguf.zig").blockBytes(kind);
    const stride = cols / elems * bytes;
    var weight_bytes: [rows * stride]u8 = undefined;
    var weights: [rows * cols]f32 = undefined;
    var input: [tokens * cols]f32 = undefined;
    const Ref = struct {
        fn bf(v: f32) f32 {
            const bits: u32 = @bitCast(v);
            return @bitCast((bits +% (0x7fff + ((bits >> 16) & 1))) & 0xffff0000);
        }
    };
    for (0..rows * (cols / elems)) |bidx| {
        const block = weight_bytes[bidx * bytes ..][0..bytes];
        for (block, 0..) |*v, j| v.* = @truncate(j * 17 + bidx * 13);
        const scale_at = if (kind == .q6_k) 208 else 0;
        const d: f16 = @floatCast(@as(f32, @floatFromInt(1 + bidx % 5)) * 0.013);
        std.mem.writeInt(u16, block[scale_at..][0..2], @bitCast(d), .little);
        if (kind == .bf16) {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(bidx % 101)) - 50)) * 0.023;
            const bits: u32 = @bitCast(Ref.bf(v));
            std.mem.writeInt(u16, block[0..2], @truncate(bits >> 16), .little);
            weights[bidx] = Ref.bf(v);
            continue;
        }
        if (kind == .q4_k) {
            const minimum: f16 = @floatCast(0.017 * @as(f32, @floatFromInt(1 + bidx % 7)));
            std.mem.writeInt(u16, block[2..4], @bitCast(minimum), .little);
        }
        const deq = @import("../../quant_dequant.zig");
        const dst = weights[bidx * elems ..][0..elems];
        switch (kind) {
            .q8_0 => deq.dequantQ8_0(block, dst),
            .q6_k => deq.dequantQ6K(block, dst),
            .q4_k => deq.dequantQ4K(block, dst),
            else => unreachable,
        }
        for (dst) |*v| v.* = Ref.bf(v.*);
    }
    const Case = struct {
        m: b.Matrix,
        x: Vec,
        y: Vec,
        split: Vec,
        fn project(c: *@This(), g: *Graph) !void {
            try g.copy(c.y, try g.proj(c.m, c.x, rows));
        }
        fn short(c: *@This(), g: *Graph) !void {
            const parts = try g.projSegments(c.m, c.x[0 .. 145 * cols], 256, 96);
            for (parts, [_]usize{ 0, 96 }) |part, offset|
                try g.copyRows(c.split[offset..], 256, part, part.len / 145, part.len / 145, 145);
        }
        fn record(c: *@This(), g: *Graph) !void {
            try c.project(g);
            // 较小权重块强制同一张图多次使用临时区，覆盖末块的输出跨距。
            const a = g.tmp(tokens * cols / 2);
            const w = g.tmp(112 * cols / 2);
            if (g.recording and wk_dense_project(g.dense, c.m.device.?, c.x.ptr, c.split.ptr, cols, rows, tokens, @intCast(@backingInt(kind)), 112, 173, a.ptr, w.ptr, g.stream) != 0) return error.CublasGemmFailed;
        }
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const w = try g.upload(&weight_bytes);
    var c = Case{ .m = .{ .bytes = &weight_bytes, .device = @ptrCast(w.ptr), .rows = rows, .cols = cols, .planes = 1, .kind = kind }, .x = try g.alloc(input.len), .y = try g.alloc(tokens * rows), .split = try g.alloc(tokens * rows) };
    if (kind == .q4_k) {
        try g.clear(c.x);
        // 205 个词元各展开为 5 行，展开后的行数也应遵守会话的冷启动门槛。
        try g.runDirect(tokens / 5, &c, Case.project);
        try std.testing.expect(g.dense == null);
    }
    var slot: Slot = .{};
    var cached_slot: Slot = .{};
    for (0..5) |pass| {
        for (&input, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt((i + 71 * pass) % 439)) * 0.053);
        try g.put(c.x, std.mem.asBytes(&input));
        var short: [145 * 256]f32 = undefined;
        if (pass == 0) {
            try g.runDirect(145, &c, Case.short);
            try std.testing.expect(g.dense == null);
            try g.get(std.mem.asBytes(&short), c.split[0..short.len]);
        }
        switch (pass) {
            0, 1 => try g.run(&slot, &c, Case.record),
            2, 3 => {
                if (pass == 2) g.beginReadOnlyProjections();
                try g.runDirect(tokens, &c, Case.record);
                if (kind != .bf16) {
                    try std.testing.expectEqual(@as(usize, 1), g.dense_cache.entries.count());
                    const offset: usize = if (g.dense_cache.expanded_workspace) 32 * 1024 * 1024 / 4 else 0;
                    try std.testing.expectEqual(offset + 264 * cols / 2, g.dense_cache.used);
                    var padding: [(264 - rows) * cols / 2]u32 = undefined;
                    const cached_weights = g.dense_cache.storage.?[offset..];
                    try g.get(std.mem.asBytes(&padding), cached_weights[rows * cols / 2 ..][0..padding.len]);
                    for (padding) |pair| try std.testing.expectEqual(@as(u32, 0), pair);
                }
                // 缓存可用时录图，释放后以另一批激活重放，检查图内权重指针的生命周期。
                if (pass == 3) try g.run(&cached_slot, &c, Case.record);
            },
            else => {
                g.endReadOnlyProjections();
                try g.run(&cached_slot, &c, Case.record);
            },
        }
        for (&input) |*v| v.* = Ref.bf(v.*);
        var actual: [tokens * rows]f32 = undefined;
        var split: [tokens * rows]f32 = undefined;
        try g.get(std.mem.asBytes(&actual), c.y);
        try g.get(std.mem.asBytes(&split), c.split);
        for (0..tokens) |t| for (0..rows) |r| {
            var sum: f64 = 0;
            var magnitude: f64 = 0;
            for (weights[r * cols ..][0..cols], input[t * cols ..][0..cols]) |wv, xv| {
                const term = @as(f64, wv) * xv;
                sum += term;
                magnitude += @abs(term);
            }
            if (pass == 0 and t < 145 and r < 256)
                try std.testing.expectApproxEqAbs(sum, @as(f64, short[t * 256 + r]), 2e-5 * magnitude + 1e-6);
            for ([_]f32{ actual[t * rows + r], split[if (r < 173) t * 173 + r else tokens * 173 + t * (rows - 173) + r - 173] }) |v|
                try std.testing.expectApproxEqAbs(sum, @as(f64, v), 2e-5 * magnitude + 1e-6);
        };
    }
}

test "相对注意力 TF32 分块与双精度逐行一致，覆盖滑窗、尾块、相对偏置和 sink" {
    if (!@import("build_options").cuda_linked) return;
    try checkRelativeTile(3, 35, &.{ 0, 33, 70 });
    try checkRelativeTile(19, 7, &.{ 0, 23, 49 });
    try checkRelativeTile(19, 57, &.{ 0, 51, 117 });
    try checkRelativeTile(1, 1031, &.{ 0, 32, 743, 2097 });
    try checkRelativeTile(19, 1031, &.{ 0, 1016, 2097 });
}

fn checkRelativeTile(comptime tokens: usize, comptime cap: usize, starts: []const i32) !void {
    const hd = 128;
    const rd = 16;
    const heads = 4;
    const kv = 2;
    const slots = cap + tokens - 1;
    const extent = 31;
    const stride = heads * (2 * hd + rd + 1);
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var keys: [slots * kv * hd]f16 = undefined;
    var values: [keys.len]f16 = undefined;
    for (&keys, &values, 0..) |*k, *v, i| {
        k.* = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.031));
        v.* = @floatCast(@cos(@as(f32, @floatFromInt(i)) * 0.074));
    }
    var inputs: [tokens * stride]f32 = undefined;
    var biases: [extent * rd]f32 = undefined;
    for (&inputs, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.057);
    for (&biases, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i)) * 0.017);
    const kbuf = try g.upload(std.mem.asBytes(&keys));
    const vbuf = try g.upload(std.mem.asBytes(&values));
    var parts: [4]Vec = undefined;
    var field_offset: usize = 0;
    for ([_]usize{ heads * hd, heads * rd, heads, heads * hd }, &parts) |width, *part| {
        part.* = try g.alloc(tokens * width);
        for (0..tokens) |row| try g.put(part.*[row * width ..][0..width], std.mem.sliceAsBytes(inputs[row * stride + field_offset ..][0..width]));
        field_offset += width;
    }
    const bias = try g.upload(std.mem.asBytes(&biases));
    const out = try g.alloc(tokens * heads * hd);
    const partial = try g.alloc(tokens * heads * ((cap + 15 + 31) / 32) * (hd + 2));
    const pos = try g.alloc(1);
    for (starts) |start| {
        try g.put(pos, std.mem.asBytes(&start));
        try check(wk_graph_relative(kbuf.ptr, vbuf.ptr, parts[0].ptr, parts[1].ptr, parts[2].ptr, parts[3].ptr, bias.ptr, out.ptr, partial.ptr, pos.ptr, cap, heads, kv, hd, rd, extent, 0, slots, tokens, g.stream));
        var actual: [tokens * heads * hd]f32 = undefined;
        try g.get(std.mem.asBytes(&actual), out);
        for (0..tokens) |r| for (0..heads) |h| {
            const end = @as(usize, @intCast(start)) + r + 1;
            const x = inputs[r * stride ..][0..stride];
            var sum: [hd]f64 = @splat(0);
            var denom = @exp(@as(f64, x[heads * (hd + rd) + h]));
            for (end -| cap..end) |t| {
                const dist = end - 1 - t;
                const offset = ((t % slots) * kv + h / (heads / kv)) * hd;
                var dot: f64 = 0;
                for (0..hd) |c| dot += @as(f64, keys[offset + c]) * x[h * hd + c];
                var score = dot / @sqrt(@as(f64, hd));
                if (dist < extent) for (0..rd) |j| {
                    score += @as(f64, x[heads * hd + h * rd + j]) * biases[dist * rd + j];
                };
                const w = @exp(score);
                denom += w;
                for (&sum, 0..) |*v, c| v.* += w * values[offset + c];
            }
            for (sum, 0..) |v, c| {
                const gate = @as(f64, x[heads * (hd + rd + 1) + h * hd + c]);
                const want = v / (denom * (1 + @exp(-gate)));
                try std.testing.expectApproxEqAbs(want, @as(f64, actual[(r * heads + h) * hd + c]), 5e-4);
            }
        };
    }
}

test "稠密批量投影的完整四行组和各长度尾组与单行归约一致" {
    if (!@import("build_options").cuda_linked) return;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const rows = 7;
    const cols = 512;
    const tokens = 11;
    const kind = @backingInt(@import("../../gguf.zig").TensorType.f32);
    var weights: [rows * cols]f32 = undefined;
    var inputs: [tokens * cols]f32 = undefined;
    for (&weights, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.016);
    for (&inputs, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.053);
    const w = try g.upload(std.mem.asBytes(&weights));
    const x = try g.upload(std.mem.asBytes(&inputs));
    const out = try g.alloc(rows * tokens);
    for ([_]usize{ 64, cols }) |width| {
        for (0..tokens) |i| try check(wk_graph_matvec_rows(@ptrCast(w.ptr), x[i * width ..].ptr, out[i * rows ..].ptr, ci(width), rows, kind, out.ptr, 1, g.stream));
        var ref: [tokens * rows]f32 = undefined;
        try g.get(std.mem.asBytes(&ref), out);
        for (8..tokens + 1) |n| {
            try g.clear(out);
            try check(wk_graph_matvec_rows(@ptrCast(w.ptr), x.ptr, out.ptr, ci(width), rows, kind, out.ptr, ci(n), g.stream));
            var got: [tokens * rows]f32 = undefined;
            try g.get(std.mem.asBytes(&got), out);
            try std.testing.expectEqualSlices(f32, ref[0 .. n * rows], got[0 .. n * rows]);
        }
    }
}

test "四抽头批量卷积与逐行参照一致，覆盖动态系数、尾通道和连续两批的历史" {
    if (!@import("build_options").cuda_linked) return;
    const n = 38;
    const heads = 2;
    const tokens = 705;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var w: [4 * n]f32 = undefined;
    var dynamic: [tokens * heads * 4]f32 = undefined;
    for (&w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13);
    for (&dynamic, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.27);
    const dw = try g.upload(std.mem.asBytes(&w));
    const dd = try g.upload(std.mem.asBytes(&dynamic));
    const hist = try g.alloc(n * 3);
    const x = try g.alloc(tokens * n);
    var history: [3 * n]f32 = undefined;
    for (&history, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)));
    try g.put(hist, std.mem.asBytes(&history));
    for ([_]bool{ false, true }) |dyn| {
        var input: [tokens * n]f32 = undefined;
        for (&input, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * (if (dyn) @as(f32, 0.09) else @as(f32, 0.15)));
        try g.put(x, std.mem.asBytes(&input));
        try check(wk_graph_conv(x.ptr, hist.ptr, dw.ptr, if (dyn) dd.ptr else null, n, 4, heads, tokens, null, 0, g.stream));
        for (0..tokens) |r| for (0..n) |c| {
            const raw = input[r * n + c];
            var sum = raw;
            for (0..4) |j| {
                const prev = if (j == 3) raw else history[c * 3 + j];
                sum += prev * w[c * 4 + j];
                if (dyn) sum += prev * dynamic[(r * heads + c / (n / heads)) * 4 + 3 - j];
                if (j > 0) history[c * 3 + j - 1] = prev;
            }
            input[r * n + c] = sum / @sqrt(if (dyn) @as(f32, 9) else @as(f32, 5));
        };
        var got: [tokens * n]f32 = undefined;
        try g.get(std.mem.asBytes(&got), x);
        for (input, got) |a, bval| try std.testing.expectApproxEqAbs(a, bval, 1e-6);
        var state: [3 * n]f32 = undefined;
        try g.get(std.mem.asBytes(&state), hist);
        try std.testing.expectEqualSlices(f32, &history, &state);
    }
}

test "FP32 分块投影与双精度逐行点积一致，覆盖词元尾块和不等长 K 切片" {
    if (!@import("build_options").cuda_linked) return;
    const rows = 96;
    const cols = 1056;
    const tokens = 35;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var weights: [rows * cols]f32 = undefined;
    var input: [tokens * cols]f32 = undefined;
    for (&weights, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.037);
    for (&input, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.087);
    const w = try g.upload(std.mem.asBytes(&weights));
    const x = try g.upload(std.mem.asBytes(&input));
    const out = try g.alloc(rows * tokens);
    const tmp = try g.alloc(cols * tokens);
    for ([_]usize{ 64, cols }) |width| {
        try check(wk_graph_matvec_rows(@ptrCast(w.ptr), x.ptr, out.ptr, ci(width), rows, @backingInt(@import("../../gguf.zig").TensorType.f32), tmp.ptr, tokens, g.stream));
        var got: [tokens * rows]f32 = undefined;
        try g.get(std.mem.asBytes(&got), out);
        for (0..tokens) |t| for (0..rows) |r| {
            var want: f64 = 0;
            for (0..width) |k| want += @as(f64, input[t * width + k]) * weights[r * width + k];
            try std.testing.expectApproxEqAbs(want, @as(f64, got[t * rows + r]), 6e-5);
        };
    }
}

test "长批窄 FP32 投影保留低位尾数并覆盖词元尾行" {
    if (!@import("build_options").cuda_linked) return;
    const rows = 256;
    const cols = 2048;
    const tokens = 129;
    const a = std.testing.allocator;
    const weights = try a.alloc(f32, rows * cols);
    defer a.free(weights);
    const input = try a.alloc(f32, tokens * cols);
    defer a.free(input);
    @memset(input, 0);
    for (weights, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 1031)) / 1009;
    // 每行的两个脉冲位置不同，同时检查权重跨距、词元顺序和 FP32 尾数。
    for (0..tokens) |t| {
        input[t * cols + t] = 1.00031;
        input[t * cols + cols - 1 - t] = -0.99813;
    }
    var g = try Graph.init(a);
    defer g.deinit();
    const workspace = try g.alloc(1024 * 1024);
    try check(wk_dense_create(&g.dense, g.stream, workspace.ptr, workspace.len * 4));
    const bytes = std.mem.sliceAsBytes(weights);
    const w = try g.upload(bytes);
    const Case = struct {
        m: b.Matrix,
        x: Vec,
        out: Vec,
        fn build(c: *@This(), graph: *Graph) !void {
            try graph.copy(c.out, try graph.proj(c.m, c.x, rows));
        }
    };
    var c = Case{ .m = .{ .bytes = bytes, .device = @ptrCast(w.ptr), .rows = rows, .cols = cols, .planes = 1, .kind = .f32 }, .x = try g.upload(std.mem.sliceAsBytes(input)), .out = try g.alloc(rows * tokens) };
    try g.runDirect(tokens, &c, Case.build);
    const got = try a.alloc(f32, c.out.len);
    defer a.free(got);
    try g.get(std.mem.sliceAsBytes(got), c.out);
    for (0..tokens) |t| for (0..rows) |r| {
        const j = cols - 1 - t;
        const want = @as(f64, input[t * cols + t]) * weights[r * cols + t] + @as(f64, input[t * cols + j]) * weights[r * cols + j];
        try std.testing.expectApproxEqAbs(want, @as(f64, got[t * rows + r]), 2e-7);
    };
}

test "Q8_0 批量激活量化与逐块结果逐字节一致，覆盖零块、半整数和尾子组" {
    if (!@import("build_options").cuda_linked) return;
    const Quant = struct {
        extern fn wk_launch_quantize_q8_0(F, F, c_int, P) c_int;
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const blocks = 1031;
    var input: [blocks * 32]f32 = undefined;
    for (&input, 0..) |*v, i| {
        const bidx = i / 32;
        const value: f32 = if (i % 32 == 0) 127 else @as(f32, @floatFromInt(@as(i32, @intCast(i % 113)) - 56)) + 0.5;
        v.* = switch (bidx % 4) {
            0 => 0,
            1 => value,
            2 => -value * 0.00173,
            else => value * 0x1p-17,
        };
    }
    const x = try g.upload(std.mem.asBytes(&input));
    const batch = try g.alloc((blocks * 34 + 3) / 4);
    const single = try g.alloc(batch.len);
    try check(Quant.wk_launch_quantize_q8_0(x.ptr, batch.ptr, blocks, g.stream));
    for (0..3) |chunk| {
        const first = chunk * 512;
        try check(Quant.wk_launch_quantize_q8_0(x[first * 32 ..].ptr, single[first * 34 / 4 ..].ptr, ci(@min(512, blocks - first)), g.stream));
    }
    var actual: [blocks * 34]u8 = undefined;
    var expected: [actual.len]u8 = undefined;
    try g.get(&actual, batch);
    try g.get(&expected, single);
    try std.testing.expectEqualSlices(u8, &expected, &actual);
    // 把同一批输入当作一条宽解码行，逐块核对分开存放的比例和量化字节。
    const result = try g.alloc(1);
    try check(wk_graph_matvec(@ptrCast(single.ptr), x.ptr, result.ptr, blocks * 32, 1, @backingInt(@import("../../gguf.zig").TensorType.q8_0), batch.ptr, g.stream));
    try g.get(&actual, batch);
    for (0..blocks) |i| {
        try std.testing.expectEqualSlices(u8, expected[i * 34 ..][0..2], actual[blocks * 32 + i * 2 ..][0..2]);
        try std.testing.expectEqualSlices(u8, expected[i * 34 + 2 ..][0..32], actual[i * 32 ..][0..32]);
    }
}

test "批量嵌入按图重放的位置读取重复和乱序词元，输出与原始嵌入行一致" {
    if (!@import("build_options").cuda_linked) return;
    const T = @import("../../gguf.zig").TensorType;
    const Case = struct {
        const cols = 64;
        const rows = 19;
        kind: T,
        bytes: usize,
        table: Vec,
        prompt: Vec,
        controls: Vec,
        out: Vec,
        offsets: Vec,
        fn record(c: *@This(), g: *Graph) !void {
            if (g.recording) try check(wk_graph_gather_prompt(@intCast(@backingInt(c.kind)), @ptrCast(c.table.ptr), c.out.ptr, cols, ci(c.bytes), c.prompt.ptr, g.ctl.ptr, c.controls.ptr, rows, c.offsets.ptr, g.stream));
        }
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const vocab = 11;
    var ids: [Case.rows * 2]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + i / 3) % vocab);
    var c = Case{ .kind = .f32, .bytes = 0, .table = undefined, .prompt = try g.upload(std.mem.asBytes(&ids)), .controls = try g.alloc(Case.rows * g.ctl.len), .out = try g.alloc(Case.rows * Case.cols), .offsets = try g.alloc(Case.rows * 2) };
    var reference: [vocab * Case.cols]f32 = undefined;
    inline for (.{ T.f32, T.f16, T.bf16, T.q8_0 }) |kind| {
        const row_bytes = switch (kind) {
            .f32 => 256,
            .q8_0 => 68,
            else => 128,
        };
        var data: [row_bytes * vocab]u8 = undefined;
        for (&reference, 0..) |*v, i| {
            const value: i8 = @intCast(@as(i32, @intCast((i * 17) % 123)) - 61);
            v.* = @floatFromInt(value);
            switch (kind) {
                .f32 => std.mem.writeInt(u32, data[i * 4 ..][0..4], @bitCast(v.*), .little),
                .f16 => std.mem.writeInt(u16, data[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v.*))), .little),
                .bf16 => std.mem.writeInt(u16, data[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v.*)) >> 16), .little),
                .q8_0 => {
                    const off = i / 32 * 34;
                    const scale: f16 = if (i / 32 % 2 == 0) 0.5 else 2;
                    if (i % 32 == 0) std.mem.writeInt(u16, data[off..][0..2], @bitCast(scale), .little);
                    data[off + 2 + i % 32] = @bitCast(value);
                    v.* *= scale;
                },
                else => unreachable,
            }
        }
        c.kind = kind;
        c.bytes = row_bytes;
        c.table = try g.upload(&data);
        var slot: Slot = .{};
        for ([_]u32{ 0, Case.rows }) |start| {
            try g.put(g.field("pos"), std.mem.asBytes(&start));
            try g.run(&slot, &c, Case.record);
            var got: [Case.rows * Case.cols]f32 = undefined;
            var ctl: [Case.rows]b.GraphCtl = undefined;
            try g.get(std.mem.asBytes(&got), c.out);
            try g.get(std.mem.asBytes(&ctl), c.controls);
            for (ctl, 0..) |rc, i| {
                const pos = start + @as(u32, @intCast(i));
                const id = ids[@intCast(pos)];
                try std.testing.expectEqual(pos, rc.pos);
                try std.testing.expectEqual(id, rc.tok[0]);
                try std.testing.expectEqualSlices(f32, reference[@as(usize, @intCast(id)) * Case.cols ..][0..Case.cols], got[i * Case.cols ..][0..Case.cols]);
            }
        }
    }
}

test "连续多行的旋转与缓存写入在图重放时按新起点定位" {
    if (!@import("build_options").cuda_linked) return;
    const Case = struct {
        const hd = 8;
        const heads = 2;
        const rows = 5;
        const width = heads * hd;
        input: Vec,
        w: Vec,
        cache: Vec,
        fn record(c: *@This(), g: *Graph) !void {
            try g.rope(c.input, c.w, hd, rows, 0, 10000, 1e-5);
            try g.scatter(c.input, c.cache, width);
        }
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var input: [Case.rows * Case.width]f32 = undefined;
    for (&input, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) - 6.25;
    const w = [_]f32{ 1, 0.5, 0.7, 1.1, 0.8, -0.2, 1.3, -1 };
    var got: [(Case.rows + 7) * Case.width]f32 = undefined;
    var c = Case{ .input = try g.alloc(input.len), .w = try g.upload(std.mem.asBytes(&w)), .cache = try g.alloc(got.len) };
    var slot: Slot = .{};
    for ([_]u32{ 1, 6 }) |pos| {
        var expected: [got.len]f32 = @splat(0);
        for (0..Case.rows) |t| {
            const row = expected[(pos + t) * Case.width ..][0..Case.width];
            for (0..Case.heads) |h| b.host_ops.wk_host_rms_norm(row[h * Case.hd ..].ptr, input[t * Case.width + h * Case.hd ..].ptr, &w, Case.hd, 1e-5);
            b.host_ops.wk_host_rope_neox(row.ptr, Case.heads, Case.hd, @intCast(pos + t), 10000);
        }
        try g.clear(c.cache);
        try g.put(c.input, std.mem.asBytes(&input));
        try g.put(g.field("pos"), std.mem.asBytes(&pos));
        try g.run(&slot, &c, Case.record);
        try g.get(std.mem.asBytes(&got), c.cache);
        for (expected, got) |want, actual| try std.testing.expectApproxEqAbs(want, actual, 2e-6);
    }
}

test "残差混合在地址表边界两侧重放并与逐词元标量结果一致" {
    if (!@import("build_options").cuda_linked) return;
    const width = 16;
    const tokens = 3;
    const queries = 2;
    const Case = struct {
        states: []const Vec,
        q: Vec,
        result: Vec,
        fn record(c: *@This(), g: *Graph) !void {
            try g.copy(c.result, try g.mix(c.states, c.q, width, tokens));
        }
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var x: [33 * tokens * width]f32 = undefined;
    var q: [queries * width]f32 = undefined;
    for (&q, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 9)) * 0.13 - 0.5;
    const device = try g.alloc(x.len);
    var states: [33]Vec = undefined;
    for (&states, 0..) |*v, j| v.* = device[(32 - j) * tokens * width ..][0 .. tokens * width];
    var got: [queries * tokens * width]f32 = undefined;
    var c = Case{ .states = &states, .q = try g.upload(std.mem.asBytes(&q)), .result = try g.alloc(got.len) };
    for ([_]usize{ 32, 33 }) |count| {
        c.states = states[0..count];
        var slot: Slot = .{};
        for (0..2) |pass| {
            for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 17 + pass * 23) % 71)) / 31 - 1;
            try g.put(device, std.mem.asBytes(&x));
            try g.run(&slot, &c, Case.record);
            try g.get(std.mem.asBytes(&got), c.result);
            for (0..tokens) |t| {
                var rows: [33][*]const f32 = undefined;
                for (rows[0..count], 0..) |*v, j| v.* = x[((32 - j) * tokens + t) * width ..].ptr;
                for (0..queries) |k| {
                    var want: [width]f32 = undefined;
                    var scores: [33]f32 = undefined;
                    b.host_ops.wk_host_softmax_mix(&want, &rows, ci(count), q[k * width ..].ptr, width, &scores);
                    for (want, got[(k * tokens + t) * width ..][0..width]) |ref, actual| try std.testing.expectApproxEqAbs(ref, actual, 1e-6);
                }
            }
        }
    }
}

test "单词元一百二十八专家的八路选择与标量排序和权重一致" {
    if (!@import("build_options").cuda_linked) return;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var scores: [128]f32 = undefined;
    var bias: [128]f32 = undefined;
    var up: [128]f32 = undefined;
    var down: [128]f32 = undefined;
    for (&bias, &up, &down, 0..) |*bval, *u, *d, i| {
        bval.* = @as(f32, @floatFromInt(i % 5)) / 16;
        u.* = @as(f32, @floatFromInt(i)) / 64;
        d.* = 2 - u.*;
    }
    const x = try g.alloc(scores.len);
    const db = try g.upload(std.mem.asBytes(&bias));
    const du = try g.upload(std.mem.asBytes(&up));
    const dd = try g.upload(std.mem.asBytes(&down));
    const ids = try g.alloc(8);
    const us = try g.alloc(8);
    const ds = try g.alloc(8);
    for ([_]bool{ false, true }) |scaled| {
        for (&scores, 0..) |*v, i| v.* = if (scaled) @as(f32, @floatFromInt((i * 7) % 11)) - 5 else 1;
        try g.put(x, std.mem.asBytes(&scores));
        try check(wk_graph_route(x.ptr, if (scaled) db.ptr else null, 128, 8, ids.ptr, ds.ptr, if (scaled) du.ptr else null, if (scaled) dd.ptr else null, us.ptr, 8, 1, g.stream));
        var actual: [8]c_int = undefined;
        var up_result: [8]f32 = undefined;
        var down_result: [8]f32 = undefined;
        try g.get(std.mem.asBytes(&actual), ids);
        try g.get(std.mem.asBytes(&up_result), us);
        try g.get(std.mem.asBytes(&down_result), ds);
        var ref: [8]c_int = undefined;
        var weights: [8]f32 = undefined;
        b.host_ops.wk_host_sigmoid_topk(&scores, if (scaled) &bias else null, 128, 8, &ref, &weights, 8);
        try std.testing.expectEqualSlices(c_int, &ref, &actual);
        for (ref, 0..) |id, i| {
            try std.testing.expectEqual(if (scaled) up[@intCast(id)] else 1, up_result[i]);
            try std.testing.expectApproxEqAbs(weights[i] * (if (scaled) down[@intCast(id)] else 1), down_result[i], 2e-6);
        }
    }
}

test "双输入归一化及双投影门控与标量一致，覆盖输出别名和尾行" {
    if (!@import("build_options").cuda_linked) return;
    const n = 259;
    const rank = 64;
    var a: [n]f32 = undefined;
    var m: [n]f32 = undefined;
    var code: [rank]f32 = undefined;
    var gain: [n * rank]f32 = undefined;
    var forget: [n * rank]f32 = undefined;
    for (&a, &m, 0..) |*x, *y, i| {
        x.* = @sin(@as(f32, @floatFromInt(i)) * 0.13);
        y.* = @cos(@as(f32, @floatFromInt(i)) * 0.25);
    }
    for (&code, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.1);
    for (&gain, &forget, 0..) |*gval, *fval, i| {
        gval.* = @as(f32, @floatFromInt(i % 19)) / 32 - 0.25;
        fval.* = @as(f32, @floatFromInt(i % 29)) / 64 - 0.25;
    }
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const src = try g.upload(std.mem.asBytes(&a));
    const msg = try g.upload(std.mem.asBytes(&m));
    const pair = try g.alloc(n * 2);
    try check(wk_graph_rms_pair(pair.ptr, src.ptr, msg.ptr, n, 1e-6, 1, g.stream));
    var want: [2 * n]f32 = undefined;
    var got: [2 * n]f32 = undefined;
    b.host_ops.wk_host_rms_norm(&want, &a, null, n, 1e-6);
    b.host_ops.wk_host_rms_norm(want[n..].ptr, &m, null, n, 1e-6);
    try g.get(std.mem.asBytes(&got), pair);
    for (want, got) |ref, v| try std.testing.expectApproxEqAbs(ref, v, 2e-6);
    const wg = try g.upload(std.mem.asBytes(&gain));
    const wf = try g.upload(std.mem.asBytes(&forget));
    const dv = try g.upload(std.mem.asBytes(&code));
    var gv: [n]f32 = undefined;
    var fv: [n]f32 = undefined;
    for (0..n) |r| {
        gv[r] = 0;
        fv[r] = 0;
        for (code, 0..) |c, i| {
            gv[r] += c * gain[r * rank + i];
            fv[r] += c * forget[r * rank + i];
        }
    }
    b.host_ops.wk_host_tanh_gated_update(&a, &m, &gv, &fv, n);
    for ([_]Vec{ pair[0..n], src }) |dst| {
        try check(wk_graph_dual_project_update(@ptrCast(wg.ptr), @ptrCast(wf.ptr), dv.ptr, src.ptr, msg.ptr, dst.ptr, n, 1, g.stream));
        try g.get(std.mem.sliceAsBytes(got[0..n]), dst);
        for (a, got[0..n]) |ref, v| try std.testing.expectApproxEqAbs(ref, v, 2e-6);
    }
}

test "并列 Q8 投影支持共享输入、混合精度及独立尾行" {
    if (!@import("build_options").cuda_linked) return;
    for ([_]usize{ 1, 2, 3 }) |n| {
        try checkProjectionGroup(n, 288);
        try checkProjectionGroup(n, 2080);
        try checkProjectionGroup(n, 8224);
    }
}

fn checkProjectionGroup(tokens: usize, comptime cols: usize) !void {
    const Case = struct {
        matrices: [6]b.Matrix,
        inputs: [6]Vec,
        result: [6]Vec,
        reference: [6]Vec,
        fn record(c: *@This(), g: *Graph) !void {
            const outputs = try g.projections(6, c.matrices, c.inputs);
            for (outputs, c.result, c.reference, c.matrices, c.inputs) |out, dst, ref, m, x| {
                try g.copy(dst, out);
                for (0..x.len / cols) |t| try g.copy(ref[t * m.rows ..][0..m.rows], try g.proj(m, x[t * cols ..][0..cols], m.rows));
            }
        }
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var weights: [17 * (cols / 32) * 34]u8 = undefined;
    for (0..17 * (cols / 32)) |i| {
        const row = weights[i * 34 ..][0..34];
        const scale: f16 = @as(f16, @floatFromInt(i % 9 + 1)) / 127;
        std.mem.writeInt(u16, row[0..2], @bitCast(scale), .little);
        for (row[2..], 0..) |*v, j| v.* = @truncate(i * 17 + j * 23);
    }
    const w = try g.upload(&weights);
    var input: [3 * cols]f32 = undefined;
    var sources: [3]Vec = undefined;
    for (&sources, 0..) |*src, j| {
        for (&input, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 23 * j)) * 0.031);
        src.* = try g.upload(std.mem.sliceAsBytes(input[0 .. tokens * cols]));
    }
    var c: Case = undefined;
    c.inputs = .{ sources[0], sources[1], sources[2], sources[0], sources[0], sources[2] };
    for ([_]usize{ 17, 13, 3, 1, 7, 11 }, 0..) |rows, j| {
        c.matrices[j] = .{ .bytes = &weights, .cols = cols, .rows = rows, .planes = 1, .kind = .q8_0, .device = @ptrCast(w.ptr) };
        if (j == 3) {
            c.matrices[j].kind = .f32;
            c.matrices[j].device = @ptrCast(sources[1].ptr);
        }
        c.result[j] = try g.alloc(tokens * rows);
        c.reference[j] = try g.alloc(tokens * rows);
    }
    var slot: Slot = .{};
    for (0..2) |pass| {
        if (pass == 1) try g.clear(sources[0]);
        try g.run(&slot, &c, Case.record);
        for (c.result, c.reference) |out, ref| {
            var actual: [3 * 17]f32 = undefined;
            var expected: [3 * 17]f32 = undefined;
            try g.get(std.mem.sliceAsBytes(actual[0..out.len]), out);
            try g.get(std.mem.sliceAsBytes(expected[0..out.len]), ref);
            try std.testing.expectEqualSlices(f32, expected[0..out.len], actual[0..out.len]);
        }
    }
}

test "单步注意力分别裁剪两组查询头并将卷积后的键值写入回绕槽" {
    if (!@import("build_options").cuda_linked) return;
    const heads = 2;
    const width = heads * 128;
    const slots = 3;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var raw: [2][width]f32 = undefined;
    var weights: [2][width * 4]f32 = undefined;
    var dyn: [heads * 4]f32 = undefined;
    for (&dyn, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) / 16 - 0.15;
    const dynamic = try g.upload(std.mem.asBytes(&dyn));
    var hist: [2][width * 3]f32 = .{ @splat(0), @splat(0) };
    var expected: [2][slots * width]f16 = .{ @splat(0), @splat(0) };
    var args: [2]ConvCacheRow = undefined;
    var caches: [2]Vec = undefined;
    for (&args, &weights, &caches, 0..) |*arg, *w, *cache, j| {
        for (w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + j)) * 0.3) * 0.5;
        const devw = try g.upload(std.mem.asBytes(w));
        const devhist = try g.upload(std.mem.asBytes(&hist[j]));
        cache.* = try g.upload(std.mem.asBytes(&expected[j]));
        arg.* = .{ .input = (try g.alloc(width)).ptr, .history = devhist.ptr, .weights = devw.ptr, .dynamic = null, .cache = cache.ptr };
    }
    const q_heads = 3;
    var query_input: [q_heads * 128]f32 = undefined;
    for (&query_input, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.31);
    const qw = try g.upload(std.mem.asBytes(&query_input));
    const q = try g.alloc(query_input.len);
    const r = try g.alloc(q_heads * 16);
    const queries = [2]ClipRow{
        .{ .input = q.ptr, .weights = qw.ptr, .width = 128, .threshold = 1.5 },
        .{ .input = r.ptr, .weights = null, .width = 16, .threshold = 0.8 },
    };
    for (0..5) |step| {
        const pos: u32 = @intCast(step + 2);
        try g.put(g.field("pos"), std.mem.asBytes(&pos));
        for (&raw, &args, 0..) |*x, *arg, j| {
            for (x, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i + 11 * step + 3 * j)) * 0.12);
            try g.put(arg.input[0..width], std.mem.asBytes(x));
            arg.dynamic = if (step % 2 == 1) dynamic.ptr else null;
            b.host_ops.wk_host_residual_short_conv(x, &hist[j], &weights[j], if (arg.dynamic == null) null else &dyn, width, 4, heads);
            if (j == 0) {
                b.host_ops.wk_host_clip_head_norm(x, null, 128, heads, 1.5, 1);
            } else for (0..heads) |h| {
                b.host_ops.wk_host_rms_norm(x[h * 128 ..].ptr, x[h * 128 ..].ptr, null, 128, 1e-6);
            }
            for (x, expected[j][(pos % slots) * width ..][0..width]) |v, *dst| dst.* = @floatCast(v);
        }
        for (queries) |row| try g.put(row.input[0..@intCast(row.width * q_heads)], std.mem.sliceAsBytes(query_input[0..@intCast(row.width * q_heads)]));
        try check(wk_graph_prepare_attention(&queries, &args, g.ctl.ptr, slots, q_heads, heads, 0.75, 4, 1e-6, 1, null, null, 0, g.stream));
        for (queries) |row| {
            var want = query_input;
            var got: @TypeOf(want) = undefined;
            const n: usize = @intCast(row.width * q_heads);
            const tau = 1 + 0.75 * @log(@max(1, @as(f32, @floatFromInt(pos + 1)) / 4));
            const width_q: usize = @intCast(row.width);
            for (0..q_heads) |h| {
                const head = want[h * width_q ..][0..width_q];
                var ss: f64 = 0;
                for (head, 0..) |*v, j| {
                    if (row.weights != null) v.* *= query_input[h * width_q + j];
                    ss += @as(f64, v.*) * v.*;
                }
                const scale = tau * row.threshold / @max(row.threshold, @as(f32, @floatCast(@sqrt(ss))));
                for (head) |*v| v.* *= scale;
            }
            try g.get(std.mem.sliceAsBytes(got[0..n]), row.input[0..n]);
            for (want[0..n], got[0..n]) |ref, v| try std.testing.expectApproxEqAbs(ref, v, 1e-6);
        }
        for (caches, 0..) |cache, j| {
            var actual: [slots * width]f16 = undefined;
            var actual_hist: [width * 3]f32 = undefined;
            try g.get(std.mem.asBytes(&actual), cache);
            try g.get(std.mem.asBytes(&actual_hist), args[j].history[0 .. width * 3]);
            try std.testing.expectEqualSlices(f32, &hist[j], &actual_hist);
            for (expected[j], actual) |want, got| try std.testing.expectApproxEqAbs(@as(f32, want), @as(f32, got), 0.001);
        }
    }
}

test "加权卷积与残差共用一个节点，重放时历史只保存原始输入" {
    if (!@import("build_options").cuda_linked) return;
    const n = 133;
    const k = 8;
    const Case = struct {
        input: Vec,
        output: Vec,
        history: Vec,
        weights: Vec,
        residual: Vec,
        scales: Vec,
        weighted: bool,
        add_residual: bool,
        fn record(c: *@This(), g: *Graph) !void {
            try g.convAdd(c.output, if (c.weighted) c.input else c.output, if (c.weighted) c.scales else null, c.history, c.weights, if (c.add_residual) c.residual else null, 4, 1);
        }
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var w: [n * 4]f32 = undefined;
    var res: [n]f32 = undefined;
    const scales = [_]f32{ 0, 0.5, -0.25, 0.125, 1, 0.25, -1, 0.125 };
    for (&w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) / 16 - 0.25;
    for (&res, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) / 8;
    var c = Case{ .input = try g.alloc(k * n), .output = try g.alloc(n), .history = try g.alloc(3 * n), .weights = try g.upload(std.mem.asBytes(&w)), .residual = try g.upload(std.mem.asBytes(&res)), .scales = try g.upload(std.mem.asBytes(&scales)), .weighted = false, .add_residual = false };
    for ([_]bool{ false, true }) |weighted| for ([_]bool{ false, true }) |add_residual| {
        c.weighted = weighted;
        c.add_residual = add_residual;
        var hist: [3 * n]f32 = @splat(0);
        try g.clear(c.history);
        var slot: Slot = .{};
        for (0..5) |step| {
            var x: [n * k]f32 = undefined;
            var want: [n]f32 = @splat(0);
            for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i + step * 3) % 17)) / 8 - 1;
            if (weighted) {
                try g.put(c.input, std.mem.asBytes(&x));
                for (0..k) |j| for (&want, 0..) |*v, i| {
                    v.* += x[j * n + i] * scales[j];
                };
            } else {
                @memcpy(&want, x[0..n]);
                try g.put(c.output, std.mem.asBytes(&want));
            }
            b.host_ops.wk_host_residual_short_conv(&want, &hist, &w, null, n, 4, 1);
            try g.run(&slot, &c, Case.record);
            var got: [n]f32 = undefined;
            var got_hist: [3 * n]f32 = undefined;
            try g.get(std.mem.asBytes(&got), c.output);
            try g.get(std.mem.asBytes(&got_hist), c.history);
            try std.testing.expectEqualSlices(f32, &hist, &got_hist);
            for (want, res, got) |v, r, actual| try std.testing.expectApproxEqAbs(v + (if (add_residual) r else 0), actual, 2e-6);
        }
    };
}

test "按层合并的查询与逐层混合结果一致，重放读取新状态" {
    if (!@import("build_options").cuda_linked) return;
    const n = 33;
    const Case = struct {
        states: [3]Vec,
        queries: [3]Vec,
        all: Vec,
        got: Vec,
        ref: Vec,
        fn record(c: *@This(), g: *Graph) !void {
            try g.copy(c.got, try g.mix(&c.states, c.all, n, 1));
            for (c.queries, 0..) |q, i| try g.copy(c.ref[i * q.len ..][0..q.len], try g.mix(&c.states, q, n, 1));
        }
    };
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var c: Case = undefined;
    var parts: [3][]const f32 = undefined;
    for (&c.states, &c.queries, &parts, 0..) |*v, *q, *part, j| {
        var values: [n]f32 = undefined;
        var queries: [4 * n]f32 = undefined;
        for (&values, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i + 7 * j)) * 0.31);
        for (&queries, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i + 13 * j)) * 0.17);
        v.* = try g.upload(std.mem.asBytes(&values));
        q.* = try g.upload(std.mem.asBytes(&queries));
        part.* = q.*;
    }
    c.all = try g.concatWeights(&parts);
    c.got = try g.alloc(12 * n);
    c.ref = try g.alloc(12 * n);
    var slot: Slot = .{};
    for (0..2) |pass| {
        if (pass == 1) try g.clear(c.states[1]);
        try g.run(&slot, &c, Case.record);
        var got: [12 * n]f32 = undefined;
        var ref: [12 * n]f32 = undefined;
        try g.get(std.mem.asBytes(&got), c.got);
        try g.get(std.mem.asBytes(&ref), c.ref);
        try std.testing.expectEqualSlices(f32, &ref, &got);
    }
}

test "验证前缀选择首拒、中拒、全收和 EOS 的卷积历史与目标词" {
    if (!@import("build_options").cuda_linked) return;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const inputs = [6]f32{ 10, 20, 11, 21, 12, 22 };
    const initial = [4]f32{ 1, 2, 3, 4 };
    const weights: [6]f32 = @splat(0);
    const w = try g.upload(std.mem.asBytes(&weights));
    const history = try g.upload(std.mem.asBytes(&initial));
    const x = try g.upload(std.mem.asBytes(&inputs));
    const records = try g.alloc(18);
    const offset = records[1..];
    try check(wk_graph_conv(x.ptr, history.ptr, w.ptr, null, 2, 3, 1, 3, offset.ptr, 6, g.stream));
    const samples = try g.upload(std.mem.asBytes(&[3]u32{ 7, 8, 9 }));
    const chain = try g.alloc(2);
    const result = try g.alloc(3);
    const histories = [3][4]f32{ .{ 2, 10, 4, 20 }, .{ 10, 11, 20, 21 }, .{ 11, 12, 21, 22 } };
    const cases = [_]struct { draft: [2]u32, eos: c_int, kept: u32, row: u32 }{
        .{ .draft = .{ 1, 2 }, .eos = 0, .kept = 0, .row = 0 },
        .{ .draft = .{ 7, 1 }, .eos = 0, .kept = 1, .row = 1 },
        .{ .draft = .{ 7, 8 }, .eos = 0, .kept = 2, .row = 2 },
        .{ .draft = .{ 7, 8 }, .eos = 8, .kept = 2, .row = 1 },
    };
    for (cases) |c| {
        try g.put(chain, std.mem.asBytes(&c.draft));
        try check(wk_graph_verify_rows(chain.ptr, samples.ptr, 2, c.eos, result.ptr, result.ptr + 1, result.ptr + 2, g.stream));
        var got: [3]u32 = undefined;
        try g.get(std.mem.asBytes(&got), result);
        try std.testing.expectEqualSlices(u32, &.{ c.kept, c.row, 7 + c.row }, &got);
        const committed = try g.alloc(6);
        try check(wk_graph_select_row(committed.ptr, records.ptr, result.ptr + 1, 6, g.stream));
        var state: [4]f32 = undefined;
        try g.get(std.mem.asBytes(&state), committed[1..5]);
        try std.testing.expectEqualSlices(f32, &histories[c.row], &state);
    }
}

test "短批门控和专家残差卷积逐行匹配标量并保存每行历史" {
    if (!@import("build_options").cuda_linked) return;
    const tokens = 3;
    const width = 37;
    const count = 2;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var gain: [width * 64]f32 = undefined;
    var forget: [width * 64]f32 = undefined;
    var code: [tokens * 64]f32 = undefined;
    var msg: [tokens * width]f32 = undefined;
    var src: [tokens * width]f32 = undefined;
    for (&gain, &forget, 0..) |*a, *bval, i| {
        a.* = @sin(@as(f32, @floatFromInt(i)) * 0.17) / 8;
        bval.* = @cos(@as(f32, @floatFromInt(i)) * 0.13) / 8;
    }
    for (&code, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.05);
    for (&msg, &src, 0..) |*m, *v, i| {
        m.* = @as(f32, @floatFromInt(i % 7)) / 8;
        v.* = @as(f32, @floatFromInt(i % 11)) / 16;
    }
    const dg = try g.upload(std.mem.asBytes(&gain));
    const df = try g.upload(std.mem.asBytes(&forget));
    const dc = try g.upload(std.mem.asBytes(&code));
    const dm = try g.upload(std.mem.asBytes(&msg));
    const out = try g.upload(std.mem.asBytes(&src));
    try check(wk_graph_dual_project_update(@ptrCast(dg.ptr), @ptrCast(df.ptr), dc.ptr, out.ptr, dm.ptr, out.ptr, width, tokens, g.stream));
    var got: [tokens * width]f32 = undefined;
    try g.get(std.mem.asBytes(&got), out);
    for (0..tokens) |t| for (0..width) |j| {
        var a: f32 = 0;
        var bval: f32 = 0;
        for (code[t * 64 ..][0..64], 0..) |v, k| {
            a += v * gain[j * 64 + k];
            bval += v * forget[j * 64 + k];
        }
        const i = t * width + j;
        try std.testing.expectApproxEqAbs((1 - std.math.tanh(bval)) * src[i] + std.math.tanh(a) * msg[i], got[i], 2e-6);
    };
    var x: [tokens * count * width]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 19)) / 8 - 1;
    const weights: [width * 4]f32 = @splat(0.25);
    const scales = [_]f32{ 0.25, -1, 0, 0.5, 1, -0.5 };
    var hist: [width * 3]f32 = @splat(0.5);
    const dx = try g.upload(std.mem.asBytes(&x));
    const dw = try g.upload(std.mem.asBytes(&weights));
    const ds = try g.upload(std.mem.asBytes(&scales));
    const dh = try g.upload(std.mem.asBytes(&hist));
    const stride = hist.len + 5;
    const traces = try g.alloc(stride * tokens);
    try check(wk_graph_conv4_add(dx.ptr, ds.ptr, out.ptr, dh.ptr, dw.ptr, dm.ptr, width, count, tokens, traces.ptr, stride, g.stream));
    try g.get(std.mem.asBytes(&got), out);
    for (0..tokens) |t| {
        var row: [width]f32 = @splat(0);
        for (0..count) |j| for (&row, x[(t * count + j) * width ..][0..width]) |*v, expert| {
            v.* += expert * scales[t * count + j];
        };
        b.host_ops.wk_host_residual_short_conv(&row, &hist, &weights, null, width, 4, 1);
        var saved: [hist.len]f32 = undefined;
        try g.get(std.mem.asBytes(&saved), traces[t * stride ..]);
        try std.testing.expectEqualSlices(f32, &hist, &saved);
        for (row, 0..) |v, j| try std.testing.expectApproxEqAbs(v + msg[t * width + j], got[t * width + j], 2e-6);
    }
}

test "批量四头池打分逐项匹配标量并遵守各行可见范围" {
    if (!@import("build_options").cuda_linked) return;
    const rows = 15;
    const heads = 4;
    const width = 128;
    const keep = 31;
    const cap = 37;
    const pos: i32 = 119;
    var queries: [rows][heads][width]f32 = undefined;
    var keys: [cap][width]f32 = undefined;
    for (&queries, 0..) |*query, t| for (query, 0..) |*head, h| {
        for (head, 0..) |*v, j| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((j * (h + 1) + t * 3) % 19)) - 9)) / 13;
    };
    for (&keys, 0..) |*key, p| {
        for (key, 0..) |*v, j| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((j * (p + 3) + p) % 23)) - 11)) / 17;
    }
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const q = try g.upload(std.mem.asBytes(&queries));
    const k = try g.upload(std.mem.asBytes(&keys));
    const position = try g.upload(std.mem.asBytes(&pos));
    const ids = try g.alloc(rows * keep);
    var got: [rows][cap]f32 = undefined;
    for (&got) |*row| @memset(row, -1);
    const scores = try g.upload(std.mem.asBytes(&got));
    try check(ht_select_pools(q.ptr, k.ptr, scores.ptr, ids.ptr, width, heads, 4, cap, keep, position.ptr, rows, null, null, g.stream));
    try g.get(std.mem.asBytes(&got), scores);
    for (got, 0..) |row, t| {
        const n = (@as(usize, pos) + t + 1) / 4;
        for (row, 0..) |score, p| {
            if (n <= keep or p >= n) {
                try std.testing.expectEqual(@as(f32, -1), score);
                continue;
            }
            var expected: f64 = 0;
            for (queries[t]) |head| {
                var dot: f64 = 0;
                for (head, keys[p]) |x, y| dot += @as(f64, x) * y;
                expected += @max(0, dot);
            }
            try std.testing.expectApproxEqAbs(expected, @as(f64, score), 2e-5);
        }
    }
}

test "分批矩阵打分复用排序暂存区并保留因果边界和同分顺序" {
    if (!@import("build_options").cuda_linked) return;
    try checkPoolGemm(2049);
    try checkPoolGemm(4099);
}

fn checkPoolGemm(comptime cap: usize) !void {
    const rows = 131;
    const keep = 512;
    const width = 128;
    const heads = 4;
    const pos: i32 = 2040;
    const a = std.testing.allocator;
    const queries = try a.alloc(f32, rows * heads * width);
    defer a.free(queries);
    const keys = try a.alloc(f32, cap * width);
    defer a.free(keys);
    @memset(queries, 0);
    @memset(keys, 0);
    for (0..rows * heads) |i| queries[i * width + width - 1] = @floatFromInt(@as(i32, @intCast(i % 5)) - 2);
    for (0..cap) |p| keys[p * width + width - 1] = @floatFromInt(@as(i32, @intCast(p % 17)) - 8);
    var g = try Graph.init(a);
    defer g.deinit();
    const workspace = try g.alloc(1024 * 1024);
    try check(wk_dense_create(&g.dense, g.stream, workspace.ptr, workspace.len * 4));
    const q = try g.upload(std.mem.sliceAsBytes(queries));
    const k = try g.upload(std.mem.sliceAsBytes(keys));
    try g.put(g.ctl, std.mem.asBytes(&pos));
    const scores = try g.alloc(rows * cap);
    const ids = try g.alloc(rows * keep);
    const size = ht_pool_workspace(cap, keep, rows);
    try std.testing.expect(size >= 16 * heads * cap and size < rows * heads * cap);
    const work = try g.alloc(size);
    const got = try a.alloc(i32, rows * keep);
    defer a.free(got);
    const ref = try a.alloc(i32, rows * keep);
    defer a.free(ref);
    for ([_]P{ null, g.dense }) |handle| {
        try check(ht_select_pools(q.ptr, k.ptr, scores.ptr, ids.ptr, width, heads, 4, cap, keep, g.ctl.ptr, rows, work.ptr, handle, g.stream));
        try g.get(std.mem.sliceAsBytes(if (handle == null) ref else got), ids);
    }
    var values: [cap]f32 = undefined;
    for (0..rows) |r| {
        const visible = (@as(usize, pos) + r + 1) / 4;
        const count = @min(visible, keep);
        try std.testing.expectEqualSlices(i32, ref[r * keep ..][0..count], got[r * keep ..][0..count]);
        if (visible <= keep) continue;
        try g.get(std.mem.asBytes(&values), scores[r * cap ..][0..cap]);
        for (values[0..visible], 0..) |v, p| {
            var sum: f32 = 0;
            for (0..heads) |h| sum += @max(0, keys[p * width + width - 1] * queries[(r * heads + h) * width + width - 1]);
            try std.testing.expectEqual(sum, v);
        }
    }
}

test "批量候选筛选在阈值处按时间截断大量同分池" {
    if (!@import("build_options").cuda_linked) return;
    const rows = 129;
    const cap = 8195;
    const keep = 507;
    const pos: i32 = cap - rows;
    var queries: [rows]f32 = undefined;
    var keys: [cap]f32 = undefined;
    for (&queries, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 3)) - 1);
    for (&keys, 0..) |*v, i| v.* = if (i % 73 == 0) 2 else if (i % 3 == 0) 1 else -1;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const q = try g.upload(std.mem.asBytes(&queries));
    const k = try g.upload(std.mem.asBytes(&keys));
    try g.put(g.ctl, std.mem.asBytes(&pos));
    const scores = try g.alloc(rows * cap);
    const ids = try g.alloc(rows * keep);
    try check(ht_select_pools(q.ptr, k.ptr, scores.ptr, ids.ptr, 1, 1, 1, cap, keep, g.ctl.ptr, rows, null, null, g.stream));
    const got = try std.testing.allocator.alloc(i32, rows * keep);
    defer std.testing.allocator.free(got);
    try g.get(std.mem.sliceAsBytes(got), ids);
    for (queries, 0..) |query, row| {
        const n = @as(usize, pos) + row + 1;
        var emitted: usize = 0;
        for ([_]f32{ 2, 1, 0 }) |score| {
            for (keys[0..n], 0..) |key, id| {
                if (emitted == keep) break;
                if (@max(0, key * query) == score) {
                    try std.testing.expectEqual(@as(i32, @intCast(id)), got[row * keep + emitted]);
                    emitted += 1;
                }
            }
        }
        try std.testing.expectEqual(@as(usize, keep), emitted);
    }
}

test "长上下文候选池排序与按分数和时间顺序枚举一致" {
    if (!@import("build_options").cuda_linked) return;
    const keep = 512;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const queries = try g.upload(std.mem.asBytes(&[2]f32{ 1, 2 }));
    for ([_]usize{ 1066, 2100, 4097, 33072 }) |cap| {
        const keys = try std.testing.allocator.alloc(f32, cap);
        defer std.testing.allocator.free(keys);
        for (keys, 0..) |*v, i| v.* = @floatFromInt((i * 7) % 17);
        const k = try g.upload(std.mem.sliceAsBytes(keys));
        const ids = try g.alloc(2 * keep);
        const Case = struct {
            queries: Vec,
            keys: Vec,
            ids: Vec,
            pools: usize,
            fn build(c: *@This(), graph: *Graph) !void {
                try graph.copy(c.ids, try graph.selectPools(c.queries, c.keys, 1, 1, 1, keep, c.pools, null));
            }
        };
        var c = Case{ .queries = queries, .keys = k, .ids = ids, .pools = cap };
        var slot = Slot{};
        // 直发只启动当前前缀；同一张图重放时则要看到后来追加的池。
        for ([_]usize{ keep - 1, @min(cap - 2, 2001), keep - 1, cap - 2 }, 0..) |start, pass| {
            const pos: i32 = @intCast(start);
            try g.put(g.ctl, std.mem.asBytes(&pos));
            if (pass < 2) {
                c.pools = start + 2;
                try g.runDirect(2, &c, Case.build);
            } else {
                c.pools = cap;
                try g.run(&slot, &c, Case.build);
            }
            var got: [2][keep]i32 = undefined;
            try g.get(std.mem.asBytes(&got), ids);
            for (got, 0..) |row, t| {
                const n = start + t + 1;
                if (n <= keep) {
                    for (row[0..n], 0..) |id, index| try std.testing.expectEqual(@as(i32, @intCast(index)), id);
                    continue;
                }
                var emitted: usize = 0;
                for (0..17) |rank| for (keys[0..n], 0..) |v, index| {
                    if (emitted < keep and v == @as(f32, @floatFromInt(16 - rank))) {
                        try std.testing.expectEqual(@as(i32, @intCast(index)), row[emitted]);
                        emitted += 1;
                    }
                };
                try std.testing.expectEqual(@as(usize, keep), emitted);
            }
        }
    }
}

test "分块词表 argmax 逐行匹配标量，跨块并列取较小下标" {
    if (!@import("build_options").cuda_linked) return;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    for ([_]usize{ 97, 8193 }) |width| {
        const values = try std.testing.allocator.alloc(f32, 3 * width);
        defer std.testing.allocator.free(values);
        @memset(values, -std.math.inf(f32));
        values[width - 1] = -1;
        values[width + 7] = 3;
        values[width * 2 - 8] = 3;
        values[width] = std.math.nan(f32);
        const x = try g.upload(std.mem.sliceAsBytes(values));
        const out = try g.alloc(3);
        g.base = (try g.alloc(1024)).ptr;
        g.cursor = 0;
        g.recording = true;
        try g.argmaxRows(x, width, out);
        var ids: [3]u32 = undefined;
        try g.get(std.mem.asBytes(&ids), out);
        for (ids, 0..) |id, r| {
            var best: f32 = -std.math.inf(f32);
            var expected: usize = 0;
            for (values[r * width ..][0..width], 0..) |v, j| if (v > best) {
                best = v;
                expected = j;
            };
            try std.testing.expectEqual(expected, @as(usize, id));
        }
    }
}

test "门控 RMSNorm 对拍原设备运算和双精度参照，覆盖零行与饱和门" {
    if (!@import("build_options").cuda_linked) return;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    g.recording = true;
    inline for (.{ 128, 67 }) |width| {
        const eps: f32 = 1e-5;
        var values: [3 * width]f32 = undefined;
        var gates: [values.len]f32 = undefined;
        var weights: [width]f32 = undefined;
        for (&values, &gates, 0..) |*v, *gate, i| {
            v.* = if (i < width) 0 else @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.17;
            gate.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 15)) - 7)) * 15;
        }
        for (&weights, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.3;
        const x = try g.upload(std.mem.asBytes(&values));
        const gate = try g.upload(std.mem.asBytes(&gates));
        const w = try g.upload(std.mem.asBytes(&weights));
        const ref = try g.upload(std.mem.asBytes(&values));
        try g.normMulSigmoid(x, gate, w, width, eps);
        try g.norm(ref, ref, w, width, eps);
        try g.mulSigmoid(ref, gate);
        var result: [values.len]f32 = undefined;
        var expected: [values.len]f32 = undefined;
        try g.get(std.mem.asBytes(&result), x);
        try g.get(std.mem.asBytes(&expected), ref);
        try std.testing.expectEqualSlices(f32, &expected, &result);
        for (0..3) |r| {
            var ss: f64 = 0;
            for (values[r * width ..][0..width]) |v| ss += @as(f64, v) * v;
            for (0..width) |j| {
                const i = r * width + j;
                const y = @as(f64, values[i]) * weights[j] / @sqrt(ss / width + eps) / (1 + @exp(-@as(f64, gates[i])));
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(y)), result[i], 2e-6);
            }
        }
    }
}

test "行广播及配对拼接逐行匹配标量，覆盖非整块列和不同重复数" {
    if (!@import("build_options").cuda_linked) return;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const width = 259;
    const rows = 3;
    var input: [rows * width]f32 = undefined;
    var extra: [rows * width * 4]f32 = undefined;
    for (&input, 0..) |*x, i| x.* = @floatFromInt(i + 1);
    for (&extra, 0..) |*x, i| x.* = -@as(f32, @floatFromInt(i + 1));
    const src = try g.upload(std.mem.asBytes(&input));
    const pairs = try g.upload(std.mem.asBytes(&extra));
    const dst = try g.alloc(extra.len * 2);
    g.recording = true;
    for ([_]usize{ 1, 4 }) |repeat| {
        for ([_]bool{ false, true }) |paired| {
            const stride: usize = if (paired) 2 * width else width;
            const out = dst[0 .. rows * repeat * stride];
            try g.broadcastRows(out, src, if (paired) pairs[0 .. rows * repeat * width] else null, width, repeat);
            var result: [extra.len * 2]f32 = undefined;
            try g.get(std.mem.sliceAsBytes(result[0..out.len]), out);
            for (0..rows * repeat) |r| {
                try std.testing.expectEqualSlices(f32, input[r / repeat * width ..][0..width], result[r * stride ..][0..width]);
                if (paired) try std.testing.expectEqualSlices(f32, extra[r * width ..][0..width], result[r * stride + width ..][0..width]);
            }
        }
    }
}

test "分段缩放激活逐元素对拍，覆盖单行、跨线程块的行尾及无尾段" {
    if (!@import("build_options").cuda_linked) return;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const width = 263;
    const max_rows = 5;
    var host: [max_rows * width]f32 = undefined;
    for (&host, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 101)) - 50)) * 0.31;
    const x = try g.alloc(host.len);
    const work = try g.alloc(host.len + 64);
    const reference = try g.alloc(host.len);
    g.base = work.ptr;
    g.recording = true;
    for ([_][2]usize{ .{ 1, 257 }, .{ 5, 257 }, .{ 5, width } }) |shape| {
        const rows, const split = shape;
        try g.put(x, std.mem.sliceAsBytes(host[0 .. width * rows]));
        try g.put(reference, std.mem.sliceAsBytes(host[0 .. width * rows]));
        g.cursor = 0;
        const parts = try g.scaledSiluSplit(x[0 .. width * rows], width, split, 0.25);
        try g.scaleInPlace(reference[0 .. width * rows], 0.25);
        try g.silu(reference[0 .. width * rows]);
        var got: [host.len]f32 = undefined;
        var ref: [host.len]f32 = undefined;
        try g.get(std.mem.sliceAsBytes(got[0..parts[0].len]), parts[0]);
        try g.get(std.mem.sliceAsBytes(ref[0 .. width * rows]), reference);
        for (0..rows) |r| for (0..split) |j| {
            const scaled = host[r * width + j] * 0.25;
            try std.testing.expectApproxEqAbs(scaled / (1 + @exp(-scaled)), got[r * split + j], 2e-6);
            try std.testing.expectEqual(ref[r * width + j], got[r * split + j]);
        };
        if (parts[1].len > 0) {
            try g.get(std.mem.sliceAsBytes(got[0..parts[1].len]), parts[1]);
            for (0..rows) |r| try std.testing.expectEqualSlices(f32, host[r * width + split ..][0 .. width - split], got[r * (width - split) ..][0 .. width - split]);
        }
    }
}

test "批量膨胀卷积逐行对拍，覆盖历史回绕、未满历史和单抽头" {
    if (!@import("build_options").cuda_linked) return;
    const width = 137;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const pos: i32 = 31;
    const offset = 2;
    const position = try g.upload(std.mem.asBytes(&pos));
    inline for (.{ .{ 4, 1, 19 }, .{ 5, 7, 17 }, .{ 1, 1, 16 } }) |shape| {
        const taps, const dil, const rows = shape;
        const span = (taps - 1) * dil;
        var raw: [rows * width]f32 = undefined;
        var weights: [width * taps]f32 = undefined;
        var history: [@max(span, 1) * width]f32 = undefined;
        for (&raw, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i % 631)) * 0.09);
        for (&history, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i % 511)) * 0.07);
        for (&weights, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 19)) / 13 - 0.6;
        const x = try g.upload(std.mem.asBytes(&raw));
        const w = try g.upload(std.mem.asBytes(&weights));
        const hist = try g.upload(std.mem.asBytes(&history));
        const out = try g.alloc(raw.len);
        try check(ht_dilated_conv(x.ptr, out.ptr, hist.ptr, w.ptr, width, taps, dil, rows, position.ptr, offset, g.stream));
        var values: [raw.len]f32 = undefined;
        try g.get(std.mem.asBytes(&values), out);
        for (0..rows) |r| for (0..width) |j| {
            const t = pos + offset + r;
            const cur = raw[r * width + j];
            var z: f64 = @as(f64, cur) * weights[j * taps + taps - 1];
            if (span > 0) {
                for (0..taps - 1) |k| z += @as(f64, weights[j * taps + k]) * history[(t + k * dil) % span * width + j];
                history[t % span * width + j] = cur;
            }
            try std.testing.expectApproxEqAbs(z / (1 + @exp(-z)), @as(f64, values[r * width + j]), 2e-6);
        };
        var got: [history.len]f32 = undefined;
        try g.get(std.mem.asBytes(&got), hist);
        try std.testing.expectEqualSlices(f32, &history, &got);
    }
}

test "多行验证卷积逐行写快照并与单行结果一致" {
    if (!@import("build_options").cuda_linked) return;
    const width = 131;
    const taps = 4;
    const dil = 1;
    const span = (taps - 1) * dil;
    const rows = 3;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const pos_value: u32 = 37;
    const ctl = @import("../../backend.zig").GraphCtl{ .pos = pos_value };
    try g.put(g.ctl, std.mem.asBytes(&ctl));
    var raw: [rows * width]f32 = undefined;
    var weights: [width * taps]f32 = undefined;
    var history: [span * width]f32 = undefined;
    for (&raw, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i % 431)) * 0.07);
    for (&history, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i % 389)) * 0.05);
    for (&weights, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 23)) / 11 - 0.8;
    const x = try g.upload(std.mem.asBytes(&raw));
    const w = try g.upload(std.mem.asBytes(&weights));
    const hist = try g.upload(std.mem.asBytes(&history));
    const before = try g.alloc(span * width * (rows - 1));
    g.recording = true;
    try g.dilatedConvVerify(x, hist, before, null, w.ptr[0 .. width * taps], width, taps, dil, rows, true);
    g.recording = false;
    var values: [rows * width]f32 = undefined;
    var snaps: [(rows - 1) * span * width]f32 = undefined;
    var final_hist: [span * width]f32 = undefined;
    try g.get(std.mem.asBytes(&values), x);
    try g.get(std.mem.asBytes(&snaps), before);
    try g.get(std.mem.asBytes(&final_hist), hist);
    var ref_hist = history;
    for (0..rows) |r| {
        for (0..width) |j| {
            const t = pos_value + r;
            const cur = raw[r * width + j];
            var z: f64 = @as(f64, cur) * weights[j * taps + taps - 1];
            for (0..taps - 1) |k| z += @as(f64, weights[j * taps + k]) * ref_hist[(t + k * dil) % span * width + j];
            ref_hist[t % span * width + j] = cur;
            try std.testing.expectApproxEqAbs(z / (1 + @exp(-z)), @as(f64, values[r * width + j]), 2e-6);
        }
        if (r < rows - 1) {
            for (0..span * width) |i|
                try std.testing.expectApproxEqAbs(ref_hist[i], snaps[r * span * width + i], 1e-6);
        }
    }
    for (ref_hist, final_hist) |z, got| try std.testing.expectApproxEqAbs(z, got, 1e-6);
}

test "分块递推的输出、首行快照和末行状态与双精度逐行参照一致" {
    if (!@import("build_options").cuda_linked) return;
    const dim = 128;
    const rows = 9;
    const nk = 2;
    const nv = 4;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var q: [rows * nk * dim]f32 = undefined;
    var k: [q.len]f32 = undefined;
    var v: [rows * nv * dim]f32 = undefined;
    var initial: [nv * dim * dim]f32 = undefined;
    for (&q, &k, 0..) |*qi, *ki, i| {
        qi.* = @sin(@as(f32, @floatFromInt(i)) * 0.11) * 0.1;
        ki.* = @cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.1;
    }
    for (&v, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.21);
    for (&initial, 0..) |*x, i| x.* = @cos(@as(f32, @floatFromInt(i % 79)) * 0.13);
    const gamma: [rows * nv]f32 = @splat(0.91);
    const beta: [rows * nv]f32 = @splat(0.32);
    const state = try g.upload(std.mem.asBytes(&initial));
    const query = try g.upload(std.mem.asBytes(&q));
    const key = try g.upload(std.mem.asBytes(&k));
    const value = try g.upload(std.mem.asBytes(&v));
    const decay = try g.upload(std.mem.asBytes(&gamma));
    const gain = try g.upload(std.mem.asBytes(&beta));
    const stride = (2 * nk + nv) * dim;
    var interleaved: [rows * stride]f32 = undefined;
    for (0..rows) |r| {
        const row = interleaved[r * stride ..][0..stride];
        @memcpy(row[0 .. nk * dim], q[r * nk * dim ..][0 .. nk * dim]);
        @memcpy(row[nk * dim ..][0 .. nk * dim], k[r * nk * dim ..][0 .. nk * dim]);
        @memcpy(row[2 * nk * dim ..], v[r * nv * dim ..][0 .. nv * dim]);
    }
    const qkv = try g.upload(std.mem.asBytes(&interleaved));
    g.recording = true;
    try g.l2(query, dim, 1e-6);
    try g.l2(key, dim, 1e-6);
    try g.l2Strided(qkv, stride, 2 * nk, dim, 1e-6);
    try g.get(std.mem.asBytes(&q), query);
    try g.get(std.mem.asBytes(&k), key);
    const snap = try g.alloc(state.len);
    const out = try g.alloc(v.len);
    g.base = out.ptr;
    _ = try g.deltaRows(state, query, key, value, decay, gain, snap, dim, nk, nv);
    var actual: [v.len]f32 = undefined;
    var first: [initial.len]f32 = undefined;
    var last: [initial.len]f32 = undefined;
    try g.get(std.mem.asBytes(&actual), out);
    try g.get(std.mem.asBytes(&first), snap);
    try g.get(std.mem.asBytes(&last), state);
    // 交错输入与连续输入共享同一参照；短验证批次另验逐行分支及首行快照。
    try g.put(state, std.mem.asBytes(&initial));
    g.cursor = 0;
    const prefill_out = try g.deltaRowsStrided(state, qkv, qkv[nk * dim ..], qkv[2 * nk * dim ..], decay, gain, null, dim, nk, nv, stride, stride);
    var prefill: [v.len]f32 = undefined;
    var final_state: [initial.len]f32 = undefined;
    try g.get(std.mem.asBytes(&prefill), prefill_out);
    try g.get(std.mem.asBytes(&final_state), state);
    try g.put(state, std.mem.asBytes(&initial));
    g.cursor = 0;
    const verify_out = try g.deltaRowsStrided(state, qkv, qkv[nk * dim ..], qkv[2 * nk * dim ..], decay[0 .. 2 * nv], gain[0 .. 2 * nv], snap, dim, nk, nv, stride, stride);
    var verify: [2 * nv * dim]f32 = undefined;
    var verify_snap: [initial.len]f32 = undefined;
    try g.get(std.mem.asBytes(&verify), verify_out);
    try g.get(std.mem.asBytes(&verify_snap), snap);
    for (verify, actual[0..verify.len]) |y, ref| try std.testing.expectApproxEqAbs(ref, y, 2e-6);
    for (verify_snap, first) |z, ref| try std.testing.expectApproxEqAbs(ref, z, 2e-6);
    // 多行验证快照：每一行之后各存一段，按前缀回滚时直接取第 a 段。
    const snaps = try g.alloc(initial.len * 2);
    try g.put(state, std.mem.asBytes(&initial));
    g.cursor = 0;
    const snaps_out = try g.deltaRowsStridedSnaps(state, qkv, qkv[nk * dim ..], qkv[2 * nk * dim ..], decay[0 .. 3 * nv], gain[0 .. 3 * nv], snaps, dim, nk, nv, stride, stride);
    var snap_got: [2 * initial.len]f32 = undefined;
    var snaps_verify: [3 * nv * dim]f32 = undefined;
    try g.get(std.mem.asBytes(&snap_got), snaps);
    try g.get(std.mem.asBytes(&snaps_verify), snaps_out);
    for (snap_got[0..initial.len], first) |z, ref| try std.testing.expectApproxEqAbs(ref, z, 2e-6);
    for (snaps_verify, actual[0..snaps_verify.len]) |y, ref| try std.testing.expectApproxEqAbs(ref, y, 2e-6);
    const state2 = try g.upload(std.mem.asBytes(&initial));
    g.cursor = 0;
    _ = try g.deltaRowsStrided(state2, qkv, qkv[nk * dim ..], qkv[2 * nk * dim ..], decay[0..nv], gain[0..nv], null, dim, nk, nv, stride, stride);
    g.cursor = 0;
    _ = try g.deltaRowsStrided(state2, qkv[stride..], qkv[stride + nk * dim ..], qkv[stride + 2 * nk * dim ..], decay[nv .. 2 * nv], gain[nv .. 2 * nv], null, dim, nk, nv, stride, stride);
    var after_row1: [initial.len]f32 = undefined;
    try g.get(std.mem.asBytes(&after_row1), state2);
    for (after_row1, snap_got[initial.len..]) |z, ref| try std.testing.expectApproxEqAbs(ref, z, 2e-6);
    for (0..nv * dim) |j| {
        var col: [dim]f64 = undefined;
        for (&col, 0..) |*z, i| z.* = initial[j * dim + i];
        for (0..rows) |r| {
            const ki = (r * nk + (j / dim) % nk) * dim;
            var dot: f64 = 0;
            for (col, 0..) |z, i| dot += z * k[ki + i];
            const gidx = r * nv + j / dim;
            const vidx = r * nv * dim + j;
            const d = beta[gidx] * (v[vidx] - gamma[gidx] * dot);
            var result: f64 = 0;
            for (&col, 0..) |*z, i| {
                z.* = gamma[gidx] * z.* + d * k[ki + i];
                result += z.* * q[ki + i];
                if (r == 0 or r == rows - 1) {
                    const got = if (r == 0) first[j * dim + i] else last[j * dim + i];
                    try std.testing.expectApproxEqAbs(z.*, @as(f64, got), 2e-6);
                    if (r == rows - 1) try std.testing.expectApproxEqAbs(z.*, @as(f64, final_state[j * dim + i]), 2e-6);
                }
            }
            for ([_]f32{ actual[vidx], prefill[vidx] }) |y|
                try std.testing.expectApproxEqAbs(result / @sqrt(@as(f64, dim)), @as(f64, y), 2e-6);
        }
    }
}

test "四流门控残差按词元共享输入，各流保留各自的门和原值" {
    if (!@import("build_options").cuda_linked) return;
    const rows = 129;
    const width = 260;
    const a = std.testing.allocator;
    const input = try a.alloc(f32, rows * width);
    defer a.free(input);
    const residual = try a.alloc(f32, rows * 4 * width);
    defer a.free(residual);
    var gates: [rows * 4]f32 = undefined;
    for (&gates, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) - 6;
    for (input, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 71)) / 32;
    for (residual, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) / 16;
    var g = try Graph.init(a);
    defer g.deinit();
    const dst = try g.upload(std.mem.sliceAsBytes(residual));
    const src = try g.upload(std.mem.sliceAsBytes(input));
    const gate = try g.upload(std.mem.asBytes(&gates));
    try check(ht_gated_add(dst.ptr, src.ptr, gate.ptr, width, 4, rows, 0.25, 2, g.stream));
    const got = try a.alloc(f32, residual.len);
    defer a.free(got);
    try g.get(std.mem.sliceAsBytes(got), dst);
    for (residual, got, 0..) |old, result, i| {
        const gain = 2 / (1 + @exp(-0.25 * gates[i / width]));
        const x = input[i / (4 * width) * width + i % width];
        try std.testing.expectApproxEqAbs(old + gain * x, result, 1e-6);
    }
}

test "加权行与双门残差融合覆盖八槽、各流独立门和尾列" {
    if (!@import("build_options").cuda_linked) return;
    try checkWeightedGatedAdd(3, 131);
    try checkWeightedGatedAdd(128, 36);
}

fn checkWeightedGatedAdd(comptime rows: usize, comptime width: usize) !void {
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    var values: [rows * 8 * width]f32 = undefined;
    var weights: [rows * 8]f32 = undefined;
    var shared: [rows * width]f32 = undefined;
    var gates: [rows * 4]f32 = undefined;
    var dst: [rows * 4 * width]f32 = undefined;
    var shared_gate: [rows]f32 = undefined;
    for (&shared_gate, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 2;
    for (&values, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 53)) / 16 - 1;
    for (&weights, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) / 16;
    for (&shared, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 37)) / 8 - 2;
    for (&gates, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 23)) - 5;
    for (&dst, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 19)) / 8;
    const out = try g.upload(std.mem.asBytes(&dst));
    g.recording = true;
    try g.weightedGatedAdd(out, try g.upload(std.mem.asBytes(&values)), try g.upload(std.mem.asBytes(&weights)), try g.upload(std.mem.asBytes(&shared)), try g.upload(std.mem.asBytes(&shared_gate)), try g.upload(std.mem.asBytes(&gates)), width);
    var result: [dst.len]f32 = undefined;
    try g.get(std.mem.asBytes(&result), out);
    for (result, 0..) |y, i| {
        const row = i / (4 * width);
        const col = i % width;
        var sum: f64 = 0;
        for (0..8) |slot| sum += @as(f64, weights[row * 8 + slot]) * values[(row * 8 + slot) * width + col];
        sum += shared[row * width + col] / (1 + @exp(-@as(f64, shared_gate[row])));
        const expected = dst[i] + 2 * sum / (1 + @exp(-0.25 * @as(f64, gates[i / width])));
        try std.testing.expectApproxEqAbs(expected, @as(f64, y), 2e-6);
    }
}

test "分片稀疏注意力与双精度归约一致，覆盖乱序池、未满池和两段输出通道" {
    if (!@import("build_options").cuda_linked) return;
    try checkIndexedHalf(2, 1, 2, 132, 3, 2e-5);
    // 16 头 × 2 KV 走 tensor-core 内核：Q 与 P 舍入到 fp16（实测最大偏差 5.7e-5），容差取 fp16 舍入量级；
    // 池索引、分片边界或 softmax 的结构性错误偏差在 1e-2 以上，仍会被抓到。
    try checkIndexedHalf(16, 2, 2, 132, 3, 2e-4);
    try checkIndexedHalf(16, 2, 129, 32, 2, 2e-4);
    try checkIndexedHalf(8, 2, 2, 2048, 5, 2e-5);
    try checkIndexedHalf(16, 2, 1, 132, 33, 2e-4);
    // 空索引表示完整因果前缀，包含末尾不足 16 行的分片。
    try checkIndexedHalf(16, 2, 2, 0, 24, 2e-4);
    // q8_0 KV 在 batch≥128 时解码进同一 fp16 瓦片走 tensor-core 路径；
    // 小行数仍走 generic 分片，二者都要与 f64 参照一致。
    try checkIndexedQ8(16, 2, 129, 32, 2, 5e-4);
    try checkIndexedQ8(16, 2, 2, 132, 3, 1e-4);
}

fn checkIndexedHalf(comptime heads: usize, comptime kv: usize, comptime rows: usize, comptime budget: usize, comptime splits: usize, comptime tol: f64) !void {
    const hd = 256;
    const ratio = 4;
    const dense = budget == 0;
    const start: i32 = if (dense) 527 else budget + 13;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const keys = try std.testing.allocator.alloc(f16, (start + rows) * kv * hd);
    defer std.testing.allocator.free(keys);
    const values = try std.testing.allocator.alloc(f16, keys.len);
    defer std.testing.allocator.free(values);
    for (keys, values, 0..) |*k, *v, i| {
        k.* = @floatCast(@sin(@as(f32, @floatFromInt(i % 8191)) * 0.013));
        v.* = @floatCast(@cos(@as(f32, @floatFromInt(i % 8179)) * 0.017));
    }
    const queries = try std.testing.allocator.alloc(f32, rows * heads * hd);
    defer std.testing.allocator.free(queries);
    for (queries, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.019);
    var selected: [rows * (budget / ratio)]i32 = undefined;
    for (&selected, 0..) |*id, i| id.* = @intCast((i * 5) % (start / ratio));
    const k = try g.upload(std.mem.sliceAsBytes(keys));
    const v = try g.upload(std.mem.sliceAsBytes(values));
    const q = try g.upload(std.mem.sliceAsBytes(queries));
    const ids = if (dense) null else (try g.upload(std.mem.asBytes(&selected))).ptr;
    const position = try g.upload(std.mem.asBytes(&start));
    const out = try g.alloc(queries.len);
    const part = try g.alloc(rows * heads * splits * (hd + 2));
    try check(ht_indexed_causal(q.ptr, q.ptr, k.ptr, v.ptr, out.ptr, ids, position.ptr, heads, kv, hd, if (dense) 1 else ratio, if (dense) start + rows else budget, 0, rows, part.ptr, splits, g.stream));
    const got = try std.testing.allocator.alloc(f32, queries.len);
    defer std.testing.allocator.free(got);
    try g.get(std.mem.sliceAsBytes(got), out);
    for (0..rows) |r| for (0..heads) |h| {
        var sum: [hd]f64 = @splat(0);
        var mass: f64 = 0;
        const n = start + r + 1;
        const off = (r * heads + h) * hd;
        for (0..if (dense) n else budget + n % ratio) |j| {
            const row = if (dense) j else if (j < budget) @as(usize, @intCast(selected[r * (budget / ratio) + j / ratio])) * ratio + j % ratio else n / ratio * ratio + j - budget;
            const kv_off = (row * kv + h / (heads / kv)) * hd;
            var dot: f64 = 0;
            for (0..hd) |i| dot += @as(f64, queries[off + i]) * @as(f64, keys[kv_off + i]);
            const weight = @exp(dot / @sqrt(@as(f64, hd)));
            mass += weight;
            for (&sum, 0..) |*x, i| x.* += weight * @as(f64, values[kv_off + i]);
        }
        for (sum, 0..) |x, i| try std.testing.expectApproxEqAbs(x / mass / (1 + @exp(-@as(f64, queries[off + i]))), @as(f64, got[off + i]), tol);
    };
}

fn checkIndexedQ8(comptime heads: usize, comptime kv: usize, comptime rows: usize, comptime budget: usize, comptime splits: usize, comptime tol: f64) !void {
    const hd = 256;
    const ratio = 4;
    const start: i32 = budget + 13;
    const nrows = start + rows;
    const row_bytes = (kv * hd / 32) * 34;
    const kbytes = try std.testing.allocator.alloc(u8, nrows * row_bytes);
    defer std.testing.allocator.free(kbytes);
    const vbytes = try std.testing.allocator.alloc(u8, nrows * row_bytes);
    defer std.testing.allocator.free(vbytes);
    for (0..nrows) |r| for (0..kv * hd / 32) |blk| {
        const off = r * row_bytes + blk * 34;
        const scale: f16 = @floatCast(0.015625 + 0.00390625 * @as(f32, @floatFromInt((r * 7 + blk * 3) % 5)));
        std.mem.writeInt(u16, kbytes[off..][0..2], @bitCast(scale), .little);
        std.mem.writeInt(u16, vbytes[off..][0..2], @bitCast(scale), .little);
        for (0..32) |j| {
            const kq: i8 = @intCast(@as(i32, @intCast((r * 13 + blk * 5 + j * 7) % 31)) - 15);
            const vq: i8 = @intCast(@as(i32, @intCast((r * 11 + blk * 3 + j * 9) % 31)) - 15);
            kbytes[off + 2 + j] = @bitCast(kq);
            vbytes[off + 2 + j] = @bitCast(vq);
        }
    };
    const queries = try std.testing.allocator.alloc(f32, rows * heads * hd);
    defer std.testing.allocator.free(queries);
    for (queries, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.019);
    var selected: [rows * (budget / ratio)]i32 = undefined;
    for (&selected, 0..) |*id, i| id.* = @intCast((i * 5) % (start / ratio));
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const k = try g.upload(kbytes);
    const v = try g.upload(vbytes);
    const q = try g.upload(std.mem.sliceAsBytes(queries));
    const ids = (try g.upload(std.mem.asBytes(&selected))).ptr;
    const position = try g.upload(std.mem.asBytes(&start));
    const out = try g.alloc(queries.len);
    const part = try g.alloc(rows * heads * splits * (hd + 2));
    try check(ht_indexed_causal(q.ptr, q.ptr, k.ptr, v.ptr, out.ptr, ids, position.ptr, heads, kv, hd, ratio, budget, 1, rows, part.ptr, splits, g.stream));
    const got = try std.testing.allocator.alloc(f32, queries.len);
    defer std.testing.allocator.free(got);
    try g.get(std.mem.sliceAsBytes(got), out);
    for (0..rows) |r| for (0..heads) |h| {
        var sum: [hd]f64 = @splat(0);
        var mass: f64 = 0;
        const n = start + r + 1;
        const off = (r * heads + h) * hd;
        const kh = h / (heads / kv);
        for (0..budget + n % ratio) |j| {
            const row = if (j < budget) @as(usize, @intCast(selected[r * (budget / ratio) + j / ratio])) * ratio + j % ratio else n / ratio * ratio + j - budget;
            const base = (row * kv + kh) * (hd / 32) * 34;
            var dot: f64 = 0;
            for (0..hd) |i| {
                const boff = base + (i / 32) * 34;
                const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, kbytes[boff..][0..2], .little))));
                const qv: i8 = @bitCast(kbytes[boff + 2 + i % 32]);
                dot += @as(f64, queries[off + i]) * @as(f64, scale) * @as(f64, @floatFromInt(qv));
            }
            const weight = @exp(dot / @sqrt(@as(f64, hd)));
            mass += weight;
            for (0..hd) |i| {
                const boff = base + (i / 32) * 34;
                const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, vbytes[boff..][0..2], .little))));
                const qv: i8 = @bitCast(vbytes[boff + 2 + i % 32]);
                sum[i] += weight * @as(f64, scale) * @as(f64, @floatFromInt(qv));
            }
        }
        for (sum, 0..) |x, i| try std.testing.expectApproxEqAbs(x / mass / (1 + @exp(-@as(f64, queries[off + i]))), @as(f64, got[off + i]), tol);
    };
}

test "短批四流的归一化与逐行双精度参照一致" {
    if (!@import("build_options").cuda_linked) return;
    const width = 2048;
    const streams = 4;
    const rows = 8;
    const eps = 1e-6;
    var graph = try Graph.init(std.testing.allocator);
    defer graph.deinit();
    var input: [rows * width]f32 = undefined;
    var weights: [streams * width]f32 = undefined;
    for (&input, 0..) |*x, i| x.* = if (i < width) 0 else @as(f32, @floatFromInt(@as(i32, @intCast(i % 107)) - 53)) / 32;
    for (&weights, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 17)) / 16;
    const values = try graph.upload(std.mem.asBytes(&input));
    const scale = try graph.upload(std.mem.asBytes(&weights));
    graph.recording = true;
    try graph.streamNorm(values, values, scale, width, eps);
    var actual: [input.len]f32 = undefined;
    try graph.get(std.mem.asBytes(&actual), values);
    for (0..rows) |r| {
        const row = input[r * width ..][0..width];
        var squares: f64 = 0;
        for (row) |x| squares += @as(f64, x) * x;
        const inv = 1 / @sqrt(squares / width + eps);
        for (row, 0..) |x, j| try std.testing.expectApproxEqAbs(@as(f64, x) * inv * weights[(r % streams) * width + j], @as(f64, actual[r * width + j]), 2e-6);
    }
}

test "分组门控投影与独立投影逐槽一致，SwiGLU 量化结果含半组和" {
    if (!@import("build_options").cuda_linked) return;
    try checkGroupedProjection(256, .iq3_xxs, .q4_k);
    try checkGroupedProjection(256, .q4_k, .iq3_s);
    try checkGroupedProjection(256, .iq4_xs, .q4_k);
    try checkGroupedProjection(256, .iq3_s, .iq3_s);
    try checkGroupedProjection(512, .iq3_xxs, .iq3_s);
}

fn checkGroupedProjection(comptime dim: usize, comptime gate_kind: @import("../../gguf.zig").TensorType, comptime down: @import("../../gguf.zig").TensorType) !void {
    const a = std.testing.allocator;
    var graph = try Graph.init(a);
    defer graph.deinit();
    try check(wk_launch_init_tables(graph.stream));
    defer wk_launch_deinit_tables();
    const experts = 8;
    const repeat = 2;
    const kinds = [_]@TypeOf(down){ gate_kind, gate_kind, down };
    var matrices: [3]b.Matrix = undefined;
    for (&matrices, kinds, 0..) |*m, kind, j| {
        const block_size = @import("../../gguf.zig").blockBytes(kind);
        const bytes = try a.alloc(u8, experts * dim * (dim / 256) * block_size);
        defer a.free(bytes);
        for (0..bytes.len / block_size) |r| {
            const w = bytes[r * block_size ..][0..block_size];
            for (w, 0..) |*byte, i| byte.* = @truncate(i * 31 + r * 17 + j * 7 + (r / 13));
            std.mem.writeInt(u16, w[0..2], @bitCast(@as(f16, 0.0009765625)), .little);
            if (kind == .q4_k) std.mem.writeInt(u16, w[2..4], @bitCast(@as(f16, 0.00048828125)), .little);
        }
        const device = try graph.upload(bytes);
        m.* = .{ .kind = kind, .rows = dim, .cols = dim, .planes = experts, .device = @ptrCast(device.ptr), .bytes = @as([*]const u8, @ptrCast(device.ptr))[0..bytes.len] };
    }
    for ([_]usize{ 8, 16, 66, 158, 286 }) |count| {
        const ids = try a.alloc(i32, count);
        defer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast((3 * i + i / 5) % experts);
        const indices = try graph.upload(std.mem.sliceAsBytes(ids));
        const input = try a.alloc(f32, count / repeat * dim);
        defer a.free(input);
        for (input, 0..) |*v, i| v.* = if (i < dim) 0 else @sin(@as(f32, @floatFromInt(i % 997)) * 0.037);
        const x = try graph.upload(std.mem.sliceAsBytes(input));
        const expected = try graph.alloc(count * dim);
        const actual = try graph.alloc(expected.len);
        const Ctx = struct {
            m: [3]b.Matrix,
            x: Vec,
            ids: Vec,
            expected: Vec,
            actual: Vec,
            fn build(c: @This(), g: *Graph) !void {
                const gate = try g.indexed(c.m[0], c.x, c.ids, repeat);
                const up = try g.indexed(c.m[1], c.x, c.ids, repeat);
                try g.swiglu(gate, up);
                try g.copy(c.expected, try g.indexed(c.m[2], gate, c.ids, 1));
                try g.copy(c.actual, (try g.indexedSwiGLU(c.m[0], c.m[1], c.m[2], c.x, c.ids, repeat)).?);
            }
        };
        var slot: Slot = .{};
        try graph.run(&slot, Ctx{ .m = matrices, .x = x, .ids = indices, .expected = expected, .actual = actual }, Ctx.build);
        const ref = try a.alloc(f32, expected.len);
        defer a.free(ref);
        const got = try a.alloc(f32, expected.len);
        defer a.free(got);
        try graph.get(std.mem.sliceAsBytes(ref), expected);
        try graph.get(std.mem.sliceAsBytes(got), actual);
        try std.testing.expect(@abs(ref[3 * dim]) > 0);
        try std.testing.expectEqualSlices(f32, ref, got);
    }
}

test "短批 Q8 门控同时量化及投影与标量一致" {
    if (!@import("build_options").cuda_linked) return;
    const width = 67;
    const cols = 256;
    var g = try Graph.init(std.testing.allocator);
    defer g.deinit();
    const bytes = try std.testing.allocator.alloc(u8, 4 * width * 272);
    defer std.testing.allocator.free(bytes);
    var inputs: [2 * cols]f32 = undefined;
    var residual: [2 * 4 * width]f32 = undefined;
    for (&inputs, 0..) |*v, i| {
        const block = i / 32;
        const q: i16 = if (i % 32 == 0) -127 else @as(i16, @intCast(i % 83)) - 41;
        v.* = @as(f32, @floatFromInt(q)) * (if (block % 7 == 0) @as(f32, 0) else if (block % 2 == 0) @as(f32, 0x1p-7) else @as(f32, 0x1p-6));
    }
    for (0..4 * width * 8) |bidx| {
        const block = bytes[bidx * 34 ..][0..34];
        std.mem.writeInt(u16, block[0..2], @bitCast(@as(f16, 0x1p-6)), .little);
        for (block[2..], 0..) |*v, j| v.* = @bitCast(@as(i8, @intCast((j + bidx) % 13)) - 6);
    }
    for (&residual, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 29)) / 16 - 1;
    const w = try g.upload(bytes);
    const x = try g.upload(std.mem.asBytes(&inputs));
    const res = try g.upload(std.mem.asBytes(&residual));
    const out = try g.alloc(2 * width);
    for (1..3) |rows| {
        try check(wk_project_q8_gate_mean(@ptrCast(w.ptr), x.ptr, res.ptr, out.ptr, width, ci(rows), g.stream));
        var actual: [2 * width]f32 = undefined;
        try g.get(std.mem.sliceAsBytes(actual[0 .. rows * width]), out);
        for (actual[0 .. rows * width], 0..) |y, i| {
            const row = i / width;
            var sum: f64 = 0;
            for (0..4) |stream| {
                const channel = stream * width + i % width;
                var dot: f64 = 0;
                for (inputs[row * cols ..][0..cols], 0..) |v, j| {
                    const q: i8 = @bitCast(bytes[(channel * 8 + j / 32) * 34 + 2 + j % 32]);
                    dot += @as(f64, v) * @as(f64, @floatFromInt(q)) / 64;
                }
                sum += residual[row * 4 * width + channel] / (1 + @exp(-dot));
            }
            try std.testing.expectApproxEqAbs(sum / 4, @as(f64, y), 2e-6);
        }
    }
}

test "四流投影加权平均的缓存和直接展开均与逐通道标量一致" {
    if (!@import("build_options").cuda_linked) return;
    const rows = 512;
    const width = 64;
    const rank = 256;
    const a = std.testing.allocator;
    const weights = try a.alloc(u8, 4 * width * (rank / 32) * 34);
    defer a.free(weights);
    @memset(weights, 0);
    // 各行的八个量化块各取一个不同位置，同时覆盖两个半片和全部 K 块。
    for (0..4 * width) |c| for (0..8) |k| {
        const block = weights[(c * 8 + k) * 34 ..][0..34];
        std.mem.writeInt(u16, block[0..2], @bitCast(@as(f16, 0.25)), .little);
        block[2 + (c + 7 * k) % 32] = @intCast(1 + c % 5);
    };
    const input = try a.alloc(f32, rows * rank);
    defer a.free(input);
    // 每个激活块的峰值是 127/64，让 Q8 回退和 BF16 张量核共享同一组精确输入。
    for (input, 0..) |*v, i| {
        const sample: i32 = if (i % 32 == 0) 127 else @as(i32, @intCast((i + i / rank) % 31)) - 15;
        v.* = @as(f32, @floatFromInt(sample)) / 64;
    }
    const residual = try a.alloc(f32, rows * 4 * width);
    defer a.free(residual);
    for (residual, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 101)) / 32;
    const Case = struct {
        m: b.Matrix,
        input: Vec,
        residual: Vec,
        y: Vec,
        norm: ?Vec = null,
        inv: ?Vec = null,
        fn run(c: *@This(), g: *Graph) !void {
            const result = if (c.inv != null) try g.fusedGate(c.m, c.input, c.residual, width, c.norm, c.inv) else try g.projectedSigmoidMean(c.m, c.input, c.residual, width, 4);
            try g.copy(c.y, result);
        }
    };
    var g = try Graph.init(a);
    defer g.deinit();
    const device = try g.upload(weights);
    var c = Case{ .m = .{ .bytes = weights, .device = @ptrCast(device.ptr), .rows = 4 * width, .cols = rank, .planes = 1, .kind = .q8_0 }, .input = try g.upload(std.mem.sliceAsBytes(input)), .residual = try g.upload(std.mem.sliceAsBytes(residual)), .y = try g.alloc(rows * width) };
    const result = try a.alloc(f32, rows * width);
    defer a.free(result);
    for (0..4) |pass| {
        if (pass == 3) {
            if (kernelComputeCapability() < 800) break;
            c.norm = try g.upload(std.mem.sliceAsBytes(residual[0 .. 4 * width]));
            c.inv = try g.upload(std.mem.sliceAsBytes(input[0 .. 4 * rows]));
        }
        if (pass == 1) g.beginReadOnlyProjections();
        try g.runDirect(rows, &c, Case.run);
        try g.get(std.mem.sliceAsBytes(result), c.y);
        for (result, 0..) |v, i| {
            const t = i / width;
            var sum: f32 = 0;
            for (0..4) |s| {
                const cidx = s * width + i % width;
                var dot: f32 = 0;
                for (0..8) |k| dot += input[t * rank + 32 * k + (cidx + 7 * k) % 32] * @as(f32, @floatFromInt(1 + cidx % 5)) * 0.25;
                const value = residual[t * 4 * width + cidx];
                sum += (if (pass == 3) value * input[t * 4 + s] * residual[cidx] else value) / (1 + @exp(-dot));
            }
            try std.testing.expectApproxEqAbs(sum / 4, v, 2e-6);
        }
    }
}

test "四流归一化投影保留行比例且八份 K 切片与标量相符" {
    if (!@import("build_options").cuda_linked or kernelComputeCapability() < 800) return;
    const tokens = 896;
    const width = 2048;
    const cols = width * 4;
    const channels = 260;
    const a = std.testing.allocator;
    const x = try a.alloc(f32, tokens * cols);
    defer a.free(x);
    const w = try a.alloc(f32, cols);
    defer a.free(w);
    const bytes = try a.alloc(u8, channels * (cols / 32) * 34);
    defer a.free(bytes);
    @memset(bytes, 0);
    for (w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(1 + i % 17)) / 16;
    for (x, 0..) |*v, i| {
        const amplitude: f32 = @floatFromInt(1 + (i / width) % 5);
        v.* = if (i % 3 == 0) -amplitude else amplitude;
    }
    // 每份 K 切片贡献不同输出列；浮点输入保留各词元及各流自己的平方和。
    for (0..channels) |r| for (0..8) |k| {
        const j = k * 1024 + (r + 17 * k) % 1024;
        const at = (r * (cols / 32) + j / 32) * 34;
        std.mem.writeInt(u16, bytes[at..][0..2], @bitCast(@as(f16, 0.25)), .little);
        bytes[at + 2 + j % 32] = @intCast(1 + r % 7);
    };
    var g = try Graph.init(a);
    defer g.deinit();
    const gpu_w = try g.upload(bytes);
    const Case = struct {
        matrix: b.Matrix,
        x: Vec,
        norm: Vec,
        inv: Vec,
        y: Vec,
        fn run(c: *@This(), graph: *Graph) !void {
            try graph.copy(c.y, try graph.projectNorm(c.matrix, c.x, c.norm, c.inv, 0.125));
        }
    };
    var c = Case{ .matrix = .{ .bytes = bytes, .device = @ptrCast(gpu_w.ptr), .rows = channels, .cols = cols, .planes = 1, .kind = .q8_0 }, .x = try g.upload(std.mem.sliceAsBytes(x)), .norm = try g.upload(std.mem.sliceAsBytes(w)), .inv = try g.alloc(tokens * 4), .y = try g.alloc(tokens * channels) };
    try g.runDirect(tokens, &c, Case.run);
    const y = try a.alloc(f32, c.y.len);
    defer a.free(y);
    const inv = try a.alloc(f32, c.inv.len);
    defer a.free(inv);
    try g.get(std.mem.sliceAsBytes(y), c.y);
    try g.get(std.mem.sliceAsBytes(inv), c.inv);
    for (inv, 0..) |v, i| try std.testing.expectApproxEqAbs(1 / @sqrt(x[i * width] * x[i * width] + 0.125), v, 2e-7);
    for (y, 0..) |got, i| {
        const r = i % channels;
        const t = i / channels;
        var expected: f32 = 0;
        for (0..8) |k| {
            const j = k * 1024 + (r + 17 * k) % 1024;
            const bits: u32 = @bitCast(x[t * cols + j] * inv[t * 4 + j / width] * w[j]);
            const rounded: f32 = @bitCast((bits +% (0x7fff + ((bits >> 16) & 1))) & 0xffff0000);
            expected += rounded * 0.25 * @as(f32, @floatFromInt(1 + r % 7));
        }
        try std.testing.expectApproxEqAbs(expected, got, 1e-6);
    }
}

test "大词表分片温度采样与主机参照一致" {
    if (!@import("build_options").cuda_linked) return;
    const a = std.testing.allocator;
    const logits = try a.alloc(f32, 32769);
    defer a.free(logits);
    var prng = std.Random.DefaultPrng.init(49);
    for (logits) |*value| value.* = prng.random().float(f32) * 12 - 6;
    var g = try Graph.init(a);
    defer g.deinit();
    const device_logits = try g.upload(std.mem.sliceAsBytes(logits));
    g.recording = true;
    for ([_]u64{ 1, 12345, 0xa9123ff09e }) |seed| {
        var sampler = @import("../../sampler.zig").Sampler.init(.{ .temperature = 0.8, .seed = seed });
        const ctl = b.GraphCtl{
            .vocab = @intCast(logits.len),
            .temperature_bits = @bitCast(sampler.temperature),
            .rng_lo = @bitCast(@as(u32, @truncate(sampler.state))),
            .rng_hi = @bitCast(@as(u32, @truncate(sampler.state >> 32))),
        };
        try g.put(g.ctl, std.mem.asBytes(&ctl));
        try g.sample(device_logits, false, true);
        var got: [3]u32 = undefined;
        try g.get(std.mem.asBytes(&got), g.field("token_out").ptr[0..3]);
        try std.testing.expectEqual(sampler.sample(logits, &.{}), got[0]);
        try std.testing.expectEqual(sampler.state, (@as(u64, got[2]) << 32) | got[1]);
    }
}

test "q8_0 紧凑重排投影与原始布局一致" {
    if (!@import("build_options").cuda_linked) return;
    const a = std.testing.allocator;
    const cols = 256;
    const rows = 8;
    const blocks = cols / 32;
    var raw: [rows * blocks * 34]u8 = undefined;
    for (0..rows * blocks) |bi| {
        const blk = raw[bi * 34 ..][0..34];
        std.mem.writeInt(u16, blk[0..2], @bitCast(@as(f16, 0x1p-8)), .little);
        for (blk[2..], 0..) |*byte, j| byte.* = @bitCast(@as(i8, @intCast((j * 3 + bi) % 17)) - 8);
    }
    var inputs: [2 * cols]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 7) % 23)) / 16 - 0.7;
    var g = try Graph.init(a);
    defer g.deinit();
    const wdev = try g.upload(std.mem.sliceAsBytes(&raw));
    const x = try g.upload(std.mem.asBytes(&inputs));
    const m = b.Matrix{ .bytes = &raw, .device = @ptrCast(wdev.ptr), .cols = cols, .rows = rows, .planes = 1, .kind = .q8_0 };
    const work = try g.alloc(2048);
    g.base = work.ptr;
    var ref: [2 * rows]f32 = undefined;
    var got: [2 * rows]f32 = undefined;
    g.q8_pack_disabled = true;
    g.cursor = 0;
    g.recording = true;
    const raw_out = try g.proj(m, x, rows);
    try g.get(std.mem.asBytes(&ref), raw_out);
    g.recording = false;
    g.q8_pack_disabled = false;
    try g.sync();
    try std.testing.expect(g.canPackQ8(m));
    try g.sync();
    g.cursor = 0;
    g.recording = true;
    const pack_out = try g.proj(m, x, rows);
    try g.get(std.mem.asBytes(&got), pack_out);
    for (ref, got) |r, p| try std.testing.expectApproxEqAbs(r, p, 5e-3);
    try std.testing.expect(@abs(ref[0]) > 1e-3);
}

test "Q6_K SoA 双词元投影与单 token 逐位一致" {
    if (!@import("build_options").cuda_linked) return;
    const a = std.testing.allocator;
    const cols = 2048;
    const rows = 16;
    var raw: [rows * (cols / 256) * 210]u8 = undefined;
    for (&raw, 0..) |*byte, i| byte.* = @truncate((i * 37 + 11) & 0xff);
    // 每个 210 字节块末尾是 fp16 的 d，统一设成 1.0，避免随机位模式形成 NaN。
    for (0..rows * (cols / 256)) |blk| {
        const off = blk * 210 + 208;
        raw[off] = 0x00;
        raw[off + 1] = 0x3c;
    }
    var inputs: [2 * cols]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 13) % 29)) / 8 - 1.6;
    var g = try Graph.init(a);
    defer g.deinit();
    const wdev = try g.upload(&raw);
    const x = try g.upload(std.mem.sliceAsBytes(&inputs));
    const q = try g.alloc(2048);
    const out2 = try g.alloc(2 * rows);
    const out0 = try g.alloc(rows);
    const out1 = try g.alloc(rows);
    try check(wk_q6k_soa_pack_inplace(@ptrCast(wdev.ptr), cols, rows, g.stream));
    try check(wk_launch_q6k_soa_f32_tokens(@ptrCast(wdev.ptr), x.ptr, out0.ptr, rows, cols, @ptrCast(q.ptr), 1, g.stream));
    try check(wk_launch_q6k_soa_f32_tokens(@ptrCast(wdev.ptr), x.ptr, out2.ptr, rows, cols, @ptrCast(q.ptr), 2, g.stream));
    try check(wk_launch_q6k_soa_f32_tokens(@ptrCast(wdev.ptr), x.ptr + cols, out1.ptr, rows, cols, @ptrCast(q.ptr), 1, g.stream));
    try g.sync();
    var single0: [rows]f32 = undefined;
    var single1: [rows]f32 = undefined;
    var both: [2 * rows]f32 = undefined;
    try g.get(std.mem.asBytes(&single0), out0);
    try g.get(std.mem.asBytes(&single1), out1);
    try g.get(std.mem.asBytes(&both), out2);
    try std.testing.expect(@abs(single0[0]) > 1e-6);
    for (0..rows) |j| {
        try std.testing.expectEqual(@as(u32, @bitCast(single0[j])), @as(u32, @bitCast(both[j])));
        try std.testing.expectEqual(@as(u32, @bitCast(single1[j])), @as(u32, @bitCast(both[rows + j])));
    }
}

test "Q6_K SoA 三到五词元投影与逐词元结果一致" {
    if (!@import("build_options").cuda_linked) return;
    const a = std.testing.allocator;
    const cols = 2048;
    const rows = 16;
    const tokens = 5;
    var raw: [rows * (cols / 256) * 210]u8 = undefined;
    for (&raw, 0..) |*byte, i| byte.* = @truncate((i * 37 + 11) & 0xff);
    for (0..rows * (cols / 256)) |blk| {
        const off = blk * 210 + 208;
        raw[off] = 0x00;
        raw[off + 1] = 0x3c;
    }
    var inputs: [tokens * cols]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 13) % 29)) / 8 - 1.6;
    var g = try Graph.init(a);
    defer g.deinit();
    const wdev = try g.upload(&raw);
    const x = try g.upload(std.mem.sliceAsBytes(&inputs));
    const q = try g.alloc(2048);
    try check(wk_q6k_soa_pack_inplace(@ptrCast(wdev.ptr), cols, rows, g.stream));
    var ref: [tokens][rows]f32 = undefined;
    for (0..tokens) |t| {
        const out = try g.alloc(rows);
        try check(wk_launch_q6k_soa_f32_tokens(@ptrCast(wdev.ptr), x.ptr + t * cols, out.ptr, rows, cols, @ptrCast(q.ptr), 1, g.stream));
        try g.get(std.mem.asBytes(&ref[t]), out);
    }
    for ([_]usize{ 3, 5 }) |n| {
        const out = try g.alloc(n * rows);
        try check(wk_launch_q6k_soa_f32_tokens(@ptrCast(wdev.ptr), x.ptr, out.ptr, rows, cols, @ptrCast(q.ptr), @intCast(n), g.stream));
        var got: [tokens * rows]f32 = undefined;
        try g.get(std.mem.sliceAsBytes(got[0 .. n * rows]), out);
        for (0..n) |t| for (0..rows) |j| {
            try std.testing.expectEqual(@as(u32, @bitCast(ref[t][j])), @as(u32, @bitCast(got[t * rows + j])));
        };
    }
}

test "q8_0 紧凑重排投影支持三到八词元" {
    if (!@import("build_options").cuda_linked) return;
    const a = std.testing.allocator;
    const cols = 256;
    const rows = 8;
    const blocks = cols / 32;
    var raw: [rows * blocks * 34]u8 = undefined;
    for (0..rows * blocks) |bi| {
        const blk = raw[bi * 34 ..][0..34];
        std.mem.writeInt(u16, blk[0..2], @bitCast(@as(f16, 0x1p-8)), .little);
        for (blk[2..], 0..) |*byte, j| byte.* = @bitCast(@as(i8, @intCast((j * 3 + bi) % 17)) - 8);
    }
    var inputs: [8 * cols]f32 = undefined;
    for (&inputs, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 7) % 23)) / 16 - 0.7;
    var g = try Graph.init(a);
    defer g.deinit();
    const wdev = try g.upload(std.mem.sliceAsBytes(&raw));
    const m = b.Matrix{ .bytes = &raw, .device = @ptrCast(wdev.ptr), .cols = cols, .rows = rows, .planes = 1, .kind = .q8_0 };
    const work = try g.alloc(8192);
    g.base = work.ptr;
    for ([_]usize{ 3, 8 }) |tokens| {
        const x = try g.upload(std.mem.sliceAsBytes(inputs[0 .. tokens * cols]));
        var ref: [8 * rows]f32 = undefined;
        var got: [8 * rows]f32 = undefined;
        g.q8_pack_disabled = true;
        g.cursor = 0;
        g.recording = true;
        const raw_out = try g.proj(m, x, rows);
        try g.get(std.mem.sliceAsBytes(ref[0 .. tokens * rows]), raw_out);
        g.recording = false;
        g.q8_pack_disabled = false;
        try g.sync();
        if (tokens == 3) try std.testing.expect(g.canPackQ8(m));
        try g.sync();
        g.cursor = 0;
        g.recording = true;
        const pack_out = try g.proj(m, x, rows);
        try g.get(std.mem.sliceAsBytes(got[0 .. tokens * rows]), pack_out);
        for (ref[0 .. tokens * rows], got[0 .. tokens * rows]) |r, p|
            try std.testing.expectApproxEqAbs(r, p, 5e-3);
        try std.testing.expect(@abs(ref[0]) > 1e-3);
        g.recording = false;
        try g.sync();
    }
}

test "BF16 专家分桶 cuBLAS 投影与 FP32 标量参照一致" {
    if (!@import("build_options").cuda_linked) return;
    const a = std.testing.allocator;
    const cols = 256;
    const ff = 64;
    const d = 256;
    const experts = 3;
    const tokens = 32;
    const top = 2;
    const count = tokens * top;
    const toBf = struct {
        fn bits(v: f32) u16 {
            const u: u32 = @bitCast(v);
            return @intCast(((u +% 0x7fff +% ((u >> 16) & 1)) >> 16) & 0xffff);
        }
        fn val(v: u16) f32 {
            return @bitCast(@as(u32, v) << 16);
        }
    };
    const gate_w = try a.alloc(u16, experts * ff * cols);
    defer a.free(gate_w);
    const up_w = try a.alloc(u16, experts * ff * cols);
    defer a.free(up_w);
    const down_w = try a.alloc(u16, experts * d * ff);
    defer a.free(down_w);
    var seed: u64 = 7;
    const next = struct {
        fn f(s: *u64) f32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @as(f32, @floatFromInt(@as(i32, @intCast((s.* >> 40) & 0xffff)) - 32768)) / 32768.0;
        }
    };
    for (gate_w) |*v| v.* = toBf.bits(next.f(&seed) * 0.2);
    for (up_w) |*v| v.* = toBf.bits(next.f(&seed) * 0.2);
    for (down_w) |*v| v.* = toBf.bits(next.f(&seed) * 0.2);
    const x = try a.alloc(f32, tokens * cols);
    defer a.free(x);
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 31)) - 15)) / 15;
    const route = try a.alloc(i32, count);
    defer a.free(route);
    for (route, 0..) |*v, i| v.* = @intCast((i * 5 + i / top) % experts);

    var g = try Graph.init(a);
    defer g.deinit();
    try g.initDense();
    const gate_dev = try g.upload(std.mem.sliceAsBytes(gate_w));
    const up_dev = try g.upload(std.mem.sliceAsBytes(up_w));
    const down_dev = try g.upload(std.mem.sliceAsBytes(down_w));
    const x_dev = try g.upload(std.mem.sliceAsBytes(x));
    const ids_dev = try g.upload(std.mem.sliceAsBytes(route));
    const out_dev = try g.alloc(count * d);
    const gate_m = b.Matrix{ .bytes = std.mem.sliceAsBytes(gate_w), .device = @ptrCast(gate_dev.ptr), .cols = cols, .rows = ff, .planes = experts, .kind = .bf16 };
    const up_m = b.Matrix{ .bytes = std.mem.sliceAsBytes(up_w), .device = @ptrCast(up_dev.ptr), .cols = cols, .rows = ff, .planes = experts, .kind = .bf16 };
    const down_m = b.Matrix{ .bytes = std.mem.sliceAsBytes(down_w), .device = @ptrCast(down_dev.ptr), .cols = ff, .rows = d, .planes = experts, .kind = .bf16 };
    const Ctx = struct {
        gate_m: b.Matrix,
        up_m: b.Matrix,
        down_m: b.Matrix,
        x_dev: Vec,
        ids_dev: Vec,
        out_dev: Vec,
        fn build(c: *@This(), graph: *Graph) !void {
            const r = (try graph.indexedSwiGLU(c.gate_m, c.up_m, c.down_m, c.x_dev, c.ids_dev, top)) orelse return error.TestUnexpectedResult;
            try graph.copy(c.out_dev, r);
        }
    };
    var ctx = Ctx{ .gate_m = gate_m, .up_m = up_m, .down_m = down_m, .x_dev = x_dev, .ids_dev = ids_dev, .out_dev = out_dev };
    try g.runDirect(tokens, &ctx, Ctx.build);
    const out = try a.alloc(f32, count * d);
    defer a.free(out);
    try g.get(std.mem.sliceAsBytes(out), out_dev);
    // 标量参照：BF16 权重/激活（cuBLAS 以 bf16 输入 f32 累加），介于两次 GEMM 的
    // SwiGLU 结果再舍入为 bf16 送入 down。
    const x_bf = try a.alloc(f32, tokens * cols);
    defer a.free(x_bf);
    for (x, 0..) |v, i| x_bf[i] = toBf.val(toBf.bits(v));
    for (0..count) |slot| {
        const e: usize = @intCast(route[slot]);
        const tok = slot / top;
        const gg = try a.alloc(f32, ff);
        defer a.free(gg);
        for (0..ff) |r| {
            var sg: f32 = 0;
            var su: f32 = 0;
            for (0..cols) |c| {
                const xv = x_bf[tok * cols + c];
                sg += toBf.val(gate_w[(e * ff + r) * cols + c]) * xv;
                su += toBf.val(up_w[(e * ff + r) * cols + c]) * xv;
            }
            // SwiGLU：silu(gate) * up
            const s = sg / (1 + @exp(-sg));
            gg[r] = toBf.val(toBf.bits(s * su));
        }
        for (0..d) |r| {
            var s: f32 = 0;
            for (0..ff) |c| s += toBf.val(down_w[(e * d + r) * ff + c]) * gg[c];
            const got = out[slot * d + r];
            try std.testing.expect(@abs(got - s) <= 3e-2 * @max(@abs(s), 1.0));
        }
    }
}
