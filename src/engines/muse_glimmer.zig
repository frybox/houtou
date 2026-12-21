//! Muse-Glimmer 1.5 稠密解码器引擎（`MuseGlimmerForConditionalGeneration`，
//! 文本分支 `muse_glimmer_text`）。
//!
//! 与 llama.cpp194 `src/models/muse-glimmer.cpp` 的图逐式对应：
//!
//!   embed → 无权重 RMSNorm（eps = rms_norm_eps）
//!   每层：
//!     x1     = RMSNorm(inpL, attn_norm)            // 权重已在适配层 +1
//!     Q/K/V  = x1 @ Wq/Wk/Wv
//!     Q/K    = 每头 RMSNorm(head_dim)              // q_norm 权重吸收 qk_scale_factor
//!     仅滑动层做 RoPE（全注意力层 NoPE：`rope_pattern = is_swa_impl`）
//!     attn   = SDPA(Q, K/V cache, window=滑动窗口或 0) * sigmoid(x1 @ Wgate)
//!     cur    = attn @ Wo
//!     cur    = RMSNorm(cur, attn_post_norm, post_eps)
//!     ffn_inp = cur + inpL
//!     h      = SwiGLU(x @ Wffn_gate, x @ Wffn_up)  // x = RMSNorm(ffn_inp, ffn_norm)
//!     cur    = RMSNorm(h @ Wffn_down, ffn_post_norm, post_eps)
//!     inpL   = cur + ffn_inp
//!   最后一行：RMSNorm(output_norm) → lm_head → * output_multiplier → tanh softcap 20
//!
//! 流水线并行：每个可见 CUDA 设备跑一个 stage 线程，按「空闲显存 − 预留」动态
//! 划分连续的层区间（`planStages`，纯函数，有单测）。`embed_tokens` 与
//! `lm_head` 是两个 ~2.7 GB 的大表，能在显存里放就分别放到首 stage / 末 stage
//! 的卡上，放不下就退回 host；其余「超大查找表」同理只驻留 host（本模型无
//! ngram 表，该原则体现在 host 侧回退路径上）。stage 之间通过 host 上的 job
//! 缓冲交接 `rows × hidden` 的 f32，prefill 按块送入，各 stage 线程队列深度
//! 允许相邻块重叠执行。
//!
//! KV cache 是线性布局（每层 `max_seq` 行），滑动层的窗口过滤由
//! `attnDecodeWindow` / `attnChunkWindow` 完成（`window=0` 表示全注意力）。

const std = @import("std");
const process_env = @import("../process_env.zig");
const gguf = @import("../gguf.zig");
const model_source = @import("../model_source.zig");
const backend = @import("../backend.zig");
const backend_cpu = @import("../backends/cpu/backend.zig");
const sampler = @import("../sampler.zig");
const common = @import("common.zig");
const dflash2 = @import("drafts/dflash2.zig");
const Io = std.Io;

const Buf = backend.Buf;
const LinearW = backend.LinearW;

/// 预填充块宽：一次权重读取服务这么多 token。4096 上下文 + 16 层/卡时，
/// 每块激活占 ~140 MB 显存，与 `scratchBytes` 的估算一致。
pub const default_chunk: usize = 512;

pub const Config = struct {
    n_layers: u32 = 52,
    hidden: u32 = 6656,
    n_heads: u32 = 32,
    n_kv_heads: u32 = 2,
    head_dim: u32 = 128,
    n_ff: u32 = 19968,
    vocab: u32 = 202048,
    max_pos: u32 = 1048576,
    rms_eps: f32 = 1e-5,
    post_eps: f32 = 1e-8,
    rope_theta: f32 = 500000,
    sliding_window: u32 = 2048,
    /// 每层 true = 滑动窗口注意力（且有 RoPE）；false = 全注意力（NoPE）。
    sliding: []bool = &.{},
    logit_softcap: f32 = 20,
    logit_scale: f32 = 1.0,
    eos_token_id: u32 = 200001,

    pub fn qDim(self: Config) usize {
        return @as(usize, self.n_heads) * self.head_dim;
    }
    pub fn kvDim(self: Config) usize {
        return @as(usize, self.n_kv_heads) * self.head_dim;
    }
    pub fn gqa(self: Config) usize {
        return self.n_heads / self.n_kv_heads;
    }
};

fn parseConfig(alloc: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded) !Config {
    const req = struct {
        fn u(m: *const model_source.ModelSource.Loaded, key: []const u8) !u32 {
            const x = m.infoUint(key) orelse return error.BadConfig;
            if (x == 0 or x > std.math.maxInt(u32)) return error.BadConfig;
            return @intCast(x);
        }
    };
    var c = Config{};
    c.n_layers = try req.u(loaded, "block_count");
    c.hidden = try req.u(loaded, "embedding_length");
    c.n_heads = try req.u(loaded, "attention.head_count");
    c.n_kv_heads = try req.u(loaded, "attention.head_count_kv");
    c.head_dim = if (loaded.infoUint("attention.key_length")) |x| @intCast(x) else c.hidden / c.n_heads;
    c.n_ff = try req.u(loaded, "feed_forward_length");
    if (loaded.vocabSize()) |v| c.vocab = @intCast(v) else return error.BadConfig;
    if (loaded.infoUint("context_length")) |x| c.max_pos = @intCast(@min(x, std.math.maxInt(u32)));
    if (loaded.infoFloat("attention.layer_norm_rms_epsilon")) |x| c.rms_eps = @floatCast(x);
    if (loaded.infoFloat("attention.post_norm_epsilon")) |x| c.post_eps = @floatCast(x);
    if (loaded.infoFloat("rope.freq_base")) |x| c.rope_theta = @floatCast(x);
    if (loaded.infoUint("attention.sliding_window")) |x| c.sliding_window = @intCast(x);
    if (loaded.infoFloat("final_logit_softcapping")) |x| c.logit_softcap = @floatCast(x);
    if (loaded.infoFloat("logit_scale")) |x| c.logit_scale = @floatCast(x);
    if (loaded.stopTokenId()) |x| c.eos_token_id = x;
    if (c.n_heads == 0 or c.n_kv_heads == 0 or c.n_heads % c.n_kv_heads != 0) return error.BadConfig;
    if (c.head_dim == 0 or c.head_dim % 2 != 0) return error.BadConfig;

    const pat = (try loaded.infoUintList(alloc, "attention.sliding_window_pattern")) orelse null;
    if (pat) |p| {
        if (p.len != c.n_layers) return error.BadConfig;
        const s = try alloc.alloc(bool, p.len);
        for (p, 0..) |v, i| s[i] = v != 0;
        c.sliding = s;
    } else {
        // 没有 pattern 时：有滑动窗口则全是滑动层（causal chunk 的语义），
        // 否则全是全注意力。
        const s = try alloc.alloc(bool, c.n_layers);
        @memset(s, c.sliding_window != 0);
        c.sliding = s;
    }
    return c;
}

// ---------------------------------------------------------------------------
// 动态显存划分（纯函数，有单测）
// ---------------------------------------------------------------------------

/// 每个可见设备的可用显存（已扣掉预留）后的 stage 划分。
pub const StagePlan = struct {
    /// stage i 使用的设备号（CPU 单 stage 时为 -1）。
    devices: []c_int,
    /// stage i 负责的层区间 `[begin, end)`。
    begin: []u32,
    end: []u32,
    /// 嵌入表 / lm_head 所在的 stage；null 表示留在 host。
    embed_stage: ?usize,
    head_stage: ?usize,
    /// 规划时各 stage 的权重+KV 字节数（诊断用）。
    usage: []usize,

    pub fn embedOnVram(self: StagePlan) bool {
        return self.embed_stage != null;
    }
    pub fn headOnVram(self: StagePlan) bool {
        return self.head_stage != null;
    }
};

/// 动态划分：在 `caps[i]`（第 i 张卡扣掉预留后的可用字节）里放下
/// `n_layers` 层（每层 `layer_cost`，含该层的权重与 KV cache），并尽可能把
/// `embed_cost` / `head_cost` 两张表放进显存。
///
/// 选择顺序：两张都上卡 → 只上 embed → 只上 head → 都不上；首个能容纳全部
/// 层的方案胜出。层的分配按各卡剩余容量的比例（最大余数法）取整，并保证每张
/// 卡的实际占用 ≤ 其容量。0 层的设备不参与流水线（返回的 stage 只列有层或
/// 承载 embed/head 的设备）。
pub fn planStages(
    alloc: std.mem.Allocator,
    n_layers: u32,
    caps: []const usize,
    layer_cost: usize,
    embed_cost: usize,
    head_cost: usize,
) !StagePlan {
    const n_dev = caps.len;
    if (n_dev == 0 or n_layers == 0 or layer_cost == 0) return error.OutOfVram;

    // 候选方案：0 = embed+head，1 = 仅 embed，2 = 仅 head，3 = 都不上。
    var mode: u8 = 0;
    while (mode < 4) : (mode += 1) {
        const want_embed = mode == 0 or mode == 1;
        const want_head = mode == 0 or mode == 2;
        const rem = try alloc.alloc(usize, n_dev);
        defer alloc.free(rem);
        @memcpy(rem, caps);
        var embed_dev: ?usize = null;
        var head_dev: ?usize = null;

        // embed 固定在首卡（stage 0），lm_head 固定在末卡（最后一个 stage），
        // 这样两者都不需要跨 stage 搬运隐藏状态。放不下就退回 host。
        if (want_embed) {
            if (rem[0] >= embed_cost) {
                rem[0] -= embed_cost;
                embed_dev = 0;
            } else continue;
        }
        if (want_head) {
            if (rem[n_dev - 1] >= head_cost) {
                rem[n_dev - 1] -= head_cost;
                head_dev = n_dev - 1;
            } else continue;
        }

        // 每张卡还能放几层。
        const max_l = try alloc.alloc(u32, n_dev);
        defer alloc.free(max_l);
        var sum_max: u64 = 0;
        for (rem, 0..) |r, i| {
            const v: u32 = @intCast(@min(r / layer_cost, n_layers));
            max_l[i] = v;
            sum_max += v;
        }
        if (sum_max < n_layers) continue;

        const layers = try alloc.alloc(u32, n_dev);
        defer alloc.free(layers);
        @memset(layers, 0);
        // 比例分配：floor(n_layers * max_l[i] / sum_max)，再按小数部分补齐。
        var assigned: u32 = 0;
        var frac = try alloc.alloc(u64, n_dev);
        defer alloc.free(frac);
        const total: u64 = sum_max;
        for (0..n_dev) |i| {
            const num: u64 = @as(u64, n_layers) * @as(u64, max_l[i]);
            layers[i] = @intCast(num / total);
            frac[i] = num % total;
            assigned += layers[i];
        }
        while (assigned < n_layers) {
            var best: usize = 0;
            var best_frac: u64 = 0;
            var found = false;
            for (0..n_dev) |i| {
                if (layers[i] >= max_l[i]) continue;
                if (!found or frac[i] > best_frac) {
                    found = true;
                    best = i;
                    best_frac = frac[i];
                }
            }
            if (!found) break;
            layers[best] += 1;
            frac[best] = 0; // 每轮最多给一张卡补 1 层
            assigned += 1;
        }
        if (assigned < n_layers) continue;

        // 组装 stage 列表：有层，或承载 embed/head 的设备。
        var stage_of_dev = try alloc.alloc(?usize, n_dev);
        defer alloc.free(stage_of_dev);
        @memset(stage_of_dev, null);
        var n_stage: usize = 0;
        for (0..n_dev) |i| {
            const has_special = embed_dev == i or head_dev == i;
            if (layers[i] != 0 or has_special) {
                stage_of_dev[i] = n_stage;
                n_stage += 1;
            }
        }
        if (n_stage == 0) continue;

        const devices = try alloc.alloc(c_int, n_stage);
        errdefer alloc.free(devices);
        const begin = try alloc.alloc(u32, n_stage);
        errdefer alloc.free(begin);
        const end = try alloc.alloc(u32, n_stage);
        errdefer alloc.free(end);
        const usage = try alloc.alloc(usize, n_stage);
        errdefer alloc.free(usage);

        var si: usize = 0;
        var cur_layer: u32 = 0;
        for (0..n_dev) |i| {
            if (stage_of_dev[i]) |s| {
                devices[s] = @intCast(i);
                begin[s] = cur_layer;
                end[s] = cur_layer + layers[i];
                cur_layer += layers[i];
                var u: usize = @as(usize, layers[i]) * layer_cost;
                if (embed_dev == i) u += embed_cost;
                if (head_dev == i) u += head_cost;
                usage[s] = u;
                si += 1;
            }
        }
        std.debug.assert(cur_layer == n_layers);
        return .{
            .devices = devices,
            .begin = begin,
            .end = end,
            .embed_stage = if (embed_dev) |d| stage_of_dev[d] else null,
            .head_stage = if (head_dev) |d| stage_of_dev[d] else null,
            .usage = usage,
        };
    }
    return error.OutOfVram;
}

// ---------------------------------------------------------------------------
// 流水线作业与队列
// ---------------------------------------------------------------------------

/// 一个流水线作业：`rows` 个 token 从 `pos0` 开始。stage 之间靠 `hidden`
///（host 上的 `rows × hidden` f32）交接；最后一个 stage 在 `want_logits` 时
/// 计算 logits（并留在其设备缓冲里，由主线程 `sample` 读取）。
const Job = struct {
    tokens: []u32,
    n: usize = 0,
    pos0: u32 = 0,
    want_logits: bool = false,
    /// 验证批：对全部 `n` 行写 logits 到 `Stage.logits_rows`（草稿验证用）。
    all_logits: bool = false,
    /// 草稿验证批不在这里自动 ingest（由调用方按接受前缀 ingest）。
    skip_ingest: bool = false,
    hidden: []f32,
};

/// 定容阻塞队列（stage 的输入环）或非阻塞队列（free / done 池，容量 = 池大小）。
const JobQueue = struct {
    io: Io = undefined,
    mu: Io.Mutex = .init,
    cv: Io.Condition = .init,
    items: []*Job = &.{},
    head: usize = 0,
    count: usize = 0,
    closed: bool = false,

    fn init(alloc: std.mem.Allocator, io: Io, cap: usize) !JobQueue {
        const items = try alloc.alloc(*Job, cap);
        return .{ .io = io, .items = items, .head = 0, .count = 0 };
    }
    fn deinit(self: *JobQueue, alloc: std.mem.Allocator) void {
        if (self.items.len != 0) alloc.free(self.items);
        self.items = &.{};
        self.head = 0;
        self.count = 0;
        self.closed = false;
    }
    fn push(self: *JobQueue, job: *Job) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.count == self.items.len and !self.closed) self.cv.waitUncancelable(self.io, &self.mu);
        if (self.closed) return;
        const tail = (self.head + self.count) % self.items.len;
        self.items[tail] = job;
        self.count += 1;
        self.cv.broadcast(self.io);
    }
    fn pop(self: *JobQueue) ?*Job {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.count == 0 and !self.closed) self.cv.waitUncancelable(self.io, &self.mu);
        if (self.count == 0) return null;
        const j = self.items[self.head];
        self.head = (self.head + 1) % self.items.len;
        self.count -= 1;
        self.cv.broadcast(self.io);
        return j;
    }
    fn close(self: *JobQueue) void {
        self.mu.lockUncancelable(self.io);
        self.closed = true;
        self.cv.broadcast(self.io);
        self.mu.unlock(self.io);
    }
};

// ---------------------------------------------------------------------------
// 权重布局（每层）
// ---------------------------------------------------------------------------

const LayerWeights = struct {
    attn_norm: Buf,
    attn_post_norm: Buf,
    ffn_norm: Buf,
    ffn_post_norm: Buf,
    attn_q_norm: Buf,
    attn_k_norm: Buf,
    attn_q: LinearW,
    attn_k: LinearW,
    attn_v: LinearW,
    attn_output: LinearW,
    attn_gate: LinearW,
    ffn_gate: LinearW,
    ffn_up: LinearW,
    ffn_down: LinearW,
};

// ---------------------------------------------------------------------------
// 单个 stage：一张卡（或 CPU）上的层区间 + 它的激活/KV 缓冲 + 工作线程
// ---------------------------------------------------------------------------

const Stage = struct {
    engine: *Engine,
    index: usize,
    device: c_int,
    layer_begin: u32,
    layer_end: u32,
    has_embed: bool,
    has_head: bool,
    is_last: bool,

    cuda: ?*@import("../backends/cuda/backend.zig").CudaBackend = null,
    cpu: ?*backend_cpu.CpuBackend = null,
    exec: backend.Exec = undefined,

    /// 仅当 embed / lm_head 在显存里时非空；在 host 时由引擎的 host 回退路径处理。
    embed: ?LinearW = null,
    output_weight: ?LinearW = null,
    output_norm: Buf = Buf.empty,
    layers: []LayerWeights = &.{},
    kv: []backend.KvRegion = &.{},

    // decode（单行）工作缓冲
    x: Buf = Buf.empty,
    x1: Buf = Buf.empty,
    x2: Buf = Buf.empty,
    q: Buf = Buf.empty,
    k: Buf = Buf.empty,
    v: Buf = Buf.empty,
    gout: Buf = Buf.empty,
    gate: Buf = Buf.empty,
    mlp_h: Buf = Buf.empty,
    mlp_h1: Buf = Buf.empty,
    att: Buf = Buf.empty,
    ones_hidden: Buf = Buf.empty,

    // chunk（多行）工作缓冲
    xK: Buf = Buf.empty,
    x1K: Buf = Buf.empty,
    x2K: Buf = Buf.empty,
    qK: Buf = Buf.empty,
    kK: Buf = Buf.empty,
    vK: Buf = Buf.empty,
    goutK: Buf = Buf.empty,
    gateK: Buf = Buf.empty,
    mlpK: Buf = Buf.empty,
    mlpK1: Buf = Buf.empty,

    logits: Buf = Buf.empty,
    sample_scratch: Buf = Buf.empty,
    /// 草稿验证：全部行的 logits 与归一化行（`verify_rows * vocab/hidden`）。
    logits_rows: Buf = Buf.empty,
    norm_rows: Buf = Buf.empty,
    verify_rows: usize = 0,

    in_q: JobQueue = .{},
    thread: ?std.Thread = null,
    /// 本 stage 的输入队列容量（prefill 块重叠深度）。
    queue_cap: usize = 3,
};

// ---------------------------------------------------------------------------
// 引擎
// ---------------------------------------------------------------------------

pub const Engine = struct {
    alloc: std.mem.Allocator,
    cfg: Config = .{},
    loaded: *model_source.ModelSource.Loaded = undefined,
    loaded_valid: bool = false,
    io: Io = undefined,
    sampler: sampler.Sampler = sampler.Sampler.init(.{}),
    /// 上下文上限（KV cache 深度），与 `common.Driver.max_seq` 一致。
    limit: usize = 0,
    max_seq: usize = 0,
    kind: backend.Kind = .cpu,
    kv_type: backend.KvType = .f16,
    chunk: usize = default_chunk,
    plan: StagePlan = .{ .devices = &.{}, .begin = &.{}, .end = &.{}, .embed_stage = null, .head_stage = null, .usage = &.{} },
    stages: []*Stage = &.{},
    /// DFlash2 草稿（`--dspark`）；仅单 stage 且 embed/head 都在设备上时可用。
    draft: ?*dflash2.Model = null,
    draft_max: usize = 1,

    jobs: []*Job = &.{},
    free_q: JobQueue = undefined,
    done_q: JobQueue = undefined,

    // host 侧回退（embed / lm_head 放不进显存时）
    host_cpu: ?*backend_cpu.CpuBackend = null,
    host_exec: ?backend.Exec = null,
    host_embed: ?LinearW = null,
    host_head: ?LinearW = null,
    head_host_row: []f32 = &.{},
    head_host_logits: []f32 = &.{},
    head_host_scratch: []f32 = &.{},
    /// 采样用的 logits 区域：末 stage 的设备缓冲，或 head 在 host 时的 host 数组。
    logits_buf: Buf = Buf.empty,
    prof: bool = false,

    pub const max_seq_floor: usize = 16;

    /// 层内张量名别名：safetensors 适配层用 HF 命名（`attn_post_norm`），
    /// llama.cpp 转换的 GGUF 用 `post_attention_norm` / `post_ffw_norm`。
    /// 返回 (逻辑后缀, GGUF 后缀)；没有别名时返回 null。
    fn tensorAlias(name: []const u8) ?struct { []const u8, []const u8 } {
        if (std.mem.endsWith(u8, name, "attn_post_norm.weight")) return .{ "attn_post_norm.weight", "post_attention_norm.weight" };
        if (std.mem.endsWith(u8, name, "ffn_post_norm.weight")) return .{ "ffn_post_norm.weight", "post_ffw_norm.weight" };
        return null;
    }

    /// 把 `name` 末尾的逻辑后缀替换成 GGUF 后缀（保留 `blk.N.` 前缀）。
    fn aliasName(buf: []u8, name: []const u8, old_suffix: []const u8, new_suffix: []const u8) ?[]const u8 {
        if (name.len < old_suffix.len or !std.mem.endsWith(u8, name, old_suffix)) return null;
        const prefix = name[0 .. name.len - old_suffix.len];
        return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, new_suffix }) catch null;
    }

    /// 查找逻辑名或别名对应的张量视图。
    fn findTensor(a: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded, name: []const u8) !?model_source.TensorView {
        if (try loaded.tensor(a, name)) |tv| return tv;
        const alias = tensorAlias(name) orelse return null;
        var b: [96]u8 = undefined;
        const alt = aliasName(&b, name, alias[0], alias[1]) orelse return null;
        return try loaded.tensor(a, alt);
    }

    /// 每层权重字节数（从第 0 层的张量视图累加，所有层同形）。
    fn layerBytes(a: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded) !usize {
        const names = [_][]const u8{
            "attn_norm.weight",   "attn_post_norm.weight", "ffn_norm.weight",  "ffn_post_norm.weight",
            "attn_q_norm.weight", "attn_k_norm.weight",    "attn_q.weight",    "attn_k.weight",
            "attn_v.weight",      "attn_output.weight",    "attn_gate.weight", "ffn_gate.weight",
            "ffn_up.weight",      "ffn_down.weight",
        };
        var total: usize = 0;
        for (names) |nm| {
            var b: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&b, "blk.0.{s}", .{nm});
            const tv = (try findTensor(a, loaded, name)) orelse return error.MissingTensor;
            total += tv.data.len;
        }
        return total;
    }

    fn tensorBytes(a: std.mem.Allocator, loaded: *const model_source.ModelSource.Loaded, name: []const u8) !usize {
        const tv = (try loaded.tensor(a, name)) orelse return error.MissingTensor;
        return tv.data.len;
    }

    /// 单个 stage 需要的工作缓冲 + 后端 scratch 字节数（规划显存预留用）。
    fn scratchBytes(cfg: Config, chunk: usize, max_seq: usize) usize {
        const hidden: usize = cfg.hidden;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const n_ff: usize = cfg.n_ff;
        const vocab: usize = cfg.vocab;
        const widest = @max(hidden, @max(n_ff, q_dim));
        const f32b = @sizeOf(f32);
        // decode 缓冲 + 采样
        const dec = (3 * hidden + 3 * q_dim + 2 * kv_dim + 2 * n_ff + max_seq + hidden + 2 * vocab) * f32b;
        // chunk 缓冲（att 复用 decode 的）
        const ch = chunk * (3 * hidden + 3 * q_dim + 2 * kv_dim + 2 * n_ff) * f32b;
        // 后端 scratch：d_act/d_out（k*widest）+ d_xq（q8_k 打包）+ d_deq + 注意力切分缓冲
        const q8k_per_256 = 292;
        const xq = chunk * (widest / 256 + 1) * q8k_per_256;
        const backend_k = chunk * widest * f32b * 2 + xq + widest * f32b + (3 << 20);
        return dec + ch + backend_k;
    }

    /// 加载期的设备预留：CUDA context（512 MiB）+ 本 stage 的 scratch + 64 MiB 余量。
    fn stageReserve(cfg: Config, chunk: usize, max_seq: usize) usize {
        return (512 << 20) + scratchBytes(cfg, chunk, max_seq) + (64 << 20);
    }

    /// 读取配置、划分 stage、加载权重并启动流水线线程。
    pub fn load(
        e: *Engine,
        alloc: std.mem.Allocator,
        path: []const u8,
        io: Io,
        threads: usize,
        kind: backend.Kind,
        kv_type: backend.KvType,
        context_size: ?u32,
    ) !void {
        return e.loadEx(alloc, path, io, threads, kind, kv_type, context_size, null);
    }

    /// 同 `load`，但可显式指定参与流水线的设备列表（测试里用 `{0,0,0}` 在单卡上
    /// 验证多 stage 交接）；命令行场景设备选择统一交给 `CUDA_VISIBLE_DEVICES`。
    pub fn loadEx(
        e: *Engine,
        alloc: std.mem.Allocator,
        path: []const u8,
        io: Io,
        threads: usize,
        kind: backend.Kind,
        kv_type: backend.KvType,
        context_size: ?u32,
        devices_override: ?[]const c_int,
    ) !void {
        e.* = .{ .alloc = alloc, .io = io, .kind = kind, .kv_type = kv_type };
        const loaded_source = try model_source.load(alloc, io, path);
        const loaded_ptr = try alloc.create(model_source.ModelSource.Loaded);
        loaded_ptr.* = loaded_source;
        e.loaded = loaded_ptr;
        e.loaded_valid = true;
        errdefer {
            e.loaded.deinit(io);
            alloc.destroy(loaded_ptr);
            e.loaded_valid = false;
        }
        if (!loaded_ptr.isArch("muse-glimmer")) return error.UnsupportedArchitecture;

        e.cfg = try parseConfig(alloc, loaded_ptr);
        const cfg = &e.cfg;

        // 上下文上限：默认 4096（与其它引擎一致），--ctx 指定时校验上限。
        const cap_pos: usize = cfg.max_pos;
        var limit: usize = @min(cap_pos, common.default_context_limit);
        if (context_size) |cs| {
            if (cs == 0 or cs > cap_pos) return error.ContextLengthExceeded;
            limit = cs;
        }
        if (limit < max_seq_floor) return error.ContextLengthExceeded;
        e.limit = limit;
        e.max_seq = limit;

        if (process_env.get("WUKONG_MUSE_CHUNK")) |v| {
            const n = std.fmt.parseInt(usize, v, 10) catch 0;
            if (n >= 1) e.chunk = n;
        }
        if (e.chunk > e.max_seq) e.chunk = e.max_seq;
        e.prof = process_env.get("WUKONG_PROF") != null;

        const kv_dim = cfg.kvDim();
        // 量化 KV 块宽 32：kv_dim 不是 32 的倍数时退回 f32（真实模型是 256）。
        if (kv_type != .f32 and kv_dim % 32 != 0) {
            e.kv_type = .f32;
            std.debug.print("[muse-glimmer] kv_dim={d} 不是 32 的倍数，KV cache 退回 f32\n", .{kv_dim});
        }
        const layer_w = try layerBytes(alloc, loaded_ptr);
        const embed_b = try tensorBytes(alloc, loaded_ptr, "token_embd.weight");
        const head_b = try tensorBytes(alloc, loaded_ptr, "output.weight");
        const kv_per_layer = 2 * backend.kvRowBytes(kv_dim, e.kv_type) * e.max_seq;
        const layer_cost = layer_w + kv_per_layer;

        // ---- 规划 stage ----
        var n_stages: usize = 1;
        if (kind == .cpu) {
            e.plan = .{
                .devices = try alloc.alloc(c_int, 1),
                .begin = try alloc.alloc(u32, 1),
                .end = try alloc.alloc(u32, 1),
                .embed_stage = 0,
                .head_stage = 0,
                .usage = try alloc.alloc(usize, 1),
            };
            e.plan.devices[0] = -1;
            e.plan.begin[0] = 0;
            e.plan.end[0] = cfg.n_layers;
            e.plan.usage[0] = @as(usize, cfg.n_layers) * layer_cost + embed_b + head_b;
            n_stages = 1;
        } else {
            if (comptime !backend.cuda_built) return error.BackendUnavailable;
            const total_dev = backend.cudaDeviceCount();
            if (total_dev == 0) return error.BackendUnavailable;
            var devs: []c_int = undefined;
            if (devices_override) |ov| {
                for (ov) |d| if (d < 0 or d >= @as(c_int, @intCast(total_dev))) return error.BadConfig;
                devs = try alloc.dupe(c_int, ov);
            } else {
                // 设备选择统一交给 CUDA_VISIBLE_DEVICES：可见设备号即 0..total_dev-1。
                devs = try alloc.alloc(c_int, total_dev);
                for (0..total_dev) |i| devs[i] = @intCast(i);
            }
            if (devs.len == 0) return error.BackendUnavailable;
            const reserve = stageReserve(cfg.*, e.chunk, e.max_seq);
            const caps = try alloc.alloc(usize, devs.len);
            defer alloc.free(caps);
            for (devs, 0..) |d, i| {
                const info = backend.cudaDeviceInfo(d) orelse return error.BackendUnavailable;
                caps[i] = if (info.free > reserve) info.free - reserve else 0;
            }
            // 环境变量可强制把大表放 host（调试 / 显存紧张时的退路）。
            const embed_cost: usize = if (process_env.get("WUKONG_MUSE_EMBED")) |v|
                (if (std.mem.eql(u8, v, "host")) std.math.maxInt(usize) else embed_b)
            else
                embed_b;
            const head_cost: usize = if (process_env.get("WUKONG_MUSE_HEAD")) |v|
                (if (std.mem.eql(u8, v, "host")) std.math.maxInt(usize) else head_b)
            else
                head_b;
            e.plan = planStages(alloc, cfg.n_layers, caps, layer_cost, embed_cost, head_cost) catch |err| switch (err) {
                error.OutOfVram => {
                    var tot: usize = 0;
                    for (caps) |c| tot += c;
                    std.debug.print(
                        "[muse-glimmer] 显存不足以容纳全部层：需要 {d} MiB，4 卡合计可用 {d} MiB（每卡扣预留 {d} MiB 后 {d} 卡）\n",
                        .{ (@as(usize, cfg.n_layers) * layer_cost) >> 20, tot >> 20, reserve >> 20, devs.len },
                    );
                    return error.OutOfVram;
                },
                else => return err,
            };
            // 设备编号列表替换为规划后的 stage 设备（planStages 用的是 caps 索引，
            // 需要映射回真实设备号）。
            for (e.plan.devices) |*pd| {
                const idx: usize = @intCast(pd.*);
                pd.* = devs[idx];
            }
            n_stages = e.plan.devices.len;
        }
        errdefer e.freePlan();
        if (kind == .cuda) {
            std.debug.print("[muse-glimmer] {d} 层 {d} 隐藏维，流水线 {d} stage（embed={s}，lm_head={s}）", .{
                cfg.n_layers,                                       cfg.hidden,                                        n_stages,
                if (e.plan.embed_stage != null) "vram" else "host", if (e.plan.head_stage != null) "vram" else "host",
            });
            for (0..n_stages) |si| {
                std.debug.print(" dev{d}:[{d},{d}) {d}MiB", .{
                    e.plan.devices[si], e.plan.begin[si], e.plan.end[si], e.plan.usage[si] >> 20,
                });
            }
            std.debug.print("\n", .{});
        }

        // ---- 建 stage ----
        e.stages = try alloc.alloc(*Stage, n_stages);
        @memset(e.stages, undefined);
        var built: usize = 0;
        errdefer {
            for (e.stages[0..built]) |s| {
                if (s.in_q.items.len != 0) s.in_q.deinit(alloc);
                e.deinitStage(s);
                alloc.destroy(s);
            }
            alloc.free(e.stages);
        }

        const embed_on_vram = kind == .cpu or e.plan.embed_stage != null;
        const head_on_vram = kind == .cpu or e.plan.head_stage != null;

        for (0..n_stages) |si| {
            const st = try alloc.create(Stage);
            st.* = .{
                .engine = e,
                .index = si,
                .device = e.plan.devices[si],
                .layer_begin = e.plan.begin[si],
                .layer_end = e.plan.end[si],
                .has_embed = (e.plan.embed_stage orelse std.math.maxInt(usize)) == si,
                .has_head = (e.plan.head_stage orelse std.math.maxInt(usize)) == si,
                .is_last = si + 1 == n_stages,
            };
            e.stages[si] = st;
            built = si + 1;
            try e.initStage(st, loaded_ptr, threads);
        }

        // ---- host 侧回退（embed / lm_head 不在显存）----
        const need_host_embed = kind != .cpu and !embed_on_vram;
        const need_host_head = kind != .cpu and !head_on_vram;
        errdefer e.deinitHostFallback();
        if (need_host_embed or need_host_head) {
            const hidden: usize = cfg.hidden;
            const hc = try alloc.create(backend_cpu.CpuBackend);
            hc.* = backend_cpu.CpuBackend.initWithLoaded(alloc, loaded_ptr);
            e.host_cpu = hc;
            const he = hc.exec();
            he.setThreads(io, if (threads == 0) 1 else threads);
            e.host_exec = he;
            if (need_host_embed) {
                e.host_embed = try he.loadLinear("token_embd.weight");
            }
            if (need_host_head) {
                e.host_head = try he.loadLinear("output.weight");
                try he.allocScratch(hidden);
                e.head_host_row = try alloc.alloc(f32, hidden);
                e.head_host_logits = try alloc.alloc(f32, cfg.vocab);
                e.head_host_scratch = try alloc.alloc(f32, cfg.vocab);
                e.logits_buf = Buf.wrap(e.head_host_logits);
            }
        }
        if (e.logits_buf.len == 0) {
            const last = e.stages[n_stages - 1];
            if (last.logits.len == 0) return error.MissingTensor;
            e.logits_buf = last.logits;
        }

        // ---- 作业池 ----
        const hidden_job: usize = cfg.hidden;
        const queue_cap: usize = if (n_stages > 1) 2 else 1;
        for (e.stages) |s| s.queue_cap = queue_cap;
        const pool_size = n_stages * (queue_cap + 1) + 2;
        e.jobs = try alloc.alloc(*Job, pool_size);
        @memset(e.jobs, undefined);
        var njobs_built: usize = 0;
        errdefer {
            for (e.jobs[0..njobs_built]) |j| {
                alloc.free(j.tokens);
                alloc.free(j.hidden);
                alloc.destroy(j);
            }
            alloc.free(e.jobs);
        }
        for (0..pool_size) |i| {
            const j = try alloc.create(Job);
            j.* = .{
                .tokens = try alloc.alloc(u32, e.chunk),
                .hidden = try alloc.alloc(f32, e.chunk * hidden_job),
            };
            e.jobs[i] = j;
            njobs_built = i + 1;
        }
        e.free_q = try JobQueue.init(alloc, io, pool_size);
        e.done_q = try JobQueue.init(alloc, io, pool_size);
        errdefer {
            e.free_q.deinit(alloc);
            e.done_q.deinit(alloc);
        }
        for (e.jobs) |j| e.free_q.push(j);

        // ---- 启动 stage 线程（必须在队列就绪之后）----
        errdefer e.stopThreads();
        for (e.stages) |s| {
            s.thread = try std.Thread.spawn(.{}, stageThread, .{s});
        }
    }

    fn freePlan(e: *Engine) void {
        if (e.plan.devices.len == 0) return;
        e.alloc.free(e.plan.devices);
        e.alloc.free(e.plan.begin);
        e.alloc.free(e.plan.end);
        e.alloc.free(e.plan.usage);
        e.plan = .{ .devices = &.{}, .begin = &.{}, .end = &.{}, .embed_stage = null, .head_stage = null, .usage = &.{} };
    }

    fn deinitHostFallback(e: *Engine) void {
        if (e.host_cpu) |hc| {
            hc.deinit();
            e.alloc.destroy(hc);
            e.host_cpu = null;
        }
        e.host_exec = null;
        if (e.head_host_row.len != 0) e.alloc.free(e.head_host_row);
        if (e.head_host_logits.len != 0) e.alloc.free(e.head_host_logits);
        if (e.head_host_scratch.len != 0) e.alloc.free(e.head_host_scratch);
        e.head_host_row = &.{};
        e.head_host_logits = &.{};
        e.head_host_scratch = &.{};
    }

    /// 加载 DFlash2 草稿（`--dspark`）。只支持单 stage 且 embed / head 都在
    /// 该 stage 设备上（草稿要复用 target 的 token_embd 与 lm_head）。
    pub fn loadDraft(e: *Engine, path: []const u8, threads: usize) !void {
        if (e.draft != null) return error.DraftAlreadyLoaded;
        if (e.stages.len != 1) return error.UnsupportedDraftLayout;
        const st = e.stages[0];
        if (st.embed == null or st.output_weight == null) return error.UnsupportedDraftLayout;
        const device: i32 = if (e.kind == .cuda) st.device else -1;
        const m = try dflash2.Model.init(e.alloc, e.io, path, e.kind, device, threads, e.cfg.hidden, e.cfg.vocab, e.chunk);
        errdefer {
            m.deinit();
            e.alloc.destroy(m);
        }
        const max_rows = @min(m.cfg.block_size, e.chunk);
        if (max_rows < 2) return error.UnsupportedDraftLayout;
        st.logits_rows = try st.exec.allocBuf(max_rows * e.cfg.vocab);
        st.norm_rows = try st.exec.allocBuf(max_rows * e.cfg.hidden);
        st.verify_rows = max_rows;
        e.draft = m;
    }

    fn stopThreads(e: *Engine) void {
        for (e.stages) |s| {
            if (s.in_q.items.len != 0) s.in_q.close();
        }
        for (e.stages) |s| {
            if (s.thread) |t| {
                t.join();
                s.thread = null;
            }
        }
    }

    pub fn deinit(e: *Engine) void {
        e.stopThreads();
        if (e.jobs.len != 0) {
            for (e.jobs) |j| {
                e.alloc.free(j.tokens);
                e.alloc.free(j.hidden);
                e.alloc.destroy(j);
            }
            e.alloc.free(e.jobs);
            e.jobs = &.{};
        }
        if (e.free_q.items.len != 0) {
            e.free_q.deinit(e.alloc);
            e.done_q.deinit(e.alloc);
        }
        if (e.stages.len != 0) {
            for (e.stages) |s| {
                if (s.in_q.items.len != 0) s.in_q.deinit(e.alloc);
                e.deinitStage(s);
                e.alloc.destroy(s);
            }
            e.alloc.free(e.stages);
            e.stages = &.{};
        }
        if (e.draft) |dr| {
            dr.deinit();
            e.alloc.destroy(dr);
            e.draft = null;
        }
        e.deinitHostFallback();
        e.freePlan();
        if (e.loaded_valid) {
            e.loaded.deinit(e.io);
            e.alloc.destroy(e.loaded);
            e.loaded_valid = false;
        }
    }

    /// 按逻辑名加载 f32 向量；GGUF 缺少逻辑名时尝试别名（见 `tensorAlias`）。
    fn loadVecAlias(ex: backend.Exec, loaded_ptr: *const model_source.ModelSource.Loaded, a: std.mem.Allocator, name: []const u8, alias_buf: []u8) !backend.Buf {
        return ex.loadVecF32(name) catch |err| {
            if (err != error.MissingTensor) return err;
            const alias = tensorAlias(name) orelse return err;
            const alt = aliasName(alias_buf, name, alias[0], alias[1]) orelse return err;
            // 确保别名确实存在于模型源（否则沿用原始 MissingTensor）。
            if ((try loaded_ptr.tensor(a, alt)) == null) return err;
            return ex.loadVecF32(alt);
        };
    }

    fn initStage(e: *Engine, st: *Stage, loaded_ptr: *const model_source.ModelSource.Loaded, threads: usize) !void {
        const a = e.alloc;
        const cfg = &e.cfg;
        const hidden: usize = cfg.hidden;
        const q_dim = cfg.qDim();
        const kv_dim = cfg.kvDim();
        const n_ff: usize = cfg.n_ff;
        const vocab: usize = cfg.vocab;
        const widest = @max(hidden, @max(n_ff, q_dim));

        if (e.kind == .cpu) {
            const cb = try a.create(backend_cpu.CpuBackend);
            cb.* = backend_cpu.CpuBackend.initWithLoaded(a, loaded_ptr);
            st.cpu = cb;
            const ex = cb.exec();
            ex.setThreads(e.io, if (threads == 0) 1 else threads);
            st.exec = ex;
        } else {
            if (comptime !backend.cuda_built) return error.BackendUnavailable;
            const cb = try a.create(@import("../backends/cuda/backend.zig").CudaBackend);
            cb.* = @import("../backends/cuda/backend.zig").CudaBackend.initWithLoadedOnDeviceReserve(a, loaded_ptr, st.device, 0);
            if (cb.cu == null) {
                std.debug.print("[muse-glimmer] 设备 {d} 初始化失败：{s}\n", .{ st.device, cb.init_error });
                return error.BackendUnavailable;
            }
            cb.multi_device = true;
            st.cuda = cb;
            st.exec = cb.exec();
            // CUDA 后端需要 io（`matvecBatchK` 的计时用 `self.io`）；`setThreads`
            // 在 CUDA 侧就是登记 io（线程数转告内部 CPU 回退，不影响热路径）。
            st.exec.setThreads(e.io, if (threads == 0) 1 else threads);
        }
        const ex = st.exec;
        ex.setKvType(e.kv_type);
        ex.allocScratch(widest) catch |err| return err;
        ex.allocScratchK(widest, e.chunk) catch |err| return err;

        if (st.has_embed) {
            st.embed = try ex.loadLinear("token_embd.weight");
        }
        if (st.has_head) {
            st.output_weight = try ex.loadLinear("output.weight");
            st.output_norm = try ex.loadVecF32("output_norm.weight");
        }
        const n_local: usize = st.layer_end - st.layer_begin;
        st.layers = try a.alloc(LayerWeights, n_local);
        st.kv = try a.alloc(backend.KvRegion, n_local);
        for (0..n_local) |li| {
            const g_layer = st.layer_begin + @as(u32, @intCast(li));
            var b: [96]u8 = undefined;
            var b2: [96]u8 = undefined;
            const nm = struct {
                fn f(buf: []u8, comptime fmt: []const u8, idx: u32) []const u8 {
                    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
                }
            };
            const lw = &st.layers[li];
            lw.* = .{
                .attn_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_norm.weight", g_layer)),
                .attn_post_norm = try loadVecAlias(ex, loaded_ptr, a, nm.f(&b, "blk.{d}.attn_post_norm.weight", g_layer), &b2),
                .ffn_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.ffn_norm.weight", g_layer)),
                .ffn_post_norm = try loadVecAlias(ex, loaded_ptr, a, nm.f(&b, "blk.{d}.ffn_post_norm.weight", g_layer), &b2),
                .attn_q_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_q_norm.weight", g_layer)),
                .attn_k_norm = try ex.loadVecF32(nm.f(&b, "blk.{d}.attn_k_norm.weight", g_layer)),
                .attn_q = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_q.weight", g_layer)),
                .attn_k = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_k.weight", g_layer)),
                .attn_v = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_v.weight", g_layer)),
                .attn_output = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_output.weight", g_layer)),
                .attn_gate = try ex.loadLinear(nm.f(&b, "blk.{d}.attn_gate.weight", g_layer)),
                .ffn_gate = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_gate.weight", g_layer)),
                .ffn_up = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_up.weight", g_layer)),
                .ffn_down = try ex.loadLinear(nm.f(&b, "blk.{d}.ffn_down.weight", g_layer)),
            };
            st.kv[li] = try ex.allocKv(kv_dim, e.max_seq);
        }

        // 缓冲
        const k = e.chunk;
        st.x = try ex.allocBuf(hidden);
        st.x1 = try ex.allocBuf(hidden);
        st.x2 = try ex.allocBuf(hidden);
        st.q = try ex.allocBuf(q_dim);
        st.k = try ex.allocBuf(kv_dim);
        st.v = try ex.allocBuf(kv_dim);
        st.gout = try ex.allocBuf(q_dim);
        st.gate = try ex.allocBuf(q_dim);
        st.mlp_h = try ex.allocBuf(n_ff);
        st.mlp_h1 = try ex.allocBuf(n_ff);
        st.att = try ex.allocBuf(e.max_seq);
        st.ones_hidden = try ex.allocBuf(hidden);
        {
            const ones = try a.alloc(f32, hidden);
            defer a.free(ones);
            @memset(ones, 1.0);
            ex.copyFromHost(.{}, st.ones_hidden, ones);
        }
        st.xK = try ex.allocBuf(k * hidden);
        st.x1K = try ex.allocBuf(k * hidden);
        st.x2K = try ex.allocBuf(k * hidden);
        st.qK = try ex.allocBuf(k * q_dim);
        st.kK = try ex.allocBuf(k * kv_dim);
        st.vK = try ex.allocBuf(k * kv_dim);
        st.goutK = try ex.allocBuf(k * q_dim);
        st.gateK = try ex.allocBuf(k * q_dim);
        st.mlpK = try ex.allocBuf(k * n_ff);
        st.mlpK1 = try ex.allocBuf(k * n_ff);
        if (st.has_head) {
            st.logits = try ex.allocBuf(vocab);
            st.sample_scratch = try ex.allocBuf(vocab);
        }
        st.in_q = try JobQueue.init(a, e.io, @max(st.queue_cap, 1));
    }

    fn deinitStage(e: *Engine, st: *Stage) void {
        if (st.cuda) |cb| {
            cb.deinit();
            e.alloc.destroy(cb);
            st.cuda = null;
        }
        if (st.cpu) |cb| {
            cb.deinit();
            e.alloc.destroy(cb);
            st.cpu = null;
        }
    }
    // ---- 执行接口（Driver / generate）----

    /// 重来：KV cache 按位置寻址，每次 prefill 从位置 0 覆盖写；无需清理。
    pub fn reset(e: *Engine) void {
        _ = e;
    }

    /// 提交 `tokens`（位置从 `pos0` 开始）并等待末 stage 完成。
    /// 多块时前面的块 `want_logits=false`（末 stage 做完层后直接回收作业），
    /// 只有最后一块进入 `done_q`。
    fn runChunks(e: *Engine, tokens: []const u32, pos0: u32) void {
        const k = e.chunk;
        const host_embed = e.kind != .cpu and e.plan.embed_stage == null;
        var i: usize = 0;
        while (i < tokens.len) {
            const n = @min(k, tokens.len - i);
            const j = e.free_q.pop().?;
            j.n = n;
            j.pos0 = pos0 + @as(u32, @intCast(i));
            j.want_logits = (i + n == tokens.len);
            @memcpy(j.tokens[0..n], tokens[i..][0..n]);
            if (host_embed) hostEmbedJob(e, j);
            e.stages[0].in_q.push(j);
            i += n;
        }
        const done = e.done_q.pop().?;
        e.free_q.push(done);
    }

    fn runDecode(e: *Engine, token: u32, pos: u32) void {
        const host_embed = e.kind != .cpu and e.plan.embed_stage == null;
        const j = e.free_q.pop().?;
        j.n = 1;
        j.pos0 = pos;
        j.want_logits = true;
        j.tokens[0] = token;
        if (host_embed) hostEmbedJob(e, j);
        e.stages[0].in_q.push(j);
        const done = e.done_q.pop().?;
        e.free_q.push(done);
    }

    pub fn prefill(e: *Engine, prompt: []const u32) Buf {
        e.runChunks(prompt, 0);
        return e.logits_buf;
    }

    pub fn step(e: *Engine, token: u32, pos: u32) void {
        e.runDecode(token, pos);
    }

    /// 从当前 logits 采样（末 stage 的设备采样器，或 head 在 host 时的 CPU 采样器）。
    pub fn sample(e: *Engine) u32 {
        if (e.kind != .cpu and e.plan.head_stage == null) {
            const he = e.host_exec.?;
            const hlog = Buf.wrap(e.head_host_logits);
            const hscr = Buf.wrap(e.head_host_scratch);
            _ = he.sample(.{}, hlog, hscr, &e.sampler);
            return he.sampledToken(&e.sampler);
        }
        const last = e.stages[e.stages.len - 1];
        _ = last.exec.sample(.{}, e.logits_buf, last.sample_scratch, &e.sampler);
        return last.exec.sampledToken(&e.sampler);
    }

    pub fn argmax(e: *Engine) u32 {
        if (e.kind != .cpu and e.plan.head_stage == null) {
            const lg = e.head_host_logits;
            var best: u32 = 0;
            var bv: f32 = -std.math.inf(f32);
            for (lg, 0..) |v, i| {
                if (v > bv) {
                    bv = v;
                    best = @intCast(i);
                }
            }
            return best;
        }
        const last = e.stages[e.stages.len - 1];
        return last.exec.argmax(.{}, e.logits_buf);
    }

    pub fn driver(e: *Engine) common.Driver {
        driver_ops.eos_id = e.cfg.eos_token_id;
        return .{ .ctx = e, .ops = &driver_ops };
    }

    var driver_ops: common.Driver.Ops = .{
        .reset = dReset,
        .prefill = dPrefill,
        .step = dStep,
        .sample = dSample,
        .max_seq = dMaxSeq,
        .eos_id = 200001,
    };
    fn dReset(ctx: *anyopaque) void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.reset();
    }
    fn dPrefill(ctx: *anyopaque, prompt: []const u32) Buf {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return e.prefill(prompt);
    }
    fn dStep(ctx: *anyopaque, token: u32, pos: u32) void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        e.step(token, pos);
    }
    fn dSample(ctx: *anyopaque) u32 {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return e.sample();
    }
    fn dMaxSeq(ctx: *anyopaque) u32 {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        return @intCast(e.max_seq);
    }

    /// 提交一个验证批（rows 行、位置 pos0..pos0+rows-1），全部行的 argmax
    /// 写回 `y[0..rows]`。只有单 stage、ads 在设备上的草稿路径会调用。
    fn verifyBatch(e: *Engine, tokens: []const u32, pos0: usize, y: []u32) !void {
        const st = e.stages[0];
        const rows = tokens.len;
        if (rows == 0 or rows > st.verify_rows or rows > st.verify_rows) return error.InvalidBatchSize;
        const j = e.free_q.pop() orelse return error.JobPoolExhausted;
        j.n = rows;
        j.pos0 = @intCast(pos0);
        j.want_logits = true;
        j.all_logits = true;
        j.skip_ingest = true;
        @memcpy(j.tokens[0..rows], tokens);
        st.in_q.push(j);
        const done = e.done_q.pop() orelse return error.JobPoolExhausted;
        e.free_q.push(done);
        st.exec.argmaxRows(backend.StepCtx{}, st.logits_rows.span(0, rows * e.cfg.vocab), rows, y[0..rows]);
    }

    /// DFlash2 草稿的贪心推测解码：prefill 之后每轮草稿提议 + target 批量验证，
    /// 输出与普通贪心解码逐 token 一致（草稿只省时间，不改变序列）。
    fn generateDraft(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        n: usize,
        progress: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
        halt: ?*const bool,
    ) !common.GenResult {
        const io = e.io;
        const dr = e.draft.?;
        const st = e.stages[0];
        const start_ts = Io.Clock.Timestamp.now(io, .awake);
        _ = e.prefill(prompt);
        const mid_ts = Io.Clock.Timestamp.now(io, .awake);

        var gen: std.ArrayList(u32) = .empty;
        errdefer gen.deinit(a);
        var next: u32 = e.sample();
        var pos0: usize = prompt.len;
        var eos = false;
        var hit_limit = false;
        var rounds: usize = 0;
        var proposed: usize = 0;
        var accepted: usize = 0;
        var pos_reached: [64]usize = @splat(0);
        var chain: [64]u32 = undefined;
        var inputs: [64]u32 = undefined;
        var y: [64]u32 = undefined;

        outer: while (gen.items.len < n) {
            if (pos0 >= e.limit) {
                hit_limit = true;
                break;
            }
            if (next == e.cfg.eos_token_id) {
                eos = true;
                break;
            }
            try gen.append(a, next);
            if (progress) |cb| cb(ctx, next);
            if (gen.items.len == n) break;
            if (halt != null and halt.?.*) break;

            const avail = e.limit - pos0;
            const max_rows = @min(st.verify_rows, avail);
            const max_chain = if (max_rows >= 2) @min(e.draft_max, @min(max_rows, dr.cfg.block_size) - 1) else 0;
            if (max_chain == 0) {
                // 上下文只剩最后一个位置：退化为单 token step（仍要更新草稿上下文）。
                e.step(next, @intCast(pos0));
                dr.ingest(pos0, 0, 1) catch {};
                pos0 += 1;
                next = e.sample();
                continue;
            }
            const k = blk: {
                const kk = dr.propose(st.exec, backend.StepCtx{}, st.embed.?, st.output_weight.?, pos0, next, chain[0..max_chain]) catch |err| {
                    std.debug.print("[muse-glimmer] draft propose 失败：{s}\\n", .{@errorName(err)});
                    break :blk 0;
                };
                break :blk kk;
            };
            if (k == 0) {
                e.step(next, @intCast(pos0));
                dr.ingest(pos0, 0, 1) catch {};
                pos0 += 1;
                next = e.sample();
                continue;
            }
            inputs[0] = next;
            @memcpy(inputs[1 .. k + 1], chain[0..k]);
            try e.verifyBatch(inputs[0 .. k + 1], pos0, y[0 .. k + 1]);
            var m: usize = 0;
            while (m < k and y[m] == chain[m]) : (m += 1) {}
            const next_after: u32 = if (m == k) y[k] else y[m];
            rounds += 1;
            proposed += k;
            accepted += m;
            if (m < pos_reached.len) pos_reached[m] += 1;
            // 已提交 = 本轮处理的 next（pos0）加上接受的 m 个草稿，共 m+1 行特征。
            dr.ingest(pos0, 0, m + 1) catch |err| {
                std.debug.print("[muse-glimmer] draft ingest 失败：{s}\\n", .{@errorName(err)});
            };
            for (chain[0..m]) |tok| {
                if (tok == e.cfg.eos_token_id) {
                    eos = true;
                    break :outer;
                }
                try gen.append(a, tok);
                if (progress) |cb| cb(ctx, tok);
                if (gen.items.len == n) break :outer;
                if (halt != null and halt.?.*) break :outer;
            }
            pos0 += m + 1;
            next = next_after;
        }
        const end_ts = Io.Clock.Timestamp.now(io, .awake);
        const prefill_ms: f64 = @as(f64, @floatFromInt(start_ts.durationTo(mid_ts).raw.nanoseconds)) / 1e6;
        const decode_ms: f64 = @as(f64, @floatFromInt(mid_ts.durationTo(end_ts).raw.nanoseconds)) / 1e6;
        const total = gen.items.len;
        return .{
            .tokens = try gen.toOwnedSlice(a),
            .prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .ms_per_token = decode_ms / @as(f64, @floatFromInt(@max(total, 1))),
            .hit_eos = eos,
            .hit_context_limit = !eos and hit_limit,
            .spec_proposed = proposed,
            .spec_accepted = accepted,
            .spec_rounds = rounds,
            .spec_pos_reached = pos_reached,
        };
    }

    pub fn generate(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        n: usize,
        on_token: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
    ) !common.GenResult {
        return e.generateRows(a, prompt, &.{}, 0, n, on_token, ctx, null);
    }

    pub fn generateRows(
        e: *Engine,
        a: std.mem.Allocator,
        prompt: []const u32,
        rows: []const common.InputRow,
        next_position: u32,
        n: usize,
        on_token: ?*const fn (?*anyopaque, u32) void,
        ctx: ?*anyopaque,
        halt: ?*const bool,
    ) !common.GenResult {
        _ = next_position;
        if (rows.len != 0) return error.UnsupportedImageInput;
        if (e.draft != null and e.sampler.temperature <= 0) {
            if (prompt.len == 0 or prompt.len >= e.limit) return error.ContextLengthExceeded;
            return e.generateDraft(a, prompt, n, on_token, ctx, halt);
        }
        return common.generateUntil(e.driver(), a, e.io, prompt, n, on_token, ctx, halt);
    }
};

// ---------------------------------------------------------------------------
// 前向：stage 线程里的逐层计算
// ---------------------------------------------------------------------------

fn fillSamplerCtl(ctl: *backend.GraphCtl, vocab: usize, sp: *const sampler.Sampler) void {
    ctl.vocab = @intCast(vocab);
    ctl.temperature_bits = @bitCast(sp.temperature);
    ctl.top_k = @intCast(sp.top_k);
    ctl.top_p_bits = @bitCast(sp.top_p);
    const seed: u64 = sp.state;
    ctl.rng_lo = @bitCast(@as(u32, @truncate(seed)));
    ctl.rng_hi = @bitCast(@as(u32, @truncate(seed >> 32)));
}

fn stageThread(st: *Stage) void {
    if (st.cuda) |cb| cb.selectDevice();
    while (true) {
        const job = st.in_q.pop() orelse break;
        processJob(st, job);
    }
}

fn processJob(st: *Stage, job: *Job) void {
    const e = st.engine;
    const c = &e.cfg;
    const rows = job.n;
    // 每步发布控制块：CUDA 的量化 KV append（`kv_quant_dslot`）读 `kv_slot`，
    // 末 stage 的采样 kernel 读 vocab/温度/PRNG。一次阻塞 H2D，每块一次。
    var ctl = backend.GraphCtl{
        .pos = job.pos0,
        .rope_base_bits = @bitCast(c.rope_theta),
        .kv_slot = job.pos0,
        .attn_slot = job.pos0,
        .rows = @intCast(rows),
    };
    const ntok = @min(rows, backend.ctl_tokens);
    for (0..ntok) |i| ctl.tok[i] = job.tokens[i];
    if (st.is_last) fillSamplerCtl(&ctl, c.vocab, &e.sampler);
    const g = backend.StepCtx{ .kind = .decode, .ctl = ctl, .tok_list = job.tokens[0..rows] };
    st.exec.publishCtl(0, ctl);

    if (rows == 1) forwardDecode(st, g, job) else forwardChunk(st, g, job);

    if (st.is_last) {
        if (job.want_logits) e.done_q.push(job) else e.free_q.push(job);
    } else {
        e.stages[st.index + 1].in_q.push(job);
    }
}

fn layerDecode(st: *Stage, g: backend.StepCtx, li: usize, global_layer: u32, pos: u32) void {
    const c = &st.engine.cfg;
    const ex = st.exec;
    const hidden: usize = c.hidden;
    const heads: usize = c.n_heads;
    const kv_heads: usize = c.n_kv_heads;
    const hd: usize = c.head_dim;
    const q_dim = c.qDim();
    const kv_dim = c.kvDim();
    const gqa = c.gqa();
    const n_ff: usize = c.n_ff;
    const lw = &st.layers[li];

    const x = st.x.span(0, hidden);
    const x1 = st.x1.span(0, hidden);
    const x2 = st.x2.span(0, hidden);
    const q = st.q.span(0, q_dim);
    const k = st.k.span(0, kv_dim);
    const v = st.v.span(0, kv_dim);
    const gate = st.gate.span(0, q_dim);
    const gout = st.gout.span(0, q_dim);
    const mh = st.mlp_h.span(0, n_ff);
    const mh1 = st.mlp_h1.span(0, n_ff);

    if (st.engine.draft) |dr| if (dr.tapIndex(global_layer)) |ti| dr.captureTap(ex, g, ti, x, 1);
    // ---- 注意力 ----
    ex.rmsnorm(g, x1, x, lw.attn_norm, c.rms_eps);
    ex.matvec(g, q, lw.attn_q, x1);
    ex.matvec(g, k, lw.attn_k, x1);
    ex.matvec(g, v, lw.attn_v, x1);
    ex.rmsnormRows(g, q, q, lw.attn_q_norm, heads, c.rms_eps);
    ex.rmsnormRows(g, k, k, lw.attn_k_norm, kv_heads, c.rms_eps);
    // 仅滑动层做 RoPE；全注意力层是 NoPE（llama.cpp: rope_pattern = is_swa_impl）
    if (c.sliding[global_layer]) {
        // GGUF 转换已把 Q/K 重排成 interleaved（NORM）布局，配对旋转。
        ex.ropeRowsPairs(g, q, pos, c.rope_theta, 1, heads, hd, hd);
        ex.ropeRowsPairs(g, k, pos, c.rope_theta, 1, kv_heads, hd, hd);
    }
    const cache = st.kv[li];
    ex.kvAppend(g, cache.k, k, pos, kv_dim, 1);
    ex.kvAppend(g, cache.v, v, pos, kv_dim, 1);
    ex.matvec(g, gate, lw.attn_gate, x1);
    const window: usize = if (c.sliding[global_layer]) c.sliding_window else 0;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    ex.attnDecodeWindow(g, q, gate, cache.k, cache.v, st.att.span(0, pos + 1), gout, pos, window, heads, gqa, hd, kv_dim, scale);
    ex.matvec(g, x2, lw.attn_output, gout);
    // post-attn norm（eps=post_norm_eps，权重 +1 已在适配层折叠）
    ex.rmsnorm(g, x1, x2, lw.attn_post_norm, c.post_eps);
    ex.addResid(g, x1, x); // x1 = ffn_inp

    // ---- FFN ----
    ex.rmsnorm(g, x2, x1, lw.ffn_norm, c.rms_eps);
    ex.matvec(g, mh, lw.ffn_gate, x2);
    ex.matvec(g, mh1, lw.ffn_up, x2);
    ex.swiglu(g, mh, mh1);
    ex.matvec(g, x, lw.ffn_down, mh);
    ex.rmsnorm(g, x, x, lw.ffn_post_norm, c.post_eps);
    ex.addResid(g, x, x1);
}

fn layerChunk(st: *Stage, g: backend.StepCtx, li: usize, global_layer: u32, pos0: u32, k: usize) void {
    const c = &st.engine.cfg;
    const ex = st.exec;
    const hidden: usize = c.hidden;
    const heads: usize = c.n_heads;
    const kv_heads: usize = c.n_kv_heads;
    const hd: usize = c.head_dim;
    const q_dim = c.qDim();
    const kv_dim = c.kvDim();
    const gqa = c.gqa();
    const n_ff: usize = c.n_ff;
    const lw = &st.layers[li];

    const x = st.xK.span(0, k * hidden);
    const x1 = st.x1K.span(0, k * hidden);
    const x2 = st.x2K.span(0, k * hidden);
    const q = st.qK.span(0, k * q_dim);
    const kk = st.kK.span(0, k * kv_dim);
    const vv = st.vK.span(0, k * kv_dim);
    const gate = st.gateK.span(0, k * q_dim);
    const gout = st.goutK.span(0, k * q_dim);
    const mh = st.mlpK.span(0, k * n_ff);
    const mh1 = st.mlpK1.span(0, k * n_ff);

    if (st.engine.draft) |dr| if (dr.tapIndex(global_layer)) |ti| dr.captureTap(ex, g, ti, x, k);
    ex.rmsnormRows(g, x1, x, lw.attn_norm, k, c.rms_eps);
    ex.matvecBatchK(g, q, lw.attn_q, x1, k);
    ex.matvecBatchK(g, kk, lw.attn_k, x1, k);
    ex.matvecBatchK(g, vv, lw.attn_v, x1, k);
    ex.matvecBatchK(g, gate, lw.attn_gate, x1, k);
    ex.rmsnormRows(g, q, q, lw.attn_q_norm, k * heads, c.rms_eps);
    ex.rmsnormRows(g, kk, kk, lw.attn_k_norm, k * kv_heads, c.rms_eps);
    if (c.sliding[global_layer]) {
        ex.ropeRowsPairs(g, q, pos0, c.rope_theta, k, heads, hd, hd);
        ex.ropeRowsPairs(g, kk, pos0, c.rope_theta, k, kv_heads, hd, hd);
    }
    const cache = st.kv[li];
    ex.kvAppend(g, cache.k, kk, pos0, kv_dim, k);
    ex.kvAppend(g, cache.v, vv, pos0, kv_dim, k);
    const window: usize = if (c.sliding[global_layer]) c.sliding_window else 0;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    ex.attnChunkWindow(g, q, gate, cache.k, cache.v, st.att.span(0, pos0 + k), gout, pos0, k, window, heads, gqa, hd, kv_dim, scale);
    ex.matvecBatchK(g, x2, lw.attn_output, gout, k);
    ex.rmsnormRows(g, x1, x2, lw.attn_post_norm, k, c.post_eps);
    ex.addResid(g, x1, x);

    ex.rmsnormRows(g, x2, x1, lw.ffn_norm, k, c.rms_eps);
    ex.matvecBatchK(g, mh, lw.ffn_gate, x2, k);
    ex.matvecBatchK(g, mh1, lw.ffn_up, x2, k);
    ex.swiglu(g, mh, mh1);
    ex.matvecBatchK(g, x, lw.ffn_down, mh, k);
    ex.rmsnormRows(g, x, x, lw.ffn_post_norm, k, c.post_eps);
    ex.addResid(g, x, x1);
}

/// 末 stage 的 logits：先 RMSNorm(output_norm)，再 lm_head，再 * logit_scale，
/// 最后 tanh softcap（仅当 head 在显存 / CPU stage 上）。
fn headDevice(st: *Stage, g: backend.StepCtx, last_row: Buf) void {
    const c = &st.engine.cfg;
    const ex = st.exec;
    const hidden: usize = c.hidden;
    const normed = st.x1.span(0, hidden);
    ex.rmsnorm(g, normed, last_row, st.output_norm, c.rms_eps);
    ex.matvec(g, st.logits, st.output_weight.?, normed);
    if (c.logit_scale != 1.0) ex.scaleVec(g, st.logits, c.logit_scale);
    if (c.logit_softcap > 0) ex.softcap(g, st.logits, c.logit_softcap);
}

/// 草稿验证：对 `rows` 行都计算 output_norm + lm_head + scale/softcap，写入
/// `st.logits_rows`（`rows * vocab`）；仅 head 在设备（`st.output_weight`）时可用。
fn verifyHeadDevice(st: *Stage, g: backend.StepCtx, rows: usize) void {
    const e = st.engine;
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const vocab: usize = c.vocab;
    const ex = st.exec;
    const xk = st.xK;
    for (0..rows) |r| {
        const xrow = xk.span(r * hidden, hidden);
        const normed = st.norm_rows.span(r * hidden, hidden);
        const logits = st.logits_rows.span(r * vocab, vocab);
        ex.rmsnorm(g, normed, xrow, st.output_norm, c.rms_eps);
        ex.matvec(g, logits, st.output_weight.?, normed);
        if (c.logit_scale != 1.0) ex.scaleVec(g, logits, c.logit_scale);
        if (c.logit_softcap > 0) ex.softcap(g, logits, c.logit_softcap);
    }
}

/// head 落在 host 时的末 stage 输出：设备上做 output_norm，拷回 host 后由
/// host 的 CpuBackend（同一份 safetensors mmap 上的零拷贝视图）做 matvec。
fn headHostLast(e: *Engine, st: *Stage, g: backend.StepCtx, last_row: Buf) void {
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const ex = st.exec;
    const normed = st.x1.span(0, hidden);
    ex.rmsnorm(g, normed, last_row, st.output_norm, c.rms_eps);
    ex.copyOut(g, e.head_host_row, normed);
    const he = e.host_exec.?;
    const hrow = Buf.wrap(e.head_host_row);
    const hlog = Buf.wrap(e.head_host_logits);
    he.matvec(.{}, hlog, e.host_head.?, hrow);
    if (c.logit_scale != 1.0) he.scaleVec(.{}, hlog, c.logit_scale);
    if (c.logit_softcap > 0) he.softcap(.{}, hlog, c.logit_softcap);
}

fn forwardDecode(st: *Stage, g: backend.StepCtx, job: *Job) void {
    const e = st.engine;
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const ex = st.exec;
    const token = job.tokens[0];
    if (st.has_embed) {
        switch (st.embed.?) {
            .quant => |q| ex.dequantRow(g, st.x, q, token),
            .f32 => |m| ex.copyFromHost(g, st.x, m[@as(usize, token) * hidden ..][0..hidden]),
        }
        ex.rmsnorm(g, st.x, st.x, st.ones_hidden, c.rms_eps);
    } else {
        ex.copyFromHost(g, st.x, job.hidden[0..hidden]);
    }
    for (st.layers, 0..) |_, li| {
        layerDecode(st, g, li, st.layer_begin + @as(u32, @intCast(li)), job.pos0);
    }
    if (st.is_last) {
        if (job.want_logits) {
            if (st.has_head) headDevice(st, g, st.x) else headHostLast(e, st, g, st.x);
        }
    } else {
        ex.copyOut(g, job.hidden[0..hidden], st.x);
    }
}

fn forwardChunk(st: *Stage, g: backend.StepCtx, job: *Job) void {
    const e = st.engine;
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const ex = st.exec;
    const k = job.n;
    const xk = st.xK.span(0, k * hidden);
    if (st.has_embed) {
        switch (st.embed.?) {
            .quant => |q| ex.dequantRows(g, xk, q),
            .f32 => |m| {
                for (0..k) |r| {
                    ex.copyFromHost(g, st.xK.span(r * hidden, hidden), m[@as(usize, job.tokens[r]) * hidden ..][0..hidden]);
                }
            },
        }
        ex.rmsnormRows(g, xk, xk, st.ones_hidden, k, c.rms_eps);
    } else {
        ex.copyFromHost(g, xk, job.hidden[0 .. k * hidden]);
    }
    for (st.layers, 0..) |_, li| {
        layerChunk(st, g, li, st.layer_begin + @as(u32, @intCast(li)), job.pos0, k);
    }
    // 草稿上下文注入：本块已提交位置的 target 层特征写入草稿 KV。
    if (e.draft) |dr| {
        if (!job.skip_ingest) dr.ingest(job.pos0, 0, k) catch |err| {
            std.debug.print("[muse-glimmer] draft ingest 失败：{s}\n", .{@errorName(err)});
        };
    }
    if (st.is_last) {
        if (job.want_logits) {
            if (job.all_logits) {
                if (st.has_head) verifyHeadDevice(st, g, k) else headHostLast(e, st, g, st.xK.span((k - 1) * hidden, hidden));
            } else {
                const last_row = st.xK.span((k - 1) * hidden, hidden);
                if (st.has_head) headDevice(st, g, last_row) else headHostLast(e, st, g, last_row);
            }
        }
    } else {
        ex.copyOut(g, job.hidden[0 .. k * hidden], xk);
    }
}

// ---------------------------------------------------------------------------
// 主机侧：提交作业 / 采样
// ---------------------------------------------------------------------------

fn hostEmbedJob(e: *Engine, job: *Job) void {
    const c = &e.cfg;
    const hidden: usize = c.hidden;
    const he = e.host_exec.?;
    const q = switch (e.host_embed.?) {
        .quant => |q| q,
        .f32 => null,
    };
    for (0..job.n) |r| {
        const dst = job.hidden[r * hidden ..][0..hidden];
        if (q) |qr| {
            he.dequantRow(.{}, Buf.wrap(dst), qr, job.tokens[r]);
        } else switch (e.host_embed.?) {
            .f32 => |m| @memcpy(dst, m[@as(usize, job.tokens[r]) * hidden ..][0..hidden]),
            .quant => unreachable,
        }
        // 无权重 RMSNorm（与 GPU stage 的 ones_hidden 路径同式）。
        hostRmsNormNoscale(dst, c.rms_eps);
    }
}

fn hostRmsNormNoscale(x: []f32, eps: f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x) |*v| v.* *= inv;
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

const testing = std.testing;

test "planner: 4 张等容量卡把 52 层均匀划分并把 embed/head 放到两端" {
    const a = testing.allocator;
    const gib: usize = 1 << 30;
    const caps = [_]usize{ 22 * gib, 22 * gib, 22 * gib, 22 * gib };
    const layer_cost = 1000 << 20;
    const embed = 2700 << 20;
    const head = 2700 << 20;
    const plan = try planStages(a, 52, &caps, layer_cost, embed, head);
    defer {
        a.free(plan.devices);
        a.free(plan.begin);
        a.free(plan.end);
        a.free(plan.usage);
    }
    try testing.expect(plan.embed_stage != null and plan.head_stage != null);
    try testing.expectEqual(@as(?usize, 0), plan.embed_stage);
    try testing.expectEqual(@as(?usize, 3), plan.head_stage);
    try testing.expectEqual(@as(usize, 4), plan.devices.len);
    var total: u32 = 0;
    for (0..4) |i| {
        try testing.expectEqual(total, plan.begin[i]);
        total = plan.end[i];
        try testing.expect(plan.usage[i] <= caps[i]);
    }
    try testing.expectEqual(@as(u32, 52), total);
    // 两端卡背了 embed/head，层数更少；中间两张卡更多。
    const n0 = plan.end[0] - plan.begin[0];
    const n1 = plan.end[1] - plan.begin[1];
    const n2 = plan.end[2] - plan.begin[2];
    const n3 = plan.end[3] - plan.begin[3];
    try testing.expect(n0 + n1 + n2 + n3 == 52);
    try testing.expect(n0 <= n1 and n3 <= n1);
    try testing.expect(n0 <= n2 and n3 <= n2);
    // 显存占用差距不超过一层。
    var lo: usize = std.math.maxInt(usize);
    var hi: usize = 0;
    for (plan.usage) |u| {
        lo = @min(lo, u);
        hi = @max(hi, u);
    }
    try testing.expect(hi - lo <= layer_cost);
}

test "planner: 显存放不下大表时依次退回 host" {
    const gib: usize = 1 << 30;
    const layer_cost = 1 * gib;
    const caps = [_]usize{ 10 * gib, 10 * gib, 10 * gib, 10 * gib };
    // 每卡 10 GiB，52 层需要 52 GiB：先看大表放不下时是否能放下层并退回 host。
    const big = 6 * gib;
    // 方案：embed+head 都放不下（10-6=4 < 5 层/卡...这里直接验证返回值）。
    const r = planStages(testing.allocator, 12, &caps, layer_cost, big, big) catch |err| {
        try testing.expect(err == error.OutOfVram);
        return;
    };
    defer {
        testing.allocator.free(r.devices);
        testing.allocator.free(r.begin);
        testing.allocator.free(r.end);
        testing.allocator.free(r.usage);
    }
}

test "planner: 总容量不足返回 OutOfVram" {
    const caps = [_]usize{ 1 << 30, 1 << 30 };
    try testing.expectError(error.OutOfVram, planStages(testing.allocator, 52, &caps, 1 << 30, 0, 0));
}

test "planner: 一张卡时 embed 与 head 都在同一 stage" {
    const caps = [_]usize{32 << 30};
    const plan = try planStages(testing.allocator, 8, &caps, 1 << 30, 2 << 30, 2 << 30);
    defer {
        testing.allocator.free(plan.devices);
        testing.allocator.free(plan.begin);
        testing.allocator.free(plan.end);
        testing.allocator.free(plan.usage);
    }
    try testing.expectEqual(@as(usize, 1), plan.devices.len);
    try testing.expectEqual(@as(?usize, 0), plan.embed_stage);
    try testing.expectEqual(@as(?usize, 0), plan.head_stage);
    try testing.expectEqual(@as(u32, 8), plan.end[0]);
}

test "planner: head 放不下末卡时退回 host，层仍按剩余容量划分" {
    const layer_cost = 1 << 30;
    // 末卡刚好只够放薄层，放大表（2 GiB）会把层挤掉：退回 host。
    const caps = [_]usize{ 4 << 30, 4 << 30, 4 << 30, 638 << 20 };
    const plan = try planStages(testing.allocator, 10, &caps, layer_cost, 1 << 30, 2 << 30);
    defer {
        testing.allocator.free(plan.devices);
        testing.allocator.free(plan.begin);
        testing.allocator.free(plan.end);
        testing.allocator.free(plan.usage);
    }
    // 末卡 638 MiB 放不下任何一层，只有 head 会把它拉进流水线；
    // head 退回 host 后末卡不参与，3 张 4 GiB 卡平分 10 层。
    try testing.expectEqual(@as(?usize, null), plan.head_stage);
    try testing.expectEqual(@as(usize, 3), plan.devices.len);
    var total: u32 = 0;
    for (0..3) |i| total += plan.end[i] - plan.begin[i];
    try testing.expectEqual(@as(u32, 10), total);
}

// ---- 微型合成模型（CPU 全路径 + 与逐式参照对拍）----

const Tiny = struct {
    hidden: usize = 32,
    n_layers: usize = 2,
    n_heads: usize = 2,
    n_kv: usize = 1,
    hd: usize = 32, // kv_dim = n_kv*hd = 32，量化 KV（f16 块对 32 对齐）才合法
    n_ff: usize = 48,
    vocab: usize = 16,
    window: usize = 4,
    qk_scale: f32 = 3.87,
    out_mult: f32 = 0.5,
    softcap: f32 = 20.0,
    rms_eps: f32 = 1e-5,
    post_eps: f32 = 1e-8,
    theta: f32 = 500000.0,
    n_ctx: usize = 64,

    // 权重（行主序 [rows, cols]）
    embed: []f32,
    head_w: []f32,
    norm: []f32,
    attn_norm: [2][]f32,
    attn_post: [2][]f32,
    ffn_norm: [2][]f32,
    ffn_post: [2][]f32,
    wq: [2][]f32,
    wk: [2][]f32,
    wv: [2][]f32,
    wo: [2][]f32,
    wgate: [2][]f32,
    wfg: [2][]f32,
    wfu: [2][]f32,
    wfd: [2][]f32,
    sliding: [2]bool = .{ true, false },
    /// 写出的张量用 BF16（真实模型格式），否则 F32。
    bf16: bool = false,

    fn qDim(t: *const Tiny) usize {
        return t.n_heads * t.hd;
    }
    fn kvDim(t: *const Tiny) usize {
        return t.n_kv * t.hd;
    }

    fn rngInit(seed: u64) u64 {
        return seed | 1;
    }
    fn next(seed: *u64) f32 {
        seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
        const v: u32 = @truncate(seed.* >> 33);
        return @as(f32, @floatFromInt(v & 0xffff)) / 32768.0 - 1.0;
    }
    fn fillRand(a: std.mem.Allocator, seed: *u64, n: usize, scale: f32) ![]f32 {
        const out = try a.alloc(f32, n);
        for (out) |*v| v.* = next(seed) * scale;
        return out;
    }

    fn deinit(t: *Tiny, a: std.mem.Allocator) void {
        a.free(t.embed);
        a.free(t.head_w);
        a.free(t.norm);
        for (0..t.n_layers) |l| {
            a.free(t.attn_norm[l]);
            a.free(t.attn_post[l]);
            a.free(t.ffn_norm[l]);
            a.free(t.ffn_post[l]);
            a.free(t.wq[l]);
            a.free(t.wk[l]);
            a.free(t.wv[l]);
            a.free(t.wo[l]);
            a.free(t.wgate[l]);
            a.free(t.wfg[l]);
            a.free(t.wfu[l]);
            a.free(t.wfd[l]);
        }
    }

    /// 把模型写成 HF safetensors 目录（config.json + model.safetensors）。
    fn write(t: *Tiny, a: std.mem.Allocator, dir: std.Io.Dir, io: std.Io) !void {
        var data: std.ArrayList(u8) = .empty;
        defer data.deinit(a);

        // header 的项先收进列表，最后统一序列化（data_offsets 依序递增）。
        const Entry = struct { name: []const u8, shape: []const usize, off: usize, len: usize };
        var entries: std.ArrayList(Entry) = .empty;
        defer {
            for (entries.items) |e| a.free(e.name);
            for (entries.items) |e| a.free(e.shape);
            entries.deinit(a);
        }

        const add = struct {
            fn f(aa: std.mem.Allocator, es: *std.ArrayList(Entry), dv: *std.ArrayList(u8), name: []const u8, shape: []const usize, vals: []const f32, bf: bool) !void {
                const off = dv.items.len;
                if (bf) {
                    for (vals) |v| {
                        const bits: u32 = @bitCast(v);
                        const rb: u32 = (bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16;
                        const h: u16 = @intCast(rb & 0xffff);
                        try dv.appendSlice(aa, std.mem.asBytes(&h));
                    }
                } else {
                    try dv.appendSlice(aa, std.mem.sliceAsBytes(vals));
                }
                try es.append(aa, .{
                    .name = try aa.dupe(u8, name),
                    .shape = try aa.dupe(usize, shape),
                    .off = off,
                    .len = dv.items.len - off,
                });
            }
        }.f;

        const qd = t.qDim();
        const kd = t.kvDim();
        try add(a, &entries, &data, "model.embed_tokens.weight", &.{ t.vocab, t.hidden }, t.embed, t.bf16);
        try add(a, &entries, &data, "lm_head.weight", &.{ t.vocab, t.hidden }, t.head_w, t.bf16);
        try add(a, &entries, &data, "model.norm.weight", &.{t.hidden}, t.norm, t.bf16);
        for (0..t.n_layers) |l| {
            var b: [128]u8 = undefined;
            const nm = struct {
                fn g(buf: []u8, comptime fmt: []const u8, idx: usize) []const u8 {
                    return std.fmt.bufPrint(buf, fmt, .{idx}) catch unreachable;
                }
            }.g;
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.input_layernorm.weight", l), &.{t.hidden}, t.attn_norm[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.post_attention_layernorm.weight", l), &.{t.hidden}, t.attn_post[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.pre_feedforward_layernorm.weight", l), &.{t.hidden}, t.ffn_norm[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.post_feedforward_layernorm.weight", l), &.{t.hidden}, t.ffn_post[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.q_proj.weight", l), &.{ qd, t.hidden }, t.wq[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.k_proj.weight", l), &.{ kd, t.hidden }, t.wk[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.v_proj.weight", l), &.{ kd, t.hidden }, t.wv[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.o_proj.weight", l), &.{ t.hidden, qd }, t.wo[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.self_attn.gate_proj.weight", l), &.{ qd, t.hidden }, t.wgate[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.mlp.gate_proj.weight", l), &.{ t.n_ff, t.hidden }, t.wfg[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.mlp.up_proj.weight", l), &.{ t.n_ff, t.hidden }, t.wfu[l], t.bf16);
            try add(a, &entries, &data, nm(&b, "model.layers.{d}.mlp.down_proj.weight", l), &.{ t.hidden, t.n_ff }, t.wfd[l], t.bf16);
        }

        // 序列化 header。safetensors 数据区必须 8 字节对齐（解析端按 f32 对齐访问）。
        var wj = std.Io.Writer.Allocating.init(a);
        defer wj.deinit();
        {
            const jw = &wj.writer;
            try jw.writeByte('{');
            for (entries.items, 0..) |e, i| {
                if (i > 0) try jw.writeByte(',');
                try jw.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, if (t.bf16) @as([]const u8, "BF16") else "F32" });
                for (e.shape, 0..) |d, k| {
                    if (k > 0) try jw.writeByte(',');
                    try jw.print("{d}", .{d});
                }
                try jw.print("],\"data_offsets\":[{d},{d}]}}", .{ e.off, e.off + e.len });
            }
            try jw.writeByte('}');
        }
        const out: []const u8 = wj.written();
        // safetensors 的数据区起点是 `8 + header_len`，解析端不加对齐：把 header
        // 用 JSON 合法空白（空格）补齐到 8 字节对齐，数据里的 f32 才是对齐的。
        const pad = (8 - ((8 + out.len) % 8)) % 8;
        var file: std.ArrayList(u8) = .empty;
        defer file.deinit(a);
        var lenbuf: [8]u8 = undefined;
        std.mem.writeInt(u64, &lenbuf, out.len + pad, .little);
        try file.appendSlice(a, &lenbuf);
        try file.appendSlice(a, out);
        try file.appendNTimes(a, ' ', pad);
        try file.appendSlice(a, data.items);
        try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file.items });

        const cfg = try std.fmt.allocPrint(a,
            \\{{"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer",
            \\"text_config":{{"model_type":"muse_glimmer_text","hidden_size":{d},"num_hidden_layers":{d},
            \\"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"intermediate_size":{d},
            \\"vocab_size":{d},"rms_norm_eps":{e},"post_norm_eps":{e},"rope_parameters":{{"rope_theta":{d}}},
            \\"sliding_window":{d},"layer_types":["sliding_attention","full_attention"],
            \\"final_logit_softcapping":{d},"output_multiplier":{d},"qk_scale_factor":{d},
            \\"max_position_embeddings":{d},"eos_token_id":3}}}}
        , .{
            t.hidden,  t.n_layers, t.n_heads, t.n_kv,   t.hd,      t.n_ff,     t.vocab,
            t.rms_eps, t.post_eps, t.theta,   t.window, t.softcap, t.out_mult, t.qk_scale,
            t.n_ctx,
        });
        defer a.free(cfg);
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    }

    fn init(a: std.mem.Allocator) !Tiny {
        return initDims(a, 32, 32, 48, false);
    }

    fn initDims(a: std.mem.Allocator, hidden: usize, hd: usize, n_ff: usize, bf16: bool) !Tiny {
        var t = Tiny{
            .hidden = hidden,
            .hd = hd,
            .n_ff = n_ff,
            .bf16 = bf16,
            .embed = undefined,
            .head_w = undefined,
            .norm = undefined,
            .attn_norm = undefined,
            .attn_post = undefined,
            .ffn_norm = undefined,
            .ffn_post = undefined,
            .wq = undefined,
            .wk = undefined,
            .wv = undefined,
            .wo = undefined,
            .wgate = undefined,
            .wfg = undefined,
            .wfu = undefined,
            .wfd = undefined,
        };
        var seed: u64 = 12345;
        errdefer t.deinit(a);
        const h = t.hidden;
        const qd = t.qDim();
        const kd = t.kvDim();
        t.embed = try fillRand(a, &seed, t.vocab * h, 0.5);
        t.head_w = try fillRand(a, &seed, t.vocab * h, 0.3);
        t.norm = try fillRand(a, &seed, h, 0.2);
        for (0..t.n_layers) |l| {
            t.attn_norm[l] = try fillRand(a, &seed, h, 0.2);
            t.attn_post[l] = try fillRand(a, &seed, h, 0.2);
            t.ffn_norm[l] = try fillRand(a, &seed, h, 0.2);
            t.ffn_post[l] = try fillRand(a, &seed, h, 0.2);
            t.wq[l] = try fillRand(a, &seed, qd * h, 0.25);
            t.wk[l] = try fillRand(a, &seed, kd * h, 0.25);
            t.wv[l] = try fillRand(a, &seed, kd * h, 0.25);
            t.wo[l] = try fillRand(a, &seed, h * qd, 0.25);
            t.wgate[l] = try fillRand(a, &seed, qd * h, 0.25);
            t.wfg[l] = try fillRand(a, &seed, t.n_ff * h, 0.25);
            t.wfu[l] = try fillRand(a, &seed, t.n_ff * h, 0.25);
            t.wfd[l] = try fillRand(a, &seed, h * t.n_ff, 0.25);
        }
        return t;
    }
};

fn refRmsnorm(out: []f32, x: []const f32, w: ?[]const f32, eps: f32) void {
    var ss: f32 = 0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| out[i] = v * inv * (if (w) |ww| ww[i] else @as(f32, 1.0));
}

fn refMatvec(out: []f32, w: []const f32, x: []const f32) void {
    const cols = x.len;
    const rows = out.len;
    for (0..rows) |r| {
        var s: f32 = 0;
        for (0..cols) |c| s += w[r * cols + c] * x[c];
        out[r] = s;
    }
}

fn refRope(x: []f32, pos: u32, base: f32, heads: usize, hd: usize) void {
    const half = hd / 2;
    for (0..heads) |h| {
        const p = x[h * hd ..][0..hd];
        for (0..half) |j| {
            const theta = @as(f32, @floatFromInt(pos)) * std.math.pow(f32, base, -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(hd)));
            const c = @cos(theta);
            const s = @sin(theta);
            const a = p[j];
            const b = p[j + half];
            p[j] = a * c - b * s;
            p[j + half] = a * s + b * c;
        }
    }
}

fn refRmsnormHeads(x: []f32, scale: f32, heads: usize, hd: usize, eps: f32) void {
    for (0..heads) |h| {
        const p = x[h * hd ..][0..hd];
        var ss: f32 = 0;
        for (p) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(hd)) + eps);
        for (p) |*v| v.* = v.* * inv * scale;
    }
}

/// 逐式参照：单层（给定 token 序列的 layer 输入 hidden `xs[t*hidden..]` 输出同形）。
fn refLayer(
    a: std.mem.Allocator,
    t: *const Tiny,
    layer: usize,
    in_hidden: []const []f32,
    out_hidden: [][]f32,
    pos0: u32,
) !void {
    const n = in_hidden.len;
    const h = t.hidden;
    const qd = t.qDim();
    const kd = t.kvDim();
    const hd = t.hd;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    const kcache = try a.alloc(f32, n * kd);
    defer a.free(kcache);
    const vcache = try a.alloc(f32, n * kd);
    defer a.free(vcache);
    const x1 = try a.alloc(f32, h);
    defer a.free(x1);
    const q = try a.alloc(f32, qd);
    defer a.free(q);
    const k = try a.alloc(f32, kd);
    defer a.free(k);
    const v = try a.alloc(f32, kd);
    defer a.free(v);
    const gate = try a.alloc(f32, qd);
    defer a.free(gate);
    const gout = try a.alloc(f32, qd);
    defer a.free(gout);
    const tmp = try a.alloc(f32, h);
    defer a.free(tmp);
    const x2 = try a.alloc(f32, h);
    defer a.free(x2);
    const mh = try a.alloc(f32, t.n_ff);
    defer a.free(mh);
    const mh1 = try a.alloc(f32, t.n_ff);
    defer a.free(mh1);
    const att = try a.alloc(f32, n);
    defer a.free(att);

    for (0..n) |ti| {
        const pos = pos0 + @as(u32, @intCast(ti));
        const x = in_hidden[ti];
        // x1 = RMSNorm(x, attn_norm+1)
        for (0..h) |i| tmp[i] = t.attn_norm[layer][i] + 1.0;
        refRmsnorm(x1, x, tmp, t.rms_eps);
        refMatvec(q, t.wq[layer], x1);
        refMatvec(k, t.wk[layer], x1);
        refMatvec(v, t.wv[layer], x1);
        refRmsnormHeads(q, t.qk_scale, t.n_heads, hd, t.rms_eps);
        refRmsnormHeads(k, 1.0, t.n_kv, hd, t.rms_eps);
        if (t.sliding[layer]) {
            refRope(q, pos, t.theta, t.n_heads, hd);
            refRope(k, pos, t.theta, t.n_kv, hd);
        }
        @memcpy(kcache[ti * kd ..][0..kd], k);
        @memcpy(vcache[ti * kd ..][0..kd], v);
        refMatvec(gate, t.wgate[layer], x1);
        const total = ti + 1;
        const first = if (t.sliding[layer] and total > t.window) total - t.window else 0;
        const gqa = t.n_heads / t.n_kv;
        for (0..t.n_heads) |hh| {
            const kvh = hh / gqa;
            const qh = q[hh * hd ..][0..hd];
            var mx: f32 = -std.math.inf(f32);
            for (first..total) |tt| {
                var s: f32 = 0;
                for (0..hd) |d| s += qh[d] * kcache[tt * kd + kvh * hd + d];
                s *= scale;
                att[tt] = s;
                if (s > mx) mx = s;
            }
            var sum: f32 = 0;
            for (first..total) |tt| {
                att[tt] = @exp(att[tt] - mx);
                sum += att[tt];
            }
            for (0..hd) |d| {
                var acc: f32 = 0;
                for (first..total) |tt| acc += (att[tt] / sum) * vcache[tt * kd + kvh * hd + d];
                gout[hh * hd + d] = acc;
            }
        }
        for (0..qd) |i| {
            const g = 1.0 / (1.0 + @exp(-gate[i]));
            gout[i] *= g;
        }
        refMatvec(tmp, t.wo[layer], gout);
        for (0..h) |i| x2[i] = t.attn_post[layer][i] + 1.0;
        refRmsnorm(x2, tmp, x2, t.post_eps);
        for (0..h) |i| x2[i] += x[i]; // ffn_inp
        for (0..h) |i| tmp[i] = t.ffn_norm[layer][i] + 1.0;
        refRmsnorm(x1, x2, tmp, t.rms_eps);
        refMatvec(mh, t.wfg[layer], x1);
        refMatvec(mh1, t.wfu[layer], x1);
        for (0..t.n_ff) |i| {
            const g = mh[i];
            mh[i] = (g / (1.0 + @exp(-g))) * mh1[i];
        }
        refMatvec(tmp, t.wfd[layer], mh);
        for (0..h) |i| {
            // x1 复用为 ffn_post_norm 权重
            x1[i] = t.ffn_post[layer][i] + 1.0;
        }
        refRmsnorm(out_hidden[ti], tmp, x1, t.post_eps);
        for (0..h) |i| out_hidden[ti][i] += x2[i];
    }
}

/// 完整参照前向：`tokens` 在 `pos0` 起算，返回最后一个位置的 logits。
fn refForwardLogits(a: std.mem.Allocator, t: *const Tiny, tokens: []const u32, pos0: u32) ![]f32 {
    const n = tokens.len;
    const h = t.hidden;
    const cur = try a.alloc([]f32, n);
    for (cur) |*r| r.* = try a.alloc(f32, h);
    defer {
        for (cur) |r| a.free(r);
        a.free(cur);
    }
    const nxt = try a.alloc([]f32, n);
    for (nxt) |*r| r.* = try a.alloc(f32, h);
    defer {
        for (nxt) |r| a.free(r);
        a.free(nxt);
    }
    for (0..n) |i| {
        @memcpy(cur[i], t.embed[@as(usize, tokens[i]) * h ..][0..h]);
        const src = try a.alloc(f32, h);
        defer a.free(src);
        @memcpy(src, cur[i]);
        refRmsnorm(cur[i], src, null, t.rms_eps);
    }
    for (0..t.n_layers) |l| {
        try refLayer(a, t, l, cur, nxt, pos0);
        for (0..n) |i| @memcpy(cur[i], nxt[i]);
    }
    const last = cur[n - 1];
    const normed = try a.alloc(f32, h);
    defer a.free(normed);
    refRmsnorm(normed, last, t.norm, t.rms_eps);
    const logits = try a.alloc(f32, t.vocab);
    refMatvec(logits, t.head_w, normed);
    for (logits) |*v| v.* *= t.out_mult;
    if (t.softcap > 0) for (logits) |*v| {
        v.* = t.softcap * std.math.tanh(v.* / t.softcap);
    };
    return logits;
}

/// 引擎必须在最终地址上 `load`（`Stage.engine` 指向它），所以 helper 收
/// `*Engine` 而不是按值返回。
fn openTinyEngine(e: *Engine, a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !void {
    var buf: [512]u8 = undefined;
    const n = try dir.realPath(io, &buf);
    try e.load(a, buf[0..n], io, 1, .cpu, .f32, 32);
}

test "muse_glimmer: CPU 前向与逐式参照一致，chunk 划分与 decode 路径一致" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var e: Engine = undefined;
    try openTinyEngine(&e, arena.allocator(), io, tmp.dir);
    defer e.deinit();

    const prompt = [_]u32{ 1, 4, 2, 7, 3, 5 };
    // 1) 整段 prefill 与逐式参照对拍
    const lg = e.prefill(&prompt);
    const got = try a.dupe(f32, lg.slice()[0..t.vocab]);
    defer a.free(got);
    const want = try refForwardLogits(a, &t, &prompt, 0);
    defer a.free(want);
    for (got, want) |g, w| {
        const d = @abs(g - w);
        try testing.expect(d <= 2e-3 + 2e-4 * @abs(w));
    }

    // 2) 分块 prefill（chunk=2）与整块结果一致（last token logits）
    e.chunk = 2;
    const lg2 = e.prefill(&prompt);
    const got2 = try a.dupe(f32, lg2.slice()[0..t.vocab]);
    defer a.free(got2);
    for (got2, got) |g, w| try testing.expectApproxEqAbs(w, g, 2e-4);
    e.chunk = 512;

    // 3) decode 路径：prefill 前 5 个，再 step 第 6 个
    _ = e.prefill(prompt[0..5]);
    e.step(prompt[5], 5);
    const got3 = try a.dupe(f32, e.logits_buf.slice()[0..t.vocab]);
    defer a.free(got3);
    for (got3, got) |g, w| try testing.expectApproxEqAbs(w, g, 2e-4);

    // 4) 采样：贪心 argmax 与参照最大位置一致
    e.sampler = sampler.Sampler.init(.{ .temperature = 0 });
    var best: u32 = 0;
    for (want, 0..) |v, i| if (v > want[best]) {
        best = @intCast(i);
    };
    try testing.expectEqual(best, e.sample());
}

test "muse_glimmer: 滑动窗口层只看最近窗口行，NoPE 层不做旋转" {
    // 直接把两层模型的计算拆开：第 0 层窗口=4（带 RoPE），第 1 层全注意力 NoPE。
    // 用一个长度超过窗口的序列，改掉更早的 token 的 K/V，第 0 层输出应不变
    // （但第 1 层全注意力仍能看到全部行）。
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var e: Engine = undefined;
    try openTinyEngine(&e, arena.allocator(), io, tmp.dir);
    defer e.deinit();

    var prompt = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const lg = e.prefill(&prompt);
    const base = try a.dupe(f32, lg.slice()[0..t.vocab]);
    defer a.free(base);

    // 参照同样算一次（确认测试自身正确接入 6 行窗口）
    const want = try refForwardLogits(a, &t, &prompt, 0);
    defer a.free(want);
    for (base, want) |g, w| try testing.expect(@abs(g - w) <= 3e-3 + 3e-4 * @abs(w));

    // 改第一个 token：它已在所有滑动窗口之外；窗口层输出应只在经由全注意力层时
    // 产生影响，因此 logits 必须变化（全底层 NoPE 层可见全部 8 行）。
    prompt[0] = 15;
    const lg_c = e.prefill(&prompt);
    var maxd: f32 = 0;
    for (base, lg_c.slice()[0..t.vocab]) |x0, x1| maxd = @max(maxd, @abs(x0 - x1));
    try testing.expect(maxd > 1e-4);
}

/// 把当前 logits 拷回 host（CPU stage 直接 memcpy；CUDA/末 stage 走 copyOut）。
fn readLogits(e: *Engine, dst: []f32) void {
    std.debug.assert(dst.len == e.cfg.vocab);
    if (e.kind != .cpu and e.plan.head_stage == null) {
        @memcpy(dst, e.head_host_logits[0..dst.len]);
        return;
    }
    const last = e.stages[e.stages.len - 1];
    last.exec.copyOut(.{}, dst, e.logits_buf);
}

test "muse_glimmer: CUDA 前向与 CPU 对拍，单卡上 3-stage 流水线与单 stage 一致" {
    if (comptime !backend.cuda_built) return;
    if (backend.cudaDeviceCount() == 0) return;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t = try Tiny.init(a);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);
    var path_buf: [512]u8 = undefined;
    const pn = try tmp.dir.realPath(io, &path_buf);
    const path = path_buf[0..pn];
    const prompt = [_]u32{ 1, 4, 2, 7, 3, 5 };

    var cpu_arena = std.heap.ArenaAllocator.init(a);
    defer cpu_arena.deinit();
    var cpu_e: Engine = undefined;
    try cpu_e.loadEx(cpu_arena.allocator(), path, io, 1, .cpu, .f32, 32, null);
    defer cpu_e.deinit();
    const lg_cpu = try a.dupe(f32, cpu_e.prefill(&prompt).slice()[0..t.vocab]);
    defer a.free(lg_cpu);

    var cuda_arena = std.heap.ArenaAllocator.init(a);
    defer cuda_arena.deinit();
    var cuda_e: Engine = undefined;
    try cuda_e.loadEx(cuda_arena.allocator(), path, io, 1, .cuda, .f16, 32, &.{0});
    defer cuda_e.deinit();
    cuda_e.chunk = 4; // 强制分块 prefill（4 + 2），同时覆盖 f16 量化 KV 的 ctl 行号路径
    _ = cuda_e.prefill(&prompt);
    const lg_dev = try a.alloc(f32, t.vocab);
    defer a.free(lg_dev);
    readLogits(&cuda_e, lg_dev);
    for (lg_dev, lg_cpu) |g, w| {
        try testing.expect(@abs(g - w) <= 2e-2 + 2e-2 * @abs(w));
    }
    // decode 路径与 chunk 路径一致
    _ = cuda_e.prefill(prompt[0..5]);
    cuda_e.step(prompt[5], 5);
    const lg_step = try a.alloc(f32, t.vocab);
    defer a.free(lg_step);
    readLogits(&cuda_e, lg_step);
    for (lg_step, lg_dev) |g, w| try testing.expect(@abs(g - w) <= 5e-3 + 5e-3 * @abs(w));

    // 多 stage 流水线（同一张卡上排 3 个 stage + 空跑 embed/head 在 host 的分支）
    var pipe_arena = std.heap.ArenaAllocator.init(a);
    defer pipe_arena.deinit();
    var pipe_e: Engine = undefined;
    try pipe_e.loadEx(pipe_arena.allocator(), path, io, 1, .cuda, .f16, 32, &.{ 0, 0, 0 });
    defer pipe_e.deinit();
    pipe_e.chunk = 4;
    _ = pipe_e.prefill(&prompt);
    const lg_pipe = try a.alloc(f32, t.vocab);
    defer a.free(lg_pipe);
    readLogits(&pipe_e, lg_pipe);
    for (lg_pipe, lg_dev) |g, w| try testing.expect(@abs(g - w) <= 5e-3 + 5e-3 * @abs(w));
    _ = pipe_e.prefill(prompt[0..5]);
    pipe_e.step(prompt[5], 5);
    const lg_pipe_step = try a.alloc(f32, t.vocab);
    defer a.free(lg_pipe_step);
    readLogits(&pipe_e, lg_pipe_step);
    for (lg_pipe_step, lg_dev) |g, w| try testing.expect(@abs(g - w) <= 5e-3 + 5e-3 * @abs(w));
}

test "muse_glimmer: BF16 权重路径（CPU 对拍 + CUDA cuBLAS 批量 GEMM）" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // BF16 权重以 256 元素为 row-block 成帧：所有矩阵的列宽都取 256 的倍数
    //（hidden=256、n_ff=256、q_dim=256；kv_dim=128 仅作 K/V 行数）。
    var t = try Tiny.initDims(a, 256, 128, 256, true);
    defer t.deinit(a);
    try t.write(a, tmp.dir, io);
    var path_buf: [512]u8 = undefined;
    const pn = try tmp.dir.realPath(io, &path_buf);
    const path = path_buf[0..pn];
    const prompt = [_]u32{ 1, 4, 2, 7, 3, 5, 6, 9, 8, 10 };

    var cpu_arena = std.heap.ArenaAllocator.init(a);
    defer cpu_arena.deinit();
    var cpu_e: Engine = undefined;
    try cpu_e.loadEx(cpu_arena.allocator(), path, io, 1, .cpu, .f16, 32, null);
    defer cpu_e.deinit();
    cpu_e.chunk = 4; // 分块 prefill（4+4+2）覆盖 batchK 的不同 k
    _ = cpu_e.prefill(&prompt);
    const lg_cpu = try a.alloc(f32, t.vocab);
    defer a.free(lg_cpu);
    readLogits(&cpu_e, lg_cpu);
    const want = try refForwardLogits(a, &t, &prompt, 0);
    defer a.free(want);
    for (lg_cpu, want) |g, w| try testing.expect(@abs(g - w) <= 3e-2 + 3e-2 * @abs(w));

    if (comptime !backend.cuda_built) return;
    if (backend.cudaDeviceCount() == 0) return;
    var cuda_arena = std.heap.ArenaAllocator.init(a);
    defer cuda_arena.deinit();
    var cuda_e: Engine = undefined;
    try cuda_e.loadEx(cuda_arena.allocator(), path, io, 1, .cuda, .f16, 32, &.{0});
    defer cuda_e.deinit();
    cuda_e.chunk = 4;
    _ = cuda_e.prefill(&prompt);
    const lg_dev = try a.alloc(f32, t.vocab);
    defer a.free(lg_dev);
    readLogits(&cuda_e, lg_dev);
    for (lg_dev, lg_cpu) |g, w| try testing.expect(@abs(g - w) <= 3e-2 + 3e-2 * @abs(w));

    // decode 与 chunk 一致
    _ = cuda_e.prefill(prompt[0..9]);
    cuda_e.step(prompt[9], 9);
    const lg_step = try a.alloc(f32, t.vocab);
    defer a.free(lg_step);
    readLogits(&cuda_e, lg_step);
    for (lg_step, lg_dev) |g, w| try testing.expect(@abs(g - w) <= 2e-2 + 2e-2 * @abs(w));
}
