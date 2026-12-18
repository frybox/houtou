//! DeepSeek-V4.1-Flash 文本主干（GGUF 元数据前缀 `deepseek41.*`）。
//!
//! 结构对照 `maya` 的 tools/ds4/ref.py（DeepSeek 官方 inference/model.py 的参考）：
//! 超连接（mHC，4 路残差 + 延迟 pre-mix）、滑动窗口加压缩稀疏注意力（MLA 式
//! 单头潜向量 D=512，压缩层组、两级索引器/候选块）、Engram 词级哈希注入
//! （GGUF 里元数据叫 ple.*）、sqrt-softplus 路由 MoE。逐 token 增量前向维护
//! 每层 128 槽原始 KV 环、每个 KV 源层的压缩 KV / 索引键缓存与未满组的暂存。
//!
//! 权重零拷贝来自 mmap；稠密矩阵由 `e.o`（CPU 或 CUDA）计算，路由专家固定
//! 用主机上下文（满精度模型远超显存）。所有数值核心经 `host_ops` 的 C kernel
//! 或后端 matvec 完成。

const std = @import("std");
const gguf = @import("../gguf.zig");
const backend = @import("../backend.zig");
const common = @import("common.zig");
const ops = backend.host_ops;
const cpu_ops = @import("../backends/cpu/backend.zig");
const Sampler = @import("../sampler.zig").Sampler;
const Io = std.Io;
const A = std.mem.Allocator;
const Bytes = []const u8;
const Matrix = backend.Matrix;

fn ci(x: usize) c_int {
    return @intCast(x);
}
fn cu(x: c_int) usize {
    return @intCast(x);
}
fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

// ---------------------------------------------------------------------------
// 元数据读取
// ---------------------------------------------------------------------------

fn keyUint(g: *const gguf.File, key: []const u8) !usize {
    const v = g.getUint(key) orelse return error.MissingConfig;
    if (v == 0 or v > std.math.maxInt(i32)) return error.InvalidConfig;
    return @intCast(v);
}
fn keyUintOpt(g: *const gguf.File, key: []const u8) ?usize {
    const v = g.getUint(key) orelse return null;
    if (v > std.math.maxInt(i32)) return null;
    return @intCast(v);
}
fn keyFloat(g: *const gguf.File, key: []const u8) !f32 {
    const v = g.getFloat(key) orelse return error.MissingConfig;
    if (!std.math.isFinite(v)) return error.InvalidConfig;
    return @floatCast(v);
}
fn keyFloatOpt(g: *const gguf.File, key: []const u8) ?f32 {
    const v = g.getFloat(key) orelse return null;
    return @floatCast(v);
}
fn keyBool(g: *const gguf.File, key: []const u8) ?bool {
    const v = g.findKey(key) orelse return null;
    return switch (v.*) {
        .boolean => |b| b,
        else => null,
    };
}
fn keyString(g: *const gguf.File, key: []const u8) ?[]const u8 {
    return g.getString(key);
}

fn arrayU64(a: A, g: *const gguf.File, key: []const u8) ![]u64 {
    const v = g.findKey(key) orelse return error.MissingConfig;
    if (v.* != .array) return error.InvalidConfig;
    const out = try a.alloc(u64, @intCast(v.array.count));
    var r = gguf.arrayReader(g, v.array);
    for (out) |*x| x.* = try gguf.arrayElemU64(&r, v.array.element_type);
    return out;
}
fn arrayU64Opt(a: A, g: *const gguf.File, key: []const u8) !?[]u64 {
    if (g.findKey(key) == null) return null;
    return try arrayU64(a, g, key);
}
fn arrayF32(a: A, g: *const gguf.File, key: []const u8) ![]f32 {
    const v = g.findKey(key) orelse return error.MissingConfig;
    if (v.* != .array) return error.InvalidConfig;
    const out = try a.alloc(f32, @intCast(v.array.count));
    var r = gguf.arrayReader(g, v.array);
    for (out) |*x| {
        const raw = try gguf.arrayElemU64(&r, v.array.element_type);
        x.* = switch (v.array.element_type) {
            .float32 => @bitCast(@as(u32, @intCast(raw))),
            .float64 => @floatCast(@as(f64, @bitCast(raw))),
            .int32 => @floatFromInt(@as(i32, @bitCast(@as(u32, @intCast(raw))))),
            .uint32 => @floatFromInt(@as(u32, @intCast(raw))),
            .int64 => @floatFromInt(@as(i64, @bitCast(raw))),
            .uint64 => @floatFromInt(raw),
            else => return error.InvalidConfig,
        };
    }
    return out;
}
fn arrayF32Opt(a: A, g: *const gguf.File, key: []const u8) !?[]f32 {
    if (g.findKey(key) == null) return null;
    return try arrayF32(a, g, key);
}

// 读取 I32/I64 张量数组（新转换器把哈希参数存成张量）。
fn intTensorU64(a: A, g: *const gguf.File, t: *const gguf.Tensor) ![]u64 {
    const data = try g.tensorData(t);
    const out = try a.alloc(u64, @intCast(t.nElems()));
    switch (t.ttype) {
        .i32 => {
            var p: usize = 0;
            for (out) |*x| {
                const v: i32 = @bitCast(std.mem.readInt(u32, data[p..][0..4], .little));
                x.* = @intCast(v);
                p += 4;
            }
        },
        .i64 => {
            var p: usize = 0;
            for (out) |*x| {
                const v: i64 = @bitCast(std.mem.readInt(u64, data[p..][0..8], .little));
                x.* = @intCast(v);
                p += 8;
            }
        },
        else => return error.InvalidConfig,
    }
    return out;
}

// ---------------------------------------------------------------------------
// 配置
// ---------------------------------------------------------------------------
const Source = struct { g: *const gguf.File, t: *const gguf.Tensor };
fn findTensorAny(files: []const gguf.File, name: []const u8) ?Source {
    for (files) |*f| if (f.findTensor(name)) |t| return .{ .g = f, .t = t };
    return null;
}
fn intTensorAny(a: A, files: []const gguf.File, name: []const u8) !?[]u64 {
    const s = findTensorAny(files, name) orelse return null;
    return try intTensorU64(a, s.g, s.t);
}

const EngramCfg = struct {
    layers: []const usize,
    max_ngram: usize,
    heads: usize,
    head_dim: usize,
    cols: usize,
    multipliers: []const u64,
    primes: []const u64,
    offsets: []const u64,
    rows: []const u64,
    token_map: []const u32,
    pad: u32,
};

const Config = struct {
    n_layers: usize,
    vocab: usize,
    dim: usize,
    heads: usize,
    head_dim: usize,
    value_dim: usize,
    rd: usize,
    qrank: usize,
    orank: usize,
    groups: usize,
    qdim: usize,
    out_low: usize,
    ne: usize,
    top: usize,
    shexp: usize,
    ff: usize,
    swa: usize,
    ih: usize,
    idim: usize,
    top_k: usize,
    cand_src: ?usize,
    cand_blocks: usize,
    cand_block_size: usize,
    hc: usize,
    hc_iters: usize,
    hc_eps: f32,
    rms_eps: f32,
    theta: f32,
    comp_theta: f32,
    rope_factor: f32,
    rope_orig: usize,
    beta_fast: f32,
    beta_slow: f32,
    expert_scale: f32,
    norm_topk: bool,
    swiglu_exp: []const f32,
    swiglu_shexp: []const f32,
    ratios: []const u8,
    is_kv_src: []bool,
    is_index_src: []bool,
    is_engram: []bool,
    engram: ?EngramCfg,
    eos: u32,
    model_ctx: usize,
};

fn parseConfig(a: A, g: *const gguf.File, files: []const gguf.File) !Config {
    const arch = g.getString("general.architecture") orelse return error.MissingArchitecture;
    if (!std.mem.eql(u8, arch, "deepseek41")) return error.UnsupportedArchitecture;

    const n_layers = keyUintOpt(g, "deepseek41.block_count") orelse
        try keyUint(g, "deepseek41.num_hidden_layers");
    const dim = keyUintOpt(g, "deepseek41.embedding_length") orelse
        try keyUint(g, "deepseek41.hidden_size");
    const heads = keyUintOpt(g, "deepseek41.attention.head_count") orelse
        try keyUint(g, "deepseek41.num_attention_heads");
    const head_kv = keyUintOpt(g, "deepseek41.attention.head_count_kv") orelse
        try keyUint(g, "deepseek41.num_key_value_heads");
    const head_dim = keyUintOpt(g, "deepseek41.attention.key_length") orelse
        try keyUint(g, "deepseek41.head_dim");
    const value_dim = keyUintOpt(g, "deepseek41.attention.value_length") orelse head_dim;
    const rd = keyUintOpt(g, "deepseek41.rope.dimension_count") orelse
        try keyUint(g, "deepseek41.qk_rope_head_dim");
    const qrank = keyUintOpt(g, "deepseek41.attention.q_lora_rank") orelse
        try keyUint(g, "deepseek41.q_lora_rank");
    const orank = keyUintOpt(g, "deepseek41.attention.output_lora_rank") orelse
        try keyUint(g, "deepseek41.o_lora_rank");
    const groups = keyUintOpt(g, "deepseek41.attention.output_group_count") orelse
        try keyUint(g, "deepseek41.o_groups");
    const ne = keyUintOpt(g, "deepseek41.expert_count") orelse
        try keyUint(g, "deepseek41.n_routed_experts");
    const top = keyUintOpt(g, "deepseek41.expert_used_count") orelse
        try keyUint(g, "deepseek41.num_experts_per_tok");
    const shexp = keyUintOpt(g, "deepseek41.expert_shared_count") orelse
        (keyUintOpt(g, "deepseek41.n_shared_experts") orelse 1);
    const ff = keyUintOpt(g, "deepseek41.expert_feed_forward_length") orelse
        try keyUint(g, "deepseek41.moe_intermediate_size");
    const swa = keyUintOpt(g, "deepseek41.attention.sliding_window") orelse
        try keyUint(g, "deepseek41.sliding_window");
    const ih = keyUintOpt(g, "deepseek41.attention.indexer.head_count") orelse
        try keyUint(g, "deepseek41.index_n_heads");
    const idim = keyUintOpt(g, "deepseek41.attention.indexer.key_length") orelse
        try keyUint(g, "deepseek41.index_head_dim");
    const top_k = keyUintOpt(g, "deepseek41.attention.indexer.top_k") orelse
        try keyUint(g, "deepseek41.index_topk");
    const cand_src_raw = keyUintOpt(g, "deepseek41.attention.indexer.candidate_source_layer") orelse
        keyUintOpt(g, "deepseek41.attention.candidate_source_layer_id") orelse
        keyUintOpt(g, "deepseek41.candidate_source_layer_id");
    const cand_blocks = keyUintOpt(g, "deepseek41.attention.indexer.candidate_top_k_blocks") orelse
        keyUintOpt(g, "deepseek41.attention.candidate_topk_blocks") orelse
        keyUintOpt(g, "deepseek41.candidate_topk_blocks") orelse 0;
    const cand_block_size = keyUintOpt(g, "deepseek41.attention.indexer.candidate_block_size") orelse
        keyUintOpt(g, "deepseek41.attention.candidate_block_size") orelse
        keyUintOpt(g, "deepseek41.candidate_block_size") orelse 0;
    const hc = keyUintOpt(g, "deepseek41.hyper_connection.count") orelse
        try keyUint(g, "deepseek41.hc_mult");
    const hc_iters = keyUintOpt(g, "deepseek41.hyper_connection.sinkhorn_iterations") orelse
        try keyUint(g, "deepseek41.hc_sinkhorn_iters");
    const hc_eps = keyFloatOpt(g, "deepseek41.hyper_connection.epsilon") orelse
        try keyFloat(g, "deepseek41.hc_eps");
    const rms_eps = keyFloatOpt(g, "deepseek41.attention.layer_norm_rms_epsilon") orelse
        try keyFloat(g, "deepseek41.rms_norm_eps");
    const theta = keyFloatOpt(g, "deepseek41.rope.freq_base") orelse
        try keyFloat(g, "deepseek41.rope_theta");
    const comp_theta = keyFloatOpt(g, "deepseek41.attention.compress_rope_freq_base") orelse
        try keyFloat(g, "deepseek41.compress_rope_theta");
    const rope_factor = keyFloatOpt(g, "deepseek41.rope.scaling.factor") orelse
        try keyFloat(g, "deepseek41.rope_scaling.factor");
    const rope_orig = keyUintOpt(g, "deepseek41.rope.scaling.original_context_length") orelse
        (keyUintOpt(g, "deepseek41.rope_scaling.original_max_position_embeddings") orelse 0);
    const beta_fast = keyFloatOpt(g, "deepseek41.rope.scaling.yarn_beta_fast") orelse
        try keyFloat(g, "deepseek41.rope_scaling.beta_fast");
    const beta_slow = keyFloatOpt(g, "deepseek41.rope.scaling.yarn_beta_slow") orelse
        try keyFloat(g, "deepseek41.rope_scaling.beta_slow");
    const expert_scale = keyFloatOpt(g, "deepseek41.expert_weights_scale") orelse
        (keyFloatOpt(g, "deepseek41.routed_scaling_factor") orelse 1.0);
    const norm_topk = keyBool(g, "deepseek41.norm_topk_prob") orelse
        keyBool(g, "deepseek41.expert_weights_norm") orelse true;
    const model_ctx = keyUintOpt(g, "deepseek41.context_length") orelse
        try keyUint(g, "deepseek41.max_position_embeddings");
    const eos: u32 = @intCast(g.getUint("tokenizer.ggml.eos_token_id") orelse return error.MissingConfig);

    // 校验门控与激活约定（与 ds4 config_validate_deepseek41_model 对齐）。
    if (keyString(g, "deepseek41.scoring_func")) |s| {
        if (!std.mem.eql(u8, s, "sqrtsoftplus")) return error.UnsupportedConfig;
    } else if (keyUintOpt(g, "deepseek41.expert_gating_func")) |v| {
        if (v != 4) return error.UnsupportedConfig;
    }
    if (keyString(g, "deepseek41.hidden_act")) |s| {
        if (!std.mem.eql(u8, s, "silu")) return error.UnsupportedConfig;
    }
    if (keyString(g, "deepseek41.topk_method")) |s| {
        if (!std.mem.eql(u8, s, "noaux_tc")) return error.UnsupportedConfig;
    }
    if (head_kv != 1) return error.InvalidConfig;
    if (hc < 2 or hc > 16 or hc_iters == 0 or hc_iters > 64) return error.InvalidConfig;
    if (top == 0 or top > ne or ne > 4096) return error.InvalidConfig;
    if (shexp != 1) return error.InvalidConfig;
    if (heads == 0 or head_dim == 0 or value_dim != head_dim) return error.InvalidConfig;
    if (rd == 0 or rd % 2 != 0 or rd > @min(head_dim, idim) or rd > 128) return error.InvalidConfig;
    if (dim % 32 != 0 or head_dim % 32 != 0 or idim % 32 != 0) return error.InvalidConfig;
    if (qrank == 0 or orank == 0 or groups == 0) return error.InvalidConfig;
    if ((heads * head_dim) % groups != 0) return error.InvalidConfig;
    if ((heads * head_dim / groups) % 32 != 0) return error.InvalidConfig;
    if (swa == 0) return error.InvalidConfig;
    if (cand_blocks == 0 or cand_block_size == 0) {
        if (cand_src_raw != null) return error.InvalidConfig;
    }

    const tokens = g.findKey("tokenizer.ggml.tokens") orelse return error.MissingConfig;
    if (tokens.* != .array or tokens.array.count <= eos) return error.InvalidConfig;
    const vocab: usize = @intCast(tokens.array.count);

    const ratios_u = try arrayU64(a, g, "deepseek41.attention.compress_ratios");
    if (ratios_u.len < n_layers) return error.InvalidConfig;
    const ratios = try a.alloc(u8, n_layers);
    for (0..n_layers) |i| {
        if (ratios_u[i] > 8) return error.InvalidConfig;
        ratios[i] = @intCast(ratios_u[i]);
    }
    const kv_u = (try arrayU64Opt(a, g, "deepseek41.attention.kv_source_layers")) orelse
        (try arrayU64Opt(a, g, "deepseek41.kv_source_layer_ids")) orelse return error.MissingConfig;
    const ix_u = (try arrayU64Opt(a, g, "deepseek41.attention.indexer.source_layers")) orelse
        (try arrayU64Opt(a, g, "deepseek41.index_source_layer_ids")) orelse return error.MissingConfig;
    const is_kv_src = try a.alloc(bool, n_layers);
    const is_index_src = try a.alloc(bool, n_layers);
    @memset(is_kv_src, false);
    @memset(is_index_src, false);
    for (kv_u) |v| {
        if (v >= n_layers) return error.InvalidConfig;
        is_kv_src[v] = true;
    }
    for (ix_u) |v| {
        if (v >= n_layers) return error.InvalidConfig;
        is_index_src[v] = true;
    }
    // 每个 kv 源层必须同时是 index 源层（共享索引键），每个非零压缩层必须有已出现的源层。
    var last_src: ?usize = null;
    for (0..n_layers) |li| {
        if (is_kv_src[li]) {
            if (!is_index_src[li]) return error.InvalidConfig;
            if (ratios[li] == 0) return error.InvalidConfig;
            last_src = li;
        }
        if (ratios[li] != 0) {
            if (last_src == null) return error.InvalidConfig;
            if (ratios[last_src.?] != ratios[li]) return error.InvalidConfig;
        } else if (is_index_src[li] or is_kv_src[li]) return error.InvalidConfig;
    }
    var cand_src: ?usize = null;
    if (cand_src_raw) |v| {
        if (v >= n_layers or !is_index_src[v]) return error.InvalidConfig;
        cand_src = v;
    }

    var swiglu_exp: ?[]f32 = try arrayF32Opt(a, g, "deepseek41.swiglu_clamp_exp");
    var swiglu_shexp: ?[]f32 = try arrayF32Opt(a, g, "deepseek41.swiglu_clamp_shexp");
    if (swiglu_exp == null) {
        if (keyFloatOpt(g, "deepseek41.swiglu_limit")) |v| {
            const arr = try a.alloc(f32, n_layers);
            @memset(arr, v);
            swiglu_exp = arr;
        } else {
            const arr = try a.alloc(f32, n_layers);
            @memset(arr, 0);
            swiglu_exp = arr;
        }
    }
    if (swiglu_shexp == null) {
        const arr = try a.alloc(f32, n_layers);
        for (0..n_layers) |i| arr[i] = swiglu_exp.?[i];
        swiglu_shexp = arr;
    }
    if (swiglu_exp.?.len < n_layers or swiglu_shexp.?.len < n_layers) return error.InvalidConfig;

    // ---- Engram / PLE 配置 ----
    var engram: ?EngramCfg = null;
    var is_engram = try a.alloc(bool, n_layers);
    @memset(is_engram, false);
    const layers_key: ?[]const u8 = if (g.findKey("deepseek41.ple.layers") != null) "deepseek41.ple.layers" else if (g.findKey("deepseek41.engram.layer_ids") != null) "deepseek41.engram.layer_ids" else if (g.findKey("deepseek41.engram.layers") != null) "deepseek41.engram.layers" else null;
    if (layers_key) |lk| {
        const layers_u = try arrayU64(a, g, lk);
        if (layers_u.len == 0) return error.InvalidConfig;
        const layers = try a.alloc(usize, layers_u.len);
        for (layers_u, 0..) |v, i| {
            if (v >= n_layers) return error.InvalidConfig;
            layers[i] = @intCast(v);
            is_engram[@intCast(v)] = true;
        }
        const using_ple = std.mem.eql(u8, lk, "deepseek41.ple.layers");
        const ngram = if (using_ple)
            try keyUint(g, "deepseek41.ple.ngram_size")
        else
            try keyUint(g, "deepseek41.engram.max_ngram_size");
        const heads_per = if (using_ple)
            try keyUint(g, "deepseek41.ple.heads_per_ngram")
        else
            try keyUint(g, "deepseek41.engram.head_count");
        const ehd = if (using_ple)
            (keyUintOpt(g, "deepseek41.embedding_length_per_layer_input") orelse
                try keyUint(g, "deepseek41.ple.head_dim"))
        else
            (keyUintOpt(g, "deepseek41.engram.head_dim") orelse
                try keyUint(g, "deepseek41.embedding_length_per_layer_input"));
        if (ngram < 2 or ngram > 16 or heads_per == 0 or ehd == 0 or ehd % 32 != 0) return error.InvalidConfig;
        const cols = (ngram - 1) * heads_per;
        const nl = layers.len;

        // 哈希参数：优先元数据数组，缺失时读取张量。
        const mult_temp = (try arrayU64Opt(a, g, "deepseek41.ple.layer_multipliers")) orelse
            (try arrayU64Opt(a, g, "deepseek41.engram.multipliers")) orelse
            (try intTensorAny(a, files, "engram_multipliers.weight")) orelse return error.MissingConfig;
        if (mult_temp.len != nl * ngram) return error.InvalidConfig;
        const multipliers = mult_temp;

        var primes: []u64 = undefined;
        var offsets: []u64 = undefined;
        var rows: []u64 = undefined;
        if (g.findKey("deepseek41.ple.head_offsets") != null or g.findKey("deepseek41.ple.head_vocab_sizes") != null) {
            const offs = try arrayU64(a, g, "deepseek41.ple.head_offsets");
            const sizes = try arrayU64(a, g, "deepseek41.ple.head_vocab_sizes");
            if (offs.len != nl * cols or sizes.len != offs.len) return error.InvalidConfig;
            primes = try a.alloc(u64, sizes.len);
            offsets = try a.alloc(u64, sizes.len);
            rows = try a.alloc(u64, nl);
            for (0..nl) |i| {
                const base = offs[i * cols];
                for (0..cols) |j| {
                    const o = offs[i * cols + j];
                    const sz = sizes[i * cols + j];
                    if (sz == 0 or o < base) return error.InvalidConfig;
                    primes[i * cols + j] = sz;
                    offsets[i * cols + j] = o - base;
                    if (j > 0 and o != offs[i * cols + j - 1] + sizes[i * cols + j - 1]) return error.InvalidConfig;
                }
                rows[i] = offs[i * cols + cols - 1] + sizes[i * cols + cols - 1] - base;
            }
        } else {
            primes = (try arrayU64Opt(a, g, "deepseek41.engram.primes")) orelse
                (try intTensorAny(a, files, "engram_primes.weight")) orelse return error.MissingConfig;
            offsets = (try arrayU64Opt(a, g, "deepseek41.engram.offsets")) orelse
                (try intTensorAny(a, files, "engram_offsets.weight")) orelse return error.MissingConfig;
            rows = (try arrayU64Opt(a, g, "deepseek41.engram.num_embeddings")) orelse return error.MissingConfig;
            if (primes.len != nl * cols or offsets.len != primes.len or rows.len != nl) return error.InvalidConfig;
            for (0..nl) |i| {
                var sum: u64 = 0;
                for (0..cols) |j| {
                    if (primes[i * cols + j] == 0) return error.InvalidConfig;
                    sum += primes[i * cols + j];
                }
                if (sum != rows[i]) return error.InvalidConfig;
            }
        }

        const tm_u = (try arrayU64Opt(a, g, "deepseek41.engram.token_map")) orelse
            (try intTensorAny(a, files, "engram_token_map.weight")) orelse return error.MissingConfig;
        if (tm_u.len < vocab) return error.InvalidConfig;
        const token_map = try a.alloc(u32, vocab);
        var max_tm: u64 = 0;
        for (0..vocab) |i| {
            if (tm_u[i] > std.math.maxInt(u32)) return error.InvalidConfig;
            token_map[i] = @intCast(tm_u[i]);
            if (tm_u[i] > max_tm) max_tm = tm_u[i];
        }
        if (g.getUint("deepseek41.engram.compressed_vocab_size")) |cv| {
            if (max_tm >= cv) return error.InvalidConfig;
        }
        var pad: u32 = undefined;
        if (g.getUint("deepseek41.engram.pad_id")) |p| {
            pad = @intCast(p);
        } else {
            const pad_tok = keyUintOpt(g, "deepseek41.engram.pad_token_id") orelse 2;
            if (pad_tok >= vocab) return error.InvalidConfig;
            pad = token_map[pad_tok];
        }
        engram = .{
            .layers = layers,
            .max_ngram = ngram,
            .heads = heads_per,
            .head_dim = ehd,
            .cols = cols,
            .multipliers = multipliers,
            .primes = primes,
            .offsets = offsets,
            .rows = rows,
            .token_map = token_map,
            .pad = pad,
        };
    }

    return .{
        .n_layers = n_layers,
        .vocab = vocab,
        .dim = dim,
        .heads = heads,
        .head_dim = head_dim,
        .value_dim = value_dim,
        .rd = rd,
        .qrank = qrank,
        .orank = orank,
        .groups = groups,
        .qdim = heads * head_dim,
        .out_low = groups * orank,
        .ne = ne,
        .top = top,
        .shexp = shexp,
        .ff = ff,
        .swa = swa,
        .ih = ih,
        .idim = idim,
        .top_k = top_k,
        .cand_src = cand_src,
        .cand_blocks = cand_blocks,
        .cand_block_size = cand_block_size,
        .hc = hc,
        .hc_iters = hc_iters,
        .hc_eps = hc_eps,
        .rms_eps = rms_eps,
        .theta = theta,
        .comp_theta = comp_theta,
        .rope_factor = rope_factor,
        .rope_orig = rope_orig,
        .beta_fast = beta_fast,
        .beta_slow = beta_slow,
        .expert_scale = expert_scale,
        .norm_topk = norm_topk,
        .swiglu_exp = swiglu_exp.?,
        .swiglu_shexp = swiglu_shexp.?,
        .ratios = ratios,
        .is_kv_src = is_kv_src,
        .is_index_src = is_index_src,
        .is_engram = is_engram,
        .engram = engram,
        .eos = eos,
        .model_ctx = model_ctx,
    };
}

// ---------------------------------------------------------------------------
// 权重与运行状态
// ---------------------------------------------------------------------------

const EngramLayer = struct {
    table: []const u8,
    row_bytes: usize,
    rows: usize,
    /// 0: MXFP8（[E8M0][32xE4M3] 块）；1: 256 个 E4M3 + 8 字节 E8M0；
    /// 2: 常规 ggml 量化行块。
    layout: u8,
    kind: gguf.TensorType,
    kv: Matrix,
    w: []const f32,
};

const LayerWeights = struct {
    hc_attn_fn: Matrix,
    hc_attn_scale: []const f32,
    hc_attn_base: []const f32,
    hc_ffn_fn: Matrix,
    hc_ffn_scale: []const f32,
    hc_ffn_base: []const f32,
    attn_norm: []const f32,
    attn_sinks: []const f32,
    q_a: Matrix,
    q_a_norm: []const f32,
    q_b: Matrix,
    kv_a: Matrix,
    kv_a_norm: []const f32,
    out_a: []Matrix,
    out_b: Matrix,
    comp_kv: ?Matrix,
    comp_gate: ?Matrix,
    comp_norm: ?[]const f32,
    idx_wk: ?Matrix,
    idx_k_norm: ?[]const f32,
    idx_wq_b: ?Matrix,
    idx_proj: ?Matrix,
    ffn_norm: []const f32,
    router: Matrix,
    router_bias: []const f32,
    gate_exps: Matrix,
    up_exps: Matrix,
    down_exps: Matrix,
    gate_shexp: Matrix,
    up_shexp: Matrix,
    down_shexp: Matrix,
    engram: ?EngramLayer,
};

const LayerState = struct {
    raw_kv: []f32,
};

const SourceState = struct {
    layer: usize,
    ratio: usize,
    ckv: []f32,
    ckv_len: usize,
    ik: []f32,
    ik_len: usize,
    pend_k: []f32,
    pend_g: []f32,
    pend_n: usize,
};

const State = struct {
    pos: usize,
    hist: []u32,
    hist_len: usize,
    layers: []LayerState,
    sources: []SourceState,
    cur_topk: []c_int,
    cur_topk_n: usize,
    cand_mask: []u8,
    cand_len: usize,
    cand_valid: bool,
};

const Scratch = struct {
    h: []f32,
    h_next: []f32,
    emb: []f32,
    hc_flat: []f32,
    hc_mix: []f32,
    a_split: []f32,
    f_split: []f32,
    pre_mix: []f32,
    x_norm: []f32,
    qr: []f32,
    q: []f32,
    kv: []f32,
    latent: []f32,
    comp_k: []f32,
    comp_g: []f32,
    agg: []f32,
    attn_o: []f32,
    attn_parts: []f32,
    attn_out: []f32,
    keys_ptr: [][*]const f32,
    key_scores: []f32,
    idx_q: []f32,
    idx_k_row: []f32,
    idx_w: []f32,
    idx_scores: []f32,
    cand_pool: []f32,
    cand_blocks: []c_int,
    idx_tmp: []c_int,
    moe_logits: []f32,
    moe_scores: []f32,
    moe_keys: []f32,
    moe_ids: []c_int,
    moe_w: []f32,
    moe_gate: []f32,
    moe_up: []f32,
    moe_out: []f32,
    moe_shared: []f32,
    exp_gate: []f32,
    exp_up: []f32,
    exp_down: []f32,
    exp_planes: []usize,
    exp_xs: [][]const f32,
    engram_row: []f32,
    engram_kv: []f32,
    hash_rows: []u64,
};

const Loader = struct {
    a: A,
    files: []const gguf.File,
    base: Bytes = "",
    fn find(l: Loader, name: Bytes) !?Source {
        var buf: [160]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ l.base, name });
        for (l.files) |*g| if (g.findTensor(key)) |t| return .{ .g = g, .t = t };
        return null;
    }
    fn src(l: Loader, name: Bytes) !Source {
        return try l.find(name) orelse error.MissingTensor;
    }
    fn matrixAt(l: Loader, o: *backend.MatvecContext, name: Bytes, cols: usize, rows: usize, planes: usize, upload: bool) !Matrix {
        const s = try l.src(name);
        return Matrix.load(o, s.g, s.t, cols, rows, planes, upload);
    }
    fn vec(l: Loader, name: Bytes, n: usize) ![]const f32 {
        const s = try l.src(name);
        if (s.t.nElems() != n) return error.InvalidVectorShape;
        return try cpu_ops.loadTensorF32(l.a, s.g, s.t.name);
    }
    fn vecAny(l: Loader, name: Bytes, n: usize) !?[]const f32 {
        const s = (try l.find(name)) orelse return null;
        if (s.t.nElems() != n) return error.InvalidVectorShape;
        return try cpu_ops.loadTensorF32(l.a, s.g, s.t.name);
    }
};

fn mapFile(io: Io, path: Bytes) !std.Io.File.MemoryMap {
    const f = try Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    return f.createMemoryMap(io, .{ .len = @intCast((try f.stat(io)).size), .populate = false, .protection = .{ .read = true } });
}

fn buildInvFreq(a: A, rd: usize, orig_ctx: usize, base: f32, factor: f32, beta_fast: f32, beta_slow: f32) ![]f32 {
    const half = rd / 2;
    const out = try a.alloc(f32, half);
    const base_d: f64 = base;
    const orig: f64 = @floatFromInt(orig_ctx);
    var low: f64 = 0;
    var high: f64 = 0;
    if (orig_ctx > 0) {
        const rd_d: f64 = @floatFromInt(rd);
        const fast: f64 = beta_fast;
        const slow: f64 = beta_slow;
        low = @max(@floor(rd_d * @log(orig / (fast * 2.0 * std.math.pi)) / (2.0 * @log(base_d))), 0.0);
        high = @min(@ceil(rd_d * @log(orig / (slow * 2.0 * std.math.pi)) / (2.0 * @log(base_d))), rd_d - 1.0);
    }
    for (0..half) |j| {
        const jd: f64 = @floatFromInt(j);
        var f = std.math.pow(f64, base_d, -2.0 * jd / @as(f64, @floatFromInt(rd)));
        if (orig_ctx > 0) {
            const ramp_raw = (jd - low) / @max(high - low, 1e-3);
            const ramp = std.math.clamp(ramp_raw, 0.0, 1.0);
            const smooth = 1.0 - ramp;
            const factor_d: f64 = factor;
            f = (f / factor_d) * (1.0 - smooth) + f * smooth;
        }
        out[j] = @floatCast(f);
    }
    return out;
}

pub const Engine = struct {
    pub const max_seq = common.default_context_limit;

    arena: std.heap.ArenaAllocator,
    io: Io,
    maps: []Io.File.MemoryMap,
    g: gguf.File,
    o: backend.MatvecContext,
    host_o: ?backend.MatvecContext,
    sampler: Sampler = undefined,
    cfg: Config,
    limit: usize,
    eos: u32,
    inv_window: []const f32,
    inv_comp: []const f32,
    embed: Matrix,
    head: Matrix,
    output_norm: []const f32,
    layers: []LayerWeights,
    src_for_layer: []?usize,
    layer_src_slot: []?usize,
    state: State,
    scratch: Scratch,
    logits: []f32,
    sample_scratch: []f32,

    pub fn load(e: *Engine, parent: A, path: Bytes, io: Io, threads: usize, kind: backend.Kind, kv_type: backend.KvType, context_size: ?u32) !void {
        _ = kv_type;
        e.host_o = null;
        e.arena = .init(parent);
        errdefer e.arena.deinit();
        const a = e.arena.allocator();
        e.io = io;

        var first = try mapFile(io, path);
        errdefer first.destroy(io);
        e.g = try gguf.parse(a, first.memory);
        const g = &e.g;
        const arch = g.getString("general.architecture") orelse return error.MissingArchitecture;
        if (!std.mem.eql(u8, arch, "deepseek41")) return error.UnsupportedArchitecture;

        const count = g.getUint("split.count") orelse 1;
        if (count == 0 or count > 99999 or (g.getUint("split.no") orelse 0) != 0) return error.ExpectedFirstShard;
        e.maps = try a.alloc(Io.File.MemoryMap, count);
        const files = try a.alloc(gguf.File, count);
        files[0] = g.*;
        e.maps[0] = first;
        var opened: usize = 1;
        errdefer for (e.maps[1..opened]) |*m| m.destroy(io);
        if (count > 1) {
            const suffix = try std.fmt.allocPrint(a, "-00001-of-{d:0>5}.gguf", .{count});
            if (!std.mem.endsWith(u8, path, suffix)) return error.InvalidShardName;
            var total = g.tensors.len;
            for (1..count) |i| {
                const other = try std.fmt.allocPrint(a, "{s}-{d:0>5}-of-{d:0>5}.gguf", .{ path[0 .. path.len - suffix.len], i + 1, count });
                e.maps[i] = try mapFile(io, other);
                opened += 1;
                files[i] = try gguf.parse(a, e.maps[i].memory);
                if (files[i].getUint("split.no") != i or files[i].getUint("split.count") != count) return error.InvalidShard;
                total += files[i].tensors.len;
            }
            if (g.getUint("split.tensors.count") != total) return error.InvalidShard;
        }

        e.cfg = try parseConfig(a, g, files);
        const cfg = &e.cfg;
        if (context_size) |s| {
            if (s == 0 or s > cfg.model_ctx) return error.ContextLengthExceeded;
            e.limit = s;
        } else {
            e.limit = @min(common.default_context_limit, cfg.model_ctx);
        }
        if (e.limit == 0) return error.InvalidConfig;
        e.eos = cfg.eos;

        const engram_cols_hd = if (cfg.engram) |ec| ec.cols * ec.head_dim else 0;
        const max_cols = @max(@max(@max(cfg.dim, cfg.qrank), @max(cfg.head_dim, cfg.out_low)), @max(@max(cfg.ff, @max(cfg.qdim / cfg.groups, cfg.ih * cfg.idim)), engram_cols_hd));
        const max_rows = @max(@max(@max(cfg.vocab, cfg.hc * cfg.dim), @max(cfg.qdim, cfg.out_low)), @max(cfg.ff, @max((cfg.hc + 1) * cfg.dim, cfg.ne)));
        var ctx = try backend.MatvecContext.init(a, io, kind, threads, max_cols, max_rows);
        errdefer ctx.deinit();
        e.o = ctx;
        if (kind == .cuda and backend.cuda_built) {
            const host_threads = if (threads == 0) @min(std.Thread.getCpuCount() catch 8, 32) else threads;
            e.host_o = try backend.initCpuMatvec(a, io, host_threads, max_cols);
        }
        errdefer if (e.host_o) |*h| h.deinit();

        const host_ctx: *backend.MatvecContext = if (e.host_o) |*h| h else &e.o;
        var l = Loader{ .a = a, .files = files };

        e.inv_window = try buildInvFreq(a, cfg.rd, 0, cfg.theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow);
        e.inv_comp = try buildInvFreq(a, cfg.rd, cfg.rope_orig, cfg.comp_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow);

        // 全局张量
        {
            l.base = "";
            const et = try l.src("token_embd.weight");
            e.embed = try Matrix.load(&e.o, et.g, et.t, cfg.dim, cfg.vocab, 1, false);
            if (!e.embed.canReadRow()) return error.UnsupportedEmbedding;
            if (try l.find("output.weight") != null) {
                e.head = try l.matrixAt(&e.o, "output.weight", cfg.dim, cfg.vocab, 1, true);
            } else {
                e.head = e.embed;
            }
            e.output_norm = try l.vec("output_norm.weight", cfg.dim);
        }

        // 层张量
        const layers = try a.alloc(LayerWeights, cfg.n_layers);
        e.layers = layers;
        e.src_for_layer = try a.alloc(?usize, cfg.n_layers);
        e.layer_src_slot = try a.alloc(?usize, cfg.n_layers);
        var n_sources: usize = 0;
        for (0..cfg.n_layers) |li| {
            e.layer_src_slot[li] = null;
            if (cfg.is_kv_src[li]) {
                e.layer_src_slot[li] = n_sources;
                n_sources += 1;
            }
        }
        var last_src: ?usize = null;
        for (0..cfg.n_layers) |li| {
            if (e.layer_src_slot[li]) |slot_idx| last_src = slot_idx;
            e.src_for_layer[li] = last_src;
        }

        for (layers, 0..) |*lw, li| {
            var buf: [48]u8 = undefined;
            l.base = try std.fmt.bufPrint(&buf, "blk.{d}.", .{li});
            const n_mix = (2 + cfg.hc) * cfg.hc;
            const hc_dim = cfg.hc * cfg.dim;

            lw.hc_attn_fn = try l.matrixAt(&e.o, "hc_attn_fn.weight", hc_dim, n_mix, 1, true);
            lw.hc_attn_scale = try l.vec("hc_attn_scale.weight", 3);
            lw.hc_attn_base = try l.vec("hc_attn_base.weight", n_mix);
            lw.hc_ffn_fn = try l.matrixAt(&e.o, "hc_ffn_fn.weight", hc_dim, n_mix, 1, true);
            lw.hc_ffn_scale = try l.vec("hc_ffn_scale.weight", 3);
            lw.hc_ffn_base = try l.vec("hc_ffn_base.weight", n_mix);
            lw.attn_norm = try l.vec("attn_norm.weight", cfg.dim);
            lw.attn_sinks = try l.vec("attn_sinks.weight", cfg.heads);
            lw.q_a = try l.matrixAt(&e.o, "attn_q_a.weight", cfg.dim, cfg.qrank, 1, true);
            lw.q_a_norm = try l.vec("attn_q_a_norm.weight", cfg.qrank);
            lw.q_b = try l.matrixAt(&e.o, "attn_q_b.weight", cfg.qrank, cfg.qdim, 1, true);
            lw.kv_a = try l.matrixAt(&e.o, "attn_kv.weight", cfg.dim, cfg.head_dim, 1, true);
            lw.kv_a_norm = try l.vec("attn_kv_a_norm.weight", cfg.head_dim);

            // 输出低秩投影：按 group 拆成 G 个子矩阵视图。
            const out_a_full = try l.matrixAt(&e.o, "attn_output_a.weight", cfg.qdim / cfg.groups, cfg.out_low, 1, true);
            if (out_a_full.bytes.len % out_a_full.rows != 0) return error.InvalidMatrixShape;
            const oa_row = out_a_full.bytes.len / out_a_full.rows;
            lw.out_a = try a.alloc(Matrix, cfg.groups);
            for (0..cfg.groups) |gi| {
                const off = gi * cfg.orank * oa_row;
                var v = Matrix{
                    .bytes = out_a_full.bytes[off..][0 .. cfg.orank * oa_row],
                    .cols = cfg.qdim / cfg.groups,
                    .rows = cfg.orank,
                    .planes = 1,
                    .kind = out_a_full.kind,
                };
                if (out_a_full.device) |dev| v.device = dev + off;
                lw.out_a[gi] = v;
            }
            lw.out_b = try l.matrixAt(&e.o, "attn_output_b.weight", cfg.out_low, cfg.dim, 1, true);

            lw.comp_kv = null;
            lw.comp_gate = null;
            lw.comp_norm = null;
            lw.idx_wk = null;
            lw.idx_k_norm = null;
            lw.idx_wq_b = null;
            lw.idx_proj = null;
            if (cfg.is_kv_src[li]) {
                lw.comp_kv = try l.matrixAt(&e.o, "attn_compressor_kv.weight", cfg.dim, cfg.head_dim, 1, true);
                lw.comp_norm = try l.vec("attn_compressor_norm.weight", cfg.head_dim);
                if (cfg.ratios[li] > 1)
                    lw.comp_gate = try l.matrixAt(&e.o, "attn_compressor_gate.weight", cfg.dim, cfg.head_dim, 1, true);
                lw.idx_wk = try l.matrixAt(&e.o, "indexer.attn_k.weight", cfg.head_dim, cfg.idim, 1, true);
                lw.idx_k_norm = try l.vec("indexer.k_norm.weight", cfg.idim);
            }
            if (cfg.is_index_src[li]) {
                lw.idx_wq_b = try l.matrixAt(&e.o, "indexer.attn_q_b.weight", cfg.qrank, cfg.ih * cfg.idim, 1, true);
                lw.idx_proj = try l.matrixAt(&e.o, "indexer.proj.weight", cfg.dim, cfg.ih, 1, true);
            }
            lw.ffn_norm = try l.vec("ffn_norm.weight", cfg.dim);
            lw.router = try l.matrixAt(&e.o, "ffn_gate_inp.weight", cfg.dim, cfg.ne, 1, true);
            lw.router_bias = if (try l.vecAny("exp_probs_b.bias", cfg.ne)) |v| v else blk: {
                const z = try a.alloc(f32, cfg.ne);
                @memset(z, 0);
                break :blk z;
            };
            lw.gate_exps = try l.matrixAt(host_ctx, "ffn_gate_exps.weight", cfg.dim, cfg.ff, cfg.ne, false);
            lw.up_exps = try l.matrixAt(host_ctx, "ffn_up_exps.weight", cfg.dim, cfg.ff, cfg.ne, false);
            lw.down_exps = try l.matrixAt(host_ctx, "ffn_down_exps.weight", cfg.ff, cfg.dim, cfg.ne, false);
            lw.gate_shexp = try l.matrixAt(&e.o, "ffn_gate_shexp.weight", cfg.dim, cfg.ff, 1, true);
            lw.up_shexp = try l.matrixAt(&e.o, "ffn_up_shexp.weight", cfg.dim, cfg.ff, 1, true);
            lw.down_shexp = try l.matrixAt(&e.o, "ffn_down_shexp.weight", cfg.ff, cfg.dim, 1, true);

            lw.engram = null;
            if (cfg.is_engram[li]) {
                const ec = cfg.engram.?;
                var ei: usize = 0;
                while (ec.layers[ei] != li) : (ei += 1) {}
                const rows: usize = @intCast(ec.rows[ei]);
                const hd = ec.head_dim;
                const cols = ec.cols;
                const kv_src = try l.src(if (try l.find("engram_kv.weight") != null) "engram_kv.weight" else "engram_wkv.weight");
                const kv = try Matrix.load(&e.o, kv_src.g, kv_src.t, cols * hd, (cfg.hc + 1) * cfg.dim, 1, true);
                var w: []const f32 = undefined;
                if (try l.vecAny("engram_gate.weight", cfg.hc * cfg.dim)) |v| {
                    w = v;
                } else if (try l.vecAny("engram_q.weight", cfg.hc * cfg.dim)) |q| {
                    const k = (try l.vecAny("engram_k.weight", cfg.hc * cfg.dim)) orelse return error.MissingTensor;
                    const prod = try a.alloc(f32, q.len);
                    for (prod, q, k) |*p, qv, kv_| p.* = qv * kv_;
                    w = prod;
                } else if (try l.vecAny("engram_q_norm.weight", cfg.hc * cfg.dim)) |q| {
                    const k = (try l.vecAny("engram_k_norm.weight", cfg.hc * cfg.dim)) orelse return error.MissingTensor;
                    const prod = try a.alloc(f32, q.len);
                    for (prod, q, k) |*p, qv, kv_| p.* = qv * kv_;
                    w = prod;
                } else return error.MissingTensor;

                // 表可能按层分开，也可能由 llama.cpp 合成一个 per_layer_token_embd。
                var table: []const u8 = undefined;
                var row_bytes: usize = 0;
                var layout: u8 = 0;
                var tkind: gguf.TensorType = .f32;
                if (try l.find("engram_embd.weight") != null) {
                    const ts = try l.src("engram_embd.weight");
                    const data = try ts.g.tensorData(ts.t);
                    tkind = ts.t.ttype;
                    if (tkind == .f8_e4m3 and ts.t.nElems() == rows * hd and ts.t.nbytes == rows * (hd / 32 * 33)) {
                        layout = 0;
                        row_bytes = hd / 32 * 33;
                    } else if (tkind == .i8 and ts.t.nElems() == rows * (hd + hd / 32)) {
                        layout = 1;
                        row_bytes = hd + hd / 32;
                    } else if (ts.t.nElems() == rows * hd and ts.t.nbytes % rows == 0) {
                        layout = 2;
                        row_bytes = @intCast(ts.t.nbytes / rows);
                        if (row_bytes == 0) return error.InvalidMatrixShape;
                    } else return error.InvalidMatrixShape;
                    if (data.len < rows * row_bytes) return error.InvalidMatrixShape;
                    table = data[0 .. rows * row_bytes];
                } else {
                    var gl = l;
                    gl.base = "";
                    const ts = try gl.src("per_layer_token_embd.weight");
                    const data = try ts.g.tensorData(ts.t);
                    tkind = ts.t.ttype;
                    var total_rows: usize = 0;
                    for (ec.rows) |r| total_rows += @intCast(r);
                    if (tkind == .f8_e4m3 and ts.t.nElems() == total_rows * hd and ts.t.nbytes == total_rows * (hd / 32 * 33)) {
                        layout = 0;
                        row_bytes = hd / 32 * 33;
                    } else if (tkind == .i8 and ts.t.nElems() == total_rows * (hd + hd / 32)) {
                        layout = 1;
                        row_bytes = hd + hd / 32;
                    } else if (ts.t.nElems() == total_rows * hd and ts.t.nbytes % total_rows == 0) {
                        layout = 2;
                        row_bytes = @intCast(ts.t.nbytes / total_rows);
                        if (row_bytes == 0) return error.InvalidMatrixShape;
                    } else return error.InvalidMatrixShape;
                    if (data.len < total_rows * row_bytes) return error.InvalidMatrixShape;
                    var start: usize = 0;
                    for (0..ei) |k2| start += @intCast(ec.rows[k2]);
                    table = data[start * row_bytes ..][0 .. rows * row_bytes];
                }
                lw.engram = .{ .table = table, .row_bytes = row_bytes, .rows = rows, .layout = layout, .kind = tkind, .kv = kv, .w = w };
            }
        }

        // 运行状态
        const state = try a.alloc(LayerState, cfg.n_layers);
        for (state) |*ls| {
            ls.raw_kv = try a.alloc(f32, cfg.swa * cfg.head_dim);
        }
        const sources = try a.alloc(SourceState, n_sources);
        var si: usize = 0;
        for (0..cfg.n_layers) |li| {
            if (!cfg.is_kv_src[li]) continue;
            const r = @as(usize, cfg.ratios[li]);
            const cap = e.limit / r + 2;
            const pend = if (r > 1) r else 0;
            sources[si] = .{
                .layer = li,
                .ratio = r,
                .ckv = try a.alloc(f32, cap * cfg.head_dim),
                .ckv_len = 0,
                .ik = try a.alloc(f32, cap * cfg.idim),
                .ik_len = 0,
                .pend_k = try a.alloc(f32, pend * cfg.head_dim),
                .pend_g = try a.alloc(f32, pend * cfg.head_dim),
                .pend_n = 0,
            };
            si += 1;
        }
        const max_groups = e.limit + 2;
        e.state = .{
            .pos = 0,
            .hist = try a.alloc(u32, e.limit + 1),
            .hist_len = 0,
            .layers = state,
            .sources = sources,
            .cur_topk = try a.alloc(c_int, cfg.top_k),
            .cur_topk_n = 0,
            .cand_mask = try a.alloc(u8, max_groups),
            .cand_len = 0,
            .cand_valid = false,
        };
        for (e.state.layers) |*ls| @memset(ls.raw_kv, 0);
        for (e.state.sources) |*ss| {
            @memset(ss.ckv, 0);
            @memset(ss.ik, 0);
        }

        // 逐 token 临时缓冲
        const n_mix = (2 + cfg.hc) * cfg.hc;
        const max_blocks = (max_groups + @max(cfg.cand_block_size, 1) - 1) / @max(cfg.cand_block_size, 1);
        const cand_k = if (cfg.cand_blocks > 0) @min(cfg.cand_blocks, max_blocks) else 0;
        const max_keys = cfg.swa + cfg.top_k + 1;
        const engram_max_cols_hd = if (cfg.engram) |ec| ec.cols * ec.head_dim else 0;
        e.scratch = .{
            .h = try a.alloc(f32, cfg.hc * cfg.dim),
            .h_next = try a.alloc(f32, cfg.hc * cfg.dim),
            .emb = try a.alloc(f32, cfg.dim),
            .hc_flat = try a.alloc(f32, cfg.hc * cfg.dim),
            .hc_mix = try a.alloc(f32, n_mix),
            .a_split = try a.alloc(f32, n_mix),
            .f_split = try a.alloc(f32, n_mix),
            .pre_mix = try a.alloc(f32, cfg.hc),
            .x_norm = try a.alloc(f32, cfg.dim),
            .qr = try a.alloc(f32, cfg.qrank),
            .q = try a.alloc(f32, cfg.qdim),
            .kv = try a.alloc(f32, cfg.head_dim),
            .latent = try a.alloc(f32, cfg.head_dim),
            .comp_k = try a.alloc(f32, cfg.head_dim),
            .comp_g = try a.alloc(f32, cfg.head_dim),
            .agg = try a.alloc(f32, cfg.head_dim),
            .attn_o = try a.alloc(f32, cfg.qdim),
            .attn_parts = try a.alloc(f32, cfg.out_low),
            .attn_out = try a.alloc(f32, cfg.dim),
            .keys_ptr = try a.alloc([*]const f32, max_keys),
            .key_scores = try a.alloc(f32, max_keys),
            .idx_q = try a.alloc(f32, cfg.ih * cfg.idim),
            .idx_k_row = try a.alloc(f32, cfg.idim),
            .idx_w = try a.alloc(f32, cfg.ih),
            .idx_scores = try a.alloc(f32, max_groups),
            .cand_pool = try a.alloc(f32, @max(max_blocks, 1)),
            .cand_blocks = try a.alloc(c_int, @max(cand_k, 1)),
            .idx_tmp = try a.alloc(c_int, @max(cfg.top_k, 1)),
            .moe_logits = try a.alloc(f32, cfg.ne),
            .moe_scores = try a.alloc(f32, cfg.ne),
            .moe_keys = try a.alloc(f32, cfg.ne),
            .moe_ids = try a.alloc(c_int, cfg.top),
            .moe_w = try a.alloc(f32, cfg.top),
            .moe_gate = try a.alloc(f32, cfg.ff),
            .moe_up = try a.alloc(f32, cfg.ff),
            .moe_out = try a.alloc(f32, cfg.dim),
            .moe_shared = try a.alloc(f32, cfg.dim),
            .exp_gate = try a.alloc(f32, cfg.top * cfg.ff),
            .exp_up = try a.alloc(f32, cfg.top * cfg.ff),
            .exp_down = try a.alloc(f32, cfg.top * cfg.dim),
            .exp_planes = try a.alloc(usize, cfg.top),
            .exp_xs = try a.alloc([]const f32, cfg.top),
            .engram_row = try a.alloc(f32, @max(engram_max_cols_hd, 1)),
            .engram_kv = try a.alloc(f32, (cfg.hc + 1) * cfg.dim),
            .hash_rows = try a.alloc(u64, if (cfg.engram) |ec| ec.cols else 1),
        };
        e.logits = try a.alloc(f32, cfg.vocab);
        e.sample_scratch = try a.alloc(f32, cfg.vocab);
        @memset(e.logits, 0);
        @memset(e.sample_scratch, 0);
    }

    pub fn deinit(e: *Engine) void {
        if (e.host_o) |*h| h.deinit();
        e.o.deinit();
        for (e.maps) |*m| m.destroy(e.io);
        e.arena.deinit();
    }

    fn hostCtx(e: *Engine) *backend.MatvecContext {
        if (e.host_o) |*h| return h;
        return &e.o;
    }

    pub fn reset(e: *Engine) void {
        e.state.pos = 0;
        e.state.hist_len = 0;
        e.state.cur_topk_n = 0;
        e.state.cand_valid = false;
        e.state.cand_len = 0;
        for (e.state.sources) |*ss| {
            ss.ckv_len = 0;
            ss.ik_len = 0;
            ss.pend_n = 0;
        }
    }

    fn rms(dst: []f32, src: []const f32, w: ?[]const f32, eps: f32) void {
        ops.wk_host_rms_norm(dst.ptr, src.ptr, if (w) |v| v.ptr else null, ci(dst.len), eps);
    }

    fn apply(e: *Engine, m: Matrix, dst: []f32, x: []const f32, plane: usize) !void {
        try m.apply(&e.o, dst, x, plane);
    }

    fn applyHost(e: *Engine, m: Matrix, dst: []f32, x: []const f32, plane: usize) !void {
        try m.apply(e.hostCtx(), dst, x, plane);
    }

    fn rope(e: *Engine, x: []f32, vecs: usize, vec_len: usize, rot_off: usize, pos: usize, inv: []const f32, inverse: bool) void {
        ops.wk_host_rope_pairs(x.ptr, ci(vecs), ci(vec_len), ci(rot_off), ci(e.cfg.rd), ci(pos), inv.ptr, @intFromBool(inverse));
    }

    fn hcMixes(e: *Engine, h: []const f32, fn_mat: Matrix, scale: []const f32, base: []const f32, split_out: []f32) !void {
        const cfg = &e.cfg;
        const hc_dim = cfg.hc * cfg.dim;
        rms(e.scratch.hc_flat, h, null, cfg.rms_eps);
        try e.apply(fn_mat, e.scratch.hc_mix[0 .. (2 + cfg.hc) * cfg.hc], e.scratch.hc_flat, 0);
        ops.wk_host_sinkhorn_split(split_out.ptr, e.scratch.hc_mix.ptr, scale.ptr, base.ptr, ci(cfg.hc), ci(cfg.hc_iters), cfg.hc_eps);
        _ = hc_dim;
    }

    fn engramDecodeRow(e: *Engine, eg: *const EngramLayer, row: u64, out: []f32) void {
        const cfg = &e.cfg;
        if (eg.layout == 0 or eg.layout == 1) {
            const ptr = eg.table[@as(usize, @intCast(row)) * eg.row_bytes ..].ptr;
            ops.wk_host_engram_dequant_row(out.ptr, ptr, ci(cfg.engram.?.head_dim), ci(eg.layout), 1);
        } else if (eg.layout == 2) {
            const hd = cfg.engram.?.head_dim;
            const data = eg.table[@as(usize, @intCast(row)) * eg.row_bytes ..][0..eg.row_bytes];
            if (eg.kind == .f32) {
                @memcpy(out, @as([*]const f32, @ptrCast(@alignCast(data.ptr)))[0..hd]);
            } else if (eg.kind == .f8_e4m3) {
                ops.wk_host_decode_e4m3fn(out.ptr, data.ptr, ci(hd), 1.0);
            } else if (eg.kind == .f16 or eg.kind == .bf16) {
                const src: [*]const u16 = @ptrCast(@alignCast(data.ptr));
                for (0..hd) |i| out[i] = if (eg.kind == .f16) @floatCast(@as(f16, @bitCast(src[i]))) else @as(f32, @bitCast(@as(u32, src[i]) << 16));
            } else {
                const rbe = gguf.rowBlockElems(eg.kind);
                const bpr = hd / rbe;
                const qr = gguf.QuantRow{ .data = data, .ttype = eg.kind, .rows = 1, .blocks_per_row = bpr };
                cpu_ops.dequantRowInto(out, qr, 0);
            }
        }
    }

    fn applyEngram(e: *Engine, lw: *const LayerWeights, eg: *EngramLayer, li: usize, pos: usize) !void {
        const cfg = &e.cfg;
        const ec = cfg.engram.?;
        var ei: usize = 0;
        while (ec.layers[ei] != li) : (ei += 1) {}
        const cols = ec.cols;
        const ngram = ec.max_ngram;
        const heads = ec.heads;
        const mult = ec.multipliers[ei * ngram ..][0..ngram];
        const primes = ec.primes[ei * cols ..][0..cols];
        const offsets = ec.offsets[ei * cols ..][0..cols];

        var rolling: u64 = 0;
        var tok_vals: [16]u64 = undefined;
        if (ngram > tok_vals.len) return error.InvalidConfig;
        for (0..ngram) |s| {
            const t: u32 = if (pos < s) ec.pad else e.state.hist[pos - s];
            tok_vals[s] = @as(u64, t) *% mult[s];
        }
        rolling = tok_vals[0];
        for (1..ngram) |n| {
            rolling ^= tok_vals[n];
            for (0..heads) |h| {
                const c = (n - 1) * heads + h;
                const id = (rolling % primes[c]) + offsets[c];
                if (id >= eg.rows) return error.InvalidConfig;
                e.scratch.hash_rows[c] = id;
            }
        }
        const ehd = ec.head_dim;
        for (0..cols) |c| {
            const out = e.scratch.engram_row[c * ehd ..][0..ehd];
            e.engramDecodeRow(eg, e.scratch.hash_rows[c], out);
        }
        _ = lw;
        try e.apply(eg.kv, e.scratch.engram_kv[0 .. (cfg.hc + 1) * cfg.dim], e.scratch.engram_row[0 .. cols * ehd], 0);
        ops.wk_host_engram_gate(e.scratch.h.ptr, e.scratch.engram_kv.ptr, eg.w.ptr, ci(cfg.hc), ci(cfg.dim), cfg.rms_eps);
    }

    fn attention(e: *Engine, lw: *const LayerWeights, li: usize, x: []const f32, pos: usize) !void {
        const cfg = &e.cfg;
        const scr = &e.scratch;
        const ratio: usize = cfg.ratios[li];
        const inv = if (ratio == 0) e.inv_window else e.inv_comp;

        // q = rms(x @ wq_a, q_norm) @ wq_b，仅末 rd 维做旋转
        try e.apply(lw.q_a, scr.qr, x, 0);
        rms(scr.qr, scr.qr, lw.q_a_norm, cfg.rms_eps);
        try e.apply(lw.q_b, scr.q[0..cfg.qdim], scr.qr, 0);
        e.rope(scr.q[0..cfg.qdim], cfg.heads, cfg.head_dim, cfg.head_dim - cfg.rd, pos, inv, false);

        // kv 潜向量 [+ rope] [+ fp8 激活取整]
        try e.apply(lw.kv_a, scr.kv[0..cfg.head_dim], x, 0);
        rms(scr.kv[0..cfg.head_dim], scr.kv[0..cfg.head_dim], lw.kv_a_norm, cfg.rms_eps);
        e.rope(scr.kv[0..cfg.head_dim], 1, cfg.head_dim, cfg.head_dim - cfg.rd, pos, inv, false);
        ops.wk_host_act_round(scr.kv.ptr, ci(cfg.head_dim), 32, 0);
        const ring = e.state.layers[li].raw_kv;
        const slot = (pos % cfg.swa) * cfg.head_dim;
        @memcpy(ring[slot..][0..cfg.head_dim], scr.kv[0..cfg.head_dim]);

        var ss: ?*SourceState = null;
        if (ratio != 0) ss = &e.state.sources[e.src_for_layer[li].?];

        // 压缩层 + 索引器（kv 源层产出新压缩行与索引键，index 源层对所有历史索引键打分）
        if (ratio != 0) {
            const s = ss.?;
            var new_row = false;
            if (cfg.is_kv_src[li]) {
                if (ratio == 1) {
                    try e.apply(lw.comp_kv.?, scr.latent[0..cfg.head_dim], x, 0);
                    rms(scr.latent[0..cfg.head_dim], scr.latent[0..cfg.head_dim], lw.comp_norm.?, cfg.rms_eps);
                    new_row = true;
                } else {
                    try e.apply(lw.comp_kv.?, scr.comp_k[0..cfg.head_dim], x, 0);
                    try e.apply(lw.comp_gate.?, scr.comp_g[0..cfg.head_dim], x, 0);
                    const off = s.pend_n * cfg.head_dim;
                    @memcpy(s.pend_k[off..][0..cfg.head_dim], scr.comp_k[0..cfg.head_dim]);
                    @memcpy(s.pend_g[off..][0..cfg.head_dim], scr.comp_g[0..cfg.head_dim]);
                    s.pend_n += 1;
                    if (s.pend_n == ratio) {
                        for (0..cfg.head_dim) |d| {
                            var mx: f32 = -std.math.floatMax(f32);
                            for (0..ratio) |j| mx = @max(mx, s.pend_g[j * cfg.head_dim + d]);
                            var sum: f32 = 0;
                            var acc: f32 = 0;
                            for (0..ratio) |j| {
                                const w = @exp(s.pend_g[j * cfg.head_dim + d] - mx);
                                sum += w;
                                acc += w * s.pend_k[j * cfg.head_dim + d];
                            }
                            scr.agg[d] = acc / sum;
                        }
                        rms(scr.latent[0..cfg.head_dim], scr.agg[0..cfg.head_dim], lw.comp_norm.?, cfg.rms_eps);
                        s.pend_n = 0;
                        new_row = true;
                    }
                }
                if (new_row) {
                    const g = s.ckv_len;
                    const cpos = g * ratio;
                    // 索引键使用旋转前的潜向量
                    try e.apply(lw.idx_wk.?, scr.idx_k_row[0..cfg.idim], scr.latent[0..cfg.head_dim], 0);
                    rms(scr.idx_k_row[0..cfg.idim], scr.idx_k_row[0..cfg.idim], lw.idx_k_norm.?, cfg.rms_eps);
                    e.rope(scr.idx_k_row[0..cfg.idim], 1, cfg.idim, cfg.idim - cfg.rd, cpos, e.inv_comp, false);
                    ops.wk_host_act_round(scr.idx_k_row.ptr, ci(cfg.idim), 32, 2);
                    @memcpy(s.ik[s.ik_len * cfg.idim ..][0..cfg.idim], scr.idx_k_row[0..cfg.idim]);
                    s.ik_len += 1;

                    // 压缩键：rope 后 fp4（块 16，E4M3 缩放）
                    e.rope(scr.latent[0..cfg.head_dim], 1, cfg.head_dim, cfg.head_dim - cfg.rd, cpos, e.inv_comp, false);
                    ops.wk_host_act_round(scr.latent.ptr, ci(cfg.head_dim), 16, 1);
                    @memcpy(s.ckv[s.ckv_len * cfg.head_dim ..][0..cfg.head_dim], scr.latent[0..cfg.head_dim]);
                    s.ckv_len += 1;
                }
            }
            if (cfg.is_index_src[li]) {
                const clen = s.ik_len;
                if (clen == 0) {
                    e.state.cur_topk_n = 0;
                } else {
                    try e.apply(lw.idx_wq_b.?, scr.idx_q[0 .. cfg.ih * cfg.idim], scr.qr, 0);
                    e.rope(scr.idx_q[0 .. cfg.ih * cfg.idim], cfg.ih, cfg.idim, cfg.idim - cfg.rd, pos, e.inv_comp, false);
                    ops.wk_host_act_round(scr.idx_q.ptr, ci(cfg.ih * cfg.idim), 32, 2);
                    try e.apply(lw.idx_proj.?, scr.idx_w[0..cfg.ih], x, 0);
                    const wscale = (1.0 / @sqrt(@as(f32, @floatFromInt(cfg.idim)))) * (1.0 / @sqrt(@as(f32, @floatFromInt(cfg.ih))));
                    for (scr.idx_w[0..cfg.ih]) |*vw| vw.* *= wscale;
                    ops.wk_host_indexer_scores(scr.idx_scores.ptr, scr.idx_q.ptr, s.ik.ptr, ci(clen), ci(cfg.ih), ci(cfg.idim), scr.idx_w.ptr);
                    var mask_opt: ?[*]const u8 = null;
                    if (cfg.cand_src) |cs| {
                        if (li == cs) {
                            const blk = cfg.cand_block_size;
                            const nb = (clen + blk - 1) / blk;
                            for (0..nb) |b| {
                                var mx: f32 = -std.math.floatMax(f32);
                                const start = b * blk;
                                const end = @min(start + blk, clen);
                                for (start..end) |k| mx = @max(mx, scr.idx_scores[k]);
                                scr.cand_pool[b] = mx;
                            }
                            if (nb > 0) scr.cand_pool[nb - 1] = std.math.floatMax(f32);
                            const kb = @min(cfg.cand_blocks, nb);
                            var cnt: c_int = 0;
                            ops.wk_host_topk_indices(scr.cand_pool.ptr, null, ci(nb), ci(kb), scr.cand_blocks.ptr, &cnt);
                            @memset(e.state.cand_mask[0..clen], 0);
                            for (scr.cand_blocks[0..cu(cnt)]) |bi| {
                                const b: usize = @intCast(bi);
                                const start = b * blk;
                                const end = @min(start + blk, clen);
                                @memset(e.state.cand_mask[start..end], 1);
                            }
                            e.state.cand_len = clen;
                            e.state.cand_valid = true;
                        } else if (cs < li) {
                            if (!e.state.cand_valid or e.state.cand_len != clen) return error.InvalidIndexerState;
                            mask_opt = e.state.cand_mask.ptr;
                        }
                    }
                    const k = @min(cfg.top_k, clen);
                    var cnt: c_int = 0;
                    ops.wk_host_topk_indices(scr.idx_scores.ptr, mask_opt, ci(clen), ci(k), e.state.cur_topk.ptr, &cnt);
                    e.state.cur_topk_n = cu(cnt);
                }
            }
        }

        // 稀疏注意力：滑窗原始 KV（旧到新）+ 索引器选中的压缩键（升序）
        var nk: usize = 0;
        const raw_start = if (pos + 1 > cfg.swa) pos + 1 - cfg.swa else 0;
        var t = raw_start;
        while (t <= pos) : (t += 1) {
            const off = (t % cfg.swa) * cfg.head_dim;
            scr.keys_ptr[nk] = ring[off..].ptr;
            nk += 1;
        }
        if (ratio != 0) {
            const s = ss.?;
            for (e.state.cur_topk[0..e.state.cur_topk_n]) |ki| {
                if (ki < 0 or @as(usize, @intCast(ki)) >= s.ckv_len) return error.InvalidIndexerState;
                const off = @as(usize, @intCast(ki)) * cfg.head_dim;
                scr.keys_ptr[nk] = s.ckv[off..].ptr;
                nk += 1;
            }
        }
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        ops.wk_host_sparse_attn_sink(scr.attn_o.ptr, scr.q.ptr, scr.keys_ptr.ptr, ci(nk), lw.attn_sinks.ptr, ci(cfg.heads), ci(cfg.head_dim), scale, scr.key_scores.ptr);

        // 输出逆 rope、分块 fp8 取整、分组低秩投影
        e.rope(scr.attn_o[0..cfg.qdim], cfg.heads, cfg.head_dim, cfg.head_dim - cfg.rd, pos, inv, true);
        const group_w = cfg.qdim / cfg.groups;
        for (0..cfg.groups) |g| {
            ops.wk_host_act_round(scr.attn_o[g * group_w ..].ptr, ci(group_w), 32, 0);
            try e.apply(lw.out_a[g], scr.attn_parts[g * cfg.orank ..][0..cfg.orank], scr.attn_o[g * group_w ..][0..group_w], 0);
        }
        try e.apply(lw.out_b, scr.attn_out[0..cfg.dim], scr.attn_parts[0..cfg.out_low], 0);
    }

    fn moe(e: *Engine, lw: *const LayerWeights, li: usize, x: []const f32, out: []f32) !void {
        const cfg = &e.cfg;
        const scr = &e.scratch;
        const host = e.hostCtx();

        try e.apply(lw.router, scr.moe_logits[0..cfg.ne], x, 0);
        for (0..cfg.ne) |i| {
            const v = scr.moe_logits[i];
            const sp = if (v > 20.0) v else std.math.log1p(@exp(v));
            scr.moe_scores[i] = @sqrt(@max(sp, 0));
            scr.moe_keys[i] = scr.moe_scores[i] + lw.router_bias[i];
        }
        @memset(out[0..cfg.dim], 0);
        var sum_w: f32 = 0;
        for (0..cfg.top) |j| {
            var best: usize = 0;
            var best_v: f32 = -std.math.floatMax(f32);
            for (0..cfg.ne) |i| {
                if (scr.moe_keys[i] > best_v) {
                    best_v = scr.moe_keys[i];
                    best = i;
                }
            }
            scr.moe_ids[j] = @intCast(best);
            scr.moe_w[j] = scr.moe_scores[best];
            sum_w += scr.moe_w[j];
            scr.moe_keys[best] = -std.math.floatMax(f32);
            scr.exp_planes[j] = best;
        }
        for (0..cfg.top) |j| {
            if (cfg.norm_topk) {
                scr.moe_w[j] = scr.moe_w[j] / (sum_w + 1e-20) * cfg.expert_scale;
            } else {
                scr.moe_w[j] *= cfg.expert_scale;
            }
        }

        // 路由专家：批量算 gate/up，再逐个加权后算 down
        host.matvecExperts2(lw.gate_exps, lw.up_exps, scr.exp_planes[0..cfg.top], x, scr.exp_gate[0 .. cfg.top * cfg.ff], scr.exp_up[0 .. cfg.top * cfg.ff]);
        const lim_exp = cfg.swiglu_exp[li];
        for (0..cfg.top) |j| {
            const g = scr.exp_gate[j * cfg.ff ..][0..cfg.ff];
            const u = scr.exp_up[j * cfg.ff ..][0..cfg.ff];
            ops.wk_host_swiglu_clamped(g.ptr, u.ptr, ci(cfg.ff), lim_exp, lim_exp);
            const w = scr.moe_w[j];
            for (g) |*v| v.* *= w;
            scr.exp_xs[j] = g;
        }
        host.matvecExperts(lw.down_exps, scr.exp_planes[0..cfg.top], scr.exp_xs[0..cfg.top], scr.exp_down[0 .. cfg.top * cfg.dim]);
        for (0..cfg.top) |j| {
            const y = scr.exp_down[j * cfg.dim ..][0..cfg.dim];
            for (out[0..cfg.dim], y) |*o, v| o.* += v;
        }

        // 共享专家
        try e.apply(lw.gate_shexp, scr.moe_gate[0..cfg.ff], x, 0);
        try e.apply(lw.up_shexp, scr.moe_up[0..cfg.ff], x, 0);
        const lim_sh = cfg.swiglu_shexp[li];
        ops.wk_host_swiglu_clamped(scr.moe_gate.ptr, scr.moe_up.ptr, ci(cfg.ff), lim_sh, lim_sh);
        try e.apply(lw.down_shexp, scr.moe_shared[0..cfg.dim], scr.moe_gate[0..cfg.ff], 0);
        for (out[0..cfg.dim], scr.moe_shared[0..cfg.dim]) |*o, v| o.* += v;
    }

    fn forwardToken(e: *Engine, token: u32, pos: usize) ![]const f32 {
        const cfg = &e.cfg;
        const scr = &e.scratch;
        if (pos >= e.limit) return error.ContextLengthExceeded;
        if (token >= cfg.vocab) return error.InvalidToken;
        if (e.state.pos != pos) return error.InvalidStepPosition;

        const cid: u32 = if (cfg.engram) |ec| ec.token_map[token] else 0;
        e.state.hist[pos] = cid;
        e.state.hist_len = pos + 1;
        e.state.cur_topk_n = 0;
        e.state.cand_valid = false;
        e.state.cand_len = 0;

        e.embed.row(scr.emb, token);
        for (0..cfg.hc) |s| @memcpy(scr.h[s * cfg.dim ..][0..cfg.dim], scr.emb[0..cfg.dim]);
        @memset(scr.pre_mix, 0);
        scr.pre_mix[0] = 1.0;

        const n_mix = (2 + cfg.hc) * cfg.hc;
        for (e.layers, 0..) |*lw, li| {
            if (lw.engram) |*eg| try e.applyEngram(lw, eg, li, pos);

            // 注意力
            try e.hcMixes(scr.h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, scr.a_split[0..n_mix]);
            const a_pre = scr.a_split[0..cfg.hc];
            const a_post = scr.a_split[cfg.hc .. 2 * cfg.hc];
            const a_comb = scr.a_split[2 * cfg.hc .. n_mix];
            ops.wk_host_hc_pre(scr.x_norm.ptr, scr.h.ptr, scr.pre_mix.ptr, ci(cfg.dim), ci(cfg.hc));
            rms(scr.x_norm, scr.x_norm, lw.attn_norm, cfg.rms_eps);
            try e.attention(lw, li, scr.x_norm, pos);
            ops.wk_host_hc_post(scr.h_next.ptr, scr.attn_out.ptr, scr.h.ptr, a_post.ptr, a_comb.ptr, ci(cfg.dim), ci(cfg.hc));
            @memcpy(scr.h, scr.h_next);

            // FFN
            try e.hcMixes(scr.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, scr.f_split[0..n_mix]);
            const f_pre = scr.f_split[0..cfg.hc];
            const f_post = scr.f_split[cfg.hc .. 2 * cfg.hc];
            const f_comb = scr.f_split[2 * cfg.hc .. n_mix];
            ops.wk_host_hc_pre(scr.x_norm.ptr, scr.h.ptr, a_pre.ptr, ci(cfg.dim), ci(cfg.hc));
            rms(scr.x_norm, scr.x_norm, lw.ffn_norm, cfg.rms_eps);
            try e.moe(lw, li, scr.x_norm, scr.moe_out);
            ops.wk_host_hc_post(scr.h_next.ptr, scr.moe_out.ptr, scr.h.ptr, f_post.ptr, f_comb.ptr, ci(cfg.dim), ci(cfg.hc));
            @memcpy(scr.h, scr.h_next);
            @memcpy(scr.pre_mix, f_pre);
        }

        ops.wk_host_hc_pre(scr.x_norm.ptr, scr.h.ptr, scr.pre_mix.ptr, ci(cfg.dim), ci(cfg.hc));
        rms(scr.x_norm, scr.x_norm, e.output_norm, cfg.rms_eps);
        try e.head.apply(&e.o, e.logits, scr.x_norm, 0);
        e.state.pos = pos + 1;
        return e.logits;
    }

    pub fn generate(e: *Engine, a: A, prompt: []const u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque) !common.GenResult {
        return e.generateRows(a, prompt, &.{}, 0, n, progress, ctx, null);
    }

    pub fn generateRows(e: *Engine, a: A, prompt: []const u32, rows: []const common.InputRow, next: u32, n: usize, progress: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !common.GenResult {
        _ = next;
        if (rows.len != 0) return error.UnsupportedImageInput;
        if (prompt.len == 0 or prompt.len >= e.limit) return error.ContextLengthExceeded;
        const count = @min(n, e.limit - prompt.len);
        e.reset();
        var out_list: std.ArrayList(u32) = .empty;
        errdefer out_list.deinit(a);
        const t0 = Io.Clock.Timestamp.now(e.io, .awake);
        var last_logits: []const f32 = &.{};
        for (prompt, 0..) |tok, i| last_logits = try e.forwardToken(tok, i);
        const t_pref = Io.Clock.Timestamp.now(e.io, .awake);
        const prefill_ms = @as(f64, @floatFromInt(t0.durationTo(t_pref).raw.nanoseconds)) / 1e6;

        var produced: usize = 0;
        var hit_eos = false;
        var hit_ctx = false;
        var pos: usize = prompt.len;
        var next_tok = e.sampler.sample(last_logits, e.sample_scratch);
        var gen_ns: i96 = 0;
        while (produced < count and (halt == null or !halt.?.*)) {
            if (pos >= e.limit) {
                hit_ctx = true;
                break;
            }
            if (next_tok == e.eos) {
                hit_eos = true;
                break;
            }
            try out_list.append(a, next_tok);
            if (progress) |f| f(ctx, next_tok);
            const tg = Io.Clock.Timestamp.now(e.io, .awake);
            last_logits = try e.forwardToken(next_tok, pos);
            next_tok = e.sampler.sample(last_logits, e.sample_scratch);
            gen_ns += tg.durationTo(Io.Clock.Timestamp.now(e.io, .awake)).raw.nanoseconds;
            pos += 1;
            produced += 1;
        }
        const decode_ms = @as(f64, @floatFromInt(gen_ns)) / 1e6;
        return .{
            .tokens = try out_list.toOwnedSlice(a),
            .prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .ms_per_token = if (produced > 0) decode_ms / @as(f64, @floatFromInt(produced)) else 0,
            .hit_eos = hit_eos,
            .hit_context_limit = hit_ctx or (count < n and produced == count),
        };
    }
};

test "DeepSeek V4.1 tiny 夹具逐 token 前向与参考 logits 对齐" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const path = "testdata/deepseek41/ht-ds41-tiny.gguf";
    const gold = try Io.Dir.cwd().readFileAlloc(io, "testdata/deepseek41/logits.f32", a, .limited(1 << 20));
    defer a.free(gold);
    var e: Engine = undefined;
    try e.load(a, path, io, 1, .cpu, .f16, 32);
    defer e.deinit();
    e.reset();
    const ids = [_]u32{ 3, 5, 7, 2, 9, 4, 11, 6 };
    const vocab = e.cfg.vocab;
    try std.testing.expectEqual(@as(usize, ids.len) * vocab * 4, gold.len);
    var worst: f32 = 0;
    for (ids, 0..) |tok, pos| {
        const logits = try e.forwardToken(tok, pos);
        for (0..vocab) |v| {
            const expected = @as(*align(1) const f32, @ptrCast(gold[(pos * vocab + v) * 4 ..].ptr)).*;
            const diff = @abs(logits[v] - expected);
            if (diff > worst) worst = diff;
            if (diff > 0.01) {
                std.debug.print("pos={d} v={d} got={d} want={d} diff={d}\n", .{ pos, v, logits[v], expected, diff });
                return error.LogitMismatch;
            }
        }
    }
    std.debug.print("ds41 tiny worst diff = {d}\n", .{worst});
}
