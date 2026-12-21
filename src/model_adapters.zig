//! HF safetensors 目录到 GGUF 逻辑视图的适配层。
//!
//! 引擎只认 GGUF 风格的逻辑张量名与逻辑配置键（见 `TensorView`）；当模型源是
//! HF safetensors 目录时，由这里完成「逻辑名 → HF 张量名」的映射与转换：
//!   * 线性注意力 V 头重排（HF 分组 [k][vp] → GGUF 平铺 [vp][k]）
//!   * `A_log` → `-exp(A_log)`；RMSNorm 家族 +1（与 llama.cpp converter 一致）
//!   * 合并/拆分：`hc_*_down_inject`、`attn_qkv_gate`、`gate_up_proj`、`index_qk_proj`、
//!     `eh_proj`；PLE n-gram 表由 128 个 shard 按序拼接
//!   * 张量维度按 GGUF 顺序（ne0=列在前）暴露，引擎因此可以完全不知道存储格式。
//!
//! 本模块只依赖 `gguf`、`safetensors` 与标准库；不依赖 `model_source`（避免循环）。

const std = @import("std");
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const Allocator = std.mem.Allocator;

/// 引擎可见的张量视图。`dims` 为 GGUF 顺序：`[cols, rows(, planes)]`。
pub const TensorView = struct {
    data: []const u8,
    ttype: gguf.TensorType,
    dims: []const u64,

    pub fn nElems(self: TensorView) usize {
        var n: usize = 1;
        for (self.dims) |d| n *= @intCast(d);
        return n;
    }
};

/// 该 safetensors 目录是否由本模块的 qwen4exp 适配器解释。
pub fn isQwen4(architecture: []const u8, model_type: ?[]const u8) bool {
    if (std.mem.startsWith(u8, architecture, "Qwen4")) return true;
    if (model_type) |mt| return std.mem.startsWith(u8, mt, "qwen4");
    return false;
}

// ---------------------------------------------------------------------------
// 基础工具
// ---------------------------------------------------------------------------

fn sfType(dt: safetensors.DType) !gguf.TensorType {
    return switch (dt) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        .f8_e4m3 => .f8_e4m3,
        .i64 => .i64,
        else => error.UnsupportedTensorType,
    };
}

fn elemBytes(t: gguf.TensorType) usize {
    return switch (t) {
        .f32 => 4,
        .f16, .bf16 => 2,
        .f8_e4m3, .i8 => 1,
        else => gguf.blockBytes(t),
    };
}

fn vstr(v: std.json.Value) ?[]const u8 {
    return if (v == .string) v.string else null;
}
fn vuint(v: std.json.Value) ?u64 {
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else null;
}

fn textConfig(root: std.json.Value) std.json.Value {
    if (root == .object) {
        if (root.object.get("text_config")) |tc| if (tc == .object) return tc;
    }
    return root;
}

fn cfgUint(cfg: std.json.Value, key: []const u8) ?u64 {
    if (cfg != .object) return null;
    return vuint(cfg.object.get(key) orelse .null);
}
fn cfgFloat(cfg: std.json.Value, key: []const u8) ?f64 {
    if (cfg != .object) return null;
    const v = cfg.object.get(key) orelse return null;
    return switch (v) {
        .float => |x| x,
        .integer => |x| @floatFromInt(x),
        else => null,
    };
}
fn cfgBool(cfg: std.json.Value, key: []const u8) ?bool {
    if (cfg != .object) return null;
    const v = cfg.object.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}
fn cfgString(cfg: std.json.Value, key: []const u8) ?[]const u8 {
    if (cfg != .object) return null;
    return vstr(cfg.object.get(key) orelse .null);
}
fn cfgObject(cfg: std.json.Value, key: []const u8) ?std.json.Value {
    if (cfg != .object) return null;
    const v = cfg.object.get(key) orelse return null;
    return if (v == .object) v else null;
}
fn cfgArray(cfg: std.json.Value, key: []const u8) ?[]const std.json.Value {
    if (cfg != .object) return null;
    const v = cfg.object.get(key) orelse return null;
    return if (v == .array) v.array.items else null;
}

fn readI64(st: *const safetensors.FileSet, t: *const safetensors.Tensor) ![]u64 {
    if (t.dtype != .i64) return error.InvalidConfig;
    const n: usize = @intCast(t.nElems());
    const d = try st.tensorData(t);
    const out = try st.allocator.alloc(u64, n);
    for (0..n) |i| out[i] = @intCast(std.mem.readInt(i64, d[i * 8 ..][0..8], .little));
    return out;
}

const Q4Dims = struct {
    nk: usize,
    nv: usize,
    dim: usize,
    taps: usize,
    ih: usize,
    idim: usize,
    base_layers: usize,

    fn fromConfig(cfg: std.json.Value) !Q4Dims {
        return .{
            .nk = @intCast(cfgUint(cfg, "linear_num_key_heads") orelse return error.MissingConfig),
            .nv = @intCast(cfgUint(cfg, "linear_num_value_heads") orelse return error.MissingConfig),
            .dim = @intCast(cfgUint(cfg, "linear_value_head_dim") orelse return error.MissingConfig),
            .taps = @intCast(cfgUint(cfg, "linear_conv_kernel_dim") orelse return error.MissingConfig),
            .ih = @intCast(cfgUint(cfg, "indexer_n_heads") orelse return error.MissingConfig),
            .idim = @intCast(cfgUint(cfg, "indexer_head_dim") orelse return error.MissingConfig),
            .base_layers = @intCast(cfgUint(cfg, "num_hidden_layers") orelse return error.MissingConfig),
        };
    }
};

fn parseLayer(name: []const u8) ?struct { mtp: bool, layer: usize, rest: []const u8 } {
    if (!std.mem.startsWith(u8, name, "blk.")) return null;
    const r0 = name[4..];
    const dot = std.mem.indexOfScalar(u8, r0, '.') orelse return null;
    const layer = std.fmt.parseInt(usize, r0[0..dot], 10) catch return null;
    const rest0 = r0[dot + 1 ..];
    if (std.mem.startsWith(u8, rest0, "nextn.")) return .{ .mtp = true, .layer = layer, .rest = rest0["nextn.".len..] };
    return .{ .mtp = false, .layer = layer, .rest = rest0 };
}

/// 逻辑 GGUF 名（blk.N.rest / blk.N.nextn.rest / 顶层名）→ HF 张量名。
/// 合并/拆分类张量由 `qwen4Tensor` 直接处理，这里返回 null。
fn qwen4Name(a: Allocator, name: []const u8) !?[]u8 {
    if (std.mem.eql(u8, name, "token_embd.weight")) return try a.dupe(u8, "model.language_model.embed_tokens.weight");
    if (std.mem.eql(u8, name, "output.weight")) return try a.dupe(u8, "lm_head.weight");
    if (std.mem.eql(u8, name, "output_hc_norm.weight")) return try a.dupe(u8, "model.language_model.hyper_connection_mixer.hc_norm.weight");
    if (std.mem.eql(u8, name, "output_hc_down.weight")) return try a.dupe(u8, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    if (std.mem.eql(u8, name, "output_hc_up.weight")) return try a.dupe(u8, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    const pl = parseLayer(name) orelse return null;
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    if (pl.mtp) {
        if (std.mem.eql(u8, pl.rest, "eh_proj.weight")) return null; // 由 fc_embedding/fc_hidden 拼接
        if (std.mem.eql(u8, pl.rest, "hc_head_norm.weight")) {
            try w.writeAll("mtp.hyper_connection_mixer.hc_norm.weight");
        } else if (std.mem.eql(u8, pl.rest, "hc_head_down.weight")) {
            try w.writeAll("mtp.hyper_connection_mixer.input_mix_weight_down.weight");
        } else if (std.mem.eql(u8, pl.rest, "hc_head_up.weight")) {
            try w.writeAll("mtp.hyper_connection_mixer.input_mix_weight_up.weight");
        } else if (std.mem.eql(u8, pl.rest, "enorm.weight")) {
            try w.writeAll("mtp.pre_fc_norm_embedding.weight");
        } else if (std.mem.eql(u8, pl.rest, "hnorm.weight")) {
            try w.writeAll("mtp.pre_fc_norm_hidden.weight");
        } else {
            try w.print("mtp.layers.0.", .{});
            writeRest(w, pl.rest) catch return null;
        }
        return try a.dupe(u8, out.written());
    }
    try w.print("model.language_model.layers.{d}.", .{pl.layer});
    writeRest(w, pl.rest) catch return null;
    return try a.dupe(u8, out.written());
}

fn writeRest(w: anytype, rest: []const u8) !void {
    if (std.mem.eql(u8, rest, "hc_attn_norm.weight")) try w.writeAll("attn_hyper_connection.hc_norm.weight")
    else if (std.mem.eql(u8, rest, "hc_attn_up.weight")) try w.writeAll("attn_hyper_connection.input_mix_weight_up.weight")
    else if (std.mem.eql(u8, rest, "hc_ffn_norm.weight")) try w.writeAll("mlp_hyper_connection.hc_norm.weight")
    else if (std.mem.eql(u8, rest, "hc_ffn_up.weight")) try w.writeAll("mlp_hyper_connection.input_mix_weight_up.weight")
    else if (std.mem.eql(u8, rest, "ffn_gate_inp.weight")) try w.writeAll("mlp.gate.weight")
    else if (std.mem.eql(u8, rest, "ffn_gate_inp_shexp.weight")) try w.writeAll("mlp.shared_expert_gate.weight")
    else if (std.mem.eql(u8, rest, "ffn_gate_shexp.weight")) try w.writeAll("mlp.shared_expert.gate_proj.weight")
    else if (std.mem.eql(u8, rest, "ffn_up_shexp.weight")) try w.writeAll("mlp.shared_expert.up_proj.weight")
    else if (std.mem.eql(u8, rest, "ffn_down_shexp.weight")) try w.writeAll("mlp.shared_expert.down_proj.weight")
    else if (std.mem.eql(u8, rest, "ffn_down_exps.weight")) try w.writeAll("mlp.experts.down_proj")
    else if (std.mem.eql(u8, rest, "ssm_conv1d.weight")) try w.writeAll("linear_attn.conv1d.weight")
    else if (std.mem.eql(u8, rest, "ssm_dt.bias")) try w.writeAll("linear_attn.dt_bias")
    else if (std.mem.eql(u8, rest, "ssm_a")) try w.writeAll("linear_attn.A_log")
    else if (std.mem.eql(u8, rest, "ssm_norm.weight")) try w.writeAll("linear_attn.norm.weight")
    else if (std.mem.eql(u8, rest, "ssm_out.weight")) try w.writeAll("linear_attn.out_proj.weight")
    else if (std.mem.eql(u8, rest, "ssm_beta.weight")) try w.writeAll("linear_attn.in_proj_b.weight")
    else if (std.mem.eql(u8, rest, "ssm_alpha.weight")) try w.writeAll("linear_attn.in_proj_a.weight")
    else if (std.mem.eql(u8, rest, "attn_gate.weight")) try w.writeAll("linear_attn.in_proj_z.weight")
    else if (std.mem.eql(u8, rest, "attn_qkv.weight")) try w.writeAll("linear_attn.in_proj_qkv.weight")
    else if (std.mem.eql(u8, rest, "attn_q.weight")) try w.writeAll("self_attn.q_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_k.weight")) try w.writeAll("self_attn.k_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_v.weight")) try w.writeAll("self_attn.v_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_output.weight")) try w.writeAll("self_attn.o_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_q_norm.weight")) try w.writeAll("self_attn.q_norm.weight")
    else if (std.mem.eql(u8, rest, "attn_k_norm.weight")) try w.writeAll("self_attn.k_norm.weight")
    else if (std.mem.eql(u8, rest, "indexer.q_norm.weight")) try w.writeAll("self_attn.indexer.q_layernorm.weight")
    else if (std.mem.eql(u8, rest, "indexer.k_norm.weight")) try w.writeAll("self_attn.indexer.k_layernorm.weight")
    else if (std.mem.eql(u8, rest, "ple_key.weight")) try w.writeAll("ple.key_proj.weight")
    else if (std.mem.eql(u8, rest, "ple_value.weight")) try w.writeAll("ple.value_proj.weight")
    else if (std.mem.eql(u8, rest, "ple_norm_key.weight")) try w.writeAll("ple.norm_key.weight")
    else if (std.mem.eql(u8, rest, "ple_norm_query.weight")) try w.writeAll("ple.norm_query.weight")
    else if (std.mem.eql(u8, rest, "ple_norm_conv.weight")) try w.writeAll("ple.norm_conv.weight")
    else if (std.mem.eql(u8, rest, "ple_conv1d.weight")) try w.writeAll("ple.conv1d.weight")
    else return error.MissingTensor;
}

// ---------------------------------------------------------------------------
// 逻辑配置键 → HF text_config / I64 张量
// ---------------------------------------------------------------------------

fn mtpLayers(cfg: std.json.Value) u64 {
    return cfgUint(cfg, "mtp_num_hidden_layers") orelse
        (if (cfgObject(cfg, "mtp")) |m| cfgUint(m, "num_hidden_layers") orelse 0 else 0);
}

fn pleLayerIds(cfg: std.json.Value) ?[]const std.json.Value {
    return cfgArray(cfg, "ple_layer_ids");
}

/// GGUF 逻辑键（无架构前缀）→ HF 值。
pub fn qwen4ConfigUint(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) ?u64 {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "embedding_length")) return cfgUint(cfg, "hidden_size");
    if (std.mem.eql(u8, key, "block_count")) {
        const base = cfgUint(cfg, "num_hidden_layers") orelse return null;
        return base + mtpLayers(cfg);
    }
    if (std.mem.eql(u8, key, "context_length")) return cfgUint(cfg, "max_position_embeddings");
    if (std.mem.eql(u8, key, "attention.head_count")) return cfgUint(cfg, "num_attention_heads");
    if (std.mem.eql(u8, key, "attention.head_count_kv")) return cfgUint(cfg, "num_key_value_heads");
    if (std.mem.eql(u8, key, "attention.key_length")) return cfgUint(cfg, "head_dim");
    if (std.mem.eql(u8, key, "rope.dimension_count")) {
        const hd = cfgUint(cfg, "head_dim") orelse return null;
        const prf = (if (cfgObject(cfg, "rope_parameters")) |rp| cfgFloat(rp, "partial_rotary_factor") orelse cfgFloat(cfg, "partial_rotary_factor") else cfgFloat(cfg, "partial_rotary_factor")) orelse 0.25;
        return @intFromFloat(@as(f64, @floatFromInt(hd)) * prf);
    }
    if (std.mem.eql(u8, key, "expert_count")) return cfgUint(cfg, "num_experts");
    if (std.mem.eql(u8, key, "expert_used_count")) return cfgUint(cfg, "num_experts_per_tok");
    if (std.mem.eql(u8, key, "expert_feed_forward_length")) return cfgUint(cfg, "moe_intermediate_size");
    if (std.mem.eql(u8, key, "expert_shared_feed_forward_length")) return cfgUint(cfg, "shared_expert_intermediate_size");
    if (std.mem.eql(u8, key, "nextn_predict_layers")) return mtpLayers(cfg);
    if (std.mem.eql(u8, key, "ssm.conv_kernel")) return cfgUint(cfg, "linear_conv_kernel_dim");
    if (std.mem.eql(u8, key, "ssm.state_size")) return cfgUint(cfg, "linear_value_head_dim");
    if (std.mem.eql(u8, key, "ssm.group_count")) return cfgUint(cfg, "linear_num_key_heads");
    if (std.mem.eql(u8, key, "ssm.time_step_rank")) return cfgUint(cfg, "linear_num_value_heads");
    if (std.mem.eql(u8, key, "ssm.inner_size")) {
        const nv = cfgUint(cfg, "linear_num_value_heads") orelse return null;
        const vd = cfgUint(cfg, "linear_value_head_dim") orelse return null;
        return nv * vd;
    }
    if (std.mem.eql(u8, key, "attention.full_attention_interval")) return cfgUint(cfg, "full_attention_interval");
    if (std.mem.eql(u8, key, "hyper_connection.count")) return cfgUint(cfg, "hc_count");
    if (std.mem.eql(u8, key, "hyper_connection.low_rank")) return cfgUint(cfg, "hc_lowrank");
    if (std.mem.eql(u8, key, "attention.indexer.head_count")) return cfgUint(cfg, "indexer_n_heads");
    if (std.mem.eql(u8, key, "attention.indexer.key_length")) return cfgUint(cfg, "indexer_head_dim");
    if (std.mem.eql(u8, key, "attention.indexer.top_k")) return cfgUint(cfg, "indexer_budget");
    if (std.mem.eql(u8, key, "ple.ngram_size")) return cfgUint(cfg, "ngram_size");
    if (std.mem.eql(u8, key, "ple.heads_per_ngram")) return cfgUint(cfg, "heads_per_ngram");
    if (std.mem.eql(u8, key, "ple.conv_kernel")) return cfgUint(cfg, "ple_conv_kernel_size");
    if (std.mem.eql(u8, key, "ple.eos_token_id")) return cfgUint(cfg, "eos_token_id");
    if (std.mem.eql(u8, key, "embedding_length_per_layer_input")) {
        const d = cfgUint(cfg, "hidden_size") orelse return null;
        const ngram = cfgUint(cfg, "ngram_size") orelse return null;
        const per = cfgUint(cfg, "heads_per_ngram") orelse return null;
        const heads = (ngram -| 1) * per;
        if (heads == 0) return null;
        return d / heads;
    }
    if (std.mem.eql(u8, key, "attention.indexer.compress_ratio")) return cfgUint(cfg, "indexer_compress_ratio");
    return null;
}

pub fn qwen4ConfigFloat(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) ?f64 {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "attention.layer_norm_rms_epsilon")) return cfgFloat(cfg, "rms_norm_eps");
    if (std.mem.eql(u8, key, "rope.freq_base")) {
        if (cfgObject(cfg, "rope_parameters")) |rp| if (cfgFloat(rp, "rope_theta")) |v| return v;
        return cfgFloat(cfg, "rope_theta");
    }
    if (std.mem.eql(u8, key, "expert_weights_scale")) return null;
    return null;
}

pub fn qwen4ConfigBool(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) ?bool {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "tie_word_embeddings")) return cfgBool(cfg, "tie_word_embeddings");
    return null;
}

pub fn qwen4ConfigString(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) ?[]const u8 {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "model_type")) return cfgString(cfg, "model_type");
    return null;
}

pub fn qwen4ConfigUintList(a: Allocator, st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) !?[]u64 {
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "attention.compress_ratios")) {
        const base = cfgUint(cfg, "num_hidden_layers") orelse return error.MissingConfig;
        const mtp = mtpLayers(cfg);
        const all: usize = @intCast(base + mtp);
        const ratio = cfgUint(cfg, "indexer_compress_ratio") orelse return error.MissingConfig;
        const interval = cfgUint(cfg, "full_attention_interval") orelse 4;
        const out = try a.alloc(u64, all);
        if (cfgArray(cfg, "layer_types")) |lt| {
            for (0..all) |i| {
                if (i >= base) {
                    out[i] = ratio;
                } else if (i < lt.len) {
                    const t = vstr(lt[i]) orelse "";
                    out[i] = if (std.mem.eql(u8, t, "full_attention")) ratio else 0;
                } else {
                    out[i] = if (i % interval == interval - 1) ratio else 0;
                }
            }
        } else {
            for (0..all) |i| {
                out[i] = if (i >= base or i % interval == interval - 1) ratio else 0;
            }
        }
        return out;
    }
    if (std.mem.eql(u8, key, "attention.recurrent_layers")) return null; // 引擎按 compress_ratios 推导
    if (std.mem.eql(u8, key, "ple.layers")) {
        const ids = pleLayerIds(cfg) orelse return null;
        if (ids.len == 0) return null;
        const out = try a.alloc(u64, 1);
        const first = vuint(ids[0]) orelse return error.InvalidConfig;
        if (first == 0) return error.InvalidConfig;
        out[0] = first - 1;
        return out;
    }
    // PLE 哈希常量：HF 里是 I64 张量。
    const ple_names = std.StaticStringMap([]const u8).initComptime(.{
        .{ "ple.layer_multipliers", "ple_embedding.layer_multipliers" },
        .{ "ple.head_offsets", "ple_embedding.ngram_heads_offsets" },
        .{ "ple.head_vocab_sizes", "ple_embedding.ngram_heads_vocab_sizes" },
    });
    if (ple_names.get(key)) |suffix| {
        const ids = pleLayerIds(cfg) orelse return error.MissingConfig;
        if (ids.len == 0) return error.InvalidConfig;
        const first = vuint(ids[0]) orelse return error.InvalidConfig;
        if (first == 0) return error.InvalidConfig;
        const tname = try std.fmt.allocPrint(st.allocator, "model.language_model.layers.{d}.ple.{s}", .{ first - 1, suffix });
        const t = st.findTensor(tname) orelse return error.MissingTensor;
        return try readI64(st, t);
    }
    return null;
}

// ---------------------------------------------------------------------------
// 逻辑张量名 → TensorView（含 HF 转换）
// ---------------------------------------------------------------------------

fn widen(out: []f32, data: []const u8, tt: gguf.TensorType) void {
    switch (tt) {
        .f32 => @memcpy(out, @as([*]const f32, @ptrCast(@alignCast(data.ptr)))[0..out.len]),
        .f16 => {
            const src: [*]const u16 = @ptrCast(@alignCast(data.ptr));
            for (0..out.len) |i| out[i] = @floatCast(@as(f16, @bitCast(src[i])));
        },
        .bf16 => {
            const src: [*]const u16 = @ptrCast(@alignCast(data.ptr));
            for (0..out.len) |i| out[i] = @as(f32, @bitCast(@as(u32, @intCast(src[i])) << 16));
        },
        else => {},
    }
}

fn reorderF32(buf: []f32, nk: usize, v_per_k: usize, per: usize, a: Allocator) !void {
    if (nk == 0 or v_per_k <= 1) return;
    const tmp = try a.dupe(f32, buf);
    defer a.free(tmp);
    var dst: usize = 0;
    for (0..v_per_k) |vp| {
        for (0..nk) |k| {
            const src = (k * v_per_k + vp) * per;
            var j: usize = 0;
            while (j < per) : (j += 1) buf[dst + j] = tmp[src + j];
            dst += per;
        }
    }
}

fn rawTensor(st: *const safetensors.FileSet, name: []const u8, dims_rev: bool) !TensorView {
    const t = st.findTensor(name) orelse return error.MissingTensor;
    const tt = try sfType(t.dtype);
    const data = try st.tensorData(t);
    if (!dims_rev or t.shape.len <= 1) return .{ .data = data, .ttype = tt, .dims = t.shape };
    const dims = try st.allocator.alloc(u64, t.shape.len);
    for (0..t.shape.len) |i| dims[i] = t.shape[t.shape.len - 1 - i];
    return .{ .data = data, .ttype = tt, .dims = dims };
}

fn layerTensor(st: *const safetensors.FileSet, layer: usize, suffix: []const u8) !*const safetensors.Tensor {
    const name = try std.fmt.allocPrint(st.allocator, "model.language_model.layers.{d}.{s}", .{ layer, suffix });
    return st.findTensor(name) orelse error.MissingTensor;
}

fn layerRaw(st: *const safetensors.FileSet, layer: usize, suffix: []const u8, dims_rev: bool) !TensorView {
    const t = try layerTensor(st, layer, suffix);
    const tt = try sfType(t.dtype);
    const data = try st.tensorData(t);
    const dims = if (dims_rev and t.shape.len > 1) blk: {
        const d = try st.allocator.alloc(u64, t.shape.len);
        for (0..t.shape.len) |i| d[i] = t.shape[t.shape.len - 1 - i];
        break :blk d;
    } else t.shape;
    return .{ .data = data, .ttype = tt, .dims = dims };
}

fn f32View(a: Allocator, data: []const u8, tt: gguf.TensorType, n: usize) !TensorView {
    const out = try a.alloc(f32, n);
    widen(out, data, tt);
    const dims = try a.alloc(u64, 1);
    dims[0] = n;
    return .{ .data = std.mem.sliceAsBytes(out), .ttype = .f32, .dims = dims };
}

fn vecTensor(a: Allocator, st: *const safetensors.FileSet, hf_name: []const u8, tt: gguf.TensorType, data: []const u8, n: usize, plus_one: bool) !TensorView {
    _ = hf_name;
    _ = st;
    const out = try a.alloc(f32, n);
    widen(out, data, tt);
    if (plus_one) {
        for (out) |*v| v.* += 1.0;
    }
    const dims = try a.alloc(u64, 1);
    dims[0] = n;
    return .{ .data = std.mem.sliceAsBytes(out), .ttype = .f32, .dims = dims };
}

/// GGUF 逻辑张量名 → TensorView。返回 null 表示该逻辑张量不存在
/// （例如 GGUF 没有 `per_layer_token_embd.scale`、`attn_qkv_gate` 在 HF 是拼接的）。
pub fn qwen4Tensor(a: Allocator, st: *const safetensors.FileSet, root: std.json.Value, name: []const u8) !?TensorView {
    const cfg = textConfig(root);
    const dims_info = try Q4Dims.fromConfig(cfg);
    const nk = dims_info.nk;
    const nv = dims_info.nv;
    const dim = dims_info.dim;
    const vpk = if (nk == 0) 0 else nv / nk;
    const ih = dims_info.ih;
    const idim = dims_info.idim;
    const base = dims_info.base_layers;

    // PLE 表：128 个 shard 按序拼接。
    if (std.mem.eql(u8, name, "per_layer_token_embd.weight")) return try pleTable(a, st, cfg);
    if (std.mem.eql(u8, name, "per_layer_token_embd.scale")) return null;

    if (parseLayer(name)) |pl| {
        if (!pl.mtp and std.mem.eql(u8, pl.rest, "ffn_gate_up_exps.weight")) {
            // HF 的 3D 专家张量 [ne, 2ff, d] 直接对应 GGUF 的融合
            // ffn_gate_up_exps [d, 2ff, ne]（维度反转）。
            return try layerRaw(st, pl.layer, "mlp.experts.gate_up_proj", true);
        }
        if (pl.mtp) {
            if (std.mem.eql(u8, pl.rest, "eh_proj.weight")) return try concatEh(a, st);
            if (std.mem.eql(u8, pl.rest, "hc_attn_down_inject.weight")) return try mtpConcatHC(a, st, "attn_hyper_connection");
            if (std.mem.eql(u8, pl.rest, "hc_ffn_down_inject.weight")) return try mtpConcatHC(a, st, "mlp_hyper_connection");
            if (std.mem.eql(u8, pl.rest, "indexer.q_proj.weight")) return try mtpIndexerPart(a, st, true, ih, idim);
            if (std.mem.eql(u8, pl.rest, "indexer.k_proj.weight")) return try mtpIndexerPart(a, st, false, ih, idim);
            if (std.mem.eql(u8, pl.rest, "ffn_gate_up_exps.weight")) return try mtpRaw(st, "mlp.experts.gate_up_proj", true);
        } else {
            if (std.mem.eql(u8, pl.rest, "hc_attn_down_inject.weight")) return try concatHC(a, st, pl.layer, "attn_hyper_connection");
            if (std.mem.eql(u8, pl.rest, "hc_ffn_down_inject.weight")) return try concatHC(a, st, pl.layer, "mlp_hyper_connection");
            if (std.mem.eql(u8, pl.rest, "indexer.q_proj.weight")) return try indexerPart(a, st, pl.layer, true, ih, idim);
            if (std.mem.eql(u8, pl.rest, "indexer.k_proj.weight")) return try indexerPart(a, st, pl.layer, false, ih, idim);
            if (std.mem.eql(u8, pl.rest, "attn_qkv_gate.weight")) return try concatQkvGate(a, st, pl.layer, nk, nv, dim);
            if (std.mem.eql(u8, pl.rest, "attn_qkv.weight")) return try reorderRows(a, st, pl.layer, "linear_attn.in_proj_qkv.weight", nk, vpk, dim, false);
            if (std.mem.eql(u8, pl.rest, "attn_gate.weight")) return try reorderRows(a, st, pl.layer, "linear_attn.in_proj_z.weight", nk, vpk, dim, false);
            if (std.mem.eql(u8, pl.rest, "ssm_beta.weight")) return try reorderRows(a, st, pl.layer, "linear_attn.in_proj_b.weight", nk, vpk, 1, false);
            if (std.mem.eql(u8, pl.rest, "ssm_alpha.weight")) return try reorderRows(a, st, pl.layer, "linear_attn.in_proj_a.weight", nk, vpk, 1, false);
            if (std.mem.eql(u8, pl.rest, "ssm_out.weight")) return try linearOut(a, st, pl.layer, nk, vpk, dim);
            if (std.mem.eql(u8, pl.rest, "ssm_a")) return try ssmA(a, st, pl.layer, nk, vpk);
            if (std.mem.eql(u8, pl.rest, "ssm_dt.bias")) return try dtBias(a, st, pl.layer, nk, vpk);
            if (std.mem.eql(u8, pl.rest, "ssm_conv1d.weight")) return try conv1d(a, st, pl.layer, nk, vpk, dim, dims_info.taps);
        }
    }

    const hf_name = (try qwen4Name(a, name)) orelse return null;
    // MTP 层在 HF 位于顶层 mtp.layers.0.*
    var lookup = hf_name;
    var nb: [256]u8 = undefined;
    {
        const pfx = try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.", .{base});
        if (std.mem.startsWith(u8, hf_name, pfx)) lookup = try std.fmt.allocPrint(a, "mtp.layers.0.{s}", .{hf_name[pfx.len..]});
    }
    const t = st.findTensor(lookup) orelse return null;
    const tt = try sfType(t.dtype);
    const data = try st.tensorData(t);

    // 向量（1D）：按 llama.cpp converter 语义处理 +1 / A_log 等已在上方处理，
    // 其余 1D 一律展宽为 f32 供引擎直接使用。
    if (t.shape.len == 1) {
        const n: usize = @intCast(t.shape[0]);
        const plus_one = std.mem.endsWith(u8, lookup, ".hc_norm.weight") or
            std.mem.endsWith(u8, lookup, ".q_norm.weight") or
            std.mem.endsWith(u8, lookup, ".k_norm.weight") or
            std.mem.endsWith(u8, lookup, "q_layernorm.weight") or
            std.mem.endsWith(u8, lookup, "k_layernorm.weight") or
            std.mem.endsWith(u8, lookup, ".norm_key.weight") or
            std.mem.endsWith(u8, lookup, ".norm_query.weight") or
            std.mem.endsWith(u8, lookup, ".norm_conv.weight") or
            std.mem.endsWith(u8, lookup, "pre_fc_norm_embedding.weight") or
            std.mem.endsWith(u8, lookup, "pre_fc_norm_hidden.weight") or
            std.mem.endsWith(u8, lookup, "hyper_connection_mixer.hc_norm.weight");
        return try vecTensor(a, st, lookup, tt, data, n, plus_one);
    }
    // 矩阵：维度反转成 GGUF 顺序 [cols, rows(, planes)]。
    const dims = try a.alloc(u64, t.shape.len);
    for (0..t.shape.len) |i| dims[i] = t.shape[t.shape.len - 1 - i];
    return .{ .data = data, .ttype = tt, .dims = dims };
}

fn concatHC(a: Allocator, st: *const safetensors.FileSet, layer: usize, prefix: []const u8) !TensorView {
    const down = try layerRaw(st, layer, try std.fmt.allocPrint(a, "{s}.input_mix_weight_down.weight", .{prefix}), true);
    const inj = try layerRaw(st, layer, try std.fmt.allocPrint(a, "{s}.block_inject_weight.weight", .{prefix}), true);
    if (down.ttype != inj.ttype) return error.InvalidMatrixShape;
    const cols: usize = @intCast(down.dims[0]);
    const ra: usize = @intCast(down.dims[1]);
    const rb: usize = @intCast(inj.dims[1]);
    const eb = elemBytes(down.ttype);
    const row_bytes = cols * eb;
    if (down.data.len != ra * row_bytes or inj.data.len != rb * row_bytes) return error.InvalidMatrixShape;
    const out = try a.alloc(u8, (ra + rb) * row_bytes);
    @memcpy(out[0 .. ra * row_bytes], down.data);
    @memcpy(out[ra * row_bytes ..], inj.data);
    const dims = try a.alloc(u64, 2);
    dims[0] = cols;
    dims[1] = ra + rb;
    return .{ .data = out, .ttype = down.ttype, .dims = dims };
}

fn mtpLayerTensor(st: *const safetensors.FileSet, suffix: []const u8) !*const safetensors.Tensor {
    const name = try std.fmt.allocPrint(st.allocator, "mtp.layers.0.{s}", .{suffix});
    return st.findTensor(name) orelse error.MissingTensor;
}

fn mtpRaw(st: *const safetensors.FileSet, suffix: []const u8, dims_rev: bool) !TensorView {
    const t = try mtpLayerTensor(st, suffix);
    const tt = try sfType(t.dtype);
    const data = try st.tensorData(t);
    const dims = if (dims_rev and t.shape.len > 1) blk: {
        const d = try st.allocator.alloc(u64, t.shape.len);
        for (0..t.shape.len) |i| d[i] = t.shape[t.shape.len - 1 - i];
        break :blk d;
    } else t.shape;
    return .{ .data = data, .ttype = tt, .dims = dims };
}

/// MTP 层的 hyper-connection 合并权重（`mtp.layers.0.{prefix}.*`）。
fn mtpConcatHC(a: Allocator, st: *const safetensors.FileSet, prefix: []const u8) !TensorView {
    const down = try mtpRaw(st, try std.fmt.allocPrint(a, "{s}.input_mix_weight_down.weight", .{prefix}), true);
    const inj = try mtpRaw(st, try std.fmt.allocPrint(a, "{s}.block_inject_weight.weight", .{prefix}), true);
    if (down.ttype != inj.ttype) return error.InvalidMatrixShape;
    const cols: usize = @intCast(down.dims[0]);
    const ra: usize = @intCast(down.dims[1]);
    const rb: usize = @intCast(inj.dims[1]);
    const eb = elemBytes(down.ttype);
    const row_bytes = cols * eb;
    if (down.data.len != ra * row_bytes or inj.data.len != rb * row_bytes) return error.InvalidMatrixShape;
    const out = try a.alloc(u8, (ra + rb) * row_bytes);
    @memcpy(out[0 .. ra * row_bytes], down.data);
    @memcpy(out[ra * row_bytes ..], inj.data);
    const dims = try a.alloc(u64, 2);
    dims[0] = cols;
    dims[1] = ra + rb;
    return .{ .data = out, .ttype = down.ttype, .dims = dims };
}

/// MTP 层的 indexer 投影拆分（`mtp.layers.0.self_attn.indexer.index_qk_proj.weight`）。
fn mtpIndexerPart(a: Allocator, st: *const safetensors.FileSet, is_q: bool, ih: usize, idim: usize) !TensorView {
    const t = try mtpLayerTensor(st, "self_attn.indexer.index_qk_proj.weight");
    const tt = try sfType(t.dtype);
    const eb = elemBytes(tt);
    const data = try st.tensorData(t);
    if (t.shape.len != 2) return error.InvalidMatrixShape;
    const cols: usize = @intCast(t.shape[1]);
    const q_rows = ih * idim;
    if (@as(usize, @intCast(t.shape[0])) != q_rows + idim) return error.InvalidMatrixShape;
    const row_bytes = cols * eb;
    const rows = if (is_q) q_rows else idim;
    const slice = if (is_q) data[0 .. q_rows * row_bytes] else data[q_rows * row_bytes ..][0 .. idim * row_bytes];
    const dims = try a.alloc(u64, 2);
    dims[0] = cols;
    dims[1] = rows;
    return .{ .data = slice, .ttype = tt, .dims = dims };
}

fn concatEh(a: Allocator, st: *const safetensors.FileSet) !TensorView {
    // eh_proj = [fc_embedding | fc_hidden]：各 [d, d]，沿输入列拼接成 [d, 2d]（HF 顺序）。
    const emb = st.findTensor("mtp.fc_embedding.weight") orelse return error.MissingTensor;
    const hid = st.findTensor("mtp.fc_hidden.weight") orelse return error.MissingTensor;
    if (emb.dtype != hid.dtype or emb.shape.len != 2 or hid.shape.len != 2) return error.InvalidMatrixShape;
    const tt = try sfType(emb.dtype);
    const eb = elemBytes(tt);
    const rows: usize = @intCast(emb.shape[0]);
    const half: usize = @intCast(emb.shape[1]);
    if (hid.shape[0] != rows or hid.shape[1] != half) return error.InvalidMatrixShape;
    const de = try st.tensorData(emb);
    const dh = try st.tensorData(hid);
    if (de.len != rows * half * eb or dh.len != rows * half * eb) return error.InvalidMatrixShape;
    const cols = half * 2;
    const out = try a.alloc(u8, rows * cols * eb);
    for (0..rows) |r| {
        @memcpy(out[r * cols * eb ..][0 .. half * eb], de[r * half * eb ..][0 .. half * eb]);
        @memcpy(out[r * cols * eb + half * eb ..][0 .. half * eb], dh[r * half * eb ..][0 .. half * eb]);
    }
    const dims = try a.alloc(u64, 2);
    dims[0] = cols;
    dims[1] = rows;
    return .{ .data = out, .ttype = tt, .dims = dims };
}

fn indexerPart(a: Allocator, st: *const safetensors.FileSet, layer: usize, is_q: bool, ih: usize, idim: usize) !TensorView {
    const t = try layerTensor(st, layer, "self_attn.indexer.index_qk_proj.weight");
    const tt = try sfType(t.dtype);
    const eb = elemBytes(tt);
    const data = try st.tensorData(t);
    if (t.shape.len != 2) return error.InvalidMatrixShape;
    const cols: usize = @intCast(t.shape[1]);
    const q_rows = ih * idim;
    if (@as(usize, @intCast(t.shape[0])) != q_rows + idim) return error.InvalidMatrixShape;
    const row_bytes = cols * eb;
    const rows = if (is_q) q_rows else idim;
    const slice = if (is_q) data[0 .. q_rows * row_bytes] else data[q_rows * row_bytes ..][0 .. idim * row_bytes];
    const dims = try a.alloc(u64, 2);
    dims[0] = cols;
    dims[1] = rows;
    return .{ .data = slice, .ttype = tt, .dims = dims };
}

fn reorderRowsData(a: Allocator, data: []const u8, tt: gguf.TensorType, cols: usize, rows: usize, nk: usize, vpk: usize, per: usize) ![]const u8 {
    const eb = elemBytes(tt);
    const row_bytes = cols * eb;
    const out = try a.alloc(u8, rows * row_bytes);
    const vbuf = try a.alloc(u8, rows * row_bytes);
    defer a.free(vbuf);
    if (per == 1) {
        var dst: usize = 0;
        for (0..vpk) |vp| {
            for (0..nk) |k| {
                const si = k * vpk + vp;
                @memcpy(vbuf[dst * row_bytes ..][0..row_bytes], data[si * row_bytes ..][0..row_bytes]);
                dst += 1;
            }
        }
    } else {
        var dst_row: usize = 0;
        for (0..vpk) |vp| {
            for (0..nk) |k| {
                for (0..per) |r| {
                    const si = (k * vpk + vp) * per + r;
                    @memcpy(vbuf[dst_row * row_bytes ..][0..row_bytes], data[si * row_bytes ..][0..row_bytes]);
                    dst_row += 1;
                }
            }
        }
    }
    @memcpy(out[0 .. rows * row_bytes], vbuf[0 .. rows * row_bytes]);
    return out;
}

fn reorderRows(a: Allocator, st: *const safetensors.FileSet, layer: usize, suffix: []const u8, nk: usize, vpk: usize, per: usize, _: bool) !TensorView {
    const t = try layerTensor(st, layer, suffix);
    const tt = try sfType(t.dtype);
    if (tt != .bf16 and tt != .f16 and tt != .f32) return error.UnsupportedTensorType;
    const eb = elemBytes(tt);
    const data = try st.tensorData(t);
    if (t.shape.len != 2) return error.InvalidMatrixShape;
    const rows: usize = @intCast(t.shape[0]);
    const cols: usize = @intCast(t.shape[1]);
    if (data.len != rows * cols * eb) return error.InvalidMatrixShape;
    const out = try reorderRowsData(a, data, tt, cols, rows, nk, vpk, per);
    const dims = try a.alloc(u64, 2);
    dims[0] = cols;
    dims[1] = rows;
    return .{ .data = out, .ttype = tt, .dims = dims };
}

fn concatQkvGate(a: Allocator, st: *const safetensors.FileSet, layer: usize, nk: usize, nv: usize, dim: usize) !TensorView {
    // attn_qkv_gate = [in_proj_qkv (V 段重排) | in_proj_z (V 段重排)]
    const vpk = if (nk == 0) 0 else nv / nk;
    const qkv = try layerTensor(st, layer, "linear_attn.in_proj_qkv.weight");
    const z = try layerTensor(st, layer, "linear_attn.in_proj_z.weight");
    if (qkv.dtype != z.dtype or qkv.shape.len != 2 or z.shape.len != 2) return error.InvalidMatrixShape;
    const tt = try sfType(qkv.dtype);
    if (tt != .bf16 and tt != .f16 and tt != .f32) return error.UnsupportedTensorType;
    const eb = elemBytes(tt);
    const dq = try st.tensorData(qkv);
    const dz = try st.tensorData(z);
    const cols: usize = @intCast(qkv.shape[1]);
    if (z.shape[1] != qkv.shape[1]) return error.InvalidMatrixShape;
    const q_rows: usize = @intCast(qkv.shape[0]);
    const z_rows: usize = @intCast(z.shape[0]);
    if (q_rows != (2 * nk + nv) * dim or z_rows != nv * dim) return error.InvalidMatrixShape;
    const row_bytes = cols * eb;
    const out = try a.alloc(u8, (q_rows + z_rows) * row_bytes);
    // q/k 段原样拷贝
    const qk_rows = 2 * nk * dim;
    @memcpy(out[0 .. qk_rows * row_bytes], dq[0 .. qk_rows * row_bytes]);
    // V 段重排（qkv 后 nv*dim 行）
    const qkv_v = try reorderRowsData(a, dq[qk_rows * row_bytes ..][0 .. nv * dim * row_bytes], tt, cols, nv * dim, nk, vpk, dim);
    defer a.free(qkv_v);
    @memcpy(out[qk_rows * row_bytes ..][0 .. nv * dim * row_bytes], qkv_v);
    // z 段重排
    const z_r = try reorderRowsData(a, dz, tt, cols, nv * dim, nk, vpk, dim);
    defer a.free(z_r);
    @memcpy(out[(qk_rows + nv * dim) * row_bytes ..][0 .. nv * dim * row_bytes], z_r);
    const dims = try a.alloc(u64, 2);
    dims[0] = cols;
    dims[1] = q_rows + z_rows;
    return .{ .data = out, .ttype = tt, .dims = dims };
}

fn linearOut(a: Allocator, st: *const safetensors.FileSet, layer: usize, nk: usize, vpk: usize, dim: usize) !TensorView {
    const t = try layerTensor(st, layer, "linear_attn.out_proj.weight");
    const tt = try sfType(t.dtype);
    if (tt != .bf16 and tt != .f16 and tt != .f32) return error.UnsupportedTensorType;
    const eb = elemBytes(tt);
    const data = try st.tensorData(t);
    if (t.shape.len != 2) return error.InvalidMatrixShape;
    const rows: usize = @intCast(t.shape[0]);
    const cols: usize = @intCast(t.shape[1]);
    if (cols != nk * vpk * dim) return error.InvalidMatrixShape;
    const row_bytes = cols * eb;
    if (data.len != rows * row_bytes) return error.InvalidMatrixShape;
    const out = try a.alloc(u8, rows * row_bytes);
    for (0..rows) |row| {
        const src_row = data[row * row_bytes ..][0..row_bytes];
        const dst_row = out[row * row_bytes ..][0..row_bytes];
        var dst_elem: usize = 0;
        // HF 分组顺序 [k][vp] -> GGUF 平铺顺序 [vp][k]：
        // dst[(vp*nk+k)*dim+r] = src[(k*vpk+vp)*dim+r]。
        // nk != vpk 时该置换不是对合，方向不能写反。
        for (0..vpk) |vp| {
            for (0..nk) |k| {
                const src_elem = (k * vpk + vp) * dim;
                @memcpy(dst_row[dst_elem * eb ..][0 .. dim * eb], src_row[src_elem * eb ..][0 .. dim * eb]);
                dst_elem += dim;
            }
        }
    }
    const dims = try a.alloc(u64, 2);
    dims[0] = cols;
    dims[1] = rows;
    return .{ .data = out, .ttype = tt, .dims = dims };
}

fn ssmA(a: Allocator, st: *const safetensors.FileSet, layer: usize, nk: usize, vpk: usize) !TensorView {
    const t = try layerTensor(st, layer, "linear_attn.A_log");
    const tt = try sfType(t.dtype);
    if (t.shape.len != 1) return error.InvalidVectorShape;
    const n: usize = @intCast(t.shape[0]);
    const data = try st.tensorData(t);
    const out = try a.alloc(f32, n);
    widen(out, data, tt);
    for (out) |*v| v.* = -@exp(v.*);
    try reorderF32(out, nk, vpk, 1, a);
    const dims = try a.alloc(u64, 1);
    dims[0] = n;
    return .{ .data = std.mem.sliceAsBytes(out), .ttype = .f32, .dims = dims };
}

fn dtBias(a: Allocator, st: *const safetensors.FileSet, layer: usize, nk: usize, vpk: usize) !TensorView {
    const t = try layerTensor(st, layer, "linear_attn.dt_bias");
    const tt = try sfType(t.dtype);
    if (t.shape.len != 1) return error.InvalidVectorShape;
    const n: usize = @intCast(t.shape[0]);
    const data = try st.tensorData(t);
    const out = try a.alloc(f32, n);
    widen(out, data, tt);
    try reorderF32(out, nk, vpk, 1, a);
    const dims = try a.alloc(u64, 1);
    dims[0] = n;
    return .{ .data = std.mem.sliceAsBytes(out), .ttype = .f32, .dims = dims };
}

fn conv1d(a: Allocator, st: *const safetensors.FileSet, layer: usize, nk: usize, vpk: usize, dim: usize, taps: usize) !TensorView {
    const t = try layerTensor(st, layer, "linear_attn.conv1d.weight");
    const tt = try sfType(t.dtype);
    const data = try st.tensorData(t);
    const n_elems: usize = @intCast(t.nElems());
    if (n_elems != (2 * nk + nv_of(nk, vpk)) * dim * taps) return error.InvalidVectorShape;
    const out = try a.alloc(f32, n_elems);
    widen(out, data, tt);
    const qk = 2 * nk * dim;
    const orig = try a.dupe(f32, out);
    defer a.free(orig);
    var dst_ch: usize = qk;
    for (0..vpk) |vp| {
        for (0..nk) |k| {
            for (0..dim) |r| {
                const sc = qk + (k * vpk + vp) * dim + r;
                var j: usize = 0;
                while (j < taps) : (j += 1) out[dst_ch * taps + j] = orig[sc * taps + j];
                dst_ch += 1;
            }
        }
    }
    const dims = try a.alloc(u64, 1);
    dims[0] = n_elems;
    return .{ .data = std.mem.sliceAsBytes(out), .ttype = .f32, .dims = dims };
}

fn nv_of(nk: usize, vpk: usize) usize {
    return nk * vpk;
}

fn pleTable(a: Allocator, st: *const safetensors.FileSet, cfg: std.json.Value) !?TensorView {
    const ids = pleLayerIds(cfg) orelse return null;
    if (ids.len == 0) return null;
    const first = vuint(ids[0]) orelse return error.InvalidConfig;
    if (first == 0) return error.InvalidConfig;
    const ple_layer = first - 1;
    const d = cfgUint(cfg, "hidden_size") orelse return error.MissingConfig;
    const per = cfgUint(cfg, "heads_per_ngram") orelse return error.MissingConfig;
    const ngram = cfgUint(cfg, "ngram_size") orelse return error.MissingConfig;
    const splits = cfgUint(cfg, "split_ngram_parts") orelse return error.MissingConfig;
    const heads = (ngram -| 1) * per;
    if (heads == 0) return error.InvalidConfig;
    const width: usize = @intCast(d / heads);
    var total_rows: usize = 0;
    const shards = try a.alloc(*const safetensors.Tensor, @intCast(splits));
    for (0..@as(usize, @intCast(splits))) |si| {
        const sname = try std.fmt.allocPrint(a, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_layer, si });
        const t = st.findTensor(sname) orelse return error.MissingTensor;
        if (t.dtype != .bf16 or t.shape.len != 2 or t.shape[1] != width) return error.InvalidConfig;
        shards[si] = t;
        total_rows += @intCast(t.shape[0]);
    }
    const bytes = try a.alloc(u8, total_rows * width * 2);
    var row_off: usize = 0;
    for (shards) |t| {
        const data = try st.tensorData(t);
        const rows: usize = @intCast(t.shape[0]);
        @memcpy(bytes[row_off * width * 2 ..][0 .. rows * width * 2], data);
        row_off += rows;
    }
    const dims = try a.alloc(u64, 2);
    dims[0] = width;
    dims[1] = total_rows;
    return .{ .data = bytes, .ttype = .bf16, .dims = dims };
}

// ---------------------------------------------------------------------------
// Qwen3.5 / Qwen3 HF 适配
// ---------------------------------------------------------------------------

pub fn isQwen35(architecture: []const u8, model_type: ?[]const u8) bool {
    if (std.mem.eql(u8, architecture, "qwen35") or std.mem.eql(u8, architecture, "qwen3_5") or
        std.mem.eql(u8, architecture, "qwen3_5_text") or std.mem.startsWith(u8, architecture, "Qwen3_5")) return true;
    if (model_type) |mt| return std.mem.startsWith(u8, mt, "qwen3_5");
    return false;
}

pub fn isQwen3(architecture: []const u8, model_type: ?[]const u8) bool {
    if (std.mem.eql(u8, architecture, "qwen3") or std.mem.eql(u8, architecture, "Qwen3ForCausalLM")) return true;
    if (model_type) |mt| return std.mem.eql(u8, mt, "qwen3");
    return false;
}

pub fn qwenConfigUint(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8, is35: bool) ?u64 {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "block_count")) {
        const base = cfgUint(cfg, "num_hidden_layers") orelse return null;
        const mtp = cfgUint(cfg, "mtp_num_hidden_layers") orelse (if (cfgObject(cfg, "mtp")) |m| cfgUint(m, "num_hidden_layers") orelse 0 else 0);
        return base + mtp;
    }
    if (std.mem.eql(u8, key, "nextn_predict_layers")) {
        return cfgUint(cfg, "mtp_num_hidden_layers") orelse (if (cfgObject(cfg, "mtp")) |m| cfgUint(m, "num_hidden_layers") else null);
    }
    if (std.mem.eql(u8, key, "embedding_length")) return cfgUint(cfg, "hidden_size");
    if (std.mem.eql(u8, key, "feed_forward_length")) return cfgUint(cfg, "intermediate_size") orelse cfgUint(cfg, "dense_intermediate_size");
    if (std.mem.eql(u8, key, "attention.head_count")) return cfgUint(cfg, "num_attention_heads");
    if (std.mem.eql(u8, key, "attention.head_count_kv")) return cfgUint(cfg, "num_key_value_heads");
    if (std.mem.eql(u8, key, "attention.key_length")) return cfgUint(cfg, "head_dim");
    if (std.mem.eql(u8, key, "full_attention_interval")) return cfgUint(cfg, "full_attention_interval");
    if (std.mem.eql(u8, key, "ssm.state_size")) return cfgUint(cfg, "linear_value_head_dim");
    if (std.mem.eql(u8, key, "ssm.conv_kernel")) return cfgUint(cfg, "linear_conv_kernel_dim");
    if (std.mem.eql(u8, key, "ssm.inner_size")) {
        const nv = cfgUint(cfg, "linear_num_value_heads") orelse return null;
        const vd = cfgUint(cfg, "linear_value_head_dim") orelse return null;
        return nv * vd;
    }
    if (std.mem.eql(u8, key, "ssm.group_count")) return cfgUint(cfg, "linear_num_key_heads");
    if (std.mem.eql(u8, key, "ssm.time_step_rank")) return cfgUint(cfg, "linear_num_value_heads");
    if (std.mem.eql(u8, key, "rope.dimension_count")) {
        if (cfgUint(cfg, "rotary_dim")) |v| return v;
        const hd = cfgUint(cfg, "head_dim") orelse return null;
        const prf = (if (cfgObject(cfg, "rope_parameters")) |rp| cfgFloat(rp, "partial_rotary_factor") orelse cfgFloat(cfg, "partial_rotary_factor") else cfgFloat(cfg, "partial_rotary_factor")) orelse (if (is35) @as(f64, 0.25) else @as(f64, 1.0));
        return @intFromFloat(@as(f64, @floatFromInt(hd)) * prf);
    }
    if (std.mem.eql(u8, key, "context_length")) return cfgUint(cfg, "max_position_embeddings");
    if (std.mem.eql(u8, key, "attention.indexer.top_k")) return cfgUint(cfg, "indexer_budget");
    return null;
}

pub fn qwenConfigFloat(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) ?f64 {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "attention.layer_norm_rms_epsilon")) return cfgFloat(cfg, "rms_norm_eps");
    if (std.mem.eql(u8, key, "attention.layer_norm_epsilon")) return cfgFloat(cfg, "rms_norm_eps");
    if (std.mem.eql(u8, key, "rope.freq_base")) {
        if (cfgObject(cfg, "rope_parameters")) |rp| if (cfgFloat(rp, "rope_theta")) |v| return v;
        return cfgFloat(cfg, "rope_theta");
    }
    return null;
}

pub fn qwenConfigUintList(a: Allocator, st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) !?[]u64 {
    _ = st;
    if (std.mem.eql(u8, key, "rope.dimension_sections")) {
        // GGUF 侧固定 4 段 [a, b, c, 0]；HF 写 3 段（文本/高/宽）。
        const tc = textConfig(root);
        const params = cfgObject(tc, "rope_parameters") orelse return null;
        const arr_v = cfgArray(params, "mrope_section") orelse return null;
        if (arr_v.len == 0) return null;
        const out = try a.alloc(u64, 4);
        out[0] = 0;
        out[1] = 0;
        out[2] = 0;
        out[3] = 0;
        for (0..@min(arr_v.len, 4)) |i| {
            const v = arr_v[i];
            out[i] = switch (v) {
                .integer => |x| @intCast(x),
                .float => |x| @intFromFloat(x),
                else => 0,
            };
        }
        return out;
    }
    return null;
}

fn qwenName(a: Allocator, name: []const u8, is35: bool, num_layers: ?u64) !?[]u8 {
    if (std.mem.eql(u8, name, "token_embd.weight")) return try a.dupe(u8, if (is35) "model.language_model.embed_tokens.weight" else "model.embed_tokens.weight");
    if (std.mem.eql(u8, name, "output_norm.weight")) return try a.dupe(u8, if (is35) "model.language_model.norm.weight" else "model.norm.weight");
    if (std.mem.eql(u8, name, "output.weight")) return try a.dupe(u8, "lm_head.weight");
    if (!std.mem.startsWith(u8, name, "blk.")) return null;
    const rest0 = name[4..];
    const dot = std.mem.indexOfScalar(u8, rest0, '.') orelse return null;
    const layer_s = rest0[0..dot];
    const rest = rest0[dot + 1 ..];
    if (!is35) {
        // Qwen3 是纯 full-attention 模型，层名前缀只有 model.layers.N。
        var out: std.Io.Writer.Allocating = .init(a);
        errdefer out.deinit();
        const w = &out.writer;
        try w.print("model.layers.{s}.", .{layer_s});
        if (std.mem.eql(u8, rest, "attn_norm.weight")) try w.writeAll("input_layernorm.weight")
        else if (std.mem.eql(u8, rest, "ffn_norm.weight")) try w.writeAll("post_attention_layernorm.weight")
        else if (std.mem.eql(u8, rest, "ffn_gate.weight")) try w.writeAll("mlp.gate_proj.weight")
        else if (std.mem.eql(u8, rest, "ffn_up.weight")) try w.writeAll("mlp.up_proj.weight")
        else if (std.mem.eql(u8, rest, "ffn_down.weight")) try w.writeAll("mlp.down_proj.weight")
        else if (std.mem.eql(u8, rest, "attn_q.weight")) try w.writeAll("self_attn.q_proj.weight")
        else if (std.mem.eql(u8, rest, "attn_k.weight")) try w.writeAll("self_attn.k_proj.weight")
        else if (std.mem.eql(u8, rest, "attn_v.weight")) try w.writeAll("self_attn.v_proj.weight")
        else if (std.mem.eql(u8, rest, "attn_output.weight")) try w.writeAll("self_attn.o_proj.weight")
        else if (std.mem.eql(u8, rest, "attn_q_norm.weight")) try w.writeAll("self_attn.q_norm.weight")
        else if (std.mem.eql(u8, rest, "attn_k_norm.weight")) try w.writeAll("self_attn.k_norm.weight")
        else return null;
        return try a.dupe(u8, out.written());
    }
    // HF 目录的 MTP/nextn 块使用顶层 `mtp.layers.0.*` 命名。
    if (std.mem.eql(u8, rest, "nextn.eh_proj.weight")) return try a.dupe(u8, "mtp.fc.weight");
    if (std.mem.eql(u8, rest, "nextn.enorm.weight")) return try a.dupe(u8, "mtp.pre_fc_norm_embedding.weight");
    if (std.mem.eql(u8, rest, "nextn.hnorm.weight")) return try a.dupe(u8, "mtp.pre_fc_norm_hidden.weight");
    if (std.mem.eql(u8, rest, "nextn.shared_head_norm.weight")) return try a.dupe(u8, "mtp.norm.weight");
    if (std.mem.startsWith(u8, rest, "nextn.")) {
        return try std.fmt.allocPrint(a, "mtp.layers.0.{s}", .{rest["nextn.".len..]});
    }
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    const li = std.fmt.parseInt(u64, layer_s, 10) catch std.math.maxInt(u64);
    if (num_layers) |nl| {
        if (li == nl) {
            try w.writeAll("mtp.layers.0.");
        } else {
            try w.print("model.language_model.layers.{s}.", .{layer_s});
        }
    } else {
        try w.print("model.language_model.layers.{s}.", .{layer_s});
    }
    if (std.mem.eql(u8, rest, "attn_norm.weight")) try w.writeAll("input_layernorm.weight")
    else if (std.mem.eql(u8, rest, "post_attention_norm.weight")) try w.writeAll("post_attention_layernorm.weight")
    else if (std.mem.eql(u8, rest, "ffn_gate.weight")) try w.writeAll("mlp.gate_proj.weight")
    else if (std.mem.eql(u8, rest, "ffn_up.weight")) try w.writeAll("mlp.up_proj.weight")
    else if (std.mem.eql(u8, rest, "ffn_down.weight")) try w.writeAll("mlp.down_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_q.weight")) try w.writeAll("self_attn.q_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_k.weight")) try w.writeAll("self_attn.k_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_v.weight")) try w.writeAll("self_attn.v_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_output.weight")) try w.writeAll("self_attn.o_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_q_norm.weight")) try w.writeAll("self_attn.q_norm.weight")
    else if (std.mem.eql(u8, rest, "attn_k_norm.weight")) try w.writeAll("self_attn.k_norm.weight")
    else if (std.mem.eql(u8, rest, "ssm_a")) try w.writeAll("linear_attn.A_log")
    else if (std.mem.eql(u8, rest, "ssm_dt.bias")) try w.writeAll("linear_attn.dt_bias")
    else if (std.mem.eql(u8, rest, "ssm_norm.weight")) try w.writeAll("linear_attn.norm.weight")
    else if (std.mem.eql(u8, rest, "ssm_conv1d.weight")) try w.writeAll("linear_attn.conv1d.weight")
    else if (std.mem.eql(u8, rest, "ssm_out.weight")) try w.writeAll("linear_attn.out_proj.weight")
    else if (std.mem.eql(u8, rest, "attn_qkv.weight")) try w.writeAll("linear_attn.in_proj_qkv.weight")
    else if (std.mem.eql(u8, rest, "attn_gate.weight")) try w.writeAll("linear_attn.in_proj_z.weight")
    else if (std.mem.eql(u8, rest, "ssm_alpha.weight")) try w.writeAll("linear_attn.in_proj_a.weight")
    else if (std.mem.eql(u8, rest, "ssm_beta.weight")) try w.writeAll("linear_attn.in_proj_b.weight")
    else return null;
    return try a.dupe(u8, out.written());
}

fn qwenNormPlusOne(hf_name: []const u8) bool {
    return std.mem.endsWith(u8, hf_name, "input_layernorm.weight") or
        std.mem.endsWith(u8, hf_name, "post_attention_layernorm.weight") or
        std.mem.endsWith(u8, hf_name, "q_norm.weight") or
        std.mem.endsWith(u8, hf_name, "k_norm.weight") or
        std.mem.endsWith(u8, hf_name, "model.language_model.norm.weight") or
        std.mem.endsWith(u8, hf_name, "mtp.pre_fc_norm_embedding.weight") or
        std.mem.endsWith(u8, hf_name, "mtp.pre_fc_norm_hidden.weight") or
        std.mem.endsWith(u8, hf_name, "mtp.norm.weight");
}

pub fn qwenTensor(a: Allocator, st: *const safetensors.FileSet, root: std.json.Value, name: []const u8, is35: bool) !?TensorView {
    const cfg = textConfig(root);
    const num_layers = cfgUint(cfg, "num_hidden_layers");
    const hf_name = (try qwenName(a, name, is35, num_layers)) orelse return null;
    const t = st.findTensor(hf_name) orelse return null;
    const tt = try sfType(t.dtype);
    const data = try st.tensorData(t);
    if (t.shape.len == 1) {
        const n: usize = @intCast(t.shape[0]);
        const out = try a.alloc(f32, n);
        widen(out, data, tt);
        if (is35) {
            if (qwenNormPlusOne(hf_name)) {
                for (out) |*v| v.* += 1.0;
            } else if (std.mem.endsWith(u8, hf_name, "A_log")) {
                for (out) |*v| v.* = -@exp(v.*);
            }
        }
        const dims = try a.alloc(u64, 1);
        dims[0] = n;
        return .{ .data = std.mem.sliceAsBytes(out), .ttype = .f32, .dims = dims };
    }
    // 矩阵：维度反转成 GGUF 顺序 [cols, rows(, planes)]。
    const dims = try a.alloc(u64, t.shape.len);
    for (0..t.shape.len) |i| dims[i] = t.shape[t.shape.len - 1 - i];
    return .{ .data = data, .ttype = tt, .dims = dims };
}

// ---------------------------------------------------------------------------
// Muse-Glimmer 1.5 HF 适配（MuseGlimmerForConditionalGeneration / muse_glimmer）
// ---------------------------------------------------------------------------

pub fn isMuseGlimmer(architecture: []const u8, model_type: ?[]const u8) bool {
    if (std.mem.startsWith(u8, architecture, "MuseGlimmer")) return true;
    if (model_type) |mt| return std.mem.startsWith(u8, mt, "muse_glimmer");
    return false;
}

pub fn museConfigUint(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) ?u64 {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "embedding_length")) return cfgUint(cfg, "hidden_size");
    if (std.mem.eql(u8, key, "block_count")) return cfgUint(cfg, "num_hidden_layers");
    if (std.mem.eql(u8, key, "attention.head_count")) return cfgUint(cfg, "num_attention_heads");
    if (std.mem.eql(u8, key, "attention.head_count_kv")) return cfgUint(cfg, "num_key_value_heads");
    if (std.mem.eql(u8, key, "attention.key_length")) return cfgUint(cfg, "head_dim");
    if (std.mem.eql(u8, key, "attention.value_length")) return cfgUint(cfg, "head_dim");
    if (std.mem.eql(u8, key, "feed_forward_length")) return cfgUint(cfg, "intermediate_size");
    if (std.mem.eql(u8, key, "context_length")) return cfgUint(cfg, "max_position_embeddings");
    if (std.mem.eql(u8, key, "vocab_size")) return cfgUint(cfg, "vocab_size");
    if (std.mem.eql(u8, key, "attention.sliding_window")) return cfgUint(cfg, "sliding_window");
    if (std.mem.eql(u8, key, "rope.dimension_count")) return cfgUint(cfg, "head_dim");
    return null;
}

pub fn museConfigFloat(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) ?f64 {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "attention.layer_norm_rms_epsilon")) return cfgFloat(cfg, "rms_norm_eps");
    if (std.mem.eql(u8, key, "attention.post_norm_epsilon")) return cfgFloat(cfg, "post_norm_eps");
    if (std.mem.eql(u8, key, "rope.freq_base")) {
        if (cfgObject(cfg, "rope_parameters")) |rp| if (cfgFloat(rp, "rope_theta")) |v| return v;
        return cfgFloat(cfg, "rope_theta");
    }
    if (std.mem.eql(u8, key, "final_logit_softcapping")) return cfgFloat(cfg, "final_logit_softcapping");
    if (std.mem.eql(u8, key, "logit_scale")) return cfgFloat(cfg, "output_multiplier");
    if (std.mem.eql(u8, key, "attention.qk_scale_factor")) return cfgFloat(cfg, "qk_scale_factor");
    return null;
}

pub fn museConfigBool(st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) ?bool {
    _ = st;
    const cfg = textConfig(root);
    if (std.mem.eql(u8, key, "tie_word_embeddings")) return cfgBool(cfg, "tie_word_embeddings");
    return null;
}

/// `attention.sliding_window_pattern`：每层 1 = sliding_attention，0 = full_attention。
pub fn museConfigUintList(a: Allocator, st: *const safetensors.FileSet, root: std.json.Value, key: []const u8) !?[]u64 {
    _ = st;
    if (std.mem.eql(u8, key, "attention.sliding_window_pattern")) {
        const cfg = textConfig(root);
        const lt = cfgArray(cfg, "layer_types") orelse return null;
        const out = try a.alloc(u64, lt.len);
        for (lt, 0..) |v, i| {
            const t = vstr(v) orelse "";
            out[i] = @intFromBool(std.mem.eql(u8, t, "sliding_attention"));
        }
        return out;
    }
    return null;
}

/// 在 HF 目录里按「可能的多模态前缀」查找：`model.language_model.X` 与 `model.X`。
fn museLookup(st: *const safetensors.FileSet, suffix: []const u8) ?*const safetensors.Tensor {
    const A = st.allocator;
    const lm = std.fmt.allocPrint(A, "model.language_model.{s}", .{suffix}) catch return null;
    if (st.findTensor(lm)) |t| return t;
    const plain = std.fmt.allocPrint(A, "model.{s}", .{suffix}) catch return null;
    if (st.findTensor(plain)) |t| return t;
    // 无 model. 前缀的变体（顶层 transformer 命名）
    return st.findTensor(suffix);
}

fn museVecF32(a: Allocator, data: []const u8, tt: gguf.TensorType, n: usize, shift: f32) !TensorView {
    const out = try a.alloc(f32, n);
    widen(out, data, tt);
    if (shift != 0) {
        for (out) |*v| v.* += shift;
    }
    const d1 = try a.alloc(u64, 1);
    d1[0] = n;
    return .{ .data = std.mem.sliceAsBytes(out), .ttype = .f32, .dims = d1 };
}

/// GGUF 逻辑张量名 → TensorView（MuseGlimmer）。
pub fn museTensor(a: Allocator, st: *const safetensors.FileSet, root: std.json.Value, name: []const u8) !?TensorView {
    const cfg = textConfig(root);
    const n_layers = cfgUint(cfg, "num_hidden_layers") orelse return null;
    const head_dim = cfgUint(cfg, "head_dim") orelse 128;
    const qk_scale: f32 = @floatCast(cfgFloat(cfg, "qk_scale_factor") orelse 1.0);

    // 顶层
    if (std.mem.eql(u8, name, "token_embd.weight")) return try museRawMatrix(a, st, "embed_tokens.weight");
    if (std.mem.eql(u8, name, "output_norm.weight")) return try museRawVec(a, st, "norm.weight", 0);
    if (std.mem.eql(u8, name, "output.weight")) {
        const t = st.findTensor("lm_head.weight") orelse return null;
        const tt = try sfType(t.dtype);
        const data = try st.tensorData(t);
        // 权重是 [vocab, hidden]（HF 顺序），逻辑 GGUF 维度 [hidden, vocab]
        const dims = try a.alloc(u64, 2);
        dims[0] = t.shape[1];
        dims[1] = t.shape[0];
        return .{ .data = data, .ttype = tt, .dims = dims };
    }

    // 层内：blk.N.<rest>
    if (!std.mem.startsWith(u8, name, "blk.")) return null;
    const rest0 = name[4..];
    const dot = std.mem.indexOfScalar(u8, rest0, '.') orelse return null;
    const layer = std.fmt.parseInt(usize, rest0[0..dot], 10) catch return null;
    if (layer >= n_layers) return null;
    const rest = rest0[dot + 1 ..];
    var lb: [256]u8 = undefined;

    if (std.mem.eql(u8, rest, "attn_norm.weight")) return try museRawVec(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.input_layernorm.weight", .{layer}), 1.0);
    if (std.mem.eql(u8, rest, "attn_post_norm.weight")) return try museRawVec(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.post_attention_layernorm.weight", .{layer}), 1.0);
    if (std.mem.eql(u8, rest, "ffn_norm.weight")) return try museRawVec(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.pre_feedforward_layernorm.weight", .{layer}), 1.0);
    if (std.mem.eql(u8, rest, "ffn_post_norm.weight")) return try museRawVec(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.post_feedforward_layernorm.weight", .{layer}), 1.0);
    if (std.mem.eql(u8, rest, "attn_q.weight") or std.mem.eql(u8, rest, "attn_k.weight")) {
        const is_q = std.mem.eql(u8, rest, "attn_q.weight");
        const raw = (try museRawMatrix(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.self_attn.{s}.weight", .{ layer, if (is_q) "q_proj" else "k_proj" }))) orelse return null;
        // HF rotate_half 布局 → llama.cpp 的 interleaved（NORM）布局，与转换脚本
        // `_unpermute_for_rope` 一致；引擎侧统一用配对 RoPE。
        const n_heads: usize = @intCast((if (is_q) cfgUint(cfg, "num_attention_heads") else cfgUint(cfg, "num_key_value_heads")) orelse return null);
        return try museUnpermuteRopeRows(a, raw, n_heads, @intCast(head_dim));
    }
    if (std.mem.eql(u8, rest, "attn_v.weight")) return try museRawMatrix(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.self_attn.v_proj.weight", .{layer}));
    if (std.mem.eql(u8, rest, "attn_output.weight")) return try museRawMatrix(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.self_attn.o_proj.weight", .{layer}));
    if (std.mem.eql(u8, rest, "attn_gate.weight")) return try museRawMatrix(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.self_attn.gate_proj.weight", .{layer}));
    if (std.mem.eql(u8, rest, "ffn_gate.weight")) return try museRawMatrix(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.mlp.gate_proj.weight", .{layer}));
    if (std.mem.eql(u8, rest, "ffn_up.weight")) return try museRawMatrix(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.mlp.up_proj.weight", .{layer}));
    if (std.mem.eql(u8, rest, "ffn_down.weight")) return try museRawMatrix(a, st, try std.fmt.bufPrint(&lb, "layers.{d}.mlp.down_proj.weight", .{layer}));
    // QK-norm：HF 用无权重 RMSNorm 再乘 qk_scale_factor；等价于常量权重
    // （q_norm = qk_scale，k_norm = 1）。
    if (std.mem.eql(u8, rest, "attn_q_norm.weight") or std.mem.eql(u8, rest, "attn_k_norm.weight")) {
        const n: usize = @intCast(head_dim);
        const out = try a.alloc(f32, n);
        const val: f32 = if (std.mem.eql(u8, rest, "attn_q_norm.weight")) qk_scale else 1.0;
        @memset(out, val);
        const d1 = try a.alloc(u64, 1);
        d1[0] = n;
        return .{ .data = std.mem.sliceAsBytes(out), .ttype = .f32, .dims = d1 };
    }
    return null;
}

/// 把 HF 的 rotate_half Q/K 行重排成 interleaved 行布局（NORM RoPE 约定）。
/// TensorView 的数据是行主序 [rows=输出维][cols=输入维]。
fn museUnpermuteRopeRows(a: Allocator, tv: TensorView, n_heads: usize, hd: usize) !TensorView {
    if (tv.dims.len < 2) return error.InvalidTensorShape;
    const cols: usize = @intCast(tv.dims[0]);
    const rows: usize = @intCast(tv.dims[1]);
    if (rows != n_heads * hd or hd % 2 != 0) return error.InvalidTensorShape;
    const elem: usize = switch (tv.ttype) {
        .f32 => 4,
        .bf16, .f16 => 2,
        else => return error.UnsupportedTensorType,
    };
    const row_bytes = cols * elem;
    if (tv.data.len != row_bytes * rows) return error.InvalidTensorShape;
    const out = try a.alloc(u8, tv.data.len);
    const half = hd / 2;
    for (0..n_heads) |h| {
        for (0..half) |j| {
            const src_lo = (h * hd + j) * row_bytes;
            const src_hi = (h * hd + j + half) * row_bytes;
            const dst_even = (h * hd + 2 * j) * row_bytes;
            const dst_odd = (h * hd + 2 * j + 1) * row_bytes;
            @memcpy(out[dst_even..][0..row_bytes], tv.data[src_lo..][0..row_bytes]);
            @memcpy(out[dst_odd..][0..row_bytes], tv.data[src_hi..][0..row_bytes]);
        }
    }
    const dims = try a.dupe(u64, tv.dims);
    return .{ .data = out, .ttype = tv.ttype, .dims = dims };
}

fn museRawMatrix(a: Allocator, st: *const safetensors.FileSet, suffix: []const u8) !?TensorView {
    const t = museLookup(st, suffix) orelse return null;
    const tt = try sfType(t.dtype);
    const data = try st.tensorData(t);
    if (t.shape.len < 2) return null;
    const dims = try a.alloc(u64, t.shape.len);
    for (0..t.shape.len) |i| dims[i] = t.shape[t.shape.len - 1 - i];
    return .{ .data = data, .ttype = tt, .dims = dims };
}

fn museRawVec(a: Allocator, st: *const safetensors.FileSet, suffix: []const u8, shift: f32) !?TensorView {
    const t = museLookup(st, suffix) orelse return null;
    const tt = try sfType(t.dtype);
    if (t.shape.len != 1) return null;
    const n: usize = @intCast(t.shape[0]);
    const data = try st.tensorData(t);
    return try museVecF32(a, data, tt, n, shift);
}
