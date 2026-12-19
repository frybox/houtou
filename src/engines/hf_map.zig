//! 将 HF safetensors 的 Qwen 系列张量名映射为 GGUF 风格名，并把 HF config
//! 字段适配为与 GGUF KV 等价的值。当前覆盖 Qwen3.5 / Qwen3（含 qwen3_5）。
//! 所有函数都只做名称与配置转换，不持有任何权重数据。
const std = @import("std");
const model_source = @import("../model_source.zig");
const gguf = @import("../gguf.zig");

/// 把 `blk.{i}.*` / `token_embd.weight` 等 GGUF 名转换成 HF 目录中的张量名。
/// 对非 Qwen3.5 架构返回 null（调用方保留原名查找）。
pub fn qwenTensorName(a: std.mem.Allocator, arch_name: []const u8, name: []const u8) !?[]u8 {
    const is_qwen35 = std.mem.eql(u8, arch_name, "qwen35") or std.mem.eql(u8, arch_name, "Qwen3_5ForConditionalGeneration");
    const is_qwen3 = std.mem.eql(u8, arch_name, "qwen3") or std.mem.eql(u8, arch_name, "Qwen3ForCausalLM");
    if (!is_qwen35 and !is_qwen3) return null;
    if (std.mem.eql(u8, name, "token_embd.weight")) return try a.dupe(u8, if (is_qwen35) "model.language_model.embed_tokens.weight" else "model.embed_tokens.weight");
    if (std.mem.eql(u8, name, "output_norm.weight")) return try a.dupe(u8, if (is_qwen35) "model.language_model.norm.weight" else "model.norm.weight");
    if (std.mem.eql(u8, name, "output.weight")) return try a.dupe(u8, "lm_head.weight");
    if (!is_qwen35) {
        // Qwen3 是纯 full-attention 模型，层名前缀只有 model.layers.N。
        if (std.mem.startsWith(u8, name, "blk.")) {
            const rest0 = name[4..];
            const dot = std.mem.indexOfScalar(u8, rest0, '.') orelse return null;
            const layer_s = rest0[0..dot];
            const rest = rest0[dot + 1 ..];
            var out: std.Io.Writer.Allocating = .init(a);
            defer out.deinit();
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
        return null;
    }
    // HF 目录的 MTP/nextn 块使用顶层 `mtp.layers.0.*` 命名。
    if (std.mem.startsWith(u8, name, "blk.")) {
        const rest0_ = name[4..];
        const dot_ = std.mem.indexOfScalar(u8, rest0_, '.') orelse return null;
        const layer_s_ = rest0_[0..dot_];
        const rest_ = rest0_[dot_ + 1 ..];
        if (std.mem.eql(u8, rest_, "nextn.eh_proj.weight")) return try a.dupe(u8, "mtp.fc.weight");
        if (std.mem.eql(u8, rest_, "nextn.enorm.weight")) return try a.dupe(u8, "mtp.pre_fc_norm_embedding.weight");
        if (std.mem.eql(u8, rest_, "nextn.hnorm.weight")) return try a.dupe(u8, "mtp.pre_fc_norm_hidden.weight");
        if (std.mem.eql(u8, rest_, "nextn.shared_head_norm.weight")) return try a.dupe(u8, "mtp.norm.weight");
        if (std.mem.startsWith(u8, rest_, "nextn.")) {
            const tail = rest_["nextn.".len..];
            var out_: std.Io.Writer.Allocating = .init(a);
            defer out_.deinit();
            const w_ = &out_.writer;
            try w_.print("mtp.layers.0.", .{});
            try w_.writeAll(tail);
            return try a.dupe(u8, out_.written());
        }
        _ = layer_s_;
    }
    if (std.mem.startsWith(u8, name, "blk.")) {
        const rest0 = name[4..];
        const dot = std.mem.indexOfScalar(u8, rest0, '.') orelse return null;
        const layer_s = rest0[0..dot];
        const rest = rest0[dot + 1 ..];
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        const w = &out.writer;
        if (std.mem.eql(u8, layer_s, "24")) {
            // HF 的 MTP 块位于顶层 `mtp.layers.0.*`；Qwen3.5 的 nextn 层紧跟在
            // num_hidden_layers 之后（该架构 0.8B/2B/4B 均为 24 层）。
            try w.writeAll("mtp.layers.0.");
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
    return null;
}

/// Qwen3.5/Qwen3 HF `config.json` -> 等价 GGUF KV 查询适配器。
/// 通过 `ConfigView` 的 `.gguf` 或 `.json` 分支，两个引擎的配置读取保持同一套调用。
pub const ConfigView = union(enum) {
    gguf: *const gguf.File,
    json: *const model_source.ModelSource.Loaded,

    pub fn getUint(self: ConfigView, key: []const u8) ?u64 {
        return switch (self) {
            .gguf => |g| g.getUint(key),
            .json => self.jsonUint(key),
        };
    }

    pub fn getFloat(self: ConfigView, key: []const u8) ?f64 {
        return switch (self) {
            .gguf => |g| g.getFloat(key),
            .json => self.jsonFloat(key),
        };
    }

    fn stripPrefix(key: []const u8) []const u8 {
        if (std.mem.startsWith(u8, key, "qwen35.")) return key[7..];
        if (std.mem.startsWith(u8, key, "qwen3.")) return key[6..];
        return key;
    }

    fn jsonUint(self: ConfigView, key: []const u8) ?u64 {
        const src = self.json;
        const k = stripPrefix(key);
        if (std.mem.eql(u8, k, "nextn_predict_layers")) return src.textUint("mtp_num_hidden_layers") orelse src.textSectionUint("mtp", "num_hidden_layers");
        if (std.mem.eql(u8, k, "block_count")) {
            // GGUF 的 block_count 含 nextn 块；HF 的 num_hidden_layers 只算主干。
            const base = src.textUint("num_hidden_layers") orelse return null;
            const mtp = src.textUint("mtp_num_hidden_layers") orelse src.textSectionUint("mtp", "num_hidden_layers") orelse 0;
            return base + mtp;
        }
        if (std.mem.eql(u8, k, "embedding_length")) return src.textUint("hidden_size");
        if (std.mem.eql(u8, k, "feed_forward_length")) return src.textUint("intermediate_size") orelse src.textUint("dense_intermediate_size");
        if (std.mem.eql(u8, k, "attention.head_count")) return src.textUint("num_attention_heads");
        if (std.mem.eql(u8, k, "attention.head_count_kv")) return src.textUint("num_key_value_heads");
        if (std.mem.eql(u8, k, "attention.key_length")) return src.textUint("head_dim");
        if (std.mem.eql(u8, k, "full_attention_interval")) return src.textUint("full_attention_interval");
        if (std.mem.eql(u8, k, "ssm.state_size")) return src.textUint("linear_value_head_dim");
        if (std.mem.eql(u8, k, "ssm.conv_kernel")) return src.textUint("linear_conv_kernel_dim");
        if (std.mem.eql(u8, k, "ssm.inner_size")) {
            const nv = src.textUint("linear_num_value_heads") orelse return null;
            const vd = src.textUint("linear_value_head_dim") orelse return null;
            return nv * vd;
        }
        if (std.mem.eql(u8, k, "ssm.group_count")) return src.textUint("linear_num_key_heads");
        if (std.mem.eql(u8, k, "rope.dimension_count")) {
            if (src.textUint("rotary_dim")) |v| return v;
            const hd = src.textUint("head_dim") orelse return null;
            // Qwen3 旋转整个 head；Qwen3.5 从 partial_rotary_factor（默认 0.25）取。
            const prf = src.textSectionFloat("rope_parameters", "partial_rotary_factor") orelse
                src.textFloat("partial_rotary_factor") orelse
                (if (std.mem.indexOf(u8, src.architecture, "Qwen3_5") != null) @as(f64, 0.25) else @as(f64, 1.0));
            return @intFromFloat(@as(f64, @floatFromInt(hd)) * prf);
        }
        if (std.mem.eql(u8, k, "rope.freq_base")) {
            if (src.textSectionFloat("rope_parameters", "rope_theta")) |v| return @intFromFloat(v);
            if (src.textFloat("rope_theta")) |v| return @intFromFloat(v);
            return null;
        }
        if (std.mem.eql(u8, k, "context_length")) return src.textUint("max_position_embeddings");
        if (std.mem.eql(u8, k, "attention.indexer.top_k")) return src.textUint("indexer_budget");
        // Qwen3.5 的 mlp 宽度在 GGUF 是 feed_forward_length；HF 没有这一字段时用 intermediate_size。
        return null;
    }

    fn jsonFloat(self: ConfigView, key: []const u8) ?f64 {
        const src = self.json;
        const k = stripPrefix(key);
        if (std.mem.eql(u8, k, "attention.layer_norm_rms_epsilon")) return src.textFloat("rms_norm_eps");
        if (std.mem.eql(u8, k, "rope.freq_base")) {
            if (src.textSectionFloat("rope_parameters", "rope_theta")) |v| return v;
            return src.textFloat("rope_theta");
        }
        if (std.mem.eql(u8, k, "attention.layer_norm_epsilon")) return src.textFloat("rms_norm_eps");
        return null;
    }

    /// rope 分段 `[11,11,10,0]` 来自 HF `rope_parameters.mrope_section`。
    pub fn ropeSections(self: ConfigView) ?[4]u32 {
        switch (self) {
            .gguf => |g| {
                const v = g.findKey("qwen35.rope.dimension_sections") orelse return null;
                if (v.* != .array) return null;
                var out: [4]u32 = .{ 0, 0, 0, 0 };
                var r = gguf.arrayReader(g, v.array);
                for (0..@min(v.array.count, 4)) |i| out[i] = @intCast(gguf.arrayElemU64(&r, v.array.element_type) catch return null);
                return out;
            },
            .json => |src| {
                const tc = model_source.textConfig(src.source.safetensors_dir.config);
                if (tc != .object) return null;
                const params = tc.object.get("rope_parameters") orelse return null;
                if (params != .object) return null;
                const arr_v = params.object.get("mrope_section") orelse return null;
                if (arr_v != .array or arr_v.array.items.len == 0) return null;
                var out: [4]u32 = .{ 0, 0, 0, 0 };
                for (0..@min(arr_v.array.items.len, 4)) |i| out[i] = @intCast(arr_v.array.items[i].integer);
                return out;
            },
        }
    }
};

/// 把一次 load 中的 GGUF 风格名字解析为实际张量名：safetensors 目录下按 HF 命名映射，
/// GGUF 下原样返回。返回 arena 分配的新名字，调用方无需释放。
pub fn resolveTensorName(a: std.mem.Allocator, source: *const model_source.ModelSource.Loaded, name: []const u8) ![]const u8 {
    if (source.source == .gguf) return name;
    if (try qwenTensorName(a, source.architecture, name)) |mapped| return mapped;
    return name;
}

/// Qwen3.5 HF 目录里 embedding 直接叫 embed_tokens.weight，norm 叫 norm.weight；
/// 引擎的 GGUF 名经此映射。
pub fn textModelNormName(source: *const model_source.ModelSource.Loaded) []const u8 {
    return if (source.source == .gguf) "output_norm.weight" else "model.language_model.norm.weight";
}

pub fn textModelEmbedName(source: *const model_source.ModelSource.Loaded) []const u8 {
    return if (source.source == .gguf) "token_embd.weight" else "model.language_model.embed_tokens.weight";
}

pub fn textModelHeadName(source: *const model_source.ModelSource.Loaded) []const u8 {
    return if (source.source == .gguf) "output.weight" else "lm_head.weight";
}


/// Qwen4exp → safetensors HF 命名映射。与 qwenTensorName 分离：qwen4 的层名前缀是
/// `model.language_model.layers.N.`，线性注意力/自注意力/超连接/专家的名字
/// 与 GGUF 的名字（blk.N.hc_attn_* 等）差异较大。
pub fn qwen4TensorName(a: std.mem.Allocator, name: []const u8) !?[]u8 {
    if (std.mem.eql(u8, name, "token_embd.weight")) return try a.dupe(u8, "model.language_model.embed_tokens.weight");
    if (std.mem.eql(u8, name, "output_norm.weight")) return try a.dupe(u8, "model.language_model.norm.weight");
    if (std.mem.eql(u8, name, "output.weight")) return try a.dupe(u8, "lm_head.weight");
    if (std.mem.eql(u8, name, "output_hc_norm.weight")) return try a.dupe(u8, "model.language_model.hyper_connection_mixer.hc_norm.weight");
    if (std.mem.eql(u8, name, "output_hc_down.weight")) return try a.dupe(u8, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    if (std.mem.eql(u8, name, "output_hc_up.weight")) return try a.dupe(u8, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    if (std.mem.startsWith(u8, name, "blk.")) {
        const rest0 = name[4..];
        const dot = std.mem.indexOfScalar(u8, rest0, '.') orelse return null;
        const layer_s = rest0[0..dot];
        const rest = rest0[dot + 1 ..];
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        const w = &out.writer;
        const is_mtp = std.mem.startsWith(u8, rest, "nextn.");
        if (is_mtp) {
            const tail = rest["nextn.".len..];
            // HF 的 MTP 用两个投影 fc_embedding / fc_hidden 代替 GGUF 的 eh_proj。
            if (std.mem.eql(u8, tail, "eh_proj.weight")) {
                return null; // 由 Loader 单独拼接 eh_proj
            } else if (std.mem.eql(u8, tail, "hc_head_norm.weight")) {
                try w.writeAll("mtp.hyper_connection_mixer.hc_norm.weight");
            } else if (std.mem.eql(u8, tail, "hc_head_down.weight")) {
                try w.writeAll("mtp.hyper_connection_mixer.input_mix_weight_down.weight");
            } else if (std.mem.eql(u8, tail, "hc_head_up.weight")) {
                try w.writeAll("mtp.hyper_connection_mixer.input_mix_weight_up.weight");
            } else if (std.mem.eql(u8, tail, "enorm.weight")) {
                try w.writeAll("mtp.pre_fc_norm_embedding.weight");
            } else if (std.mem.eql(u8, tail, "hnorm.weight")) {
                try w.writeAll("mtp.pre_fc_norm_hidden.weight");
            } else {
                try w.writeAll("mtp.layers.0.");
                try w.writeAll(tail);
            }
        } else {
            try w.print("model.language_model.layers.{s}.", .{layer_s});
            if (std.mem.eql(u8, rest, "hc_attn_norm.weight")) try w.writeAll("attn_hyper_connection.hc_norm.weight")
            else if (std.mem.eql(u8, rest, "hc_attn_up.weight")) try w.writeAll("attn_hyper_connection.input_mix_weight_up.weight")
            else if (std.mem.eql(u8, rest, "hc_attn_down_inject.weight")) try w.writeAll("attn_hyper_connection.input_mix_weight_down.weight") // + block_inject 合并，见 Loader
            else if (std.mem.eql(u8, rest, "hc_attn_inject.weight")) try w.writeAll("attn_hyper_connection.block_inject_weight.weight")
            else if (std.mem.eql(u8, rest, "hc_ffn_norm.weight")) try w.writeAll("mlp_hyper_connection.hc_norm.weight")
            else if (std.mem.eql(u8, rest, "hc_ffn_up.weight")) try w.writeAll("mlp_hyper_connection.input_mix_weight_up.weight")
            else if (std.mem.eql(u8, rest, "hc_ffn_down_inject.weight")) try w.writeAll("mlp_hyper_connection.input_mix_weight_down.weight")
            else if (std.mem.eql(u8, rest, "hc_ffn_inject.weight")) try w.writeAll("mlp_hyper_connection.block_inject_weight.weight")
            else if (std.mem.eql(u8, rest, "ffn_gate_inp.weight")) try w.writeAll("mlp.gate.weight")
            else if (std.mem.eql(u8, rest, "ffn_gate_inp_shexp.weight")) try w.writeAll("mlp.shared_expert_gate.weight")
            else if (std.mem.eql(u8, rest, "ffn_gate_shexp.weight")) try w.writeAll("mlp.shared_expert.gate_proj.weight")
            else if (std.mem.eql(u8, rest, "ffn_up_shexp.weight")) try w.writeAll("mlp.shared_expert.up_proj.weight")
            else if (std.mem.eql(u8, rest, "ffn_down_shexp.weight")) try w.writeAll("mlp.shared_expert.down_proj.weight")
            else if (std.mem.eql(u8, rest, "ffn_gate_up_exps.weight")) try w.writeAll("mlp.experts.gate_up_proj")
            else if (std.mem.eql(u8, rest, "ffn_gate_exps.weight") or std.mem.eql(u8, rest, "ffn_up_exps.weight")) { return null; } // 由 Loader 从 gate_up_proj 拆分
            else if (std.mem.eql(u8, rest, "ffn_down_exps.weight")) try w.writeAll("mlp.experts.down_proj")
            else if (std.mem.eql(u8, rest, "attn_qkv_gate.weight")) try w.writeAll("linear_attn.in_proj_qkv.weight")
            else if (std.mem.eql(u8, rest, "ssm_beta_alpha.weight")) { return null; } // pair() 拆成 ssm_beta + ssm_alpha
            else if (std.mem.eql(u8, rest, "ssm_beta.weight")) try w.writeAll("linear_attn.in_proj_b.weight")
            else if (std.mem.eql(u8, rest, "ssm_alpha.weight")) try w.writeAll("linear_attn.in_proj_a.weight")
            else if (std.mem.eql(u8, rest, "ssm_out.weight")) try w.writeAll("linear_attn.out_proj.weight")
            else if (std.mem.eql(u8, rest, "ssm_conv1d.weight")) try w.writeAll("linear_attn.conv1d.weight")
            else if (std.mem.eql(u8, rest, "ssm_dt.bias")) try w.writeAll("linear_attn.dt_bias")
            else if (std.mem.eql(u8, rest, "ssm_a")) try w.writeAll("linear_attn.A_log")
            else if (std.mem.eql(u8, rest, "ssm_norm.weight")) try w.writeAll("linear_attn.norm.weight")
            else if (std.mem.eql(u8, rest, "attn_q.weight")) try w.writeAll("self_attn.q_proj.weight")
            else if (std.mem.eql(u8, rest, "attn_k.weight")) try w.writeAll("self_attn.k_proj.weight")
            else if (std.mem.eql(u8, rest, "attn_v.weight")) try w.writeAll("self_attn.v_proj.weight")
            else if (std.mem.eql(u8, rest, "attn_output.weight")) try w.writeAll("self_attn.o_proj.weight")
            else if (std.mem.eql(u8, rest, "attn_q_norm.weight")) try w.writeAll("self_attn.q_norm.weight")
            else if (std.mem.eql(u8, rest, "attn_k_norm.weight")) try w.writeAll("self_attn.k_norm.weight")
            else if (std.mem.eql(u8, rest, "indexer.q_proj.weight") or std.mem.eql(u8, rest, "indexer.k_proj.weight")) { return null; } // 由 Loader 从 index_qk_proj 拆分
            else if (std.mem.eql(u8, rest, "indexer.q_norm.weight")) try w.writeAll("self_attn.indexer.q_layernorm.weight")
            else if (std.mem.eql(u8, rest, "indexer.k_norm.weight")) try w.writeAll("self_attn.indexer.k_layernorm.weight")
            else if (std.mem.eql(u8, rest, "ple_key.weight")) try w.writeAll("ple.key_proj.weight")
            else if (std.mem.eql(u8, rest, "ple_value.weight")) try w.writeAll("ple.value_proj.weight")
            else if (std.mem.eql(u8, rest, "ple_norm_key.weight")) try w.writeAll("ple.norm_key.weight")
            else if (std.mem.eql(u8, rest, "ple_norm_query.weight")) try w.writeAll("ple.norm_query.weight")
            else if (std.mem.eql(u8, rest, "ple_norm_conv.weight")) try w.writeAll("ple.norm_conv.weight")
            else if (std.mem.eql(u8, rest, "ple_conv1d.weight")) try w.writeAll("ple.conv1d.weight")
            else return null;
        }
        return try a.dupe(u8, out.written());
    }
    return null;
}
