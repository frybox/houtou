//! 根据 GGUF 声明的架构加载模型，并统一管理推理期间的模型生命周期。
const std = @import("std");
const gguf = @import("gguf.zig");
const model_source = @import("model_source.zig");
const backend = @import("backend.zig");
const qwen3 = @import("engines/qwen3.zig");
const qwen35 = @import("engines/qwen35.zig");
const inkling = @import("engines/inkling2_loop.zig");
const deepseek41 = @import("engines/deepseek41.zig");
const muse_glimmer = @import("engines/muse_glimmer.zig");
const common = @import("engines/common.zig");
pub const Sampler = @import("sampler.zig").Sampler;
pub const Architecture = enum { qwen3, qwen35, qwen4exp, inkling2_loop, deepseek41, muse_glimmer };

pub const Probe = union(enum) { known: Architecture, unknown: []const u8 };

fn architectureFromName(name: []const u8) ?Architecture {
    if (std.meta.stringToEnum(Architecture, name)) |arch| return arch;
    // HF `config.json` 写的是 Python 类名，而不是 GGUF 的短名。
    if (std.mem.eql(u8, name, "Qwen4MoeForConditionalGeneration") or std.mem.eql(u8, name, "Qwen4MoEForConditionalGeneration") or std.mem.eql(u8, name, "qwen4_moe")) return .qwen4exp;
    if (std.mem.eql(u8, name, "Qwen3ForCausalLM") or std.mem.eql(u8, name, "qwen3")) return .qwen3;
    if (std.mem.eql(u8, name, "Qwen35ForConditionalGeneration") or std.mem.eql(u8, name, "Qwen3_5ForConditionalGeneration") or std.mem.eql(u8, name, "qwen3_5") or std.mem.eql(u8, name, "qwen3_5_text")) return .qwen35;
    if (std.mem.eql(u8, name, "DeepseekV41ForCausalLM") or std.mem.eql(u8, name, "deepseek41")) return .deepseek41;
    if (std.mem.eql(u8, name, "Inkling2LoopForConditionalGeneration")) return .inkling2_loop;
    if (std.mem.eql(u8, name, "MuseGlimmerForConditionalGeneration") or std.mem.eql(u8, name, "muse-glimmer") or std.mem.eql(u8, name, "muse_glimmer")) return .muse_glimmer;
    return null;
}

/// 从统一模型源探测架构。支持 GGUF 文件和 safetensors 目录（HF config.json /
/// Mistral params.json）；映射在返回前释放，未知名称复制到 arena。
pub fn probe(arena: std.mem.Allocator, io: std.Io, path: []const u8) !Probe {
    var scratch = std.heap.ArenaAllocator.init(arena);
    defer scratch.deinit();
    var loaded = model_source.load(scratch.allocator(), io, path) catch |err| {
        if (err == error.UnsupportedModel and path.len > 0) {
            // 旧行为：GGUF 文件缺少 architecture 时返回 MissingArchitecture；
            // 其它文件格式错误仍保留原始错误名。
            return error.UnsupportedModel;
        }
        return err;
    };
    defer loaded.source.deinit(io);
    const name = loaded.architecture;
    if (architectureFromName(name)) |arch| return .{ .known = arch };
    return .{ .unknown = try arena.dupe(u8, name) };
}

pub fn probeArch(arena: std.mem.Allocator, io: std.Io, path: []const u8) !Probe {
    return probe(arena, io, path);
}

pub const Options = struct {
    context_size: ?u32 = null,
    threads: usize = 0,
    backend_kind: backend.Kind = .cpu,
    max_vram: ?usize = null,
    /// 关闭多卡流水线（单卡路径）；对应 `--no-stage`。
    no_stage: bool = false,
    /// 预填充批宽上限（token 数，1..32768）；对应 `--batch-k`，null 按引擎默认。
    batch_k: ?usize = null,
    kv_type: backend.KvType = .f16,
    sampling: Sampler.Config = .{ .seed = 12345 },
    mtp: bool = false,
    draft_path: ?[]const u8 = null,
    draft_max: ?usize = null,
    /// 可选的 LoRA adapter GGUF 路径（当前仅 qwen35 支持）。
    adapter_path: ?[]const u8 = null,
};

pub const Engine = union(Architecture) {
    qwen3: qwen3.Engine,
    qwen35: qwen35.Engine,
    qwen4exp: @import("engines/qwen4exp.zig").Engine,
    inkling2_loop: inkling.Engine,
    deepseek41: deepseek41.Engine,
    muse_glimmer: muse_glimmer.Engine,

    // Qwen3.5 在加载时登记回调，因此始终在调用者提供的最终地址上初始化。
    pub fn load(self: *Engine, arch: Architecture, arena: std.mem.Allocator, io: std.Io, path: []const u8, opts: Options) !void {
        if (opts.max_vram != null and (arch != .qwen4exp or opts.backend_kind != .cuda or !backend.cuda_built)) return error.UnsupportedVramLimit;
        if (opts.no_stage and arch != .qwen4exp) return error.UnsupportedOption;
        if (opts.batch_k) |bk| if (arch != .qwen4exp or bk == 0 or bk > 32768) return error.UnsupportedOption;
        if (opts.draft_max != null and opts.draft_path == null) return error.DraftPathRequired;
        if (opts.draft_path != null and arch != .inkling2_loop and arch != .muse_glimmer) return error.UnsupportedDraftArchitecture;
        switch (arch) {
            .qwen3 => self.* = .{ .qwen3 = try qwen3.Engine.load(arena, path, io, opts.threads, opts.backend_kind, .f16, qwen3.Engine.max_seq) },
            .qwen35 => {
                self.* = .{ .qwen35 = undefined };
                try self.qwen35.load(arena, path, io, opts.threads, opts.backend_kind, opts.kv_type, opts.mtp, opts.context_size);
            },
            .qwen4exp => {
                self.* = .{ .qwen4exp = undefined };
                try self.qwen4exp.loadWithVram(arena, path, io, opts.threads, opts.backend_kind, opts.kv_type, opts.mtp, opts.max_vram, opts.context_size, opts.no_stage, opts.batch_k);
                errdefer self.qwen4exp.deinit();
            },
            .inkling2_loop => {
                if (opts.mtp) return error.UnsupportedOption;
                self.* = .{ .inkling2_loop = undefined };
                try self.inkling2_loop.load(arena, path, io, opts.threads, opts.backend_kind, opts.kv_type, opts.context_size);
                errdefer self.inkling2_loop.deinit();
                if (opts.draft_path) |draft| try self.inkling2_loop.loadDraft(draft, opts.threads);
                if (opts.draft_max) |limit| self.inkling2_loop.draft_max = limit;
            },
            .deepseek41 => {
                if (opts.mtp) return error.UnsupportedOption;
                self.* = .{ .deepseek41 = undefined };
                try self.deepseek41.load(arena, path, io, opts.threads, opts.backend_kind, opts.kv_type, opts.context_size);
                errdefer self.deepseek41.deinit();
            },
            .muse_glimmer => {
                if (opts.mtp) return error.UnsupportedOption;
                self.* = .{ .muse_glimmer = undefined };
                try self.muse_glimmer.load(arena, path, io, opts.threads, opts.backend_kind, opts.kv_type, opts.context_size);
                errdefer self.muse_glimmer.deinit();
                if (opts.draft_path) |draft| try self.muse_glimmer.loadDraft(draft, opts.threads);
                if (opts.draft_max) |limit| self.muse_glimmer.draft_max = limit;
            },
        }
        switch (self.*) {
            inline else => |*e| e.sampler = Sampler.init(opts.sampling),
        }
        if (opts.adapter_path) |adapter_path| {
            switch (self.*) {
                .qwen35 => |*e| e.attachAdapterFile(io, adapter_path) catch |err| {
                    e.deinit();
                    return err;
                },
                else => {
                    self.deinit();
                    return error.UnsupportedAdapterArchitecture;
                },
            }
        }
    }

    /// GGUF 元数据（safetensors 源为 null）。所有引擎都经由 ModelSource 加载。
    pub fn metadata(self: *Engine) ?*const gguf.File {
        return switch (self.*) {
            .qwen35 => |*e| e.loaded.ggufFile(),
            .qwen3 => |*e| e.loaded.ggufFile(),
            .qwen4exp => |*e| e.loaded.ggufFile(),
            .deepseek41 => |*e| e.loaded.ggufFile(),
            .inkling2_loop => |*e| e.loaded.ggufFile(),
            .muse_glimmer => |*e| e.loaded.ggufFile(),
        };
    }

    /// 当前引擎的模型源（GGUF 或 safetensors 目录）。
    pub fn modelSource(self: *Engine) ?*const model_source.ModelSource {
        return switch (self.*) {
            .qwen35 => |*e| &e.loaded.source,
            .qwen3 => |*e| &e.loaded.source,
            .qwen4exp => |*e| &e.loaded.source,
            .deepseek41 => |*e| &e.loaded.source,
            .inkling2_loop => |*e| &e.loaded.source,
            .muse_glimmer => |*e| &e.loaded.source,
        };
    }

    /// 能提供 ModelSource 的引擎（目前是 qwen35）；其它引擎暂未迁移时返回 null。
    pub fn loadedSource(self: *Engine) ?*const model_source.ModelSource.Loaded {
        return switch (self.*) {
            .qwen35 => |*e| e.loaded,
            .qwen3 => |*e| e.loaded,
            .qwen4exp => |*e| e.loaded,
            .deepseek41 => |*e| e.loaded,
            .inkling2_loop => |*e| e.loaded,
            .muse_glimmer => |*e| e.loaded,
        };
    }

    pub fn modelName(self: *Engine) []const u8 {
        return switch (self.*) {
            .qwen35 => |*e| if (e.loaded.name.len > 0) e.loaded.name else "",
            .qwen3 => |*e| if (e.loaded.name.len > 0) e.loaded.name else "",
            .qwen4exp => |*e| if (e.loaded.name.len > 0) e.loaded.name else "",
            .deepseek41 => |*e| if (e.loaded.name.len > 0) e.loaded.name else "",
            .inkling2_loop => |*e| if (e.loaded.name.len > 0) e.loaded.name else "",
            .muse_glimmer => |*e| if (e.loaded.name.len > 0) e.loaded.name else "",
        };
    }

    pub fn chatTemplate(self: *Engine) ?[]const u8 {
        return switch (self.*) {
            .qwen35 => |*e| e.loaded.chat_template,
            .qwen3 => |*e| e.loaded.chat_template,
            .qwen4exp => |*e| e.loaded.chat_template,
            .deepseek41 => |*e| e.loaded.chat_template,
            .inkling2_loop => |*e| e.loaded.chat_template,
            .muse_glimmer => |*e| e.loaded.chat_template,
        };
    }

    pub fn archName(self: *Engine) []const u8 {
        return switch (self.*) {
            .qwen35 => |*e| e.loaded.architecture,
            .qwen3 => |*e| e.loaded.architecture,
            .qwen4exp => |*e| e.loaded.architecture,
            .deepseek41 => |*e| e.loaded.architecture,
            .inkling2_loop => |*e| e.loaded.architecture,
            .muse_glimmer => |*e| e.loaded.architecture,
        };
    }

    pub fn generate(self: *Engine, a: std.mem.Allocator, prompt: []const u32, n: usize, on_token: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, diagnostics: ?*std.Io.Writer) !common.GenResult {
        return switch (self.*) {
            .qwen3 => |*e| common.generate(e.driver(), a, e.io, prompt, n, on_token, ctx),
            .qwen35 => |*e| e.generateConfigured(a, prompt, n, on_token, ctx, diagnostics),
            inline .qwen4exp, .inkling2_loop, .deepseek41, .muse_glimmer => |*e| e.generate(a, prompt, n, on_token, ctx),
        };
    }

    /// 交互式 TUI 用：支持通过 `halt` 提前结束生成（Ctrl+C/滚动取消）。
    pub fn generateWithHalt(self: *Engine, a: std.mem.Allocator, prompt: []const u32, n: usize, on_token: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !common.GenResult {
        return switch (self.*) {
            .qwen3 => |*e| common.generateUntil(e.driver(), a, e.io, prompt, n, on_token, ctx, halt),
            .qwen35 => |*e| e.generateRows(a, prompt, &.{}, 0, n, on_token, ctx, halt),
            inline .qwen4exp, .inkling2_loop, .deepseek41, .muse_glimmer => |*e| e.generateRows(a, prompt, &.{}, 0, n, on_token, ctx, halt),
        };
    }

    /// 当前引擎实际可用的上下文 token 上限。
    pub fn maxContext(self: *Engine) usize {
        return switch (self.*) {
            .qwen3 => qwen3.Engine.max_seq,
            .qwen35 => |*e| e.limit,
            inline .qwen4exp, .inkling2_loop, .deepseek41, .muse_glimmer => |*e| e.limit,
        };
    }

    /// 交互中修改采样参数后重置采样器。
    pub fn setSampling(self: *Engine, cfg: Sampler.Config) void {
        switch (self.*) {
            inline else => |*e| e.sampler = Sampler.init(cfg),
        }
    }

    pub fn deinit(self: *Engine) void {
        switch (self.*) {
            inline else => |*e| e.deinit(),
        }
    }
};

test "从 GGUF 元数据选择架构，未知名称在解除映射后仍可读" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "qwen3", "qwen35", "qwen4exp", "inkling2_loop", "deepseek41", "muse_glimmer", "other" }) |name| {
        var data: std.Io.Writer.Allocating = .init(a);
        defer data.deinit();
        const w = &data.writer;
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 0, .little);
        try w.writeInt(u64, 1, .little);
        const key = "general.architecture";
        try w.writeInt(u64, key.len, .little);
        try w.writeAll(key);
        try w.writeInt(u32, 8, .little);
        try w.writeInt(u64, name.len, .little);
        try w.writeAll(name);
        try w.splatByteAll(0, std.mem.alignForward(usize, w.end, 32) - w.end);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = data.written() });
        const path = try tmp.dir.realPathFileAlloc(io, "model.gguf", a);
        defer a.free(path);
        const result = try probeArch(a, io, path);
        switch (result) {
            .known => |arch| try std.testing.expectEqualStrings(name, @tagName(arch)),
            .unknown => |unknown| {
                defer a.free(unknown);
                try std.testing.expectEqualStrings("other", name);
                try std.testing.expectEqualStrings(name, unknown);
            },
        }
    }
}
