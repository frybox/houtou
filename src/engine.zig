//! 根据 GGUF 声明的架构加载模型，并统一管理推理期间的模型生命周期。
const std = @import("std");
const gguf = @import("gguf.zig");
const backend = @import("backend.zig");
const qwen3 = @import("engines/qwen3.zig");
const qwen35 = @import("engines/qwen35.zig");
const inkling = @import("engines/inkling2_loop.zig");
const deepseek41 = @import("engines/deepseek41.zig");
const common = @import("engines/common.zig");
pub const Sampler = @import("sampler.zig").Sampler;
pub const Architecture = enum { qwen3, qwen35, qwen4exp, inkling2_loop, deepseek41 };

pub const Probe = union(enum) { known: Architecture, unknown: []const u8 };

pub fn probeArch(arena: std.mem.Allocator, io: std.Io, path: []const u8) !Probe {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.size == 0) return error.EmptyFile;
    // 探测只读 GGUF 元数据，单文件模型也可能包含很大的嵌入表。
    var mm = try file.createMemoryMap(io, .{ .len = @intCast(st.size), .populate = false, .protection = .{ .read = true } });
    defer mm.destroy(io);
    var g = try gguf.parse(arena, mm.memory);
    defer g.deinit();
    const name = g.getString("general.architecture") orelse return error.MissingArchitecture;
    if (std.meta.stringToEnum(Architecture, name)) |arch| return .{ .known = arch };
    // 映射在返回时释放，未知架构名还要交给调用方输出诊断。
    return .{ .unknown = try arena.dupe(u8, name) };
}

pub const Options = struct {
    context_size: ?u32 = null,
    threads: usize = 0,
    backend_kind: backend.Kind = .cpu,
    max_vram: ?usize = null,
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

    // Qwen3.5 在加载时登记回调，因此始终在调用者提供的最终地址上初始化。
    pub fn load(self: *Engine, arch: Architecture, arena: std.mem.Allocator, io: std.Io, path: []const u8, opts: Options) !void {
        if (opts.max_vram != null and (arch != .qwen4exp or opts.backend_kind != .cuda or !backend.cuda_built)) return error.UnsupportedVramLimit;
        if (opts.draft_max != null and opts.draft_path == null) return error.DraftPathRequired;
        if (opts.draft_path != null and arch != .inkling2_loop) return error.UnsupportedDraftArchitecture;
        switch (arch) {
            .qwen3 => self.* = .{ .qwen3 = try qwen3.Engine.load(arena, path, io, opts.threads, opts.backend_kind, .f16, qwen3.Engine.max_seq) },
            .qwen35 => {
                self.* = .{ .qwen35 = undefined };
                try self.qwen35.load(arena, path, io, opts.threads, opts.backend_kind, opts.kv_type, opts.mtp, opts.context_size);
            },
            .qwen4exp => {
                self.* = .{ .qwen4exp = undefined };
                try self.qwen4exp.loadWithVram(arena, path, io, opts.threads, opts.backend_kind, opts.kv_type, opts.mtp, opts.max_vram, opts.context_size);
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

    pub fn metadata(self: *Engine) *const gguf.File {
        return switch (self.*) {
            inline else => |*e| &e.g,
        };
    }

    pub fn generate(self: *Engine, a: std.mem.Allocator, prompt: []const u32, n: usize, on_token: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, diagnostics: ?*std.Io.Writer) !common.GenResult {
        return switch (self.*) {
            .qwen3 => |*e| common.generate(e.driver(), a, e.io, prompt, n, on_token, ctx),
            .qwen35 => |*e| e.generateConfigured(a, prompt, n, on_token, ctx, diagnostics),
            inline .qwen4exp, .inkling2_loop, .deepseek41 => |*e| e.generate(a, prompt, n, on_token, ctx),
        };
    }

    /// 交互式 TUI 用：支持通过 `halt` 提前结束生成（Ctrl+C/滚动取消）。
    pub fn generateWithHalt(self: *Engine, a: std.mem.Allocator, prompt: []const u32, n: usize, on_token: ?*const fn (?*anyopaque, u32) void, ctx: ?*anyopaque, halt: ?*const bool) !common.GenResult {
        return switch (self.*) {
            .qwen3 => |*e| common.generateUntil(e.driver(), a, e.io, prompt, n, on_token, ctx, halt),
            .qwen35 => |*e| e.generateRows(a, prompt, &.{}, 0, n, on_token, ctx, halt),
            inline .qwen4exp, .inkling2_loop, .deepseek41 => |*e| e.generateRows(a, prompt, &.{}, 0, n, on_token, ctx, halt),
        };
    }

    /// 当前引擎实际可用的上下文 token 上限。
    pub fn maxContext(self: *Engine) usize {
        return switch (self.*) {
            .qwen3 => qwen3.Engine.max_seq,
            .qwen35 => |*e| e.limit,
            inline .qwen4exp, .inkling2_loop, .deepseek41 => |*e| e.limit,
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
    for ([_][]const u8{ "qwen3", "qwen35", "qwen4exp", "inkling2_loop", "deepseek41", "other" }) |name| {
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
