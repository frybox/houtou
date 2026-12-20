const std = @import("std");
const Io = std.Io;
const houtou = @import("houtou");
const chat = @import("chat_template.zig");
const spec = @import("qwen35_spec.zig");

const StreamCtx = struct {
    out: *Io.Writer,
    tok: *const houtou.tokenizer.Tokenizer,
    arena: std.mem.Allocator,

    fn onToken(ctx: ?*anyopaque, token: u32) void {
        const self: *StreamCtx = @ptrCast(@alignCast(ctx orelse return));
        if (houtou.pool.stat_on) {
            const s = houtou.pool.snapshot();
            houtou.pool.reset();
            std.debug.print("STATS tok={d} k256={d} k32={d} ksc={d} kq8={d} kf32={d} total={d}\n", .{
                token, s.k256, s.k32, s.ksc, s.kq8, s.kf32, s.k256 + s.k32 + s.ksc + s.kq8 + s.kf32,
            });
        }
        const piece = self.tok.decode(self.arena, &.{token}) catch null;
        if (piece) |s| {
            if (s.len > 0) {
                self.out.print("{s}", .{s}) catch {};
            } else {
                self.out.print("[{d}]", .{token}) catch {};
            }
        } else {
            // 无法解码时仍显示词元编号。
            self.out.print("[{d}]", .{token}) catch {};
        }
        self.out.flush() catch {};
    }
};
pub const Options = struct {
    mode: enum { run, chat, serve },
    path: []const u8,
    text: []const u8,
    n_predict: usize = houtou.engines.common.default_context_limit,
    load: houtou.engine.Options = .{},
    speculate: bool = true,
    timings: bool = false,
    tokens_file: ?[]const u8 = null,
    projector: ?[]const u8 = null,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    model: []const u8,
};

pub fn configure(map: *const std.process.Environ.Map) void {
    houtou.process_env.map = map;
    if (map.get("WUKONG_SIMD_TIER")) |t| houtou.engines.qwen35.Engine.setSimdTier(t);
    if (map.get("WUKONG_NO_BATCH") != null) houtou.engines.qwen35.no_batch = true;
    if (map.get("WUKONG_PROF") != null) {
        houtou.engines.qwen35.prof = true;
        houtou.backend_cpu.prof = true;
    }
    if (map.get("WUKONG_PROF_POST") != null) houtou.pool.prof_post_only = true;
    if (map.get("WUKONG_STAT") != null) houtou.pool.stat_on = true;
    houtou.engines.qwen35.cudart_debug_rollback =
        map.get("WUKONG_SPEC_RBDBG") != null;
    if (map.get("WUKONG_SPEC_FASTROLLBACK")) |v| {
        houtou.engines.qwen35.spec_fast_rollback =
            !std.mem.eql(u8, std.mem.trim(u8, v, " \t\r\n"), "0");
    }
    houtou.engines.qwen35.spec_dummy_alloc =
        map.get("WUKONG_SPEC_DUMMYALLOC") != null;
}

pub fn run(arena: std.mem.Allocator, io: Io, opts: Options, out: *Io.Writer, err_out: *Io.Writer) !void {
    const arch = switch (houtou.engine.probeArch(arena, io, opts.path) catch |err| {
        try err_out.print("error: failed to probe '{s}': {s}\n", .{ opts.path, @errorName(err) });
        return err;
    }) {
        .known => |arch| arch,
        .unknown => |name| {
            defer arena.free(name);
            try err_out.print("error: '{s}' declares unsupported architecture = \"{s}\"\n", .{ opts.path, name });
            return error.UnsupportedArchitecture;
        },
    };
    if (arch == .qwen3 and opts.mode != .run) {
        try err_out.writeAll("chat: structured generation supports qwen35, qwen4exp, inkling2_loop, deepseek41 and muse_glimmer\n");
        return error.UnsupportedArchitecture;
    }
    if (arch == .qwen4exp and opts.projector != null) return error.UnsupportedImageInput;
    if (opts.load.max_vram != null and (arch != .qwen4exp or opts.load.backend_kind != .cuda or !houtou.backend.cuda_built)) {
        try err_out.writeAll("error: --max-vram requires Qwen4exp with the CUDA backend\n");
        return error.UnsupportedVramLimit;
    }
    var load = opts.load;
    load.mtp = (arch == .qwen35 or arch == .qwen4exp) and opts.speculate and !std.mem.eql(u8, houtou.process_env.get("WUKONG_SPEC_MTP") orelse "1", "0");
    if (!opts.speculate and (load.draft_path != null or load.draft_max != null)) {
        try err_out.writeAll("推测解码已关闭，无法使用 --dspark 或 --draft-max\n");
        return error.UnsupportedOption;
    }
    if (arch == .inkling2_loop) {
        if (opts.projector != null) {
            try err_out.writeAll("Inkling 不支持 --mmproj\n");
            return error.UnsupportedOption;
        }
        if (opts.speculate and load.draft_path == null) {
            load.draft_path = try std.fs.path.join(arena, &.{ std.fs.path.dirname(opts.path) orelse ".", "dspark-Inkling-2-Mini-Q8_0.gguf" });
            std.Io.Dir.cwd().access(io, load.draft_path.?, .{}) catch |err| {
                try err_out.print("无法访问草稿模型 {s} ({s})，可用 --dspark FILE 指定路径或 --no-spec 关闭推测解码\n", .{ load.draft_path.?, @errorName(err) });
                return err;
            };
        }
    }
    var engine: houtou.engine.Engine = undefined;
    engine.load(arch, arena, io, opts.path, load) catch |err| {
        try err_out.print("error: failed to load '{s}': {s}\n", .{ opts.path, @errorName(err) });
        return err;
    };
    defer engine.deinit();
    var tok = if (engine.loadedSource()) |src| try houtou.tokenizer.Tokenizer.initFromSource(arena, io, src) else try houtou.tokenizer.Tokenizer.initFromGguf(arena, engine.metadata() orelse return error.MissingTokenizerData);
    defer tok.deinit();
    if (opts.mode != .run) switch (engine) {
        .qwen3 => unreachable,
        inline else => |*e| {
            if (opts.mode == .chat) return runStructuredChat(arena, io, e, &tok, opts.text, opts.n_predict, opts.timings, out, err_out, engine.chatTemplate()) catch |err| {
                try err_out.print("chat: {s}\n", .{@errorName(err)});
                return err;
            };
            const vision = @import("../server/vision.zig");
            const encoder = if (@TypeOf(e.*) == houtou.engines.qwen35.Engine and opts.projector != null)
                try vision.Encoder.open(arena, io, opts.projector.?, opts.load.threads, e.cfg.hidden)
            else
                null;
            defer if (encoder) |v| v.close();
            return @import("../server/http.zig").serve(arena, io, e, &tok, opts.model, opts.host, opts.port, encoder) catch |err| {
                try err_out.print("serve: {s}\n", .{@errorName(err)});
                return err;
            };
        },
    };
    // token 文件用于与其他引擎逐 ID 对齐，不经过对话模板或再次分词。
    const prompt = if (opts.tokens_file) |path| prompt: {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(16 << 20));
        var ids: std.ArrayList(u32) = .empty;
        var it = std.mem.tokenizeAny(u8, data, ", \t\r\n");
        const vocab_len: u32 = @intCast(tok.vocab_size);
        while (it.next()) |item| {
            const id = std.fmt.parseInt(u32, item, 10) catch return error.InvalidTokenId;
            if (id >= vocab_len) return error.InvalidTokenId;
            try ids.append(arena, id);
        }
        if (ids.items.len == 0) return error.EmptyPrompt;
        break :prompt try ids.toOwnedSlice(arena);
    } else if (arch == .deepseek41) prompt: {
        const context = try std.json.Stringify.valueAlloc(arena, .{ .messages = .{.{ .role = "user", .content = opts.text }}, .add_generation_prompt = true, .enable_thinking = false }, .{});
        const value = try std.json.parseFromSliceLeaky(std.json.Value, arena, context, .{});
        const parts = houtou.chat_template.renderDeepseek41(arena, value) catch |err| {
            try err_out.print("chat: {s}\n", .{@errorName(err)});
            return err;
        };
        break :prompt try tok.encodeParts(arena, parts);
    } else if (arch == .muse_glimmer) prompt: {
        const context = try std.json.Stringify.valueAlloc(arena, .{ .messages = .{.{ .role = "user", .content = opts.text }}, .add_generation_prompt = true }, .{});
        const value = try std.json.parseFromSliceLeaky(std.json.Value, arena, context, .{});
        const bos: []const u8 = if (engine.loadedSource()) |src| (src.tokenizer_bos_token orelse "") else "";
        const parts = houtou.chat_template.renderMuse(arena, value, bos) catch |err| {
            try err_out.print("chat: {s}\n", .{@errorName(err)});
            return err;
        };
        break :prompt try tok.encodeParts(arena, parts);
    } else if (arch != .qwen3 and engine.chatTemplate() != null) prompt: {
        const context = try std.json.Stringify.valueAlloc(arena, .{ .messages = .{.{ .role = "user", .content = opts.text }}, .add_generation_prompt = true }, .{});
        var value = try std.json.parseFromSliceLeaky(std.json.Value, arena, context, .{});
        if (arch == .qwen35) try value.object.put(arena, "enable_thinking", .{ .bool = false });
        break :prompt try tok.encodeParts(arena, try chat.render(arena, engine.chatTemplate().?, value, err_out));
    } else if (arch == .inkling2_loop) return error.MissingChatTemplate else try tok.encode(arena, try houtou.tokenizer.Tokenizer.renderChatTurn(arena, opts.text, false));
    if (arch != .inkling2_loop) try out.print("[prompt: {d} tokens]\n", .{prompt.len});
    switch (engine) {
        .qwen3 => |*e| {
            try out.print(
                "[qwen3: layers={d} hidden={d} heads={d}/{d} hd={d} rotary={d} ff={d}]\n",
                .{ e.cfg.n_layers, e.cfg.hidden, e.cfg.n_heads, e.cfg.n_kv_heads, e.cfg.head_dim, e.cfg.rotary_dim, e.cfg.n_ff },
            );
            try out.flush();
        },
        .qwen35 => |*e| {
            try spec.check(e, arena, prompt, out, err_out);
            try out.writeAll("Output: ");
        },
        .qwen4exp, .inkling2_loop, .deepseek41, .muse_glimmer => {},
    }
    try out.flush();
    var stream = StreamCtx{ .out = out, .tok = &tok, .arena = arena };
    const res = engine.generate(arena, prompt, opts.n_predict, StreamCtx.onToken, &stream, out) catch |err| {
        if (houtou.process_env.get("WUKONG_DEBUG_ERR") != null) try err_out.print("generate error: {s}\n", .{@errorName(err)});
        return err;
    };
    if (arch == .inkling2_loop) {
        try out.print("\nPrefill: {d} tokens in {d:.3} s\nGenerate: {d} tokens in {d:.3} s\n", .{ prompt.len, res.prefill_ms / 1000, res.tokens.len, res.decode_ms / 1000 });
        if (res.spec_rounds > 0) try out.print("Spec: rounds={d} proposed={d} accepted={d}\n", .{ res.spec_rounds, res.spec_proposed, res.spec_accepted });
        return;
    }
    if (arch == .qwen3) {
        if (houtou.process_env.get("WUKONG_DUMP_IDS") != null) {
            try out.print("IDS:", .{});
            for (res.tokens) |id| try out.print(" {d}", .{id});
            try out.print("\n", .{});
        }

        try out.print("\n\n-------------------\n", .{});
        try out.print("Prefill: {d} tokens in {d:.3} s\n", .{ prompt.len, res.prefill_ms / 1000.0 });
        try out.print("Generate: {d} tokens in {d:.3} s  ({d:.2} tok/s)\n", .{
            res.tokens.len,
            res.decode_ms / 1000.0,
            if (res.decode_ms > 0) @as(f64, @floatFromInt(res.tokens.len)) / (res.decode_ms / 1000.0) else 0.0,
        });
        try out.print("{s}\n", .{if (res.hit_eos)
            "Stop reason: EOS"
        else if (res.hit_context_limit)
            "Stop reason: context limit reached"
        else
            "Stop reason: max tokens reached"});
        if (res.spec_rounds > 0) {
            try out.print(
                "Spec: rounds={d} proposed={d} accepted={d} ({d:.3} per round) -> acceptance length {d:.3}\n",
                .{
                    res.spec_rounds,
                    res.spec_proposed,
                    res.spec_accepted,
                    @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_rounds)),
                    // 接受长度包含目标每轮额外生成的一个词元。
                    1.0 + @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_rounds)),
                },
            );
        }
        return;
    }
    try out.print("\n\n-------------------\n", .{});
    try printTimings(out, prompt.len, res);
    if (houtou.process_env.get("WUKONG_DUMP_IDS") != null) {
        try out.print("IDS:", .{});
        for (res.tokens) |id| try out.print(" {d}", .{id});
        try out.print("\n", .{});
    }
    if (arch == .qwen35 and houtou.engines.qwen35.prof) {
        engine.qwen35.profBackendReport();
        houtou.engines.qwen35.profReport();
        houtou.backend_cpu.profReportMatvec();
    }
    try out.flush();
}

const ChatStream = struct {
    parser: houtou.chat_output.Parser,
    tokenizer: *const houtou.tokenizer.Tokenizer,
    failure: ?anyerror = null,

    fn consume(ctx: ?*anyopaque, token: u32) void {
        const self: *ChatStream = @ptrCast(@alignCast(ctx.?));
        if (self.failure != null) return;
        self.push(token) catch |err| {
            self.failure = err;
        };
    }

    fn push(self: *ChatStream, token: u32) !void {
        try self.parser.feedToken(self.tokenizer, token);
    }
};

fn printTimings(out: *Io.Writer, input_tokens: usize, res: houtou.engines.common.GenResult) !void {
    try out.print("Prefill: {d} tokens in {d:.3} s  ({d:.2} tok/s)\n", .{
        input_tokens,
        res.prefill_ms / 1000.0,
        if (res.prefill_ms > 0) @as(f64, @floatFromInt(input_tokens)) / (res.prefill_ms / 1000.0) else 0.0,
    });
    try out.print("Generate: {d} tokens in {d:.3} s  ({d:.2} tok/s)\n", .{
        res.tokens.len,
        res.decode_ms / 1000.0,
        if (res.decode_ms > 0) @as(f64, @floatFromInt(res.tokens.len)) / (res.decode_ms / 1000.0) else 0.0,
    });
    if (res.spec_rounds > 0) {
        try out.print(
            "Spec: rounds={d} proposed={d} accepted={d}  accept-rate={d:.1}%  mean-accepted={d:.2}  [{d:.2} tokens/round]\n",
            .{
                res.spec_rounds,
                res.spec_proposed,
                res.spec_accepted,
                if (res.spec_proposed > 0) 100.0 * @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_proposed)) else 0.0,
                if (res.spec_rounds > 0) @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_rounds)) else 0.0,
                if (res.spec_rounds > 0) @as(f64, @floatFromInt(res.spec_accepted + res.spec_rounds)) / @as(f64, @floatFromInt(res.spec_rounds)) else 0.0,
            },
        );
        if (houtou.process_env.get("WUKONG_SPEC_POSSTAT") != null) {
            try out.print("Spec-pos:", .{});
            for (res.spec_pos_reached, 0..) |n, k| {
                if (n == 0) continue;
                try out.print(" acc{d}={d}", .{ k, n });
            }
            try out.print("\n", .{});
        }
    }
    try out.print("{s}\n", .{if (res.hit_eos)
        "Stop reason: EOS"
    else if (res.hit_context_limit)
        "Stop reason: context limit reached"
    else
        "Stop reason: max tokens reached"});
}

fn runStructuredChat(arena: std.mem.Allocator, io: Io, e: anytype, tok: *houtou.tokenizer.Tokenizer, path: []const u8, n_predict: usize, timings: bool, out: *Io.Writer, err_out: *Io.Writer, template_source: ?[]const u8) !void {
    const data = try Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
    var context = try std.json.parseFromSliceLeaky(std.json.Value, arena, data, .{});
    if (context != .object) return error.ExpectedChatContext;
    try context.object.put(arena, "add_generation_prompt", .{ .bool = true });
    const tools = context.object.get("tools") orelse std.json.Value.null;
    if (tools != .array and tools != .null) return error.ExpectedToolArray;
    const muse_bos: []const u8 = if (@TypeOf(e.*) == houtou.engines.muse_glimmer.Engine) (e.loaded.tokenizer_bos_token orelse "") else "";
    const parts = if (@TypeOf(e.*) == houtou.engines.deepseek41.Engine)
        try houtou.chat_template.renderDeepseek41(arena, context)
    else if (@TypeOf(e.*) == houtou.engines.muse_glimmer.Engine)
        try houtou.chat_template.renderMuse(arena, context, muse_bos)
    else
        try chat.render(arena, template_source orelse return error.MissingChatTemplate, context, err_out);
    const prompt = try tok.encodeParts(arena, parts);
    const thinking = context.object.get("enable_thinking") orelse std.json.Value.null;
    var nonce: [16]u8 = undefined;
    io.random(&nonce);
    const prefix = try std.fmt.allocPrint(arena, "call_{x}", .{&nonce});
    var stream = ChatStream{ .parser = houtou.chat_output.Parser.init(arena, if (@TypeOf(e.*) == houtou.engines.inkling2_loop.Engine) .inkling else .qwen35, tools, prefix, if (@TypeOf(e.*) == houtou.engines.qwen4exp.Engine or @TypeOf(e.*) == houtou.engines.deepseek41.Engine) tok.endsInThinking(prompt) else thinking == .bool and thinking.bool), .tokenizer = tok };
    const result = try e.generate(arena, prompt, n_predict, ChatStream.consume, &stream);
    if (timings) {
        try printTimings(err_out, prompt.len, result);
        try err_out.flush();
    }
    if (stream.failure) |err| return err;
    const message = try stream.parser.finish(!result.hit_eos);
    const reason: []const u8 = if (!result.hit_eos) "length" else if (message.tool_calls.len != 0) "tool_calls" else "stop";
    try std.json.Stringify.value(.{ .message = message, .finish_reason = reason }, .{}, out);
    try out.writeByte('\n');
    try out.flush();
}
