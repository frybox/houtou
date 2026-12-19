//! `houtou tui <file.gguf>`：仿 Strata 监控界面的交互式对话终端。
//!
//! 结构分三层：
//!   * 终端层（raw mode、备选屏幕、尺寸探测、非阻塞按键轮询）；
//!   * 状态层（对话历史、流式输出共享缓冲、会话与性能统计、斜杠命令）；
//!   * 渲染层（`src/tui/render.zig`，纯函数，不依赖终端）。
//!
//! 模型加载与每轮生成都放在工作线程里执行：主线程负责每秒重绘旋转指示符、
//! 响应窗口缩放和 Ctrl+C 取消，避免预填充期间界面冻住。

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const houtou = @import("houtou");
const inference = @import("inference.zig");
const tui = houtou.tui;
const render = tui.render;
const grid_mod = tui.grid;
const input = tui.input;
const width = tui.width;

fn nowNs(io: Io) i96 {
    return Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
}

// ==== 终端层 ====

const Terminal = struct {
    saved: std.posix.termios,
    entered: bool = false,

    fn enter(io: Io) !Terminal {
        if (comptime builtin.os.tag == .windows) return error.UnsupportedPlatform;
        const saved = std.posix.tcgetattr(0) catch return error.NotATerminal;
        _ = std.posix.tcgetattr(1) catch return error.NotATerminal;
        var raw = saved;
        raw.lflag.ICANON = false;
        raw.lflag.ECHO = false;
        raw.lflag.ISIG = false;
        raw.lflag.IEXTEN = false;
        raw.iflag.IXON = false;
        raw.iflag.ICRNL = false;
        raw.iflag.BRKINT = false;
        raw.iflag.INPCK = false;
        raw.iflag.ISTRIP = false;
        raw.oflag.OPOST = false;
        raw.cc[@intFromEnum(std.posix.V.MIN)] = 1;
        raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;
        try std.posix.tcsetattr(0, .FLUSH, raw);
        // 备选屏幕、隐藏光标、关闭自动换行（宽字符贴边不会把画面顶上去）、开启括号粘贴与滚轮上报。
        try writeOut(io, "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?2004h\x1b[?1000h\x1b[?1006h\x1b[2J\x1b[H");
        return .{ .saved = saved, .entered = true };
    }

    fn leave(self: *Terminal, io: Io) void {
        if (!self.entered) return;
        self.entered = false;
        writeOut(io, "\x1b[?1006l\x1b[?1000l\x1b[?2004l\x1b[?7h\x1b[?25h\x1b[0m\x1b[?1049l") catch {};
        std.posix.tcsetattr(0, .FLUSH, self.saved) catch {};
    }
};

fn writeOut(io: Io, bytes: []const u8) !void {
    try std.Io.File.stdout().writeStreamingAll(io, bytes);
}

const Size = struct { w: usize, h: usize };

fn terminalSize() Size {
    if (comptime builtin.os.tag == .windows) return .{ .w = 100, .h = 30 };
    if (comptime builtin.os.tag == .linux) {
        var ws: std.posix.winsize = undefined;
        const rc = std.posix.system.ioctl(0, std.posix.T.IOCGWINSZ, @intFromPtr(&ws));
        if (rc == 0 and ws.col > 0 and ws.row > 0) {
            return .{ .w = @max(@as(usize, 20), @as(usize, ws.col)), .h = @max(@as(usize, 8), @as(usize, ws.row)) };
        }
    }
    var w: usize = 100;
    var h: usize = 30;
    if (houtou.process_env.get("COLUMNS")) |s| {
        if (std.fmt.parseInt(usize, std.mem.trim(u8, s, " \t"), 10)) |v| {
            if (v >= 20) w = v;
        } else |_| {}
    }
    if (houtou.process_env.get("LINES")) |s| {
        if (std.fmt.parseInt(usize, std.mem.trim(u8, s, " \t"), 10)) |v| {
            if (v >= 8) h = v;
        } else |_| {}
    }
    return .{ .w = w, .h = h };
}

fn detectGlyphs() render.Glyphs {
    if (houtou.process_env.get("HOUTOU_TUI_ASCII") != null) return .{ .unicode = false };
    if (houtou.process_env.get("TERM")) |t| {
        if (std.mem.eql(u8, t, "dumb")) return .{ .unicode = false };
    }
    const keys = [_][]const u8{ "LC_ALL", "LC_CTYPE", "LANG" };
    for (keys) |k| {
        if (houtou.process_env.get(k)) |loc| {
            var lower_buf: [128]u8 = undefined;
            const n = @min(loc.len, lower_buf.len);
            for (0..n) |i| lower_buf[i] = std.ascii.toLower(loc[i]);
            const lower = lower_buf[0..n];
            if (std.mem.indexOf(u8, lower, "utf-8") != null or std.mem.indexOf(u8, lower, "utf8") != null or std.mem.indexOf(u8, lower, "utf") != null) {
                return .{ .unicode = true };
            }
            return .{ .unicode = false };
        }
    }
    return .{ .unicode = true };
}

fn colorEnabled() bool {
    if (houtou.process_env.get("NO_COLOR") != null) return false;
    if (houtou.process_env.get("TERM")) |t| {
        if (std.mem.eql(u8, t, "dumb")) return false;
    }
    return true;
}

// ==== 共享进度与工作线程 ====

const Shared = struct {
    mutex: Io.Mutex = .init,
    io: Io = undefined,
    loading_done: bool = false,
    load_error: ?anyerror = null,

    phase: enum { idle, prefill, generating } = .idle,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    generated: usize = 0,
    start_ns: i96 = 0,
    first_token_ns: ?i96 = null,
    last_token_ns: ?i96 = null,
    tok_s: ?f64 = null,
    done: bool = false,
    halt: bool = false,

    fn lock(self: *Shared) void {
        self.mutex.lockUncancelable(self.io);
    }

    fn unlock(self: *Shared) void {
        self.mutex.unlock(self.io);
    }

    fn deinit(self: *Shared) void {
        self.content.deinit(std.heap.page_allocator);
        self.reasoning.deinit(std.heap.page_allocator);
    }
};

const Msg = struct {
    role: []const u8,
    content: []const u8,
};

const LoadJob = struct {
    app: *App,
    io: Io,
    opts: *const inference.Options,
    arch: houtou.engine.Architecture,
    allocator: std.mem.Allocator,
};

const TurnRun = struct {
    job: *TurnJob,
    parser: houtou.chat_output.Parser,
    parser_ok: bool = true,
    parser_error: ?anyerror = null,
    sent_content: usize = 0,
    sent_reasoning: usize = 0,
    win: [16]i96 = undefined,
    win_len: usize = 0,
    win_pos: usize = 0,
};

const TurnJob = struct {
    app: *App,
    io: Io,
    arena: std.heap.ArenaAllocator,
    prompt: []const u32,
    n_predict: usize,
    family: houtou.chat_output.Family,
    thinking_open: bool,
    shared: *Shared,

    result: ?houtou.engines.common.GenResult = null,
    gen_error: ?anyerror = null,
    parser_error: ?anyerror = null,
    finish_content: []const u8 = "",
    finish_reasoning: []const u8 = "",
    finish_tools: []const []const u8 = &.{},
    cancelled: bool = false,
    deinit_engine_after: bool = false,
};

fn validExtentFrom(bytes: []const u8, start: usize) usize {
    var i = @min(start, bytes.len);
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(b) catch return i;
        if (i + n > bytes.len) return i;
        _ = std.unicode.utf8Decode(bytes[i .. i + n]) catch return i;
        i += n;
    }
    return i;
}

fn onTokenCb(ctx: ?*anyopaque, token: u32) void {
    const tr: *TurnRun = @ptrCast(@alignCast(ctx orelse return));
    const job = tr.job;
    const now = nowNs(job.io);
    if (tr.parser_ok) {
        tr.parser.feedToken(job.app.tok_ptr, token) catch |e| {
            tr.parser_ok = false;
            tr.parser_error = e;
        };
    }

    var new_content: []const u8 = "";
    var new_reasoning: []const u8 = "";
    if (tr.parser_ok) {
        const extent = validExtentFrom(tr.parser.content.items, tr.sent_content);
        if (extent > tr.sent_content) {
            new_content = tr.parser.content.items[tr.sent_content..extent];
            tr.sent_content = extent;
        }
        const rextent = validExtentFrom(tr.parser.reasoning.items, tr.sent_reasoning);
        if (rextent > tr.sent_reasoning) {
            new_reasoning = tr.parser.reasoning.items[tr.sent_reasoning..rextent];
            tr.sent_reasoning = rextent;
        }
    } else if (job.app.tok_ptr.decode(job.arena.allocator(), &.{token})) |bytes| {
        // 解析器出错时退回原始 token 字节流，至少保证用户能看到输出。
        new_content = bytes;
    } else |_| {}

    const pa = std.heap.page_allocator;
    job.shared.lock();
    if (new_content.len > 0) job.shared.content.appendSlice(pa, new_content) catch {};
    if (new_reasoning.len > 0) job.shared.reasoning.appendSlice(pa, new_reasoning) catch {};
    job.shared.generated += 1;
    job.shared.phase = .generating;
    if (job.shared.first_token_ns == null) job.shared.first_token_ns = now;
    job.shared.last_token_ns = now;
    tr.win[tr.win_pos] = now;
    tr.win_pos = (tr.win_pos + 1) % tr.win.len;
    if (tr.win_len < tr.win.len) tr.win_len += 1;
    if (tr.win_len >= 2) {
        const oldest = if (tr.win_len < tr.win.len) tr.win[0] else tr.win[tr.win_pos];
        const dt = @as(f64, @floatFromInt(now - oldest)) / 1e9;
        if (dt > 0) job.shared.tok_s = @as(f64, @floatFromInt(tr.win_len - 1)) / dt;
    }
    job.shared.unlock();
}

fn turnThread(job: *TurnJob) void {
    const a = job.arena.allocator();
    const app = job.app;
    var tr = TurnRun{
        .job = job,
        .parser = houtou.chat_output.Parser.init(a, job.family, .null, "call_tui", job.thinking_open),
    };
    {
        job.shared.lock();
        job.shared.phase = .prefill;
        job.shared.unlock();
    }
    const res_opt = app.engine_ptr.generateWithHalt(a, job.prompt, job.n_predict, onTokenCb, &tr, &job.shared.halt);
    if (res_opt) |res| {
        job.result = res;
    } else |err| {
        job.gen_error = err;
    }
    const hit_eos = if (job.result) |res| res.hit_eos else false;

    if (tr.parser_ok) {
        if (tr.parser.finish(!hit_eos)) |msg| {
            job.finish_content = a.dupe(u8, msg.content) catch "";
            job.finish_reasoning = a.dupe(u8, msg.reasoning_content) catch "";
            if (msg.tool_calls.len > 0) {
                var tools: std.ArrayList([]const u8) = .empty;
                for (msg.tool_calls) |call| {
                    const args = std.json.Stringify.valueAlloc(a, call.function.arguments, .{}) catch continue;
                    const line = std.fmt.allocPrint(a, "{s}({s})", .{ call.function.name, args }) catch continue;
                    tools.append(a, line) catch continue;
                }
                job.finish_tools = tools.toOwnedSlice(a) catch &.{};
            }
        } else |err| {
            tr.parser_error = err;
            tr.parser_ok = false;
        }
    }
    if (!tr.parser_ok) {
        job.parser_error = tr.parser_error;
        job.shared.lock();
        const n = width.completeUtf8Len(job.shared.content.items);
        const content_copy = a.dupe(u8, job.shared.content.items[0..n]) catch "";
        const rn = width.completeUtf8Len(job.shared.reasoning.items);
        const reasoning_copy = a.dupe(u8, job.shared.reasoning.items[0..rn]) catch "";
        job.shared.unlock();
        job.finish_content = content_copy;
        job.finish_reasoning = reasoning_copy;
    }
    job.cancelled = job.shared.halt;
    job.shared.lock();
    job.shared.done = true;
    job.shared.phase = .idle;
    job.shared.unlock();
}

fn gpuLabel(allocator: std.mem.Allocator, io: Io, threads: usize) []const u8 {
    _ = io;
    if (comptime houtou.backend.cuda_built) {
        const S = struct {
            extern fn wk_gpu_name() [*:0]const u8;
            extern fn wk_gpu_cc() c_int;
        };
        const full = std.mem.span(S.wk_gpu_name());
        // 去掉厂商前缀，40 列的会话面板才能同时放下卡名与计算能力。
        var name = full;
        if (std.mem.startsWith(u8, name, "NVIDIA ")) name = name["NVIDIA ".len..];
        if (std.mem.startsWith(u8, name, "GeForce ")) name = name["GeForce ".len..];
        const cc = S.wk_gpu_cc();
        if (cc > 0) {
            return std.fmt.allocPrint(allocator, "{s} (sm_{d}{d})", .{ name, @divTrunc(cc, 100), @mod(cc, 100) }) catch "CUDA";
        }
        return allocator.dupe(u8, name) catch "CUDA";
    } else {
        _ = threads;
        return allocator.dupe(u8, "local") catch "local";
    }
}

fn loadThread(job: *LoadJob) void {
    const app = job.app;
    var err: ?anyerror = null;
    loadModel(job) catch |e| {
        err = e;
    };
    app.shared.lock();
    app.shared.loading_done = true;
    app.shared.load_error = err;
    app.shared.unlock();
}

fn engineStatsLayers(e: *houtou.engine.Engine, arch_name: []const u8) ?u64 {
    _ = arch_name;
    return switch (e.*) {
        .qwen35 => |*x| x.cfg.n_layers,
        .qwen3 => |*x| x.cfg.n_layers,
        .qwen4exp => |*x| @intCast(x.layers.len),
        .inkling2_loop => |*x| @intCast(x.layers.len),
        .deepseek41 => |*x| @intCast(x.cfg.n_layers),
        .muse_glimmer => |*x| @intCast(x.cfg.n_layers),
    };
}
fn engineStatsHidden(e: *houtou.engine.Engine, arch_name: []const u8) ?u64 {
    _ = arch_name;
    return switch (e.*) {
        .qwen35 => |*x| x.cfg.hidden,
        .qwen3 => |*x| x.cfg.hidden,
        .qwen4exp => |*x| @intCast(x.d),
        .inkling2_loop => |*x| @intCast(x.d),
        .deepseek41 => |*x| @intCast(x.cfg.dim),
        .muse_glimmer => |*x| @intCast(x.cfg.hidden),
    };
}

fn loadModel(job: *LoadJob) !void {
    const app = job.app;
    const opts = job.opts;
    const a = job.allocator;
    const io = job.io;
    const arch = job.arch;

    var load = opts.load;
    load.mtp = (arch == .qwen35 or arch == .qwen4exp) and opts.speculate and !std.mem.eql(u8, houtou.process_env.get("WUKONG_SPEC_MTP") orelse "1", "0");
    if (arch == .inkling2_loop) {
        if (opts.speculate and load.draft_path == null) {
            load.draft_path = try std.fs.path.join(a, &.{ std.fs.path.dirname(opts.path) orelse ".", "dspark-Inkling-2-Mini-Q8_0.gguf" });
            std.Io.Dir.cwd().access(io, load.draft_path.?, .{}) catch |e| return e;
        }
    }
    if (!opts.speculate and (load.draft_path != null or load.draft_max != null)) return error.UnsupportedOption;

    app.engine_storage = undefined;
    try app.engine_ptr.load(arch, a, io, opts.path, load);
    app.engine_valid = true;

    app.tok = if (app.engine_ptr.loadedSource()) |src| try houtou.tokenizer.Tokenizer.initFromSource(a, io, src) else try houtou.tokenizer.Tokenizer.initFromGguf(a, app.engine_ptr.metadata() orelse return error.MissingTokenizerData);
    app.tok_valid = true;

    app.model_path = opts.path;
    app.model_name = std.fs.path.basename(opts.path);
    if (app.engine_ptr.modelName().len > 0) app.model_name = app.engine_ptr.modelName();
    const arch_name = app.engine_ptr.archName();
    app.arch_label = switch (arch) {
        .qwen35 => if (std.mem.eql(u8, arch_name, "qwen35")) "Qwen3.5" else arch_name,
        .qwen3 => "Qwen3",
        .qwen4exp => "Qwen4exp",
        .inkling2_loop => "Inkling 2 Mini",
        .deepseek41 => "DeepSeek V4.1",
        .muse_glimmer => "Muse-Glimmer 1.5",
    };
    app.backend_label = if (opts.load.backend_kind == .cuda) "CUDA" else "CPU";
    if (opts.load.backend_kind == .cuda) {
        app.device_label = gpuLabel(a, io, opts.load.threads);
    } else {
        const threads = if (opts.load.threads == 0) 8 else opts.load.threads;
        app.device_label = try std.fmt.allocPrint(a, "{d} threads", .{threads});
    }
    app.layers = engineStatsLayers(app.engine_ptr, arch_name);
    app.hidden = engineStatsHidden(app.engine_ptr, arch_name);
    if (arch != .qwen3 and arch != .deepseek41 and arch != .muse_glimmer) {
        const source = app.engine_ptr.chatTemplate() orelse return error.MissingChatTemplate;
        var diag: houtou.chat_template.Diagnostic = .{};
        app.template = houtou.chat_template.Template.compile(a, source, &diag) catch |e| return e;
    }
    app.max_context = app.engine_ptr.maxContext();
    app.stats.context_max = app.max_context;
    app.loaded = true;
}

// ==== 应用状态 ====

const App = struct {
    allocator: std.mem.Allocator,
    io: Io,
    opts: inference.Options,
    arch: houtou.engine.Architecture,

    engine_storage: houtou.engine.Engine = undefined,
    engine_ptr: *houtou.engine.Engine = undefined,
    engine_valid: bool = false,
    tok: houtou.tokenizer.Tokenizer = undefined,
    tok_ptr: *houtou.tokenizer.Tokenizer = undefined,
    tok_valid: bool = false,
    template: ?houtou.chat_template.Template = null,
    loaded: bool = false,

    model_name: []const u8 = "",
    model_path: []const u8 = "",
    arch_label: []const u8 = "",
    backend_label: []const u8 = "",
    device_label: []const u8 = "",
    layers: ?u64 = null,
    hidden: ?u64 = null,
    max_context: usize = 4096,
    max_new_tokens: usize = 4096,

    messages: std.ArrayList(Msg) = .empty,
    entries: std.ArrayList(render.Entry) = .empty,
    system_prompt: ?[]const u8 = null,

    editor: input.LineEditor,
    key_parser: input.KeyParser,
    scroll_state: render.ScrollState = .{},
    show_help: bool = false,
    theme: render.Theme = .dark,
    glyphs: render.Glyphs = .{},
    color: bool = true,
    tick: usize = 0,

    state: render.State = .loading,
    quit: bool = false,
    dirty: bool = true,
    status_buf: [240]u8 = undefined,
    status_len: usize = 0,
    status_error: bool = false,

    sampling: render.Sampling = .{},
    stats: render.Stats = .{},
    spark: [32]?f64 = @splat(null),
    spark_len: usize = 0,
    session_start_ns: i96 = 0,
    turn_start_ns: i96 = 0,
    turn_prompt_len: usize = 0,
    last_spark_ns: i96 = 0,

    shared: Shared = .{},
    turn_job: ?*TurnJob = null,
    turn_thread: ?std.Thread = null,

    last_w: usize = 0,
    last_h: usize = 0,
    frame_arena: std.heap.ArenaAllocator = std.heap.ArenaAllocator.init(std.heap.page_allocator),

    fn init(allocator: std.mem.Allocator, io: Io, opts: inference.Options, arch: houtou.engine.Architecture) !App {
        var app = App{
            .allocator = allocator,
            .io = io,
            .opts = opts,
            .arch = arch,
            .editor = input.LineEditor.init(std.heap.page_allocator),
            .key_parser = input.KeyParser.init(std.heap.page_allocator),
            .glyphs = detectGlyphs(),
            .color = colorEnabled(),
        };
        app.shared.io = io;
        app.sampling = .{
            .temperature = opts.load.sampling.temperature,
            .top_k = opts.load.sampling.top_k,
            .top_p = opts.load.sampling.top_p,
            .seed = opts.load.sampling.seed,
        };
        app.stats.max_tokens = opts.n_predict;
        app.max_new_tokens = opts.n_predict;
        return app;
    }

    fn deinit(self: *App) void {
        if (self.turn_thread) |t| {
            // 先请求停止再等待，避免留下孤儿线程。
            self.shared.halt = true;
            t.join();
            self.turn_thread = null;
        }
        if (self.turn_job) |job| {
            if (job.result) |res| {
                // tokens 属于 job.arena，随 arena 一起释放。
                _ = res;
            }
            job.arena.deinit();
            std.heap.page_allocator.destroy(job);
            self.turn_job = null;
        }
        if (self.engine_valid) {
            self.engine_ptr.deinit();
            self.engine_valid = false;
        }
        self.tok_valid = false;
        self.frame_arena.deinit();
        self.editor.deinit();
        self.key_parser.deinit();
        self.shared.deinit();
    }

    fn setStatus(self: *App, is_error: bool, text: []const u8) void {
        const n = @min(text.len, self.status_buf.len);
        @memcpy(self.status_buf[0..n], text[0..n]);
        self.status_len = n;
        self.status_error = is_error;
        self.dirty = true;
    }

    fn clearStatus(self: *App) void {
        self.status_len = 0;
        self.status_error = false;
    }

    fn setStatusFmt(self: *App, is_error: bool, comptime fmt: []const u8, args: anytype) void {
        var buf: [240]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
        self.setStatus(is_error, s);
    }

    fn statusSlice(self: *const App) ?[]const u8 {
        if (self.status_len == 0) return null;
        return self.status_buf[0..self.status_len];
    }

    fn pushSpark(self: *App, value: ?f64) void {
        const v = value orelse return;
        if (!std.math.isFinite(v) or v <= 0) return;
        if (self.spark_len < self.spark.len) {
            self.spark[self.spark_len] = v;
            self.spark_len += 1;
        } else {
            std.mem.copyForwards(?f64, self.spark[0 .. self.spark.len - 1], self.spark[1..]);
            self.spark[self.spark.len - 1] = v;
        }
    }

    fn sparkSlice(self: *const App) []const ?f64 {
        return self.spark[0..self.spark_len];
    }

    fn applySampling(self: *App) void {
        self.engine_ptr.setSampling(.{
            .temperature = self.sampling.temperature,
            .top_k = self.sampling.top_k,
            .top_p = self.sampling.top_p,
            .seed = self.sampling.seed,
        });
    }

    fn clearConversation(self: *App) void {
        self.messages.clearRetainingCapacity();
        self.entries.clearRetainingCapacity();
        self.stats.turns = 0;
        self.stats.total_prompt = 0;
        self.stats.total_generated = 0;
        self.stats.context_used = 0;
        self.stats.turn_tokens = 0;
        self.scroll_state = .{};
        self.dirty = true;
    }

    fn addEntry(self: *App, entry: render.Entry) !void {
        try self.entries.append(self.allocator, entry);
        self.dirty = true;
    }

    fn addUserEntry(self: *App, text: []const u8) !void {
        try self.addEntry(.{ .role = .user, .content = text });
    }

    fn addNotice(self: *App, role: render.Role, text: []const u8) !void {
        try self.addEntry(.{ .role = role, .content = text, .notice = true });
    }

    fn requestHalt(self: *App) void {
        if (self.state != .prefilling and self.state != .generating) return;
        self.shared.lock();
        self.shared.halt = true;
        self.shared.unlock();
        self.setStatus(false, "stopping...");
    }

    fn refreshStateFromShared(self: *App) void {
        if (self.state != .prefilling and self.state != .generating) return;
        self.shared.lock();
        const phase = self.shared.phase;
        self.shared.unlock();
        if (phase == .generating and self.state == .prefilling) self.state = .generating;
    }

    fn pollTurn(self: *App) !void {
        const busy = self.state == .prefilling or self.state == .generating;
        if (!busy or self.turn_job == null) return;
        var done = false;
        {
            self.shared.lock();
            done = self.shared.done;
            self.shared.unlock();
        }
        if (!done) {
            // 生成期间按时间节流地向趋势图追加实时 tok/s。
            const now = nowNs(self.io);
            if (now - self.last_spark_ns > 120_000_000) {
                self.shared.lock();
                const tps = self.shared.tok_s;
                const phase = self.shared.phase;
                self.shared.unlock();
                if (phase == .generating) {
                    self.pushSpark(tps);
                    self.last_spark_ns = now;
                }
            }
            return;
        }
        if (self.turn_thread) |t| {
            t.join();
            self.turn_thread = null;
        }
        const job = self.turn_job.?;
        try self.finalizeTurn(job);
        job.arena.deinit();
        std.heap.page_allocator.destroy(job);
        self.turn_job = null;
        self.state = .idle;
        self.dirty = true;
    }

    fn finalizeTurn(self: *App, job: *TurnJob) !void {
        const a = self.allocator;
        var content = job.finish_content;
        const reasoning = job.finish_reasoning;
        if (content.len == 0 and job.gen_error != null) {
            self.shared.lock();
            const n = width.completeUtf8Len(self.shared.content.items);
            content = a.dupe(u8, self.shared.content.items[0..n]) catch "";
            self.shared.unlock();
        }
        const content_owned = try a.dupe(u8, content);
        const reasoning_owned = try a.dupe(u8, reasoning);
        var tool_lines: std.ArrayList([]const u8) = .empty;
        for (job.finish_tools) |line| try tool_lines.append(a, try a.dupe(u8, line));

        const now = nowNs(self.io);
        self.stats.elapsed_s = @as(f64, @floatFromInt(now - self.session_start_ns)) / 1e9;
        const generated = if (job.result) |res| res.tokens.len else self.shared.generated;
        const prompt_len = job.prompt.len;

        if (job.gen_error) |err| {
            try self.addNotice(.err, try std.fmt.allocPrint(a, "Generation failed: {s}", .{@errorName(err)}));
        }
        if (job.parser_error) |err| {
            try self.addNotice(.err, try std.fmt.allocPrint(a, "Output parser: {s}", .{@errorName(err)}));
        }

        var meta_buf: []const u8 = "";
        if (job.result) |res| {
            const dec_ms = res.decode_ms;
            const pre_ms = res.prefill_ms;
            const dec_tps: f64 = if (dec_ms > 0) @as(f64, @floatFromInt(generated)) * 1000.0 / dec_ms else 0;
            const pre_tps: f64 = if (pre_ms > 0) @as(f64, @floatFromInt(prompt_len)) * 1000.0 / pre_ms else 0;
            self.stats.prefill_tok_s = if (pre_ms > 0) pre_tps else null;
            self.stats.decode_tok_s = if (dec_ms > 0) dec_tps else null;
            self.stats.last_prefill_ms = if (pre_ms > 0) pre_ms else null;
            self.stats.last_decode_ms = if (dec_ms > 0 and generated > 0) dec_ms / @as(f64, @floatFromInt(generated)) else null;
            self.stats.current_tok_s = null;
            self.stats.turn_tokens = generated;
            self.stats.context_used = prompt_len + generated;
            self.stats.total_prompt += prompt_len;
            self.stats.total_generated += generated;
            if (res.spec_rounds > 0) {
                self.stats.spec_rounds = res.spec_rounds;
                self.stats.spec_proposed = res.spec_proposed;
                self.stats.spec_accepted = res.spec_accepted;
            }
            self.pushSpark(if (dec_tps > 0) dec_tps else null);

            var meta_alloc: std.Io.Writer.Allocating = .init(a);
            defer meta_alloc.deinit();
            const mw = &meta_alloc.writer;
            try mw.print("{d} tokens  {s}  {d:.1} tok/s  {s}  prefill {d:.1} tok/s  {s}  {d} ctx", .{
                generated,
                self.glyphs.dot(),
                dec_tps,
                self.glyphs.dot(),
                pre_tps,
                self.glyphs.dot(),
                prompt_len + generated,
            });
            if (res.spec_rounds > 0) try mw.print("  {s}  MTP {d}/{d}", .{ self.glyphs.dot(), res.spec_accepted, res.spec_proposed });
            if (job.cancelled) try mw.print("  {s}  stopped", .{self.glyphs.dot()});
            if (res.hit_context_limit) try mw.print("  {s}  context limit", .{self.glyphs.dot()});
            meta_buf = try a.dupe(u8, meta_alloc.written());
        } else {
            self.stats.current_tok_s = null;
            self.stats.turn_tokens = generated;
            if (generated > 0) {
                self.stats.total_generated += generated;
                self.stats.context_used = prompt_len + generated;
            }
            if (job.cancelled) meta_buf = try a.dupe(u8, "stopped");
        }
        self.stats.turns += 1;
        self.stats.max_tokens = self.max_new_tokens;

        if (content_owned.len > 0 or reasoning_owned.len > 0 or tool_lines.items.len > 0) {
            try self.addEntry(.{
                .role = .assistant,
                .content = content_owned,
                .reasoning = reasoning_owned,
                .tool_lines = try tool_lines.toOwnedSlice(a),
                .meta = if (meta_buf.len > 0) meta_buf else null,
            });
        }
        if (content_owned.len > 0) {
            try self.messages.append(a, .{ .role = "assistant", .content = content_owned });
        } else if (self.messages.items.len > 0 and std.mem.eql(u8, self.messages.items[self.messages.items.len - 1].role, "user")) {
            // 取消/失败且没有产出：撤回本轮用户消息，下一轮不会出现连续 user 消息。
            _ = self.messages.pop();
        }
        if (job.gen_error == null) {
            if (job.cancelled) {
                self.setStatus(false, "stopped");
            } else if (job.result) |res| {
                if (res.hit_context_limit) {
                    self.setStatus(false, "reached context limit");
                } else if (!res.hit_eos) {
                    self.setStatus(false, "max tokens reached");
                } else {
                    self.clearStatus();
                }
            }
        } else {
            self.setStatus(true, "generation failed");
        }
    }

    const PromptResult = struct {
        ids: []const u32,
        thinking_open: bool,
    };

    fn buildPrompt(self: *App, arena: std.mem.Allocator) !PromptResult {
        if (self.template) |tpl| {
            var array = std.json.Array.init(arena);
            if (self.system_prompt) |sys| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = "system" });
                try m.object.put(arena, "content", .{ .string = sys });
                try array.append(m);
            }
            for (self.messages.items) |msg| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = msg.role });
                try m.object.put(arena, "content", .{ .string = msg.content });
                try array.append(m);
            }
            var root: std.json.Value = .{ .object = .empty };
            try root.object.put(arena, "messages", .{ .array = array });
            try root.object.put(arena, "add_generation_prompt", .{ .bool = true });
            if (self.arch == .qwen35 or self.arch == .deepseek41) try root.object.put(arena, "enable_thinking", .{ .bool = false });
            var diag: houtou.chat_template.Diagnostic = .{};
            const parts = try tpl.render(arena, root, &diag);
            const ids = try self.tok_ptr.encodeParts(arena, parts);
            return .{ .ids = ids, .thinking_open = self.arch == .qwen4exp and self.tok_ptr.endsInThinking(ids) };
        }
        if (self.arch == .deepseek41) {
            var array = std.json.Array.init(arena);
            if (self.system_prompt) |sys| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = "system" });
                try m.object.put(arena, "content", .{ .string = sys });
                try array.append(m);
            }
            for (self.messages.items) |msg| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = msg.role });
                try m.object.put(arena, "content", .{ .string = msg.content });
                try array.append(m);
            }
            var root: std.json.Value = .{ .object = .empty };
            try root.object.put(arena, "messages", .{ .array = array });
            try root.object.put(arena, "add_generation_prompt", .{ .bool = true });
            try root.object.put(arena, "enable_thinking", .{ .bool = false });
            const parts = try houtou.chat_template.renderDeepseek41(arena, root);
            const ids = try self.tok_ptr.encodeParts(arena, parts);
            return .{ .ids = ids, .thinking_open = false };
        }
        if (self.arch == .muse_glimmer) {
            var array = std.json.Array.init(arena);
            if (self.system_prompt) |sys| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = "system" });
                try m.object.put(arena, "content", .{ .string = sys });
                try array.append(m);
            }
            for (self.messages.items) |msg| {
                var m: std.json.Value = .{ .object = .empty };
                try m.object.put(arena, "role", .{ .string = msg.role });
                try m.object.put(arena, "content", .{ .string = msg.content });
                try array.append(m);
            }
            var root: std.json.Value = .{ .object = .empty };
            try root.object.put(arena, "messages", .{ .array = array });
            try root.object.put(arena, "add_generation_prompt", .{ .bool = true });
            const bos: []const u8 = if (self.engine_ptr.loadedSource()) |src| (src.tokenizer_bos_token orelse "") else "";
            const parts = try houtou.chat_template.renderMuse(arena, root, bos);
            const ids = try self.tok_ptr.encodeParts(arena, parts);
            return .{ .ids = ids, .thinking_open = false };
        }
        // qwen3 没有 GGUF 模板：与 `Tokenizer.renderChatTurn` 一致的 Qwen 通用格式。
        var text: std.ArrayList(u8) = .empty;
        if (self.system_prompt) |sys| {
            try text.appendSlice(arena, "<|im_start|>system\n");
            try text.appendSlice(arena, sys);
            try text.appendSlice(arena, "<|im_end|>\n");
        }
        for (self.messages.items) |msg| {
            try text.appendSlice(arena, "<|im_start|>");
            try text.appendSlice(arena, msg.role);
            try text.appendSlice(arena, "\n");
            try text.appendSlice(arena, msg.content);
            try text.appendSlice(arena, "<|im_end|>\n");
        }
        try text.appendSlice(arena, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
        const ids = try self.tok_ptr.encode(arena, text.items);
        return .{ .ids = ids, .thinking_open = false };
    }

    fn removeOldestTurn(self: *App) bool {
        if (self.messages.items.len <= 1) return false;
        _ = self.messages.orderedRemove(0);
        if (self.messages.items.len > 1 and std.mem.eql(u8, self.messages.items[0].role, "assistant")) {
            _ = self.messages.orderedRemove(0);
        }
        return true;
    }

    fn handleSlash(self: *App, line: []const u8) !bool {
        const trimmed = std.mem.trim(u8, line, " \t");
        var it = std.mem.tokenizeAny(u8, trimmed, " \t");
        const cmd = it.next() orelse return true;
        const rest = std.mem.trim(u8, it.rest(), " \t");
        if (std.mem.eql(u8, cmd, "/quit") or std.mem.eql(u8, cmd, "/exit")) {
            self.quit = true;
            return true;
        }
        if (std.mem.eql(u8, cmd, "/help")) {
            self.show_help = true;
            return true;
        }
        if (std.mem.eql(u8, cmd, "/clear")) {
            self.clearConversation();
            self.setStatus(false, "new conversation");
            return true;
        }
        if (std.mem.eql(u8, cmd, "/system")) {
            if (rest.len == 0) {
                self.system_prompt = null;
                self.setStatus(false, "system prompt cleared");
            } else {
                self.system_prompt = try self.allocator.dupe(u8, rest);
                self.setStatus(false, "system prompt updated");
            }
            return true;
        }
        if (std.mem.eql(u8, cmd, "/temp")) {
            const v = std.fmt.parseFloat(f32, rest) catch {
                self.setStatus(true, "usage: /temp F  (0 = greedy)");
                return true;
            };
            if (!std.math.isFinite(v) or v < 0) {
                self.setStatus(true, "temperature must be >= 0");
                return true;
            }
            self.sampling.temperature = v;
            self.applySampling();
            self.setStatusFmt(false, "temperature = {d:.2}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/topk")) {
            const v = std.fmt.parseInt(usize, rest, 10) catch {
                self.setStatus(true, "usage: /topk N  (0 = off)");
                return true;
            };
            self.sampling.top_k = v;
            self.applySampling();
            self.setStatusFmt(false, "top-k = {d}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/topp")) {
            const v = std.fmt.parseFloat(f32, rest) catch {
                self.setStatus(true, "usage: /topp F  (0..1)");
                return true;
            };
            if (!std.math.isFinite(v)) {
                self.setStatus(true, "top-p must be a finite number");
                return true;
            }
            self.sampling.top_p = v;
            self.applySampling();
            self.setStatusFmt(false, "top-p = {d:.2}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/seed")) {
            const v = std.fmt.parseInt(u64, rest, 10) catch {
                self.setStatus(true, "usage: /seed N");
                return true;
            };
            self.sampling.seed = v;
            self.applySampling();
            self.setStatusFmt(false, "seed = {d}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/n")) {
            const v = std.fmt.parseInt(usize, rest, 10) catch {
                self.setStatus(true, "usage: /n N");
                return true;
            };
            if (v == 0) {
                self.setStatus(true, "/n must be >= 1");
                return true;
            }
            self.max_new_tokens = v;
            self.stats.max_tokens = v;
            self.setStatusFmt(false, "max new tokens = {d}", .{v});
            return true;
        }
        if (std.mem.eql(u8, cmd, "/stats")) {
            var buf: [240]u8 = undefined;
            const txt = std.fmt.bufPrint(&buf, "{d} {s}, {d} generated, ctx {d}/{d}", .{
                self.stats.turns,
                if (self.stats.turns == 1) "turn" else "turns",
                self.stats.total_generated,
                self.stats.context_used,
                self.stats.context_max,
            }) catch "";
            self.setStatus(false, txt);
            return true;
        }
        self.setStatusFmt(true, "unknown command {s} (try /help)", .{cmd});
        return true;
    }

    fn submit(self: *App) !void {
        if (self.state != .idle) return;
        const taken = try self.editor.takeAndRemember();
        defer std.heap.page_allocator.free(taken);
        const text = std.mem.trim(u8, taken, " \t\r\n");
        if (text.len == 0) return;
        if (text[0] == '/') {
            _ = try self.handleSlash(text);
            return;
        }
        const user_text = try self.allocator.dupe(u8, text);

        const job = try std.heap.page_allocator.create(TurnJob);
        job.* = .{
            .app = self,
            .io = self.io,
            .arena = std.heap.ArenaAllocator.init(std.heap.page_allocator),
            .prompt = &.{},
            .n_predict = self.max_new_tokens,
            .family = if (self.arch == .inkling2_loop) .inkling else .qwen35,
            .thinking_open = false,
            .shared = &self.shared,
        };
        errdefer {
            job.arena.deinit();
            std.heap.page_allocator.destroy(job);
        }
        const job_arena = job.arena.allocator();

        // 先把本轮用户消息放进对话，再按上下文上限必要时裁剪最早轮次。
        try self.messages.append(self.allocator, .{ .role = "user", .content = user_text });
        var prompt: PromptResult = undefined;
        var trimmed_any = false;
        while (true) {
            prompt = self.buildPrompt(job_arena) catch |err| {
                _ = self.messages.pop();
                const msg = try std.fmt.allocPrint(self.allocator, "Prompt template failed: {s}", .{@errorName(err)});
                try self.addNotice(.err, msg);
                self.setStatus(true, "prompt construction failed");
                job.arena.deinit();
                std.heap.page_allocator.destroy(job);
                return;
            };
            if (prompt.ids.len > 0 and prompt.ids.len < self.max_context) break;
            if (self.messages.items.len > 1 and self.removeOldestTurn()) {
                trimmed_any = true;
                continue;
            }
            _ = self.messages.pop();
            const msg = try std.fmt.allocPrint(self.allocator, "Prompt is {d} tokens, context holds {d}", .{ prompt.ids.len, self.max_context });
            try self.addNotice(.err, msg);
            self.setStatus(true, "prompt exceeds model context");
            job.arena.deinit();
            std.heap.page_allocator.destroy(job);
            return;
        }
        if (trimmed_any) {
            try self.addNotice(.system, try std.fmt.allocPrint(self.allocator, "Trimmed earlier turns to fit {d} tokens.", .{self.max_context}));
        }
        try self.addUserEntry(user_text);
        self.clearStatus();
        self.scroll_state = .{};
        self.show_help = false;

        job.prompt = prompt.ids;
        job.thinking_open = prompt.thinking_open;
        self.turn_prompt_len = prompt.ids.len;

        {
            self.shared.lock();
            self.shared.content.clearRetainingCapacity();
            self.shared.reasoning.clearRetainingCapacity();
            self.shared.phase = .prefill;
            self.shared.generated = 0;
            self.shared.first_token_ns = null;
            self.shared.last_token_ns = null;
            self.shared.tok_s = null;
            self.shared.done = false;
            self.shared.halt = false;
            self.turn_start_ns = nowNs(self.io);
            self.shared.start_ns = self.turn_start_ns;
            self.shared.unlock();
        }
        self.stats.turn_tokens = 0;
        self.stats.current_tok_s = null;
        self.state = .prefilling;
        self.last_spark_ns = self.turn_start_ns;
        self.dirty = true;

        self.turn_job = job;
        self.turn_thread = try std.Thread.spawn(.{}, turnThread, .{job});
    }

    fn handleKey(self: *App, key: input.Key) !void {
        self.dirty = true;
        if (self.show_help) {
            // 任意键关闭帮助浮层；F1 与 Esc 行为一致。
            self.show_help = false;
            return;
        }
        const busy = self.state == .prefilling or self.state == .generating;
        switch (key) {
            .char => |cp| try self.editor.insertCodepoint(cp),
            .enter => try self.submit(),
            .backspace => self.editor.backspace(),
            .delete => self.editor.delete(),
            .left => self.editor.left(),
            .right => self.editor.right(),
            .home, .ctrl_a => self.editor.home(),
            .end, .ctrl_e => self.editor.moveEnd(),
            .ctrl_u => self.editor.killBefore(),
            .ctrl_w => self.editor.killWordBefore(),
            .up => if (!busy) try self.editor.historyUp(),
            .down => if (!busy) try self.editor.historyDown(),
            .page_up => self.scroll_state.scroll +|= scrollPageStep(),
            .page_down => self.scroll_state.scroll -|= scrollPageStep(),
            .scroll_up => self.scroll_state.scroll +|= 3,
            .scroll_down => self.scroll_state.scroll -|= 3,
            .ctrl_l => {
                if (!busy) {
                    self.clearConversation();
                    self.setStatus(false, "new conversation");
                }
            },
            .ctrl_t => {
                self.theme = if (self.theme == .dark) .light else .dark;
            },
            .f1 => self.show_help = true,
            .escape => {
                if (busy) self.requestHalt() else self.editor.clear();
            },
            .ctrl_c => {
                if (busy) {
                    self.requestHalt();
                } else if (self.state == .idle) {
                    if (self.editor.value().len > 0) {
                        self.editor.clear();
                    } else {
                        self.quit = true;
                    }
                } else {
                    self.quit = true;
                }
            },
            .ctrl_d => {
                if (self.state == .idle and self.editor.value().len == 0) {
                    self.quit = true;
                } else {
                    self.editor.delete();
                }
            },
            .tab => try self.editor.insertCodepoint(' '),
            .paste_begin, .paste_end => {},
        }
    }

    fn buildScene(self: *App, frame: std.mem.Allocator) !render.Scene {
        self.refreshStateFromShared();
        const busy = self.state == .prefilling or self.state == .generating;
        const now = nowNs(self.io);
        var live_content: []const u8 = "";
        var live_reasoning: []const u8 = "";
        var current_tps: ?f64 = null;
        var generated: usize = 0;
        if (busy) {
            self.shared.lock();
            const cn = width.completeUtf8Len(self.shared.content.items);
            live_content = try frame.dupe(u8, self.shared.content.items[0..cn]);
            const rn = width.completeUtf8Len(self.shared.reasoning.items);
            live_reasoning = try frame.dupe(u8, self.shared.reasoning.items[0..rn]);
            current_tps = self.shared.tok_s;
            generated = self.shared.generated;
            self.shared.unlock();
        }
        var stats = self.stats;
        stats.spark = self.sparkSlice();
        stats.live_elapsed_s = if (busy or self.state == .loading) @as(f64, @floatFromInt(now - self.turn_start_ns)) / 1e9 else 0;
        stats.current_tok_s = current_tps;
        if (self.state == .generating or self.state == .prefilling) {
            stats.turn_tokens = generated;
            stats.context_used = self.turn_prompt_len + generated;
        }
        stats.elapsed_s = @as(f64, @floatFromInt(now - self.session_start_ns)) / 1e9;
        return .{
            .model_name = self.model_name,
            .model_path = self.model_path,
            .arch = self.arch_label,
            .backend = self.backend_label,
            .device = self.device_label,
            .layers = self.layers,
            .hidden = self.hidden,
            .adapter = if (self.opts.load.adapter_path) |p| std.fs.path.basename(p) else null,
            .state = self.state,
            .status = self.statusSlice(),
            .status_is_error = self.status_error,
            .sampling = self.sampling,
            .stats = stats,
            .entries = self.entries.items,
            .live_content = live_content,
            .live_reasoning = live_reasoning,
            .input = self.editor.value(),
            .cursor = self.editor.cursor,
            .scroll = self.scroll_state.scroll,
            .scroll_state = &self.scroll_state,
            .show_help = self.show_help,
            .theme = self.theme,
            .glyphs = self.glyphs,
            .color = self.color,
            .tick = self.tick,
        };
    }
};

// ==== 渲染循环 ====

fn scrollPageStep() usize {
    const h = terminalSize().h;
    return if (h > 12) h - 10 else 5;
}

fn drawFrame(app: *App) !void {
    _ = app.frame_arena.reset(.retain_capacity);
    const fa = app.frame_arena.allocator();
    const sz = terminalSize();
    var g = try grid_mod.Grid.init(fa, sz.w, sz.h);
    defer g.deinit();
    const scene = try app.buildScene(fa);
    try render.render(fa, &g, scene);
    const ansi = try g.ansiAlloc(fa, app.color);
    if (app.last_w != sz.w or app.last_h != sz.h) {
        try writeOut(app.io, "\x1b[2J");
        app.last_w = sz.w;
        app.last_h = sz.h;
    }
    try writeOut(app.io, ansi);
    // 把终端硬件光标移到输入框插入点并显示：输入法（IME）会把候选栏/预编辑
    // 放在硬件光标附近；纯 loading 画面没有输入位置时隐藏光标。
    var cursor_buf: [64]u8 = undefined;
    const cursor_seq = if (g.cursor_x != null and g.cursor_y != null)
        std.fmt.bufPrint(&cursor_buf, "\x1b[{d};{d}H\x1b[?25h", .{ g.cursor_y.? + 1, g.cursor_x.? + 1 }) catch "\x1b[?25l"
    else
        "\x1b[?25l";
    try writeOut(app.io, cursor_seq);
}

fn readKeys(app: *App, timeout_ms: i32) !void {
    var pfd = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
    const ready = std.posix.poll(&pfd, timeout_ms) catch 0;
    if (ready > 0 and (pfd[0].revents & std.posix.POLL.IN) != 0) {
        var buf: [512]u8 = undefined;
        const n = std.posix.read(0, &buf) catch 0;
        if (n == 0) {
            app.quit = true;
            return;
        }
        try app.key_parser.push(buf[0..n]);
        while (app.key_parser.next()) |key| {
            try app.handleKey(key);
            if (app.quit) return;
        }
    } else if (ready == 0) {
        if (app.key_parser.flushTimeout()) |key| {
            try app.handleKey(key);
        }
    }
}

fn printTerminalError(err_out: *Io.Writer) !void {
    try err_out.writeAll("error: `houtou tui` needs an interactive terminal on stdin and stdout\n");
    try err_out.flush();
}

pub fn run(arena: std.mem.Allocator, io: Io, opts: inference.Options, out: *Io.Writer, err_out: *Io.Writer) !void {
    _ = out;
    if (comptime builtin.os.tag == .windows) {
        try err_out.writeAll("error: `houtou tui` currently supports Linux and macOS POSIX terminals\n");
        try err_out.flush();
        return error.UnsupportedPlatform;
    }
    const arch = switch (houtou.engine.probeArch(arena, io, opts.path) catch |err| {
        try err_out.print("error: failed to probe '{s}': {s}\n", .{ opts.path, @errorName(err) });
        try err_out.flush();
        return err;
    }) {
        .known => |a| a,
        .unknown => |name| {
            try err_out.print("error: '{s}' declares unsupported general.architecture = \"{s}\"\n", .{ opts.path, name });
            try err_out.flush();
            return error.UnsupportedArchitecture;
        },
    };
    if (arch == .qwen4exp and opts.projector != null) return error.UnsupportedImageInput;
    if (opts.load.max_vram != null and (arch != .qwen4exp or opts.load.backend_kind != .cuda or !houtou.backend.cuda_built)) {
        try err_out.writeAll("error: --max-vram requires Qwen4exp with the CUDA backend\n");
        try err_out.flush();
        return error.UnsupportedVramLimit;
    }

    var app = App.init(arena, io, opts, arch) catch |err| {
        try err_out.print("error: failed to initialise TUI: {s}\n", .{@errorName(err)});
        try err_out.flush();
        return err;
    };
    app.engine_ptr = &app.engine_storage;
    app.tok_ptr = &app.tok;
    defer app.deinit();

    var term = Terminal.enter(io) catch |err| {
        if (err == error.NotATerminal) {
            try printTerminalError(err_out);
            return err;
        }
        return err;
    };
    defer term.leave(io);

    // 加载阶段：工作线程读模型，主线程画旋转指示符并响应退出。
    app.model_path = opts.path;
    app.model_name = std.fs.path.basename(opts.path);
    app.turn_start_ns = nowNs(io);
    app.state = .loading;
    var load_job = LoadJob{ .app = &app, .io = io, .opts = &opts, .arch = arch, .allocator = arena };
    const load_thread = std.Thread.spawn(.{}, loadThread, .{&load_job}) catch |err| {
        try err_out.print("error: failed to start loader: {s}\n", .{@errorName(err)});
        try err_out.flush();
        return err;
    };
    while (true) {
        var done = false;
        var load_err: ?anyerror = null;
        {
            app.shared.lock();
            done = app.shared.loading_done;
            load_err = app.shared.load_error;
            app.shared.unlock();
        }
        app.tick += 1;
        try drawFrame(&app);
        if (done) {
            load_thread.join();
            if (load_err) |e| {
                term.leave(io);
                try err_out.print("error: failed to load '{s}': {s}\n", .{ opts.path, @errorName(e) });
                try err_out.flush();
                return e;
            }
            break;
        }
        if (app.state == .loading) {
            // 轮询按键，但加载阶段只接受退出。
            var pfd = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
            const ready = std.posix.poll(&pfd, 60) catch 0;
            if (ready > 0 and (pfd[0].revents & std.posix.POLL.IN) != 0) {
                var buf: [64]u8 = undefined;
                const n = std.posix.read(0, &buf) catch 0;
                if (n > 0) {
                    try app.key_parser.push(buf[0..n]);
                    while (app.key_parser.next()) |key| {
                        if (key == .ctrl_c or key == .ctrl_d) {
                            // 加载线程无法安全中断；恢复终端后直接退出进程，跳过可能竞争中的资源释放。
                            term.leave(io);
                            std.process.exit(130);
                        }
                    }
                }
            }
        }
    }
    app.state = .idle;
    app.session_start_ns = nowNs(io);
    app.turn_start_ns = app.session_start_ns;
    app.stats.context_max = app.max_context;
    app.stats.max_tokens = app.max_new_tokens;
    app.dirty = true;

    // 主事件循环。
    while (!app.quit) {
        const busy = app.state == .prefilling or app.state == .generating;
        const timeout_ms: i32 = if (busy) 33 else 180;
        try readKeys(&app, timeout_ms);
        if (app.quit) break;
        if (busy) {
            try app.pollTurn();
        }
        if (app.state == .loading) {
            app.tick += 1;
        }
        const sz_now = terminalSize();
        const resized = sz_now.w != app.last_w or sz_now.h != app.last_h;
        if (busy or app.dirty or resized) {
            if (busy or app.state == .generating or app.state == .prefilling) app.tick += 1;
            try drawFrame(&app);
            app.dirty = false;
        }
    }
    // 退出前等待正在进行的生成线程，避免 engine 在工作线程仍被使用时释放。
    if (app.turn_thread) |t| {
        app.shared.lock();
        app.shared.halt = true;
        app.shared.unlock();
        t.join();
        app.turn_thread = null;
    }
    if (app.turn_job) |job| {
        job.arena.deinit();
        std.heap.page_allocator.destroy(job);
        app.turn_job = null;
    }
}
