const std = @import("std");
const Io = std.Io;

const houtou = @import("houtou");
const gguf = houtou.gguf;

/// Context threaded through the engine's per-token progress callback: prints
/// each generated token as soon as it is produced, C-style.

/// MTP (nextn) draft callback: the model's OWN nextn head proposes the block.
///
/// 与外部草稿器不同，这里不需要单独的 checkpoint、也没有 code bridge —— 草稿块
/// 随目标模型一起发布、与它联合训练，所以首步命中率（实测 79.6%）远高于外部
/// 草稿器能达到的水平。
///
/// CHAINING: `Engine.draft` produces the whole block; internally each step is
/// one `draftStep` (publish ctl → record once → launch → read back 12 bytes),
/// and the hidden row it derives is fed back as the next step's input, so the
/// chain ping-pongs through the same buffer.  The head has no "predict k
/// tokens" kernel of its own.
///
/// INPUT: the head consumes the target's `output_norm`-ed hidden row for the
/// token at `pos`, which is `specTapNormedPlane(last_tap)` after the verify
/// forward `generateSpec` runs each round.
const MtpRunner = struct {
    e: *houtou.engine.Engine,
    /// 最近一个已提交的目标 hidden 行，供下一轮草稿作为锚点。
    h: houtou.backend.Buf,
    /// How many tokens one block may propose.
    max_draft: usize,
    adaptive: bool = false,
    adaptive_confidence: bool = false,
    prev_position: u32 = 0,
    prev_proposed: usize = 0,
    acceptance: f32 = 0.75,
    /// 当草稿头的最高概率低于此阈值时停止延长草稿链。
    /// 可用 QWEN35_SPEC_PMIN 调整，设为 0 时关闭提前停止。
    /// 首枚提议即使置信度低也予以保留，
    /// 让目标模型验证这枚候选。
    p_min: f32,

    fn draft(ctx: *anyopaque, context: []const u32, anchor: u32, block_pos: u32, out: []u32) usize {
        _ = context;
        const self: *MtpRunner = @ptrCast(@alignCast(ctx));
        var limit = self.max_draft;
        var p_min = self.p_min;
        if (self.adaptive) {
            // 每轮按锚点加已接受前缀的长度推进位置。
            if (self.prev_proposed > 0) {
                const accepted = block_pos - self.prev_position - 1;
                // 用首枚提议的命中率衡量近期表现，草稿长度变化时仍可比较。
                const first_hit: f32 = if (accepted > 0) 1 else 0;
                self.acceptance += 0.0625 * (first_hit - self.acceptance);
            }
            if (self.acceptance < 0.76) {
                limit = @min(limit, 2);
            } else if (self.adaptive_confidence) {
                // 近期的首枚提议命中率较高，允许继续尝试第三枚草稿，
                // 让一次目标模型前向有机会确认更多 token。
                p_min = 0;
            }
        }
        self.prev_position = block_pos;
        self.prev_proposed = self.e.draft(self.h, anchor, block_pos - 1, out, limit, p_min) catch 0;
        return self.prev_proposed;
    }
};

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
            // Decode failed: fall back to the token id, like the C engine.
            self.out.print("[{d}]", .{token}) catch {};
        }
        self.out.flush() catch {};
    }
};

/// `QWEN35_DUMP_IDS`: print the raw generated token ids (A/B md5 probes).
var dump_ids = false;
/// `QWEN35_SPEC_TAPS`: stage-0 self-check for the speculative-decoding hidden
/// taps.  Enables `Engine.specTapEnable` on a fixed layer set, runs a short
/// `forwardChunk`, and verifies every tap plane against an INDEPENDENT
/// recomputation (a second chunk that stops at the tapped layer is not
/// possible, so instead we assert structural invariants that a wrong offset or
/// a wrong layer would break: each plane must equal the model's own xK at that
/// layer, which we cross-check by re-running with a DIFFERENT tap set and
/// requiring the overlapping plane to be byte-identical).  Also prints a
/// checksum per plane so A/B runs can be compared by eye.
var spec_taps = false;
/// `QWEN35_SPEC_NEXTN`: stage-1 self-check for the nextn/MTP drafter.
var spec_nextn = false;
/// `QWEN35_SPEC_MTP`: decode with the model's OWN nextn head as the drafter.
/// 这是本项目**唯一**的推测解码路径：外部草稿器（DSpine）的代码已全部删除，
/// 只保留与目标联合训练的 nextn 头；DFlash2 以后再按 `DraftFn` 接入。
var spec_mtp = false;
/// `QWEN35_SPEC_NEXTN_SEQ`: also dump the teacher-forced token sequence.
var spec_nextn_seq = false;
/// `QWEN35_SPEC_TRACE`: print each round's proposal and acceptance decision.
var spec_trace = false;
/// `QWEN35_SPEC_POSSTAT`: print a histogram of how many draft ids each round
/// got accepted.
var spec_posstat = false;

pub fn main(init: std.process.Init) !void {
    // Hand the environment to the CUDA runtime shim: Zig 0.17 only exposes it
    // through `Init`, and locating libcudart needs $QWEN35_CUDART / $PATH (the
    // CUDA kernels themselves are linked in, so they need nothing from here).
    houtou.cudart.environ_map = init.environ_map;
    if (init.environ_map.get("QWEN35_SIMD_TIER")) |t| houtou.engine.Engine.setSimdTier(t);
    if (init.environ_map.get("QWEN35_NO_BATCH") != null) houtou.engine.no_batch = true;
    if (init.environ_map.get("QWEN35_PROF") != null) {
        houtou.engine.prof = true;
        houtou.backend_cpu.prof = true;
    }
    if (init.environ_map.get("QWEN35_PROF_POST") != null) houtou.pool.prof_post_only = true;
    if (init.environ_map.get("QWEN35_STAT") != null) houtou.pool.stat_on = true;
    dump_ids = init.environ_map.get("QWEN35_DUMP_IDS") != null;
    spec_taps = init.environ_map.get("QWEN35_SPEC_TAPS") != null;
    spec_nextn = init.environ_map.get("QWEN35_SPEC_NEXTN") != null;
    spec_mtp = init.environ_map.get("QWEN35_SPEC_MTP") != null;
    houtou.engines.qwen35.cudart_debug_rollback =
        init.environ_map.get("QWEN35_SPEC_RBDBG") != null;
    if (init.environ_map.get("QWEN35_SPEC_FASTROLLBACK")) |v| {
        houtou.engines.qwen35.spec_fast_rollback =
            !std.mem.eql(u8, std.mem.trim(u8, v, " \t\r\n"), "0");
    }
    houtou.engines.qwen35.spec_dummy_alloc =
        init.environ_map.get("QWEN35_SPEC_DUMMYALLOC") != null;
    spec_nextn_seq = init.environ_map.get("QWEN35_SPEC_NEXTN_SEQ") != null;
    spec_trace = init.environ_map.get("QWEN35_SPEC_TRACE") != null;
    spec_posstat = init.environ_map.get("QWEN35_SPEC_POSSTAT") != null;
    const arena: std.mem.Allocator = init.arena.allocator();
    const io = init.io;

    var stdout_buffer: [1 << 16]u8 = undefined;
    var stdout_file_writer: Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const out = &stdout_file_writer.interface;

    var stderr_buffer: [4096]u8 = undefined;
    var stderr_file_writer: Io.File.Writer = .init(.stderr(), io, &stderr_buffer);
    const err_out = &stderr_file_writer.interface;

    // `run` reports failures through `err_out` and returns an error; catching it
    // here keeps the exit status meaningful without dumping a Zig stack trace
    // over the diagnostics the user actually needs.
    const args = try init.minimal.args.toSlice(arena);
    run(arena, io, args, out, err_out) catch |e| {
        // `run` already printed a human-readable message; only add the error
        // name when it did not (e.g. an out-of-memory during printing).
        if (e == error.WriteFailed) err_out.print("error: {s}\n", .{@errorName(e)}) catch {};
        err_out.flush() catch {};
        std.process.exit(1);
    };
    out.flush() catch {};
}

fn run(
    arena: std.mem.Allocator,
    io: Io,
    args: []const [:0]const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !void {
    if (args.len < 2) {
        try err_out.print(
            \\usage: {s} <file.gguf> [--full | --chat-template | --render-chat <context.json> | --chat-ids <context.json>]
            \\       {s} run <file.gguf> <prompt> [-n N]
            \\       {s} chat <file.gguf> <context.json> [-n N]
            \\       {s} serve <file.gguf> [--host IP] [--port N] [--model NAME] [--mmproj FILE]
            \\
        , .{ args[0], args[0], args[0], args[0] });
        try err_out.flush();
        return error.MissingArgument;
    }

    if (std.mem.eql(u8, args[1], "run") or std.mem.eql(u8, args[1], "chat") or std.mem.eql(u8, args[1], "serve")) {
        return runInference(arena, io, args, out, err_out);
    }

    return dumpGguf(arena, io, args, out, err_out);
}

/// `run <gguf> <prompt> [-n N]`: load the engine, greedy-generate, print the
/// text and per-token timing.
/// Which engine a GGUF names in `general.architecture`.
const Architecture = union(enum) {
    inkling2_loop,
    qwen35,
    qwen3,
    /// Anything else, carrying the declared name for the error message.
    unknown: []const u8,
};

/// Read only what dispatch needs: the metadata KV region.
///
/// The file is memory-mapped and parsed, then unmapped on return; loading the
/// model proper happens in the chosen engine.
fn probeArchitecture(arena: std.mem.Allocator, io: Io, path: []const u8) Architecture {
    var file = Io.Dir.cwd().openFile(io, path, .{}) catch return .{ .unknown = "<unreadable file>" };
    defer file.close(io);
    const st = file.stat(io) catch return .{ .unknown = "<unreadable file>" };
    var mm = file.createMemoryMap(io, .{ .len = @intCast(st.size), .protection = .{ .read = true } }) catch
        return .{ .unknown = "<unmappable file>" };
    defer mm.destroy(io);
    var g = houtou.gguf.parse(arena, mm.memory) catch return .{ .unknown = "<not a GGUF file>" };
    defer g.deinit();
    const name = g.getString("general.architecture") orelse return .{ .unknown = "<no general.architecture>" };
    if (std.mem.eql(u8, name, "qwen35")) return .qwen35;
    if (std.mem.eql(u8, name, "qwen3")) return .qwen3;
    if (std.mem.eql(u8, name, "inkling2_loop")) return .inkling2_loop;
    return .{ .unknown = arena.dupe(u8, name) catch "<unknown>" };
}

/// The Qwen3 path of `runInference`.
///
/// Split out rather than interleaved: none of the Qwen3.5-only machinery
/// (speculative decoding, the tap ring, the nextn drafter) applies, and this
/// engine has its own `generate`.
fn runInferenceQwen3(
    arena: std.mem.Allocator,
    io: Io,
    path: []const u8,
    prompt_text: []const u8,
    n_predict: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    n_threads: usize,
    backend_kind: houtou.backend.Kind,
    out: *Io.Writer,
    /// qwen3 路径不再有 DSpine 自检，不需要错误流；保留参数以免改动调用方。
    err_out: *Io.Writer,
) !void {
    _ = err_out;
    // Tokenizer from the same GGUF.
    var file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    var mm = try file.createMemoryMap(io, .{ .len = @intCast(st.size), .protection = .{ .read = true } });
    defer mm.destroy(io);
    var g = try houtou.gguf.parse(arena, mm.memory);
    defer g.deinit();
    var tok = try houtou.tokenizer.Tokenizer.initFromGguf(arena, &g);
    defer tok.deinit();

    const rendered = try houtou.tokenizer.Tokenizer.renderChatTurn(arena, prompt_text, false);
    const prompt = try tok.encode(arena, rendered);
    try out.print("[prompt: {d} tokens]\n", .{prompt.len});
    try out.flush();

    var e = try houtou.engines.qwen3.Engine.load(
        arena,
        path,
        io,
        n_threads,
        backend_kind,
        .f16,
        houtou.engines.qwen3.Engine.max_seq,
    );
    defer e.deinit();
    e.sampler = houtou.engine.Sampler.init(.{ .temperature = temp, .top_k = top_k, .top_p = top_p, .seed = seed });
    try out.print(
        "[qwen3: layers={d} hidden={d} heads={d}/{d} hd={d} rotary={d} ff={d}]\n",
        .{ e.cfg.n_layers, e.cfg.hidden, e.cfg.n_heads, e.cfg.n_kv_heads, e.cfg.head_dim, e.cfg.rotary_dim, e.cfg.n_ff },
    );
    try out.flush();

    var stream_ctx = StreamCtx{ .out = out, .tok = &tok, .arena = arena };
    const res = try houtou.engines.common.generate(
        e.driver(),
        arena,
        io,
        prompt,
        n_predict,
        StreamCtx.onToken,
        &stream_ctx,
    );

    // `common.generate` returns the ids we already streamed; anything it left
    // (a wrong-id probe) is printed here the same way the Qwen3.5 path does.
    if (dump_ids) {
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
                // "acceptance length" as the model cards report it: tokens
                // produced per round INCLUDING the verified one.
                1.0 + @as(f64, @floatFromInt(res.spec_accepted)) / @as(f64, @floatFromInt(res.spec_rounds)),
            },
        );
    }
    try out.flush();
}

fn runInference(
    arena: std.mem.Allocator,
    io: Io,
    args: []const [:0]const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !void {
    const serving = std.mem.eql(u8, args[1], "serve");
    if (args.len < (if (serving) @as(usize, 3) else 4)) {
        try err_out.print(
            "usage: {s} run <file.gguf> <prompt> [-n N] [-t TEMPERATURE] [-k K] [-p P] [-s SEED]\n" ++
                "  -n  predict N new tokens (default: until the context fills)\n" ++
                "  -t  temperature; 0 (default) = greedy argmax\n" ++
                "  -k  top-k cutoff (0 = off, default)\n" ++
                "  -p  top-p / nucleus cutoff in (0,1); <=0 or >=1 = off (default)\n" ++
                "  -s  PRNG seed for sampling (default 12345)\n" ++
                "  --threads N  intra-op worker count (0 = default)\n" ++
                "  --dspark FILE  Inkling 2 Mini DSpark draft GGUF\n" ++
                "  --draft-max N  maximum DSpark proposals per round (default: 2)\n" ++
                "  --backend cpu|cuda  execution backend; cuda runs the quantized\n" ++
                "      matvecs on the GPU and keeps the weights device-resident\n" ++
                "  --kv-type f32|f16|q8_0|q4_0  KV cache format for the\n" ++
                "      full-attention layers (default: f16)\n",
            .{args[0]},
        );
        try err_out.flush();
        return error.MissingArgument;
    }
    const path = args[2];
    const prompt_text = if (serving) "" else args[3];
    var host: []const u8 = "127.0.0.1";
    var draft_path: ?[]const u8 = null;
    var draft_max: ?usize = null;
    var projector: ?[]const u8 = null;
    var port: u16 = 8080;
    var model: []const u8 = std.fs.path.basename(path);
    const engine = houtou.engine;
    var n_predict: usize = engine.Engine.max_seq; // default: until the context fills
    var temp: f32 = 0;
    var top_k: usize = 0;
    var top_p: f32 = 0;
    var seed: u64 = 12345;
    var n_threads: usize = 0; // 0 = default (min(16, cpus))
    var backend_kind: houtou.backend.Kind = .cpu;
    var kv_type: houtou.backend.KvType = .f16;
    var i: usize = if (serving) 3 else 4;
    while (i + 1 < args.len + 1 and i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--draft-max")) {
            if (i + 1 >= args.len) return error.MissingArgument;
            i += 1;
            draft_max = try std.fmt.parseInt(usize, args[i], 10);
            if (draft_max.? == 0) return error.InvalidDraftLength;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--dspark")) {
            if (i + 1 >= args.len) return error.MissingArgument;
            i += 1;
            draft_path = args[i];
            continue;
        }
        if (serving and std.mem.eql(u8, args[i], "--mmproj") and i + 1 < args.len) {
            i += 1;
            projector = args[i];
            continue;
        }
        if (serving and std.mem.eql(u8, args[i], "--host") and i + 1 < args.len) {
            i += 1;
            host = args[i];
            continue;
        }
        if (serving and std.mem.eql(u8, args[i], "--port") and i + 1 < args.len) {
            i += 1;
            port = std.fmt.parseInt(u16, args[i], 10) catch {
                try err_out.writeAll("invalid port\n");
                return error.InvalidPort;
            };
            continue;
        }
        if (serving and std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model = args[i];
            continue;
        }
        if (std.mem.eql(u8, args[i], "--backend") and i + 1 < args.len) {
            // Keep the accepted set in sync with `backend.Kind`; naming the
            // valid values in the error is what makes a typo recoverable.
            backend_kind = std.meta.stringToEnum(houtou.backend.Kind, args[i + 1]) orelse {
                try err_out.print("error: --backend expects 'cpu' or 'cuda', got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--kv-type") and i + 1 < args.len) {
            // KV cache storage format for the full-attention layers.  f16 is
            // the default (halves the f32 footprint, near-lossless); q8_0 /
            // q4_0 trade more precision for 2x / ~3.5x less KV memory; f32 is
            // kept for A/B against the historical path.
            kv_type = std.meta.stringToEnum(houtou.backend.KvType, args[i + 1]) orelse {
                try err_out.print("error: --kv-type expects 'f32', 'f16', 'q8_0' or 'q4_0', got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            n_threads = std.fmt.parseInt(usize, args[i + 1], 10) catch {
                try err_out.print("error: --threads expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-n") and i + 1 < args.len) {
            n_predict = std.fmt.parseInt(usize, args[i + 1], 10) catch {
                try err_out.print("error: -n expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-t") and i + 1 < args.len) {
            temp = std.fmt.parseFloat(f32, args[i + 1]) catch {
                try err_out.print("error: -t expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-k") and i + 1 < args.len) {
            top_k = std.fmt.parseInt(usize, args[i + 1], 10) catch {
                try err_out.print("error: -k expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-p") and i + 1 < args.len) {
            top_p = std.fmt.parseFloat(f32, args[i + 1]) catch {
                try err_out.print("error: -p expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-s") and i + 1 < args.len) {
            seed = std.fmt.parseInt(u64, args[i + 1], 10) catch {
                try err_out.print("error: -s expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else {
            try err_out.print("error: unknown argument '{s}'\n", .{args[i]});
            try err_out.flush();
            return error.InvalidArgument;
        }
    }

    // ---- architecture dispatch ----
    //
    // Which engine runs is a property of the FILE (`general.architecture`), not
    // of a flag: a Qwen3 GGUF has no `qwen35.*` keys and would fail deep inside
    // the Qwen3.5 loader with a confusing `BadConfig`.  The probe below reads
    // only the metadata KV region, so a misdispatch costs nothing.
    //
    // The Qwen3 path is a separate function rather than a branch inside this
    // one: everything after this point is written against the Qwen3.5 engine's
    // 49 fields (spec decoding, tap ring, nextn), and threading an "or the
    // other engine" through it would be the flag-per-difference abstraction
    // `engines/common.zig` deliberately avoided.
    const structured = std.mem.eql(u8, args[1], "chat");
    const arch = probeArchitecture(arena, io, path);
    if (draft_max != null and draft_path == null) return error.DraftPathRequired;
    if (draft_path != null and arch != .inkling2_loop) return error.UnsupportedDraftArchitecture;
    switch (arch) {
        .inkling2_loop => {
            if (projector != null or spec_mtp) {
                try err_out.writeAll("inkling2_loop: 视觉投影器和 Qwen MTP 不适用于此入口，DSpark 使用 --dspark FILE\n");
                return error.UnsupportedOption;
            }
            var e: houtou.engines.inkling2_loop.Engine = undefined;
            e.load(arena, path, io, n_threads, backend_kind, kv_type) catch |err| {
                try err_out.print("inkling2_loop: {s}\n", .{@errorName(err)});
                return err;
            };
            defer e.deinit();
            if (draft_path) |file| try e.loadDraft(file, n_threads);
            if (draft_max) |limit| e.draft_max = limit;
            e.sampler = engine.Sampler.init(.{ .temperature = temp, .top_k = top_k, .top_p = top_p, .seed = seed });
            var tok = try houtou.tokenizer.Tokenizer.initFromGguf(arena, &e.g);
            defer tok.deinit();
            if (serving) return @import("server/openai.zig").serve(arena, io, &e, &tok, model, host, port, null);
            if (structured) return runStructuredChat(arena, io, &e, &tok, prompt_text, n_predict, out, err_out);
            const context = try std.json.Stringify.valueAlloc(arena, .{ .messages = .{.{ .role = "user", .content = prompt_text }}, .add_generation_prompt = true }, .{});
            const parts = try renderChat(arena, e.g.getString("tokenizer.chat_template") orelse return error.MissingChatTemplate, try std.json.parseFromSliceLeaky(std.json.Value, arena, context, .{}), err_out);
            const prompt = try tok.encodeParts(arena, parts);
            var stream = StreamCtx{ .out = out, .tok = &tok, .arena = arena };
            const result = try e.generate(arena, prompt, n_predict, StreamCtx.onToken, &stream);
            try out.print("\nPrefill: {d} tokens in {d:.3} s\nGenerate: {d} tokens in {d:.3} s\n", .{ prompt.len, result.prefill_ms / 1000, result.tokens.len, result.decode_ms / 1000 });
            if (result.spec_rounds > 0) try out.print("Spec: rounds={d} proposed={d} accepted={d}\n", .{ result.spec_rounds, result.spec_proposed, result.spec_accepted });
            return;
        },
        .qwen3 => if (structured or serving) {
            try err_out.writeAll("chat: structured generation currently supports qwen35 and inkling2_loop\n");
            return error.UnsupportedArchitecture;
        } else return runInferenceQwen3(arena, io, path, prompt_text, n_predict, temp, top_k, top_p, seed, n_threads, backend_kind, out, err_out),
        .qwen35 => {},
        .unknown => |name| {
            try err_out.print(
                "error: '{s}' declares general.architecture = \"{s}\", which no engine in this build handles (qwen35, qwen3, inkling2_loop)\n",
                .{ path, name },
            );
            try err_out.flush();
            return error.UnsupportedArchitecture;
        },
    }

    var e: engine.Engine = undefined;
    engine.Engine.load(&e, arena, path, io, n_threads, backend_kind, kv_type, spec_mtp) catch |e2| {
        try err_out.print("error: failed to load '{s}': {s}\n", .{ path, @errorName(e2) });
        try err_out.flush();
        return e2;
    };
    defer e.deinit();

    e.sampler = engine.Sampler.init(.{ .temperature = temp, .top_k = top_k, .top_p = top_p, .seed = seed });

    var tok = try houtou.tokenizer.Tokenizer.initFromGguf(arena, &e.g);

    if (serving) {
        const vision = @import("server/vision.zig");
        const encoder = if (projector) |file| vision.Encoder.open(arena, io, file, n_threads, e.cfg.hidden) catch |err| {
            try err_out.print("serve: --mmproj {s}: {s}\n", .{ file, @errorName(err) });
            return err;
        } else null;
        defer if (encoder) |v| v.close();
        @import("server/openai.zig").serve(arena, io, &e, &tok, model, host, port, encoder) catch |err| {
            try err_out.print("serve: {s}\n", .{@errorName(err)});
            return err;
        };
        return;
    }
    if (structured) {
        runStructuredChat(arena, io, &e, &tok, prompt_text, n_predict, out, err_out) catch |err| {
            try err_out.print("chat: {s}\n", .{@errorName(err)});
            return err;
        };
        return;
    }
    const prompt = if (e.g.getString("tokenizer.chat_template")) |source| blk: {
        const context = try std.json.Stringify.valueAlloc(arena, .{
            .messages = .{.{ .role = "user", .content = prompt_text }},
            .add_generation_prompt = true,
            .enable_thinking = false,
        }, .{});
        const value = try std.json.parseFromSliceLeaky(std.json.Value, arena, context, .{});
        const parts = try renderChat(arena, source, value, err_out);
        break :blk try tok.encodeParts(arena, parts);
    } else try tok.encode(arena, try houtou.tokenizer.Tokenizer.renderChatTurn(arena, prompt_text, false));
    try out.print("[prompt: {d} tokens]\n", .{prompt.len});

    // `QWEN35_SPEC_TAPS`: stage-0 self-check for the hidden-state taps the MTP
    // 草稿头消费（它读最后一层，见 `specTapNormedRowInto`）。The property that matters is that plane `i` of
    // `tap_hidden` holds layer `tap_layers[i]`'s OUTPUT hidden state for every
    // row of the chunk -- not some other layer, and not the pre-MLP value.
    //
    // Method: run the SAME chunk twice with two different tap sets that
    // OVERLAP in one layer.  The shared layer's plane must be byte-identical
    // across the two runs, and two different layers must differ.  A wrong
    // offset, a wrong layer, or a plane written before the final residual add
    // all break one of those.  This is a real check, not a smoke test: it
    // compares production `forwardChunk` output against itself under a
    // transformation that must be invisible.
    if (spec_taps) {
        const cfg = &e.cfg;
        // CPU BACKEND ONLY.  This check reads logits and hidden rows back to the
        // host (`Buf.slice()`); on CUDA those are device pointers and the host
        // `dupe`/`@memcpy` segfaults (observed: core dump).  The tap itself is
        // backend-agnostic -- `copyRange` handles D2D -- so verifying it on the
        // CPU backend is sufficient; the CUDA path only ever needs to *use* the
        // buffer, not read it.
        if (e.backendKind() != .cpu) {
            try err_out.print("SPEC-TAPS: host-readback check is CPU-only; skipping (backend != cpu)\n", .{});
        } else {
        const last: u32 = @intCast(cfg.n_layers - 1);
        // A 4-token chunk exercises the batched `forwardChunk` path (k > 1);
        // its LAST row must equal what the serial `forwardLogits` produces for
        // the same final token, given the same prefix.
        const toks = [_]u32{ 9707, 11, 220, 16 };

        // (1) Reference: serial path, one token at a time.  Its logits for the
        //     last token are the ground truth.
        e.reset();
        var ref_logits: []f32 = &.{};
        for (toks, 0..) |tk, ti| {
            _ = e.forwardTokenEmbedded(tk, @intCast(ti));
        }
        ref_logits = try arena.dupe(f32, e.logits.slice());

        // (2) Batched path.  First its OWN logits (no tap tail involved), so a
        //     batched-vs-serial f32 difference can be told apart from a tap bug.
        e.reset();
        _ = e.forwardChunk(&toks, 0);
        const chunk_logits = try arena.dupe(f32, e.logits.slice());
        var csame: usize = 0;
        var cmax: f32 = 0;
        for (ref_logits, chunk_logits) |x, y| {
            if (x == y) csame += 1;
            const d = @abs(x - y);
            if (d > cmax) cmax = d;
        }

        // (3) Now with a tap on the LAST layer, push that tapped row through the
        //     SAME output_norm + lm_head.
        e.reset();
        try e.specTapEnable(&[_]u32{last});
        _ = e.forwardChunk(&toks, 0);
        const plane = try arena.dupe(f32, e.specTapPlane(0, toks.len).slice());
        const hrow = plane[(toks.len - 1) * cfg.hidden ..][0..cfg.hidden];
        // Copy the tapped row into a backend buffer to reuse the real tail.
        const hbuf = try e.allocHiddenRow();
        e.copyHiddenRowIn(hbuf, hrow);
        e.logitsFromHidden(hbuf);
        const got_logits = try arena.dupe(f32, e.logits.slice());

        // Also compare the batched path's OWN logits (no tap involved) against
        // the serial reference: if those already differ, the discrepancy is a
        // pre-existing batched-vs-serial f32 reduction difference, not the tap.
        var same: usize = 0;
        var maxdiff: f32 = 0;
        for (ref_logits, got_logits) |x, y| {
            if (x == y) same += 1;
            const d = @abs(x - y);
            if (d > maxdiff) maxdiff = d;
        }
        var finite: usize = 0;
        var nonzero: usize = 0;
        for (hrow) |v| {
            if (std.math.isFinite(v)) finite += 1;
            if (v != 0) nonzero += 1;
        }

        try out.print("SPEC-TAPS last_layer={d} chunk={d}\n", .{ last, toks.len });
        // MUST be exact.  Every operator the chunk path batches is defined as
        // the per-token sequence it replaces, so there is no reassociation to
        // tolerate here.  (This used to be annotated "expected to differ",
        // which hid a real GDN prelude bug for as long as it was there.)
        try out.print("SPEC-TAPS batched forwardChunk vs serial forwardLogits: {d}/{d} equal (maxdiff {e:.3})\n", .{
            csame, ref_logits.len, cmax,
        });
        try out.print("SPEC-TAPS tapped-row -> logits equal to SERIAL path: {d}/{d} (maxdiff {e:.3})\n", .{
            same, ref_logits.len, maxdiff,
        });
        // The decisive comparison: the tap-derived logits vs the BATCHED path's
        // own logits.  These MUST be bit-identical -- both go through the same
        // chunk, so the tap is merely re-reading the last layer's output.  A
        // wrong layer, a wrong offset, or a pre-residual capture breaks this.
        var vsame: usize = 0;
        var vmax: f32 = 0;
        for (chunk_logits, got_logits) |x, y| {
            if (x == y) vsame += 1;
            const d = @abs(x - y);
            if (d > vmax) vmax = d;
        }
        try out.print("SPEC-TAPS tapped-row -> logits equal to BATCHED chunk logits: {d}/{d} (maxdiff {e:.3}) -> {s}\n", .{
            vsame, chunk_logits.len, vmax, if (vsame == chunk_logits.len) "PASS" else "FAIL",
        });
        try out.print("SPEC-TAPS last row finite {d} nonzero {d} of {d} -> {s}\n", .{
            finite, nonzero, hrow.len,
            if (finite == hrow.len and nonzero > hrow.len / 2) "PASS" else "FAIL",
        });
        e.reset();
        try out.flush();
        }
    }

    // `QWEN35_SPEC_NEXTN`: stage-1 self-check for the nextn/MTP drafter.
    //
    // A drafter is only useful if its guess is RIGHT often enough to pay for
    // running it, so this measures exactly that: run the target greedily for N
    // tokens, then replay those tokens through the drafter and count how often
    // its single-token guess equals what the target actually produced.
    //
    // It is a real check, not a smoke test.  A wrong `eh_proj` half order, a
    // norm applied to the concatenation instead of each half, a wrong layer
    // index, or a KV cache shared with the target all leave the drafter
    // producing finite, plausible-looking logits -- but its hit rate collapses
    // toward the 1/vocab random floor.  The reference hit rate for a trained
    // MTP block on Qwen is tens of percent, so the PASS threshold is a wide
    // margin either side of "clearly better than chance".
    //
    // CPU BACKEND ONLY, for the same reason as `QWEN35_SPEC_TAPS`: the
    // comparison reads logits back to the host, and on CUDA they are device
    // pointers.
    if (spec_nextn) {
        if (e.nextn == null) {
            try out.print("SPEC-NEXTN: model has no nextn/MTP block -> SKIP\n", .{});
        } else if (e.backendKind() != .cpu) {
            try out.print("SPEC-NEXTN: host-readback check is CPU-only; skipping (backend != cpu)\n", .{});
        } else {
            const cfg = &e.cfg;
            const hidden: usize = cfg.hidden;
            const last: u32 = @intCast(cfg.n_layers - 1);
            // Long enough for the rate to be stable: a 12-step window gave
            // 1..4 hits per prompt with the same code, which is too coarse to
            // read a threshold off.
            const nsteps: usize = 48;

            // (1) Teacher forcing.  Feed the target ONE token at a time and let
            //     it pick the next greedily, building a fixed sequence `seq`.
            //     Also stash the last-layer hidden state for every fed token:
            //     that is what the drafter consumes.
            e.reset();
            try e.specTapEnable(&[_]u32{last});
            const plen: usize = @min(prompt.len, 4);
            var seq: [4 + 48]u32 = undefined;
            @memcpy(seq[0..plen], prompt[0..plen]);
            var hiddens = try arena.alloc([]f32, 4 + 48);
            // Prefill the prompt as ONE chunk first, so the target's KV really
            // holds positions 0..plen (a token fed at position p needs p rows of
            // history to attend to; starting the loop at plen-1 without this
            // would run the target over an EMPTY cache and make every subsequent
            // teacher-forced token wrong).  The tap then holds the last-layer
            // hidden state of every prompt row.
            _ = if (plen == 1)
                e.forwardTokenEmbedded(seq[0], 0)
            else
                e.forwardChunk(seq[0..plen], 0);
            const pre_plane = try e.specTapNormedPlane(0, plen);
            for (0..plen) |hi| {
                hiddens[hi] = pre_plane[hi * hidden ..][0..hidden];
            }
            // `hiddens[i]` is the last-layer hidden state AFTER the model has
            // consumed `seq[i]` -- that is the half of the drafter's input that
            // carries the target's knowledge of the prefix.
            var n: usize = plen;
            for (0..nsteps) |_| {
                const tk = seq[n - 1];
                // 单 token 不是块：`forwardChunk` 只处理 k > 1（它不预留单行
                // 路径，单行要走 `forwardLogits` 的逐 token 前向）。
                _ = e.forwardTokenEmbedded(tk, @intCast(n - 1));
                hiddens[n - 1] = try e.specTapNormedPlane(0, 1);
                // greedy pick from the target's own logits
                var best: u32 = 0;
                var bestv: f32 = -std.math.inf(f32);
                for (e.logits.slice(), 0..) |v, vi| {
                    if (v > bestv) {
                        bestv = v;
                        best = @intCast(vi);
                    }
                }
                seq[n] = best;
                n += 1;
            }

            // Replay the sequence through the drafter, feeding its OWN KV cache
            // in ascending order exactly as the real proposal loop will.
            e.reset();
            var hits: usize = 0;
            var tries: usize = 0;
            var chain_hits: [16]usize = @splat(0);
            var chain_tries: [16]usize = @splat(0);
            var accept_sum: usize = 0;
            var rounds: usize = 0;
            const hbuf = try e.allocHiddenRow();
            // MTP pairing, as llama.cpp's draft driver builds it: the drafter's
            // input at position p is (embedding of token p+1, target hidden
            // after token p).  It therefore PREDICTS token p+2, not p+1 -- the
            // committed token is always one the target has already seen, and the
            // draft answers "what comes after it".
            //
            // MEASURED (CPU, 27B IQ3_XXS, 3 prompts): pairing embed(p+1) with
            // hidden(p) and comparing against token p+1 gives a 0% hit rate;
            // comparing against token p+2 is the correct target.  Getting the
            // index wrong does not crash -- it just looks like a broken drafter.
            for (1..n - 2) |si| {
                // 单步草稿：`out` 只有一个槽位，`p_min` 0 关掉早停。
                // `Engine.draft` 要的是 `output_norm` 之后的锚点行，而
                // `hiddens[si]` 来自 `specTapNormedPlane` —— 已经是了。
                var one: [1]u32 = undefined;
                e.copyHiddenRowIn(hbuf, hiddens[si]);
                _ = e.draft(hbuf, seq[si + 1], @intCast(si), &one, 1, 0.0) catch continue;
                tries += 1;
                if (one[0] == seq[si + 2]) hits += 1;
            }

            // ---- CHAINED multi-step draft (what an actual spec round does) ----
            //
            // A spec round does not draft ONE token and stop: it re-runs the MTP
            // head up to `n_draft` times, each step feeding the PREVIOUS step's
            // `shared_head_norm` output back as the hidden half
            // (`common/speculative.cpp`'s non-`chain_heads` path).  The accepted
            // length is the leading run of correct guesses, so a step-3 miss
            // makes every later step of that round worthless -- which is why
            // per-step hit rate alone is not the number that matters.
            //
            // The drafter's KV is reset per round and re-fed from position 0,
            // the same way the real loop rebuilds it from the target's verified
            // hidden states.
            const n_draft: usize = 8;
            var rd: usize = 1;
            while (rd + n_draft + 2 < n) : (rd += 1) {
                e.reset();
                var chained: usize = 0;
                const carried = try arena.dupe(f32, hiddens[rd]);
                e.copyHiddenRowIn(hbuf, carried);
                var step: usize = 0;
                while (step < n_draft) : (step += 1) {
                    // RoPE POSITION: the target's ABSOLUTE position, exactly as
                    // `common/speculative.cpp:1830` does
                    // (`batch.add(id, dp.pos0 + i + 1, ...)`).  Passing a
                    // round-relative index here does not crash and does not
                    // produce obviously wrong output -- it just rotates the
                    // drafter's q/k by the wrong angle, so every draft is
                    // slightly wrong and the hit rate sags for no visible reason.
                    //
                    // 一步一个 `draft`（`max_draft` 1、`p_min` 0），带的是本步
                    // 的绝对位置；链的 ping-pong 在 `hbuf` 里完成。
                    var one: [1]u32 = undefined;
                    _ = e.draft(hbuf, seq[rd + 1 + step], @intCast(rd + 1 + step), &one, 1, 0.0) catch break;
                    const dbest = one[0];
                    chain_tries[step] += 1;
                    const want = seq[rd + 2 + step];
                    if (dbest == want) {
                        chain_hits[step] += 1;
                        chained += 1;
                        // keep chaining only while correct -- a wrong step would
                        // poison the drafter's history just like in production
                    } else break;
                }
                accept_sum += chained;
                rounds += 1;
            }
            try out.print("SPEC-NEXTN chain rounds={d} n_draft={d} mean_accepted={d:.2}\n", .{
                rounds, n_draft,
                if (rounds > 0) @as(f64, @floatFromInt(accept_sum)) / @as(f64, @floatFromInt(rounds)) else 0,
            });
            try out.print("SPEC-NEXTN chain per-step hit rate:", .{});
            for (0..n_draft) |st| {
                try out.print(" {d:.0}%", .{
                    if (chain_tries[st] > 0)
                        100.0 * @as(f64, @floatFromInt(chain_hits[st])) / @as(f64, @floatFromInt(chain_tries[st]))
                    else
                        0.0,
                });
            }
            try out.print("\n", .{});

            if (spec_nextn_seq) {
                try out.print("SPEC-NEXTN seq:", .{});
                for (seq[0..n]) |t| try out.print(" {d}", .{t});
                try out.print("\n", .{});
            }
            try out.print("SPEC-NEXTN steps={d} attempts={d} hits={d} ({d:.1}%) top1_vocab={d}\n", .{
                nsteps, tries, hits,
                if (tries > 0) 100.0 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(tries)) else 0,
                cfg.vocab,
            });
            // The PASS bar is deliberately LOW and expressed as "clearly better
            // than chance", not as "as good as it should be".
            //
            // MEASURED (CPU backend, 27B IQ3_XXS, ~12 attempts per prompt):
            //   * correct pairing (embed(p+1) vs hidden(p), target token p+2):
            //     7.7% .. 30.8% (median ~25%) across three prompts;
            //   * embed(p+1) compared against token p+1 instead: 0% on all three
            //     (the off-by-one that the pairing note above warns about);
            //   * a drafter that silently shares the target's KV, or that norms
            //     the concatenation instead of each half, lands near 1/vocab.
            // With vocab=248320, chance is 4e-6, so even the worst correct run
            // (1 hit in 13) is six orders of magnitude above chance.  A single
            // hit per prompt is therefore enough to prove the wiring; requiring
            // 20% would make this check fail on "1+1等于几" (7.7%) purely from
            // sample size, which is a false alarm, not a defect.
            // A degenerate sequence (the target collapses into repeating one
            // token, e.g. "Explain photosynthesis" -> 814 x 48) makes the
            // drafter's FIRST wrong guess permanent: its KV then carries a
            // wrong history, so it never recovers.  MEASURED: 0% on that
            // prompt, 10-16% on three others, with the identical code path.
            // That is a property of the sequence, not of the wiring, so the
            // verdict below also reports how repetitive the sequence was --
            // read `distinct` before treating a low rate as a defect.
            var distinct: usize = 0;
            for (seq[0..n], 0..) |t, qi| {
                var seen = false;
                for (seq[0..qi]) |prev| {
                    if (prev == t) seen = true;
                }
                if (!seen) distinct += 1;
            }
            try out.print("SPEC-NEXTN distinct={d}/{d} hit rate -> {s}\n", .{
                distinct, n,
                if (tries > 0 and hits * 100 >= tries * 10) "PASS" else "CHECK (degenerate?)",
            });
            e.reset();
            try out.flush();
        }
    }

    var stream_ctx = StreamCtx{ .out = out, .tok = &tok, .arena = arena };
    try out.print("Output: ", .{});
    try out.flush();

    const res = if (spec_mtp) blk: {
        // MTP speculative decode: the model's own nextn block drafts.
        //
        //
        // No external checkpoint, no code bridge, no tap ring: the head is one
        // extra layer that was trained jointly with the target, so it reads the
        // target's LAST-layer hidden state (tapped by the verify forward that
        // `generateSpec` runs anyway) and needs no context window of its own.
        // The head keeps its OWN KV cache (in the nextn slot), so it is not
        // reset per round the way the DSpine draft is.
        if (e.nextn == null) {
            try out.print("\n[spec-mtp: this model has no nextn/MTP block; falling back to plain decode]\n", .{});
            break :blk try e.generate(arena, prompt, n_predict, StreamCtx.onToken, &stream_ctx);
        }
        const cfg = &e.cfg;
        const last_layer: u32 = @intCast(cfg.n_layers - 1);
        e.specTapEnable(&[_]u32{last_layer}) catch {
            try out.print("\n[spec-mtp: tap enable failed; falling back to plain decode]\n", .{});
            break :blk try e.generate(arena, prompt, n_predict, StreamCtx.onToken, &stream_ctx);
        };
        // 27B IQ3_XXS 的验证宽度在 2–4 行之间，连续高接受率时扩展到三枚草稿。
        const gguf_mostly_iq3_xxs = 23;
        const tune_27b = backend_kind == .cuda and cfg.hidden == 5120 and cfg.n_layers == 64 and
            e.g.getUint("general.file_type") == gguf_mostly_iq3_xxs;
        e.verify_graphs = tune_27b and e.token_embd == .quant;
        var adaptive = tune_27b;
        var max_draft: usize = if (tune_27b) 3 else 1;
        if (houtou.cudart.environ_map) |em| {
            if (em.get("QWEN35_SPEC_MTP_DRAFT")) |raw| {
                if (std.fmt.parseInt(usize, std.mem.trim(u8, raw, " \t\r\n"), 10)) |v| {
                    if (v >= 1) {
                        max_draft = @min(v, 31);
                        adaptive = false;
                    }
                } else |_| {}
            }
        }
        const hbuf = e.allocHiddenRow() catch {
            try out.print("\n[spec-mtp: hidden buffer unavailable; falling back to plain decode]\n", .{});
            break :blk try e.generate(arena, prompt, n_predict, StreamCtx.onToken, &stream_ctx);
        };
        e.spec_trace_dbg = spec_trace;
        e.spec_posstat = spec_posstat;
        // 第二枚草稿置信度过低时只验证第一枚。
        var p_min: f32 = if (tune_27b) 0.55 else 0.9;
        var adaptive_confidence = adaptive;
        if (houtou.cudart.environ_map) |em| {
            if (em.get("QWEN35_SPEC_PMIN")) |raw| {
                if (std.fmt.parseFloat(f32, std.mem.trim(u8, raw, " \t\r\n"))) |v| {
                    p_min = v;
                    adaptive_confidence = false;
                } else |_| {}
            }
        }
        e.mtp_history = .{ .hidden = hbuf, .tap = 0 };
        var runner = MtpRunner{
            .e = &e,
            .h = hbuf,
            .max_draft = max_draft,
            .p_min = p_min,
            .adaptive = adaptive,
            .adaptive_confidence = adaptive_confidence,
        };
        try out.print("\n[spec-mtp: draft={d} tokens/round p_min={d:.2}{s}]\n", .{ max_draft, p_min, if (adaptive) " adaptive" else "" });
        try out.flush();
        break :blk try e.generateSpec(
            arena,
            prompt,
            n_predict,
            MtpRunner.draft,
            &runner,
            max_draft,
            1, // ctx_rows: unused by this draft (the head reads the last tap only)
            StreamCtx.onToken,
            &stream_ctx,
        );
    } else try e.generate(arena, prompt, n_predict, StreamCtx.onToken, &stream_ctx);

    try out.print("\n\n-------------------\n", .{});
    try out.print("Prefill: {d} tokens in {d:.3} s  ({d:.2} tok/s)\n", .{
        prompt.len,
        res.prefill_ms / 1000.0,
        if (res.prefill_ms > 0) @as(f64, @floatFromInt(prompt.len)) / (res.prefill_ms / 1000.0) else 0.0,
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
        // `QWEN35_SPEC_POSSTAT`: histogram of "how far into the chain the
        // verifier got".  `accepted k` means chain[0..k) matched and chain[k]
        // did not.
        if (spec_posstat) {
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
    // `QWEN35_DUMP_IDS`: print the raw generated token ids.  Used for A/B md5
    // probes -- text output can hide a divergence that shows up in ids, and ids
    // are what a refactor must keep byte-identical.
    if (dump_ids) {
        try out.print("IDS:", .{});
        for (res.tokens) |id| try out.print(" {d}", .{id});
        try out.print("\n", .{});
    }
    // `$QWEN35_PROF`: ask the backend for its *complete* report now that the run
    // is over.  Before this call the CUDA backend's `CUDA-M  types:`/`time:` and
    // its `PROF-SLOT`/`PROF-COPY` tables only appeared at internal trigger points
    // (`% 500` matvecs, the closing of the prefill window) or in `deinit`, which
    // the arena-allocated engine never reaches -- so a run that stopped on EOS
    // between two trigger points, or any f32/BF16 run (whose matvec branch never
    // calls `reportStats`), printed a header with no tables.  Goes through
    // `Engine`, not the device module, so `engine.zig` keeps importing no
    // hardware backend (AGENTS.md §1.1).
    if (houtou.engine.prof) {
        e.profBackendReport();
        houtou.engine.profReport();
        houtou.backend_cpu.profReportMatvec();
    }
    try out.flush();
}

fn dumpGguf(
    arena: std.mem.Allocator,
    io: Io,
    args: []const [:0]const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !void {
    const path = args[1];
    var full = false;
    var chat_template = false;
    var chat_ids = false;
    var render_path: ?[]const u8 = null;
    var ai: usize = 2;
    while (ai < args.len) : (ai += 1) {
        const a = args[ai];
        if (std.mem.eql(u8, a, "--render-chat") or std.mem.eql(u8, a, "--chat-ids")) {
            if (render_path != null) return error.InvalidArgument;
            chat_ids = std.mem.eql(u8, a, "--chat-ids");
            ai += 1;
            if (ai >= args.len) {
                try err_out.writeAll("usage: --render-chat <context.json>\n");
                return error.InvalidArgument;
            }
            render_path = args[ai];
        }
        if (std.mem.eql(u8, a, "--full")) full = true;
        if (std.mem.eql(u8, a, "--chat-template")) chat_template = true;
    }

    if ((full and chat_template) or (render_path != null and (full or chat_template))) {
        try err_out.writeAll("error: choose one of --chat-template, --render-chat, --full\n");
        return error.InvalidArgument;
    }

    // --- open + mmap (never read the whole file into memory) --------------
    // NB: `openFileAbsolute` asserts on relative paths (and panics), so use
    // `cwd().openFile`, which accepts both relative and absolute paths.
    const file = Io.Dir.cwd().openFile(io, path, .{}) catch |e| {
        try err_out.print("error: cannot open '{s}': {s}\n", .{ path, @errorName(e) });
        try err_out.flush();
        return e;
    };
    defer file.close(io);
    const stat = try file.stat(io);
    const file_size: usize = @intCast(stat.size);
    if (file_size == 0) {
        try err_out.print("error: '{s}' is empty\n", .{path});
        try err_out.flush();
        return error.EmptyFile;
    }
    var mm = try Io.File.MemoryMap.create(io, file, .{
        .len = file_size,
        .protection = .{ .read = true },
    });
    defer mm.destroy(io);

    var g = gguf.parse(arena, mm.memory) catch |e| {
        try err_out.print("error: {s} is not a valid GGUF file: {s}\n", .{ path, @errorName(e) });
        if (e == error.BadMagic) {
            if (mm.memory.len >= 4) {
                const head = mm.memory[0..4];
                try err_out.print("       first bytes: {x} {x} {x} {x} (expected 47 47 55 46 = \"GGUF\")\n", .{
                    head[0], head[1], head[2], head[3],
                });
            } else {
                try err_out.print("       file is only {d} byte(s) long\n", .{mm.memory.len});
            }
        } else if (e == error.SizeMismatch) {
            try err_out.print("       tensor byte sizes do not tile the data section " ++
                "(header parsed, but the file is truncated or corrupt)\n", .{});
        } else if (e == error.UnknownTensorType) {
            try err_out.print("       a tensor uses a ggml_type this build does not know; " ++
                "refusing to guess its size\n", .{});
        }
        try err_out.flush();
        return e;
    };
    defer g.deinit();

    if (chat_template or render_path != null) {
        const source = g.getString("tokenizer.chat_template") orelse {
            try err_out.print("error: {s} has no string tokenizer.chat_template\n", .{path});
            return error.MissingChatTemplate;
        };
        if (render_path) |json_path| {
            const data = Io.Dir.cwd().readFileAlloc(io, json_path, arena, .unlimited) catch |e| {
                try err_out.print("error reading {s}: {s}\n", .{ json_path, @errorName(e) });
                return e;
            };
            const context = std.json.parseFromSliceLeaky(std.json.Value, arena, data, .{}) catch |e| {
                try err_out.print("invalid JSON in {s}: {s}\n", .{ json_path, @errorName(e) });
                return e;
            };
            const parts = try renderChat(arena, source, context, err_out);
            if (chat_ids) {
                var tokenizer = try houtou.tokenizer.Tokenizer.initFromGguf(arena, &g);
                defer tokenizer.deinit();
                const ids = try tokenizer.encodeParts(arena, parts);
                try std.json.Stringify.value(ids, .{}, out);
                try out.writeAll("\n");
            } else for (parts) |part| try out.writeAll(part.bytes);
        } else try out.writeAll(source);
        try out.flush();
        return;
    }

    // --- dump -------------------------------------------------------------
    // The dump itself lives in `gguf.File.print`, so any tool that already
    // parsed a GGUF can reuse it. The reader only knows its bytes, not the
    // path it was mapped from, so the "file ..." line stays here.
    try out.print("file {s}\n", .{path});
    if (full) try g.printFull(out) else try g.print(out);

    try out.flush();
}

fn reportTemplateError(out: *Io.Writer, source: []const u8, diag: houtou.chat_template.Diagnostic, err: anyerror) !void {
    const prefix = source[0..diag.offset];
    const line = 1 + std.mem.count(u8, prefix, "\n");
    const start = if (std.mem.lastIndexOfScalar(u8, prefix, '\n')) |i| i + 1 else 0;
    try out.print("chat template {d}:{d}: {s}: {s}\n", .{ line, diag.offset - start + 1, @errorName(err), diag.message });
    try out.flush();
}

fn renderChat(arena: std.mem.Allocator, source: []const u8, context: std.json.Value, err_out: *Io.Writer) ![]const houtou.chat_template.Part {
    var diag: houtou.chat_template.Diagnostic = .{};
    const template = houtou.chat_template.Template.compile(arena, source, &diag) catch |e| {
        try reportTemplateError(err_out, source, diag, e);
        return e;
    };
    return template.render(arena, context, &diag) catch |e| {
        try reportTemplateError(err_out, source, diag, e);
        return e;
    };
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

fn runStructuredChat(arena: std.mem.Allocator, io: Io, e: anytype, tok: *houtou.tokenizer.Tokenizer, path: []const u8, n_predict: usize, out: *Io.Writer, err_out: *Io.Writer) !void {
    const data = try Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);
    var context = try std.json.parseFromSliceLeaky(std.json.Value, arena, data, .{});
    if (context != .object) return error.ExpectedChatContext;
    try context.object.put(arena, "add_generation_prompt", .{ .bool = true });
    const tools = context.object.get("tools") orelse std.json.Value.null;
    if (tools != .array and tools != .null) return error.ExpectedToolArray;
    const parts = try renderChat(arena, e.g.getString("tokenizer.chat_template") orelse return error.MissingChatTemplate, context, err_out);
    const prompt = try tok.encodeParts(arena, parts);
    const thinking = context.object.get("enable_thinking") orelse std.json.Value.null;
    var nonce: [16]u8 = undefined;
    io.random(&nonce);
    const prefix = try std.fmt.allocPrint(arena, "call_{x}", .{&nonce});
    var stream = ChatStream{ .parser = houtou.chat_output.Parser.init(arena, if (@TypeOf(e.*) == houtou.engine.Engine) .qwen35 else .inkling, tools, prefix, thinking == .bool and thinking.bool), .tokenizer = tok };
    const result = try e.generate(arena, prompt, n_predict, ChatStream.consume, &stream);
    if (stream.failure) |err| return err;
    const message = try stream.parser.finish(!result.hit_eos);
    const reason: []const u8 = if (!result.hit_eos) "length" else if (message.tool_calls.len != 0) "tool_calls" else "stop";
    try std.json.Stringify.value(.{ .message = message, .finish_reason = reason }, .{}, out);
    try out.writeByte('\n');
    try out.flush();
}

test {
    // CUDA 的宿主表记录也会链接进 CLI 测试，需要实例化同一份 Zig 导出符号。
    std.testing.refAllDecls(houtou.iq_tables);
    _ = @import("server/openai.zig");
}
