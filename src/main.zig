const std = @import("std");
const Io = std.Io;

const houtou = @import("houtou");
const gguf = houtou.gguf;

const inference = @import("cli/inference.zig");

pub fn main(init: std.process.Init) !void {
    inference.configure(init.environ_map);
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
                "  --draft-max N  maximum DSpark proposals per round (CUDA default 1, CPU default 2)\n" ++
                "  --backend cpu|cuda  default: cuda in CUDA builds (WUKONG_BACKEND)\n" ++
                "  --no-spec  disable automatic DSpark/MTP (WUKONG_SPEC=0)\n" ++
                "  --kv-type f32|f16|q8_0|q4_0  KV cache format for the\n" ++
                "      full-attention layers (default: f16)\n",
            .{args[0]},
        );
        try err_out.flush();
        return error.MissingArgument;
    }
    var opts: inference.Options = .{
        .mode = if (serving) .serve else if (std.mem.eql(u8, args[1], "chat")) .chat else .run,
        .path = args[2],
        .text = if (serving) "" else args[3],
        .model = std.fs.path.basename(args[2]),
    };
    const backend_name = houtou.process_env.get("WUKONG_BACKEND") orelse if (houtou.backend.cuda_built) "cuda" else "cpu";
    opts.load.backend_kind = std.meta.stringToEnum(houtou.backend.Kind, backend_name) orelse {
        try err_out.writeAll("WUKONG_BACKEND expects cpu or cuda\n");
        return error.InvalidArgument;
    };
    opts.speculate = !std.mem.eql(u8, houtou.process_env.get("WUKONG_SPEC") orelse "1", "0");
    var i: usize = if (serving) 3 else 4;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--no-spec")) {
            opts.speculate = false;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--draft-max")) {
            if (i + 1 >= args.len) return error.MissingArgument;
            i += 1;
            opts.load.draft_max = try std.fmt.parseInt(usize, args[i], 10);
            if (opts.load.draft_max.? == 0) return error.InvalidDraftLength;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--dspark")) {
            if (i + 1 >= args.len) return error.MissingArgument;
            i += 1;
            opts.load.draft_path = args[i];
            continue;
        }
        if (serving and std.mem.eql(u8, args[i], "--mmproj") and i + 1 < args.len) {
            i += 1;
            opts.projector = args[i];
            continue;
        }
        if (serving and std.mem.eql(u8, args[i], "--host") and i + 1 < args.len) {
            i += 1;
            opts.host = args[i];
            continue;
        }
        if (serving and std.mem.eql(u8, args[i], "--port") and i + 1 < args.len) {
            i += 1;
            opts.port = std.fmt.parseInt(u16, args[i], 10) catch {
                try err_out.writeAll("invalid port\n");
                return error.InvalidPort;
            };
            continue;
        }
        if (serving and std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            opts.model = args[i];
            continue;
        }
        if (std.mem.eql(u8, args[i], "--backend") and i + 1 < args.len) {
            // Keep the accepted set in sync with `backend.Kind`; naming the
            // valid values in the error is what makes a typo recoverable.
            opts.load.backend_kind = std.meta.stringToEnum(houtou.backend.Kind, args[i + 1]) orelse {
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
            opts.load.kv_type = std.meta.stringToEnum(houtou.backend.KvType, args[i + 1]) orelse {
                try err_out.print("error: --kv-type expects 'f32', 'f16', 'q8_0' or 'q4_0', got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--threads") and i + 1 < args.len) {
            opts.load.threads = std.fmt.parseInt(usize, args[i + 1], 10) catch {
                try err_out.print("error: --threads expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-n") and i + 1 < args.len) {
            opts.n_predict = std.fmt.parseInt(usize, args[i + 1], 10) catch {
                try err_out.print("error: -n expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-t") and i + 1 < args.len) {
            opts.load.sampling.temperature = std.fmt.parseFloat(f32, args[i + 1]) catch {
                try err_out.print("error: -t expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-k") and i + 1 < args.len) {
            opts.load.sampling.top_k = std.fmt.parseInt(usize, args[i + 1], 10) catch {
                try err_out.print("error: -k expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-p") and i + 1 < args.len) {
            opts.load.sampling.top_p = std.fmt.parseFloat(f32, args[i + 1]) catch {
                try err_out.print("error: -p expects a number, got '{s}'\n", .{args[i + 1]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            i += 1;
        } else if (std.mem.eql(u8, args[i], "-s") and i + 1 < args.len) {
            opts.load.sampling.seed = std.fmt.parseInt(u64, args[i + 1], 10) catch {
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

    return inference.run(arena, io, opts, out, err_out);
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
            const parts = try inference.renderChat(arena, source, context, err_out);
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

test {
    // CUDA 的宿主表记录也会链接进 CLI 测试，需要实例化同一份 Zig 导出符号。
    std.testing.refAllDecls(houtou.iq_tables);
    _ = @import("server/http.zig");
}
