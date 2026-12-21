const std = @import("std");
const Io = std.Io;
const houtou = @import("houtou");
const inference = @import("inference.zig");
const tui = @import("tui.zig");

fn parseVram(value: []const u8) !usize {
    const digits = std.mem.indexOfNone(u8, value, "0123456789") orelse value.len;
    const units = [_]struct { name: []const u8, bytes: usize }{
        .{ .name = "B", .bytes = 1 },
        .{ .name = "MB", .bytes = 1_000_000 },
        .{ .name = "GB", .bytes = 1_000_000_000 },
        .{ .name = "MiB", .bytes = 1 << 20 },
        .{ .name = "GiB", .bytes = 1 << 30 },
    };
    const size = std.fmt.parseInt(usize, value[0..digits], 10) catch return error.InvalidVramLimit;
    if (size == 0) return error.InvalidVramLimit;
    for (units) |unit| {
        if (std.ascii.eqlIgnoreCase(value[digits..], unit.name))
            return std.math.mul(usize, size, unit.bytes) catch error.InvalidVramLimit;
    }
    return error.InvalidVramLimit;
}

pub fn run(
    arena: std.mem.Allocator,
    io: Io,
    args: []const [:0]const u8,
    out: *Io.Writer,
    err_out: *Io.Writer,
) !void {
    const serving = std.mem.eql(u8, args[1], "serve");
    const tui_cmd = std.mem.eql(u8, args[1], "tui");
    if (args.len < (if (serving or tui_cmd) @as(usize, 3) else 4)) {
        try err_out.print(
            "usage: {s} run <file.gguf> <prompt> [-n N] [-t TEMPERATURE] [-k K] [-p P] [-s SEED]\n" ++
                "       {s} tui <file.gguf> [same sampling/backend options; interactive chat]\n" ++
                "  -n  predict N new tokens (default: until the context fills)\n" ++
                "  -t  temperature; 0 (default) = greedy argmax\n" ++
                "  -k  top-k cutoff (0 = off, default)\n" ++
                "  -p  top-p / nucleus cutoff in (0,1); <=0 or >=1 = off (default)\n" ++
                "  -s  PRNG seed for sampling (default 12345)\n" ++
                "  --threads N  intra-op worker count (0 = default)\n" ++
                "  --ctx-size N  context size (KV capacity, default 4096)\n" ++
                "  --tokens-file FILE  comma or whitespace separated token IDs (run only)\n" ++
                "  --dspark FILE  DSpark / DFlash2 draft GGUF（Muse-Glimmer 贪心推测解码）\n" ++
                "  --draft-max N  maximum DSpark proposals per round (CUDA default 1, CPU default 2)\n" ++
                "  --max-vram SIZE  Qwen4exp CUDA VRAM limit, e.g. 6GB or 6GiB\n" ++
                "  --no-stage  Qwen4exp: disable multi-GPU pipeline parallelism\n" ++
                "  --batch-k N  Qwen4exp prefill batch width (1..32768, default per engine)\n" ++
                "  --backend cpu|cuda  default: cuda in CUDA builds (WUKONG_BACKEND)\n" ++
                "  --no-spec  disable automatic DSpark/MTP (WUKONG_SPEC=0)\n" ++
                "  --kv-type f32|f16|q8_0|q4_0  KV cache format for the\n" ++
                "      full-attention layers (default: f16)\n" ++
                "  --adapter FILE|active  LoRA adapter GGUF，或从活动指针目录解析 active（当前仅 qwen35）\n" ++
                "  --tuning-root DIR  调推状态根目录（默认 $WUKONG_HOME/tuning 或平台状态目录）\n",
            .{args[0], args[0]},
        );
        try err_out.flush();
        return error.MissingArgument;
    }
    var opts: inference.Options = .{
        .mode = if (serving) .serve else if (std.mem.eql(u8, args[1], "chat")) .chat else .run,
        .path = args[2],
        .text = if (serving or tui_cmd) "" else args[3],
        .model = std.fs.path.basename(args[2]),
    };
    const backend_name = houtou.process_env.get("WUKONG_BACKEND") orelse if (houtou.backend.cuda_built) "cuda" else "cpu";
    opts.load.backend_kind = std.meta.stringToEnum(houtou.backend.Kind, backend_name) orelse {
        try err_out.writeAll("WUKONG_BACKEND expects cpu or cuda\n");
        return error.InvalidArgument;
    };
    opts.speculate = !std.mem.eql(u8, houtou.process_env.get("WUKONG_SPEC") orelse "1", "0");
    var tuning_root: ?[]const u8 = null;
    var i: usize = if (serving or tui_cmd) 3 else 4;
    while (i < args.len) : (i += 1) {
        if ((opts.mode == .chat or tui_cmd) and std.mem.eql(u8, args[i], "--timings")) {
            opts.timings = true;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--ctx-size")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.load.context_size = try std.fmt.parseInt(u32, args[i], 10);
            if (opts.load.context_size.? == 0) return error.InvalidArgument;
            continue;
        }
        if (opts.mode == .run and std.mem.eql(u8, args[i], "--tokens-file")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.tokens_file = args[i];
            continue;
        }
        if (std.mem.eql(u8, args[i], "--max-vram")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.load.max_vram = parseVram(args[i]) catch {
                try err_out.print("error: --max-vram expects a positive integer with B, MB, GB, MiB, or GiB, got '{s}'\n", .{args[i]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            continue;
        }
        if (std.mem.eql(u8, args[i], "--no-stage")) {
            opts.load.no_stage = true;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--batch-k")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.load.batch_k = std.fmt.parseInt(usize, args[i], 10) catch {
                try err_out.print("error: --batch-k expects a positive integer, got '{s}'\n", .{args[i]});
                try err_out.flush();
                return error.InvalidArgument;
            };
            if (opts.load.batch_k.? == 0 or opts.load.batch_k.? > 32768) {
                try err_out.writeAll("error: --batch-k must be in 1..32768\n");
                try err_out.flush();
                return error.InvalidArgument;
            }
            continue;
        }
        if (std.mem.eql(u8, args[i], "--no-spec")) {
            opts.speculate = false;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--adapter")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            opts.load.adapter_path = args[i];
            continue;
        }
        if (std.mem.eql(u8, args[i], "--tuning-root")) {
            i += 1;
            if (i >= args.len) return error.MissingArgument;
            tuning_root = args[i];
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

    if (opts.load.adapter_path) |ap| {
        if (std.mem.eql(u8, ap, "active")) {
            const root = houtou.adapter_store.resolveRoot(arena, tuning_root) catch |err| {
                try err_out.print("error: failed to resolve tuning root: {s}\n", .{@errorName(err)});
                try err_out.flush();
                return err;
            };
            opts.load.adapter_path = houtou.adapter_store.activeAdapterFile(arena, io, root) catch |err| {
                try err_out.print("error: failed to resolve active adapter: {s}\n", .{@errorName(err)});
                try err_out.flush();
                return err;
            };
        }
    }

    if (tui_cmd) return tui.run(arena, io, opts, out, err_out);
    return inference.run(arena, io, opts, out, err_out);
}
