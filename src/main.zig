const std = @import("std");
const Io = std.Io;

const houtou = @import("houtou");
const inspect = @import("cli/inspect.zig");
const inference_args = @import("cli/inference_args.zig");
const caps = @import("cli/caps.zig");
const adapter_cli = @import("cli/adapter.zig");

const inference = @import("cli/inference.zig");

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

pub fn main(init: std.process.Init) !void {
    // 提前加载 CUDA 模块，避免 cuBLAS 首个 GEMM 的惰性加载阻塞在预填充中。
    if (comptime @import("builtin").os.tag != .windows) {
        if (init.environ_map.get("CUDA_MODULE_LOADING") == null)
            _ = setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    }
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
            \\       {s} tui <file.gguf> [-n N] [--ctx-size N] [sampling/backend options]
            \\       {s} chat <file.gguf> <context.json> [-n N] [--ctx-size N] [--timings]
            \\       {s} serve <file.gguf> [--host IP] [--port N] [--model NAME] [--mmproj FILE]
            \\       {s} caps [--json]
            \\       {s} adapter list|promote|rollback|active [--root DIR]
            \\
        , .{ args[0], args[0], args[0], args[0], args[0], args[0], args[0] });
        try err_out.flush();
        return error.MissingArgument;
    }

    if (std.mem.eql(u8, args[1], "run") or std.mem.eql(u8, args[1], "chat") or std.mem.eql(u8, args[1], "serve") or std.mem.eql(u8, args[1], "tui")) {
        return inference_args.run(arena, io, args, out, err_out);
    }
    if (std.mem.eql(u8, args[1], "caps")) {
        return caps.run(args, out, err_out);
    }
    if (std.mem.eql(u8, args[1], "adapter")) {
        return adapter_cli.run(arena, io, args, out, err_out);
    }

    return inspect.run(arena, io, args, out, err_out);
}

test {
    // CUDA 的宿主表记录也会链接进 CLI 测试，需要实例化同一份 Zig 导出符号。
    std.testing.refAllDecls(houtou.iq_tables);
    _ = @import("server/http.zig");
}
