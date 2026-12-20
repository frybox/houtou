const std = @import("std");
const Io = std.Io;
const houtou = @import("houtou");
const chat = @import("chat_template.zig");

pub fn run(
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

    // 目录（HF safetensors / Mistral）走统一模型源：打印配置摘要，支持模板与分词。
    if (Io.Dir.cwd().statFile(io, path, .{})) |st| {
        if (st.kind == .directory) {
            var loaded = try houtou.model_source.load(arena, io, path);
            defer loaded.source.deinit(io);
            if (chat_template or render_path != null) {
                const source = loaded.chat_template orelse {
                    try err_out.print("error: {s} has no chat template\n", .{path});
                    return error.MissingChatTemplate;
                };
                if (render_path) |json_path| {
                    const data = try Io.Dir.cwd().readFileAlloc(io, json_path, arena, .unlimited);
                    const context = std.json.parseFromSliceLeaky(std.json.Value, arena, data, .{}) catch |e| {
                        try err_out.print("invalid JSON in {s}: {s}\n", .{ json_path, @errorName(e) });
                        return e;
                    };
                    const parts = try chat.render(arena, source, context, err_out);
                    if (chat_ids) {
                        var tokenizer = try houtou.tokenizer.Tokenizer.initFromSource(arena, io, &loaded);
                        defer tokenizer.deinit();
                        const ids = try tokenizer.encodeParts(arena, parts);
                        try std.json.Stringify.value(ids, .{}, out);
                        try out.writeAll("\n");
                    } else for (parts) |part| try out.writeAll(part.bytes);
                } else try out.writeAll(source);
                try out.flush();
                return;
            }
            try out.print("dir {s}\n", .{path});
            try out.print("format: {s}  config: {s}  architecture: {s}\n", .{ @tagName(loaded.config_format), @tagName(loaded.config_format), loaded.architecture });
            try out.print("tensors: {d}\n", .{loaded.tensor_count});
            if (full) {
                if (loaded.safetensorsStore()) |store| {
                    for (store.tensors) |t| try out.print("  {s} {s} {any}\n", .{ t.name, t.dtype.name(), t.shape });
                }
            }
            try out.flush();
            return;
        }
    } else |_| {}

    // 从当前目录打开也支持绝对路径，两种路径都使用只读映射。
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

    var g = houtou.gguf.parse(arena, mm.memory) catch |e| {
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
            const parts = try chat.render(arena, source, context, err_out);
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

    try out.print("file {s}\n", .{path});
    if (full) try g.printFull(out) else try g.print(out);

    try out.flush();
}
