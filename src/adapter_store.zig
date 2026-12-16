//! Adapter 版本目录与活动指针（`$WUKONG_HOME/tuning/` 约定）。
//!
//! 目录布局（与 docs/tuning-design.md §2.3 一致）：
//!   <root>/adapters/<adapter_id>/manifest.json
//!   <root>/adapters/<adapter_id>/<file>
//!   <root>/adapters/active.json
//!
//! 正式集成模式由悟空写 active.json，houtou 只读；独立开发模式的
//! `houtou adapter promote/rollback` 也使用同一套格式。

const std = @import("std");
const Io = std.Io;
const adapter = @import("adapter.zig");
const process_env = @import("process_env.zig");

const Allocator = std.mem.Allocator;

pub const StoreError = error{
    InvalidAdapterId,
    InvalidManifest,
    MissingManifest,
    ManifestAdapterMissing,
    ManifestHashMismatch,
    ManifestMetadataMismatch,
    InvalidAdapterFile,
    NoActiveAdapter,
    NoPreviousAdapter,
    MissingHomeDirectory,
    InvalidArgument,
};

pub const Manifest = struct {
    adapter_id: []const u8,
    file: []const u8,
    format: []const u8,
    method: []const u8,
    sha256: ?[]const u8 = null,
    rank: ?usize = null,
    alpha: ?f64 = null,
    dtype: ?[]const u8 = null,
    base_arch: ?[]const u8 = null,
    base_quant: ?[]const u8 = null,
};

pub const ActiveState = struct {
    active: ?[]const u8 = null,
    previous: ?[]const u8 = null,
};

/// 解析 tuning 根目录：显式 `--root` > `WUKONG_TUNING_ROOT` > `WUKONG_HOME/tuning`
/// > 平台默认状态目录下的 `wukong/tuning`。
pub fn resolveRoot(arena: Allocator, explicit: ?[]const u8) ![]const u8 {
    if (explicit) |r| {
        if (r.len == 0) return error.InvalidArgument;
        return arena.dupe(u8, r);
    }
    if (process_env.get("WUKONG_TUNING_ROOT")) |r| {
        if (r.len > 0) return arena.dupe(u8, r);
    }
    if (process_env.get("WUKONG_HOME")) |home| {
        if (home.len > 0) return std.fs.path.join(arena, &.{ home, "tuning" });
    }
    const builtin = @import("builtin");
    switch (builtin.os.tag) {
        .windows => {
            const base = process_env.get("LOCALAPPDATA") orelse return error.MissingHomeDirectory;
            return std.fs.path.join(arena, &.{ base, "wukong", "tuning" });
        },
        .macos => {
            const home = process_env.get("HOME") orelse return error.MissingHomeDirectory;
            return std.fs.path.join(arena, &.{ home, "Library", "Application Support", "wukong", "tuning" });
        },
        else => {
            if (process_env.get("XDG_STATE_HOME")) |xdg| {
                if (xdg.len > 0) return std.fs.path.join(arena, &.{ xdg, "wukong", "tuning" });
            }
            const home = process_env.get("HOME") orelse return error.MissingHomeDirectory;
            return std.fs.path.join(arena, &.{ home, ".local", "state", "wukong", "tuning" });
        },
    }
}

pub fn validateAdapterId(id: []const u8) !void {
    if (id.len == 0 or std.mem.eql(u8, id, ".") or std.mem.eql(u8, id, "..")) return error.InvalidAdapterId;
    for (id) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.')) return error.InvalidAdapterId;
    }
}

fn validateFileField(file: []const u8) !void {
    if (file.len == 0 or std.mem.eql(u8, file, ".") or std.mem.eql(u8, file, "..")) return error.InvalidManifest;
    if (std.fs.path.isAbsolute(file)) return error.InvalidManifest;
    for (file) |c| {
        if (c == '/' or c == '\\' or c == 0) return error.InvalidManifest;
    }
}

pub fn adaptersDir(arena: Allocator, root: []const u8) ![]const u8 {
    return std.fs.path.join(arena, &.{ root, "adapters" });
}

pub fn adapterDir(arena: Allocator, root: []const u8, id: []const u8) ![]const u8 {
    try validateAdapterId(id);
    return std.fs.path.join(arena, &.{ root, "adapters", id });
}

pub fn manifestPath(arena: Allocator, root: []const u8, id: []const u8) ![]const u8 {
    return std.fs.path.join(arena, &.{ try adapterDir(arena, root, id), "manifest.json" });
}

pub fn adapterFilePath(arena: Allocator, root: []const u8, id: []const u8, file: []const u8) ![]const u8 {
    try validateFileField(file);
    return std.fs.path.join(arena, &.{ try adapterDir(arena, root, id), file });
}

fn activePath(arena: Allocator, root: []const u8) ![]const u8 {
    return std.fs.path.join(arena, &.{ try adaptersDir(arena, root), "active.json" });
}

fn jsonString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

fn jsonFloat(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

pub fn readManifest(arena: Allocator, io: Io, root: []const u8, id: []const u8) !Manifest {
    try validateAdapterId(id);
    const path = try manifestPath(arena, root, id);
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(4 << 20)) catch |err|
        return switch (err) {
            error.FileNotFound => error.MissingManifest,
            else => err,
        };
    const val = std.json.parseFromSliceLeaky(std.json.Value, arena, data, .{ .allocate = .alloc_always }) catch return error.InvalidManifest;
    if (val != .object) return error.InvalidManifest;
    const obj = val.object;

    if (obj.get("schema")) |s| switch (s) {
        .integer => |i| if (i != 1) return error.InvalidManifest,
        else => return error.InvalidManifest,
    };
    const declared_id = jsonString(obj, "adapter_id") orelse id;
    if (!std.mem.eql(u8, declared_id, id)) return error.InvalidManifest;
    const file = jsonString(obj, "file") orelse return error.InvalidManifest;
    try validateFileField(file);
    const format = jsonString(obj, "format") orelse return error.InvalidManifest;
    if (!std.mem.eql(u8, format, "gguf")) return error.InvalidManifest;
    const method = jsonString(obj, "method") orelse "lora";
    if (!std.mem.eql(u8, method, "lora")) return error.InvalidManifest;

    var base_arch: ?[]const u8 = null;
    var base_quant: ?[]const u8 = null;
    if (obj.get("base")) |base_val| {
        if (base_val == .object) {
            base_arch = jsonString(base_val.object, "arch");
            base_quant = jsonString(base_val.object, "quant");
        } else if (base_val != .null) {
            return error.InvalidManifest;
        }
    }

    return .{
        .adapter_id = id,
        .file = file,
        .format = format,
        .method = method,
        .sha256 = jsonString(obj, "sha256"),
        .rank = jsonUsize(obj, "rank"),
        .alpha = jsonFloat(obj, "alpha"),
        .dtype = jsonString(obj, "dtype"),
        .base_arch = base_arch,
        .base_quant = base_quant,
    };
}

pub fn readActive(arena: Allocator, io: Io, root: []const u8) !ActiveState {
    const path = try activePath(arena, root);
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20)) catch |err|
        return switch (err) {
            error.FileNotFound => ActiveState{},
            else => err,
        };
    const val = std.json.parseFromSliceLeaky(std.json.Value, arena, data, .{ .allocate = .alloc_always }) catch return error.InvalidManifest;
    if (val != .object) return error.InvalidManifest;
    const obj = val.object;
    var active: ?[]const u8 = null;
    var previous: ?[]const u8 = null;
    if (obj.get("active")) |v| switch (v) {
        .string => |s| {
            try validateAdapterId(s);
            active = s;
        },
        .null => {},
        else => return error.InvalidManifest,
    };
    if (obj.get("previous")) |v| switch (v) {
        .string => |s| {
            try validateAdapterId(s);
            previous = s;
        },
        .null => {},
        else => return error.InvalidManifest,
    };
    return .{ .active = active, .previous = previous };
}

fn writeActive(arena: Allocator, io: Io, root: []const u8, active: []const u8, previous: ?[]const u8) !void {
    try validateAdapterId(active);
    if (previous) |p| try validateAdapterId(p);
    const dir_path = try adaptersDir(arena, root);
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    const json = try std.json.Stringify.valueAlloc(arena, .{
        .schema = @as(u32, 1),
        .active = active,
        .previous = previous,
        .updated_at = Io.Timestamp.now(io, .real).toSeconds(),
    }, .{});
    const tmp_path = try std.fs.path.join(arena, &.{ dir_path, "active.json.tmp" });
    const path = try activePath(arena, root);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp_path, .data = json });
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
}

pub fn sha256Hex(data: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    const chars = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = chars[b >> 4];
        out[i * 2 + 1] = chars[b & 15];
    }
    return out;
}

/// 校验候选 adapter 并原子更新 `active.json`。保留旧 active 为 previous。
pub fn promote(arena: Allocator, io: Io, root: []const u8, id: []const u8) !void {
    const manifest = try readManifest(arena, io, root, id);
    const file_path = try adapterFilePath(arena, root, id, manifest.file);
    const data = std.Io.Dir.cwd().readFileAlloc(io, file_path, arena, .limited(adapter.max_adapter_bytes)) catch |err|
        return switch (err) {
            error.FileNotFound => error.ManifestAdapterMissing,
            else => err,
        };
    if (manifest.sha256) |want| {
        const got = sha256Hex(data);
        if (!std.ascii.eqlIgnoreCase(want, &got)) return error.ManifestHashMismatch;
    }

    // 解析 adapter GGUF 并核对 manifest 中声明的元数据，避免把坏文件设为活动版本。
    var ad = adapter.Adapter.parse(arena, data) catch return error.InvalidAdapterFile;
    defer ad.deinit();
    if (manifest.base_arch) |arch| {
        if (!std.ascii.eqlIgnoreCase(ad.base_arch, arch)) return error.ManifestMetadataMismatch;
    }
    if (manifest.base_quant) |q| {
        if (!std.ascii.eqlIgnoreCase(ad.base_quant, q)) return error.ManifestMetadataMismatch;
    }
    if (manifest.rank) |r| {
        if (ad.layers.len > 0 and ad.layers[0].rank != r) return error.ManifestMetadataMismatch;
    }
    if (manifest.alpha) |a| {
        if (@abs(ad.alpha - @as(f32, @floatCast(a))) > 1e-6 * @max(1, @abs(ad.alpha))) return error.ManifestMetadataMismatch;
    }

    const state = try readActive(arena, io, root);
    const previous: ?[]const u8 = if (state.active) |old|
        (if (std.mem.eql(u8, old, id)) state.previous else old)
    else
        null;
    try writeActive(arena, io, root, id, previous);
}

/// 回滚到 previous；active 与 previous 交换，便于再次回滚。
pub fn rollback(arena: Allocator, io: Io, root: []const u8) ![]const u8 {
    const state = try readActive(arena, io, root);
    const prev = state.previous orelse return error.NoPreviousAdapter;
    try validateAdapterId(prev);
    // 回滚前确认 previous 仍存在且 manifest 合法；不合法则拒绝切换。
    _ = try readManifest(arena, io, root, prev);
    try writeActive(arena, io, root, prev, state.active);
    return prev;
}

/// 按 active.json -> manifest -> adapter 文件解析当前活动 adapter 的路径。
pub fn activeAdapterFile(arena: Allocator, io: Io, root: []const u8) ![]const u8 {
    const state = try readActive(arena, io, root);
    const id = state.active orelse return error.NoActiveAdapter;
    const manifest = try readManifest(arena, io, root, id);
    const path = try adapterFilePath(arena, root, id, manifest.file);
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| return switch (err) {
        error.FileNotFound => error.ManifestAdapterMissing,
        else => err,
    };
    return path;
}

pub fn listAdapterIds(arena: Allocator, io: Io, root: []const u8) ![][]const u8 {
    var ids: std.ArrayList([]const u8) = .empty;
    const dir_path = try adaptersDir(arena, root);
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| return switch (err) {
        error.FileNotFound => ids.toOwnedSlice(arena),
        else => err,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .directory) continue;
        validateAdapterId(e.name) catch continue;
        try ids.append(arena, try arena.dupe(u8, e.name));
    }
    std.mem.sort([]const u8, ids.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return ids.toOwnedSlice(arena);
}

test "adapter store: promote/rollback/active 与原子指针" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..n];

    const in_dim = 2;
    const out_dim = 2;
    const rank = 1;
    const aval = [_]f32{ 0.5, -0.25 };
    const bval = [_]f32{ 0.25, -0.25 };
    const layer = [_]adapter.Layer{.{ .target = @constCast("blk.0.ffn_gate.weight"), .rank = rank, .alpha = 2, .scale = 2, .in_dim = in_dim, .out_dim = out_dim, .a = @constCast(&aval), .b = @constCast(&bval) }};

    for ([_][]const u8{ "adapter-0001", "adapter-0002" }) |id| {
        const rel_dir = try std.fs.path.join(a, &.{ "adapters", id });
        try tmp.dir.createDirPath(io, rel_dir);
        const ad_path = try adapterFilePath(a, root, id, "adapter.gguf");
        try adapter.writeFile(a, io, ad_path, "qwen35", "IQ3_XXS", null, 2, .f32, &layer);
        const manifest = try std.fmt.allocPrint(a,
            "{{\"schema\":1,\"adapter_id\":\"{s}\",\"format\":\"gguf\",\"method\":\"lora\",\"file\":\"adapter.gguf\",\"rank\":1,\"alpha\":2,\"base\":{{\"arch\":\"qwen35\",\"quant\":\"IQ3_XXS\"}}}}",
            .{id});
        const mpath = try manifestPath(a, root, id);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = mpath, .data = manifest });
    }

    try promote(a, io, root, "adapter-0001");
    try std.testing.expect(std.mem.endsWith(u8, try activeAdapterFile(a, io, root), "/adapters/adapter-0001/adapter.gguf"));
    try promote(a, io, root, "adapter-0002");
    try std.testing.expect(std.mem.endsWith(u8, try activeAdapterFile(a, io, root), "/adapters/adapter-0002/adapter.gguf"));
    const state = try readActive(a, io, root);
    try std.testing.expectEqualStrings("adapter-0002", state.active.?);
    try std.testing.expectEqualStrings("adapter-0001", state.previous.?);
    const back = try rollback(a, io, root);
    try std.testing.expectEqualStrings("adapter-0001", back);
    try std.testing.expect(std.mem.endsWith(u8, try activeAdapterFile(a, io, root), "/adapters/adapter-0001/adapter.gguf"));

    const ids = try listAdapterIds(a, io, root);
    try std.testing.expectEqual(@as(usize, 2), ids.len);
    try std.testing.expectEqualStrings("adapter-0001", ids[0]);

    // 不存在的 adapter / 非法 id 必须拒绝。
    try std.testing.expectError(error.MissingManifest, promote(a, io, root, "adapter-9999"));
    try std.testing.expectError(error.InvalidAdapterId, promote(a, io, root, "../bad"));
}

test "adapter store: manifest 校验失败与 hash 不符不改变 active" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..n];
    try tmp.dir.createDirPath(io, "adapters/bad");
    const ad_path = try adapterFilePath(a, root, "bad", "adapter.gguf");
    const aval = [_]f32{0.5};
    const bval = [_]f32{0.25};
    const layer = [_]adapter.Layer{.{ .target = @constCast("blk.0.ffn_gate.weight"), .rank = 1, .alpha = 2, .scale = 2, .in_dim = 1, .out_dim = 1, .a = @constCast(&aval), .b = @constCast(&bval) }};
    try adapter.writeFile(a, io, ad_path, "qwen35", "IQ3_XXS", null, 2, .f32, &layer);
    const manifest = "{\"schema\":1,\"adapter_id\":\"bad\",\"format\":\"gguf\",\"method\":\"lora\",\"file\":\"adapter.gguf\",\"sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"base\":{\"arch\":\"qwen35\",\"quant\":\"IQ3_XXS\"}}";
    const mpath = try manifestPath(a, root, "bad");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = mpath, .data = manifest });
    try std.testing.expectError(error.ManifestHashMismatch, promote(a, io, root, "bad"));
    try std.testing.expectError(error.NoActiveAdapter, activeAdapterFile(a, io, root));
}
