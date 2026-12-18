//! Safetensors 模型权重容器解析器。
//!
//! 文件布局：前 8 字节是 little-endian 的 header 长度；随后是该长度的 UTF-8
//! JSON header；再后是张量数据区。header 中每个张量只有 `dtype`、`shape`
//! （PyTorch 顺序：最外层在前）、`data_offsets`（相对数据区的 `[start, end)`）。
//! 模型超参数不在 safetensors 里，而由 `model_source.zig` 读取
//! `config.json` / `params.json`。
//!
//! 本模块只负责容器与零拷贝视图：单文件、多分片、`model.safetensors.index.json`
//! 以及目录扫描。所有指针都借用 mmap，FileSet 拥有 mmap 的生命周期。
const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const SafetensorsError = error{
    BadHeaderLength,
    InvalidHeader,
    UnsupportedDtype,
    InvalidTensorShape,
    InvalidDataOffsets,
    DuplicateTensor,
    MissingIndex,
    InvalidIndex,
    MissingTensor,
    UnexpectedEof,
    FileOpenFailed,
    DirectoryOpenFailed,
};

/// safetensors header 支持的标量 dtype。
pub const DType = enum {
    f64,
    f32,
    f16,
    bf16,
    i64,
    i32,
    i16,
    i8,
    u8,
    bool_,
    f8_e4m3,
    f8_e5m2,

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .f64 => "F64",
            .f32 => "F32",
            .f16 => "F16",
            .bf16 => "BF16",
            .i64 => "I64",
            .i32 => "I32",
            .i16 => "I16",
            .i8 => "I8",
            .u8 => "U8",
            .bool_ => "BOOL",
            .f8_e4m3 => "F8_E4M3",
            .f8_e5m2 => "F8_E5M2",
        };
    }

    pub fn parse(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "F64")) return .f64;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I16")) return .i16;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .f8_e4m3;
        if (std.mem.eql(u8, s, "F8_E4M3FN")) return .f8_e4m3;
        if (std.mem.eql(u8, s, "F8_E5M2")) return .f8_e5m2;
        return null;
    }

    pub fn byteWidth(self: DType) usize {
        return switch (self) {
            .f64, .i64 => 8,
            .f32, .i32 => 4,
            .f16, .bf16, .i16 => 2,
            .i8, .u8, .bool_, .f8_e4m3, .f8_e5m2 => 1,
        };
    }

    pub fn isFloat(self: DType) bool {
        return switch (self) {
            .f64, .f32, .f16, .bf16, .f8_e4m3, .f8_e5m2 => true,
            else => false,
        };
    }
};

pub const Tensor = struct {
    name: []const u8,
    dtype: DType,
    /// PyTorch/HF 顺序：最外层维在前，例如 `[out, in]`。
    shape: []const u64,
    /// 所在 shard 的下标（`FileSet.shards`）。
    shard: usize,
    /// 相对该 shard 数据区起点的字节偏移。
    offset: u64,
    /// 张量字节数。
    nbytes: u64,

    pub fn nElems(self: Tensor) u64 {
        var n: u64 = 1;
        for (self.shape) |d| n *= d;
        return n;
    }

    pub fn rank(self: Tensor) usize {
        return self.shape.len;
    }
};

pub const Shard = struct {
    /// shard 文件名（不含目录）。
    name: []const u8,
    data_offset: usize,
    memory: []const u8,
};

pub const FileSet = struct {
    allocator: Allocator,
    directory: []const u8,
    shards: []Shard,
    maps: []Io.File.MemoryMap,
    tensors: []Tensor,
    name_index: std.StringHashMapUnmanaged(usize) = .empty,
    indexed: bool = false,

    pub const LoadError = SafetensorsError || Allocator.Error || Io.File.OpenError || Io.Dir.OpenError || Io.File.StatError || Io.File.MemoryMap.CreateError || Io.Dir.ReadFileAllocError || Io.Dir.Iterator.Error;

    pub fn deinit(self: *FileSet, io: Io) void {
        for (self.maps) |*m| m.destroy(io);
        self.allocator.free(self.maps);
        for (self.shards) |s| self.allocator.free(s.name);
        self.allocator.free(self.shards);
        for (self.tensors) |t| {
            self.allocator.free(t.name);
            self.allocator.free(t.shape);
        }
        self.allocator.free(self.tensors);
        self.name_index.deinit(self.allocator);
        self.allocator.free(self.directory);
    }

    pub fn findTensor(self: *const FileSet, name: []const u8) ?*const Tensor {
        const i = self.name_index.get(name) orelse return null;
        return &self.tensors[i];
    }

    /// 张量的原始字节；返回值借用 shard 数据区，零拷贝。
    pub fn tensorData(self: *const FileSet, t: *const Tensor) SafetensorsError![]const u8 {
        if (t.shard >= self.shards.len) return error.InvalidDataOffsets;
        const s = self.shards[t.shard];
        const start: usize = @intCast(t.offset);
        const len: usize = @intCast(t.nbytes);
        if (start > s.memory.len or len > s.memory.len - start) return error.UnexpectedEof;
        return s.memory[start..][0..len];
    }

    pub fn tensorDataByName(self: *const FileSet, name: []const u8) SafetensorsError![]const u8 {
        const t = self.findTensor(name) orelse return error.MissingTensor;
        return self.tensorData(t);
    }

    /// 给定 tensor，按行主序取第 `row` 行（仅适用于二维/多维张量的最外层维）。
    pub fn rowData(self: *const FileSet, t: *const Tensor, row: usize) SafetensorsError![]const u8 {
        if (t.shape.len == 0 or row >= t.shape[0]) return error.InvalidTensorShape;
        var row_elems: u64 = 1;
        for (t.shape[1..]) |d| row_elems *= d;
        const row_bytes: usize = @intCast(row_elems * t.dtype.byteWidth());
        const data = try self.tensorData(t);
        const start = row * row_bytes;
        if (start > data.len or row_bytes > data.len - start) return error.UnexpectedEof;
        return data[start..][0..row_bytes];
    }
};

fn parseShape(allocator: Allocator, value: std.json.Value) ![]u64 {
    if (value != .array) return error.InvalidTensorShape;
    const out = try allocator.alloc(u64, value.array.items.len);
    errdefer allocator.free(out);
    for (value.array.items, 0..) |item, i| {
        if (item != .integer or item.integer < 0) return error.InvalidTensorShape;
        out[i] = @intCast(item.integer);
    }
    return out;
}

fn parseOffsets(value: std.json.Value) SafetensorsError!struct { start: u64, end: u64 } {
    if (value != .array or value.array.items.len != 2) return error.InvalidDataOffsets;
    const a = value.array.items[0];
    const b = value.array.items[1];
    if (a != .integer or b != .integer or a.integer < 0 or b.integer < 0 or b.integer < a.integer) return error.InvalidDataOffsets;
    return .{ .start = @intCast(a.integer), .end = @intCast(b.integer) };
}

const ParsedShard = struct {
    map: Io.File.MemoryMap,
    data_offset: usize,
    tensors: []Tensor,
};

fn parseShard(allocator: Allocator, io: Io, path: []const u8, shard_index: usize) !ParsedShard {
    const file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.size < 8) return error.BadHeaderLength;
    const map = try file.createMemoryMap(io, .{
        .len = @intCast(st.size),
        .populate = false,
        .protection = .{ .read = true },
    });
    errdefer {
        var m = map;
        m.destroy(io);
    }
    const data = map.memory;
    const header_len_u64 = std.mem.readInt(u64, data[0..8], .little);
    if (header_len_u64 > data.len - 8) return error.BadHeaderLength;
    const header_len: usize = @intCast(header_len_u64);
    const header_bytes = data[8 .. 8 + header_len];
    const data_offset = 8 + header_len;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, header_bytes, .{ .allocate = .alloc_always }) catch return error.InvalidHeader;
    defer parsed.deinit();
    return parseHeaderObject(allocator, &parsed.value, shard_index, data_offset, data.len, map) catch |err| {
        var m = map;
        m.destroy(io);
        return err;
    };
}

fn parseHeaderObject(allocator: Allocator, value: *const std.json.Value, shard_index: usize, data_offset: usize, data_len: usize, map: Io.File.MemoryMap) !ParsedShard {
    if (value.* != .object) return error.InvalidHeader;
    var tensors: std.ArrayList(Tensor) = .empty;
    errdefer {
        for (tensors.items) |t| {
            allocator.free(t.name);
            allocator.free(t.shape);
        }
        tensors.deinit(allocator);
    }
    var it = value.object.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        if (entry.value_ptr.* != .object) return error.InvalidHeader;
        const obj = entry.value_ptr.object;
        const dtype_v = obj.get("dtype") orelse return error.InvalidHeader;
        if (dtype_v != .string) return error.InvalidHeader;
        const dtype = DType.parse(dtype_v.string) orelse return error.UnsupportedDtype;
        const shape_v = obj.get("shape") orelse return error.InvalidHeader;
        const shape = try parseShape(allocator, shape_v);
        errdefer allocator.free(shape);
        const offsets_v = obj.get("data_offsets") orelse return error.InvalidHeader;
        const offs = try parseOffsets(offsets_v);
        const nbytes = offs.end - offs.start;
        var n_elems: u64 = 1;
        for (shape) |d| n_elems = std.math.mul(u64, n_elems, d) catch return error.InvalidTensorShape;
        const expected = std.math.mul(u64, n_elems, dtype.byteWidth()) catch return error.InvalidDataOffsets;
        if (expected != nbytes) return error.InvalidDataOffsets;
        if (data_offset > data_len or offs.end > data_len - data_offset) return error.UnexpectedEof;
        const name_copy = try allocator.dupe(u8, name);
        errdefer allocator.free(name_copy);
        try tensors.append(allocator, .{
            .name = name_copy,
            .dtype = dtype,
            .shape = shape,
            .shard = shard_index,
            .offset = offs.start,
            .nbytes = nbytes,
        });
    }
    return .{ .map = map, .data_offset = data_offset, .tensors = try tensors.toOwnedSlice(allocator) };
}

fn readIndexFiles(allocator: Allocator, io: Io, index_path: []const u8) ![][]const u8 {
    const raw = try Io.Dir.cwd().readFileAlloc(io, index_path, allocator, .limited(256 << 20));
    defer allocator.free(raw);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{ .allocate = .alloc_always }) catch return error.InvalidIndex;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidIndex;
    const wm_v = parsed.value.object.get("weight_map") orelse return error.InvalidIndex;
    if (wm_v != .object) return error.InvalidIndex;
    var seen = std.StringHashMapUnmanaged(void){};
    defer seen.deinit(allocator);
    var files: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    var it = wm_v.object.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* != .string) return error.InvalidIndex;
        const file = entry.value_ptr.string;
        if (seen.contains(file)) continue;
        try seen.put(allocator, file, {});
        try files.append(allocator, try allocator.dupe(u8, file));
    }
    if (files.items.len == 0) return error.InvalidIndex;
    std.mem.sort([]const u8, files.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);
    return try files.toOwnedSlice(allocator);
}

fn joinPath(allocator: Allocator, dir: []const u8, name: []const u8) ![]u8 {
    if (dir.len == 0) return allocator.dupe(u8, name);
    if (dir[dir.len - 1] == '/') return std.fmt.allocPrint(allocator, "{s}{s}", .{ dir, name });
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, name });
}

/// 从目录加载 safetensors 权重。
///
/// 查找顺序：
///   1. `model.safetensors.index.json`（多分片）
///   2. 单个 `model.safetensors` / `consolidated.safetensors`
///   3. 按文件名排序的全部 `*.safetensors`
pub fn loadDir(allocator: Allocator, io: Io, directory: []const u8) !FileSet {
    const dir_path = try allocator.dupe(u8, directory);
    errdefer allocator.free(dir_path);
    var names: std.ArrayList([]const u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var dir_handle = Io.Dir.cwd().openDir(io, directory, .{ .iterate = true }) catch return error.DirectoryOpenFailed;
    defer dir_handle.close(io);
    var it = dir_handle.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        try names.append(allocator, try allocator.dupe(u8, entry.name));
    }

    var shard_names: std.ArrayList([]const u8) = .empty;
    defer {
        for (shard_names.items) |n| allocator.free(n);
        shard_names.deinit(allocator);
    }
    var indexed = false;
    for (names.items) |n| {
        if (std.mem.eql(u8, n, "model.safetensors.index.json")) {
            const index_path = try joinPath(allocator, directory, n);
            defer allocator.free(index_path);
            const files = try readIndexFiles(allocator, io, index_path);
            defer {
                for (files) |f| allocator.free(f);
                allocator.free(files);
            }
            for (files) |f| try shard_names.append(allocator, try allocator.dupe(u8, f));
            indexed = true;
            break;
        }
    }
    if (!indexed) {
        var candidates: std.ArrayList([]const u8) = .empty;
        defer candidates.deinit(allocator);
        for (names.items) |n| {
            if (std.mem.endsWith(u8, n, ".safetensors")) try candidates.append(allocator, n);
        }
        if (candidates.items.len == 0) return error.MissingIndex;
        std.mem.sort([]const u8, candidates.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        var chosen: ?[]const u8 = null;
        for (candidates.items) |c| {
            if (std.mem.eql(u8, c, "model.safetensors") or std.mem.eql(u8, c, "consolidated.safetensors")) {
                chosen = c;
                break;
            }
        }
        if (chosen) |c| {
            try shard_names.append(allocator, try allocator.dupe(u8, c));
        } else {
            for (candidates.items) |c| try shard_names.append(allocator, try allocator.dupe(u8, c));
        }
    }

    var maps: std.ArrayList(Io.File.MemoryMap) = .empty;
    errdefer {
        for (maps.items) |*m| m.destroy(io);
        maps.deinit(allocator);
    }
    var shards: std.ArrayList(Shard) = .empty;
    errdefer {
        for (shards.items) |s| allocator.free(s.name);
        shards.deinit(allocator);
    }
    var all_tensors: std.ArrayList(Tensor) = .empty;
    errdefer {
        for (all_tensors.items) |t| {
            allocator.free(t.name);
            allocator.free(t.shape);
        }
        all_tensors.deinit(allocator);
    }

    for (shard_names.items, 0..) |name, si| {
        const path = try joinPath(allocator, directory, name);
        defer allocator.free(path);
        const ps = try parseShard(allocator, io, path, si);
        try maps.append(allocator, ps.map);
        try shards.append(allocator, .{
            .name = try allocator.dupe(u8, name),
            .memory = ps.map.memory[ps.data_offset..],
            .data_offset = ps.data_offset,
        });
        for (ps.tensors) |t| try all_tensors.append(allocator, t);
        allocator.free(ps.tensors);
    }

    const tensors = try all_tensors.toOwnedSlice(allocator);
    errdefer {
        for (tensors) |t| {
            allocator.free(t.name);
            allocator.free(t.shape);
        }
        allocator.free(tensors);
    }
    var index = std.StringHashMapUnmanaged(usize){};
    errdefer index.deinit(allocator);
    for (tensors, 0..) |t, i| {
        if (index.contains(t.name)) return error.DuplicateTensor;
        try index.put(allocator, t.name, i);
    }
    return .{
        .allocator = allocator,
        .directory = dir_path,
        .shards = try shards.toOwnedSlice(allocator),
        .maps = try maps.toOwnedSlice(allocator),
        .tensors = tensors,
        .name_index = index,
        .indexed = indexed,
    };
}

// ---------------------------------------------------------------------------
// 测试辅助：在内存里生成 safetensors 文件
// ---------------------------------------------------------------------------

fn writeSafetensorsFile(allocator: Allocator, io: Io, dir: Io.Dir, name: []const u8, json_header: []const u8, data: []const u8) !void {
    const file = try dir.createFile(io, name, .{});
    defer file.close(io);
    var w = file.writer(io, &.{});
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, json_header.len, .little);
    try w.interface.writeAll(&len_buf);
    try w.interface.writeAll(json_header);
    try w.interface.writeAll(data);
    try w.interface.flush();
    _ = allocator;
}

test "safetensors: 解析单文件、多 shard、index 与零拷贝取行" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // 用 2 个 BF16 元素（4 字节）作为一个张量。
    const bf = [_]u8{ 0x00, 0x3f, 0x00, 0x40 };
    const bf2 = bf ++ bf;
    const f32_bytes = [_]u8{ 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40 };
    // 写两个分片：shard1 放 a.weight，shard2 放 bias；index 用文件名映射。
    const header_sh1 =
        \\{"a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}
    ;
    const header_sh2 =
        \\{"bias":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    try writeSafetensorsFile(a, io, tmp.dir, "model-00001-of-00002.safetensors", header_sh1, &bf2);
    try writeSafetensorsFile(a, io, tmp.dir, "model-00002-of-00002.safetensors", header_sh2, &f32_bytes);
    const index =
        \\{"metadata":{},"weight_map":{"a.weight":"model-00001-of-00002.safetensors","bias":"model-00002-of-00002.safetensors"}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &dir_buf);
    var fs = try loadDir(a, io, dir_buf[0..n]);
    defer fs.deinit(io);
    try std.testing.expect(fs.indexed);
    try std.testing.expectEqual(@as(usize, 2), fs.shards.len);
    const aw = fs.findTensor("a.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(DType.bf16, aw.dtype);
    try std.testing.expectEqualSlices(u64, &.{ 2, 2 }, aw.shape);
    try std.testing.expectEqual(@as(u64, 8), aw.nbytes);
    try std.testing.expectEqualSlices(u8, &bf2, try fs.tensorData(aw));
    const row1 = try fs.rowData(aw, 1);
    try std.testing.expectEqualSlices(u8, &bf, row1);

    const bias = fs.findTensor("bias") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(DType.f32, bias.dtype);
    try std.testing.expectEqualSlices(u8, &f32_bytes, try fs.tensorDataByName("bias"));
}

test "safetensors: 单文件与错误分类" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const header =
        \\{"__metadata__":{"format":"pt"},"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}
    ;
    try writeSafetensorsFile(a, io, tmp.dir, "model.safetensors", header, &[_]u8{ 1, 2, 3, 4 });
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(io, &dir_buf);
    var fs = try loadDir(a, io, dir_buf[0..n]);
    defer fs.deinit(io);
    try std.testing.expect(!fs.indexed);
    const w = fs.findTensor("w") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(DType.f16, w.dtype);

    const bad =
        \\{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}
    ;
    try writeSafetensorsFile(a, io, tmp.dir, "bad.safetensors", bad, &[_]u8{ 1, 2, 3, 4 });
    // 直接验证 parseShard 的错误路径，避免改目录里的 model.safetensors。
    const path = try std.fmt.allocPrint(a, "{s}/bad.safetensors", .{dir_buf[0..n]});
    defer a.free(path);
    try std.testing.expectError(error.InvalidDataOffsets, parseShard(a, io, path, 0));
}
