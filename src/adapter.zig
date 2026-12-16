//! GGUF LoRA adapter 读写与校验。
//!
//! 本模块只处理 adapter 文件本身，不涉及具体模型结构。约定：
//!   * 元数据：general.type="adapter"、adapter.type="lora"、adapter.lora.alpha，
//!     以及 houtou 扩展的 adapter.base.arch / adapter.base.quant /
//!     adapter.base.sha256 / adapter.lora.rank / adapter.lora.dtype。
//!   * 张量：`<基座张量名>.lora_a` 与 `<基座张量名>.lora_b`。
//!   * 布局：A 的 GGUF dims 为 [in_dim, rank]，数据按 [rank][in_dim] 行主序；
//!     B 的 GGUF dims 为 [rank, out_dim]，数据按 [out_dim][rank] 行主序。
//!     即 y = base(x) + (alpha/rank) * ((x A) B)，A 存 [rank][in_dim]，
//!     B 存 [out_dim][rank]，与 llama.cpp adapter 的张量维度约定一致。
//!   * 读取支持 F32/F16/BF16 张量；写入支持 F32 与 F16。

const std = @import("std");
const gguf = @import("gguf.zig");

const Allocator = std.mem.Allocator;

pub const max_adapter_bytes: usize = 4 << 30;

pub const Error = error{
    NotAdapter,
    UnsupportedAdapterMethod,
    MissingAdapterMetadata,
    InvalidAdapterMetadata,
    DuplicateLoraTarget,
    UnexpectedAdapterTensor,
    MissingLoraPair,
    InvalidTensorShape,
    AdapterArchMismatch,
    AdapterQuantMismatch,
    AdapterHashMismatch,
};

/// 一个目标张量的 LoRA 权重。`a` 为 [rank][in_dim]，`b` 为 [out_dim][rank]。
pub const Layer = struct {
    target: []u8,
    rank: usize,
    alpha: f32,
    scale: f32,
    in_dim: usize,
    out_dim: usize,
    a: []f32,
    b: []f32,

    pub fn allZeroB(self: *const Layer) bool {
        for (self.b) |v| if (v != 0) return false;
        return true;
    }
};

pub const Adapter = struct {
    allocator: Allocator,
    base_arch: []u8,
    base_quant: []u8,
    base_sha256: ?[]u8,
    dtype: ?[]u8,
    alpha: f32,
    rank_declared: ?usize,
    layers: []Layer,

    pub fn deinit(self: *Adapter) void {
        const a = self.allocator;
        for (self.layers) |layer| {
            a.free(layer.target);
            a.free(layer.a);
            a.free(layer.b);
        }
        a.free(self.layers);
        a.free(self.base_arch);
        a.free(self.base_quant);
        if (self.base_sha256) |s| a.free(s);
        if (self.dtype) |s| a.free(s);
        self.* = undefined;
    }

    pub fn findLayer(self: *const Adapter, target: []const u8) ?*const Layer {
        for (self.layers) |*layer| {
            if (std.mem.eql(u8, layer.target, target)) return layer;
        }
        return null;
    }

    pub fn validateBase(self: *const Adapter, arch: []const u8, quant: ?[]const u8, sha256: ?[]const u8) Error!void {
        if (!std.mem.eql(u8, self.base_arch, arch)) return error.AdapterArchMismatch;
        if (quant) |q| {
            if (!quantMatches(self.base_quant, q)) return error.AdapterQuantMismatch;
        }
        if (self.base_sha256) |want| {
            if (sha256) |got| {
                if (!std.ascii.eqlIgnoreCase(want, got)) return error.AdapterHashMismatch;
            }
        }
    }

    pub fn load(allocator: Allocator, io: std.Io, path: []const u8) !Adapter {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_adapter_bytes));
        defer allocator.free(data);
        return parse(allocator, data);
    }

    pub fn parse(allocator: Allocator, data: []const u8) !Adapter {
        var g = try gguf.parse(allocator, data);
        defer g.deinit();

        const general_type = g.getString("general.type") orelse return error.NotAdapter;
        if (!std.mem.eql(u8, general_type, "adapter")) return error.NotAdapter;
        const method = g.getString("adapter.type") orelse return error.MissingAdapterMetadata;
        if (!std.mem.eql(u8, method, "lora")) return error.UnsupportedAdapterMethod;

        const alpha_f64 = g.getFloat("adapter.lora.alpha") orelse return error.MissingAdapterMetadata;
        if (!(alpha_f64 > 0) or !std.math.isFinite(alpha_f64)) return error.InvalidAdapterMetadata;
        const alpha: f32 = @floatCast(alpha_f64);

        const base_arch = g.getString("adapter.base.arch") orelse return error.MissingAdapterMetadata;
        const base_quant = g.getString("adapter.base.quant") orelse return error.MissingAdapterMetadata;
        if (base_arch.len == 0 or base_quant.len == 0) return error.InvalidAdapterMetadata;

        const rank_declared: ?usize = if (g.getUint("adapter.lora.rank")) |v| blk: {
            if (v == 0 or v > std.math.maxInt(usize)) return error.InvalidAdapterMetadata;
            break :blk @intCast(v);
        } else null;

        const Pair = struct { a: ?*const gguf.Tensor = null, b: ?*const gguf.Tensor = null };
        var pairs: std.StringHashMapUnmanaged(Pair) = .empty;
        defer pairs.deinit(allocator);

        for (g.tensors) |*t| {
            var target: []const u8 = undefined;
            var is_a = false;
            if (std.mem.endsWith(u8, t.name, ".lora_a")) {
                target = t.name[0 .. t.name.len - ".lora_a".len];
                is_a = true;
            } else if (std.mem.endsWith(u8, t.name, ".lora_b")) {
                target = t.name[0 .. t.name.len - ".lora_b".len];
            } else {
                return error.UnexpectedAdapterTensor;
            }
            if (target.len == 0) return error.InvalidAdapterMetadata;
            const gop = try pairs.getOrPut(allocator, target);
            if (!gop.found_existing) gop.value_ptr.* = .{};
            if (is_a) {
                if (gop.value_ptr.a != null) return error.DuplicateLoraTarget;
                gop.value_ptr.a = t;
            } else {
                if (gop.value_ptr.b != null) return error.DuplicateLoraTarget;
                gop.value_ptr.b = t;
            }
        }
        if (pairs.count() == 0) return error.MissingLoraPair;

        const layers = try allocator.alloc(Layer, pairs.count());
        var layers_done: usize = 0;
        var base_arch_owned: ?[]u8 = null;
        var base_quant_owned: ?[]u8 = null;
        var base_sha_owned: ?[]u8 = null;
        var dtype_owned: ?[]u8 = null;

        errdefer {
            for (layers[0..layers_done]) |layer| {
                allocator.free(layer.target);
                allocator.free(layer.a);
                allocator.free(layer.b);
            }
            allocator.free(layers);
            if (base_arch_owned) |s| allocator.free(s);
            if (base_quant_owned) |s| allocator.free(s);
            if (base_sha_owned) |s| allocator.free(s);
            if (dtype_owned) |s| allocator.free(s);
        }

        base_arch_owned = try allocator.dupe(u8, base_arch);
        base_quant_owned = try allocator.dupe(u8, base_quant);
        if (g.getString("adapter.base.sha256")) |s| {
            if (s.len > 0) base_sha_owned = try allocator.dupe(u8, s);
        }
        if (g.getString("adapter.lora.dtype")) |s| {
            if (s.len > 0) dtype_owned = try allocator.dupe(u8, s);
        }

        var it = pairs.iterator();
        while (it.next()) |entry| {
            const target = entry.key_ptr.*;
            const p = entry.value_ptr.*;
            if (p.a == null or p.b == null) return error.MissingLoraPair;
            const ta = p.a.?;
            const tb = p.b.?;
            if (ta.dims.len != 2 or tb.dims.len != 2) return error.InvalidTensorShape;
            const in_dim: usize = std.math.cast(usize, ta.dims[0]) orelse return error.InvalidTensorShape;
            const rank_a: usize = std.math.cast(usize, ta.dims[1]) orelse return error.InvalidTensorShape;
            const rank_b: usize = std.math.cast(usize, tb.dims[0]) orelse return error.InvalidTensorShape;
            const out_dim: usize = std.math.cast(usize, tb.dims[1]) orelse return error.InvalidTensorShape;
            if (in_dim == 0 or out_dim == 0 or rank_a == 0 or rank_a != rank_b) return error.InvalidTensorShape;
            if (rank_declared) |r| if (r != rank_a) return error.InvalidTensorShape;

            const a_vals = try tensorToF32(allocator, &g, ta);
            errdefer allocator.free(a_vals);
            const b_vals = try tensorToF32(allocator, &g, tb);
            errdefer allocator.free(b_vals);
            if (a_vals.len != rank_a * in_dim or b_vals.len != out_dim * rank_a) return error.InvalidTensorShape;

            const target_owned = try allocator.dupe(u8, target);
            errdefer allocator.free(target_owned);
            const scale = alpha / @as(f32, @floatFromInt(rank_a));
            layers[layers_done] = .{
                .target = target_owned,
                .rank = rank_a,
                .alpha = alpha,
                .scale = scale,
                .in_dim = in_dim,
                .out_dim = out_dim,
                .a = a_vals,
                .b = b_vals,
            };
            layers_done += 1;
        }

        return .{
            .allocator = allocator,
            .base_arch = base_arch_owned.?,
            .base_quant = base_quant_owned.?,
            .base_sha256 = base_sha_owned,
            .dtype = dtype_owned,
            .alpha = alpha,
            .rank_declared = rank_declared,
            .layers = layers,
        };
    }
};

fn quantMatches(adapter_quant: []const u8, model_quant: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(adapter_quant, model_quant)) return true;
    // 允许 UD- 前缀等发布名与基础 file_type 名称互相包含后缀匹配。
    if (adapter_quant.len >= model_quant.len and std.ascii.endsWithIgnoreCase(adapter_quant, model_quant)) return true;
    if (model_quant.len >= adapter_quant.len and std.ascii.endsWithIgnoreCase(model_quant, adapter_quant)) return true;
    return false;
}

/// GGUF `general.file_type` 到规范量化名的映射；未知值返回 null（跳过校验）。
pub fn fileTypeQuantName(ftype: u64) ?[]const u8 {
    return switch (ftype) {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        39 => "NVFP4",
        else => null,
    };
}

fn tensorToF32(allocator: Allocator, g: *const gguf.File, t: *const gguf.Tensor) ![]f32 {    const elems: usize = std.math.cast(usize, t.nElems()) orelse return error.InvalidTensorShape;
    const raw = try g.tensorData(t);
    const out = try allocator.alloc(f32, elems);
    errdefer allocator.free(out);
    switch (t.ttype) {
        .f32 => {
            if (raw.len != elems * 4) return error.InvalidTensorShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                out[i] = @bitCast(bits);
            }
        },
        .f16 => {
            if (raw.len != elems * 2) return error.InvalidTensorShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            if (raw.len != elems * 2) return error.InvalidTensorShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = @bitCast(@as(u32, bits) << 16);
            }
        },
        else => return error.UnsupportedTensorType,
    }
    return out;
}

pub const WriteDtype = enum { f32, f16 };

/// 写一个 GGUF adapter。`layers` 中的 A/B 布局与 `Layer` 相同（A=[rank][in]，B=[out][rank]）。
pub fn writeFile(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    base_arch: []const u8,
    base_quant: []const u8,
    base_sha256: ?[]const u8,
    alpha: f32,
    dtype: WriteDtype,
    layers: []const Layer,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var meta: std.ArrayList(u8) = .empty;
    defer meta.deinit(allocator);

    var kv_count: u64 = 0;
    try kvString(allocator, &meta, &kv_count, "general.type", "adapter");
    try kvString(allocator, &meta, &kv_count, "adapter.type", "lora");
    try kvF32(allocator, &meta, &kv_count, "adapter.lora.alpha", alpha);
    try kvString(allocator, &meta, &kv_count, "adapter.lora.dtype", if (dtype == .f16) "f16" else "f32");
    try kvString(allocator, &meta, &kv_count, "adapter.base.arch", base_arch);
    try kvString(allocator, &meta, &kv_count, "adapter.base.quant", base_quant);
    if (base_sha256) |s| try kvString(allocator, &meta, &kv_count, "adapter.base.sha256", s);
    if (layers.len > 0) {
        const rank = layers[0].rank;
        for (layers) |l| if (l.rank != rank) return error.InvalidTensorShape;
        try kvU32(allocator, &meta, &kv_count, "adapter.lora.rank", @intCast(rank));
    }
    try kvU32(allocator, &meta, &kv_count, "general.alignment", 32);

    const alignment: usize = 32;
    var offsets = try allocator.alloc(u64, layers.len * 2);
    defer allocator.free(offsets);
    var data_size: u64 = 0;
    for (layers, 0..) |l, i| {
        if (l.in_dim == 0 or l.out_dim == 0 or l.rank == 0) return error.InvalidTensorShape;
        if (l.a.len != l.in_dim * l.rank or l.b.len != l.out_dim * l.rank) return error.InvalidTensorShape;
        const elem_bytes: usize = if (dtype == .f16) 2 else 4;
        const a_bytes = l.in_dim * l.rank * elem_bytes;
        const b_bytes = l.rank * l.out_dim * elem_bytes;
        offsets[i * 2] = data_size;
        data_size += std.mem.alignForward(u64, a_bytes, alignment);
        offsets[i * 2 + 1] = data_size;
        data_size += std.mem.alignForward(u64, b_bytes, alignment);
    }

    try writeU32(allocator, &out, 0x46554747); // "GGUF" little-endian
    try writeU32(allocator, &out, 3);
    try writeU64(allocator, &out, layers.len * 2);
    try writeU64(allocator, &out, kv_count);
    try out.appendSlice(allocator, meta.items);
    for (layers, 0..) |l, i| {
        const a_name = try std.fmt.allocPrint(allocator, "{s}.lora_a", .{l.target});
        defer allocator.free(a_name);
        const b_name = try std.fmt.allocPrint(allocator, "{s}.lora_b", .{l.target});
        defer allocator.free(b_name);
        try writeTensorInfo(allocator, &out, a_name, l.in_dim, l.rank, dtype, offsets[i * 2]);
        try writeTensorInfo(allocator, &out, b_name, l.rank, l.out_dim, dtype, offsets[i * 2 + 1]);
    }
    while (out.items.len % alignment != 0) try out.append(allocator, 0);
    const data_start = out.items.len;
    _ = data_start;

    for (layers) |l| {
        try appendFloats(allocator, &out, l.a, dtype);
        while (out.items.len % alignment != 0) try out.append(allocator, 0);
        try appendFloats(allocator, &out, l.b, dtype);
        while (out.items.len % alignment != 0) try out.append(allocator, 0);
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = out.items });
}

fn writeTensorInfo(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    name: []const u8,
    d0: usize,
    d1: usize,
    dtype: WriteDtype,
    offset: u64,
) !void {
    try writeStr(allocator, out, name);
    try writeU32(allocator, out, 2);
    try writeU64(allocator, out, @intCast(d0));
    try writeU64(allocator, out, @intCast(d1));
    try writeU32(allocator, out, if (dtype == .f16) @intFromEnum(gguf.TensorType.f16) else @intFromEnum(gguf.TensorType.f32));
    try writeU64(allocator, out, offset);
}

fn appendFloats(allocator: Allocator, out: *std.ArrayList(u8), vals: []const f32, dtype: WriteDtype) !void {
    switch (dtype) {
        .f32 => for (vals) |v| try writeU32(allocator, out, @bitCast(v)),
        .f16 => for (vals) |v| {
            const h: f16 = @floatCast(v);
            const bits: u16 = @bitCast(h);
            try out.appendSlice(allocator, &std.mem.toBytes(bits));
        },
    }
}

fn kvString(allocator: Allocator, meta: *std.ArrayList(u8), count: *u64, key: []const u8, val: []const u8) !void {
    try writeStr(allocator, meta, key);
    try writeU32(allocator, meta, 8);
    try writeStr(allocator, meta, val);
    count.* += 1;
}

fn kvF32(allocator: Allocator, meta: *std.ArrayList(u8), count: *u64, key: []const u8, val: f32) !void {
    try writeStr(allocator, meta, key);
    try writeU32(allocator, meta, 6);
    try writeU32(allocator, meta, @bitCast(val));
    count.* += 1;
}

fn kvU32(allocator: Allocator, meta: *std.ArrayList(u8), count: *u64, key: []const u8, val: u32) !void {
    try writeStr(allocator, meta, key);
    try writeU32(allocator, meta, 4);
    try writeU32(allocator, meta, val);
    count.* += 1;
}

fn writeStr(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try writeU64(allocator, out, @intCast(s.len));
    try out.appendSlice(allocator, s);
}

fn writeU32(allocator: Allocator, out: *std.ArrayList(u8), v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try out.appendSlice(allocator, &b);
}

fn writeU64(allocator: Allocator, out: *std.ArrayList(u8), v: u64) !void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    try out.appendSlice(allocator, &b);
}

test "adapter GGUF: f32/f16 往返读写与字段校验" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const in_dim = 6;
    const out_dim = 4;
    const rank = 2;
    const aval = try a.alloc(f32, rank * in_dim);
    defer a.free(aval);
    const bval = try a.alloc(f32, out_dim * rank);
    defer a.free(bval);
    for (aval, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.125;
    for (bval, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * -0.0625;
    const layer = [_]Layer{.{ .target = @constCast("blk.0.ffn_gate.weight"), .rank = rank, .alpha = 4, .scale = 2, .in_dim = in_dim, .out_dim = out_dim, .a = aval, .b = bval }};

    for ([_]WriteDtype{ .f32, .f16 }) |dtype| {
        try tmp.dir.writeFile(io, .{ .sub_path = "adapter.gguf", .data = "" });
        const path = try tmp.dir.realPathFileAlloc(io, "adapter.gguf", a);
        defer a.free(path);
        try writeFile(a, io, path, "qwen35", "Q8_0", null, 4, dtype, &layer);
        var ad = try Adapter.load(a, io, path);
        defer ad.deinit();
        try std.testing.expectEqualStrings("qwen35", ad.base_arch);
        try std.testing.expectEqualStrings("Q8_0", ad.base_quant);
        try std.testing.expectApproxEqAbs(@as(f32, 4), ad.alpha, 0);
        try std.testing.expectEqual(@as(usize, 1), ad.layers.len);
        const got = &ad.layers[0];
        try std.testing.expectEqualStrings("blk.0.ffn_gate.weight", got.target);
        try std.testing.expectEqual(@as(usize, rank), got.rank);
        try std.testing.expectEqual(@as(usize, in_dim), got.in_dim);
        try std.testing.expectEqual(@as(usize, out_dim), got.out_dim);
        try std.testing.expectApproxEqAbs(@as(f32, 2), got.scale, 0);
        for (got.a, aval) |x, y| {
            if (dtype == .f32) try std.testing.expectEqual(y, x) else try std.testing.expectApproxEqAbs(y, x, 2e-3 * @max(1, @abs(y)));
        }
        for (got.b, bval) |x, y| {
            if (dtype == .f32) try std.testing.expectEqual(y, x) else try std.testing.expectApproxEqAbs(y, x, 2e-3 * @max(1, @abs(y)));
        }
        try ad.validateBase("qwen35", "q8_0", null);
        try std.testing.expectError(error.AdapterArchMismatch, ad.validateBase("qwen4exp", "Q8_0", null));
        try std.testing.expectError(error.AdapterQuantMismatch, ad.validateBase("qwen35", "IQ3_XXS", null));
    }
}

test "adapter GGUF: 结构错误被明确拒绝" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const aval = [_]f32{ 1, 1, 1, 1 };
    const bval = [_]f32{ 1, 1, 1, 1 };
    const layer = [_]Layer{.{ .target = @constCast("blk.0.ffn_gate.weight"), .rank = 2, .alpha = 2, .scale = 1, .in_dim = 2, .out_dim = 2, .a = @constCast(&aval), .b = @constCast(&bval) }};
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.gguf", .data = "" });
    const path = try tmp.dir.realPathFileAlloc(io, "bad.gguf", a);
    defer a.free(path);

    try writeFile(a, io, path, "qwen35", "Q8_0", "deadbeef", 2, .f32, &layer);
    var ad = try Adapter.load(a, io, path);
    try std.testing.expectEqualStrings("deadbeef", ad.base_sha256.?);
    try std.testing.expectError(error.AdapterHashMismatch, ad.validateBase("qwen35", "Q8_0", "cafebabe"));
    ad.validateBase("qwen35", "Q8_0", "deadbeef") catch unreachable;
    ad.deinit();

    // 错误 rank 被拒绝。
    try std.testing.expectError(error.InvalidTensorShape, blk: {
        var mixed = [_]Layer{ layer[0], layer[0] };
        mixed[1].rank = 3;
        break :blk writeFile(a, io, path, "qwen35", "Q8_0", null, 2, .f32, &mixed);
    });
}
