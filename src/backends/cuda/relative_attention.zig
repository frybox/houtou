const std = @import("std");
const backend = @import("../../backend.zig");
extern fn cudaMalloc(*?[*]u8, usize) c_int;
extern fn cudaFree(?[*]u8) c_int;
extern fn cudaMemcpy([*]u8, [*]const u8, usize, c_int) c_int;
extern fn q35_relative_attention([*]const u8, [*]const u8, [*]const u8, [*]const u8, [*]u8, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int) c_int;
pub const Cache = struct {
    data: [*]u8,
    bytes: usize,
    pub fn init(bytes: usize, heads: usize, hd: usize, rd: usize) !Cache {
        var p: ?[*]u8 = null;
        if (cudaMalloc(&p, 2 * bytes + 4 * heads * (3 * hd + rd + 1)) != 0) return error.CudaAllocationFailed;
        return .{ .data = p.?, .bytes = bytes };
    }
    pub fn write(c: Cache, slot: usize, k: []const u8, v: []const u8) !void {
        if (cudaMemcpy(c.data + slot * k.len, k.ptr, k.len, 1) != 0 or cudaMemcpy(c.data + c.bytes + slot * k.len, v.ptr, v.len, 1) != 0) return error.CudaUploadFailed;
    }
    pub fn deinit(c: Cache) void {
        _ = cudaFree(c.data);
    }
    pub fn attend(c: Cache, a: std.mem.Allocator, args: backend.relative_attention.Input, bias: [*]const u8, pos: usize, cap: usize, kind: backend.KvType) !void {
        const input_rows = try std.mem.concat(a, f32, &.{ args.q, args.rel, args.sink, args.gate });
        defer a.free(input_rows);
        const x = c.data + 2 * c.bytes;
        const out = x + 4 * input_rows.len;
        if (cudaMemcpy(x, std.mem.sliceAsBytes(input_rows).ptr, 4 * input_rows.len, 1) != 0) return error.CudaUploadFailed;
        const heads = args.sink.len;
        const hd = args.q.len / heads;
        const rd = args.rel.len / heads;
        if (q35_relative_attention(c.data, c.data + c.bytes, x, bias, out, @intCast(pos), @intCast(cap), @intCast(heads), @intCast(args.kv), @intCast(hd), @intCast(rd), @intCast(args.bias.len / rd), switch (kind) {
            .f32 => -1,
            .f16 => 0,
            .q8_0 => 1,
            .q4_0 => 2,
        }) != 0) return error.CudaAttentionFailed;
        if (cudaMemcpy(std.mem.sliceAsBytes(args.out).ptr, out, 4 * args.out.len, 2) != 0) return error.CudaDownloadFailed;
    }
};
