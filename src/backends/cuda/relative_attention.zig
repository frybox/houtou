const std = @import("std");
const backend = @import("../../backend.zig");
extern fn cudaMalloc(*?[*]u8, usize) c_int;
extern fn cudaFree(?[*]u8) c_int;
extern fn cudaMemcpy([*]u8, [*]const u8, usize, c_int) c_int;
extern fn q35_relative_attention([*]const u8, [*]const u8, [*]const u8, [*]const u8, [*]u8, [*]u8, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int) c_int;
pub const Cache = struct {
    data: [*]u8,
    bytes: usize,
    context: *backend.MatvecContext,
    pub fn init(bytes: usize, context: *backend.MatvecContext) !Cache {
        var p: ?[*]u8 = null;
        if (cudaMalloc(&p, 2 * bytes) != 0) return error.CudaAllocationFailed;
        return .{ .data = p.?, .bytes = bytes, .context = context };
    }
    pub fn writeBytes(c: Cache, offset: usize, k: []const u8, v: []const u8) !void {
        if (cudaMemcpy(c.data + offset, k.ptr, k.len, 1) != 0 or cudaMemcpy(c.data + c.bytes + offset, v.ptr, v.len, 1) != 0) return error.CudaUploadFailed;
    }
    pub fn deinit(c: Cache) void {
        _ = cudaFree(c.data);
    }
    pub fn attend(c: Cache, a: std.mem.Allocator, args: backend.relative_attention.Input, bias: [*]const u8, pos: usize, cap: usize, kind: backend.KvType, n: usize) !void {
        const stride = (args.q.len + args.rel.len + args.sink.len + args.gate.len) / n;
        const input_rows = try a.alloc(f32, n * stride);
        for (0..n) |i| {
            const part = args.rows(i, 1, n);
            var at = i * stride;
            for ([_][]const f32{ part.q, part.rel, part.sink, part.gate }) |v| {
                @memcpy(input_rows[at..][0..v.len], v);
                at += v.len;
            }
        }
        defer a.free(input_rows);
        const heads = args.sink.len / n;
        const hd = args.q.len / args.sink.len;
        const rd = args.rel.len / args.sink.len;
        const history = @min(cap, pos + n);
        const splits = if (history > 64) (history + 31) / 32 else 0;
        // 各层与专家投影串行执行，按本次实际历史长度复用同一块临时显存。
        const work = try c.context.workspace(a, input_rows.len + args.out.len + n * heads * splits * (hd + 2));
        const x: [*]u8 = @ptrCast(work.ptr);
        const out = x + 4 * input_rows.len;
        if (cudaMemcpy(x, std.mem.sliceAsBytes(input_rows).ptr, 4 * input_rows.len, 1) != 0) return error.CudaUploadFailed;
        if (q35_relative_attention(c.data, c.data + c.bytes, x, bias, out, out + 4 * args.out.len, @intCast(pos), @intCast(n), @intCast(cap), @intCast(heads), @intCast(args.kv), @intCast(hd), @intCast(rd), @intCast(args.bias.len / rd), switch (kind) {
            .f32 => -1,
            .f16 => 0,
            .q8_0 => 1,
            .q4_0 => 2,
        }) != 0) return error.CudaAttentionFailed;
        if (cudaMemcpy(std.mem.sliceAsBytes(args.out).ptr, out, 4 * args.out.len, 2) != 0) return error.CudaDownloadFailed;
    }
};
