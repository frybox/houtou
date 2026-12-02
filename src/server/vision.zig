const std = @import("std");
const houtou = @import("houtou");
const common = houtou.engines.common;
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
pub const Encoder = houtou.vision.Encoder;
pub const Prompt = struct { ids: []const u32, rows: []const common.InputRow = &.{}, next: u32 = 0 };

pub fn prepare(a: Allocator, encoder: ?*Encoder, ids: []const u32, images: []const Bytes, tok: *houtou.tokenizer.Tokenizer) !Prompt {
    if (ids.len == 0 or ids.len >= common.default_context_limit) return error.ContextLengthExceeded;
    if (images.len == 0) return .{ .ids = ids };
    const ctx = encoder orelse return error.VisionProjectorRequired;
    const pad = tok.getId("<|image_pad|>") orelse return error.MissingImageToken;
    if (std.mem.count(u32, ids, &.{pad}) != images.len) return error.ImagePlaceholderMismatch;
    var result: std.ArrayList(u32) = .empty;
    var rows: std.ArrayList(common.InputRow) = .empty;
    var logical: u32 = 0;
    var image: usize = 0;
    for (ids, 0..) |id, i| {
        if (id != pad) {
            try rows.append(a, .{ .axes = @splat(logical) });
            try result.append(a, id);
            logical += 1;
            continue;
        }
        const data = try decode(a, images[image]);
        const budget = common.default_context_limit - rows.items.len - (ids.len - i);
        const out = try ctx.encode(a, data, budget);
        const nx = out.nx;
        const ny = out.ny;
        const hidden = out.emb.len / (@as(usize, nx) * ny);
        for (0..@as(usize, nx) * ny) |j| {
            const index: u32 = @intCast(j);
            try rows.append(a, .{ .axes = .{ logical, logical + index / nx, logical + index % nx }, .embedding = out.emb[j * hidden ..][0..hidden] });
            try result.append(a, pad);
        }
        logical += @max(nx, ny);
        image += 1;
    }
    return .{ .ids = result.items, .rows = rows.items, .next = logical };
}
fn decode(a: Allocator, url: Bytes) !Bytes {
    const png = "data:image/png;base64,";
    const jpeg = "data:image/jpeg;base64,";
    const is_png = std.mem.startsWith(u8, url, png);
    const offset: usize = if (is_png) png.len else if (std.mem.startsWith(u8, url, jpeg)) jpeg.len else return error.ExpectedInlinePngOrJpeg;
    const data = url[offset..];
    const decoder = std.base64.standard.Decoder;
    const bytes = try a.alloc(u8, try decoder.calcSizeForSlice(data));
    try decoder.decode(bytes, data);
    if (!std.mem.startsWith(u8, bytes, if (is_png) "\x89PNG\r\n\x1a\n" else "\xff\xd8\xff")) return error.InvalidImageSignature;
    return bytes;
}
