//! 终端显示宽度与 UTF-8 辅助：保证中文、组合字符、控制字节在网格里不串列。
const std = @import("std");

/// 返回码点占用的终端列数（0 表示组合符/零宽，2 表示 CJK 与全角/emoji）。
pub fn codepointWidth(cp: u21) u2 {
    if (cp == 0) return 0;
    if (cp < 0x20 or (cp >= 0x7f and cp < 0xa0)) return 0;
    if (isCombining(cp)) return 0;
    if (isWide(cp)) return 2;
    return 1;
}

fn isCombining(cp: u21) bool {
    return (cp >= 0x0300 and cp <= 0x036f) or
        (cp >= 0x0483 and cp <= 0x0489) or
        (cp >= 0x0591 and cp <= 0x05bd) or
        (cp >= 0x0610 and cp <= 0x061a) or
        (cp >= 0x064b and cp <= 0x065f) or
        (cp >= 0x1ab0 and cp <= 0x1aff) or
        (cp >= 0x1dc0 and cp <= 0x1dff) or
        (cp >= 0x200b and cp <= 0x200f) or
        (cp >= 0x20d0 and cp <= 0x20ff) or
        (cp >= 0xfe00 and cp <= 0xfe0f) or
        (cp >= 0xfe20 and cp <= 0xfe2f) or
        cp == 0xfeff;
}

fn isWide(cp: u21) bool {
    return (cp >= 0x1100 and cp <= 0x115f) or
        cp == 0x2329 or cp == 0x232a or
        (cp >= 0x2e80 and cp <= 0x303e) or
        (cp >= 0x3041 and cp <= 0x33ff) or
        (cp >= 0x3400 and cp <= 0x4dbf) or
        (cp >= 0x4e00 and cp <= 0x9fff) or
        (cp >= 0xa000 and cp <= 0xa4cf) or
        (cp >= 0xa960 and cp <= 0xa97f) or
        (cp >= 0xac00 and cp <= 0xd7a3) or
        (cp >= 0xf900 and cp <= 0xfaff) or
        (cp >= 0xfe10 and cp <= 0xfe19) or
        (cp >= 0xfe30 and cp <= 0xfe6f) or
        (cp >= 0xff00 and cp <= 0xff60) or
        (cp >= 0xffe0 and cp <= 0xffe6) or
        (cp >= 0x1f300 and cp <= 0x1f64f) or
        (cp >= 0x1f900 and cp <= 0x1f9ff) or
        (cp >= 0x20000 and cp <= 0x3fffd);
}

pub const Decoded = struct {
    cp: u21,
    len: usize,
};

/// 从字节串解出一个码点；非法字节按 U+FFFD 单字节前进，避免渲染阶段死循环。
pub fn decodeNext(bytes: []const u8, i: usize) Decoded {
    if (i >= bytes.len) return .{ .cp = 0, .len = 0 };
    const b = bytes[i];
    if (b < 0x80) return .{ .cp = b, .len = 1 };
    const n = std.unicode.utf8ByteSequenceLength(b) catch return .{ .cp = 0xfffd, .len = 1 };
    if (i + n > bytes.len) return .{ .cp = 0xfffd, .len = 1 };
    const cp = std.unicode.utf8Decode(bytes[i .. i + n]) catch return .{ .cp = 0xfffd, .len = 1 };
    return .{ .cp = cp, .len = n };
}

/// 字节串在终端里占用的列数。
pub fn utf8Width(bytes: []const u8) usize {
    var w: usize = 0;
    var i: usize = 0;
    while (i < bytes.len) {
        const d = decodeNext(bytes, i);
        if (d.cp == '\n' or d.cp == '\r') {
            i += d.len;
            continue;
        }
        w += codepointWidth(d.cp);
        i += d.len;
    }
    return w;
}

/// 最大的一处 UTF-8 合法前缀长度；流式解码时常把多字节字符切开。
pub fn completeUtf8Len(bytes: []const u8) usize {
    if (std.unicode.utf8ValidateSlice(bytes)) return bytes.len;
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        if (b < 0x80) {
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(b) catch return i;
        if (i + n > bytes.len) return i;
        _ = std.unicode.utf8Decode(bytes[i .. i + n]) catch return i;
        i += n;
    }
    return i;
}

/// 按显示宽度截断，结果一定不超过 `max_cols` 列，且不会切断 UTF-8。
pub fn truncateToWidth(allocator: std.mem.Allocator, bytes: []const u8, max_cols: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var cols: usize = 0;
    var i: usize = 0;
    while (i < bytes.len) {
        const d = decodeNext(bytes, i);
        if (d.len == 0) break;
        const mode_width = codepointWidth(d.cp);
        if (d.cp == '\n' or d.cp == '\r') break;
        if (cols + mode_width > max_cols) break;
        try out.appendSlice(allocator, bytes[i .. i + d.len]);
        cols += mode_width;
        i += d.len;
    }
    return out.toOwnedSlice(allocator);
}

/// 带省略号的截断（用于标题/路径等单行元素）。
pub fn ellipsize(allocator: std.mem.Allocator, bytes: []const u8, max_cols: usize, ellipsis: []const u8) ![]u8 {
    if (utf8Width(bytes) <= max_cols) return allocator.dupe(u8, bytes);
    if (max_cols == 0) return allocator.dupe(u8, "");
    const ell_w = utf8Width(ellipsis);
    if (max_cols <= ell_w) return allocator.dupe(u8, ellipsis[0..@min(ellipsis.len, max_cols)]);
    const prefix = try truncateToWidth(allocator, bytes, max_cols - ell_w);
    const out = try std.mem.concat(allocator, u8, &.{ prefix, ellipsis });
    allocator.free(prefix);
    return out;
}

/// 中段省略：保留开头和结尾，适合文件路径与模型名。
pub fn middleEllipsize(allocator: std.mem.Allocator, bytes: []const u8, max_cols: usize, ellipsis: []const u8) ![]u8 {
    if (utf8Width(bytes) <= max_cols) return allocator.dupe(u8, bytes);
    const ell_w = utf8Width(ellipsis);
    if (max_cols <= ell_w + 2) return ellipsize(allocator, bytes, max_cols, ellipsis);
    const room = max_cols - ell_w;
    const head_budget = room * 2 / 5;
    const tail_budget = room - head_budget;
    // 先收集每个码点的字节区间，按列数取头尾。
    var starts: std.ArrayList(usize) = .empty;
    defer starts.deinit(allocator);
    var i: usize = 0;
    while (i < bytes.len) {
        try starts.append(allocator, i);
        const d = decodeNext(bytes, i);
        if (d.len == 0) break;
        i += d.len;
    }
    try starts.append(allocator, bytes.len);
    const n = starts.items.len - 1;
    var head_cols: usize = 0;
    var head_n: usize = 0;
    while (head_n < n) : (head_n += 1) {
        const d = decodeNext(bytes, starts.items[head_n]);
        const w = codepointWidth(d.cp);
        if (head_cols + w > head_budget) break;
        head_cols += w;
    }
    var tail_cols: usize = 0;
    var tail_n: usize = 0;
    while (tail_n < n - head_n) : (tail_n += 1) {
        const idx = n - 1 - tail_n;
        const d = decodeNext(bytes, starts.items[idx]);
        const w = codepointWidth(d.cp);
        if (tail_cols + w > tail_budget) break;
        tail_cols += w;
    }
    const tail_start = n - tail_n;
    const out = try std.mem.concat(allocator, u8, &.{
        bytes[0..starts.items[head_n]],
        ellipsis,
        bytes[starts.items[tail_start]..],
    });
    return out;
}
