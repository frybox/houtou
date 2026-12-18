//! 终端字符网格与 ANSI 序列化：面板、边框、宽字符都由这里落到固定 (x, y) 单元。
const std = @import("std");
const width = @import("width.zig");

pub const Color = struct {
    r: u8,
    g: u8,
    b: u8,
};

pub const Style = struct {
    fg: ?Color = null,
    bg: ?Color = null,
    bold: bool = false,
    dim: bool = false,
    italic: bool = false,
    underline: bool = false,
    reverse: bool = false,

    pub fn eql(a: Style, b: Style) bool {
        return std.meta.eql(a, b);
    }
};

pub const Cell = struct {
    cp: u21 = ' ',
    style: Style = .{},
    /// 宽字符的第二列：输出时跳过该单元。
    continuation: bool = false,
};

pub const BoxGlyphs = struct {
    tl: []const u8,
    tr: []const u8,
    bl: []const u8,
    br: []const u8,
    h: []const u8,
    v: []const u8,
};

pub const ROUNDED: BoxGlyphs = .{ .tl = "╭", .tr = "╮", .bl = "╰", .br = "╯", .h = "─", .v = "│" };
pub const ASCII: BoxGlyphs = .{ .tl = "+", .tr = "+", .bl = "+", .br = "+", .h = "-", .v = "|" };

pub const Grid = struct {
    allocator: std.mem.Allocator,
    w: usize,
    h: usize,
    cells: []Cell,
    /// 输入光标所在单元；终端据此显示硬件光标并把输入法候选窗放在附近。
    cursor_x: ?usize = null,
    cursor_y: ?usize = null,

    pub fn init(allocator: std.mem.Allocator, w: usize, h: usize) !Grid {
        const cells = try allocator.alloc(Cell, w * h);
        for (cells) |*c| c.* = .{};
        return .{ .allocator = allocator, .w = w, .h = h, .cells = cells };
    }

    pub fn deinit(self: *Grid) void {
        self.allocator.free(self.cells);
        self.* = undefined;
    }

    pub fn clear(self: *Grid, style: Style) void {
        for (self.cells) |*c| c.* = .{ .cp = ' ', .style = style, .continuation = false };
    }

    pub fn fillRect(self: *Grid, x: usize, y: usize, w: usize, h: usize, style: Style) void {
        const x1 = @min(self.w, x + w);
        const y1 = @min(self.h, y + h);
        var yy = y;
        while (yy < y1) : (yy += 1) {
            var xx = x;
            while (xx < x1) : (xx += 1) {
                self.cells[yy * self.w + xx] = .{ .cp = ' ', .style = style, .continuation = false };
            }
        }
    }

    fn setCell(self: *Grid, x: usize, y: usize, cp: u21, style: Style) void {
        if (x >= self.w or y >= self.h) return;
        self.cells[y * self.w + x] = .{ .cp = cp, .style = style, .continuation = false };
    }

    /// 在 (x, y) 写入一个码点；宽字符占两列，空间不足时不写。返回是否写入。
    pub fn putChar(self: *Grid, x: usize, y: usize, cp: u21, style: Style) bool {
        if (x >= self.w or y >= self.h) return false;
        const w = width.codepointWidth(cp);
        if (w == 0) return true;
        if (w == 2) {
            if (x + 1 >= self.w) return false;
            self.cells[y * self.w + x] = .{ .cp = cp, .style = style, .continuation = false };
            self.cells[y * self.w + x + 1] = .{ .cp = ' ', .style = style, .continuation = true };
            return true;
        }
        self.cells[y * self.w + x] = .{ .cp = cp, .style = style, .continuation = false };
        return true;
    }

    /// 写入单行文本，最多占用 `max_cols` 列；遇到换行停止。返回实际占用的列数。
    pub fn putText(self: *Grid, x: usize, y: usize, max_cols: usize, text: []const u8, style: Style) usize {
        if (y >= self.h or x >= self.w) return 0;
        var cols: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            const d = width.decodeNext(text, i);
            if (d.len == 0) break;
            if (d.cp == '\n' or d.cp == '\r') break;
            const w = width.codepointWidth(d.cp);
            if (w == 0) {
                i += d.len;
                continue;
            }
            if (cols + w > max_cols or cols + w > self.w - x) break;
            if (!self.putChar(x + cols, y, d.cp, style)) break;
            cols += w;
            i += d.len;
        }
        return cols;
    }

    /// 与 putText 相同，但直接用调用方提供的原文风格，不截断到边框外。返回占用列数。
    pub fn putTextClipped(self: *Grid, x: usize, y: usize, max_cols: usize, text: []const u8, style: Style) usize {
        return self.putText(x, y, max_cols, text, style);
    }

    /// 画一个带标题的边框（内部不清空，由调用方先填底色）。
    pub fn drawBox(
        self: *Grid,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        title: ?[]const u8,
        border_style: Style,
        title_style: Style,
        glyphs: BoxGlyphs,
    ) void {
        if (w < 2 or h < 2 or x >= self.w or y >= self.h) return;
        const x1 = @min(self.w, x + w) - 1;
        const y1 = @min(self.h, y + h) - 1;
        const right = @min(self.w - 1, x + w - 1);
        const bottom = @min(self.h - 1, y + h - 1);
        if (right <= x and bottom <= y) return;
        _ = x1;
        _ = y1;
        _ = self.putText(x, y, 1, glyphs.tl, border_style);
        _ = self.putText(right, y, 1, glyphs.tr, border_style);
        _ = self.putText(x, bottom, 1, glyphs.bl, border_style);
        _ = self.putText(right, bottom, 1, glyphs.br, border_style);
        var xx = x + 1;
        while (xx < right) : (xx += 1) {
            _ = self.putText(xx, y, 1, glyphs.h, border_style);
            _ = self.putText(xx, bottom, 1, glyphs.h, border_style);
        }
        var yy = y + 1;
        while (yy < bottom) : (yy += 1) {
            _ = self.putText(x, yy, 1, glyphs.v, border_style);
            _ = self.putText(right, yy, 1, glyphs.v, border_style);
        }
        if (title) |t| {
            if (t.len > 0 and right > x + 3) {
                const avail = right - (x + 2) - 1;
                const label = std.fmt.allocPrint(self.allocator, " {s} ", .{t}) catch return;
                defer self.allocator.free(label);
                _ = self.putText(x + 2, y, avail, label, title_style);
            }
        }
    }

    pub fn plainAlloc(self: *Grid, allocator: std.mem.Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        var y: usize = 0;
        while (y < self.h) : (y += 1) {
            var line_end = self.w;
            // 去掉行尾空白，方便测试按行断言。
            while (line_end > 0) {
                const c = self.cells[y * self.w + line_end - 1];
                if (c.continuation or c.cp == ' ') {
                    line_end -= 1;
                } else break;
            }
            var x: usize = 0;
            while (x < line_end) : (x += 1) {
                const c = self.cells[y * self.w + x];
                if (c.continuation) continue;
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(c.cp, &buf) catch 0;
                if (n > 0) try out.appendSlice(allocator, buf[0..n]);
            }
            if (y + 1 < self.h) try out.append(allocator, '\n');
        }
        return out.toOwnedSlice(allocator);
    }

    fn appendStyle(out: *std.ArrayList(u8), allocator: std.mem.Allocator, style: Style, color: bool) !void {
        try out.appendSlice(allocator, "\x1b[0m");
        if (style.bold) try out.appendSlice(allocator, "\x1b[1m");
        if (style.dim) try out.appendSlice(allocator, "\x1b[2m");
        if (style.italic) try out.appendSlice(allocator, "\x1b[3m");
        if (style.underline) try out.appendSlice(allocator, "\x1b[4m");
        if (style.reverse) try out.appendSlice(allocator, "\x1b[7m");
        if (color) {
            var buf: [64]u8 = undefined;
            if (style.fg) |fg| {
                const s = std.fmt.bufPrint(&buf, "\x1b[38;2;{d};{d};{d}m", .{ fg.r, fg.g, fg.b }) catch unreachable;
                try out.appendSlice(allocator, s);
            }
            if (style.bg) |bg| {
                const s = std.fmt.bufPrint(&buf, "\x1b[48;2;{d};{d};{d}m", .{ bg.r, bg.g, bg.b }) catch unreachable;
                try out.appendSlice(allocator, s);
            }
        }
    }

    /// 输出完整一帧：回到左上角、逐行赋色输出、不滚屏。调用方持有终端并隐藏光标。
    pub fn ansiAlloc(self: *Grid, allocator: std.mem.Allocator, color: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.appendSlice(allocator, "\x1b[H");
        var cur: ?Style = null;
        var y: usize = 0;
        while (y < self.h) : (y += 1) {
            var x: usize = 0;
            while (x < self.w) : (x += 1) {
                const c = self.cells[y * self.w + x];
                if (c.continuation) continue;
                if (cur == null or !cur.?.eql(c.style)) {
                    try appendStyle(&out, allocator, c.style, color);
                    cur = c.style;
                }
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(c.cp, &buf) catch 0;
                if (n > 0) try out.appendSlice(allocator, buf[0..n]);
            }
            if (y + 1 < self.h) try out.appendSlice(allocator, "\r\n");
        }
        try out.appendSlice(allocator, "\x1b[0m");
        return out.toOwnedSlice(allocator);
    }
};

test "grid 写入宽字符并保留第二列占位" {
    const a = std.testing.allocator;
    var g = try Grid.init(a, 8, 2);
    defer g.deinit();
    g.clear(.{});
    const used = g.putText(0, 0, 8, "你好ab", .{ .bold = true });
    try std.testing.expectEqual(@as(usize, 6), used);
    try std.testing.expect(g.cells[0].cp == '你');
    try std.testing.expect(g.cells[1].continuation);
    try std.testing.expect(g.cells[2].cp == '好');
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.startsWith(u8, plain, "你好ab"));
}

test "grid 画圆角面板并带标题" {
    const a = std.testing.allocator;
    var g = try Grid.init(a, 24, 5);
    defer g.deinit();
    g.clear(.{});
    g.drawBox(0, 0, 24, 5, "CHAT", .{}, .{}, ROUNDED);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "╭─ CHAT") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "╰") != null);
}

test "grid ANSI 输出包含背景色且不超出区域" {
    const a = std.testing.allocator;
    var g = try Grid.init(a, 4, 2);
    defer g.deinit();
    g.clear(.{ .fg = .{ .r = 1, .g = 2, .b = 3 }, .bg = .{ .r = 4, .g = 5, .b = 6 } });
    _ = g.putText(0, 0, 4, "ab", .{ .bg = .{ .r = 4, .g = 5, .b = 6 } });
    const ansi = try g.ansiAlloc(a, true);
    defer a.free(ansi);
    try std.testing.expect(std.mem.indexOf(u8, ansi, "\x1b[38;2;1;2;3m") != null);
    try std.testing.expect(std.mem.indexOf(u8, ansi, "\x1b[48;2;4;5;6m") != null);
    const plain = try g.ansiAlloc(a, false);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "38;2") == null);
}
