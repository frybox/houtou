//! houtou TUI 的纯渲染层：只接收 Scene 数据并画进 Grid，不碰终端与模型，
//! 因此宽窄布局、颜色主题和组件输出都能在单元测试里直接断言。
const std = @import("std");
const width = @import("width.zig");
const grid = @import("grid.zig");

pub const Palette = struct {
    bg: grid.Color,
    panel: grid.Color,
    fg: grid.Color,
    mute: grid.Color,
    accent: grid.Color,
    cyan: grid.Color,
    warn: grid.Color,
    bad: grid.Color,
    sel: grid.Color,
    rule: grid.Color,
    violet: grid.Color,
};

/// 与 Strata 监控 TUI 相同的深色配色（#0e1113 / #161a1d / #34d399）。
pub const DARK = Palette{
    .bg = .{ .r = 0x0e, .g = 0x11, .b = 0x13 },
    .panel = .{ .r = 0x16, .g = 0x1a, .b = 0x1d },
    .fg = .{ .r = 0xee, .g = 0xf1, .b = 0xf3 },
    .mute = .{ .r = 0x8e, .g = 0x97, .b = 0x9f },
    .accent = .{ .r = 0x34, .g = 0xd3, .b = 0x99 },
    .cyan = .{ .r = 0x22, .g = 0xd3, .b = 0xee },
    .warn = .{ .r = 0xf5, .g = 0xc5, .b = 0x6b },
    .bad = .{ .r = 0xf2, .g = 0x8b, .b = 0x82 },
    .sel = .{ .r = 0x1f, .g = 0x2a, .b = 0x27 },
    .rule = .{ .r = 0x3a, .g = 0x41, .b = 0x46 },
    .violet = .{ .r = 0xa7, .g = 0x8b, .b = 0xfa },
};

/// Strata 的浅色主题。
pub const LIGHT = Palette{
    .bg = .{ .r = 0xf9, .g = 0xfa, .b = 0xfb },
    .panel = .{ .r = 0xff, .g = 0xff, .b = 0xff },
    .fg = .{ .r = 0x22, .g = 0x1e, .b = 0x1f },
    .mute = .{ .r = 0x5b, .g = 0x5f, .b = 0x66 },
    .accent = .{ .r = 0x0a, .g = 0x6b, .b = 0x4a },
    .cyan = .{ .r = 0x08, .g = 0x7b, .b = 0x9a },
    .warn = .{ .r = 0x8a, .g = 0x5a, .b = 0x00 },
    .bad = .{ .r = 0xb0, .g = 0x1a, .b = 0x2e },
    .sel = .{ .r = 0xcf, .g = 0xea, .b = 0xdf },
    .rule = .{ .r = 0xc9, .g = 0xce, .b = 0xd3 },
    .violet = .{ .r = 0x78, .g = 0x42, .b = 0xaf },
};

pub const Theme = enum { dark, light };

pub fn palette(t: Theme) *const Palette {
    return switch (t) {
        .dark => &DARK,
        .light => &LIGHT,
    };
}

pub const Glyphs = struct {
    unicode: bool = true,

    pub fn box(self: Glyphs) grid.BoxGlyphs {
        return if (self.unicode) grid.ROUNDED else grid.ASCII;
    }
    pub fn meterFull(self: Glyphs) []const u8 {
        return if (self.unicode) "█" else "#";
    }
    pub fn meterEmpty(self: Glyphs) []const u8 {
        return if (self.unicode) "░" else ".";
    }
    pub fn sparkRamp(self: Glyphs) []const u8 {
        return if (self.unicode) "▁▂▃▄▅▆▇█" else ".:-=+*#@";
    }
    pub fn spinner(self: Glyphs, tick: usize) []const u8 {
        if (self.unicode) {
            const frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
            return frames[tick % frames.len];
        }
        const frames = [_][]const u8{ "|", "/", "-", "\\" };
        return frames[tick % frames.len];
    }
    pub fn cursor(self: Glyphs) []const u8 {
        return if (self.unicode) "▌" else "#";
    }
    pub fn dot(self: Glyphs) []const u8 {
        return if (self.unicode) "·" else "-";
    }
    pub fn ellipsis(self: Glyphs) []const u8 {
        return if (self.unicode) "…" else ".";
    }
    pub fn arrow(self: Glyphs) []const u8 {
        return if (self.unicode) "›" else ">";
    }
    pub fn bullet(self: Glyphs) []const u8 {
        return if (self.unicode) "●" else "*";
    }
    pub fn updown(self: Glyphs) []const u8 {
        return if (self.unicode) "↑↓" else "Up/Down";
    }
};

pub const Role = enum { user, assistant, system, err };

pub const Entry = struct {
    role: Role,
    content: []const u8,
    reasoning: []const u8 = "",
    tool_lines: []const []const u8 = &.{},
    streaming: bool = false,
    meta: ?[]const u8 = null,
    notice: bool = false,
};

pub const State = enum { loading, idle, prefilling, generating };

pub const Sampling = struct {
    temperature: f32 = 0,
    top_k: usize = 0,
    top_p: f32 = 0,
    seed: u64 = 12345,
};

pub const Stats = struct {
    prefill_tok_s: ?f64 = null,
    decode_tok_s: ?f64 = null,
    current_tok_s: ?f64 = null,
    last_prefill_ms: ?f64 = null,
    last_decode_ms: ?f64 = null,
    turn_tokens: usize = 0,
    total_prompt: usize = 0,
    total_generated: usize = 0,
    turns: usize = 0,
    context_used: usize = 0,
    context_max: usize = 0,
    spec_rounds: usize = 0,
    spec_proposed: usize = 0,
    spec_accepted: usize = 0,
    elapsed_s: f64 = 0,
    live_elapsed_s: f64 = 0,
    spark: []const ?f64 = &.{},
    max_tokens: usize = 0,
    total_generated_last: usize = 0,
};

/// 跨帧保留的对话滚动状态。渲染时若总行数因流式输出增长，
/// 已上滚的视口会自动补上增量，保持当前顶行不被新输出推走。
pub const ScrollState = struct {
    scroll: usize = 0,
    total: usize = 0,
};

pub const Scene = struct {
    model_name: []const u8 = "",
    model_path: []const u8 = "",
    arch: []const u8 = "",
    backend: []const u8 = "",
    device: []const u8 = "",
    layers: ?u64 = null,
    hidden: ?u64 = null,
    adapter: ?[]const u8 = null,
    state: State = .loading,
    status: ?[]const u8 = null,
    status_is_error: bool = false,
    sampling: Sampling = .{},
    stats: Stats = .{},
    entries: []const Entry = &.{},
    live_content: []const u8 = "",
    live_reasoning: []const u8 = "",
    live_tools: []const []const u8 = &.{},
    input: []const u8 = "",
    cursor: usize = 0,
    scroll: usize = 0,
    scroll_state: ?*ScrollState = null,
    show_help: bool = false,
    theme: Theme = .dark,
    glyphs: Glyphs = .{},
    color: bool = true,
    tick: usize = 0,
};

fn sBase(p: *const Palette) grid.Style {
    return .{ .fg = p.fg, .bg = p.panel };
}

fn sFg(p: *const Palette, c: grid.Color) grid.Style {
    return .{ .fg = c, .bg = p.panel };
}

fn sBold(p: *const Palette, c: grid.Color) grid.Style {
    return .{ .fg = c, .bg = p.panel, .bold = true };
}

fn putEllipsized(
    g: *grid.Grid,
    x: usize,
    y: usize,
    max_cols: usize,
    text: []const u8,
    style: grid.Style,
    ellipsis: []const u8,
) usize {
    if (width.utf8Width(text) <= max_cols) return g.putText(x, y, max_cols, text, style);
    if (max_cols == 0) return 0;
    const ew = width.utf8Width(ellipsis);
    if (max_cols <= ew) return g.putText(x, y, max_cols, ellipsis, style);
    const cut = width.truncateToWidth(g.allocator, text, max_cols - ew) catch return 0;
    defer g.allocator.free(cut);
    var cols = g.putText(x, y, max_cols, cut, style);
    cols += g.putText(x + cols, y, max_cols - cols, ellipsis, style);
    return cols;
}

fn putMiddleEllipsized(
    g: *grid.Grid,
    x: usize,
    y: usize,
    max_cols: usize,
    text: []const u8,
    style: grid.Style,
    ellipsis: []const u8,
) usize {
    const out = width.middleEllipsize(g.allocator, text, max_cols, ellipsis) catch return g.putText(x, y, max_cols, text, style);
    defer g.allocator.free(out);
    return g.putText(x, y, max_cols, out, style);
}

/// 按显示宽度折行：保留显式换行，尽量在 ASCII 空格处断行，中文按列宽断开。
pub fn wrapLines(allocator: std.mem.Allocator, text: []const u8, max_cols: usize) ![][]const u8 {
    var lines: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (lines.items) |line| allocator.free(line);
        lines.deinit(allocator);
    }
    if (max_cols == 0) {
        try lines.append(allocator, try allocator.dupe(u8, ""));
        return lines.toOwnedSlice(allocator);
    }
    const clean = try std.mem.replaceOwned(u8, allocator, text, "\r\n", "\n");
    defer allocator.free(clean);
    const clean2 = try std.mem.replaceOwned(u8, allocator, clean, "\r", "");
    defer allocator.free(clean2);
    var it = std.mem.splitScalar(u8, clean2, '\n');
    while (it.next()) |para| {
        if (para.len == 0) {
            try lines.append(allocator, try allocator.dupe(u8, ""));
            continue;
        }
        var start: usize = 0;
        while (start < para.len) {
            var cols: usize = 0;
            var i = start;
            var last_space: ?usize = null;
            while (i < para.len) {
                const d = width.decodeNext(para, i);
                if (d.len == 0) break;
                const cw = width.codepointWidth(d.cp);
                if (cols + cw > max_cols) break;
                if (d.cp == ' ') last_space = i;
                cols += cw;
                i += d.len;
            }
            if (i >= para.len) {
                try lines.append(allocator, try allocator.dupe(u8, para[start..]));
                break;
            }
            var end = i;
            if (last_space) |sp| {
                if (sp > start) end = sp;
            }
            // 避免把宽字符的第二列切开；end 始终是码点边界。
            // 若单个字符宽度就超过 max_cols，也必须吃掉至少一个码点，否则死循环。
            if (end <= start) {
                const d = width.decodeNext(para, start);
                end = start + @max(d.len, 1);
            }
            try lines.append(allocator, try allocator.dupe(u8, para[start..end]));
            start = end;
            while (start < para.len and para[start] == ' ') start += 1;
        }
        if (para.len == 0) try lines.append(allocator, try allocator.dupe(u8, ""));
    }
    if (lines.items.len == 0) try lines.append(allocator, try allocator.dupe(u8, ""));
    return lines.toOwnedSlice(allocator);
}

fn codepointCount(s: []const u8) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const d = width.decodeNext(s, i);
        if (d.len == 0) break;
        n += 1;
        i += d.len;
    }
    return n;
}

fn nthCodepoint(bytes: []const u8, n: usize) u21 {
    var i: usize = 0;
    var k: usize = 0;
    while (i < bytes.len) {
        const d = width.decodeNext(bytes, i);
        if (d.len == 0) break;
        if (k == n) return d.cp;
        k += 1;
        i += d.len;
    }
    return ' ';
}

pub fn sparkline(allocator: std.mem.Allocator, values: []const ?f64, max_cols: usize, glyphs: Glyphs) ![]u8 {
    var start: usize = 0;
    if (values.len > max_cols) start = values.len - max_cols;
    const slice = values[start..];
    var lo: f64 = std.math.inf(f64);
    var hi: f64 = -std.math.inf(f64);
    var valid: usize = 0;
    for (slice) |v| {
        if (v) |x| {
            if (!std.math.isFinite(x)) continue;
            lo = @min(lo, x);
            hi = @max(hi, x);
            valid += 1;
        }
    }
    if (valid == 0) return allocator.dupe(u8, "--");
    const ramp = glyphs.sparkRamp();
    const levels = codepointCount(ramp);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (slice) |v| {
        if (v) |x| {
            const idx: usize = if (hi <= lo)
                levels / 2
            else blk: {
                const f = (x - lo) / (hi - lo);
                const scaled = f * @as(f64, @floatFromInt(levels - 1));
                break :blk @min(levels - 1, @as(usize, @intFromFloat(@floor(scaled + 0.5))));
            };
            const cp = nthCodepoint(ramp, idx);
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch 1;
            try out.appendSlice(allocator, buf[0..n]);
        } else {
            try out.append(allocator, ' ');
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn meter(allocator: std.mem.Allocator, value: f64, total: f64, max_cols: usize, glyphs: Glyphs) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const frac: f64 = if (total <= 0) 0 else std.math.clamp(value / total, 0.0, 1.0);
    const full: usize = @intFromFloat(@floor(frac * @as(f64, @floatFromInt(max_cols)) + 0.5));
    var i: usize = 0;
    while (i < max_cols) : (i += 1) {
        try out.appendSlice(allocator, if (i < full) glyphs.meterFull() else glyphs.meterEmpty());
    }
    return out.toOwnedSlice(allocator);
}

fn fmtFloat(allocator: std.mem.Allocator, comptime fmt: []const u8, args: anytype) ![]u8 {
    return std.fmt.allocPrint(allocator, fmt, args);
}

fn fmtDuration(allocator: std.mem.Allocator, seconds: f64) ![]u8 {
    if (!std.math.isFinite(seconds) or seconds < 0) return allocator.dupe(u8, "--");
    if (seconds < 60) return fmtFloat(allocator, "{d:.1}s", .{seconds});
    return fmtFloat(allocator, "{d:.0}m{d:.0}s", .{ @floor(seconds / 60), @floor(@mod(seconds, 60)) });
}

fn fmtTokens(allocator: std.mem.Allocator, n: usize) ![]u8 {
    if (n < 1000) return fmtFloat(allocator, "{d}", .{n});
    if (n < 1_000_000) return fmtFloat(allocator, "{d:.1}K", .{@as(f64, @floatFromInt(n)) / 1000.0});
    return fmtFloat(allocator, "{d:.2}M", .{@as(f64, @floatFromInt(n)) / 1_000_000.0});
}

const Span = struct {
    start: usize,
    end: usize,
    style: grid.Style,
};

const VisualLine = struct {
    text: []const u8,
    style: grid.Style,
    spans: []Span = &.{},
    cursor: bool = false,
};

const CodeLang = enum { plain, generic, python, c, zig, js, rust, go, java, bash, sql, json, yaml };

const KW_PYTHON = [_][]const u8{
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in",
    "is", "lambda", "match", "case", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield", "self",
};
const KW_C = [_][]const u8{
    "auto", "bool", "break", "case", "char", "class", "const", "constexpr", "continue", "default",
    "delete", "do", "double", "else", "enum", "explicit", "extern", "false", "float", "for", "friend",
    "goto", "if", "inline", "int", "long", "namespace", "new", "noexcept", "nullptr", "NULL", "operator",
    "private", "protected", "public", "register", "restrict", "return", "short", "signed", "sizeof",
    "static", "struct", "switch", "template", "this", "throw", "true", "try", "typedef", "typename",
    "union", "unsigned", "using", "virtual", "void", "volatile", "while", "__global__", "__device__",
    "__shared__", "__host__", "__constant__", "__launch_bounds__", "uint", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "size_t", "auto",
};
const KW_ZIG = [_][]const u8{
    "align", "allowzero", "and", "anyframe", "anytype", "asm", "async", "await", "break", "callconv",
    "catch", "comptime", "const", "continue", "defer", "else", "enum", "errdefer", "error", "export",
    "extern", "false", "fn", "for", "if", "inline", "noalias", "noinline", "null", "opaque", "or",
    "orelse", "packed", "pub", "return", "struct", "suspend", "switch", "test", "threadlocal", "true",
    "try", "undefined", "union", "unreachable", "var", "volatile", "while",
};
const KW_JS = [_][]const u8{
    "async", "await", "break", "case", "catch", "class", "const", "continue", "debugger", "default",
    "delete", "do", "else", "export", "extends", "false", "finally", "for", "from", "function", "if",
    "import", "in", "instanceof", "let", "new", "null", "of", "return", "static", "super", "switch",
    "this", "throw", "true", "try", "typeof", "undefined", "var", "void", "while", "with", "yield",
};
const KW_RUST = [_][]const u8{
    "Self", "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
    "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut",
    "pub", "ref", "return", "self", "static", "struct", "super", "trait", "true", "type", "unsafe",
    "use", "where", "while", "Some", "None", "Ok", "Err",
};
const KW_GO = [_][]const u8{
    "break", "case", "chan", "const", "continue", "default", "defer", "else", "fallthrough", "false",
    "for", "func", "go", "goto", "if", "import", "interface", "map", "nil", "package", "range",
    "return", "select", "struct", "switch", "true", "type", "var", "make", "new",
};
const KW_JAVA = [_][]const u8{
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class", "const",
    "continue", "default", "do", "double", "else", "enum", "extends", "false", "final", "finally",
    "float", "for", "if", "implements", "import", "instanceof", "int", "interface", "long", "native",
    "new", "null", "package", "private", "protected", "public", "return", "short", "static", "strictfp",
    "super", "switch", "synchronized", "this", "throw", "throws", "transient", "true", "try", "void",
    "volatile", "while",
};
const KW_BASH = [_][]const u8{
    "case", "declare", "do", "done", "elif", "else", "esac", "export", "fi", "for", "function", "if",
    "in", "local", "readonly", "return", "select", "then", "until", "while", "true", "false",
};
const KW_SQL = [_][]const u8{
    "all", "alter", "and", "as", "asc", "between", "by", "case", "create", "delete", "desc", "distinct",
    "drop", "else", "end", "from", "group", "having", "in", "index", "inner", "insert", "into", "is",
    "join", "left", "like", "limit", "not", "null", "offset", "on", "or", "order", "outer", "primary",
    "right", "select", "set", "table", "then", "union", "update", "values", "view", "when", "where",
};
const KW_COMMON = [_][]const u8{
    "break", "case", "catch", "class", "const", "continue", "def", "default", "else", "elif", "export",
    "false", "fn", "for", "from", "func", "function", "if", "import", "in", "let", "match", "new",
    "nil", "None", "null", "package", "pub", "return", "static", "struct", "switch", "then", "this",
    "true", "try", "type", "undefined", "var", "while",
};

fn wordIn(word: []const u8, list: []const []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, word, item)) return true;
    }
    return false;
}

fn parseCodeLang(info: []const u8) CodeLang {
    var end: usize = 0;
    while (end < info.len and info[end] != ' ' and info[end] != '\t' and info[end] != ',' and info[end] != '{') end += 1;
    const tok = info[0..end];
    if (tok.len == 0) return .generic;
    const pairs = [_]struct { name: []const u8, lang: CodeLang }{
        .{ .name = "python", .lang = .python }, .{ .name = "py", .lang = .python },
        .{ .name = "c", .lang = .c },          .{ .name = "h", .lang = .c },
        .{ .name = "cpp", .lang = .c },        .{ .name = "c++", .lang = .c },
        .{ .name = "cc", .lang = .c },         .{ .name = "cxx", .lang = .c },
        .{ .name = "cuda", .lang = .c },       .{ .name = "cu", .lang = .c },
        .{ .name = "zig", .lang = .zig },
        .{ .name = "js", .lang = .js },        .{ .name = "javascript", .lang = .js },
        .{ .name = "ts", .lang = .js },        .{ .name = "typescript", .lang = .js },
        .{ .name = "rust", .lang = .rust },    .{ .name = "rs", .lang = .rust },
        .{ .name = "go", .lang = .go },        .{ .name = "golang", .lang = .go },
        .{ .name = "java", .lang = .java },    .{ .name = "kotlin", .lang = .java },
        .{ .name = "bash", .lang = .bash },    .{ .name = "sh", .lang = .bash },
        .{ .name = "shell", .lang = .bash },   .{ .name = "zsh", .lang = .bash },
        .{ .name = "sql", .lang = .sql },
        .{ .name = "json", .lang = .json },
        .{ .name = "yaml", .lang = .yaml },    .{ .name = "yml", .lang = .yaml },
        .{ .name = "text", .lang = .plain },   .{ .name = "txt", .lang = .plain },
        .{ .name = "plain", .lang = .plain },  .{ .name = "markdown", .lang = .plain },
        .{ .name = "md", .lang = .plain },
    };
    for (pairs) |pair| {
        if (std.ascii.eqlIgnoreCase(tok, pair.name)) return pair.lang;
    }
    return .generic;
}

fn isCodeKeyword(lang: CodeLang, word: []const u8) bool {
    return switch (lang) {
        .python => wordIn(word, &KW_PYTHON),
        .c => wordIn(word, &KW_C),
        .zig => wordIn(word, &KW_ZIG),
        .js => wordIn(word, &KW_JS),
        .rust => wordIn(word, &KW_RUST),
        .go => wordIn(word, &KW_GO),
        .java => wordIn(word, &KW_JAVA),
        .bash => wordIn(word, &KW_BASH),
        .sql => wordIn(word, &KW_SQL),
        .json => wordIn(word, &.{ "true", "false", "null" }),
        .yaml => wordIn(word, &.{ "true", "false", "null", "yes", "no", "on", "off" }),
        .plain, .generic => wordIn(word, &KW_COMMON),
    };
}

fn addSpan(allocator: std.mem.Allocator, list: *std.ArrayList(Span), start: usize, end: usize, style: grid.Style) !void {
    if (end <= start) return;
    if (list.items.len > 0) {
        const last = &list.items[list.items.len - 1];
        if (last.end == start and last.style.eql(style)) {
            last.end = end;
            return;
        }
    }
    try list.append(allocator, .{ .start = start, .end = end, .style = style });
}

fn commentPrefix(line: []const u8, i: usize, lang: CodeLang) ?usize {
    const r = line[i..];
    if (r.len == 0) return null;
    switch (lang) {
        .python, .bash, .yaml => return if (r[0] == '#') 1 else null,
        .sql => {
            if (std.mem.startsWith(u8, r, "--")) return 2;
            return if (r[0] == '#') 1 else null;
        },
        .c, .zig, .js, .rust, .go, .java => return if (std.mem.startsWith(u8, r, "//")) 2 else null,
        .generic => {
            if (std.mem.startsWith(u8, r, "//")) return 2;
            return if (r[0] == '#') 1 else null;
        },
        else => return null,
    }
}

fn onlySpacePrefix(line: []const u8, end: usize) bool {
    for (line[0..end]) |c| {
        if (c != ' ' and c != '\t') return false;
    }
    return true;
}

fn isIdentStart(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or b == '_' or b == '$';
}
fn isIdentCont(b: u8) bool {
    return isIdentStart(b) or (b >= '0' and b <= '9');
}

fn highlightCodeLine(
    allocator: std.mem.Allocator,
    line: []const u8,
    lang: CodeLang,
    base: grid.Style,
    p: *const Palette,
) ![]Span {
    var spans: std.ArrayList(Span) = .empty;
    errdefer spans.deinit(allocator);
    if (line.len == 0 or lang == .plain) {
        spans.deinit(allocator);
        return &.{};
    }
    const kw_style = grid.Style{ .fg = p.violet, .bg = base.bg, .bold = true };
    const str_style = grid.Style{ .fg = p.accent, .bg = base.bg };
    const num_style = grid.Style{ .fg = p.warn, .bg = base.bg };
    const com_style = grid.Style{ .fg = p.mute, .bg = base.bg, .italic = true };
    const fn_style = grid.Style{ .fg = p.cyan, .bg = base.bg };
    const pre_style = grid.Style{ .fg = p.violet, .bg = base.bg };
    var i: usize = 0;
    while (i < line.len) {
        const b = line[i];
        if (lang == .c and b == '#' and onlySpacePrefix(line, i)) {
            try addSpan(allocator, &spans, i, line.len, pre_style);
            break;
        }
        if (commentPrefix(line, i, lang)) |clen| {
            try addSpan(allocator, &spans, i, line.len, com_style);
            _ = clen;
            break;
        }
        if (b == '"' or b == '\'' or (b == '`' and (lang == .js or lang == .go or lang == .bash))) {
            const triple = lang == .python and i + 3 <= line.len and line[i + 1] == b and line[i + 2] == b;
            var j: usize = if (triple) i + 3 else i + 1;
            if (triple) {
                var closed = false;
                while (j + 2 < line.len) : (j += 1) {
                    if (line[j] == b and line[j + 1] == b and line[j + 2] == b) {
                        j += 3;
                        closed = true;
                        break;
                    }
                }
                if (!closed) j = line.len;
            } else {
                while (j < line.len) {
                    if (line[j] == '\\' and j + 1 < line.len) {
                        j += 2;
                        continue;
                    }
                    if (line[j] == b) {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
            }
            try addSpan(allocator, &spans, i, j, str_style);
            i = j;
            continue;
        }
        if (b >= '0' and b <= '9') {
            var j = i + 1;
            while (j < line.len and (isIdentCont(line[j]) or line[j] == '.')) j += 1;
            try addSpan(allocator, &spans, i, j, num_style);
            i = j;
            continue;
        }
        if (isIdentStart(b)) {
            var j = i + 1;
            while (j < line.len and isIdentCont(line[j])) j += 1;
            const word = line[i..j];
            var style = base;
            if (isCodeKeyword(lang, word)) {
                style = kw_style;
            } else {
                var k = j;
                while (k < line.len and (line[k] == ' ' or line[k] == '\t')) k += 1;
                if (k < line.len and line[k] == '(') style = fn_style;
            }
            try addSpan(allocator, &spans, i, j, style);
            i = j;
            continue;
        }
        // 非 ASCII 或其他符号按码点前进，保证 UTF-8 边界不被切开。
        const d = width.decodeNext(line, i);
        const n = if (d.len == 0) 1 else d.len;
        try addSpan(allocator, &spans, i, i + n, base);
        i += n;
    }
    return spans.toOwnedSlice(allocator);
}

fn appendWrappedSpans(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    text: []const u8,
    spans: []const Span,
    max_cols: usize,
    base: grid.Style,
) !void {
    if (text.len == 0 or max_cols == 0) {
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
        return;
    }
    var start: usize = 0;
    while (start < text.len) {
        var cols: usize = 0;
        var i = start;
        while (i < text.len) {
            const d = width.decodeNext(text, i);
            if (d.len == 0) break;
            const cw = width.codepointWidth(d.cp);
            if (cols + cw > max_cols) break;
            cols += cw;
            i += d.len;
        }
        if (i == start) {
            const d = width.decodeNext(text, start);
            i = start + @max(d.len, 1);
        }
        const chunk = text[start..i];
        var count: usize = 0;
        for (spans) |sp| {
            if (sp.end > start and sp.start < i) count += 1;
        }
        var clipped: []Span = &.{};
        if (count > 0) {
            clipped = try allocator.alloc(Span, count);
            var k: usize = 0;
            for (spans) |sp| {
                const a = @max(sp.start, start);
                const b = @min(sp.end, i);
                if (a < b) {
                    clipped[k] = .{ .start = a - start, .end = b - start, .style = sp.style };
                    k += 1;
                }
            }
        }
        try lines.append(allocator, .{
            .text = try allocator.dupe(u8, chunk),
            .style = base,
            .spans = clipped,
        });
        start = i;
    }
}

fn appendPlainWrapped(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    text: []const u8,
    cols: usize,
    style: grid.Style,
) !void {
    const wrapped = try wrapLines(allocator, text, cols);
    defer allocator.free(wrapped);
    for (wrapped) |ln| try lines.append(allocator, .{ .text = ln, .style = style });
}

/// 按显式换行拆分，识别 ``` 围栏代码块并按语言着色；普通文本保持原有折行行为。
fn appendContentLines(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    text: []const u8,
    cols: usize,
    base: grid.Style,
    p: *const Palette,
) !void {
    var in_code = false;
    var lang: CodeLang = .generic;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        const lt = std.mem.trimStart(u8, line, " \t");
        if (!in_code) {
            if (std.mem.startsWith(u8, lt, "```")) {
                lang = parseCodeLang(std.mem.trim(u8, lt[3..], " \t"));
                in_code = true;
                const fence_style = grid.Style{ .fg = p.mute, .bg = base.bg, .italic = true };
                try appendPlainWrapped(allocator, lines, line, cols, fence_style);
                continue;
            }
            try appendPlainWrapped(allocator, lines, line, cols, base);
        } else {
            if (std.mem.startsWith(u8, lt, "```") and std.mem.trim(u8, lt[3..], " \t").len == 0) {
                in_code = false;
                const fence_style = grid.Style{ .fg = p.mute, .bg = base.bg, .italic = true };
                try appendPlainWrapped(allocator, lines, line, cols, fence_style);
                continue;
            }
            const spans = try highlightCodeLine(allocator, line, lang, base, p);
            defer if (spans.len > 0) allocator.free(spans);
            try appendWrappedSpans(allocator, lines, line, spans, cols, base);
        }
    }
}

/// 给每一行加固定前缀（推理内容缩进），同时平移语法高亮 span 偏移。
fn appendPrefixedContentLines(
    allocator: std.mem.Allocator,
    lines: *std.ArrayList(VisualLine),
    text: []const u8,
    cols: usize,
    base: grid.Style,
    p: *const Palette,
    prefix: []const u8,
) !void {
    const pw = width.utf8Width(prefix);
    const content_cols = if (cols > pw) cols - pw else cols;
    var temp: std.ArrayList(VisualLine) = .empty;
    defer temp.deinit(allocator);
    try appendContentLines(allocator, &temp, text, content_cols, base, p);
    var freed: usize = 0;
    errdefer {
        while (freed < temp.items.len) : (freed += 1) freeVisualLine(allocator, temp.items[freed]);
    }
    for (temp.items) |ln| {
        const merged = try std.mem.concat(allocator, u8, &.{ prefix, ln.text });
        var out_spans: []Span = &.{};
        if (ln.spans.len > 0) {
            out_spans = try allocator.alloc(Span, ln.spans.len + 1);
            out_spans[0] = .{ .start = 0, .end = prefix.len, .style = base };
            for (ln.spans, 0..) |sp, k| {
                out_spans[k + 1] = .{
                    .start = sp.start + prefix.len,
                    .end = sp.end + prefix.len,
                    .style = sp.style,
                };
            }
        }
        allocator.free(ln.text);
        if (ln.spans.len > 0) allocator.free(ln.spans);
        freed += 1;
        try lines.append(allocator, .{
            .text = merged,
            .style = ln.style,
            .spans = out_spans,
            .cursor = ln.cursor,
        });
    }
}

fn freeVisualLine(allocator: std.mem.Allocator, ln: VisualLine) void {
    allocator.free(ln.text);
    if (ln.spans.len > 0) allocator.free(ln.spans);
}

fn drawVisualLine(g: *grid.Grid, x: usize, y: usize, max_cols: usize, ln: VisualLine) usize {
    if (ln.spans.len == 0) return g.putText(x, y, max_cols, ln.text, ln.style);
    var cols: usize = 0;
    for (ln.spans) |sp| {
        if (cols >= max_cols) break;
        if (sp.start >= ln.text.len) break;
        const end = @min(sp.end, ln.text.len);
        if (end <= sp.start) continue;
        const used = g.putText(x + cols, y, max_cols - cols, ln.text[sp.start..end], sp.style);
        cols += used;
    }
    return cols;
}

const PanelLine = struct {
    a: []const u8,
    a_style: grid.Style,
    b: []const u8 = "",
    b_style: grid.Style = .{},
};

fn buildTranscript(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    g: Glyphs,
) !std.ArrayList(VisualLine) {
    var lines: std.ArrayList(VisualLine) = .empty;
    const base = sBase(p);

    for (scene.entries, 0..) |entry, idx| {
        if (idx > 0) try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
        if (entry.notice) {
            const wrapped = try wrapLines(allocator, entry.content, cols);
            defer freeLines(allocator, wrapped);
            const style = if (entry.role == .err) sFg(p, p.bad) else sFg(p, p.mute);
            for (wrapped) |ln| try lines.append(allocator, .{ .text = try allocator.dupe(u8, ln), .style = style });
            continue;
        }
        const header_style = switch (entry.role) {
            .user => sBold(p, p.accent),
            .assistant => sBold(p, p.cyan),
            .system => sBold(p, p.warn),
            .err => sBold(p, p.bad),
        };
        const header_text: []const u8 = switch (entry.role) {
            .user => try fmtFloat(allocator, "{s} YOU", .{g.arrow()}),
            .assistant => try fmtFloat(allocator, "{s} HOUTOU", .{g.bullet()}),
            .system => try fmtFloat(allocator, "{s} SYSTEM", .{g.dot()}),
            .err => try allocator.dupe(u8, "! ERROR"),
        };
        try lines.append(allocator, .{ .text = header_text, .style = header_style });
        if (entry.reasoning.len > 0) {
            const rstyle = grid.Style{ .fg = p.mute, .bg = p.panel, .italic = true };
            try appendPrefixedContentLines(allocator, &lines, entry.reasoning, cols, rstyle, p, "  ");
        }
        if (entry.content.len > 0) {
            const style = if (entry.role == .err) sFg(p, p.bad) else base;
            if (entry.role == .err) {
                try appendPlainWrapped(allocator, &lines, entry.content, cols, style);
            } else {
                try appendContentLines(allocator, &lines, entry.content, cols, style, p);
            }
        }
        for (entry.tool_lines) |tool| {
            const wrapped = try wrapLines(allocator, tool, cols);
            defer freeLines(allocator, wrapped);
            for (wrapped, 0..) |ln, k| {
                const pref = try std.mem.concat(allocator, u8, &.{ if (k == 0) "  tool: " else "        ", ln });
                try lines.append(allocator, .{ .text = pref, .style = sFg(p, p.warn) });
            }
        }
        if (entry.meta) |m| {
            const wrapped = try wrapLines(allocator, m, cols);
            defer freeLines(allocator, wrapped);
            for (wrapped) |ln| try lines.append(allocator, .{ .text = try allocator.dupe(u8, ln), .style = sFg(p, p.mute) });
        }
    }

    // 流式中的助手消息
    const streaming = scene.state == .prefilling or scene.state == .generating;
    if (streaming) {
        if (scene.entries.len > 0) try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
        const tick = scene.tick;
        const head = switch (scene.state) {
            .prefilling => try fmtFloat(allocator, "{s} {s} HOUTOU  {s} reading prompt  {d:.1}s", .{ g.spinner(tick), g.bullet(), g.dot(), scene.stats.live_elapsed_s }),
            .generating => if (scene.stats.current_tok_s) |tps|
                try fmtFloat(allocator, "{s} {s} HOUTOU  {s} generating  {d:.1}s  {s} {d:.1} tok/s", .{ g.spinner(tick), g.bullet(), g.dot(), scene.stats.live_elapsed_s, g.dot(), tps })
            else
                try fmtFloat(allocator, "{s} {s} HOUTOU  {s} generating  {d:.1}s", .{ g.spinner(tick), g.bullet(), g.dot(), scene.stats.live_elapsed_s }),
            else => try allocator.dupe(u8, ""),
        };
        try lines.append(allocator, .{ .text = head, .style = sBold(p, p.cyan) });
        if (scene.live_reasoning.len > 0) {
            const rstyle = grid.Style{ .fg = p.mute, .bg = p.panel, .italic = true };
            try appendPrefixedContentLines(allocator, &lines, scene.live_reasoning, cols, rstyle, p, "  ");
        }
        if (scene.live_content.len > 0) {
            const before = lines.items.len;
            try appendContentLines(allocator, &lines, scene.live_content, cols, base, p);
            if (lines.items.len > before) lines.items[lines.items.len - 1].cursor = true;
        } else {
            try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base, .cursor = true });
        }
        for (scene.live_tools) |tool| {
            const wrapped = try wrapLines(allocator, tool, cols);
            defer freeLines(allocator, wrapped);
            for (wrapped, 0..) |ln, k| {
                const pref = try std.mem.concat(allocator, u8, &.{ if (k == 0) "  tool: " else "        ", ln });
                try lines.append(allocator, .{ .text = pref, .style = sFg(p, p.warn) });
            }
        }
    }

    if (lines.items.len == 0 and scene.state == .idle) {
        // 所有 VisualLine.text 都由调用方 allocator 拥有并在清理时 free，
        // 因此这里也要复制，不能直接引用只读字符串字面量。
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, "Start a conversation"), .style = sBold(p, p.accent) });
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, ""), .style = base });
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, "Type a message below and press Enter."), .style = sFg(p, p.mute) });
        try lines.append(allocator, .{ .text = try allocator.dupe(u8, "/help lists commands and keys."), .style = sFg(p, p.mute) });
    }
    return lines;
}

fn freeLines(allocator: std.mem.Allocator, lines: [][]const u8) void {
    for (lines) |line| allocator.free(line);
    allocator.free(lines);
}

fn drawPanel(
    g: *grid.Grid,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    title: ?[]const u8,
    p: *const Palette,
    glyphs: Glyphs,
    border_color: grid.Color,
) void {
    if (w < 2 or h < 2) return;
    g.fillRect(x, y, w, h, sBase(p));
    g.drawBox(x, y, w, h, title, .{ .fg = border_color, .bg = p.panel }, sBold(p, p.accent), glyphs.box());
}

fn drawPanelLines(g: *grid.Grid, x: usize, y: usize, w: usize, h: usize, lines: []const PanelLine) void {
    if (w == 0 or h == 0) return;
    for (lines, 0..) |ln, i| {
        if (i >= h) break;
        var cols = g.putText(x, y + i, w, ln.a, ln.a_style);
        if (ln.b.len > 0 and cols < w) {
            cols += g.putText(x + cols, y + i, w - cols, ln.b, ln.b_style);
        }
    }
}

fn resolveChatScroll(scene: Scene, total: usize, visible: usize) usize {
    const max_scroll = if (total > visible) total - visible else 0;
    var scroll = if (scene.scroll_state) |st| st.scroll else scene.scroll;
    if (scene.scroll_state) |st| {
        if (st.total != 0 and total > st.total and scroll > 0) {
            scroll +|= total - st.total;
        }
        scroll = @min(scroll, max_scroll);
        st.total = total;
        st.scroll = scroll;
    } else {
        scroll = @min(scroll, max_scroll);
    }
    return scroll;
}

fn drawChatPanel(
    allocator: std.mem.Allocator,
    g: *grid.Grid,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    scene: Scene,
    p: *const Palette,
    glyphs: Glyphs,
    compact_extra: ?[]const u8,
) !void {
    const chat_ix = x + 2;
    const chat_iy = y + 1;
    const chat_iw = if (w > 4) w - 4 else 0;
    const chat_ih = if (h > 2) h - 2 else 0;
    if (chat_iw == 0 or chat_ih == 0) {
        const title = if (compact_extra) |extra|
            try fmtFloat(allocator, "CHAT{s}", .{extra})
        else
            "CHAT";
        drawPanel(g, x, y, w, h, title, p, glyphs, p.rule);
        return;
    }
    var lines = try buildTranscript(allocator, scene, chat_iw, p, glyphs);
    defer {
        for (lines.items) |ln| freeVisualLine(allocator, ln);
        lines.deinit(allocator);
    }
    const total = lines.items.len;
    const scroll = resolveChatScroll(scene, total, chat_ih);
    const suffix: []const u8 = if (scroll > 0)
        try fmtFloat(allocator, "  {s} {d}", .{ glyphs.updown(), scroll })
    else
        "";
    const title = if (compact_extra) |extra|
        try fmtFloat(allocator, "CHAT{s}{s}", .{ extra, suffix })
    else
        try fmtFloat(allocator, "CHAT{s}", .{suffix});
    drawPanel(g, x, y, w, h, title, p, glyphs, p.rule);
    const start = if (total > chat_ih) total - chat_ih - scroll else 0;
    const count = @min(chat_ih, total - @min(start, total));
    var row: usize = 0;
    while (row < count) : (row += 1) {
        const ln = lines.items[start + row];
        const cols = drawVisualLine(g, chat_ix, chat_iy + row, chat_iw, ln);
        if (ln.cursor and cols < chat_iw) {
            _ = g.putText(chat_ix + cols, chat_iy + row, chat_iw - cols, glyphs.cursor(), sBold(p, p.accent));
        }
    }
}

pub fn render(allocator: std.mem.Allocator, g: *grid.Grid, scene: Scene) !void {
    const p = palette(scene.theme);
    const glyphs = scene.glyphs;
    const bg_base = grid.Style{ .bg = p.bg };
    g.clear(bg_base);
    if (g.w < 20 or g.h < 8) {
        _ = g.putText(0, 0, g.w, "houtou TUI", sBase(p));
        return;
    }
    // 外壳：与 Strata 一样左右各留 1 列背景边距。
    const inner_x: usize = 1;
    const inner_w: usize = g.w - 2;
    g.fillRect(inner_x, 0, inner_w, g.h, sBase(p));

    const base = sBase(p);
    const ell = glyphs.ellipsis();

    // ---------------- 顶部标题栏
    const head_title: ?[]const u8 = null;
    g.drawBox(inner_x, 0, inner_w, 3, head_title, .{ .fg = p.accent, .bg = p.panel }, sBold(p, p.accent), glyphs.box());
    {
        const hx = inner_x + 2;
        const hy: usize = 1;
        const avail = inner_w - 4;
        var x = hx;
        x += g.putText(x, hy, avail, "HOUTOU", sBold(p, p.accent));
        x += g.putText(x, hy, avail - (x - hx), "  /  TUI", sBold(p, p.accent));
        x += g.putText(x, hy, avail - (x - hx), "   ", base);
        const state_text = switch (scene.state) {
            .loading => "LOADING",
            .idle => "READY",
            .prefilling => "READING",
            .generating => "GENERATING",
        };
        const state_color: grid.Color = switch (scene.state) {
            .loading, .prefilling => p.warn,
            .idle, .generating => p.accent,
        };
        x += g.putText(x, hy, avail - (x - hx), state_text, sBold(p, state_color));
        x += g.putText(x, hy, avail - (x - hx), "   ", base);
        const model_room = if (avail > (x - hx)) avail - (x - hx) else 0;
        // 给右侧后端信息预留位置。
        const right_text = if (scene.device.len > 0)
            try fmtFloat(allocator, "{s} {s} {s}", .{ scene.backend, glyphs.dot(), scene.device })
        else
            try fmtFloat(allocator, "{s}", .{scene.backend});
        const right_w = width.utf8Width(right_text);
        const show_right = right_w + 4 <= avail and avail > right_w + 12;
        const model_max = if (show_right and model_room > right_w + 2) model_room - right_w - 2 else model_room;
        _ = putEllipsized(g, x, hy, model_max, scene.model_name, base, ell);
        if (show_right) {
            const rx = inner_x + inner_w - 2 - right_w;
            _ = g.putText(rx, hy, right_w, right_text, sFg(p, p.mute));
        }
    }

    const input_y = g.h - 4;
    const main_y: usize = 3;
    const main_h = if (input_y > main_y + 1) input_y - main_y else 0;
    const wide = g.w >= 100 and g.h >= 26 and main_h >= 12;
    const help_visible = scene.show_help;

    // ---------------- 主体
    if (main_h > 0) {
        if (scene.state == .loading) {
            drawLoading(allocator, g, scene, inner_x, main_y, inner_w, main_h, p, glyphs);
        } else if (wide) {
            const gap: usize = 1;
            const left_w = @max(40, (inner_w * 58) / 100);
            const left_w_eff = @min(left_w, if (inner_w > gap + 20) inner_w - gap - 20 else inner_w);
            const right_w = if (inner_w > left_w_eff + gap) inner_w - left_w_eff - gap else 0;
            const right_x = inner_x + left_w_eff + gap;

            // 左侧对话
            try drawChatPanel(allocator, g, inner_x, main_y, left_w_eff, main_h, scene, p, glyphs, null);

            // 右侧信息面板
            if (right_w >= 24) {
                var session_h: usize = if (main_h >= 24) 12 else 11;
                if (main_h < 18) session_h = @max(6, main_h - 6);
                if (session_h + 1 + 5 > main_h) session_h = if (main_h > 7) main_h - 6 else 5;
                const perf_h = if (main_h > session_h + 1) main_h - session_h - 1 else 0;
                const riw = right_w - 4;
                const session_title = "SESSION";
                drawPanel(g, right_x, main_y, right_w, session_h, session_title, p, glyphs, p.rule);
                const session_lines = try buildSessionLines(allocator, scene, riw, p, glyphs);
                defer {
                    for (session_lines) |ln| {
                        allocator.free(ln.a);
                        if (ln.b.len > 0) allocator.free(ln.b);
                    }
                    allocator.free(session_lines);
                }
                if (riw > 0) drawPanelLines(g, right_x + 2, main_y + 1, riw, session_h - 2, session_lines);

                if (perf_h >= 4) {
                    const perf_y = main_y + session_h + 1;
                    drawPanel(g, right_x, perf_y, right_w, perf_h, "PERFORMANCE", p, glyphs, p.rule);
                    const perf_lines = try buildPerfLines(allocator, scene, riw, p, glyphs);
                    defer {
                        for (perf_lines) |ln| {
                            allocator.free(ln.a);
                            if (ln.b.len > 0) allocator.free(ln.b);
                        }
                        allocator.free(perf_lines);
                    }
                    if (riw > 0) drawPanelLines(g, right_x + 2, perf_y + 1, riw, perf_h - 2, perf_lines);
                }
            }
        } else {
            // 紧凑布局：只保留 CHAT，状态/速率合进标题。
            const compact_extra: []const u8 = if (scene.state == .generating)
                if (scene.stats.current_tok_s) |tps|
                    try fmtFloat(allocator, "  {s} {d:.1} tok/s  {s} ctx {d}/{d}", .{ glyphs.dot(), tps, glyphs.dot(), scene.stats.context_used, scene.stats.context_max })
                else
                    try fmtFloat(allocator, "  {s} ctx {d}/{d}", .{ glyphs.dot(), scene.stats.context_used, scene.stats.context_max })
            else if (scene.stats.context_max > 0)
                try fmtFloat(allocator, "  {s} {s}  {s} ctx {d}/{d}", .{ glyphs.dot(), scene.model_name, glyphs.dot(), scene.stats.context_used, scene.stats.context_max })
            else
                try allocator.dupe(u8, "");
            try drawChatPanel(allocator, g, inner_x, main_y, inner_w, main_h, scene, p, glyphs, compact_extra);
        }
    }

    // ---------------- 输入框
    {
        const border = if (scene.state == .loading) p.rule else p.accent;
        drawPanel(g, inner_x, input_y, inner_w, 3, "MESSAGE", p, glyphs, border);
        const iy = input_y + 1;
        const ix = inner_x + 2;
        const content_w = if (inner_w > 4) inner_w - 4 else 0;
        if (content_w > 0 and iy < g.h) {
            if (scene.state == .loading) {
                _ = g.putText(ix, iy, content_w, "Loading model, tokenizer and template...", sFg(p, p.mute));
            } else {
                var x = ix;
                x += g.putText(x, iy, content_w, glyphs.arrow(), sBold(p, p.accent));
                x += g.putText(x, iy, content_w - (x - ix), " ", base);
                const avail = if (ix + content_w > x) ix + content_w - x else 0;
                if (avail > 0) drawInput(g, x, iy, avail, scene, p, glyphs);
            }
        }
    }

    // ---------------- 底部提示行
    {
        const hy = g.h - 1;
        const hints: []const u8 = if (help_visible)
            "Esc close"
        else switch (scene.state) {
            .loading => "Ctrl+C quit",
            .prefilling, .generating => try fmtFloat(allocator, "Ctrl+C stop   PgUp/PgDn scroll   F1 help", .{}),
            .idle => try fmtFloat(allocator, "Enter send   {s} history   PgUp/PgDn scroll   F1 help   Ctrl+T theme   Ctrl+C quit", .{glyphs.updown()}),
        };
        var right_buf: []const u8 = "";
        var right_style = sFg(p, p.mute);
        if (scene.status) |st| {
            right_buf = st;
            right_style = if (scene.status_is_error) sFg(p, p.bad) else sFg(p, p.mute);
        } else {
            right_buf = switch (scene.state) {
                .loading => try fmtFloat(allocator, "loading {d:.1}s", .{scene.stats.live_elapsed_s}),
                .idle => try fmtFloat(allocator, "ready", .{}),
                .prefilling => try fmtFloat(allocator, "reading prompt {d:.1}s", .{scene.stats.live_elapsed_s}),
                .generating => if (scene.stats.current_tok_s) |tps|
                    try fmtFloat(allocator, "generating {d:.1}s {s} {d:.1} tok/s", .{ scene.stats.live_elapsed_s, glyphs.dot(), tps })
                else
                    try fmtFloat(allocator, "generating {d:.1}s", .{scene.stats.live_elapsed_s}),
            };
        }
        const rw = width.utf8Width(right_buf);
        const area_x = inner_x;
        const area_w = inner_w;
        if (rw + 2 < area_w) {
            _ = putEllipsized(g, area_x, hy, area_w - rw - 2, hints, sFg(p, p.mute), ell);
            _ = g.putText(area_x + area_w - rw, hy, rw, right_buf, right_style);
        } else {
            _ = putEllipsized(g, area_x, hy, area_w, hints, sFg(p, p.mute), ell);
        }
    }

    // ---------------- 帮助浮层
    if (help_visible) drawHelp(allocator, g, p, glyphs);
}

fn drawInput(
    g: *grid.Grid,
    x: usize,
    y: usize,
    avail: usize,
    scene: Scene,
    p: *const Palette,
    glyphs: Glyphs,
) void {
    if (avail == 0) return;
    if (scene.input.len == 0) {
        _ = g.putText(x, y, avail, glyphs.cursor(), sBold(p, p.accent));
        if (avail > 1) _ = putEllipsized(g, x + 1, y, avail - 1, " Send a message...", sFg(p, p.mute), glyphs.ellipsis());
        g.cursor_x = @min(x, g.w - 1);
        g.cursor_y = y;
        return;
    }
    const cur = @min(scene.cursor, scene.input.len);
    // 光标必须可见：必要时把显示窗口左移，整体思路与单行输入框一致。
    var before_cols = width.utf8Width(scene.input[0..cur]);
    var start: usize = 0;
    while (before_cols >= avail and start < cur) {
        const d = width.decodeNext(scene.input, start);
        if (d.len == 0) break;
        const cw = width.codepointWidth(d.cp);
        before_cols -= cw;
        start += d.len;
    }
    const room = if (start > 0 and before_cols >= avail) 0 else avail;
    const cols = g.putText(x, y, room, scene.input[start..cur], sBase(p));
    const cx = x + cols;
    g.cursor_x = @min(cx, g.w - 1);
    g.cursor_y = y;
    if (cur < scene.input.len) {
        const d = width.decodeNext(scene.input, cur);
        if (d.cp != '\n' and d.cp != '\r') {
            const cw = width.codepointWidth(d.cp);
            if (cx + cw <= x + room) {
                _ = g.putChar(cx, y, d.cp, .{ .fg = p.panel, .bg = p.accent });
                const tail_x = cx + cw;
                _ = g.putText(tail_x, y, if (x + room > tail_x) x + room - tail_x else 0, scene.input[cur + d.len ..], sBase(p));
            }
        }
    } else if (cx < x + room) {
        _ = g.putText(cx, y, x + room - cx, glyphs.cursor(), sBold(p, p.accent));
    }
}

fn drawLoading(
    allocator: std.mem.Allocator,
    g: *grid.Grid,
    scene: Scene,
    inner_x: usize,
    main_y: usize,
    inner_w: usize,
    main_h: usize,
    p: *const Palette,
    glyphs: Glyphs,
) void {
    const box_w = @min(@max(40, @min(66, inner_w - 4)), inner_w - 2);
    const box_h = @min(@as(usize, 9), main_h);
    if (box_w < 10 or box_h < 4) return;
    const bx = inner_x + (inner_w - box_w) / 2;
    const by = main_y + (main_h - box_h) / 2;
    drawPanel(g, bx, by, box_w, box_h, "LOADING", p, glyphs, p.accent);
    const iw = box_w - 4;
    const ix = bx + 2;
    const iy = by + 1;
    if (iw == 0 or box_h < 3) return;
    const spin = glyphs.spinner(scene.tick);
    const line1 = fmtFloat(allocator, "{s}  Loading model", .{spin}) catch return;
    _ = g.putText(ix, iy, iw, line1, sBold(p, p.accent));
    if (box_h > 3) {
        _ = putMiddleEllipsized(g, ix, iy + 1, iw, if (scene.model_name.len > 0) scene.model_name else "model", sBase(p), glyphs.ellipsis());
    }
    if (box_h > 4 and scene.model_path.len > 0) {
        _ = putMiddleEllipsized(g, ix, iy + 2, iw, scene.model_path, sFg(p, p.mute), glyphs.ellipsis());
    }
    if (box_h > 5) {
        _ = g.putText(ix, iy + 3, iw, "Reading weights, tokenizer and chat template.", sFg(p, p.mute));
    }
    if (box_h > 6) {
        const elapsed = fmtFloat(allocator, "elapsed {d:.1}s", .{scene.stats.live_elapsed_s}) catch return;
        _ = g.putText(ix, iy + 4, iw, elapsed, sFg(p, p.mute));
    }
}

fn labelAlloc(allocator: std.mem.Allocator, label: []const u8, width_cols: usize) ![]u8 {
    const spaces = "                    ";
    const pad = if (width_cols > label.len) @min(spaces.len, width_cols - label.len) else 1;
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ label, spaces[0..pad] });
}

fn buildSessionLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const lbl = sFg(p, p.mute);
    const val = sBase(p);
    var lines: std.ArrayList(PanelLine) = .empty;
    errdefer {
        for (lines.items) |ln| {
            allocator.free(ln.a);
            if (ln.b.len > 0) allocator.free(ln.b);
        }
        lines.deinit(allocator);
    }
    const max_val: usize = if (cols > 9) cols - 9 else 0;

    const add = struct {
        fn call(
            a: std.mem.Allocator,
            list: *std.ArrayList(PanelLine),
            label: []const u8,
            value_alloc: []const u8,
            l_style: grid.Style,
            v_style: grid.Style,
            budget: usize,
            ell: []const u8,
        ) !void {
            const value_text = width.ellipsize(a, value_alloc, budget, ell) catch try a.dupe(u8, "");
            try list.append(a, .{ .a = try labelAlloc(a, label, 9), .a_style = l_style, .b = value_text, .b_style = v_style });
        }
    }.call;

    const model_name = try allocator.dupe(u8, scene.model_name);
    try add(allocator, &lines, "Model", model_name, lbl, val, max_val, glyphs.ellipsis());

    var arch_buf: []u8 = undefined;
    if (scene.layers != null or scene.hidden != null) {
        var extra: std.ArrayList(u8) = .empty;
        defer extra.deinit(allocator);
        if (scene.layers) |l| try extra.appendSlice(allocator, try std.fmt.allocPrint(allocator, "{d} layers", .{l}));
        if (scene.hidden) |h| {
            if (extra.items.len > 0) try extra.appendSlice(allocator, "  ");
            try extra.appendSlice(allocator, try std.fmt.allocPrint(allocator, "hidden {d}", .{h}));
        }
        arch_buf = try std.fmt.allocPrint(allocator, "{s}  {s}", .{ scene.arch, extra.items });
    } else {
        arch_buf = try allocator.dupe(u8, scene.arch);
    }
    try add(allocator, &lines, "Arch", arch_buf, lbl, val, max_val, glyphs.ellipsis());

    const backend_buf = if (scene.device.len > 0)
        try std.fmt.allocPrint(allocator, "{s}  {s}", .{ scene.backend, scene.device })
    else
        try allocator.dupe(u8, scene.backend);
    try add(allocator, &lines, "Backend", backend_buf, lbl, val, max_val, glyphs.ellipsis());

    const meter_w: usize = @min(@as(usize, 10), if (max_val > 22) max_val - 20 else 4);
    const used = scene.stats.context_used;
    const maxc = scene.stats.context_max;
    const ctx_meter = try meter(allocator, @floatFromInt(used), @floatFromInt(maxc), meter_w, glyphs);
    const pct: f64 = if (maxc > 0)
        @as(f64, @floatFromInt(used)) * 100.0 / @as(f64, @floatFromInt(maxc))
    else
        0;
    const ctx_text = try std.fmt.allocPrint(allocator, "  {d}/{d}  {d:.1}%", .{ used, maxc, pct });
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, "Context", 9),
        .a_style = lbl,
        .b = try std.mem.concat(allocator, u8, &.{ ctx_meter, ctx_text }),
        .b_style = val,
    });

    const topk_text = if (scene.sampling.top_k == 0)
        try allocator.dupe(u8, "off")
    else
        try std.fmt.allocPrint(allocator, "{d}", .{scene.sampling.top_k});
    const topp_off = scene.sampling.top_p <= 0 or scene.sampling.top_p >= 1;
    const topp_text = if (topp_off)
        try allocator.dupe(u8, "off")
    else
        try std.fmt.allocPrint(allocator, "{d:.2}", .{scene.sampling.top_p});
    const samp = try std.fmt.allocPrint(allocator, "temp {d:.2}  top-k {s}  top-p {s}", .{
        scene.sampling.temperature,
        topk_text,
        topp_text,
    });
    try add(allocator, &lines, "Sampling", samp, lbl, val, max_val, glyphs.ellipsis());

    const seed_buf = try std.fmt.allocPrint(allocator, "seed {d}  max {d}", .{ scene.sampling.seed, scene.stats.max_tokens });
    try add(allocator, &lines, "Limits", seed_buf, lbl, val, max_val, glyphs.ellipsis());

    const adapter_buf = if (scene.adapter) |ad| try allocator.dupe(u8, ad) else try allocator.dupe(u8, "none");
    try add(allocator, &lines, "Adapter", adapter_buf, lbl, val, max_val, glyphs.ellipsis());

    const el = try fmtDuration(allocator, scene.stats.elapsed_s);
    const sess_buf = try std.fmt.allocPrint(allocator, "{d} {s}  {s}  {s} out", .{
        scene.stats.turns,
        if (scene.stats.turns == 1) "turn" else "turns",
        el,
        try fmtTokens(allocator, scene.stats.total_generated),
    });
    try add(allocator, &lines, "Session", sess_buf, lbl, val, max_val, glyphs.ellipsis());

    const tok_buf = try std.fmt.allocPrint(allocator, "{s} in  {s} out", .{
        try fmtTokens(allocator, scene.stats.total_prompt),
        try fmtTokens(allocator, scene.stats.total_generated),
    });
    try add(allocator, &lines, "Tokens", tok_buf, lbl, val, max_val, glyphs.ellipsis());

    return lines.toOwnedSlice(allocator);
}

fn buildPerfLines(
    allocator: std.mem.Allocator,
    scene: Scene,
    cols: usize,
    p: *const Palette,
    glyphs: Glyphs,
) ![]PanelLine {
    const lbl = sFg(p, p.mute);
    const val = sBase(p);
    var lines: std.ArrayList(PanelLine) = .empty;
    errdefer {
        for (lines.items) |ln| {
            allocator.free(ln.a);
            if (ln.b.len > 0) allocator.free(ln.b);
        }
        lines.deinit(allocator);
    }
    const max_val: usize = if (cols > 10) cols - 10 else 0;

    const prefill_val = if (scene.stats.prefill_tok_s) |tps|
        try std.fmt.allocPrint(allocator, "{d:.1} tok/s  {s}  {d:.0} ms", .{ tps, glyphs.dot(), scene.stats.last_prefill_ms orelse 0.0 })
    else
        try allocator.dupe(u8, "--");
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, "Prefill", 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, prefill_val, max_val, glyphs.ellipsis()),
        .b_style = val,
    });

    const decode_val = if (scene.stats.decode_tok_s) |tps|
        try std.fmt.allocPrint(allocator, "{d:.1} tok/s  {s}  {d:.1} ms/tok", .{ tps, glyphs.dot(), scene.stats.last_decode_ms orelse 0.0 })
    else
        try allocator.dupe(u8, "--");
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, "Decode", 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, decode_val, max_val, glyphs.ellipsis()),
        .b_style = sFg(p, p.accent),
    });

    // 趋势：至少两个样本才画图，避免把缺失画成零。
    var spark_text: []const u8 = "--";
    var spark_style = lbl;
    const spark_w: usize = @min(@as(usize, 10), if (max_val > 14) max_val - 12 else 0);
    if (spark_w >= 4) {
        const sp = try sparkline(allocator, scene.stats.spark, spark_w, glyphs);
        var valid: usize = 0;
        var lo: f64 = std.math.inf(f64);
        var hi: f64 = -std.math.inf(f64);
        for (scene.stats.spark) |v| {
            if (v) |x| {
                if (!std.math.isFinite(x)) continue;
                valid += 1;
                lo = @min(lo, x);
                hi = @max(hi, x);
            }
        }
        if (valid >= 1) {
            const range = if (hi - lo < 0.05)
                try std.fmt.allocPrint(allocator, "{d:.1}", .{lo})
            else
                try std.fmt.allocPrint(allocator, "{d:.0}-{d:.0}", .{ lo, hi });
            spark_text = try std.fmt.allocPrint(allocator, "{s}  {s} tok/s", .{ sp, range });
            spark_style = sFg(p, p.accent);
        } else {
            spark_text = "--";
        }
    }
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, "Trend", 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, spark_text, max_val, glyphs.ellipsis()),
        .b_style = spark_style,
    });

    const turn_val: []const u8 = if (scene.state == .generating)
        try std.fmt.allocPrint(allocator, "{d} tokens  {s}  {s}", .{
            scene.stats.turn_tokens,
            glyphs.dot(),
            if (scene.stats.current_tok_s) |tps| try std.fmt.allocPrint(allocator, "{d:.1} tok/s", .{tps}) else "--",
        })
    else
        try std.fmt.allocPrint(allocator, "{d} tokens", .{scene.stats.turn_tokens});
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, "Turn", 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, turn_val, max_val, glyphs.ellipsis()),
        .b_style = val,
    });

    const spec_val: []const u8 = if (scene.stats.spec_rounds > 0)
        try std.fmt.allocPrint(allocator, "rounds {d}  accept {d}/{d}", .{ scene.stats.spec_rounds, scene.stats.spec_accepted, scene.stats.spec_proposed })
    else
        try allocator.dupe(u8, "off");
    try lines.append(allocator, .{
        .a = try labelAlloc(allocator, "Spec", 10),
        .a_style = lbl,
        .b = try width.ellipsize(allocator, spec_val, max_val, glyphs.ellipsis()),
        .b_style = sFg(p, p.mute),
    });

    return lines.toOwnedSlice(allocator);
}

fn drawHelp(
    allocator: std.mem.Allocator,
    g: *grid.Grid,
    p: *const Palette,
    glyphs: Glyphs,
) void {
    const entries = [_]struct { k: []const u8, d: []const u8 }{
        .{ .k = "Keys", .d = "" },
        .{ .k = "  Enter", .d = "Send the message" },
        .{ .k = "  Ctrl+C", .d = "Stop generation, or quit when idle" },
        .{ .k = "  Up / Down", .d = "Browse sent-message history" },
        .{ .k = "  PgUp / PgDn", .d = "Scroll the conversation" },
        .{ .k = "  Ctrl+T", .d = "Toggle dark / light theme" },
        .{ .k = "  Ctrl+L", .d = "Clear conversation and transcript" },
        .{ .k = "  F1", .d = "Show or close this help" },
        .{ .k = "Commands", .d = "" },
        .{ .k = "  /clear", .d = "Start a new conversation" },
        .{ .k = "  /system TEXT", .d = "Set the system message" },
        .{ .k = "  /temp F", .d = "Sampling temperature (0 = greedy)" },
        .{ .k = "  /topk N", .d = "Top-k cutoff (0 = off)" },
        .{ .k = "  /topp F", .d = "Nucleus cutoff (0..1; off outside)" },
        .{ .k = "  /seed N", .d = "PRNG seed" },
        .{ .k = "  /n N", .d = "Max new tokens per reply" },
        .{ .k = "  /help", .d = "Show this help" },
        .{ .k = "  /quit", .d = "Leave the TUI" },
    };
    var box_w: usize = @min(@as(usize, 66), g.w - 4);
    if (box_w < 24) box_w = g.w - 2;
    var box_h: usize = @min(entries.len + 4, g.h - 2);
    if (box_h < 6) box_h = g.h - 1;
    const bx = if (g.w > box_w) (g.w - box_w) / 2 else 0;
    const by = if (g.h > box_h) (g.h - box_h) / 2 else 0;
    drawPanel(g, bx, by, box_w, box_h, "HELP", p, glyphs, p.accent);
    const iw = if (box_w > 4) box_w - 4 else 0;
    const ih = if (box_h > 2) box_h - 2 else 0;
    const label_style = sBold(p, p.accent);
    const text_style = sBase(p);
    var row: usize = 0;
    for (entries) |e| {
        if (row >= ih) break;
        if (e.d.len == 0) {
            _ = g.putText(bx + 2, by + 1 + row, iw, e.k, sBold(p, p.warn));
        } else {
            const label_w = @max(@as(usize, 16), width.utf8Width(e.k) + 1);
            const cols = g.putText(bx + 2, by + 1 + row, iw, e.k, label_style);
            const pad = if (label_w > cols) label_w - cols else 1;
            const dx = bx + 2 + cols + pad;
            if (dx < bx + 2 + iw) _ = g.putText(dx, by + 1 + row, (bx + 2 + iw) - dx, e.d, text_style);
        }
        row += 1;
    }
    const foot = fmtFloat(allocator, "Any key closes  {s}  {s} closes help", .{ glyphs.dot(), "Esc / F1" }) catch return;
    if (row < ih) _ = g.putText(bx + 2, by + 1 + row, iw, foot, sFg(p, p.mute));
}

test "折行保留中文宽度并在空格处断开" {
    const a = std.testing.allocator;
    const lines = try wrapLines(a, "hello world 你好世界", 10);
    defer {
        for (lines) |l| a.free(l);
        a.free(lines);
    }
    try std.testing.expectEqualStrings("hello", lines[0]);
    try std.testing.expectEqualStrings("world", lines[1]);
    try std.testing.expectEqualStrings("你好世界", lines[2]);
}

test "单字比列宽更宽时折行仍前进" {
    const a = std.testing.allocator;
    const lines = try wrapLines(a, "你好", 1);
    defer {
        for (lines) |l| a.free(l);
        a.free(lines);
    }
    try std.testing.expectEqual(@as(usize, 2), lines.len);
    try std.testing.expectEqualStrings("你", lines[0]);
    try std.testing.expectEqualStrings("好", lines[1]);
}

test "sparkline 与 meter 的字形和边界" {
    const a = std.testing.allocator;
    const vals = [_]?f64{ 1, 2, 3, 4 };
    const sp = try sparkline(a, &vals, 4, .{ .unicode = true });
    defer a.free(sp);
    try std.testing.expectEqual(@as(usize, 4), width.utf8Width(sp));
    const m = try meter(a, 50, 100, 10, .{ .unicode = false });
    defer a.free(m);
    try std.testing.expectEqualStrings("#####.....", m);
}

test "宽屏场景渲染包含核心面板与状态" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    const entries = [_]Entry{
        .{ .role = .user, .content = "天空为什么是蓝色的？" },
        .{ .role = .assistant, .content = "因为瑞利散射。", .meta = "42.0 tok/s · 12 tokens" },
    };
    const spark = [_]?f64{ 20, 35, 48, 42 };
    const scene = Scene{
        .model_name = "Qwen3.5-0.8B-Q8_0.gguf",
        .model_path = "/mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf",
        .arch = "Qwen3.5",
        .backend = "CUDA",
        .device = "RTX 4090 D",
        .layers = 24,
        .hidden = 1024,
        .state = .idle,
        .sampling = .{ .temperature = 0.7, .top_k = 40, .top_p = 0.9, .seed = 7 },
        .stats = .{
            .prefill_tok_s = 180.0,
            .decode_tok_s = 42.0,
            .last_prefill_ms = 12.0,
            .last_decode_ms = 28.5,
            .turn_tokens = 12,
            .total_prompt = 18,
            .total_generated = 12,
            .turns = 1,
            .context_used = 30,
            .context_max = 4096,
            .elapsed_s = 4.2,
            .spark = &spark,
            .max_tokens = 512,
        },
        .entries = &entries,
        .input = "next",
        .cursor = 4,
        .theme = .dark,
        .glyphs = .{ .unicode = true },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "HOUTOU") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "CHAT") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "SESSION") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "PERFORMANCE") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Qwen3.5-0.8B-Q8_0.gguf") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "RTX 4090 D") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "天空为什么是蓝色的？") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "因为瑞利散射。") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "█") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "▁") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "next") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Enter send") != null);
}

test "窄屏场景折叠侧栏并保留输入与提示" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 70, 24);
    defer g.deinit();
    const entries = [_]Entry{.{ .role = .user, .content = "hi" }};
    const scene = Scene{
        .model_name = "m.gguf",
        .arch = "Qwen3.5",
        .backend = "CPU",
        .state = .idle,
        .stats = .{ .context_used = 3, .context_max = 4096 },
        .entries = &entries,
        .input = "abc",
        .cursor = 3,
        .theme = .light,
        .glyphs = .{ .unicode = false },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "SESSION") == null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "+- CHAT") != null or std.mem.indexOf(u8, plain, "+- CHAT") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "MESSAGE") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "abc") != null);
}

test "帮助浮层覆盖主界面并列出快捷键" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 100, 30);
    defer g.deinit();
    const scene = Scene{
        .model_name = "m.gguf",
        .state = .idle,
        .show_help = true,
        .glyphs = .{ .unicode = true },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "HELP") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "/clear") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Ctrl+T") != null);
}

test "连续渲染不会污染只读字符串字面量" {
    // 曾把空状态欢迎语直接指向字面量，渲染结束的 allocator.free 会按调试分配器
    // 语义把字面量填成 0xAA，导致下一帧整行变成 U+FFFD。此用例钉住该回归。
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    const first = Scene{ .model_name = "m.gguf", .state = .idle, .show_help = false };
    try render(aa, &g, first);
    const second = Scene{ .model_name = "m.gguf", .state = .idle, .show_help = true };
    try render(aa, &g, second);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Start a conversation") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "ï¿½") == null);
}

test "加载画面显示旋转指示符和模型路径" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 100, 28);
    defer g.deinit();
    const scene = Scene{
        .model_name = "Qwen3.8-27B-UD-IQ3_XXS.gguf",
        .model_path = "/mnt/models/Qwen3.8-27B-UD-IQ3_XXS.gguf",
        .state = .loading,
        .tick = 3,
        .stats = .{ .live_elapsed_s = 1.7 },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "LOADING") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Loading model") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "Qwen3.8-27B-UD-IQ3_XXS.gguf") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "elapsed 1.7s") != null);
}

test "对话滚动在流式增长时保持顶行并夹紧边界" {
    var st = ScrollState{ .scroll = 10, .total = 50 };
    var scene = Scene{ .scroll = 10, .scroll_state = &st };
    try std.testing.expectEqual(@as(usize, 10), resolveChatScroll(scene, 50, 20));
    scene.scroll = st.scroll;
    // 总行数从 50 增到 55，顶部行号保持 50-20-10 == 20，需要把偏移同步加 5。
    try std.testing.expectEqual(@as(usize, 15), resolveChatScroll(scene, 55, 20));
    try std.testing.expectEqual(@as(usize, 55), st.total);
    // 超过最大偏移时夹到底部，回到 scroll==0 后跟随最新输出。
    st.scroll = 100;
    try std.testing.expectEqual(@as(usize, 35), resolveChatScroll(scene, 55, 20));
    st.scroll = 0;
    try std.testing.expectEqual(@as(usize, 0), resolveChatScroll(scene, 80, 20));
    try std.testing.expectEqual(@as(usize, 0), resolveChatScroll(scene, 5, 20));
}

test "代码围栏按语言着色并保持缩进" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const p = palette(.dark);
    const base = sBase(p);
    const spans = try highlightCodeLine(aa, "def calc(x):  # note\n", .python, base, p);
    defer aa.free(spans);
    try std.testing.expect(spans.len >= 4);
    var has_kw = false;
    var has_fn = false;
    var has_num = false;
    var has_com = false;
    for (spans) |sp| {
        if (sp.style.fg != null and sp.style.fg.?.r == p.violet.r and sp.style.fg.?.g == p.violet.g) has_kw = true;
        if (sp.style.fg != null and sp.style.fg.?.r == p.cyan.r and sp.style.fg.?.g == p.cyan.g) has_fn = true;
        if (sp.style.fg != null and sp.style.fg.?.r == p.warn.r and sp.style.fg.?.g == p.warn.g) has_num = true;
        if (sp.style.fg != null and sp.style.fg.?.r == p.mute.r and sp.style.fg.?.g == p.mute.g) has_com = true;
    }
    try std.testing.expect(has_kw and has_fn and has_com);
    // 数字检查另起一行，避免注释吞掉它。
    const spans2 = try highlightCodeLine(aa, "value = 12345", .python, base, p);
    for (spans2) |sp| {
        if (sp.style.fg != null and sp.style.fg.?.r == p.warn.r and sp.style.fg.?.g == p.warn.g) has_num = true;
    }
    try std.testing.expect(has_num);

    var lines: std.ArrayList(VisualLine) = .empty;
    defer {
        for (lines.items) |ln| freeVisualLine(aa, ln);
        lines.deinit(aa);
    }
    try appendContentLines(aa, &lines, "```python\ndef f():\n    return 1\n```", 20, base, p);
    var found_indent = false;
    var found_code_span = false;
    for (lines.items) |ln| {
        if (std.mem.startsWith(u8, ln.text, "    return")) found_indent = true;
        if (ln.spans.len > 0) found_code_span = true;
    }
    try std.testing.expect(found_indent and found_code_span);
}

test "上下文百分比显示一位小数且输入框设置硬件光标位置" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = try grid.Grid.init(a, 120, 34);
    defer g.deinit();
    const scene = Scene{
        .model_name = "m.gguf",
        .state = .idle,
        .stats = .{ .context_used = 30, .context_max = 4096 },
        .input = "你好",
        .cursor = 6,
        .glyphs = .{ .unicode = true },
    };
    try render(aa, &g, scene);
    const plain = try g.plainAlloc(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "0.7%") != null);
    // 输入框在底部第三行，光标跟在 "› 你好" 之后。
    try std.testing.expect(g.cursor_y != null);
    try std.testing.expect(g.cursor_x != null);
    try std.testing.expectEqual(@as(usize, 31), g.cursor_y.?);
    try std.testing.expectEqual(@as(usize, 9), g.cursor_x.?);
}
