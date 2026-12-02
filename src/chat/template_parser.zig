const std = @import("std");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const white = " \t\r\n";
pub fn eq(a: Bytes, b: Bytes) bool {
    return std.mem.eql(u8, a, b);
}
fn trim(s: Bytes) Bytes {
    return std.mem.trim(u8, s, white);
}
pub const Diagnostic = struct { offset: usize = 0, message: Bytes = "模板语法错误" };
pub const Arg = struct { name: Bytes = "", expr: *Expr };
pub const Expr = struct {
    kind: enum { name, string, number, list, object, attr, index, reverse, call, filter, unary, binary, conditional },
    text: Bytes = "",
    a: ?*Expr = null,
    b: ?*Expr = null,
    c: ?*Expr = null,
    args: []const Arg = &.{},
};
// 块的 end 指向闭合标签，条件分支的 next 指向下一分支或闭合标签。
pub const Node = struct {
    kind: enum { text, print, assign, capture, cond, elif, fallback, loop, macro, generation, end },
    offset: usize,
    text: Bytes = "",
    second: Bytes = "",
    expr: ?*Expr = null,
    next: usize = 0,
    end: usize = 0,
};
fn identFirst(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == '_';
}
fn identifier(s: Bytes) bool {
    if (s.len == 0 or !identFirst(s[0])) return false;
    for (s[1..]) |c| if (!identFirst(c) and !std.ascii.isDigit(c)) return false;
    return true;
}
const Expressions = struct {
    alloc: Allocator,
    src: Bytes,
    pos: usize = 0,
    tok: Bytes = "",
    fn advance(p: *@This()) void {
        while (p.pos < p.src.len and std.ascii.isWhitespace(p.src[p.pos])) p.pos += 1;
        const i = p.pos;
        if (i == p.src.len) {
            p.tok = "";
            return;
        }
        const ch = p.src[i];
        p.pos += 1;
        if (identFirst(ch)) {
            while (p.pos < p.src.len and (identFirst(p.src[p.pos]) or std.ascii.isDigit(p.src[p.pos]))) p.pos += 1;
        } else if (std.ascii.isDigit(ch)) {
            while (p.pos < p.src.len and (std.ascii.isDigit(p.src[p.pos]) or p.src[p.pos] == '.')) p.pos += 1;
        } else if (ch == '\'' or ch == '"') {
            while (p.pos < p.src.len) {
                const byte = p.src[p.pos];
                p.pos += 1;
                if (byte == ch) break;
                if (byte == '\\' and p.pos < p.src.len) p.pos += 1;
            }
        } else if (std.mem.indexOfScalar(u8, "=!<>", ch) != null and p.pos < p.src.len and p.src[p.pos] == '=') p.pos += 1;
        p.tok = p.src[i..p.pos];
    }
    fn eat(p: *@This(), s: Bytes) bool {
        if (!eq(p.tok, s)) return false;
        p.advance();
        return true;
    }
    fn need(p: *@This(), s: Bytes) !void {
        if (!p.eat(s)) return error.InvalidTemplate;
    }
    fn node(p: *@This(), e: Expr) !*Expr {
        const n = try p.alloc.create(Expr);
        n.* = e;
        return n;
    }
    fn name(p: *@This()) !Bytes {
        const s = p.tok;
        if (!identifier(s)) return error.InvalidTemplate;
        p.advance();
        return s;
    }
    fn arguments(p: *@This(), close: Bytes, keywords: bool, dict: bool) anyerror![]Arg {
        var args: std.ArrayList(Arg) = .empty;
        while (!p.eat(close)) {
            var key: Bytes = "";
            if (dict) {
                const k = try p.primary();
                if (k.kind != .string) return error.InvalidTemplate;
                key = k.text;
                try p.need(":");
            }
            if (keywords and identifier(p.tok)) {
                var look = p.*;
                const candidate = try look.name();
                if (look.eat("=")) {
                    key = candidate;
                    p.* = look;
                }
            }
            try args.append(p.alloc, .{ .name = key, .expr = try p.expression(0) });
            if (!p.eat(",")) {
                try p.need(close);
                break;
            }
        }
        return args.items;
    }
    fn primary(p: *@This()) anyerror!*Expr {
        const s = p.tok;
        if (s.len == 0) return error.InvalidTemplate;
        if (p.eat("[")) return p.node(.{ .kind = .list, .args = try p.arguments("]", false, false) });
        if (p.eat("{")) return p.node(.{ .kind = .object, .args = try p.arguments("}", false, true) });
        if (p.eat("(")) {
            const x = try p.expression(0);
            if (p.eat(")")) return x;
            try p.need(",");
            var args: std.ArrayList(Arg) = .empty;
            try args.append(p.alloc, .{ .expr = x });
            try args.appendSlice(p.alloc, try p.arguments(")", false, false));
            return p.node(.{ .kind = .list, .args = args.items });
        }
        if (p.eat("not")) return p.node(.{ .kind = .unary, .text = "not", .a = try p.expression(4) });
        if (p.eat("-")) return p.node(.{ .kind = .unary, .text = "-", .a = try p.expression(7) });
        p.advance();
        if (s[0] == '\'' or s[0] == '"') {
            var chars: std.ArrayList(u8) = .empty;
            var i: usize = 1;
            while (i < s.len) : (i += 1) {
                var c = s[i];
                if (c == s[0]) return p.node(.{ .kind = .string, .text = chars.items });
                if (c == '\\') {
                    i += 1;
                    if (i >= s.len) return error.InvalidTemplate;
                    c = switch (s[i]) {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        '\\', '\'', '"' => s[i],
                        else => return error.UnsupportedEscape,
                    };
                }
                try chars.append(p.alloc, c);
            }
            return error.InvalidTemplate;
        }
        if (identifier(s)) return p.node(.{ .kind = .name, .text = s });
        if (std.ascii.isDigit(s[0])) return p.node(.{ .kind = .number, .text = s });
        return error.InvalidTemplate;
    }
    fn expression(p: *@This(), min: u8) anyerror!*Expr {
        var x = try p.primary();
        while (true) {
            if (p.eat(".")) {
                x = try p.node(.{ .kind = .attr, .a = x, .text = try p.name() });
                continue;
            }
            if (p.eat("[")) {
                if (p.eat(":")) {
                    try p.need(":");
                    try p.need("-");
                    try p.need("1");
                    try p.need("]");
                    x = try p.node(.{ .kind = .reverse, .a = x });
                } else {
                    const index = try p.expression(0);
                    try p.need("]");
                    x = try p.node(.{ .kind = .index, .a = x, .b = index });
                }
                continue;
            }
            if (p.eat("(")) {
                x = try p.node(.{ .kind = .call, .a = x, .args = try p.arguments(")", true, false) });
                continue;
            }
            if (p.eat("|")) {
                const filter = try p.name();
                x = try p.node(.{ .kind = .filter, .a = x, .text = filter, .args = if (p.eat("(")) try p.arguments(")", true, false) else &.{} });
                continue;
            }
            var op = p.tok;
            const prec: u8 = if (eq(op, "if")) 1 else if (eq(op, "or")) 2 else if (eq(op, "and")) 3 else if (eq(op, "is") or eq(op, "in") or eq(op, "not") or eq(op, "==") or eq(op, "!=") or eq(op, "<") or eq(op, ">") or eq(op, "<=") or eq(op, ">=")) 4 else if (eq(op, "+") or eq(op, "-") or eq(op, "~")) 5 else break;
            if (prec < min) break;
            p.advance();
            if (eq(op, "if")) {
                const cond = try p.expression(2);
                try p.need("else");
                x = try p.node(.{ .kind = .conditional, .a = cond, .b = x, .c = try p.expression(1) });
                continue;
            }
            if (eq(op, "not")) {
                try p.need("in");
                op = "not in";
            }
            if (eq(op, "is")) {
                if (p.eat("not")) op = "is not";
                const test_name = try p.name();
                x = try p.node(.{ .kind = .binary, .text = op, .a = x, .b = try p.node(.{ .kind = .name, .text = test_name }) });
                continue;
            }
            x = try p.node(.{ .kind = .binary, .text = op, .a = x, .b = try p.expression(prec + 1) });
        }
        return x;
    }
};
fn parseExpr(a: Allocator, s: Bytes) !*Expr {
    var p: Expressions = .{ .alloc = a, .src = s };
    p.advance();
    const expr = try p.expression(0);
    if (p.tok.len != 0) return error.InvalidTemplate;
    return expr;
}
const Frame = struct { start: usize, branch: usize, close: Bytes };
fn nextTag(source: Bytes, from: usize) usize {
    var i = from;
    while (std.mem.indexOfScalarPos(u8, source, i, '{')) |n| {
        if (n + 1 < source.len and std.mem.indexOfScalar(u8, "{%#", source[n + 1]) != null) return n;
        i = n + 1;
    }
    return source.len;
}
fn closeTag(src: Bytes, from: usize, tag: u8) !usize {
    var i = from;
    var quote: u8 = 0;
    var depth: usize = 0;
    while (i + 1 < src.len) : (i += 1) {
        const c = src[i];
        if (tag != '#') {
            if (quote != 0) {
                if (c == '\\') i += 1 else if (c == quote) quote = 0;
                continue;
            }
            if (c == '\'' or c == '"') {
                quote = c;
                continue;
            }
            if (c == '{' or c == '[' or c == '(') {
                depth += 1;
                continue;
            }
        }
        if (depth == 0 and c == tag and src[i + 1] == '}') return i;
        if (tag != '#' and (c == '}' or c == ']' or c == ')')) {
            if (depth == 0) return error.InvalidTemplate;
            depth -= 1;
        }
    }
    return error.InvalidTemplate;
}
pub fn compile(a: Allocator, source: Bytes, diag: *Diagnostic) ![]Node {
    var nodes: std.ArrayList(Node) = .empty;
    var stack: std.ArrayList(Frame) = .empty;
    var pos: usize = 0;
    while (pos < source.len) {
        const start = nextTag(source, pos);
        var literal = source[pos..start];
        const eof = start == source.len;
        if (!eof and start + 2 < source.len and source[start + 2] == '-') literal = std.mem.trimEnd(u8, literal, white) else if (!eof and source[start + 1] != '{') {
            const line = if (std.mem.lastIndexOfScalar(u8, literal, '\n')) |i| i + 1 else 0;
            if (std.mem.trim(u8, literal[line..], " \t").len == 0 and (line > 0 or pos == 0 or source[pos - 1] == '\n')) literal = literal[0..line];
        } else if (eof and std.mem.endsWith(u8, literal, "\n")) literal = literal[0 .. literal.len - 1];
        if (literal.len > 0) try nodes.append(a, .{ .kind = .text, .text = literal, .offset = pos });
        if (eof) break;
        diag.offset = start;
        const tag = source[start + 1];
        const open = start + 2 + @as(usize, @intFromBool(source[start + 2 ..].len > 0 and source[start + 2] == '-'));
        const end = try closeTag(source, open, if (tag == '{') '}' else tag);
        const strip = end > open and source[end - 1] == '-';
        const body = trim(source[open .. end - @intFromBool(strip)]);
        pos = end + 2;
        if (strip) {
            while (pos < source.len and std.ascii.isWhitespace(source[pos])) pos += 1;
        } else if (tag != '{' and pos < source.len and source[pos] == '\n') pos += 1;
        if (tag == '#') continue;
        var n: Node = .{ .offset = start, .kind = .print };
        const idx = nodes.items.len;
        if (tag == '{') n.expr = try parseExpr(a, body) else {
            const split = std.mem.indexOfAny(u8, body, white) orelse body.len;
            const cmd = body[0..split];
            const arg = trim(body[split..]);
            var close: Bytes = "";
            if (eq(cmd, "if")) {
                n.kind = .cond;
                n.expr = try parseExpr(a, arg);
                close = "endif";
            } else if (eq(cmd, "else") or eq(cmd, "elif")) {
                if (stack.items.len == 0) return error.InvalidTemplate;
                const f = &stack.items[stack.items.len - 1];
                if (!eq(f.close, "endif") or nodes.items[f.branch].kind == .fallback) return error.InvalidTemplate;
                nodes.items[f.branch].next = idx;
                f.branch = idx;
                if (eq(cmd, "elif")) {
                    n.kind = .elif;
                    n.expr = try parseExpr(a, arg);
                } else {
                    if (arg.len != 0) return error.InvalidTemplate;
                    n.kind = .fallback;
                }
            } else if (eq(cmd, "for")) {
                const i = std.mem.indexOf(u8, arg, " in ") orelse return error.InvalidTemplate;
                n.kind = .loop;
                var vars = std.mem.splitScalar(u8, arg[0..i], ',');
                n.text = trim(vars.next().?);
                if (vars.next()) |v| n.second = trim(v);
                if (!identifier(n.text) or (n.second.len > 0 and !identifier(n.second)) or vars.next() != null) return error.InvalidTemplate;
                n.expr = try parseExpr(a, arg[i + 4 ..]);
                close = "endfor";
            } else if (eq(cmd, "macro")) {
                n.kind = .macro;
                n.expr = try parseExpr(a, arg);
                if (n.expr.?.kind != .call or n.expr.?.a.?.kind != .name) return error.InvalidTemplate;
                for (n.expr.?.args) |param| {
                    if (param.name.len == 0 and param.expr.kind != .name) return error.InvalidTemplate;
                }
                close = "endmacro";
            } else if (eq(cmd, "generation")) {
                if (arg.len != 0) return error.InvalidTemplate;
                n.kind = .generation;
                close = "endgeneration";
            } else if (eq(cmd, "set")) {
                if (std.mem.indexOfScalar(u8, arg, '=')) |i| {
                    n.kind = .assign;
                    n.text = trim(arg[0..i]);
                    n.expr = try parseExpr(a, arg[i + 1 ..]);
                } else {
                    n.kind = .capture;
                    n.text = arg;
                    close = "endset";
                }
                var names = std.mem.splitScalar(u8, n.text, '.');
                if (!identifier(names.next().?)) return error.InvalidTemplate;
                if (names.next()) |v| {
                    if (!identifier(v) or names.next() != null) return error.InvalidTemplate;
                }
            } else {
                const f = stack.pop() orelse return error.InvalidTemplate;
                if (!eq(cmd, f.close) or arg.len != 0) return error.InvalidTemplate;
                n.kind = .end;
                nodes.items[f.branch].next = idx;
                nodes.items[f.start].end = idx;
            }
            if (close.len > 0) try stack.append(a, .{ .start = idx, .branch = idx, .close = close });
        }
        try nodes.append(a, n);
    }
    if (stack.items.len != 0) {
        diag.offset = nodes.items[stack.items[stack.items.len - 1].start].offset;
        return error.UnclosedBlock;
    }
    return nodes.items;
}
