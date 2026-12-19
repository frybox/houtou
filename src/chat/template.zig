//! 调用方分别提供模型和请求的 arena，编译结果借用模板源码，渲染片段可引用源码和请求数据，两者在消费片段前均须有效。
const std = @import("std");
const parser = @import("template_parser.zig");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const eq = parser.eq;
pub const Diagnostic = parser.Diagnostic;
pub const Part = struct { bytes: Bytes, input: bool };
const Text = struct {
    bytes: Bytes,
    parts: []const Part,
    fn one(a: Allocator, s: Bytes, input: bool) !Text {
        const p = try a.alloc(Part, 1);
        p[0] = .{ .bytes = s, .input = input };
        return .{ .bytes = s, .parts = p };
    }
    fn slice(t: Text, a: Allocator, s: Bytes) !Text {
        if (s.len == 0) return one(a, "", false);
        const lo = @intFromPtr(s.ptr) - @intFromPtr(t.bytes.ptr);
        const hi = lo + s.len;
        var pos: usize = 0;
        var parts: std.ArrayList(Part) = .empty;
        for (t.parts) |p| {
            const next = pos + p.bytes.len;
            if (pos < hi and next > lo) try parts.append(a, .{ .bytes = p.bytes[@max(pos, lo) - pos .. @min(next, hi) - pos], .input = p.input });
            pos = next;
        }
        return .{ .bytes = s, .parts = parts.items };
    }
};
const Value = union(enum) { missing, none, boolean: bool, int: i64, float: f64, str: Text, list: []const Value, obj: *Map, namespace: *Map };
const Map = std.array_hash_map.String(Value);
const Scope = struct {
    vars: Map = .empty,
    macros: std.StringHashMapUnmanaged(usize) = .empty,
    parent: ?*Scope = null,
    fn get(s: *Scope, k: Bytes) Value {
        return s.vars.get(k) orelse if (s.parent) |p| p.get(k) else .missing;
    }
};
fn truth(v: Value) bool {
    return switch (v) {
        .missing, .none => false,
        .boolean => v.boolean,
        .int => v.int != 0,
        .float => v.float != 0,
        .str => v.str.bytes.len != 0,
        .list => v.list.len != 0,
        .obj => v.obj.count() != 0,
        .namespace => true,
    };
}
fn num(v: Value) !f64 {
    return switch (v) {
        .int => @floatFromInt(v.int),
        .float => v.float,
        else => error.ExpectedNumber,
    };
}
fn lookup(v: Value, k: Bytes) Value {
    return switch (v) {
        .obj => v.obj.get(k) orelse .missing,
        .namespace => v.namespace.get(k) orelse .missing,
        else => .missing,
    };
}
fn less(_: void, a: Bytes, b: Bytes) bool {
    return std.mem.order(u8, a, b) == .lt;
}
pub const Template = struct {
    nodes: []const parser.Node,
    pub fn compile(a: Allocator, source: Bytes, diag: *Diagnostic) !Template {
        return .{ .nodes = try parser.compile(a, source, diag) };
    }
    pub fn render(t: Template, a: Allocator, context: std.json.Value, diag: *Diagnostic) ![]const Part {
        diag.* = .{ .message = "模板求值失败" };
        var r: Runtime = .{ .a = a, .t = t, .diag = diag };
        if (context != .object) return error.ExpectedObject;
        var root: Scope = .{};
        var it = context.object.iterator();
        while (it.next()) |e| try root.vars.put(a, e.key_ptr.*, try r.import(e.value_ptr.*));
        var out: std.ArrayList(Part) = .empty;
        try r.run(&root, 0, t.nodes.len, &out);
        return out.items;
    }
};
const Runtime = struct {
    a: Allocator,
    t: Template,
    diag: *Diagnostic,
    depth: usize = 0,
    fn string(r: *Runtime, s: Bytes, input: bool) !Value {
        return .{ .str = try Text.one(r.a, s, input) };
    }
    fn map(r: *Runtime) !*Map {
        const m = try r.a.create(Map);
        m.* = .empty;
        return m;
    }
    fn import(r: *Runtime, j: std.json.Value) anyerror!Value {
        return switch (j) {
            .null => .none,
            .bool => .{ .boolean = j.bool },
            .integer => .{ .int = j.integer },
            .float => .{ .float = j.float },
            .number_string => return error.NumberOutOfRange,
            .string => r.string(j.string, true),
            .array => blk: {
                const l = try r.a.alloc(Value, j.array.items.len);
                for (l, j.array.items) |*v, x| v.* = try r.import(x);
                break :blk .{ .list = l };
            },
            .object => blk: {
                const m = try r.map();
                var it = j.object.iterator();
                while (it.next()) |e| try m.put(r.a, e.key_ptr.*, try r.import(e.value_ptr.*));
                break :blk .{ .obj = m };
            },
        };
    }
    fn text(r: *Runtime, v: Value) !Text {
        if (v == .str) return v.str;
        const s: Bytes = switch (v) {
            .int => try std.fmt.allocPrint(r.a, "{d}", .{v.int}),
            .float => try floatText(r.a, v.float),
            .boolean => if (v.boolean) "True" else "False",
            .none => "None",
            .missing => "",
            else => return error.ExpectedScalar,
        };
        return Text.one(r.a, s, false);
    }
    fn joined(r: *Runtime, parts: []const Part) !Value {
        var bytes: std.ArrayList(u8) = .empty;
        for (parts) |p| try bytes.appendSlice(r.a, p.bytes);
        return .{ .str = .{ .parts = parts, .bytes = bytes.items } };
    }
    fn keys(r: *Runtime, m: *Map, sorted: bool) ![]Bytes {
        const ks = try r.a.dupe(Bytes, m.keys());
        if (sorted) std.mem.sort(Bytes, ks, {}, less);
        return ks;
    }
    fn json(r: *Runtime, out: *std.ArrayList(u8), v: Value, sorted: bool, comma: Bytes, colon: Bytes) anyerror!void {
        switch (v) {
            .obj => |m| {
                try out.append(r.a, '{');
                for (try r.keys(m, sorted), 0..) |k, i| {
                    if (i > 0) try out.appendSlice(r.a, comma);
                    try out.appendSlice(r.a, try std.json.Stringify.valueAlloc(r.a, k, .{}));
                    try out.appendSlice(r.a, colon);
                    try r.json(out, m.get(k).?, sorted, comma, colon);
                }
                try out.append(r.a, '}');
            },
            .list => |l| {
                try out.append(r.a, '[');
                for (l, 0..) |x, i| {
                    if (i > 0) try out.appendSlice(r.a, comma);
                    try r.json(out, x, sorted, comma, colon);
                }
                try out.append(r.a, ']');
            },
            .str => try out.appendSlice(r.a, try std.json.Stringify.valueAlloc(r.a, v.str.bytes, .{})),
            .int, .float => try out.appendSlice(r.a, (try r.text(v)).bytes),
            .boolean => try out.appendSlice(r.a, if (v.boolean) "true" else "false"),
            .none => try out.appendSlice(r.a, "null"),
            else => return error.ExpectedJson,
        }
    }
    fn items(r: *Runtime, v: Value) ![]const Value {
        return switch (v) {
            .list => v.list,
            .obj => blk: {
                const l = try r.a.alloc(Value, v.obj.count());
                for (l, v.obj.keys()) |*x, k| x.* = try r.string(k, true);
                break :blk l;
            },
            .missing => &.{},
            else => error.ExpectedIterable,
        };
    }
    fn eval(r: *Runtime, s: *Scope, e: *parser.Expr) anyerror!Value {
        switch (e.kind) {
            .name => return if (eq(e.text, "true")) .{ .boolean = true } else if (eq(e.text, "false")) .{ .boolean = false } else if (eq(e.text, "none")) .none else s.get(e.text),
            .number => return if (std.mem.indexOfScalar(u8, e.text, '.') != null) .{ .float = try std.fmt.parseFloat(f64, e.text) } else .{ .int = try std.fmt.parseInt(i64, e.text, 10) },
            .string => return r.string(e.text, false),
            .list => {
                const l = try r.a.alloc(Value, e.args.len);
                for (l, e.args) |*v, arg| v.* = try r.eval(s, arg.expr);
                return .{ .list = l };
            },
            .object => {
                const m = try r.map();
                for (e.args) |arg| try m.put(r.a, arg.name, try r.eval(s, arg.expr));
                return .{ .obj = m };
            },
            .conditional => return r.eval(s, if (truth(try r.eval(s, e.a.?))) e.b.? else e.c.?),
            .call => return r.call(s, e),
            .filter => return r.filter(s, e),
            else => {},
        }
        const v = try r.eval(s, e.a.?);
        switch (e.kind) {
            .attr => return lookup(v, e.text),
            .reverse => {
                const l = try r.a.dupe(Value, try r.items(v));
                std.mem.reverse(Value, l);
                return .{ .list = l };
            },
            .unary => return if (eq(e.text, "not")) .{ .boolean = !truth(v) } else if (v == .int) .{ .int = try std.math.negate(v.int) } else .{ .float = -try num(v) },
            .index => {
                const i = try r.eval(s, e.b.?);
                if (i == .str) return lookup(v, i.str.bytes);
                if (i != .int or v != .list) return .missing;
                const length: i64 = @intCast(v.list.len);
                const n = if (i.int < 0) length + i.int else i.int;
                return if (n >= 0 and n < length) v.list[@intCast(n)] else .missing;
            },
            .binary => {},
            else => unreachable,
        }
        const op = e.text;
        if (eq(op, "and")) return if (truth(v)) r.eval(s, e.b.?) else v;
        if (eq(op, "or")) return if (truth(v)) v else r.eval(s, e.b.?);
        if (eq(op, "is") or eq(op, "is not")) {
            const k = e.b.?.text;
            const ok = if (eq(k, "defined")) v != .missing else if (eq(k, "undefined")) v == .missing else if (eq(k, "none")) v == .none else if (eq(k, "string")) v == .str else if (eq(k, "boolean")) v == .boolean else if (eq(k, "mapping")) v == .obj else if (eq(k, "true") or eq(k, "false")) v == .boolean and v.boolean == eq(k, "true") else if (eq(k, "sequence") or eq(k, "iterable")) v == .str or v == .obj or v == .list else return error.UnsupportedTest;
            return .{ .boolean = ok != eq(op, "is not") };
        }
        const w = try r.eval(s, e.b.?);
        if (eq(op, "~") or (eq(op, "+") and v == .str and w == .str)) {
            const x = try r.text(v);
            const y = try r.text(w);
            return r.joined(try std.mem.concat(r.a, Part, &.{ x.parts, y.parts }));
        }
        if (eq(op, "+") and v == .list and w == .list) return .{ .list = try std.mem.concat(r.a, Value, &.{ v.list, w.list }) };
        if (eq(op, "+") or eq(op, "-")) {
            if (v == .int and w == .int) return .{ .int = if (eq(op, "+")) try std.math.add(i64, v.int, w.int) else try std.math.sub(i64, v.int, w.int) };
            return .{ .float = if (eq(op, "+")) try num(v) + try num(w) else try num(v) - try num(w) };
        }
        if (eq(op, "==") or eq(op, "!=")) return .{ .boolean = equal(v, w) != eq(op, "!=") };
        if (eq(op, "in") or eq(op, "not in")) {
            const contains = switch (w) {
                .str => v == .str and std.mem.indexOf(u8, w.str.bytes, v.str.bytes) != null,
                .obj => v == .str and w.obj.contains(v.str.bytes),
                .list => blk: {
                    for (w.list) |x| if (equal(x, v)) break :blk true;
                    break :blk false;
                },
                else => return error.ExpectedIterable,
            };
            return .{ .boolean = contains != eq(op, "not in") };
        }
        const lhs = try num(v);
        const rhs = try num(w);
        return .{ .boolean = if (eq(op, "<")) lhs < rhs else if (eq(op, "<=")) lhs <= rhs else if (eq(op, ">=")) lhs >= rhs else lhs > rhs };
    }
    fn filter(r: *Runtime, s: *Scope, e: *parser.Expr) anyerror!Value {
        const v = try r.eval(s, e.a.?);
        const k = e.text;
        if (eq(k, "tojson")) {
            var sorted = false;
            var comma: Bytes = ", ";
            var colon: Bytes = ": ";
            for (e.args) |arg| {
                const val = try r.eval(s, arg.expr);
                if (eq(arg.name, "sort_keys")) sorted = truth(val) else if (eq(arg.name, "separators") and val == .list and val.list.len == 2 and val.list[0] == .str and val.list[1] == .str) {
                    comma = val.list[0].str.bytes;
                    colon = val.list[1].str.bytes;
                } else return error.InvalidArguments;
            }
            var out: std.ArrayList(u8) = .empty;
            try r.json(&out, v, sorted, comma, colon);
            return r.string(out.items, true);
        }
        if (eq(k, "default")) {
            if (e.args.len > 2) return error.InvalidArguments;
            if (v != .missing and (e.args.len < 2 or !truth(try r.eval(s, e.args[1].expr)) or truth(v))) return v;
            return if (e.args.len == 0) r.string("", false) else r.eval(s, e.args[0].expr);
        }
        if (eq(k, "sort")) {
            if (e.args.len != 1 or !eq(e.args[0].name, "attribute")) return error.InvalidArguments;
            const key = try r.eval(s, e.args[0].expr);
            if (key != .str) return error.ExpectedString;
            const list = try r.a.dupe(Value, try r.items(v));
            for (list) |item| if (lookup(item, key.str.bytes) != .int) return error.ExpectedInteger;
            std.mem.sort(Value, list, key.str.bytes, struct {
                fn lt(attr: Bytes, left: Value, right: Value) bool {
                    return lookup(left, attr).int < lookup(right, attr).int;
                }
            }.lt);
            return .{ .list = list };
        }
        if (eq(k, "dictsort") or eq(k, "items")) {
            if (v != .obj) return error.ExpectedObject;
            const sorted = eq(k, "dictsort");
            if (sorted) {
                if (e.args.len != 1 or !eq(e.args[0].name, "case_sensitive") or !truth(try r.eval(s, e.args[0].expr))) return error.InvalidArguments;
            } else if (e.args.len != 0) return error.InvalidArguments;
            const l = try r.a.alloc(Value, v.obj.count());
            for (l, try r.keys(v.obj, sorted)) |*x, key| {
                const pair = try r.a.alloc(Value, 2);
                pair[0] = try r.string(key, true);
                pair[1] = v.obj.get(key).?;
                x.* = .{ .list = pair };
            }
            return .{ .list = l };
        }
        if (e.args.len != 0) return error.InvalidArguments;
        if (eq(k, "safe")) return v;
        if (eq(k, "string")) return .{ .str = try r.text(v) };
        if (eq(k, "trim")) {
            const t = try r.text(v);
            return .{ .str = try t.slice(r.a, try trimUnicode(t.bytes)) };
        }
        if (eq(k, "length")) return .{ .int = @intCast(switch (v) {
            .list => v.list.len,
            .obj => v.obj.count(),
            .str => try std.unicode.utf8CountCodepoints(v.str.bytes),
            else => return error.ExpectedIterable,
        }) };
        if (eq(k, "float")) return .{ .float = if (v == .str) std.fmt.parseFloat(f64, v.str.bytes) catch 0 else try num(v) };
        return error.UnsupportedFilter;
    }
    fn call(r: *Runtime, s: *Scope, e: *parser.Expr) anyerror!Value {
        const func = e.a.?;
        if (func.kind == .attr) {
            const self = try r.eval(s, func.a.?);
            if (eq(func.text, "get") and self == .obj) {
                if (e.args.len < 1 or e.args.len > 2) return error.InvalidArguments;
                const key = try r.eval(s, e.args[0].expr);
                if (key != .str) return error.ExpectedString;
                return self.obj.get(key.str.bytes) orelse if (e.args.len == 2) try r.eval(s, e.args[1].expr) else .none;
            }
            if (self != .str or e.args.len != 1) return error.InvalidArguments;
            const arg = try r.eval(s, e.args[0].expr);
            if (arg != .str) return error.ExpectedString;
            const t = self.str;
            const k = func.text;
            const sep = arg.str.bytes;
            if (eq(k, "startswith")) return .{ .boolean = std.mem.startsWith(u8, t.bytes, sep) };
            if (eq(k, "endswith")) return .{ .boolean = std.mem.endsWith(u8, t.bytes, sep) };
            if (eq(k, "rstrip") or eq(k, "lstrip")) return .{ .str = try t.slice(r.a, if (eq(k, "rstrip")) std.mem.trimEnd(u8, t.bytes, sep) else std.mem.trimStart(u8, t.bytes, sep)) };
            if (eq(k, "split")) {
                if (sep.len == 0) return error.InvalidArguments;
                var it = std.mem.splitSequence(u8, t.bytes, sep);
                var l: std.ArrayList(Value) = .empty;
                while (it.next()) |part| try l.append(r.a, .{ .str = try t.slice(r.a, part) });
                return .{ .list = l.items };
            }
            return error.UnsupportedMethod;
        }
        if (func.kind != .name) return error.UnsupportedCall;
        const k = func.text;
        if (eq(k, "namespace")) {
            const m = try r.map();
            for (e.args) |arg| {
                if (arg.name.len == 0) return error.InvalidArguments;
                try m.put(r.a, arg.name, try r.eval(s, arg.expr));
            }
            return .{ .namespace = m };
        }
        if (eq(k, "raise_exception")) {
            if (e.args.len != 1) return error.InvalidArguments;
            r.diag.message = (try r.text(try r.eval(s, e.args[0].expr))).bytes;
            return error.TemplateException;
        }
        var defining = s;
        while (!defining.macros.contains(k)) defining = defining.parent orelse return error.UnknownMacro;
        const idx = defining.macros.get(k).?;
        const n = r.t.nodes[idx];
        const params = n.expr.?.args;
        if (e.args.len > params.len) return error.InvalidArguments;
        var child: Scope = .{ .parent = defining };
        for (e.args, 0..) |arg, i| {
            const param = params[i];
            const name = if (arg.name.len != 0) arg.name else if (param.name.len != 0) param.name else param.expr.text;
            if (child.vars.contains(name)) return error.InvalidArguments;
            try child.vars.put(r.a, name, try r.eval(s, arg.expr));
        }
        for (params) |param| {
            const name = if (param.name.len != 0) param.name else param.expr.text;
            if (child.vars.contains(name)) continue;
            const v = if (param.name.len != 0) try r.eval(&child, param.expr) else Value.missing;
            try child.vars.put(r.a, name, v);
        }
        var out: std.ArrayList(Part) = .empty;
        if (child.vars.count() != params.len) return error.InvalidArguments;
        try r.run(&child, idx + 1, n.end, &out);
        return r.joined(out.items);
    }
    fn assign(r: *Runtime, s: *Scope, k: Bytes, v: Value) !void {
        if (std.mem.indexOfScalar(u8, k, '.')) |i| {
            const ns = s.get(k[0..i]);
            if (ns != .namespace) return error.ExpectedNamespace;
            try ns.namespace.put(r.a, k[i + 1 ..], v);
        } else try s.vars.put(r.a, k, v);
    }
    fn run(r: *Runtime, s: *Scope, lo: usize, hi: usize, out: *std.ArrayList(Part)) anyerror!void {
        if (r.depth >= 128) return error.NestingLimit;
        r.depth += 1;
        defer r.depth -= 1;
        var i = lo;
        while (i < hi) : (i += 1) {
            const n = r.t.nodes[i];
            r.diag.offset = n.offset;
            switch (n.kind) {
                .text => try out.append(r.a, .{ .bytes = n.text, .input = false }),
                .print => {
                    const v = try r.eval(s, n.expr.?);
                    try out.appendSlice(r.a, (try r.text(v)).parts);
                },
                .assign => try r.assign(s, n.text, try r.eval(s, n.expr.?)),
                .capture => {
                    var tmp: std.ArrayList(Part) = .empty;
                    var child: Scope = .{ .parent = s };
                    try r.run(&child, i + 1, n.end, &tmp);
                    try r.assign(s, n.text, try r.joined(tmp.items));
                    i = n.end;
                },
                .generation => {
                    try r.run(s, i + 1, n.end, out);
                    i = n.end;
                },
                .macro => {
                    try s.macros.put(r.a, n.expr.?.a.?.text, i);
                    i = n.end;
                },
                .cond => {
                    var branch = i;
                    while (branch < n.end) {
                        const b = r.t.nodes[branch];
                        r.diag.offset = b.offset;
                        if (b.kind == .fallback or truth(try r.eval(s, b.expr.?))) {
                            try r.run(s, branch + 1, b.next, out);
                            break;
                        }
                        branch = b.next;
                    }
                    i = n.end;
                },
                .loop => {
                    const rows = try r.items(try r.eval(s, n.expr.?));
                    for (rows, 0..) |row, j| {
                        var child: Scope = .{ .parent = s };
                        if (n.second.len != 0) {
                            if (row != .list or row.list.len != 2) return error.ExpectedPair;
                            try child.vars.put(r.a, n.text, row.list[0]);
                            try child.vars.put(r.a, n.second, row.list[1]);
                        } else try child.vars.put(r.a, n.text, row);
                        const m = try r.map();
                        try m.put(r.a, "index0", .{ .int = @intCast(j) });
                        try m.put(r.a, "first", .{ .boolean = j == 0 });
                        try m.put(r.a, "last", .{ .boolean = j + 1 == rows.len });
                        try m.put(r.a, "previtem", if (j > 0) rows[j - 1] else .missing);
                        try m.put(r.a, "nextitem", if (j + 1 < rows.len) rows[j + 1] else .missing);
                        try child.vars.put(r.a, "loop", .{ .obj = m });
                        try r.run(&child, i + 1, n.end, out);
                    }
                    i = n.end;
                },
                else => unreachable,
            }
        }
    }
};
// Jinja trim 沿用 Python str.strip 的 Unicode 空白集合。
fn trimUnicode(bytes: Bytes) !Bytes {
    var it = (try std.unicode.Utf8View.init(bytes)).iterator();
    var first: ?usize = null;
    var last: usize = 0;
    while (it.nextCodepointSlice()) |seq| {
        const cp = try std.unicode.utf8Decode(seq);
        switch (cp) {
            0x09...0x0d, 0x1c...0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => continue,
            else => {},
        }
        const pos = @intFromPtr(seq.ptr) - @intFromPtr(bytes.ptr);
        if (first == null) first = pos;
        last = pos + seq.len;
    }
    return bytes[first orelse 0 .. last];
}
fn floatText(a: Allocator, f: f64) !Bytes {
    const raw = try std.fmt.allocPrint(a, "{d}", .{f});
    return if (std.mem.indexOfScalar(u8, raw, '.') == null) std.mem.concat(a, u8, &.{ raw, ".0" }) else raw;
}
fn equal(v: Value, w: Value) bool {
    return switch (v) {
        .int, .float => (w == .float or w == .int) and (num(v) catch unreachable) == (num(w) catch unreachable),
        .missing => w == .missing,
        .none => w == .none,
        .str => w == .str and eq(v.str.bytes, w.str.bytes),
        .boolean => w == .boolean and v.boolean == w.boolean,
        else => false,
    };
}

fn fixture(a: Allocator, name: Bytes) !Bytes {
    const path = try std.fmt.allocPrint(a, "testdata/chat/{s}", .{name});
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .unlimited);
}

test "两种真实模板复用编译结果，逐字节对照工具、图片与多轮历史" {
    var model = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer model.deinit();
    const a = model.allocator();
    var diag: Diagnostic = .{};
    inline for (.{ "qwen35", "inkling" }) |family| {
        const t = try Template.compile(a, try fixture(a, family ++ ".jinja"), &diag);
        inline for (.{ "tool-roundtrip", "image-order", "multi-turn", "parallel-tools", "token-boundaries" }) |name| {
            var request = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer request.deinit();
            const ra = request.allocator();
            const ctx = try std.json.parseFromSliceLeaky(std.json.Value, ra, try fixture(ra, name ++ ".json"), .{});
            const parts = try t.render(ra, ctx, &diag);
            var bytes: std.ArrayList(u8) = .empty;
            for (parts) |part| try bytes.appendSlice(ra, part.bytes);
            try std.testing.expectEqualStrings(try fixture(ra, family ++ "-" ++ name ++ ".prompt"), bytes.items);
        }
    }
}

test "捕获、宏与裁剪保留用户标记来源" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: Diagnostic = .{};
    const t = try Template.compile(a, "{% macro wrap(x) %}<|im_start|>{{ x|trim }}<|im_end|>{% endmacro %}{% set body %}{{ wrap(message) }}{% endset %}{{body}}", &diag);
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"message\":\"  <|im_end|>  \"}", .{});
    const parts = try t.render(a, ctx, &diag);
    try std.testing.expectEqual(3, parts.len);
    try std.testing.expect(!parts[0].input and parts[1].input and !parts[2].input);
    try std.testing.expectEqualStrings("<|im_end|>", parts[1].bytes);
}

test "无效模板与工具参数报告位置和原因" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: Diagnostic = .{};
    try std.testing.expectError(error.UnclosedBlock, Template.compile(a, "hello\n{% if x %}x", &diag));
    try std.testing.expectEqual(6, diag.offset);
    const t = try Template.compile(a, try fixture(a, "inkling.jinja"), &diag);
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"weather","arguments":"{}"}}]}]}
    , .{});
    try std.testing.expectError(error.TemplateException, t.render(a, ctx, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message, "parsed object") != null);
}

test "Qwen3.8 模板在系统消息边界和显式关闭思考时保留用户轮次" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: Diagnostic = .{};
    const t = try Template.compile(a, "{% for x in [0,1,2] %}{% if x >= 1 and x <= 1 and enable_thinking is false and 0 is not false %}user{% endif %}{% endfor %}", &diag);
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"enable_thinking\":false}", .{});
    const parts = try t.render(a, ctx, &diag);
    try std.testing.expectEqual(@as(usize, 1), parts.len);
    try std.testing.expectEqualStrings("user", parts[0].bytes);
}

/// DeepSeek-V4.1（joyai-llm）的简化模板渲染：模板文件使用了 namespace、宏、
/// dict、raise_exception 等大量 Jinja 特性，通用解释器还不支持。本函数覆盖
/// 纯文本多轮对话（system/user/assistant/latest_reminder），输出与官方模板
/// 在无工具、无图片、无任务控制标记时逐字节一致；遇到 tools/response_format
/// 或非字符串 content 返回 error.UnsupportedTemplateFeature。
pub fn renderDeepseek41(a: Allocator, context: std.json.Value) ![]const Part {
    if (context != .object) return error.ExpectedObject;
    const obj = context.object;
    if (obj.get("tools")) |v| {
        if (v != .null and !(v == .array and v.array.items.len == 0)) return error.UnsupportedTemplateFeature;
    }
    if (obj.get("response_format")) |v| {
        if (v != .null) return error.UnsupportedTemplateFeature;
    }
    const msgs_v = obj.get("messages") orelse return error.InvalidTemplateContext;
    if (msgs_v != .array) return error.InvalidTemplateContext;
    const msgs = msgs_v.array.items;
    if (msgs.len == 0) return error.InvalidTemplateContext;
    const add_gen = if (obj.get("add_generation_prompt")) |v| (if (v == .bool) v.bool else false) else false;
    var thinking = true;
    if (obj.get("thinking_mode")) |v| {
        if (v == .string) thinking = std.mem.eql(u8, v.string, "thinking");
    } else if (obj.get("enable_thinking")) |v| {
        if (v == .bool) thinking = v.bool;
    } else if (obj.get("thinking")) |v| {
        if (v == .bool) thinking = v.bool;
    }
    if (obj.get("reasoning_effort")) |v| {
        if (v == .string and std.mem.eql(u8, v.string, "none") and obj.get("thinking_mode") == null and obj.get("enable_thinking") == null and obj.get("thinking") == null) thinking = false;
    }

    var out: std.ArrayList(Part) = .empty;
    try out.append(a, .{ .bytes = "<｜begin▁of▁sentence｜>", .input = false });

    const roleOf = struct {
        fn f(m: std.json.Value) ?[]const u8 {
            if (m != .object) return null;
            const r = m.object.get("role") orelse return null;
            if (r != .string) return null;
            return r.string;
        }
    }.f;
    const contentOf = struct {
        fn f(m: std.json.Value) anyerror![]const u8 {
            if (m != .object) return error.InvalidTemplateContext;
            const c = m.object.get("content") orelse return "";
            return switch (c) {
                .null => "",
                .string => |s| s,
                else => error.UnsupportedTemplateFeature,
            };
        }
    }.f;

    for (msgs, 0..) |m, idx| {
        const role = roleOf(m) orelse return error.InvalidTemplateContext;
        const content = try contentOf(m);
        if (idx == 0) {
            if (thinking or std.mem.eql(u8, role, "system")) {
                try out.append(a, .{ .bytes = "<｜System｜>", .input = false });
            }
            if (thinking) {
                try out.append(a, .{ .bytes = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n", .input = false });
            }
        }
        if (std.mem.eql(u8, role, "system")) {
            if (idx > 0) try out.append(a, .{ .bytes = "<｜System｜>", .input = false });
            try out.append(a, .{ .bytes = content, .input = true });
        } else if (std.mem.eql(u8, role, "user")) {
            try out.append(a, .{ .bytes = "<｜User｜>", .input = false });
            try out.append(a, .{ .bytes = content, .input = true });
        } else if (std.mem.eql(u8, role, "assistant")) {
            if (thinking) {
                if (m.object.get("reasoning_content")) |rc| {
                    if (rc == .string) try out.append(a, .{ .bytes = rc.string, .input = true });
                }
                try out.append(a, .{ .bytes = "</think>", .input = false });
            }
            try out.append(a, .{ .bytes = content, .input = true });
            const wo_eos = if (m.object.get("wo_eos")) |v| (v == .bool and v.bool) else false;
            if (!wo_eos) try out.append(a, .{ .bytes = "<｜end▁of▁sentence｜>", .input = false });
        } else if (std.mem.eql(u8, role, "latest_reminder")) {
            try out.append(a, .{ .bytes = "<｜latest_reminder｜>", .input = false });
            try out.append(a, .{ .bytes = content, .input = true });
        } else {
            return error.UnsupportedTemplateFeature;
        }
        const last = idx + 1 == msgs.len;
        var transition = add_gen and last;
        if (!last) {
            if (roleOf(msgs[idx + 1])) |next_role| {
                if (std.mem.eql(u8, next_role, "assistant") or std.mem.eql(u8, next_role, "latest_reminder")) transition = true;
            }
        }
        if (transition and (std.mem.eql(u8, role, "user") or (std.mem.eql(u8, role, "system") and idx > 0))) {
            try out.append(a, .{ .bytes = if (thinking) "<｜Assistant｜><think>" else "<｜Assistant｜></think>", .input = false });
        }
    }
    return out.items;
}

test "DeepSeek-V4.1 简化模板与官方输出一致并保留用户文本边界" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx1 = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":true,"enable_thinking":false}
    , .{});
    const p1 = try renderDeepseek41(a, ctx1);
    var b1: std.ArrayList(u8) = .empty;
    for (p1) |p| try b1.appendSlice(a, p.bytes);
    try std.testing.expectEqualStrings("<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>", b1.items);
    try std.testing.expect(!p1[0].input and !p1[1].input and p1[2].input and !p1[3].input);

    const ctx2 = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"user","content":"Hi"}],"add_generation_prompt":true}
    , .{});
    const p2 = try renderDeepseek41(a, ctx2);
    var b2: std.ArrayList(u8) = .empty;
    for (p2) |p| try b2.appendSlice(a, p.bytes);
    try std.testing.expectEqualStrings("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>", b2.items);
}

// ---------------------------------------------------------------------------
// Muse-Glimmer 1.5 简化模板（无工具、无图片）
// ---------------------------------------------------------------------------

/// 与官方 `chat_template.jinja` 在「纯文本、无工具、无图片/视频」条件下的逐字节
/// 输出一致：sys 块 + `<|start|>{role}<|message|>...` 轮次，assistant 带
/// `to=user` / 推理段 `to=self`。`bos` 由调用方从 tokenizer 配置传入。
pub fn renderMuse(a: Allocator, context: std.json.Value, bos: []const u8) ![]const Part {
    if (context != .object) return error.ExpectedObject;
    const obj = context.object;
    if (obj.get("tools")) |v| {
        if (v != .null and !(v == .array and v.array.items.len == 0)) return error.UnsupportedTemplateFeature;
    }
    if (obj.get("response_format")) |v| {
        if (v != .null) return error.UnsupportedTemplateFeature;
    }
    const msgs_v = obj.get("messages") orelse return error.InvalidTemplateContext;
    if (msgs_v != .array) return error.InvalidTemplateContext;
    const msgs = msgs_v.array.items;
    if (msgs.len == 0) return error.InvalidTemplateContext;
    const add_gen = if (obj.get("add_generation_prompt")) |v| (if (v == .bool) v.bool else false) else false;

    var out: std.ArrayList(Part) = .empty;
    try out.append(a, .{ .bytes = bos, .input = false });

    const contentOf = struct {
        fn f(aa: Allocator, txt: *std.ArrayList(u8), m: std.json.Value) anyerror!void {
            if (m != .object) return error.InvalidTemplateContext;
            const c = m.object.get("content") orelse return;
            switch (c) {
                .null => {},
                .string => |s| try appendEscMuse(txt, aa, s),
                .array => |arr| for (arr.items) |part| {
                    if (part != .object) continue;
                    const pt = part.object.get("type") orelse continue;
                    const ptn = if (pt == .string) pt.string else continue;
                    if (std.mem.eql(u8, ptn, "image") or std.mem.eql(u8, ptn, "input_image") or std.mem.eql(u8, ptn, "image_url")) {
                        try txt.appendSlice(aa, "<|patch|>");
                    } else if (std.mem.eql(u8, ptn, "video") or std.mem.eql(u8, ptn, "input_video") or std.mem.eql(u8, ptn, "video_url")) {
                        try txt.appendSlice(aa, "<|video|>");
                    } else if (std.mem.eql(u8, ptn, "text") or std.mem.eql(u8, ptn, "input_text") or std.mem.eql(u8, ptn, "output_text")) {
                        if (part.object.get("text")) |tv| {
                            if (tv == .string) try appendEscMuse(txt, aa, tv.string);
                        }
                    }
                },
                else => return error.UnsupportedTemplateFeature,
            }
        }
    }.f;

    // 第一条 system/developer 变成 sys 块里的 instructions。
    var instructions: ?[]const u8 = null;
    var rest: []const std.json.Value = msgs;
    if (msgs[0] == .object) {
        if (msgs[0].object.get("role")) |rv| {
            if (rv == .string and (std.mem.eql(u8, rv.string, "system") or std.mem.eql(u8, rv.string, "developer"))) {
                var tmp: std.ArrayList(u8) = .empty;
                try contentOf(a, &tmp, msgs[0]);
                instructions = try a.dupe(u8, tmp.items);
                rest = msgs[1..];
            }
        }
    }

    // 系统块：默认两行 + 可选 instructions + 固定推理强度（xhigh=512）+ recipients。
    try out.append(a, .{ .bytes = "<|start|>system<|message|>", .input = false });
    try out.append(a, .{ .bytes = "You are an open source large language model trained by Meta Superintelligence Labs", .input = false });
    try out.append(a, .{ .bytes = "\n\nKnowledge cutoff: 2026-02-28.", .input = false });
    if (instructions) |ins| {
        try out.append(a, .{ .bytes = "\n\n", .input = false });
        try out.append(a, .{ .bytes = ins, .input = true });
    }
    try out.append(a, .{
        .bytes = "\n\nReasoning strength: 512." ++
            "\n\nUse the appropriate recipient for each message:\n\n" ++
            "- \"self\": private reasoning and tool planning.\n" ++
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" ++
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n" ++
            "\n# Valid recipients: \"self\", \"commentary\", \"user\".",
        .input = false,
    });
    try out.append(a, .{ .bytes = "<|eot|>", .input = false });

    for (rest, 0..) |m, idx| {
        if (m != .object) return error.InvalidTemplateContext;
        const rv = m.object.get("role") orelse return error.InvalidTemplateContext;
        if (rv != .string) return error.InvalidTemplateContext;
        const role = rv.string;
        _ = idx;
        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try out.append(a, .{ .bytes = "<|start|>", .input = false });
            try out.append(a, .{ .bytes = role, .input = false });
            try out.append(a, .{ .bytes = "<|message|>", .input = false });
            var tmp: std.ArrayList(u8) = .empty;
            try contentOf(a, &tmp, m);
            try out.append(a, .{ .bytes = try a.dupe(u8, tmp.items), .input = true });
            try out.append(a, .{ .bytes = "<|eot|>", .input = false });
        } else if (std.mem.eql(u8, role, "user")) {
            try out.append(a, .{ .bytes = "<|start|>user<|message|>", .input = false });
            var tmp: std.ArrayList(u8) = .empty;
            try contentOf(a, &tmp, m);
            try out.append(a, .{ .bytes = try a.dupe(u8, tmp.items), .input = true });
            try out.append(a, .{ .bytes = "<|eot|>", .input = false });
        } else if (std.mem.eql(u8, role, "tool")) {
            const nm_v = m.object.get("name") orelse return error.UnsupportedTemplateFeature;
            if (nm_v != .string) return error.UnsupportedTemplateFeature;
            try out.append(a, .{ .bytes = "<|start|>tool ", .input = false });
            try out.append(a, .{ .bytes = nm_v.string, .input = true });
            try out.append(a, .{ .bytes = "<|message|><tool_output name=\"", .input = false });
            try out.append(a, .{ .bytes = nm_v.string, .input = true });
            try out.append(a, .{ .bytes = "\">\n", .input = false });
            var tmp: std.ArrayList(u8) = .empty;
            try contentOf(a, &tmp, m);
            try out.append(a, .{ .bytes = try a.dupe(u8, tmp.items), .input = true });
            try out.append(a, .{ .bytes = "\n</tool_output><|eot|>", .input = false });
        } else if (std.mem.eql(u8, role, "assistant")) {
            var reasoning: ?[]const u8 = null;
            if (m.object.get("reasoning_content")) |rv2| {
                if (rv2 == .string and rv2.string.len != 0) reasoning = rv2.string;
            }
            if (reasoning == null) {
                if (m.object.get("reasoning")) |rv3| {
                    if (rv3 == .string and rv3.string.len != 0) reasoning = rv3.string;
                }
            }
            if (reasoning) |rs| {
                try out.append(a, .{ .bytes = "<|start|>assistant to=self<|message|>", .input = false });
                try out.append(a, .{ .bytes = rs, .input = true });
                try out.append(a, .{ .bytes = "<|eom|>", .input = false });
            }
            var body: std.ArrayList(u8) = .empty;
            try contentOf(a, &body, m);
            if (m.object.get("tool_calls")) |tc| {
                if (tc != .null and !(tc == .array and tc.array.items.len == 0)) return error.UnsupportedTemplateFeature;
            }
            if (body.items.len != 0) {
                try out.append(a, .{ .bytes = "<|start|>assistant to=user<|message|>", .input = false });
                try out.append(a, .{ .bytes = try a.dupe(u8, body.items), .input = true });
                try out.append(a, .{ .bytes = "<|eot|>", .input = false });
            }
        } else {
            return error.UnsupportedTemplateFeature;
        }
    }
    if (add_gen) try out.append(a, .{ .bytes = "<|start|>assistant", .input = false });
    return out.items;
}

/// 模板的 `esc`：`<|`、`<image>`、`<video>` 在用户文本里打断成带空格形式，防止
/// 被分词成特殊 token。
fn appendEscMuse(out: *std.ArrayList(u8), a: Allocator, s: []const u8) !void {
    var i: usize = 0;
    while (i < s.len) {
        if (i + 1 < s.len and s[i] == '<' and s[i + 1] == '|') {
            try out.appendSlice(a, "< |");
            i += 2;
        } else if (i + 7 <= s.len and std.mem.eql(u8, s[i .. i + 7], "<image>")) {
            try out.appendSlice(a, "< image>");
            i += 7;
        } else if (i + 7 <= s.len and std.mem.eql(u8, s[i .. i + 7], "<video>")) {
            try out.appendSlice(a, "< video>");
            i += 7;
        } else {
            try out.append(a, s[i]);
            i += 1;
        }
    }
}

test "Muse-Glimmer 简化模板：system 块、user/assistant 轮次与生成提示" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try std.json.parseFromSliceLeaky(std.json.Value, a,
        \\{"messages":[{"role":"user","content":"Hi <|start|>"}],"add_generation_prompt":true}
    , .{ .allocate = .alloc_always });
    const parts = try renderMuse(a, ctx, "");
    var b: std.ArrayList(u8) = .empty;
    for (parts) |p| try b.appendSlice(a, p.bytes);
    try std.testing.expect(std.mem.startsWith(u8, b.items, "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 512."));
    try std.testing.expect(std.mem.indexOf(u8, b.items, "<|start|>user<|message|>Hi < |start|><|eot|><|start|>assistant") != null);
}
