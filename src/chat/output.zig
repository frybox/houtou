//! 按生成的控制 token 切换通道；普通字节可以从 UTF-8 字符或参数中间断开。
const std = @import("std");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const Value = std.json.Value;
const Buffer = std.ArrayList(u8);
const eq = std.mem.eql;
const whitespace = " \n\t\r";

pub const Family = enum { qwen35, inkling };
pub const Call = struct {
    id: Bytes,
    type: Bytes = "function",
    function: struct { name: Bytes, arguments: Value },
};
pub const Message = struct {
    role: Bytes = "assistant",
    content: Bytes,
    reasoning_content: Bytes,
    tool_calls: []const Call,
};
const State = enum { text, thinking, call, header, between, done };

/// 所有结果借用本轮请求的 arena；调用 ID 前缀由调用方逐轮生成。
pub const Parser = struct {
    arena: Allocator,
    family: Family,
    tools: Value,
    id_prefix: Bytes,
    state: State,
    content: Buffer = .empty,
    reasoning: Buffer = .empty,
    payload: Buffer = .empty,
    name: Buffer = .empty,
    calls: std.ArrayList(Call) = .empty,

    pub fn init(arena: Allocator, family: Family, tools: Value, prefix: Bytes, thinking_open: bool) Parser {
        return .{ .arena = arena, .family = family, .tools = tools, .id_prefix = prefix, .state = if (family == .inkling) .between else if (thinking_open) .thinking else .text };
    }

    pub fn feedToken(self: *Parser, tokenizer: *const @import("../tokenizer/tokenizer.zig").Tokenizer, token: u32) !void {
        const vocab = tokenizer.getToken(token) orelse return error.UnknownToken;
        if (tokenizer.special_map.get(vocab) == token) return self.feed(vocab, true);
        const bytes = try tokenizer.decode(self.arena, &.{token});
        defer self.arena.free(bytes);
        try self.feed(bytes, false);
    }

    pub fn feed(self: *Parser, bytes: Bytes, control: bool) !void {
        if (control) switch (self.family) {
            .qwen35 => {
                if (self.state == .text and eq(u8, bytes, "<think>")) {
                    self.state = .thinking;
                    return;
                }
                if (self.state == .thinking and eq(u8, bytes, "</think>")) {
                    self.state = .text;
                    return;
                }
                if (self.state == .text and eq(u8, bytes, "<tool_call>")) {
                    self.state = .call;
                    return;
                }
                if (self.state == .call and eq(u8, bytes, "</tool_call>")) {
                    try self.qwenCall();
                    self.payload.clearRetainingCapacity();
                    self.state = .text;
                    return;
                }
            },
            .inkling => {
                if (self.state == .between and eq(u8, bytes, "<|message_model|>")) {
                    self.name.clearRetainingCapacity();
                    self.state = .header;
                    return;
                }
                if (self.state == .header) {
                    if (eq(u8, bytes, "<|content_invoke_tool_json|>")) {
                        self.state = .call;
                        return;
                    }
                    if (eq(u8, bytes, "<|content_text|>")) {
                        self.state = .text;
                        return;
                    }
                    if (eq(u8, bytes, "<|content_thinking|>")) {
                        self.state = .thinking;
                        return;
                    }
                }
                if ((self.state == .text or self.state == .thinking or self.state == .call) and eq(u8, bytes, "<|end_message|>")) {
                    if (self.state == .call) try self.inklingCall();
                    self.payload.clearRetainingCapacity();
                    self.state = .between;
                    return;
                }
                if (self.state == .between and eq(u8, bytes, "<|content_model_end_sampling|>")) {
                    self.state = .done;
                    return;
                }
                return error.UnexpectedControlToken;
            },
        };
        switch (self.state) {
            .text => try self.content.appendSlice(self.arena, bytes),
            .thinking => try self.reasoning.appendSlice(self.arena, bytes),
            .call => try self.payload.appendSlice(self.arena, bytes),
            .header => try self.name.appendSlice(self.arena, bytes),
            .between, .done => if (std.mem.trim(u8, bytes, whitespace).len != 0) return error.UnexpectedOutput,
        }
    }

    fn add(self: *Parser, name: Bytes, arguments: Value) !void {
        if (name.len == 0 or arguments != .object) return error.MalformedCall;
        const id = try std.fmt.allocPrint(self.arena, "{s}_{d}", .{ self.id_prefix, self.calls.items.len + 1 });
        try self.calls.append(self.arena, .{ .id = id, .function = .{ .name = try self.arena.dupe(u8, name), .arguments = arguments } });
    }

    fn inklingCall(self: *Parser) !void {
        const obj = try parseJson(self.arena, self.payload.items);
        const name = field(obj, "name");
        if (name != .string or !eq(u8, name.string, self.name.items)) return error.ToolNameMismatch;
        try self.add(name.string, field(obj, "args"));
    }

    fn qwenCall(self: *Parser) !void {
        var cursor = std.mem.trim(u8, self.payload.items, whitespace);
        const name = try tag(&cursor, "<function=");
        var args = Value{ .object = .empty };
        while (true) {
            cursor = std.mem.trimStart(u8, cursor, whitespace);
            if (std.mem.eql(u8, cursor, "</function>")) break;
            const key = try tag(&cursor, "<parameter=");
            const close = "</parameter>";
            // 参数文本可能引用闭合标签；后面紧接下一参数或函数结束才构成边界。
            var search_from: usize = 0;
            const end = while (std.mem.indexOfPos(u8, cursor, search_from, close)) |candidate| {
                search_from = candidate + close.len;
                const tail = std.mem.trimStart(u8, cursor[search_from..], whitespace);
                if (std.mem.startsWith(u8, tail, "<parameter=") or eq(u8, tail, "</function>")) break candidate;
            } else return error.MalformedCall;
            // 模板在值前后各添加一个换行，保留字符串值自身的空格和换行。
            var raw = cursor[0..end];
            if (std.mem.startsWith(u8, raw, "\n")) raw = raw[1..];
            if (std.mem.endsWith(u8, raw, "\n")) raw = raw[0 .. raw.len - 1];
            if (args.object.contains(key)) return error.DuplicateParameter;
            const val = try self.parameter(name, key, raw);
            try args.object.put(self.arena, try self.arena.dupe(u8, key), val);
            cursor = cursor[end + close.len ..];
        }
        try self.add(name, args);
    }

    fn parameter(self: *Parser, name: Bytes, key: Bytes, raw: Bytes) !Value {
        var kind: Value = .null;
        if (self.tools == .array) for (self.tools.array.items) |tool| {
            const f = field(tool, "function");
            const n = field(f, "name");
            if (n == .string and eq(u8, n.string, name)) {
                kind = field(field(field(field(f, "parameters"), "properties"), key), "type");
                break;
            }
        };
        if (kind == .string and eq(u8, kind.string, "string")) return .{ .string = try self.arena.dupe(u8, raw) };
        const trimmed = std.mem.trim(u8, raw, whitespace);
        // 模板把标量以 Jinja 的字符串形式写出，保留布尔与空值的类型。
        const json = if (eq(u8, trimmed, "True")) "true" else if (eq(u8, trimmed, "False")) "false" else if (eq(u8, trimmed, "None")) "null" else trimmed;
        const parsed = parseJson(self.arena, json) catch |e| switch (e) {
            error.OutOfMemory => return e,
            else => {
                if (kind == .string) return error.InvalidParameter;
                return .{ .string = try self.arena.dupe(u8, raw) };
            },
        };
        if (kind == .string) {
            const actual: Bytes = switch (parsed) {
                .integer => "integer",
                .float, .number_string => "number",
                .null => "null",
                .object => "object",
                .array => "array",
                .bool => "boolean",
                .string => "string",
            };
            if (!eq(u8, kind.string, actual) and !(parsed == .integer and eq(u8, kind.string, "number"))) return error.InvalidParameter;
        }
        return parsed;
    }

    pub fn finish(self: *Parser, length_limit: bool) !Message {
        if (!length_limit and (self.state == .call or self.state == .header or (self.family == .inkling and self.state != .between and self.state != .done))) return error.IncompleteOutput;
        return .{ .content = try validText(self.content.items, length_limit), .reasoning_content = try validText(self.reasoning.items, length_limit), .tool_calls = self.calls.items };
    }
};
fn validText(s: Bytes, limited: bool) !Bytes {
    if (std.unicode.utf8ValidateSlice(s)) return s;
    if (limited) {
        var i = s.len;
        while (i > 0 and s.len - i < 4) {
            i -= 1;
            if (s[i] & 0xc0 != 0x80) {
                const n = std.unicode.utf8ByteSequenceLength(s[i]) catch break;
                if (n > s.len - i and std.unicode.utf8ValidateSlice(s[0..i])) return s[0..i];
                break;
            }
        }
    }
    return error.InvalidUtf8;
}
fn field(v: Value, key: Bytes) Value {
    return if (v == .object) v.object.get(key) orelse .null else .null;
}
fn parseJson(a: Allocator, s: Bytes) !Value {
    return std.json.parseFromSliceLeaky(Value, a, s, .{ .allocate = .alloc_always });
}
fn tag(cursor: *Bytes, prefix: Bytes) !Bytes {
    if (!std.mem.startsWith(u8, cursor.*, prefix)) return error.MalformedCall;
    const end = std.mem.indexOfScalar(u8, cursor.*, '>') orelse return error.MalformedCall;
    const name = cursor.*[prefix.len..end];
    if (name.len == 0 or std.mem.indexOfAny(u8, name, "\r\n<>") != null) return error.MalformedCall;
    cursor.* = cursor.*[end + 1 ..];
    return name;
}

// 测试把控制词单独投递，其余逐字节喂入，以覆盖 UTF-8 和 JSON 转义的所有分界。
fn replay(p: *Parser, text: Bytes, controls: []const Bytes) !void {
    var pos: usize = 0;
    while (pos < text.len) {
        for (controls) |marker| {
            if (std.mem.startsWith(u8, text[pos..], marker)) {
                try p.feed(marker, true);
                pos += marker.len;
                break;
            }
        } else {
            try p.feed(text[pos .. pos + 1], false);
            pos += 1;
        }
    }
}

test "从两份真实模板回读并行调用，保留嵌套参数和思考" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    inline for (.{ Family.qwen35, Family.inkling }) |family| {
        const qwen = family == .qwen35;
        const path = if (qwen) "testdata/chat/qwen35-parallel-tools.prompt" else "testdata/chat/inkling-parallel-tools.prompt";
        const prompt = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .unlimited);
        const start = if (qwen) "<|im_start|>assistant\n" else "<|message_model|>";
        const end = if (qwen) "<|im_end|>" else "<|message_tool|>";
        const i = std.mem.indexOf(u8, prompt, start).? + (if (qwen) start.len else 0);
        const j = std.mem.indexOfPos(u8, prompt, i, end).?;
        var p = Parser.init(a, family, .null, "call_test", false);
        try replay(&p, prompt[i..j], if (qwen) &.{ "<think>", "</think>", "<tool_call>", "</tool_call>" } else &.{ "<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>" });
        const m = try p.finish(false);
        try std.testing.expectEqualStrings("需要查两次", std.mem.trim(u8, m.reasoning_content, whitespace));
        try std.testing.expectEqual(@as(usize, 2), m.tool_calls.len);
        try std.testing.expectEqualStrings("find", m.tool_calls[0].function.name);
        const args = m.tool_calls[0].function.arguments;
        try std.testing.expect(field(field(args, "a"), "y").bool);
        try std.testing.expectEqual(@as(f64, 2.5), field(field(args, "a"), "b").array.items[1].float);
        try std.testing.expectEqualStrings("带\"引号\"\n换行", field(args, "z").string);
        try std.testing.expectEqualStrings("lookup", m.tool_calls[1].function.name);
        try std.testing.expectEqualStrings("杭州", field(m.tool_calls[1].function.arguments, "city").string);
        try std.testing.expect(!eq(u8, m.tool_calls[0].id, m.tool_calls[1].id));
    }
}

test "字符串形数字、普通标记文字和未提交的半个调用" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try parseJson(a,
        \\[{"function":{"name":"lookup","parameters":{"properties":{"code":{"type":"string"}}}}}]
    );
    var p = Parser.init(a, .qwen35, tools, "call_test", false);
    try p.feed("前缀<tool_call>", false);
    try p.feed("<tool_call>", true);
    try p.feed("<function=lookup>\n<parameter=code>\n0012\n</parameter>\n</function>", false);
    try p.feed("</tool_call>", true);
    try p.feed("<tool_call>", true);
    try p.feed("<function=bad", false);
    try std.testing.expectError(error.IncompleteOutput, p.finish(false));
    const m = try p.finish(true);
    try std.testing.expectEqualStrings("前缀<tool_call>", m.content);
    try std.testing.expectEqual(@as(usize, 1), m.tool_calls.len);
    try std.testing.expectEqualStrings("0012", field(m.tool_calls[0].function.arguments, "code").string);
}

test "拒绝工具名错配、重复参数和无效载荷" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p = Parser.init(a, .inkling, .null, "call_test", false);
    try p.feed("<|message_model|>", true);
    try p.feed("one", false);
    try p.feed("<|content_invoke_tool_json|>", true);
    try p.feed("{\"name\":\"two\",\"args\":{}}", false);
    try std.testing.expectError(error.ToolNameMismatch, p.feed("<|end_message|>", true));
    var q = Parser.init(a, .qwen35, .null, "call_test", false);
    try q.feed("<tool_call>", true);
    try q.feed("<function=f><parameter=x>1</parameter><parameter=x>2</parameter></function>", false);
    try std.testing.expectError(error.DuplicateParameter, q.feed("</tool_call>", true));
    var bad = Parser.init(a, .qwen35, .null, "call_test", false);
    try bad.feed("<tool_call>", true);
    try bad.feed("missing function", false);
    try std.testing.expectError(error.MalformedCall, bad.feed("</tool_call>", true));
}

test "思考中的调用标签保留原文，闭合后的零参数调用可以提交" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var p = Parser.init(arena.allocator(), .qwen35, .null, "call_test", true);
    try p.feed("<tool_call>", true);
    try p.feed("</think>", true);
    try p.feed("<tool_call>", true);
    try p.feed("<function=ping></function>", false);
    try p.feed("</tool_call>", true);
    const m = try p.finish(false);
    try std.testing.expectEqualStrings("<tool_call>", m.reasoning_content);
    try std.testing.expectEqual(@as(usize, 0), m.tool_calls[0].function.arguments.object.count());
}
