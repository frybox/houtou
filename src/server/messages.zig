const std = @import("std");
const json = @import("json.zig");
const Value = std.json.Value;
const Bytes = []const u8;
const Allocator = std.mem.Allocator;
const get = json.get;
const is = json.is;
const object = json.object;

fn textOnly(a: Allocator, v: Value) !Bytes {
    if (v == .string) return v.string;
    if (v != .array) return error.ExpectedText;
    var text: std.ArrayList(u8) = .empty;
    for (v.array.items) |block| {
        if (!is(get(block, "type"), "text")) return error.UnsupportedContentBlock;
        try text.appendSlice(a, try json.string(get(block, "text")));
    }
    return text.items;
}
fn appendTurn(a: Allocator, msgs: *Value, msg: Value) !void {
    const role = get(msg, "role");
    const user = is(role, "user");
    if (!user and !is(role, "assistant")) return error.UnsupportedRole;
    const content = get(msg, "content");
    if (content == .string) {
        try msgs.array.append(try object(a, .{ .role = role, .content = content }));
        return;
    }
    if (content != .array or content.array.items.len == 0) return error.ExpectedContent;
    var blocks = json.array(a);
    var calls = json.array(a);
    var text: std.ArrayList(u8) = .empty;
    var has_text = false;
    var has_image = false;
    for (content.array.items) |block| {
        const kind = get(block, "type");
        if (is(kind, "tool_result") and user) {
            if (has_text) return error.ToolResultsMustComeFirst;
            const result = get(block, "content");
            var body = if (result == .null) @as(Bytes, "") else try textOnly(a, result);
            const failed = get(block, "is_error");
            if (failed != .null and failed != .bool) return error.ExpectedBoolean;
            if (failed == .bool and failed.bool) body = try std.fmt.allocPrint(a, "Tool error: {s}", .{body});
            try msgs.array.append(try object(a, .{ .role = "tool", .tool_call_id = try json.string(get(block, "tool_use_id")), .content = body }));
        } else if (is(kind, "image") and user) {
            has_image = true;
            const source = get(block, "source");
            if (!is(get(source, "type"), "base64")) return error.UnsupportedImageSource;
            const mime = try json.string(get(source, "media_type"));
            if (!is(get(source, "media_type"), "image/png") and !is(get(source, "media_type"), "image/jpeg")) return error.UnsupportedImageSource;
            const url = try std.fmt.allocPrint(a, "data:{s};base64,{s}", .{ mime, try json.string(get(source, "data")) });
            try blocks.array.append(try object(a, .{ .type = "image_url", .image_url = try object(a, .{ .url = url }) }));
            has_text = true;
        } else if (is(kind, "tool_use") and !user) {
            const input = get(block, "input");
            if (input != .object) return error.ExpectedToolInputObject;
            try calls.array.append(try object(a, .{ .id = get(block, "id"), .type = "function", .function = try object(a, .{ .name = get(block, "name"), .arguments = try std.json.Stringify.valueAlloc(a, input, .{}) }) }));
        } else if (is(kind, "text")) {
            // 当前模板把同一助手回合的正文放在所有调用之前。
            if (calls.array.items.len != 0) return error.UnsupportedTextAfterToolUse;
            has_text = true;
            if (user) try blocks.array.append(block);
            try text.appendSlice(a, try json.string(get(block, "text")));
        } else return error.UnsupportedContentBlock;
    }
    if (has_text or calls.array.items.len != 0) {
        var m = try object(a, .{ .role = role, .content = if (has_image) blocks else json.str(text.items) });
        if (calls.array.items.len != 0) try m.object.put(a, "tool_calls", calls);
        try msgs.array.append(m);
    }
}

pub const Session = struct {
    a: Allocator,
    chat: Value,
    top_k: usize,
    id: Bytes = "",
    model: Bytes,
    input_tokens: usize = 0,
    blocks: Value,
    text_open: bool = false,
    text: std.ArrayList(u8) = .empty,
    body: ?*std.http.BodyWriter = null,
    pub fn init(a: Allocator, data: Bytes) !Session {
        const raw = try std.json.parseFromSliceLeaky(Value, a, data, .{});
        if (raw != .object) return error.ExpectedRequestObject;
        for (raw.object.keys()) |key| {
            for ([_]Bytes{ "model", "messages", "max_tokens", "stream", "system", "tools", "tool_choice", "temperature", "top_p", "top_k", "stop_sequences", "metadata" }) |k| {
                if (std.mem.eql(u8, key, k)) break;
            } else return error.UnsupportedRequestField;
        }
        const limit = get(raw, "max_tokens");
        if (limit != .integer or limit.integer < 1) return error.ExpectedPositiveMaxTokens;
        const model = try json.string(get(raw, "model"));
        var chat = try object(a, .{ .model = model, .max_tokens = limit });
        inline for (.{ "stream", "temperature", "top_p" }) |k| if (raw.object.get(k)) |v| {
            try chat.object.put(a, k, v);
        };
        const temp = get(raw, "temperature");
        if ((temp == .float and temp.float > 1) or (temp == .integer and temp.integer > 1)) return error.InvalidTemperature;
        const top_k = get(raw, "top_k");
        if (top_k != .null and (top_k != .integer or top_k.integer < 0)) return error.InvalidTopK;
        const meta = get(raw, "metadata");
        if (meta != .null and (meta != .object or meta.object.count() > 1 or (meta.object.count() == 1 and get(meta, "user_id") != .string))) return error.InvalidMetadata;
        const stops = get(raw, "stop_sequences");
        if (stops != .null) {
            if (stops != .array) return error.InvalidStopSequences;
            try chat.object.put(a, "stop", stops);
        }
        const turns = get(raw, "messages");
        if (turns != .array or turns.array.items.len == 0) return error.ExpectedMessages;
        var msgs = json.array(a);
        const system = get(raw, "system");
        if (system != .null) try msgs.array.append(try object(a, .{ .role = "system", .content = try textOnly(a, system) }));
        for (turns.array.items) |m| try appendTurn(a, &msgs, m);
        if (!is(get(turns.array.items[turns.array.items.len - 1], "role"), "user")) return error.UnsupportedAssistantPrefill;
        try chat.object.put(a, "messages", msgs);
        const tools = get(raw, "tools");
        if (tools != .null) {
            if (tools != .array) return error.ExpectedTools;
            var defs = json.array(a);
            for (tools.array.items) |tool| {
                if (get(tool, "type") != .null and !is(get(tool, "type"), "custom")) return error.UnsupportedToolType;
                const schema = get(tool, "input_schema");
                if (!is(get(schema, "type"), "object")) return error.ExpectedInputSchema;
                var function = try object(a, .{ .name = get(tool, "name"), .parameters = schema });
                if (tool.object.get("description")) |d| try function.object.put(a, "description", .{ .string = try json.string(d) });
                try defs.array.append(try object(a, .{ .type = "function", .function = function }));
            }
            try chat.object.put(a, "tools", defs);
        }
        const choice = get(raw, "tool_choice");
        if (choice != .null) {
            const kind = get(choice, "type");
            if (!is(kind, "auto") and !is(kind, "none")) return error.UnsupportedToolChoice;
            const disable = get(choice, "disable_parallel_tool_use");
            if (disable != .null and (disable != .bool or disable.bool)) return error.UnsupportedToolChoice;
            try chat.object.put(a, "tool_choice", kind);
        }
        return .{ .a = a, .model = model, .chat = chat, .top_k = if (top_k == .integer) @intCast(top_k.integer) else 0, .blocks = json.array(a) };
    }
    fn event(s: *Session, kind: Bytes, fields: anytype) !void {
        const body = s.body orelse return;
        var v = try object(s.a, fields);
        try v.object.put(s.a, "type", json.str(kind));
        try body.writer.print("event: {s}\ndata: ", .{kind});
        try std.json.Stringify.value(v, .{}, &body.writer);
        try body.writer.writeAll("\n\n");
        try body.flush();
    }
    fn message(s: *Session, reason: Value, sequence: Value, count: usize) !Value {
        return object(s.a, .{ .id = s.id, .type = "message", .role = "assistant", .model = s.model, .content = s.blocks, .stop_reason = reason, .stop_sequence = sequence, .usage = try object(s.a, .{ .input_tokens = s.input_tokens, .output_tokens = count }) });
    }
    pub fn start(s: *Session, b: *std.http.BodyWriter) !void {
        s.body = b;
        try s.event("message_start", .{ .message = try s.message(.null, .null, 0) });
    }
    pub fn delta(s: *Session, data: Bytes) !void {
        const index = s.blocks.array.items.len;
        if (!s.text_open) {
            s.text_open = true;
            try s.event("content_block_start", .{ .index = index, .content_block = try object(s.a, .{ .type = "text", .text = "" }) });
        }
        try s.text.appendSlice(s.a, data);
        try s.event("content_block_delta", .{ .index = index, .delta = try object(s.a, .{ .type = "text_delta", .text = data }) });
    }
    fn closeText(s: *Session) !void {
        if (!s.text_open) return;
        try s.event("content_block_stop", .{ .index = s.blocks.array.items.len });
        try s.blocks.array.append(try object(s.a, .{ .type = "text", .text = s.text.items }));
        s.text_open = false;
        s.text = .empty;
    }
    pub fn call(s: *Session, id: Bytes, name: Bytes, input: Value) !void {
        try s.closeText();
        const index = s.blocks.array.items.len;
        var block = try object(s.a, .{ .type = "tool_use", .id = id, .name = name, .input = try object(s.a, .{}) });
        try s.event("content_block_start", .{ .index = index, .content_block = block });
        if (s.body != null) try s.event("content_block_delta", .{ .index = index, .delta = try object(s.a, .{ .type = "input_json_delta", .partial_json = try std.json.Stringify.valueAlloc(s.a, input, .{}) }) });
        try s.event("content_block_stop", .{ .index = index });
        try block.object.put(s.a, "input", input);
        try s.blocks.array.append(block);
    }
    pub fn finish(s: *Session, limited: bool, stop: ?Bytes, has_calls: bool, count: usize) !Value {
        try s.closeText();
        const reason = json.str(if (stop != null) "stop_sequence" else if (limited) "max_tokens" else if (has_calls) "tool_use" else "end_turn");
        const sequence = if (stop) |v| json.str(v) else Value.null;
        try s.event("message_delta", .{ .delta = try object(s.a, .{ .stop_reason = reason, .stop_sequence = sequence }), .usage = try object(s.a, .{ .output_tokens = count }) });
        try s.event("message_stop", .{});
        return s.message(reason, sequence, count);
    }
    pub fn failed(s: *Session, msg: Bytes) !void {
        try s.event("error", .{ .@"error" = try object(s.a, .{ .type = "api_error", .message = msg }) });
    }
};

test "顶层系统提示与并行工具结果按输入顺序传给模板" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s = try Session.init(arena.allocator(),
        \\{"model":"q","max_tokens":32,"system":[{"type":"text","text":"规则"}],"messages":[
        \\{"role":"user","content":"查询"},
        \\{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"find","input":{}},{"type":"tool_use","id":"b","name":"lookup","input":{"n":2}}]},
        \\{"role":"user","content":[{"type":"tool_result","tool_use_id":"b","content":[{"type":"text","text":"失败"}],"is_error":true},{"type":"tool_result","tool_use_id":"a","content":"成功"},{"type":"text","text":"请总结"}]}]}
    );
    const turns = get(s.chat, "messages").array.items;
    try std.testing.expectEqual(6, turns.len);
    try std.testing.expect(is(get(turns[0], "content"), "规则"));
    try std.testing.expectEqual(2, get(turns[2], "tool_calls").array.items.len);
    try std.testing.expect(is(get(turns[3], "tool_call_id"), "b") and is(get(turns[3], "content"), "Tool error: 失败"));
    try std.testing.expect(is(get(turns[4], "tool_call_id"), "a"));
    try std.testing.expect(is(get(turns[5], "content"), "请总结"));
}

test "保留输出文本及调用块顺序和结构化输入" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try Session.init(a,
        \\{"model":"q","max_tokens":16,"messages":[{"role":"user","content":"查询"}]}
    );
    s.id = "msg_test";
    s.input_tokens = 3;
    try s.delta("前");
    try s.call("toolu_a", "f", try object(a, .{ .n = 2 }));
    try s.delta("后");
    const result = try s.finish(false, null, true, 8);
    const blocks = get(result, "content").array.items;
    try std.testing.expectEqual(3, blocks.len);
    try std.testing.expect(is(get(blocks[0], "text"), "前"));
    try std.testing.expectEqual(@as(i64, 2), get(get(blocks[1], "input"), "n").integer);
    try std.testing.expect(is(get(blocks[2], "text"), "后"));
    try std.testing.expect(is(get(result, "stop_reason"), "tool_use"));
}
