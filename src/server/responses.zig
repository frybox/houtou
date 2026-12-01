const std = @import("std");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const Value = std.json.Value;
const eq = std.mem.eql;

const json = @import("json.zig");
const get = json.get;
const is = json.is;
const string = json.string;
const str = json.str;
const array = json.array;
const object = json.object;

fn textContent(a: Allocator, v: Value, role: Bytes) !Bytes {
    if (v == .string) return v.string;
    if (v != .array) return error.ExpectedContent;
    var text: std.ArrayList(u8) = .empty;
    for (v.array.items) |part| {
        const kind = get(part, "type");
        if (!is(kind, "input_text") and !(eq(u8, role, "assistant") and is(kind, "output_text"))) return error.UnsupportedContentPart;
        try text.appendSlice(a, try string(get(part, "text")));
    }
    return text.items;
}

// 服务串行处理请求。仅持有紧凑序列化数据，独立于单次请求的 arena。
pub const Store = struct {
    const Entry = struct { id: Bytes, history: Bytes, response: Bytes };
    const capacity = 256;
    entries: [capacity]?Entry = @splat(null),
    next: usize = 0,
    fn find(s: *Store, id: Bytes) ?*?Entry {
        for (&s.entries) |*slot| if (slot.*) |e| {
            if (eq(u8, id, e.id)) return slot;
        };
        return null;
    }
    pub fn response(s: *Store, id: Bytes) ?Bytes {
        return if (s.find(id)) |slot| slot.*.?.response else null;
    }
    fn release(slot: *?Entry) void {
        if (slot.*) |e| {
            const a = std.heap.page_allocator;
            a.free(e.id);
            a.free(e.history);
            a.free(e.response);
            slot.* = null;
        }
    }
    pub fn remove(s: *Store, id: Bytes) bool {
        const slot = s.find(id) orelse return false;
        release(slot);
        return true;
    }
    pub fn deinit(s: *Store) void {
        for (&s.entries) |*slot| release(slot);
    }
    fn save(s: *Store, id: Bytes, history: Value, result: Value) !void {
        const a = std.heap.page_allocator;
        const key = try a.dupe(u8, id);
        errdefer a.free(key);
        const h = try std.json.Stringify.valueAlloc(a, history, .{});
        errdefer a.free(h);
        const r = try std.json.Stringify.valueAlloc(a, result, .{});
        release(&s.entries[s.next]);
        s.entries[s.next] = .{ .id = key, .history = h, .response = r };
        s.next = (s.next + 1) % capacity;
    }
};

pub const Session = struct {
    a: Allocator,
    store: *Store,
    options: Value,
    history: Value,
    chat: Value,
    output: Value,
    persist: bool,
    id: Bytes = "",
    created: i64 = 0,
    body: ?*std.http.BodyWriter = null,
    sequence: usize = 0,
    text_id: ?Bytes = null,
    text: std.ArrayList(u8) = .empty,
    pub fn init(a: Allocator, store: *Store, data: Bytes) !Session {
        const raw = try std.json.parseFromSliceLeaky(Value, a, data, .{});
        if (raw != .object) return error.ExpectedRequestObject;
        for (raw.object.keys()) |key| {
            for ([_]Bytes{ "model", "input", "instructions", "previous_response_id", "store", "tools", "tool_choice", "temperature", "top_p", "stream", "max_output_tokens", "metadata", "text", "parallel_tool_calls" }) |k| {
                if (eq(u8, k, key)) break;
            } else return error.UnsupportedRequestField;
        }
        const persist = get(raw, "store");
        if (persist != .null and persist != .bool) return error.ExpectedBoolean;
        const metadata = get(raw, "metadata");
        if (metadata != .null) {
            if (metadata != .object) return error.InvalidMetadata;
            for (metadata.object.values()) |v| if (v != .string) return error.InvalidMetadata;
        }
        const format = get(raw, "text");
        if (format != .null and (format != .object or format.object.count() != 1 or !is(get(get(format, "format"), "type"), "text"))) return error.UnsupportedTextFormat;
        const parallel = get(raw, "parallel_tool_calls");
        if (parallel != .null and (parallel != .bool or !parallel.bool)) return error.UnsupportedParallelToolCalls;
        var chat = try object(a, .{ .model = get(raw, "model") });
        inline for (.{ "temperature", "top_p", "stream", "tool_choice" }) |k| if (raw.object.get(k)) |v| {
            try chat.object.put(a, k, v);
        };
        if (raw.object.get("max_output_tokens")) |limit| try chat.object.put(a, "max_completion_tokens", limit);
        const tools = get(raw, "tools");
        if (tools != .null) {
            if (tools != .array) return error.ExpectedTools;
            var list = array(a);
            for (tools.array.items) |tool| {
                if (!is(get(tool, "type"), "function")) return error.UnsupportedToolType;
                const strict = get(tool, "strict");
                if (strict != .null and (strict != .bool or strict.bool)) return error.UnsupportedStrictSchema;
                var f = try object(a, .{ .name = get(tool, "name") });
                inline for (.{ "parameters", "description" }) |k| if (tool.object.get(k)) |v| {
                    try f.object.put(a, k, v);
                };
                try list.array.append(try object(a, .{ .type = "function", .function = f }));
            }
            try chat.object.put(a, "tools", list);
        }
        const prev = get(raw, "previous_response_id");
        var history = array(a);
        if (prev != .null) {
            const slot = store.find(try string(prev)) orelse return error.ResponseNotFound;
            history = try std.json.parseFromSliceLeaky(Value, a, slot.*.?.history, .{});
        }
        const input = get(raw, "input");
        switch (input) {
            .string => try history.array.append(try object(a, .{ .role = "user", .content = input })),
            .array => {
                if (input.array.items.len == 0) return error.ExpectedInput;
                try history.array.appendSlice(input.array.items);
            },
            else => return error.ExpectedInput,
        }
        var messages = array(a);
        var instructions: std.ArrayList(u8) = .empty;
        const inst = get(raw, "instructions");
        if (inst != .null) try instructions.appendSlice(a, try string(inst));
        for (history.array.items) |item| {
            const kind = get(item, "type");
            if (kind == .null or is(kind, "message")) {
                const role = try string(get(item, "role"));
                const raw_content = get(item, "content");
                if (eq(u8, role, "user") and raw_content == .array) {
                    var blocks = array(a);
                    for (raw_content.array.items) |block| {
                        const t = get(block, "type");
                        if (is(t, "input_text")) {
                            try blocks.array.append(try object(a, .{ .type = "text", .text = get(block, "text") }));
                        } else if (is(t, "input_image")) {
                            try blocks.array.append(try object(a, .{ .type = "image_url", .image_url = try object(a, .{ .url = get(block, "image_url"), .detail = get(block, "detail") }) }));
                        } else return error.UnsupportedContentPart;
                    }
                    try messages.array.append(try object(a, .{ .role = role, .content = blocks }));
                    continue;
                }
                const content = try textContent(a, raw_content, role);
                if (eq(u8, role, "developer") or eq(u8, role, "system")) {
                    if (messages.array.items.len != 0) return error.UnexpectedSystemMessage;
                    if (instructions.items.len != 0) try instructions.appendSlice(a, "\n\n");
                    try instructions.appendSlice(a, content);
                    continue;
                }
                if (!eq(u8, role, "assistant") and !eq(u8, role, "user")) return error.UnsupportedRole;
                try messages.array.append(try object(a, .{ .role = role, .content = content }));
            } else if (is(kind, "function_call")) {
                const tool_call = try object(a, .{ .id = get(item, "call_id"), .type = "function", .function = try object(a, .{ .name = get(item, "name"), .arguments = get(item, "arguments") }) });
                if (messages.array.items.len == 0 or !is(get(messages.array.items[messages.array.items.len - 1], "role"), "assistant")) try messages.array.append(try object(a, .{ .role = "assistant", .content = "" }));
                const last = &messages.array.items[messages.array.items.len - 1];
                const entry = try last.object.getOrPut(a, "tool_calls");
                if (!entry.found_existing) entry.value_ptr.* = array(a);
                try entry.value_ptr.array.append(tool_call);
            } else if (is(kind, "function_call_output")) {
                try messages.array.append(try object(a, .{ .role = "tool", .tool_call_id = get(item, "call_id"), .content = try textContent(a, get(item, "output"), "tool") }));
            } else return error.UnsupportedInputItem;
        }
        if (instructions.items.len != 0) try messages.array.insert(0, try object(a, .{ .role = "system", .content = instructions.items }));
        try chat.object.put(a, "messages", messages);
        return .{ .a = a, .store = store, .options = raw, .persist = persist != .bool or persist.bool, .history = history, .chat = chat, .output = array(a) };
    }
    fn event(s: *Session, name: Bytes, fields: anytype) !void {
        const body = s.body orelse return;
        var payload = try object(s.a, fields);
        try payload.object.put(s.a, "type", str(name));
        try payload.object.put(s.a, "sequence_number", .{ .integer = @intCast(s.sequence) });
        s.sequence += 1;
        try body.writer.print("event: {s}\ndata: ", .{name});
        try std.json.Stringify.value(payload, .{}, &body.writer);
        try body.writer.writeAll("\n\n");
        try body.flush();
    }
    fn envelope(s: *Session, status: Bytes, usage: Value) !Value {
        var response = try object(s.a, .{ .id = s.id, .object = "response", .created_at = s.created, .status = status, .model = get(s.options, "model"), .output = s.output, .usage = usage, .@"error" = null, .incomplete_details = if (eq(u8, status, "incomplete")) try object(s.a, .{ .reason = "max_output_tokens" }) else Value.null, .instructions = get(s.options, "instructions"), .previous_response_id = get(s.options, "previous_response_id"), .store = s.persist, .parallel_tool_calls = true, .max_output_tokens = get(s.options, "max_output_tokens"), .truncation = "disabled" });
        inline for (.{ "temperature", "top_p" }) |k| try response.object.put(s.a, k, s.options.object.get(k) orelse .{ .float = 1 });
        try response.object.put(s.a, "metadata", s.options.object.get("metadata") orelse try object(s.a, .{}));
        try response.object.put(s.a, "tool_choice", s.options.object.get("tool_choice") orelse str("auto"));
        try response.object.put(s.a, "tools", s.options.object.get("tools") orelse array(s.a));
        try response.object.put(s.a, "text", try object(s.a, .{ .format = try object(s.a, .{ .type = "text" }) }));
        return response;
    }
    pub fn start(s: *Session, body: *std.http.BodyWriter) !void {
        s.body = body;
        const r = try s.envelope("in_progress", .null);
        try s.event("response.created", .{ .response = r });
        try s.event("response.in_progress", .{ .response = r });
    }
    fn itemId(s: *Session, prefix: Bytes) !Bytes {
        return std.fmt.allocPrint(s.a, "{s}_{s}_{d}", .{ prefix, s.id[5..], s.output.array.items.len });
    }
    fn part(s: *Session, text: Bytes) !Value {
        return object(s.a, .{ .type = "output_text", .text = text, .annotations = array(s.a), .logprobs = array(s.a) });
    }
    fn message(s: *Session, status: Bytes, with_text: bool) !Value {
        var content = array(s.a);
        if (with_text) try content.array.append(try s.part(s.text.items));
        return object(s.a, .{ .type = "message", .id = s.text_id.?, .role = "assistant", .status = status, .content = content });
    }
    pub fn delta(s: *Session, bytes: Bytes) !void {
        if (s.text_id == null) {
            s.text_id = try s.itemId("msg");
            try s.event("response.output_item.added", .{ .output_index = s.output.array.items.len, .item = try s.message("in_progress", false) });
            try s.event("response.content_part.added", .{ .item_id = s.text_id.?, .output_index = s.output.array.items.len, .content_index = 0, .part = try s.part("") });
        }
        try s.text.appendSlice(s.a, bytes);
        try s.event("response.output_text.delta", .{ .item_id = s.text_id.?, .output_index = s.output.array.items.len, .content_index = 0, .delta = bytes, .logprobs = array(s.a) });
    }
    fn endText(s: *Session, status: Bytes) !void {
        const id = s.text_id orelse return;
        const idx = s.output.array.items.len;
        try s.event("response.output_text.done", .{ .item_id = id, .output_index = idx, .content_index = 0, .text = s.text.items, .logprobs = array(s.a) });
        try s.event("response.content_part.done", .{ .item_id = id, .output_index = idx, .content_index = 0, .part = try s.part(s.text.items) });
        const item = try s.message(status, true);
        try s.event("response.output_item.done", .{ .output_index = idx, .item = item });
        try s.output.array.append(item);
        s.text_id = null;
        s.text = .empty;
    }
    pub fn call(s: *Session, call_id: Bytes, name: Bytes, args: Bytes) !void {
        try s.endText("completed");
        const idx = s.output.array.items.len;
        const id = try s.itemId("fc");
        var item = try object(s.a, .{ .id = id, .type = "function_call", .call_id = call_id, .name = name, .arguments = "", .status = "in_progress" });
        try s.event("response.output_item.added", .{ .output_index = idx, .item = item });
        try s.event("response.function_call_arguments.delta", .{ .item_id = id, .output_index = idx, .delta = args });
        try s.event("response.function_call_arguments.done", .{ .item_id = id, .output_index = idx, .name = name, .arguments = args });
        try item.object.put(s.a, "arguments", str(args));
        try item.object.put(s.a, "status", str("completed"));
        try s.event("response.output_item.done", .{ .output_index = idx, .item = item });
        try s.output.array.append(item);
    }
    pub fn finish(s: *Session, limited: bool, prompt: usize, completion: usize) !Value {
        const status: Bytes = if (limited) "incomplete" else "completed";
        try s.endText(status);
        const usage = try object(s.a, .{ .input_tokens = prompt, .output_tokens = completion, .total_tokens = prompt + completion, .input_tokens_details = try object(s.a, .{ .cached_tokens = 0 }), .output_tokens_details = try object(s.a, .{ .reasoning_tokens = 0 }) });
        const result = try s.envelope(status, usage);
        if (s.persist) {
            try s.history.array.appendSlice(s.output.array.items);
            try s.store.save(s.id, s.history, result);
        }
        try s.event(if (limited) "response.incomplete" else "response.completed", .{ .response = result });
        return result;
    }
    pub fn failed(s: *Session, msg: Bytes) !void {
        var r = try s.envelope("failed", .null);
        try r.object.put(s.a, "error", try object(s.a, .{ .code = "server_error", .message = msg }));
        try s.event("response.failed", .{ .response = r });
    }
};

test "续轮替换 instructions 并保留原始输入和上一轮输出" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var store: Store = .{};
    defer store.deinit();
    var first = try Session.init(a, &store,
        \\{"model":"q","input":"one","instructions":"first"}
    );
    first.id = "resp_key";
    try first.delta("answer");
    _ = try first.finish(false, 3, 2);
    const second = try Session.init(a, &store,
        \\{"model":"q","input":"two","instructions":"second","previous_response_id":"resp_key"}
    );
    const msgs = get(second.chat, "messages").array.items;
    try std.testing.expectEqual(4, msgs.len);
    try std.testing.expect(is(get(msgs[0], "content"), "second"));
    try std.testing.expect(is(get(msgs[2], "content"), "answer"));
    const branch = try Session.init(a, &store,
        \\{"model":"q","input":"branch","previous_response_id":"resp_key"}
    );
    try std.testing.expectEqual(3, get(branch.chat, "messages").array.items.len);
}

test "文字与多个函数 item 按生成顺序提交，存储禁用时不可读取" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var store: Store = .{};
    defer store.deinit();
    var s = try Session.init(a, &store,
        \\{"model":"q","input":"user","store":false}
    );
    s.id = "resp_test";
    try s.delta("before");
    try s.call("call_a", "first", "{}");
    try s.call("call_b", "second", "{}");
    try s.delta("after");
    const res = try s.finish(true, 2, 3);
    const items = get(res, "output").array.items;
    try std.testing.expectEqual(4, items.len);
    try std.testing.expect(is(get(items[0], "status"), "completed"));
    try std.testing.expect(is(get(items[1], "call_id"), "call_a"));
    try std.testing.expect(is(get(items[2], "call_id"), "call_b"));
    try std.testing.expect(is(get(items[3], "status"), "incomplete"));
    try std.testing.expect(store.response(s.id) == null);
}
