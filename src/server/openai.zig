const std = @import("std");
const houtou = @import("houtou");
const messages_api = @import("messages.zig");
const responses = @import("responses.zig");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const Value = std.json.Value;
const Io = std.Io;
const Request = std.http.Server.Request;
const Engine = houtou.engine.Engine;
const Tokenizer = houtou.tokenizer.Tokenizer;
const eq = std.mem.eql;

fn get(obj: Value, k: Bytes) Value {
    return if (obj == .object) obj.object.get(k) orelse .null else .null;
}
fn string(v: Value) !Bytes {
    if (v != .string) return error.ExpectedString;
    return v.string;
}
fn flag(v: Value) !bool {
    return switch (v) {
        .null => false,
        .bool => v.bool,
        else => error.ExpectedBoolean,
    };
}
fn number(v: Value, default: f32, max: f32) !f32 {
    const n: f64 = switch (v) {
        .null => return default,
        .integer => @floatFromInt(v.integer),
        .float => v.float,
        else => return error.InvalidNumber,
    };
    if (n < 0 or n > max or !std.math.isFinite(n)) return error.InvalidNumber;
    return @floatCast(n);
}
fn positive(v: Value) !usize {
    if (v != .integer or v.integer <= 0) return error.ExpectedPositiveInteger;
    return @intCast(v.integer);
}
fn is(v: Value, s: Bytes) bool {
    return v == .string and eq(u8, v.string, s);
}
fn namedFunction(v: Value) !Value {
    if (!is(get(v, "type"), "function")) return error.ExpectedFunction;
    const f = get(v, "function");
    if ((try string(get(f, "name"))).len == 0) return error.EmptyFunctionName;
    return f;
}

const vision = @import("vision.zig");
const json = @import("json.zig");
const Input = struct {
    images: []const Bytes,
    context: Value,
    stops: []const Bytes,
    stream: bool,
    include_usage: bool,
    limit: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    fn parse(a: Allocator, raw: Bytes, model: Bytes) !Input {
        return fromValue(a, try std.json.parseFromSliceLeaky(Value, a, raw, .{}), model);
    }
    fn fromValue(a: Allocator, value: Value, model: Bytes) !Input {
        var obj = value;
        if (obj != .object) return error.ExpectedRequestObject;
        for (obj.object.keys()) |key| {
            for ([_]Bytes{ "model", "messages", "tools", "tool_choice", "temperature", "top_p", "seed", "stream", "stream_options", "max_tokens", "max_completion_tokens", "n", "stop", "reasoning_effort" }) |allowed| {
                if (eq(u8, key, allowed)) break;
            } else return error.UnsupportedRequestField;
        }
        if (!eq(u8, try string(get(obj, "model")), model)) return error.ModelNotFound;
        const stream = try flag(get(obj, "stream"));
        const options = get(obj, "stream_options");
        if (options != .null and (!stream or options != .object or options.object.count() > 1 or (options.object.count() == 1 and !options.object.contains("include_usage")))) return error.InvalidStreamOptions;
        const n = get(obj, "n");
        if (n != .null and try positive(n) != 1) return error.OnlyOneChoiceSupported;
        const messages = get(obj, "messages");
        if (messages != .array or messages.array.items.len == 0) return error.ExpectedMessages;
        var images: std.ArrayList(Bytes) = .empty;
        var pending: std.StringHashMapUnmanaged(void) = .empty;
        for (messages.array.items) |*msg| {
            const role = try string(get(msg.*, "role"));
            const assistant = eq(u8, role, "assistant");
            const tool = eq(u8, role, "tool");
            if (!assistant and !tool and !eq(u8, role, "user") and !eq(u8, role, "system")) return error.UnsupportedRole;
            if (tool) {
                const id = try string(get(msg.*, "tool_call_id"));
                if (!pending.remove(id)) return error.UnknownToolCallId;
            } else if (pending.count() != 0) return error.MissingToolResult;
            const calls = get(msg.*, "tool_calls");
            if (calls != .null) {
                if (!assistant or calls != .array or calls.array.items.len == 0) return error.InvalidToolCalls;
                for (calls.array.items) |*call| {
                    const id = try string(get(call.*, "id"));
                    if (id.len == 0 or pending.contains(id)) return error.InvalidToolCallId;
                    try pending.put(a, id, {});
                    var f = try namedFunction(call.*);
                    const args = try std.json.parseFromSliceLeaky(Value, a, try string(get(f, "arguments")), .{});
                    if (args != .object) return error.ExpectedArgumentObject;
                    try f.object.put(a, "arguments", args);
                    try call.object.put(a, "function", f);
                }
            }
            const content = get(msg.*, "content");
            switch (content) {
                .string => {},
                .null => {
                    if (!assistant or calls == .null) return error.ExpectedContent;
                    try msg.object.put(a, "content", .{ .string = "" });
                },
                .array => {
                    var text: std.ArrayList(u8) = .empty;
                    var blocks = json.array(a);
                    const before = images.items.len;
                    for (content.array.items) |part| {
                        if (is(get(part, "type"), "text")) {
                            const item = try string(get(part, "text"));
                            try text.appendSlice(a, item);
                            try blocks.array.append(try json.object(a, .{ .type = "text", .text = item }));
                        } else if (is(get(part, "type"), "image_url") and eq(u8, role, "user")) {
                            const image = get(part, "image_url");
                            const detail = get(image, "detail");
                            if (detail != .null and !is(detail, "auto")) return error.UnsupportedImageDetail;
                            try images.append(a, try string(get(image, "url")));
                            try blocks.array.append(try json.object(a, .{ .type = "image" }));
                        } else return error.UnsupportedContentPart;
                    }
                    try msg.object.put(a, "content", if (before != images.items.len) blocks else json.str(text.items));
                },
                else => return error.ExpectedContent,
            }
        }
        if (pending.count() != 0) return error.MissingToolResult;
        const tools = get(obj, "tools");
        if (tools != .null) {
            if (tools != .array) return error.ExpectedTools;
            for (tools.array.items) |tool| {
                const f = try namedFunction(tool);
                const params = get(f, "parameters");
                if (params != .null and params != .object) return error.InvalidToolParameters;
            }
        }
        const choice = get(obj, "tool_choice");
        if (is(choice, "none")) {
            _ = obj.object.swapRemove("tools");
        } else if (choice != .null and !is(choice, "auto")) return error.UnsupportedToolChoice;
        const old = get(obj, "max_tokens");
        const new = get(obj, "max_completion_tokens");
        if (old != .null and new != .null) return error.ConflictingTokenLimits;
        const seed = get(obj, "seed");
        if (seed != .null and seed != .integer) return error.InvalidSeed;
        const stop = get(obj, "stop");
        var stops: std.ArrayList(Bytes) = .empty;
        switch (stop) {
            .null => {},
            .string => try stops.append(a, stop.string),
            .array => {
                if (stop.array.items.len > 4) return error.InvalidStopSequences;
                for (stop.array.items) |item| try stops.append(a, try string(item));
            },
            else => return error.InvalidStopSequences,
        }
        for (stops.items) |item| if (item.len == 0) return error.InvalidStopSequences;
        try obj.object.put(a, "add_generation_prompt", .{ .bool = true });
        try obj.object.put(a, "enable_thinking", .{ .bool = false });
        return .{ .images = images.items, .stops = stops.items, .context = obj, .stream = stream, .include_usage = try flag(get(options, "include_usage")), .limit = if (new != .null) try positive(new) else if (old != .null) try positive(old) else Engine.max_seq, .temperature = try number(get(obj, "temperature"), 1, 2), .top_p = try number(get(obj, "top_p"), 1, 1), .seed = if (seed == .integer) @bitCast(seed.integer) else 0 };
    }
};

fn jsonReply(req: *Request, a: Allocator, status: std.http.Status, obj: anytype) !void {
    try req.respond(try std.json.Stringify.valueAlloc(a, obj, .{}), .{ .status = status, .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} });
}
fn problem(req: *Request, a: Allocator, status: std.http.Status, msg: Bytes, anthropic: bool) !void {
    if (anthropic) return jsonReply(req, a, status, .{ .type = "error", .@"error" = .{ .message = msg, .type = switch (status) {
        .not_found => @as(Bytes, "not_found_error"),
        .payload_too_large => @as(Bytes, "request_too_large"),
        .internal_server_error => @as(Bytes, "api_error"),
        else => @as(Bytes, "invalid_request_error"),
    } } });
    try jsonReply(req, a, status, .{ .@"error" = .{ .message = msg, .type = if (status == .internal_server_error) @as(Bytes, "server_error") else @as(Bytes, "invalid_request_error"), .code = if (status == .not_found) @as(Bytes, "not_found") else @as(Bytes, @tagName(status)) } });
}
const WireCall = struct { id: Bytes, type: Bytes = "function", function: struct { name: Bytes, arguments: Bytes } };
fn wire(a: Allocator, c: houtou.chat_output.Call) !WireCall {
    return .{ .id = c.id, .function = .{ .name = c.function.name, .arguments = try std.json.Stringify.valueAlloc(a, c.function.arguments, .{}) } };
}
const Usage = struct { prompt_tokens: usize, completion_tokens: usize, total_tokens: usize };
// 保留可能跨 token 的停止串前缀，保证普通响应和 SSE 的可见文本相同。
fn stopBoundary(text: Bytes, stops: []const Bytes) struct { visible: usize, stop: bool, sequence: ?Bytes = null } {
    var match: usize = text.len;
    var hold: usize = 0;
    var sequence: ?Bytes = null;
    for (stops) |needle| {
        if (std.mem.indexOf(u8, text, needle)) |i| {
            if (i < match) {
                match = i;
                sequence = needle;
            }
        }
        var n = @min(text.len, needle.len - 1);
        while (n > hold) : (n -= 1) {
            if (std.mem.endsWith(u8, text, needle[0..n])) {
                hold = n;
                break;
            }
        }
    }
    return if (match < text.len) .{ .visible = match, .stop = true, .sequence = sequence } else .{ .visible = text.len - hold, .stop = false };
}
const Run = struct {
    arena: Allocator,
    model: Bytes,
    id: Bytes,
    created: i64,
    parser: houtou.chat_output.Parser,
    tok: *Tokenizer,
    body: ?*std.http.BodyWriter = null,
    stops: []const Bytes,
    response: ?*responses.Session = null,
    anthropic: ?*messages_api.Session = null,
    matched_stop: ?Bytes = null,
    sent: usize = 0,
    call_count: usize = 0,
    failure: ?anyerror = null,
    halt: bool = false,
    fn event(self: *Run, delta: anytype, reason: ?Bytes) !void {
        const w = &self.body.?.writer;
        try w.writeAll("data: ");
        try std.json.Stringify.value(.{ .id = self.id, .object = "chat.completion.chunk", .created = self.created, .model = self.model, .choices = .{.{ .index = 0, .delta = delta, .finish_reason = reason }} }, .{}, w);
        try w.writeAll("\n\n");
        try self.body.?.flush();
    }
    fn consume(ctx: ?*anyopaque, id: u32) void {
        const self: *Run = @ptrCast(@alignCast(ctx.?));
        self.push(id) catch |err| {
            self.failure = err;
            self.halt = true;
        };
    }
    fn push(self: *Run, id: u32) !void {
        try self.parser.feedToken(self.tok, id);
        const pending = self.parser.content.items[self.sent..];
        const boundary = stopBoundary(pending, self.stops);
        if (boundary.stop) {
            self.halt = true;
            self.matched_stop = boundary.sequence;
            self.parser.content.items.len = self.sent + boundary.visible;
        }
        const text = pending[0..boundary.visible];
        if (text.len != 0 and std.unicode.utf8ValidateSlice(text)) {
            if (self.anthropic) |m| try m.delta(text) else if (self.response) |r| try r.delta(text) else if (self.body != null) try self.event(.{ .content = text }, null);
            self.sent += text.len;
        }
        if ((self.anthropic != null or self.response != null or self.body != null) and self.call_count < self.parser.calls.items.len) {
            const parsed = self.parser.calls.items[self.call_count];
            if (self.anthropic) |m| {
                try m.call(parsed.id, parsed.function.name, parsed.function.arguments);
                self.call_count += 1;
                return;
            }
            const call = try wire(self.arena, parsed);
            if (self.response) |r| try r.call(call.id, call.function.name, call.function.arguments) else try self.event(.{ .tool_calls = .{.{ .index = self.call_count, .type = call.type, .id = call.id, .function = call.function }} }, null);
            self.call_count += 1;
        }
    }
};
const Service = struct {
    encoder: ?*vision.Encoder,
    tok: *Tokenizer,
    template: houtou.chat_template.Template,
    model: Bytes,
    io: Io,
    store: responses.Store = .{},
    fn handle(s: *Service, e: anytype, req: *Request, a: Allocator) !void {
        const target = req.head.target;
        const anthropic = eq(u8, target, "/v1/messages");
        const route_prefix = "/v1/responses/";
        if (std.mem.startsWith(u8, target, route_prefix)) {
            const key = target[route_prefix.len..];
            const result = s.store.response(key) orelse return problem(req, a, .not_found, "unknown response ID", anthropic);
            switch (req.head.method) {
                .GET => return req.respond(result, .{ .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }} }),
                .DELETE => {
                    _ = s.store.remove(key);
                    return jsonReply(req, a, .ok, .{ .id = key, .object = "response.deleted", .deleted = true });
                },
                else => return problem(req, a, .method_not_allowed, "expected GET or DELETE", anthropic),
            }
        }
        const is_response = eq(u8, target, "/v1/responses");
        if (!anthropic and !is_response and !eq(u8, target, "/v1/chat/completions")) return problem(req, a, .not_found, "unknown endpoint", anthropic);
        if (req.head.method != .POST) return problem(req, a, .method_not_allowed, "expected POST", anthropic);
        if (anthropic) {
            var headers = req.iterateHeaders();
            var version: ?Bytes = null;
            while (headers.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "anthropic-version")) version = h.value;
            }
            if (version == null or !eq(u8, version.?, "2023-06-01")) return problem(req, a, .bad_request, "expected anthropic-version: 2023-06-01", true);
        }
        const reader = try req.readerExpectContinue(&.{});
        const data = reader.allocRemaining(a, .limited(8 * 1024 * 1024)) catch |err| return problem(req, a, if (err == error.StreamTooLong) .payload_too_large else .bad_request, @errorName(err), anthropic);
        var anth: messages_api.Session = undefined;
        if (anthropic) anth = messages_api.Session.init(a, data) catch |err| return problem(req, a, .bad_request, @errorName(err), true);
        var session: responses.Session = undefined;
        if (is_response) session = responses.Session.init(a, &s.store, data) catch |err| return problem(req, a, if (err == error.ResponseNotFound) .not_found else .bad_request, @errorName(err), anthropic);
        const input = (if (anthropic) Input.fromValue(a, anth.chat, s.model) else if (is_response) Input.fromValue(a, session.chat, s.model) else Input.parse(a, data, s.model)) catch |err| return problem(req, a, if (err == error.ModelNotFound) .not_found else .bad_request, @errorName(err), anthropic);
        if (@TypeOf(e.*) == Engine and input.context.object.contains("reasoning_effort")) return problem(req, a, .bad_request, "UnsupportedRequestField", anthropic);
        var diag: houtou.chat_template.Diagnostic = .{};
        const parts = s.template.render(a, input.context, &diag) catch return problem(req, a, .bad_request, diag.message, anthropic);
        const ids = try s.tok.encodeParts(a, parts);
        const prepared = vision.prepare(a, s.encoder, ids, input.images, s.tok) catch |err| return problem(req, a, .bad_request, @errorName(err), anthropic);
        const prompt = prepared.ids;
        if (prompt.len == 0 or prompt.len >= (if (@TypeOf(e.*) == Engine) Engine.max_seq else e.limit)) return problem(req, a, .bad_request, "prompt exceeds model context", anthropic);
        var nonce: [16]u8 = undefined;
        s.io.random(&nonce);
        const id = try std.fmt.allocPrint(a, "{s}{x}", .{ if (anthropic) @as(Bytes, "msg_") else if (is_response) @as(Bytes, "resp_") else @as(Bytes, "chatcmpl-"), &nonce });
        e.sampler = houtou.engine.Sampler.init(.{ .temperature = input.temperature, .top_p = input.top_p, .seed = if (get(input.context, "seed") == .null) std.mem.readInt(u64, nonce[0..8], .little) else input.seed, .top_k = if (anthropic) anth.top_k else 0 });
        const prefix = try std.fmt.allocPrint(a, "{s}{x}", .{ if (anthropic) @as(Bytes, "toolu_") else @as(Bytes, "call_"), &nonce });
        var run: Run = .{ .stops = input.stops, .arena = a, .id = id, .model = s.model, .created = Io.Timestamp.now(s.io, .real).toSeconds(), .tok = s.tok, .parser = houtou.chat_output.Parser.init(a, if (@TypeOf(e.*) == Engine) .qwen35 else .inkling, get(input.context, "tools"), prefix, false) };
        if (is_response) {
            session.id = id;
            session.created = run.created;
            run.response = &session;
        }
        if (anthropic) {
            anth.id = id;
            anth.input_tokens = prompt.len;
            run.anthropic = &anth;
        }
        var body: std.http.BodyWriter = undefined;
        var buf: [4096]u8 = undefined;
        if (input.stream) {
            body = try req.respondStreaming(&buf, .{ .respond_options = .{ .keep_alive = false, .extra_headers = &.{ .{ .name = "content-type", .value = "text/event-stream" }, .{ .name = "cache-control", .value = "no-cache" } } } });
            run.body = &body;
            if (anthropic) try anth.start(&body) else if (is_response) try session.start(&body) else try run.event(.{ .role = "assistant", .content = "" }, null);
        }
        s.generate(e, req, a, input, prepared, &run) catch |err| {
            if (err == error.WriteFailed) return err;
            if (!input.stream) return problem(req, a, .internal_server_error, @errorName(err), anthropic);
            if (anthropic) {
                try anth.failed(@errorName(err));
                try body.end();
                return;
            }
            if (is_response) {
                try session.failed(@errorName(err));
                try body.end();
                return;
            }
            try body.writer.writeAll("data: ");
            try std.json.Stringify.value(.{ .@"error" = .{ .type = "server_error", .message = @errorName(err) } }, .{}, &body.writer);
            try body.writer.writeAll("\n\ndata: [DONE]\n\n");
            try body.end();
        };
    }
    fn generate(s: *Service, e: anytype, req: *Request, a: Allocator, input: Input, prepared: vision.Prompt, run: *Run) !void {
        const prompt = prepared.ids;
        const res = try e.generateRows(a, prompt, prepared.rows, prepared.next, input.limit, Run.consume, run, &run.halt);
        if (run.failure) |err| return err;
        const msg = try run.parser.finish(!res.hit_eos);
        const reason: Bytes = if (run.halt) "stop" else if (!res.hit_eos) "length" else if (msg.tool_calls.len > 0) "tool_calls" else "stop";
        const completion = res.tokens.len + @intFromBool(res.hit_eos);
        const usage: Usage = .{ .prompt_tokens = prompt.len, .completion_tokens = completion, .total_tokens = prompt.len + completion };
        if (run.anthropic) |m| {
            if (msg.content.len > run.sent) try m.delta(msg.content[run.sent..]);
            const result = try m.finish(!res.hit_eos, run.matched_stop, msg.tool_calls.len != 0, completion);
            if (run.body) |body| try body.end() else try jsonReply(req, a, .ok, result);
            return;
        }
        if (run.response) |r| {
            if (msg.content.len > run.sent) try r.delta(msg.content[run.sent..]);
            const result = try r.finish(eq(u8, reason, "length"), prompt.len, completion);
            if (run.body) |body| try body.end() else try jsonReply(req, a, .ok, result);
            return;
        }
        if (run.body) |body| {
            if (msg.content.len > run.sent) try run.event(.{ .content = msg.content[run.sent..] }, null);
            try run.event(@as(struct {}, .{}), reason);
            if (input.include_usage) {
                try body.writer.writeAll("data: ");
                try std.json.Stringify.value(.{ .id = run.id, .object = "chat.completion.chunk", .created = run.created, .model = s.model, .choices = [_]Value{}, .usage = usage }, .{}, &body.writer);
                try body.writer.writeAll("\n\n");
            }
            try body.writer.writeAll("data: [DONE]\n\n");
            try body.end();
            return;
        }
        const calls = try a.alloc(WireCall, msg.tool_calls.len);
        for (msg.tool_calls, calls) |c, *out| out.* = try wire(a, c);
        const message = .{ .role = "assistant", .content = if (msg.content.len == 0 and calls.len > 0) @as(?Bytes, null) else msg.content, .tool_calls = if (calls.len > 0) @as(?[]const WireCall, calls) else null };
        try jsonReply(req, a, .ok, .{ .id = run.id, .object = "chat.completion", .created = run.created, .model = s.model, .choices = .{.{ .index = 0, .message = message, .finish_reason = reason }}, .usage = usage });
    }
};

pub fn serve(a: Allocator, io: Io, e: anytype, tok: *Tokenizer, model: Bytes, host: Bytes, port: u16, encoder: ?*vision.Encoder) !void {
    var diag: houtou.chat_template.Diagnostic = .{};
    const template = try houtou.chat_template.Template.compile(a, e.g.getString("tokenizer.chat_template") orelse return error.MissingChatTemplate, &diag);
    var service: Service = .{ .encoder = encoder, .io = io, .tok = tok, .model = model, .template = template };
    defer service.store.deinit();
    const addr = try Io.net.IpAddress.parse(host, port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    std.debug.print("Serving {s} on {s}:{d}\n", .{ model, host, port });
    while (true) {
        const conn = try listener.accept(io);
        defer conn.close(io);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        var rb: [16384]u8 = undefined;
        var wb: [8192]u8 = undefined;
        var r = conn.reader(io, &rb);
        var w = conn.writer(io, &wb);
        var http = std.http.Server.init(&r.interface, &w.interface);
        var req = http.receiveHead() catch continue;
        service.handle(e, &req, arena.allocator()) catch |err| {
            if (err != error.WriteFailed) std.debug.print("HTTP: {s}\n", .{@errorName(err)});
        };
    }
}

test "停止串跨片段时保留前缀，命中后取第一个停止位置" {
    const stops = &[_]Bytes{ "杭州晴", "晴天" };
    try std.testing.expectEqual(@as(usize, 1), stopBoundary("A杭州", stops).visible);
    const match = stopBoundary("A杭州晴天", stops);
    try std.testing.expect(match.stop and match.visible == 1);
}

test "工具历史缺少配对结果或携带无效参数时返回请求错误" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectError(error.UnknownToolCallId, Input.parse(a,
        \\{"model":"q","messages":[{"role":"tool","tool_call_id":"missing","content":"ok"}]}
    , "q"));
    try std.testing.expectError(error.ExpectedArgumentObject, Input.parse(a,
        \\{"model":"q","messages":[{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"[]"}}]}]}
    , "q"));
}

test {
    _ = responses;
    _ = messages_api;
}
