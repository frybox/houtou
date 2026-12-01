const std = @import("std");
const Allocator = std.mem.Allocator;
const Bytes = []const u8;
const Value = std.json.Value;
const eq = std.mem.eql;

pub fn str(s: Bytes) Value {
    return .{ .string = s };
}
pub fn array(a: Allocator) Value {
    return .{ .array = std.json.Array.init(a) };
}
pub fn object(a: Allocator, fields: anytype) !Value {
    var obj = Value{ .object = .empty };
    inline for (@typeInfo(@TypeOf(fields)).@"struct".field_names) |key| {
        const x = @field(fields, key);
        const v: Value = if (@TypeOf(x) == Value) x else switch (@typeInfo(@TypeOf(x))) {
            .int, .comptime_int => .{ .integer = @intCast(x) },
            .bool => .{ .bool = x },
            .null => .null,
            else => str(x),
        };
        try obj.object.put(a, key, v);
    }
    return obj;
}
pub fn get(obj: Value, key: Bytes) Value {
    return if (obj == .object) obj.object.get(key) orelse .null else .null;
}
pub fn string(v: Value) !Bytes {
    if (v != .string) return error.ExpectedString;
    return v.string;
}
pub fn is(v: Value, s: Bytes) bool {
    return v == .string and eq(u8, v.string, s);
}
