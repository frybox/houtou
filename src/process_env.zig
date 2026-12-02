const std = @import("std");

/// 由程序入口注入；引擎和后端借用进程持有的环境变量。
pub var map: ?*const std.process.Environ.Map = null;

pub fn get(name: []const u8) ?[]const u8 {
    return (map orelse return null).get(name);
}
