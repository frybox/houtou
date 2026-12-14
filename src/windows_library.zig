const std = @import("std");

extern "kernel32" fn LoadLibraryExW([*:0]const u16, ?*anyopaque, u32) callconv(.winapi) ?*anyopaque;
extern "kernel32" fn FreeLibrary(*anyopaque) callconv(.winapi) c_int;
extern "kernel32" fn GetProcAddress(*anyopaque, [*:0]const u8) callconv(.winapi) ?*anyopaque;

pub const Library = struct {
    handle: *anyopaque,

    pub fn open(path: []const u8) error{LibraryNotFound}!Library {
        const wide = std.unicode.wtf8ToWtf16LeAllocZ(std.heap.page_allocator, path) catch return error.LibraryNotFound;
        defer std.heap.page_allocator.free(wide);
        // 搜索程序目录、已注册的 DLL 目录和 System32，避免从模型工作目录加载 DLL。
        const load_library_search_default_dirs = 0x1000;
        return .{ .handle = LoadLibraryExW(wide.ptr, null, load_library_search_default_dirs) orelse return error.LibraryNotFound };
    }

    pub fn close(lib: *Library) void {
        _ = FreeLibrary(lib.handle);
    }

    pub fn lookup(lib: *const Library, comptime T: type, name: [:0]const u8) ?T {
        const ptr = GetProcAddress(lib.handle, name.ptr) orelse return null;
        return @ptrCast(@alignCast(ptr));
    }
};
