const std = @import("std");
const windows = @import("builtin").os.tag == .windows;
const Library = if (windows) @import("../windows_library.zig").Library else std.DynLib;

// 编解码器只在启用视觉时加载；借用的像素在 loader 释放前有效。
const Handle = *anyopaque;
const Callback = *const fn (Handle, c_int, c_int, *Limit) callconv(.c) void;
const Api = struct {
    gdk_pixbuf_loader_new_with_type: *const fn ([*:0]const u8, ?*Handle) callconv(.c) ?Handle,
    gdk_pixbuf_loader_write: *const fn (Handle, [*]const u8, usize, ?*Handle) callconv(.c) c_int,
    gdk_pixbuf_loader_close: *const fn (Handle, ?*Handle) callconv(.c) c_int,
    gdk_pixbuf_loader_get_pixbuf: *const fn (Handle) callconv(.c) ?Handle,
    gdk_pixbuf_loader_set_size: *const fn (Handle, c_int, c_int) callconv(.c) void,
    gdk_pixbuf_get_width: *const fn (Handle) callconv(.c) c_int,
    gdk_pixbuf_get_height: *const fn (Handle) callconv(.c) c_int,
    gdk_pixbuf_get_rowstride: *const fn (Handle) callconv(.c) c_int,
    gdk_pixbuf_get_n_channels: *const fn (Handle) callconv(.c) c_int,
    gdk_pixbuf_read_pixels: *const fn (Handle) callconv(.c) [*]const u8,
    g_object_unref: *const fn (Handle) callconv(.c) void,
    g_signal_connect_data: *const fn (Handle, [*:0]const u8, Callback, *Limit, ?Handle, c_int) callconv(.c) c_ulong,
};
const Limit = struct { api: *const Api, exceeded: bool = false };
fn checkSize(loader: Handle, w: c_int, h: c_int, limit: *Limit) callconv(.c) void {
    if (w <= 0 or h <= 0 or w > 8192 or h > 8192 or @as(i64, w) * h > 16_000_000) {
        limit.exceeded = true;
        limit.api.gdk_pixbuf_loader_set_size(loader, 1, 1);
    }
}
pub const Decoder = struct {
    lib: Library,
    api: Api,
    pub fn init() !Decoder {
        const filename = if (windows) "libgdk_pixbuf-2.0-0.dll" else "libgdk_pixbuf-2.0.so.0";
        var lib = Library.open(filename) catch return error.ImageCodecUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        inline for (@typeInfo(Api).@"struct".field_names) |name| @field(api, name) = lib.lookup(@TypeOf(@field(api, name)), name) orelse return error.ImageCodecUnavailable;
        return .{ .lib = lib, .api = api };
    }
    pub fn decode(self: *const Decoder, data: []const u8) !Image {
        const api = &self.api;
        const kind: [:0]const u8 = if (std.mem.startsWith(u8, data, "\x89PNG\r\n\x1a\n")) "png" else if (std.mem.startsWith(u8, data, "\xff\xd8\xff")) "jpeg" else return error.InvalidImageSignature;
        const loader = api.gdk_pixbuf_loader_new_with_type(kind, null) orelse return error.ImageCodecUnavailable;
        errdefer api.g_object_unref(loader);
        var limit = Limit{ .api = api };
        _ = api.g_signal_connect_data(loader, "size-prepared", checkSize, &limit, null, 0);
        const written = api.gdk_pixbuf_loader_write(loader, data.ptr, data.len, null);
        const closed = api.gdk_pixbuf_loader_close(loader, null);
        if (written == 0 or closed == 0 or limit.exceeded) return error.InvalidImage;
        const pix = api.gdk_pixbuf_loader_get_pixbuf(loader) orelse return error.InvalidImage;
        return .{ .loader = loader, .api = api, .w = api.gdk_pixbuf_get_width(pix), .h = api.gdk_pixbuf_get_height(pix), .channels = api.gdk_pixbuf_get_n_channels(pix), .stride = api.gdk_pixbuf_get_rowstride(pix), .pixels = api.gdk_pixbuf_read_pixels(pix) };
    }
};
pub const Image = struct {
    loader: Handle,
    api: *const Api,
    w: c_int,
    h: c_int,
    channels: c_int,
    stride: c_int,
    pixels: [*]const u8,
    pub fn deinit(self: Image) void {
        self.api.g_object_unref(self.loader);
    }
};
