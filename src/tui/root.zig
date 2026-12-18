//! TUI 模块入口：供 CLI 与单元测试统一引用。
pub const width = @import("width.zig");
pub const grid = @import("grid.zig");
pub const input = @import("input.zig");
pub const render = @import("render.zig");

test {
    _ = width;
    _ = grid;
    _ = input;
    _ = render;
}
