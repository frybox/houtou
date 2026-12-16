//! AdamW 参数状态封装（FP32 主权重/一阶/二阶矩），底层调用 C 内核
//! `wk_host_adamw_f32`。第一步与 `tune/lora.zig` 一起验证训练最小闭环。

const std = @import("std");
const Allocator = std.mem.Allocator;
const host_ops = @import("../backends/cpu/host_ops.zig");

pub const Config = struct {
    lr: f32 = 2e-4,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.0,
};

pub const State = struct {
    alloc: Allocator,
    w: []f32,
    m: []f32,
    v: []f32,
    step_count: c_int = 0,
    cfg: Config,

    pub fn init(alloc: Allocator, n: usize, cfg: Config) !State {
        if (n == 0) return error.InvalidShape;
        const w = try alloc.alloc(f32, n);
        errdefer alloc.free(w);
        const m = try alloc.alloc(f32, n);
        errdefer alloc.free(m);
        const v = try alloc.alloc(f32, n);
        errdefer alloc.free(v);
        @memset(m, 0);
        @memset(v, 0);
        @memset(w, 0);
        return .{ .alloc = alloc, .w = w, .m = m, .v = v, .cfg = cfg };
    }

    pub fn deinit(self: *State) void {
        self.alloc.free(self.w);
        self.alloc.free(self.m);
        self.alloc.free(self.v);
        self.* = undefined;
    }

    /// 在一个梯度上执行一步 AdamW；`grad` 长度必须等于参数长度。
    pub fn step(self: *State, grad: []const f32) void {
        std.debug.assert(grad.len == self.w.len);
        if (grad.len == 0) return;
        self.step_count += 1;
        host_ops.wk_host_adamw_f32(
            self.w.ptr,
            grad.ptr,
            self.m.ptr,
            self.v.ptr,
            @intCast(grad.len),
            self.cfg.lr,
            self.cfg.beta1,
            self.cfg.beta2,
            self.cfg.eps,
            self.cfg.weight_decay,
            self.step_count,
        );
    }
};

test "AdamW State: 二次损失收敛" {
    const a = std.testing.allocator;
    const cfg = Config{ .lr = 0.1 };
    const target = [_]f32{ 1.5, -2.0, 0.75 };
    var st = try State.init(a, 3, cfg);
    defer st.deinit();
    var first: f32 = 0;
    var last: f32 = 0;
    for (0..200) |i| {
        var grad: [3]f32 = undefined;
        var loss: f32 = 0;
        for (0..3) |j| {
            const diff = st.w[j] - target[j];
            grad[j] = diff;
            loss += 0.5 * diff * diff;
        }
        if (i == 0) first = loss;
        last = loss;
        st.step(&grad);
    }
    try std.testing.expect(last < first * 1e-4);
}
