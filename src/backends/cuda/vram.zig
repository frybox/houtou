const std = @import("std");

extern fn cudaMalloc(*?[*]u8, usize) c_int;
extern fn cudaFree(?[*]u8) c_int;
extern fn cudaGetLastError() c_int;
extern fn cudaMemGetInfo(*usize, *usize) c_int;

pub const Budget = struct {
    // 给 CUDA context、库内部区间和驱动分配粒度预留空间。
    pub const runtime_reserve: usize = 512 << 20;
    limit: usize,
    used: usize = 0,

    fn remaining(b: *const Budget) usize {
        return b.limit -| runtime_reserve -| b.used;
    }
};

pub fn available(budget: ?*const Budget) usize {
    var device_free: usize = 0;
    var total: usize = 0;
    if (cudaMemGetInfo(&device_free, &total) != 0) return 0;
    return if (budget) |b| @min(device_free, b.remaining()) else device_free;
}

pub fn alloc(budget: ?*Budget, bytes: usize) ![]u8 {
    const cost = std.mem.alignForward(usize, @max(bytes, 1), 256);
    if (budget) |b| {
        if (cost > b.remaining()) return error.VramLimitExceeded;
    }
    var ptr: ?[*]u8 = null;
    const rc = cudaMalloc(&ptr, @max(bytes, 1));
    if (rc != 0) {
        _ = cudaGetLastError();
        return if (rc == 2) error.CudaOutOfMemory else error.CudaAllocationFailed;
    }
    if (budget) |b| b.used += cost;
    return ptr.?[0..bytes];
}

pub fn free(budget: ?*Budget, memory: []u8) void {
    if (cudaFree(memory.ptr) == 0) {
        if (budget) |b| b.used -= std.mem.alignForward(usize, @max(memory.len, 1), 256);
    }
}

test "显存预算拒绝越界分配，释放后可重新使用额度" {
    if (!@import("build_options").cuda_linked) return;
    var budget: Budget = .{ .limit = Budget.runtime_reserve + 512 };
    {
        const first = try alloc(&budget, 100);
        defer free(&budget, first);
        try std.testing.expectEqual(@as(usize, 256), budget.used);
        try std.testing.expectError(error.VramLimitExceeded, alloc(&budget, 257));
    }
    {
        const second = try alloc(&budget, 257);
        defer free(&budget, second);
        try std.testing.expectEqual(@as(usize, 512), budget.used);
    }
    try std.testing.expectEqual(@as(usize, 0), budget.used);
}
