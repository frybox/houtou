//! Runtime (dlopen) binding to the CUDA runtime library.
//!
//! Why dlopen instead of `-lcudart`: the same `zig-out/bin/qwen35` binary must
//! run on hosts with no CUDA install at all, where `--backend cpu` is the only
//! usable mode.  A link-time DT_NEEDED on libcudart.so would turn "no GPU" into
//! a dynamic-loader failure before `main` even parses `--backend`.
//!
//! libcudart is the *only* library still opened at run time.  The CUDA kernels
//! (`src/backends/cuda/kernels/*.cu`) are ordinary objects linked into the executable;
//! `src/backends/cuda/backend.zig` reaches them through plain `extern` declarations, so
//! nothing here has to resolve `wk_launch_*` -- there is no kernel `.so` and no
//! dynamic symbol lookup for them.  The `-Dcuda=true` build adds the objects
//! (and their cudart import library); a plain CPU build does not, and this
//! module is then simply never called.
//!
//! Every cudart entry point used by the backend is a function pointer resolved
//! with `dlsym`.  A missing symbol is collected in `missing` and reported by the
//! caller as a load error naming the symbol, never as a panic.
//!
//! Library search order (first hit wins), mirroring what the CUDA toolkit
//! itself does so a plain `nvcc` install works without LD_LIBRARY_PATH:
//!   1. $WUKONG_CUDART (explicit path; also the hook used to test the
//!      "no libcudart" error path by pointing it at a nonexistent file)
//!   2. "libcudart.so" / "libcudart.so.13" / ... through the dynamic loader
//!   3. $CUDA_HOME/lib64/libcudart.so*, /usr/local/cuda*/lib64/libcudart.so*,
//!      $HOME/cuda*/lib64/libcudart.so*
//!   4. the directory containing nvcc, if it is on PATH and its ../lib64 has
//!      a libcudart (this machine's layout: ~/cuda13/bin/nvcc for both tools)

const std = @import("std");
const builtin = @import("builtin");
const windows = builtin.os.tag == .windows;
const WindowsLibrary = @import("../../windows_library.zig").Library;

/// Numeric mirrors of the cudart enums the backend reads.  Kept numeric so no
/// cuda_runtime_api.h is needed on the Zig side (and so the ABI stays whatever
/// the library we dlopen actually implements).
pub const cudaSuccess: c_int = 0;

/// Mirrors `cudaDeviceProp`.  Only the fields this backend reads are named; the
/// padding is sized so that every one of them lands on its real offset, because
/// the struct is filled by the **installed** runtime, not by a header we
/// control.
///
/// Verified against CUDA 13's `driver_types.h` (`sizeof == 1008`; the same
/// numbers hold for CUDA 11/12).
///
/// The previous definition here was 784 bytes with `totalGlobalMem` at 256 and
/// `major`/`minor` at 272/276 -- 32 bytes short of the first field and 88 bytes
/// short of the compute capability.  Reading those made `cc()` cast garbage
/// into a u32 (`@intCast` panics in Debug; in ReleaseFast it yields a value
/// that passes or fails the `min_cc` check at random), so the layout is
/// corrected to the truth instead of papered over with a bigger `_pad`:
///
///     +0    name[256]
///     +256  uuid[16]                 <- the 32-byte gap the old layout missed
///     +272  luid[8]
///     +280  luidDeviceNodeMask (4) + 4 bytes padding to 8-byte alignment
///     +288  totalGlobalMem (size_t)
///     +296  sharedMemPerBlock (size_t)
///     +304  regsPerBlock, warpSize (int, int)
///     +312  memPitch (size_t)
///     +320  maxThreadsPerBlock (int)
///     +324  maxThreadsDim[3] (12)
///     +336  maxGridSize[3] (12)
///     +348  clockRate (int)
///     +352  totalConstMem (size_t)
///     +360  major (int)
///     +364  minor (int)
///     +368  textureAlignment, texturePitchAlignment (size_t, size_t)
///     +384  deviceOverlap (int)
///     +388  multiProcessorCount (int)
///
/// The tail is padded to the true 1008 bytes so that a caller which ever copies
/// the struct by value cannot read past what the runtime wrote.
pub const DeviceProp = extern struct {
    name: [256]u8,
    uuid: [16]u8,
    luid: [8]u8,
    luid_device_node_mask: u32,
    _pad0: u32,
    total_global_mem: usize,
    shared_mem_per_block: usize,
    _pad1: [8]u8, // regsPerBlock, warpSize
    mem_pitch: usize,
    _pad2: [28]u8, // maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3], clockRate
    total_const_mem: usize,
    major: c_int,
    minor: c_int,
    _pad3: [16]u8, // textureAlignment, texturePitchAlignment
    device_overlap: c_int,
    multi_processor_count: c_int,
    _pad_tail: [1008 - 392]u8,

    comptime {
        // A wrong offset here is silent garbage, not a compile error, so pin the
        // three fields the backend actually reads.
        std.debug.assert(@offsetOf(DeviceProp, "name") == 0);
        std.debug.assert(@offsetOf(DeviceProp, "total_global_mem") == 288);
        std.debug.assert(@offsetOf(DeviceProp, "major") == 360);
        std.debug.assert(@offsetOf(DeviceProp, "minor") == 364);
        std.debug.assert(@offsetOf(DeviceProp, "multi_processor_count") == 388);
        std.debug.assert(@sizeOf(DeviceProp) == 1008);
    }

    pub fn cc(self: DeviceProp) u32 {
        return @as(u32, @intCast(self.major)) * 10 + @as(u32, @intCast(self.minor));
    }
    pub fn nameSlice(self: DeviceProp) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }
};

/// `cudaMemcpyKind`
pub const MemcpyHostToDevice: c_int = 1;
pub const MemcpyDeviceToHost: c_int = 2;

/// `cudaStreamCreate`'s flags.  `NonBlocking` means "does not implicitly
/// synchronise with the legacy default stream", which is what the graph's
/// capture/replay stream must be: a blocking stream would make every graph
/// replay wait on the default stream's previous work (the argmax copy), and the
/// capture itself is refused on a stream that has such a relationship.
pub const StreamNonBlocking: c_uint = 0x1;
/// `cudaEventDisableTiming`.  The decode graph's ordering event has no use for
/// timestamps, and without the flag every record costs a clock read.
pub const EventDisableTiming: c_uint = 0x2;
/// `cudaHostAllocMapped`: the host block can be reached by a device pointer
/// (`HostGetDevicePointer`), so a kernel reads and writes host memory directly
/// and no copy is needed in either direction.  Requires
/// `cudaDevAttrCanMapHostMemory` (compute capability >= 1.1).
pub const HostAllocMapped: c_uint = 0x2;

/// `cudaStreamCaptureMode`.  `Global` is the most restrictive mode: it refuses/// *any* unsafe call (a legacy-default-stream launch, a synchronous memcpy, a
/// stream sync) for the whole process while the capture is open, not just for
/// the capturing thread.  That is exactly the check we want -- a single
/// `cudaMemcpy` leaking into the capture is the failure mode that would
/// otherwise produce a graph which silently replays a stale copy.
pub const StreamCaptureModeGlobal: c_int = 0;
/// Captures only work the *current thread* submits.  Stricter than `Global`,
/// which pulls in every stream of every thread (`cudaStreamCaptureModeGlobal`)
/// and therefore drags unrelated host work into the graph.
pub const StreamCaptureModeThreadLocal: c_int = 1;

/// `cudaGraphNodeType`.  Only the two the backend discriminates are named.
pub const GraphNodeTypeKernel: c_int = 0;
pub const GraphNodeTypeMemcpy: c_int = 1;
pub const GraphNodeTypeMemset: c_int = 2;

/// `cudaKernelNodeParams` (driver_types.h, `struct __device_builtin__`).
///
/// Declared because `cudaGraphExecKernelNodeSetParams` takes it by pointer and
/// we must build one ourselves to retarget a captured node's arguments.  The
/// layout is the header's exactly: `func`, `gridDim`, `blockDim`,
/// `sharedMemBytes`, `kernelParams`, `extra`.  `dim3` is three `unsigned int`
/// (12 bytes), so `blockDim` starts at offset 20 -- the struct is *not*
/// naturally aligned and gets no trailing padding assumptions beyond size 40.
///
/// `kernelParams` is an array of `nargs` pointers, each pointing at that
/// argument's value; `extra` is the flat "extra" buffer encoding (unused here,
/// always null).  Which of the two the runtime stored for a captured node is
/// not observable, so `cudaGraphKernelNodeGetParams` may hand back an `extra`
/// blob instead of a `kernelParams` array -- see `graph.zig`-side notes in
/// backend_cuda.zig for how that is handled (we rebuild rather than mutate).
pub const KernelNodeParams = extern struct {
    func: ?*anyopaque,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    kernel_params: ?*?*anyopaque,
    extra: ?*?*anyopaque,

    comptime {
        // Field order here decides whether the runtime reads a sane grid/block
        // or garbage; the kernel would then launch with a nonsense geometry and
        // the only symptom would be wrong numbers.  Pin the layout.
        std.debug.assert(@offsetOf(KernelNodeParams, "func") == 0);
        std.debug.assert(@offsetOf(KernelNodeParams, "grid_dim_x") == 8);
        std.debug.assert(@offsetOf(KernelNodeParams, "block_dim_x") == 20);
        std.debug.assert(@offsetOf(KernelNodeParams, "shared_mem_bytes") == 32);
        std.debug.assert(@offsetOf(KernelNodeParams, "kernel_params") == 40);
        std.debug.assert(@offsetOf(KernelNodeParams, "extra") == 48);
        std.debug.assert(@sizeOf(KernelNodeParams) == 56);
    }
};

pub const getenv = @import("../../process_env.zig").get;

/// Minimum compute capability the kernels in src/backends/cuda/kernels are built for.
/// `-arch=sm_89` bakes sm_89 SASS into the object; a pre-8.9 device would fall
/// back to PTX JIT (or fail), so the backend checks explicitly instead of
/// silently running a mismatched binary.
pub const min_cc: u32 = if (@import("build_options").cuda_turing) 75 else 89;

const dl = struct {
    extern fn dlopen(path: ?[*:0]const u8, mode: if (windows) c_int else std.c.RTLD) ?*anyopaque;
    extern fn dlsym(handle: ?*anyopaque, sym: [*:0]const u8) ?*anyopaque;
    extern fn dlclose(handle: ?*anyopaque) c_int;
    extern fn dlerror() ?[*:0]u8;
};

/// RTLD_GLOBAL keeps cudart's symbols visible to any object that was linked
/// against its import library (`libcudart_static`-style stubs in the CUDA
/// objects, resolved through the global scope).  RTLD_NOW resolves everything up
/// front so a broken library fails at open time, not mid-run.
const rtld_global_now = if (windows) {} else std.c.RTLD{ .GLOBAL = true, .NOW = true };

pub const Lib = struct {
    handle: ?*anyopaque,

    // --- driver-ish / device management -------------------------------------
    GetDeviceCount: *const fn (*c_int) callconv(.c) c_int,
    GetDeviceProperties: *const fn (*DeviceProp, c_int) callconv(.c) c_int,
    SetDevice: *const fn (c_int) callconv(.c) c_int,
    GetLastError: *const fn () callconv(.c) c_int,
    GetErrorString: *const fn (c_int) callconv(.c) [*:0]const u8,
    GetErrorName: *const fn (c_int) callconv(.c) [*:0]const u8,

    // --- memory --------------------------------------------------------------
    Malloc: *const fn (*?*anyopaque, usize) callconv(.c) c_int,
    Free: *const fn (?*anyopaque) callconv(.c) c_int,
    Memcpy: *const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) c_int,
    /// `cudaMemcpyAsync` with a `null` stream: same stream as every kernel the
    /// backend launches (the default one), so ordering is unchanged -- but for a
    /// *pinned* host buffer the runtime enqueues a DMA and returns instead of
    /// copying through a staging buffer.  See the argmax path for what that buys.
    /// Pinned (page-locked) host memory.  A DMA can only target pinned memory;
    /// without it even `cudaMemcpyAsync` silently takes the staged path, which is
    /// why the two are always used together here.
    HostAlloc: *const fn (*?*anyopaque, usize, u32) callconv(.c) c_int,
    /// Device-side address of a `HostAlloc` region allocated with
    /// `cudaHostAllocMapped`.  This is what makes a "per-token scalar" free:
    /// the CPU stores it and the kernel reads it through the same physical
    /// page, so neither a copy nor a graph retarget is needed.
    HostGetDevicePointer: *const fn (*?*anyopaque, ?*anyopaque, u32) callconv(.c) c_int,
    FreeHost: *const fn (?*anyopaque) callconv(.c) c_int,
    MemcpyAsync: *const fn (?*anyopaque, ?*const anyopaque, usize, c_int, ?*anyopaque) callconv(.c) c_int,
    /// Device-side `memset`.  Needed so the error paths of the numeric slots can
    /// zero a device result without staging it through the host.
    Memset: *const fn (?*anyopaque, c_int, usize) callconv(.c) c_int,
    MemGetInfo: *const fn (*usize, *usize) callconv(.c) c_int,
    /// Blocking on the default stream; device synchronize is the cheapest way
    /// to make an async launch error observable before we read results back.
    DeviceSynchronize: *const fn () callconv(.c) c_int,

    // --- streams -------------------------------------------------------------
    /// Kept for future overlap; today the backend uses the default stream and
    /// only needs the type to pass `null` through the launcher ABI.
    StreamCreate: *const fn (*?*anyopaque) callconv(.c) c_int,
    /// The flags-taking variant.  Used by the decode-graph path, which needs
    /// `StreamNonBlocking`; the plain `StreamCreate` cannot express that.
    StreamCreateWithFlags: *const fn (*?*anyopaque, c_uint) callconv(.c) c_int,
    StreamDestroy: *const fn (?*anyopaque) callconv(.c) c_int,
    StreamSynchronize: *const fn (?*anyopaque) callconv(.c) c_int,

    // --- events --------------------------------------------------------------
    /// `$WUKONG_PROF`-only GPU-side timing.  An event timestamps a point in a
    /// stream, so `ElapsedTime(begin, end)` measures what the device actually
    /// executed between two records -- the number `durNs()` cannot give, because
    /// that one is host wall clock wrapped around an *asynchronous* launch.
    ///
    /// Bound unconditionally (a missing symbol is a load error, and every CUDA
    /// runtime since 2.0 has these); nothing calls them unless `$WUKONG_PROF`
    /// is set, so the default path creates no event and synchronizes nothing.
    EventCreate: *const fn (*?*anyopaque, u32) callconv(.c) c_int,
    EventDestroy: *const fn (?*anyopaque) callconv(.c) c_int,
    EventRecord: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) c_int,
    EventSynchronize: *const fn (?*anyopaque) callconv(.c) c_int,
    /// `cudaEventQuery`: success when `b` has completed, `cudaErrorNotReady`
    /// otherwise.  Needed by the profiler to read an interval WITHOUT blocking
    /// the host: `cudaEventSynchronize` in that position serialises the stream
    /// against the host every call, which on the 525-token prefill costs 41% of
    /// throughput (436 -> 309 tok/s) -- i.e. it does not measure the real run.
    EventQuery: *const fn (?*anyopaque) callconv(.c) c_int,
    /// Makes a stream wait for an event.  The decode-graph stream is
    /// non-blocking, so it has NO implicit ordering against the legacy default
    /// stream -- the graph would otherwise start before the embedding lookup
    /// that fills its input, i.e. read last token's activations.
    StreamWaitEvent: *const fn (?*anyopaque, ?*anyopaque, c_uint) callconv(.c) c_int,
    /// `ms` is `float` in the C API; `cudaEventDefault` timing is the default so
    /// elapsed time has ~0.5 microsecond resolution.
    EventElapsedTime: *const fn (*f32, ?*anyopaque, ?*anyopaque) callconv(.c) c_int,

    // --- CUDA graphs ---------------------------------------------------------
    //
    // Used only by the decode-time graph path in backend_cuda.zig, and only
    // when `$WUKONG_CUDA_GRAPH` is not 0.  All of them are CUDA-10-era symbols
    // except `GraphExecKernelNodeSetParams` (10.0) and `GraphInstantiate`
    // (`flags` replaced the three legacy out-params in 12.0), so a runtime
    // older than that simply fails the load with a named symbol instead of
    // crashing -- the backend then runs the direct-launch path.
    StreamBeginCapture: *const fn (?*anyopaque, c_int) callconv(.c) c_int,
    /// Hands back the captured graph *and* the error node on failure, which is
    /// what makes "capture went wrong, tell me where" possible without a
    /// follow-up `cudaGetLastError` that a concurrent thread could steal.
    StreamEndCapture: *const fn (?*anyopaque, *?*anyopaque) callconv(.c) c_int,
    /// `cudaStreamGetCaptureInfo`: (stream, *status, *id, **graph, **nodes,
    /// *count).  Kept only as a debug hook; dyn-loading it with the wrong
    /// prototype is a segfault, not a compile error (measured 2026-11).
    StreamGetCaptureInfo: *const fn (?*anyopaque, *c_int, *usize, *?*anyopaque, *?*anyopaque, *usize) callconv(.c) c_int,
    GraphInstantiate: *const fn (*?*anyopaque, ?*anyopaque, c_ulonglong) callconv(.c) c_int,
    GraphLaunch: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) c_int,
    GraphDestroy: *const fn (?*anyopaque) callconv(.c) c_int,
    GraphExecDestroy: *const fn (?*anyopaque) callconv(.c) c_int,
    GraphUpload: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) c_int,
    /// The captured node list.  The order is documented as unspecified, so the
    /// backend never infers a node's identity from its position -- see the
    /// `graphRebind` machinery in backend_cuda.zig.
    GraphGetNodes: *const fn (?*anyopaque, ?[*]?*anyopaque, *usize) callconv(.c) c_int,
    GraphNodeGetType: *const fn (?*anyopaque, *c_int) callconv(.c) c_int,
    /// The dependency direction that matters for ordering: `deps[i]` must finish
    /// before the node does.  Used instead of `cudaGraphGetEdges`, which returns
    /// `cudaErrorNotPermitted` for a graph produced by stream capture (measured
    /// 2026-11), so the edge list of a captured graph cannot be read at all.
    GraphNodeGetDependencies: *const fn (?*anyopaque, ?[*]?*anyopaque, *usize) callconv(.c) c_int,
    /// Reads an edge list from a graph.  Kept for completeness only: it returns
    /// `cudaErrorNotPermitted` on a stream-captured graph, which is why
    /// `graphCaptureOrder` in backend_cuda.zig reconstructs the order instead.
    GraphGetEdges: *const fn (?*anyopaque, ?[*]?*anyopaque, ?[*]?*anyopaque, [*]usize, usize) callconv(.c) c_int,
    GraphClone: *const fn (*?*anyopaque, ?*anyopaque) callconv(.c) c_int,
    /// An empty graph, which `graphCaptureOrder` fills with the recorded nodes in
    /// execution order; nothing else creates one.
    GraphCreate: *const fn (*?*anyopaque, c_uint) callconv(.c) c_int,
    /// Copies an EXISTING node (by handle, from another graph) into `graph`,
    /// with the given dependencies.  This is how `graphCaptureOrder` re-lays the
    /// recorded nodes out in execution order without rebuilding their params.
    GraphAddNode: *const fn (*?*anyopaque, ?*anyopaque, ?*const anyopaque, [*]const ?*anyopaque, usize) callconv(.c) c_int,
    /// Adds a kernel node to an EXISTING graph (the clone of the recorded one),
    /// which is how `graphCaptureOrder` builds its throw-away probes; nothing
    /// else creates graph nodes by hand.
    GraphAddKernelNode: *const fn (*?*anyopaque, ?*anyopaque, ?[*]?*anyopaque, usize, *const KernelNodeParams) callconv(.c) c_int,
    /// Appends nodes to the set the stream is capturing into (`ADD_ONLY`), i.e.
    /// "these depend on whatever the stream captured last".
    /// (stream, nodes, edgeData, count, flags).  The signature grew an
    /// `edgeData` argument in CUDA 12; passing the 11.x shape dyn-loaded against
    /// a 13.x runtime segfaults on the first call (measured 2026-11).
    StreamUpdateCaptureDependencies: *const fn (?*anyopaque, ?[*]?*anyopaque, ?*const anyopaque, usize, c_uint) callconv(.c) c_int,
    GraphKernelNodeGetParams: *const fn (?*anyopaque, *KernelNodeParams) callconv(.c) c_int,
    GraphExecKernelNodeSetParams: *const fn (?*anyopaque, ?*anyopaque, *const KernelNodeParams) callconv(.c) c_int,

    /// Close the library handle (process exit would do it too; explicit is
    /// better for leak checkers).
    pub fn close(self: *Lib) void {
        const handle = self.handle orelse return;
        if (windows) {
            var lib: WindowsLibrary = .{ .handle = handle };
            lib.close();
        } else {
            _ = dl.dlclose(handle);
        }
        self.handle = null;
    }

    pub fn errName(self: Lib, code: c_int) [*:0]const u8 {
        return self.GetErrorName(code);
    }
    pub fn errStr(self: Lib, code: c_int) [*:0]const u8 {
        return self.GetErrorString(code);
    }
};

/// `cudaStreamCaptureModeSequential`: plain stream order IS the dependency
/// order, which is what `graphCaptureOrder` in backend_cuda.zig relies on.
pub const capture_mode_sequential: c_int = 1;
/// `cudaStreamCaptureModeRelaxed`: the capture may be violated by other threads,
/// which is what `cudaStreamUpdateCaptureDependencies` requires (a strict-mode
/// capture rejects it with `cudaErrorStreamCaptureUnsupported`).
pub const capture_mode_relaxed: c_int = 2;
/// `cudaStreamAddCaptureDependencies`: ADD_ONLY instead of REPLACE.
pub const stream_add_only: c_uint = 1;

pub const OpenError = error{
    LibraryNotFound,
    MissingSymbol,
    NoDevice,
    ComputeCapabilityTooLow,
    OutOfMemory,
};

/// A validated, usable CUDA device plus the resolved runtime entry points.
pub const Open = struct {
    /// 该句柄绑定的 CUDA 设备序号（`openOn` 指定）。
    device: c_int = 0,
    lib: Lib,
    /// Device name, NUL-trimmed.  Stored inline so it does not alias the
    /// missing-symbol accumulator buffer.
    name_buf: [256]u8 = undefined,
    name_len: usize = 0,
    cc: u32,
    free_bytes: usize,
    total_bytes: usize,
    /// Comma-separated unresolved symbol names; empty when every bind worked.
    missing_buf: [512]u8 = undefined,
    missing_len: usize = 0,

    pub fn devName(self: *const Open) []const u8 {
        return self.name_buf[0..self.name_len];
    }
    pub fn missing(self: *const Open) []const u8 {
        return self.missing_buf[0..self.missing_len];
    }
};

/// Try each candidate in order, then validate a usable device.
///
/// On failure the returned error is precise (`LibraryNotFound` vs
/// `MissingSymbol` vs `ComputeCapabilityTooLow` ...) and, for the missing-symbol
/// case, `out.missing` holds the names.  `out` is written even when an error is
/// returned so the caller can quote the partially-filled fields.
pub fn open(out: *Open, want_bytes: usize) OpenError!void {
    return openOn(out, 0, want_bytes);
}

/// 与 `open` 相同，但绑定到指定设备（多卡流水线每张卡一个后端句柄）。
pub fn openOn(out: *Open, device: c_int, want_bytes: usize) OpenError!void {
    out.* = .{
        .device = device,
        .lib = undefined,
        .cc = 0,
        .free_bytes = 0,
        .total_bytes = 0,
    };

    out.lib.handle = try loadLibrary();

    var miss_len: usize = 0;
    const mbuf: *[512]u8 = &out.missing_buf;
    const bind = struct {
        fn f(l: *Lib, comptime T: type, comptime sym: [:0]const u8, miss: *[512]u8, len: *usize) ?T {
            if (windows) {
                const lib: WindowsLibrary = .{ .handle = l.handle.? };
                if (lib.lookup(T, sym)) |p| return p;
            } else if (dl.dlsym(l.handle, sym.ptr)) |p| {
                return @ptrCast(@alignCast(p));
            }
            const rest = miss[len.*..];
            if (rest.len > sym.len + 1) {
                @memcpy(rest[0..sym.len], sym);
                rest[sym.len] = ',';
                len.* += sym.len + 1;
            }
            return null;
        }
    }.f;

    const L = &out.lib;
    L.GetDeviceCount = bind(&out.lib, *const fn (*c_int) callconv(.c) c_int, "cudaGetDeviceCount", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GetDeviceProperties = bind(&out.lib, *const fn (*DeviceProp, c_int) callconv(.c) c_int, "cudaGetDeviceProperties", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.SetDevice = bind(&out.lib, *const fn (c_int) callconv(.c) c_int, "cudaSetDevice", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GetLastError = bind(&out.lib, *const fn () callconv(.c) c_int, "cudaGetLastError", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GetErrorString = bind(&out.lib, *const fn (c_int) callconv(.c) [*:0]const u8, "cudaGetErrorString", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GetErrorName = bind(&out.lib, *const fn (c_int) callconv(.c) [*:0]const u8, "cudaGetErrorName", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.Malloc = bind(&out.lib, *const fn (*?*anyopaque, usize) callconv(.c) c_int, "cudaMalloc", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.Free = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaFree", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.HostAlloc = bind(&out.lib, *const fn (*?*anyopaque, usize, u32) callconv(.c) c_int, "cudaHostAlloc", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.FreeHost = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaFreeHost", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.HostGetDevicePointer = bind(&out.lib, *const fn (*?*anyopaque, ?*anyopaque, u32) callconv(.c) c_int, "cudaHostGetDevicePointer", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.MemcpyAsync = bind(&out.lib, *const fn (?*anyopaque, ?*const anyopaque, usize, c_int, ?*anyopaque) callconv(.c) c_int, "cudaMemcpyAsync", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.Memcpy = bind(&out.lib, *const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) c_int, "cudaMemcpy", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.MemGetInfo = bind(&out.lib, *const fn (*usize, *usize) callconv(.c) c_int, "cudaMemGetInfo", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.Memset = bind(&out.lib, *const fn (?*anyopaque, c_int, usize) callconv(.c) c_int, "cudaMemset", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.DeviceSynchronize = bind(&out.lib, *const fn () callconv(.c) c_int, "cudaDeviceSynchronize", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.StreamSynchronize = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaStreamSynchronize", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.StreamCreate = bind(&out.lib, *const fn (*?*anyopaque) callconv(.c) c_int, "cudaStreamCreate", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.StreamCreateWithFlags = bind(&out.lib, *const fn (*?*anyopaque, c_uint) callconv(.c) c_int, "cudaStreamCreateWithFlags", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.StreamDestroy = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaStreamDestroy", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.EventCreate = bind(&out.lib, *const fn (*?*anyopaque, u32) callconv(.c) c_int, "cudaEventCreateWithFlags", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.EventDestroy = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaEventDestroy", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.EventRecord = bind(&out.lib, *const fn (?*anyopaque, ?*anyopaque) callconv(.c) c_int, "cudaEventRecord", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.EventSynchronize = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaEventSynchronize", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.EventQuery = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaEventQuery", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.StreamWaitEvent = bind(&out.lib, *const fn (?*anyopaque, ?*anyopaque, c_uint) callconv(.c) c_int, "cudaStreamWaitEvent", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.EventElapsedTime = bind(&out.lib, *const fn (*f32, ?*anyopaque, ?*anyopaque) callconv(.c) c_int, "cudaEventElapsedTime", mbuf, &miss_len) orelse return error.MissingSymbol;

    // Graph entry points.  Bound unconditionally (same argument as the event
    // ones: a missing symbol is a *named* load error, and every runtime this
    // project supports has them).  `$WUKONG_CUDA_GRAPH=0` is what turns the
    // feature off, not a fallback binding.
    L.StreamBeginCapture = bind(&out.lib, *const fn (?*anyopaque, c_int) callconv(.c) c_int, "cudaStreamBeginCapture", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.StreamEndCapture = bind(&out.lib, *const fn (?*anyopaque, *?*anyopaque) callconv(.c) c_int, "cudaStreamEndCapture", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.StreamGetCaptureInfo = bind(&out.lib, *const fn (?*anyopaque, *c_int, *usize, *?*anyopaque, *?*anyopaque, *usize) callconv(.c) c_int, "cudaStreamGetCaptureInfo", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphInstantiate = bind(&out.lib, *const fn (*?*anyopaque, ?*anyopaque, c_ulonglong) callconv(.c) c_int, "cudaGraphInstantiate", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphLaunch = bind(&out.lib, *const fn (?*anyopaque, ?*anyopaque) callconv(.c) c_int, "cudaGraphLaunch", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphDestroy = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaGraphDestroy", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphExecDestroy = bind(&out.lib, *const fn (?*anyopaque) callconv(.c) c_int, "cudaGraphExecDestroy", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphUpload = bind(&out.lib, *const fn (?*anyopaque, ?*anyopaque) callconv(.c) c_int, "cudaGraphUpload", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphGetNodes = bind(&out.lib, *const fn (?*anyopaque, ?[*]?*anyopaque, *usize) callconv(.c) c_int, "cudaGraphGetNodes", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphNodeGetType = bind(&out.lib, *const fn (?*anyopaque, *c_int) callconv(.c) c_int, "cudaGraphNodeGetType", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphNodeGetDependencies = bind(&out.lib, *const fn (?*anyopaque, ?[*]?*anyopaque, *usize) callconv(.c) c_int, "cudaGraphNodeGetDependencies", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphGetEdges = bind(&out.lib, *const fn (?*anyopaque, ?[*]?*anyopaque, ?[*]?*anyopaque, [*]usize, usize) callconv(.c) c_int, "cudaGraphGetEdges", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphClone = bind(&out.lib, *const fn (*?*anyopaque, ?*anyopaque) callconv(.c) c_int, "cudaGraphClone", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphCreate = bind(&out.lib, *const fn (*?*anyopaque, c_uint) callconv(.c) c_int, "cudaGraphCreate", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphAddNode = bind(&out.lib, *const fn (*?*anyopaque, ?*anyopaque, ?*const anyopaque, [*]const ?*anyopaque, usize) callconv(.c) c_int, "cudaGraphAddNode", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphAddKernelNode = bind(&out.lib, *const fn (*?*anyopaque, ?*anyopaque, ?[*]?*anyopaque, usize, *const KernelNodeParams) callconv(.c) c_int, "cudaGraphAddKernelNode", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.StreamUpdateCaptureDependencies = bind(&out.lib, *const fn (?*anyopaque, ?[*]?*anyopaque, ?*const anyopaque, usize, c_uint) callconv(.c) c_int, "cudaStreamUpdateCaptureDependencies", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphKernelNodeGetParams = bind(&out.lib, *const fn (?*anyopaque, *KernelNodeParams) callconv(.c) c_int, "cudaGraphKernelNodeGetParams", mbuf, &miss_len) orelse return error.MissingSymbol;
    L.GraphExecKernelNodeSetParams = bind(&out.lib, *const fn (?*anyopaque, ?*anyopaque, *const KernelNodeParams) callconv(.c) c_int, "cudaGraphExecKernelNodeSetParams", mbuf, &miss_len) orelse return error.MissingSymbol;
    out.missing_len = miss_len;

    // --- device validation ---------------------------------------------------
    var count: c_int = 0;
    if (L.GetDeviceCount(&count) != cudaSuccess or count <= 0) return error.NoDevice;
    if (device < 0 or device >= count) return error.NoDevice;
    if (L.SetDevice(device) != cudaSuccess) return error.NoDevice;

    var prop: DeviceProp = std.mem.zeroes(DeviceProp);
    if (L.GetDeviceProperties(&prop, device) != cudaSuccess) return error.NoDevice;
    const nm = prop.nameSlice();
    out.name_len = @min(nm.len, out.name_buf.len);
    @memcpy(out.name_buf[0..out.name_len], nm[0..out.name_len]);
    out.cc = prop.cc();

    if (out.cc < min_cc) return error.ComputeCapabilityTooLow;

    var free_b: usize = 0;
    var total_b: usize = 0;
    if (L.MemGetInfo(&free_b, &total_b) != cudaSuccess) return error.NoDevice;
    out.free_bytes = free_b;
    out.total_bytes = total_b;

    // Reserve room for the caller's device buffers; failing here (at load time)
    // is a named error instead of an OOM in the middle of a forward pass.
    if (want_bytes > free_b) return error.OutOfMemory;
}

/// dlopen in the order documented at the top of this file.  Returns the raw
/// handle (RTLD_GLOBAL) so every cudart import of the executable binds to the
/// same runtime instance.
fn loadLibrary() OpenError!*anyopaque {
    // 1. Explicit override.  Authoritative: when set, no other candidate is
    //    tried, so pointing it at a nonexistent file is a deterministic way to
    //    exercise the "no libcudart" error path (documented in the message).
    if (getenv("WUKONG_CUDART")) |p| {
        return tryOpen(p) orelse error.LibraryNotFound;
    }

    if (windows) {
        for ([_][]const u8{ "cudart64_13.dll", "cudart64_12.dll" }) |name| {
            if (tryOpen(name)) |handle| return handle;
        }
        return error.LibraryNotFound;
    }

    // 2. Plain sonames -- the loader applies its own search path
    //    (LD_LIBRARY_PATH, ld.so.cache).
    const sonames = [_][]const u8{
        "libcudart.so",     "libcudart.so.13",    "libcudart.so.12",
        "libcudart.so.13.0", "libcudart.so.12.0",
    };
    for (sonames) |s| {
        if (tryOpen(s)) |h| return h;
    }

    // 3. Usual toolkit prefixes (dlopen needs a real path for these).
    const fixed = [_][]const u8{
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "/usr/lib/x86_64-linux-gnu/libcudart.so.13",
        "/usr/lib/x86_64-linux-gnu/libcudart.so.12",
    };
    for (fixed) |s| {
        if (tryOpen(s)) |h| return h;
    }

    // 4. <dir of nvcc>/../lib64/libcudart.so -- this machine has ~/cuda13 with
    //    no /usr/local/cuda symlink, so nvcc's own prefix is the reliable hint.
    if (findNearNvcc()) |path| {
        if (tryOpen(path)) |h| return h;
    }

    return error.LibraryNotFound;
}

var path_buf: [1024]u8 = undefined;

/// NUL-terminate and dlopen.  `path` need not be sentinel-terminated.
fn tryOpen(path: []const u8) ?*anyopaque {
    if (path.len == 0 or path.len >= path_buf.len) return null;
    @memcpy(path_buf[0..path.len], path);
    path_buf[path.len] = 0;
    return openLib(path_buf[0..path.len :0]);
}

fn openLib(path: [:0]const u8) ?*anyopaque {
    if (windows) {
        const lib = WindowsLibrary.open(path) catch return null;
        return lib.handle;
    }
    return dl.dlopen(path.ptr, rtld_global_now);
}

/// `access(path, F_OK)` without dragging an `std.Io` through the backend.
fn access_ok(path: [:0]const u8) bool {
    const c = struct {
        extern fn access(path: [*:0]const u8, amode: c_int) c_int;
    };
    return c.access(path.ptr, 0) == 0;
}

var nvcc_lib_buf: [1024]u8 = undefined;

/// `<dir of PATH/nvcc>/../lib64/libcudart.so`.  Uses its own buffer so it does
/// not clobber `path_buf` (which tryOpen reuses).
fn findNearNvcc() ?[]const u8 {
    const path_env = getenv("PATH") orelse return null;
    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        var nb: [513]u8 = undefined;
        const nvcc_s = std.fmt.bufPrint(nb[0..512], "{s}/nvcc", .{dir}) catch continue;
        nb[nvcc_s.len] = 0; // sentinel for the libc call
        const nvcc: [:0]const u8 = nb[0..nvcc_s.len :0];
        // Plain libc access(): no Io handle is available inside the backend
        // (Engine hands every backend `init(alloc, g)` and nothing else), and
        // bringing std.Io through here would mean threading a parameter through
        // code the engine owns.  F_OK on an absolute path is all we need.
        if (access_ok(nvcc) == false) continue;
        // <dir>/nvcc -> <dir>/../lib64/libcudart.so
        // dlopen resolves ".." itself, so no path normalization is needed.
        return std.fmt.bufPrint(&nvcc_lib_buf, "{s}/../lib64/libcudart.so", .{dir}) catch continue;
    }
    return null;
}
