// caps.cu -- CUDA device capability probe, the single source of GPU hardware
// facts for src/backends/cuda/kernels (mirror of src/backends/cpu/x86/cpu_caps.c).
//
// The facts are probed ONCE, lazily, on the first wk_gpu_cc() /
// wk_gpu_sm_count() / wk_gpu_name() call; every later read is a cached
// value, safe to call from a launcher on every call (the probe is one
// cudaGetDeviceProperties, no kernel launch, no device allocation).
//
// Device 0 is the primary context the whole backend uses, so the probe works
// both before and after the backend's own context setup; a failure just
// leaves the facts at zero and callers keep their defaults.
//
// Consumers today: only host-side launchers.  wk_launch_mul_mat_vec
// (mmvq.cu) picks the warp-per-row block shape from the compute capability --
// sm_89 gets the measured-best shape, any other compute capability gets an
// occupancy-formula shape.  No device code lives here, so this TU adds
// nothing to the device image.
#include "api.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

struct wkGpuCaps {
    int cc_major;             // 0/0 = probe failed
    int cc_minor;
    int sm_count;
    int max_threads_per_block;
    int max_threads_per_sm;
    int max_blocks_per_sm;
    /// `cudaDevAttrCanMapHostMemory`: 能否把 `cudaHostAlloc(..., Mapped)` 的
    /// 主机内存映射进 CUDA 地址空间（`cudaHostGetDevicePointer`）。
    /// 架构要求是 compute capability >= 1.1，2060（7.5）与 4090（8.9）都满足；
    /// 探测而不是假定的理由是不支持的设备上 `HostGetDevicePointer` 会失败，
    /// 而那发生在一次分配里，报错位置离真正的原因很远。
    int can_map_host;
    char name[256];
};
// Per-device cache (multi-GPU pipeline: each stage runs on its own device).
static constexpr int kWkMaxCapsDevices = 16;
static wkGpuCaps wk_caps[kWkMaxCapsDevices];
static int wk_caps_state[kWkMaxCapsDevices] = {};  // 0 = not probed, 1 = probed

static wkGpuCaps &wk_caps_for_current(void) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kWkMaxCapsDevices) dev = 0;
    if (!wk_caps_state[dev]) {
        wk_caps_state[dev] = 1;
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            // No usable device: report "unknown", and clear the sticky error so
            // the next real launch's error check is clean.
            cudaGetLastError();
            memset(&wk_caps[dev], 0, sizeof(wk_caps[dev]));
        } else {
            wk_caps[dev].cc_major = p.major;
            wk_caps[dev].cc_minor = p.minor;
            wk_caps[dev].sm_count = p.multiProcessorCount;
            wk_caps[dev].max_threads_per_block = p.maxThreadsPerBlock;
            wk_caps[dev].max_threads_per_sm = p.maxThreadsPerMultiProcessor;
            wk_caps[dev].max_blocks_per_sm = p.maxBlocksPerMultiProcessor;
            wk_caps[dev].can_map_host = p.canMapHostMemory;
            snprintf(wk_caps[dev].name, sizeof(wk_caps[dev].name), "%s", p.name);
        }
    }
    return wk_caps[dev];
}

// Compute capability as major*100 + minor (809 == sm_89, 900 == sm_90).
// -1 when the probe found no device.
extern "C" int wk_gpu_cc(void) {
    const wkGpuCaps &c = wk_caps_for_current();
    if (c.cc_major == 0 && c.cc_minor == 0) return -1;
    return c.cc_major * 100 + c.cc_minor;
}

// SM count of device 0; 0 when the probe found no device.
extern "C" int wk_gpu_sm_count(void) {
    return wk_caps_for_current().sm_count;
}

// 1 when this device can map host memory (`cudaHostAlloc` + `cudaHostGetDevicePointer`),
// 0 otherwise or when the probe found no device.  See `wkGpuCaps.can_map_host`.
extern "C" int wk_gpu_can_map_host(void) {
    return wk_caps_for_current().can_map_host;
}

// Device name of device 0 ("unknown" when the probe found no device).
extern "C" const char *wk_gpu_name(void) {
    const wkGpuCaps &c = wk_caps_for_current();
    return c.name[0] ? c.name : "unknown";
}
