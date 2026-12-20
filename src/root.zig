//! houtou: a Zig inference engine for frontier open models.
//!
//! Module root. Everything public here is reachable as `@import("houtou").xxx`.

const std = @import("std");

pub const vision = @import("vision/qwen.zig");
pub const process_env = @import("process_env.zig");
pub const gguf = @import("gguf.zig");
pub const safetensors = @import("safetensors.zig");
pub const model_source = @import("model_source.zig");
pub const backend = @import("backend.zig");
pub const backend_cpu = @import("backends/cpu/backend.zig");
pub const backend_cuda = @import("backends/cuda/backend.zig");
pub const cudart = @import("backends/cuda/cudart.zig");
pub const chat_template = @import("chat/template.zig");
pub const chat_output = @import("chat/output.zig");
pub const tokenizer = @import("tokenizer/tokenizer.zig");
/// Per-architecture inference engines.  Each one owns the layer stack of one
/// model family and shares the rest (backends, GGUF, sampling) with the others.
pub const engines = struct {
    /// Architecture-neutral driver code (the generation loop and the narrow
    /// contract each engine exposes to it).
    pub const common = @import("engines/common.zig");
    pub const qwen4exp = @import("engines/qwen4exp.zig");
    pub const qwen35 = @import("engines/qwen35.zig");
    pub const inkling2_loop = @import("engines/inkling2_loop.zig");
    pub const qwen3 = @import("engines/qwen3.zig");
    pub const deepseek41 = @import("engines/deepseek41.zig");
    pub const muse_glimmer = @import("engines/muse_glimmer.zig");
};
pub const engine = @import("engine.zig");
pub const quant_dequant = @import("quant_dequant.zig");
pub const adapter = @import("adapter.zig");
pub const adapter_store = @import("adapter_store.zig");
pub const tune_lora = @import("tune/lora.zig");
pub const tune_matmul = @import("tune/matmul.zig");
pub const tune_adamw = @import("tune/adamw.zig");
pub const pool = @import("backends/cpu/pool.zig");
pub const spec_rollback = @import("spec_rollback.zig");
/// 显式计算图（XG）：宿主侧的图状态机与 `xd.cu` op 表的 Zig 声明。
/// 见 docs/cuda-backend-brief.md 的「显式计算图」一节与 plan §1。
pub const xd = @import("backends/cuda/xd.zig");

/// 交互式终端界面（纯渲染、按键解析与宽字符工具）。
pub const tui = @import("tui/root.zig");

// The IQ lookup tables are defined here once and consumed by the C kernels via
// `extern const` (src/backends/cpu/x86/iq_tables.h).  Importing them from the root
// module guarantees the symbols are emitted into the final binary regardless of
// which Zig code path reaches them.
pub const iq_tables = @import("iq_tables.zig");

test {
    std.testing.refAllDecls(@This());
}

test {
    _ = @import("tui/root.zig");
}

test {
    _ = @import("safetensors.zig");
    _ = @import("model_source.zig");
}

test {
    _ = @import("adapter.zig");
    _ = @import("adapter_store.zig");
    _ = @import("tune/lora.zig");
    _ = @import("tune/matmul.zig");
    _ = @import("tune/adamw.zig");
}

test {
    _ = @import("tests/iq_table_tests.zig");
}

// 显式计算图（S1）：图状态机与跨语言布局。纯数据，不需要 GPU / CUDA。
test {
    _ = @import("tests/graph_tests.zig");
}

// 推测解码回滚的块布局不变量：活状态块永不与快照区重叠。这条抓到的是
// 27B CUDA + MTP 上 `@memcpy arguments alias` 的根因（见文件头）。
test {
    _ = @import("tests/spec_snap_tests.zig");
}

// C-kernel parity coverage (restored after `33e2bb8` unmounted them).
// Each file compares the C kernels (`simd_c.zig`, extern symbols from
// src/backends/cpu/x86/) against the Zig scalar oracle (`simd_ref.zig`), and against
// the engine's own `rowDot*` on real packed rows from testdata/udtest.
// This is the only automated guard for the AGENTS.md §4 symbol-table hazard
// (`ksigns_iq2xs` vs `keven_signs_q2xs`): no test catches a swapped table if
// these files are unmounted.
test {
    _ = @import("tests/simd_tests32.zig");
}

// Chunk-wide prefill slots (`attnChunk`, `deinterleaveQGStrided`): each is
// checked against the per-row calls it replaced, which is the whole contract of
// a launch merge.  See the file header for why an off-by-one row is the failure
// mode worth a test.
test {
    _ = @import("tests/chunk_slot_tests.zig");
}

// Speculative-decoding rollback: the GDN/conv snapshot + replay primitive,
// pinned to "restore + replay(committed) is bit-identical to a fresh run of only
// those rows".  That equivalence is the entire contract the engine relies on,
// and an off-by-one in `committed` is its failure mode.
test {
    _ = @import("spec_rollback.zig");
    // The Qwen3 engine's own checks: the architecture gate, the full-head
    // rotary span, and that `applyRope` really rotates past 64 dims (the one
    // difference from Qwen3.5 that `rope64Rows` cannot express).
    _ = @import("engines/common.zig");
    _ = @import("engines/qwen3.zig");
}

test {
    _ = @import("tests/simd_tests256.zig");
}

// KV-cache type support (`--kv-type f32|f16|q8_0|q4_0`): the C row
// quantize/dequant kernels (src/backends/cpu/x86/kv.c) are checked against the
// weight-side oracles in quant_dequant.zig (byte-exact where the pair was
// written expression-for-expression, bit-exact dequant on shared bytes), and
// the dequant-on-read attention path (`backend_cpu.attnDecodeKv`) against the
// f32 reference within each format's element error bound.
test {
    _ = @import("engines/inkling2_loop.zig");
    _ = @import("engines/qwen4exp.zig");
    _ = @import("engines/deepseek41.zig");
    _ = @import("engines/muse_glimmer.zig");
    _ = @import("backends/relative_attention.zig");
    _ = @import("backends/cuda/row_graph.zig");
    _ = @import("backends/cpu/host_ops.zig");
    _ = @import("tests/kv_tests.zig");
}

test {
    _ = @import("tests/simd_tests_iq_a.zig");
}

test {
    _ = @import("tests/simd_tests_iq_b.zig");
}

test {
    _ = @import("tests/simd_tests_iq_c.zig");
    _ = @import("tests/simd_tests_f32.zig");
}

test {
    _ = @import("backends/cpu/backend.zig");
    // Referenced so the trampoline is type-checked by `zig build test` even
    // before anything selects `.cuda`; the CUDA backend has no test of its own
    // (it is a pure forwarding layer) so this is its only compile-time guard.
    _ = @import("backends/cuda/backend.zig");
}

test {
    // `Launch` (backend_cuda.zig) is a two-branch comptime table: real aliases vs
    // fallback stubs.  Only one branch exists per build, so nothing can notice the
    // lists drifting -- and a call site that names `Kernels.wk_launch_*` instead
    // of `Launch.*` bypasses the seam and breaks `make cpu` at link time.  Both
    // happened; these are the structural checks that make them fail a test run.
    _ = @import("tests/backend_cuda_launch_tests.zig");
}

test {
    // `engine.refErrF64` (the f64 matvec oracle) is called by nothing in the
    // engine, and Zig analyses unreferenced functions lazily -- so `zig build
    // test` never even type-checked it.  Its Q8_0 branch called
    // `q.row_blocks()`, a method that does not exist (`QuantRow.rowBlocks`), i.e.
    // the oracle for the Q8_0 cross-check did not compile.  This file references
    // it, which is the guard: adding a ttype without registering its row fn now
    // fails a build instead of silently returning -2.
    _ = @import("tests/referr_tests.zig");
}

test {
    // `elementwise.zig` is the slot body of the elementwise kernels; import it
    // here so its tests (notably the `bufDeinterleaveQG` oracle comparison,
    // which pins the batched q/gate split to the per-head `copyRange` sequence
    // it replaced) actually run.  Without this line the file's `test` blocks
    // are dead code: nothing else imports it as a module.
    _ = @import("backends/cpu/elementwise.zig");
}
