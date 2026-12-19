//! `houtou caps`：构建能力声明，供女娲目录与悟空选型核对。
//!
//! 只输出当前二进制真实具备的能力，不把尚未实现的训练能力声称为可用。

const std = @import("std");
const Io = std.Io;
const houtou = @import("houtou");
const builtin = @import("builtin");

pub fn run(args: []const [:0]const u8, out: *Io.Writer, err_out: *Io.Writer) !void {
    if (args.len > 2 and !std.mem.eql(u8, args[2], "--json")) {
        try err_out.writeAll("usage: houtou caps [--json]\n");
        try err_out.flush();
        return error.InvalidArgument;
    }
    const os = @tagName(builtin.os.tag);
    const arch = @tagName(builtin.cpu.arch);
    try out.print(
        "{{\n" ++
            "  \"schema\": 1,\n" ++
            "  \"engine\": {{\"name\": \"houtou\", \"version\": \"0.0.0\"}},\n" ++
            "  \"target\": {{\"os\": \"{s}\", \"arch\": \"{s}\"}},\n" ++
            "  \"backends\": [\"cpu\"{s}],\n" ++
            "  \"model_architectures\": [\"qwen3\", \"qwen35\", \"qwen4exp\", \"inkling2_loop\", \"deepseek41\", \"muse_glimmer\"],\n" ++
            "  \"quant_types\": [\"F32\", \"F16\", \"BF16\", \"Q4_0\", \"Q4_1\", \"Q5_0\", \"Q5_1\", \"Q8_0\", \"Q2_K\", \"Q3_K\", \"Q4_K\", \"Q5_K\", \"Q6_K\", \"IQ1_S\", \"IQ1_M\", \"IQ2_XXS\", \"IQ2_XS\", \"IQ2_S\", \"IQ3_XXS\", \"IQ3_S\", \"IQ4_NL\", \"IQ4_XS\"],\n" ++
            "  \"max_context\": 262144,\n" ++
            "  \"partial_offload\": true,\n" ++
            "  \"tensor_split\": false,\n" ++
            "  \"tool_calling\": true,\n" ++
            "  \"adapters\": {{\"supported\": true, \"methods\": [\"lora\"], \"formats\": [\"gguf\"], \"dtypes\": [\"f32\", \"f16\", \"bf16\"], \"architectures\": [\"qwen35\"]}},\n" ++
            "  \"tuning\": {{\"supported\": false}}\n" ++
            "}}\n",
        .{ os, arch, if (houtou.backend.cuda_built) ", \"cuda\"" else "" },
    );
    try out.flush();
}
