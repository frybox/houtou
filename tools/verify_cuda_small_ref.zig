//! 测试参照：复用 Zig 的逐块反量化定义，再用双精度点积避免归约次序影响对拍。
const houtou = @import("houtou");
const quant = houtou.quant_dequant;

export fn q35_ref_block(type_id: u32, weight: [*]const u8, activation: [*]const u8) f64 {
    const ty: houtou.gguf.TensorType = @enumFromInt(type_id);
    const row = weight[0..houtou.gguf.blockBytes(ty)];
    var values: [256]f32 = undefined;
    switch (ty) {
        .q2_k => quant.dequantQ2K(row, &values),
        .q3_k => quant.dequantQ3K(row, &values),
        .q4_k => quant.dequantQ4K(row, &values),
        .q5_k => quant.dequantQ5K(row, &values),
        .q6_k => quant.dequantQ6K(row, &values),
        .iq4_xs => quant.dequantIQ4XS(row, &values),
        .iq3_xxs => quant.dequantIQ3XXS(row, &values),
        .iq3_s => quant.dequantIQ3S(row, &values),
        .iq2_xs => quant.dequantIQ2XS(row, &values),
        .iq2_xxs => quant.dequantIQ2XXS(row, &values),
        .iq2_s => quant.dequantIQ2S(row, &values),
        .iq1_m => quant.dequantIQ1M(row, &values),
        .iq1_s => quant.dequantIQ1S(row, &values),
        else => unreachable,
    }
    const scale: *align(1) const f32 = @ptrCast(activation);
    var sum: f64 = 0;
    for (values, activation[4..260]) |w, byte| {
        const q: i8 = @bitCast(byte);
        sum += @as(f64, w) * @as(f64, @floatFromInt(q));
    }
    return sum * scale.*;
}
