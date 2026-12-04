//! GPT-2 字节级 BPE 的可逆字节映射，对应 bytes_to_unicode。
const codepoints = blk: {
    var table: [256]u21 = undefined;
    var next: u21 = 256;
    for (&table, 0..) |*cp, b| {
        if ((b >= 0x21 and b <= 0x7e) or (b >= 0xa1 and b <= 0xac) or b >= 0xae) {
            cp.* = @intCast(b);
        } else {
            cp.* = next;
            next += 1;
        }
    }
    break :blk table;
};

pub fn byteToUnicode(b: u8) u21 {
    return codepoints[b];
}

pub fn unicodeToByte(cp: u21) ?u8 {
    for (codepoints, 0..) |mapped, b| {
        if (mapped == cp) return @intCast(b);
    }
    return null;
}
