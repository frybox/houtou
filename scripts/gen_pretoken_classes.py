"""生成 Qwen 和 GPT-4o 预分词正则需要的 Unicode 类别分界。"""
import unicodedata
from pathlib import Path


def category(cp):
    ch = chr(cp)
    cat = unicodedata.category(ch)
    if cat in ('Lu', 'Lt'):
        return 1
    if cat == 'Ll':
        return 2
    if cat.startswith('L'):
        return 3
    if cat.startswith('M'):
        return 4
    if cat.startswith('N'):
        return 5
    if ch in '\r\n':
        return 6
    if ch.isspace() and cp not in range(0x1c, 0x20):
        return 7
    return 0


if __name__ == '__main__':
    entries = []
    previous = None
    for cp in range(0x110000):
        kind = category(cp)
        if kind != previous:
            entries.append(hex((cp << 3) | kind))
            previous = kind
    out = Path(__file__).resolve().parents[1] / 'src/tokenizer/pretoken_classes.zig'
    lines = [f'// 由 scripts/gen_pretoken_classes.py 根据 Unicode {unicodedata.unidata_version} 生成。',
             '// 高位为区间起点，低三位对应 tokenizer.zig 的 CharClass。',
             '// zig fmt: off', 'pub const starts = [_]u32{']
    lines.extend('    ' + ', '.join(entries[i:i+12]) + ',' for i in range(0, len(entries), 12))
    out.write_text('\n'.join(lines + ['};', '']), encoding='utf-8')
