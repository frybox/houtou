"""用独立分词器检查真实 GGUF 的完整聊天 ID，输入的 .prompt 由 Jinja2 参照生成。"""
import argparse
import json
import re
import subprocess
from pathlib import Path

from gguf import GGUFReader
from tokenizers import Tokenizer
import tiktoken


FIXTURES = Path(__file__).resolve().parents[1] / 'testdata/chat'


def inkling_reference(vocab, types):
    # tiktoken 的 mergeable_ranks 使用原始字节，GGUF 存 GPT-2 的可打印编码。
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    inverse = {chr(b): b for b in printable}
    inverse.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in printable)})
    ranks = {bytes(inverse[ch] for ch in token): i for i, token in enumerate(vocab) if types[i] == 1}
    # 原始 o200k_base 正则，使用本地 GGUF 词表，避免下载公共权重。
    pattern = '|'.join([
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r'\p{N}{1,3}', r' ?[^\s\p{L}\p{N}]+[\r\n/]*', r'\s*[\r\n]+', r'\s+(?!\S)', r'\s+',
    ])
    return tiktoken.Encoding(name='inkling-local', pat_str=pattern, mergeable_ranks=ranks, special_tokens={}).encode_ordinary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gguf', type=Path)
    parser.add_argument('--cli', default='zig-out/bin/houtou')
    parser.add_argument('--hf-tokenizer', type=Path)
    args = parser.parse_args()
    reader = GGUFReader(args.gguf)
    vocab = reader.fields['tokenizer.ggml.tokens'].contents()
    types = reader.fields['tokenizer.ggml.token_type'].contents()
    family = reader.fields['tokenizer.ggml.pre'].contents()
    special = {token: i for i, token in enumerate(vocab) if types[i] in (3, 4)}
    if family == 'inkling2':
        family = 'inkling'
        ordinary = inkling_reference(vocab, types)
    elif family == 'qwen35' and args.hf_tokenizer:
        config = json.loads(args.hf_tokenizer.read_text())
        config['added_tokens'] = []
        hf = Tokenizer.from_str(json.dumps(config, ensure_ascii=False))
        def ordinary(text):
            return hf.encode(text, add_special_tokens=False).ids
    else:
        parser.error('需要 Inkling 或 Qwen3.5 GGUF；Qwen 还需要 --hf-tokenizer')
    markers = re.compile('|'.join(map(re.escape, sorted(special, key=len, reverse=True))))
    for path in sorted(FIXTURES.glob(f'{family}-*.prompt')):
        name = path.stem.removeprefix(family + '-')
        text = path.read_bytes().decode()
        context = FIXTURES / (name + '.json')
        # 样例用独一的用户原文定位需要普通编码的区间，独立于 Zig 的片段来源算法。
        protected = []
        for message in json.loads(context.read_text())['messages']:
            body = message.get('content')
            if message['role'] == 'user' and isinstance(body, str) and markers.search(body):
                assert text.count(body) == 1
                start = text.index(body)
                protected.append((start, start + len(body)))
        expected = []
        pos = 0
        for match in markers.finditer(text):
            if any(match.start() < end and match.end() > start for start, end in protected):
                continue
            expected.extend(ordinary(text[pos:match.start()]))
            expected.append(special[match.group()])
            pos = match.end()
        expected.extend(ordinary(text[pos:]))
        actual = json.loads(subprocess.check_output([args.cli,args.gguf,'--chat-ids',context]))
        if actual != expected:
            i = next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b), min(len(expected),len(actual)))
            raise ValueError(f'{family}/{name} ID {i}: Zig {actual[i:i+5]}, reference {expected[i:i+5]}')
        print(f'{family}/{name}: {len(actual)} IDs OK')


if __name__ == '__main__':
    main()
