"""用同一 houtou 二进制串行比较 Inkling 2 Mini、Qwen3.8-27B 与 Qwen4-35B-A3B 的普通解码和推测解码。"""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def agent_context(files, chars):
    messages = [{'role': 'user', 'content': 'Review the inference implementation. I will provide the requested source excerpts.'}]
    for path, text in files:
        for offset in range(0, len(text), 12000):
            chunk = text[offset:offset + min(chars, 12000)]
            messages.extend([
                {'role': 'assistant', 'content': f'Please read {path} starting at character {offset}.'},
                {'role': 'user', 'content': f'File: {path}\n```zig\n{chunk}\n```'},
            ])
            chars -= len(chunk)
            if chars == 0:
                break
        if chars == 0:
            break
    messages[-1]['content'] += '\nGive a detailed review of prefill, decoding, and context memory. Cite the relevant files and functions.'
    return {'messages': messages, 'enable_thinking': False, 'add_generation_prompt': True}


def prepare_agent(args, model, target, files, path):
    available = sum(len(text) for _, text in files)
    chars = min(available, target * 4)
    low, high = 1, available
    while low <= high:
        path.write_text(json.dumps(agent_context(files, chars), ensure_ascii=False))
        result = subprocess.run([args.binary, model, '--chat-ids', path], capture_output=True)
        if result.returncode:
            raise RuntimeError(f'{model.name} 分词失败：{result.stderr[-2000:].decode(errors="replace")}')
        count = len(json.loads(result.stdout))
        if abs(count - target) <= max(1, target // 100):
            return count
        if count < target:
            low = chars + 1
        else:
            high = chars - 1
        estimate = round(chars * target / count)
        chars = estimate if low <= estimate <= high else (low + high) // 2
    raise RuntimeError(f'{model.name} 长输入校准失败：目标 {target}，实际 {count}')


class UnsupportedContext(RuntimeError):
    pass


def measure(args, model, prompt, mode, input_count=None):
    action = 'chat' if input_count is not None else 'run'
    cmd = [args.binary, action, model, prompt, '--backend', args.backend, '--kv-type', args.kv_type,
           '--threads', str(args.threads), '-t', '0', '-n', str(args.tokens)]
    if input_count is not None:
        cmd.extend(['--ctx-size', str(input_count + args.tokens), '--timings'])
    env = os.environ.copy()
    env.pop('WUKONG_SPEC_MTP', None)
    env.pop('WUKONG_SPEC', None)
    if mode == '普通':
        cmd.append('--no-spec')
    elif mode == 'DSpark':
        cmd.extend(['--dspark', args.dspark])
    elif mode == 'MTP':
        env['WUKONG_SPEC_MTP'] = '1'
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, errors='replace')
    if result.returncode:
        if input_count is not None and 'CudaAttentionContextExceeds8192' in result.stderr:
            raise UnsupportedContext(f'CUDA 注意力上限 8192 token，请求 {input_count + args.tokens}')
        raise RuntimeError(f'{model.name} 退出码 {result.returncode}\n{result.stderr[-2000:]}')
    report = result.stderr if input_count is not None else result.stdout
    timings = {}
    pattern = r'^(Prefill|Generate): (\d+) tokens in ([\d.]+) s(?: +\(([\d.]+) tok/s\))?$'
    for phase, count, seconds, rate in re.findall(pattern, report, re.M):
        if rate or float(seconds) > 0:
            timings[phase] = int(count), float(rate) if rate else int(count) / float(seconds)
    if timings.keys() != {'Prefill', 'Generate'} or min(n for _, n in timings.values()) <= 0:
        raise RuntimeError(f'{model.name} 缺少有效计时：{timings}')
    inputs, prefill = timings['Prefill']
    outputs, decode = timings['Generate']
    if input_count is not None and inputs != input_count:
        raise RuntimeError(f'{model.name} 预期输入 {input_count} token，实际 {inputs}')
    if outputs != args.tokens:
        raise RuntimeError(f'{model.name} 仅生成 {outputs}/{args.tokens} 个 token；请缩短预算或更换提示词')
    spec = re.search(r'^Spec: rounds=(\d+) proposed=(\d+) accepted=(\d+)', report, re.M)
    stats = '—'
    if mode == '普通':
        if spec:
            raise RuntimeError(f'{model.name} 普通解码出现推测轮次')
    else:
        if not spec:
            raise RuntimeError(f'{model.name} 缺少 {mode} 推测统计')
        rounds, proposed, accepted = map(int, spec.groups())
        if not (rounds > 0 and proposed > 0 and accepted <= proposed):
            raise RuntimeError(f'{model.name} 推测统计异常：{spec.group()}')
        stats = f'{rounds} / {accepted}/{proposed}'
    return inputs, prefill, decode, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--inkling', required=True, type=Path)
    parser.add_argument('--dspark', required=True, type=Path)
    parser.add_argument('--qwen', required=True, type=Path)
    parser.add_argument('--qwen4', type=Path)
    parser.add_argument('--models', nargs='+', choices=['inkling', 'qwen', 'qwen4'],
                        help='仅测指定模型，默认测量全部已配置模型')
    parser.add_argument('--backend', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--input-sizes', nargs='+', type=int, default=[0, 32768, 131072],
                        help='目标输入 token 数，0 为原短提示词，长对话按各模型分词校准到 ±1%%')
    parser.add_argument('--kv-type', choices=['f16', 'q8_0', 'q4_0'], default='f16')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--prompt-file', type=Path, default=ROOT / 'testdata/tea-essay.txt')
    args = parser.parse_args()
    if args.tokens < 2 or min(args.threads, args.repeats) < 1:
        parser.error('需要至少 2 个输出 token、1 个线程和 1 轮测量')
    if any(size != 0 and size < 256 for size in args.input_sizes):
        parser.error('输入长度取 0 或至少 256 token')
    prompt = args.prompt_file.read_text().strip() if 0 in args.input_sizes else None
    if prompt == '':
        parser.error('提示词为空')
    cases = [(args.inkling, '普通'), (args.qwen, '普通'), (args.inkling, 'DSpark'), (args.qwen, 'MTP')]
    if args.qwen4:
        cases.append((args.qwen4, '普通'))
        if args.backend == 'cuda':
            cases.append((args.qwen4, 'MTP'))
        else:
            print('Qwen4 的 MTP 基准需要 CUDA，CPU 仅测普通解码。', flush=True)
    if args.models:
        selected = {getattr(args, name) for name in args.models}
        if None in selected:
            parser.error('选择 qwen4 时需要提供 --qwen4 模型文件')
        cases = [(model, mode) for model, mode in cases if model in selected]
    files = []
    if any(args.input_sizes):
        for path in sorted((ROOT / 'src').rglob('*.zig')):
            if path.name != 'iq_tables.zig':
                files.append((path.relative_to(ROOT), path.read_text()))
    failures = []
    with TemporaryDirectory() as tmp:
        for size in args.input_sizes:
            print(f'\n输入档：{size or args.prompt_file.name}，{args.backend}，{args.kv_type} KV，'
                  f'greedy，threads={args.threads}，输出预算={args.tokens}，重复={args.repeats}', flush=True)
            prompts = {}
            for index, model in enumerate(dict.fromkeys(model for model, _ in cases)):
                if size:
                    path = Path(tmp) / f'agent-{index}.json'
                    try:
                        count = prepare_agent(args, model, size, files, path)
                    except (OSError, RuntimeError) as exc:
                        failures.append(str(exc))
                        print(exc, file=sys.stderr, flush=True)
                        continue
                    prompts[model] = path, count
                else:
                    prompts[model] = prompt, None
            run_cases(args, cases, prompts, failures)
    if failures:
        raise RuntimeError(f'{len(failures)} 项未完成，详见各档错误')


def run_cases(args, cases, prompts, failures):
    samples = {case: [] for case in cases}
    print('轮次  模型                                模式   输入/输出  prefill 秒  prefill tok/s  decode tok/s  推测轮次 / 接受数/提议数', flush=True)
    for i in range(args.repeats):
        for model, mode in (cases if i % 2 == 0 else reversed(cases)):
            if model not in prompts or len(samples[model, mode]) != i:
                continue
            prompt, count = prompts[model]
            try:
                inputs, pp, tg, stats = measure(args, model, prompt, mode, count)
            except UnsupportedContext as exc:
                print(f'{model.stem} {mode}：不支持，{exc}', flush=True)
                continue
            except (OSError, RuntimeError) as exc:
                failures.append(str(exc))
                print(f'{model.stem} {mode}：{exc}', file=sys.stderr, flush=True)
                continue
            samples[model, mode].append((pp, tg))
            print(f'{i+1:>4}  {model.stem:35} {mode:6} {inputs}/{args.tokens} '
                  f'{inputs / pp:10.2f} {pp:13.2f} {tg:12.2f}  {stats}', flush=True)
    rates = {case: tuple(map(median, zip(*rows))) for case, rows in samples.items() if len(rows) == args.repeats}
    if not rates:
        failures.append('本档没有完整测量')
        print('本档没有完整测量', flush=True)
        return
    print('中位数（tok/s）                       模式     prefill     decode  相对本模型普通解码')
    for (model, mode), (pp, tg) in rates.items():
        relative = f'{tg / rates[model, "普通"][1]:.2f}×' if (model, "普通") in rates else "—"
        print(f'{model.stem:35} {mode:6} {pp:9.2f} {tg:10.2f} {relative:>9}')
    for ink, qwen in [('普通', '普通'), ('DSpark', 'MTP')]:
        if (args.inkling, ink) not in rates or (args.qwen, qwen) not in rates:
            continue
        pp, tg = rates[args.inkling, ink]
        qp, qt = rates[args.qwen, qwen]
        print(f'Inkling / Qwen3.8-27B（{ink}/{qwen}）：prefill {pp / qp:.2f}×，decode {tg / qt:.2f}×')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
