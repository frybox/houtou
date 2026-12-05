"""用同一 houtou 二进制串行比较 Inkling 2 Mini、Qwen3.8-27B 与 Qwen4-35B-A3B 的普通解码和推测解码。"""
import argparse
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


def measure(args, model, prompt, mode):
    cmd = [args.binary, 'run', model, prompt, '--backend', args.backend, '--kv-type', 'f16',
           '--threads', str(args.threads), '-t', '0', '-n', str(args.tokens)]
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
        raise RuntimeError(f'{model.name} 退出码 {result.returncode}\n{result.stderr[-2000:]}')
    timings = {}
    pattern = r'^(Prefill|Generate): (\d+) tokens in ([\d.]+) s(?: +\(([\d.]+) tok/s\))?$'
    for phase, count, seconds, rate in re.findall(pattern, result.stdout, re.M):
        if rate or float(seconds) > 0:
            timings[phase] = int(count), float(rate) if rate else int(count) / float(seconds)
    if timings.keys() != {'Prefill', 'Generate'} or min(n for _, n in timings.values()) <= 0:
        raise RuntimeError(f'{model.name} 缺少有效计时：{timings}')
    inputs, prefill = timings['Prefill']
    outputs, decode = timings['Generate']
    if outputs != args.tokens:
        raise RuntimeError(f'{model.name} 仅生成 {outputs}/{args.tokens} 个 token；请缩短预算或更换提示词')
    spec = re.search(r'^Spec: rounds=(\d+) proposed=(\d+) accepted=(\d+)', result.stdout, re.M)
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
    parser.add_argument('--backend', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--prompt-file', type=Path, default=Path(__file__).resolve().parents[1] / 'testdata/tea-essay.txt')
    args = parser.parse_args()
    if args.tokens < 2 or min(args.threads, args.repeats) < 1:
        parser.error('需要至少 2 个输出 token、1 个线程和 1 轮测量')
    prompt = args.prompt_file.read_text().strip()
    if not prompt:
        parser.error('提示词为空')
    cases = [(args.inkling, '普通'), (args.qwen, '普通'), (args.inkling, 'DSpark'), (args.qwen, 'MTP')]
    if args.qwen4:
        cases.append((args.qwen4, '普通'))
        if args.backend == 'cuda':
            cases.append((args.qwen4, 'MTP'))
        else:
            print('Qwen4 的 MTP 基准需要 CUDA，CPU 仅测普通解码。', flush=True)
    samples = {case: [] for case in cases}
    print(f'{args.backend}, f16 KV, greedy, threads={args.threads}, n={args.tokens}, '
          f'prompt={args.prompt_file.name}, repeats={args.repeats}', flush=True)
    print('轮次  模型                                模式   输入/输出  prefill tok/s  decode tok/s  推测轮次 / 接受数/提议数', flush=True)
    for i in range(args.repeats):
        for model, mode in (cases if i % 2 == 0 else reversed(cases)):
            inputs, pp, tg, stats = measure(args, model, prompt, mode)
            samples[model, mode].append((pp, tg))
            print(f'{i+1:>4}  {model.stem:35} {mode:6} {inputs}/{args.tokens} '
                  f'{pp:13.2f} {tg:12.2f}  {stats}', flush=True)
    rates = {case: tuple(map(median, zip(*rows))) for case, rows in samples.items()}
    print('中位数（tok/s）                       模式     prefill     decode  相对本模型普通解码')
    for (model, mode), (pp, tg) in rates.items():
        print(f'{model.stem:35} {mode:6} {pp:9.2f} {tg:10.2f} {tg / rates[model, "普通"][1]:8.2f}×')
    for ink, qwen in [('普通', '普通'), ('DSpark', 'MTP')]:
        pp, tg = rates[args.inkling, ink]
        qp, qt = rates[args.qwen, qwen]
        print(f'Inkling / Qwen3.8-27B（{ink}/{qwen}）：prefill {pp / qp:.2f}×，decode {tg / qt:.2f}×')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
