"""用同一 houtou 二进制串行比较 Inkling 2 Mini 与 Qwen3.8-27B 的普通解码。"""
import argparse
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


def measure(args, model, prompt, env):
    cmd = [args.binary, 'run', model, prompt, '--backend', args.backend, '--kv-type', 'f16',
           '--threads', str(args.threads), '-t', '0', '-n', str(args.tokens)]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, errors='replace')
    if result.returncode:
        raise RuntimeError(f'{model.name} 退出码 {result.returncode}\n{result.stderr[-2000:]}')
    timings = {}
    for phase, count, seconds in re.findall(r'^(Prefill|Generate): (\d+) tokens in ([\d.]+) s\b', result.stdout, re.M):
        timings[phase] = int(count), float(seconds)
    if timings.keys() != {'Prefill', 'Generate'} or min(n for _, n in timings.values()) <= 0:
        raise RuntimeError(f'{model.name} 缺少有效计时：{timings}')
    inputs, prefill = timings['Prefill']
    outputs, decode = timings['Generate']
    if outputs != args.tokens:
        raise RuntimeError(f'{model.name} 仅生成 {outputs}/{args.tokens} 个 token；请缩短预算或更换提示词')
    return inputs, prefill, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--inkling', required=True, type=Path)
    parser.add_argument('--qwen', required=True, type=Path)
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
    models = [args.inkling, args.qwen]
    samples = {model: [] for model in models}
    env = os.environ.copy()
    env.pop('WUKONG_SPEC_MTP', None)
    print(f'{args.backend}, f16 KV, greedy, threads={args.threads}, n={args.tokens}, '
          f'prompt={args.prompt_file.name}, repeats={args.repeats}', flush=True)
    print('轮次  模型                              输入/输出 token   prefill 秒   decode 秒', flush=True)
    for i in range(args.repeats):
        for model in (models if i % 2 == 0 else reversed(models)):
            inputs, pp, tg = measure(args, model, prompt, env)
            samples[model].append((inputs / pp, args.tokens / tg))
            print(f'{i+1:>4}  {model.stem:35} {inputs:>5}/{args.tokens:<5} {pp:10.3f} {tg:10.3f}', flush=True)
    rates = {model: [median(column) for column in zip(*samples[model])] for model in models}
    print('中位数（tok/s）                       prefill     decode')
    for model, (pp, tg) in rates.items():
        print(f'{model.stem:35} {pp:9.2f} {tg:10.2f}')
    pp_ratio, tg_ratio = [a / b for a, b in zip(rates[args.inkling], rates[args.qwen])]
    print(f'Inkling / Qwen 吞吐比：prefill {pp_ratio:.2f}×，decode {tg_ratio:.2f}×')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
