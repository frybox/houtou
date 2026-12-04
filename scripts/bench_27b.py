"""在同一张 GPU 上逐个运行各引擎，对比预填充和生成速度。"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MODEL = "/mnt/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ3_XXS.gguf"
ENGINES = {
    "houtou": ROOT / "zig-out/bin/houtou",
    "cuda": Path("/mnt/llm-dev/llama.cpp194/build/bin/llama-cli"),
    "vulkan": Path("/mnt/Qwen3.8-27B-GGUF/llama-server/llama-b10707/llama-cli"),
}
KV_TYPES = ("f32", "f16", "q4_0", "q8_0")


def run(engine, model, prompt, tokens, kv, mtp, directory):
    env = os.environ.copy()
    env.pop("WUKONG_SPEC_MTP", None)
    log = directory / "llama.log"
    if engine == "houtou":
        if mtp:
            env["WUKONG_SPEC_MTP"] = "1"
        cmd = [ENGINES[engine], "run", model, prompt, "--backend", "cuda", "--kv-type", kv,
               "-n", str(tokens), "--threads", "1", "-t", "0"]
    else:
        log.unlink(missing_ok=True)
        cmd = [ENGINES[engine], "-m", model, "-p", prompt, "-c", "4096", "-n", str(tokens),
               "-t", "1", "--single-turn", "-ctxcp", "0", "-ub", "2048", "--reasoning", "off",
               "--temp", "0", "-ctk", kv, "-ctv", kv, "--spec-type", "draft-mtp" if mtp else "none",
               "--log-file", log, "--verbosity", "3"]
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout = result.stdout.decode(errors="replace")
    diagnostic = result.stderr.decode(errors="replace")
    if engine != "houtou" and log.exists():
        diagnostic += "\n" + log.read_text(errors="replace")
    if engine == "houtou":
        pp = re.search(r"^Prefill: .*?\(([\d.]+) tok/s\)", stdout, re.M)
        tg = re.search(r"^Generate: .*?\(([\d.]+) tok/s\)", stdout, re.M)
        prompt_count = re.search(r"^Prefill: (\d+) tokens", stdout, re.M)
        output_count = re.search(r"^Generate: (\d+) tokens", stdout, re.M)
        draft = re.search(r"^Spec: .*?proposed=(\d+) accepted=(\d+)", stdout, re.M)
        acceptance = f"{draft[2]}/{draft[1]}" if draft else None
    else:
        pp = re.search(r"\[ Prompt: ([\d.]+) t/s", stdout)
        tg = re.search(r"Generation: ([\d.]+) t/s", stdout)
        prompt_count = re.search(r"prompt eval time =[^/]+/\s*(\d+) tokens", diagnostic)
        output_count = re.search(r"(?<!prompt )\beval time =[^/]+/\s*(\d+) tokens", diagnostic)
        draft = re.search(r"\(\s*(\d+) accepted /\s*(\d+) generated\)", diagnostic)
        acceptance = f"{draft[1]}/{draft[2]}" if draft else None
    if result.returncode or not pp or not tg or (mtp and not acceptance):
        detail = (diagnostic + "\n" + stdout)[-2400:]
        raise RuntimeError(f"exit={result.returncode}, incomplete timing or draft counters\n{detail}")
    counts = f"{prompt_count[1]}/{output_count[1]}" if prompt_count and output_count else "-"
    return pp[1], tg[1], counts, acceptance or "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--tokens", type=int, default=1200)
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    parser.add_argument("--kv", nargs="+", choices=KV_TYPES, default=KV_TYPES)
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("--tokens must be at least 2 to measure decoding")
    prompt = (ROOT / "testdata/tea-essay.txt").read_text().strip()
    failed = False
    print("engine   KV     mode       prefill t/s  decode t/s    prompt/output   accepted/proposed", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        for kv in args.kv:
            for engine in args.engines:
                for mtp in (False, True):
                    label = f"{engine:8} {kv:6} {'MTP' if mtp else 'plain':8}"
                    try:
                        pp, tg, counts, acceptance = run(engine, args.model, prompt, args.tokens, kv, mtp, Path(tmp))
                        print(f"{label} {pp:>11} {tg:>11}   {counts:>14}   {acceptance}", flush=True)
                    except (OSError, RuntimeError) as exc:
                        print(f"{label} FAILED\n{exc}", file=sys.stderr, flush=True)
                        failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
