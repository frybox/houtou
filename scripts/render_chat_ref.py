"""用真实 GGUF 模板生成逐字节对拍用的 prompt。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.exceptions import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment


class GenerationBlock(Extension):
    # generation 标记用于训练时标注助手区间，推理文本保留块内所有字节。
    tags = {"generation"}

    def parse(self, parser):
        token = next(parser.stream)
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(token.lineno)


def raise_exception(message):
    raise TemplateError(message)


def tojson(value, ensure_ascii=False, **kwargs):
    # 模型模板可指定排序和紧凑分隔符，JSON 保留原始 Unicode。
    return json.dumps(value, ensure_ascii=ensure_ascii, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--cli", default="zig-out/bin/houtou")
    args = parser.parse_args()

    source = subprocess.check_output([args.cli, args.model, "--chat-template"])
    env = ImmutableSandboxedEnvironment(extensions=[GenerationBlock], trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = tojson
    context = json.loads(args.fixture.read_text(encoding="utf-8"))
    prompt = env.from_string(source.decode("utf-8")).render(**context)
    sys.stdout.buffer.write(prompt.encode("utf-8"))


if __name__ == "__main__":
    main()
