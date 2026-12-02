# Inkling 2 Mini 与 Qwen3.8-27B 的单卡普通解码对比

2026-12-02，在同一张 RTX 4090 D 上运行 `make cuda` 构建的 houtou。两份目标 GGUF 均为 `UD-IQ3_XXS`。使用 f16 KV、贪心解码、1 个 CPU 工作线程，关闭 DSpark 和 MTP。每个模型用自己的聊天模板和分词器处理 `testdata/tea-essay.txt`，每轮固定生成 64 个 token。每次启动一个进程，取引擎报告的 prefill 和生成时间，排除加载时间。三轮运行顺序为 Inkling/Qwen、Qwen/Inkling、Inkling/Qwen。

| 模型 | 输入 token | 三轮 prefill（秒） | 三轮生成（秒） | prefill 中位数（tok/s） | 生成中位数（tok/s） |
|---|---:|---|---|---:|---:|
| Inkling-2-Mini-UD-IQ3_XXS | 701 | 23.703 / 23.813 / 23.764 | 4.162 / 4.150 / 4.162 | 29.50 | 15.38 |
| Qwen3.8-27B-UD-IQ3_XXS | 517 | 0.346 / 0.349 / 0.343 | 0.983 / 0.983 / 0.983 | 1494.22 | 65.11 |

在当前实现和这份输入上，Qwen 的 prefill 吞吐约为 Inkling 的 50.7 倍，生成吞吐约为 4.23 倍。两个模型对相同文本切出的 token 数不同，处理整份提示词的时间可直接看表中的秒数。

```sh
make cuda
CUDA_VISIBLE_DEVICES=5 make bench-inkling-qwen27b
```

`CUDA_VISIBLE_DEVICES` 可设为本机所用卡号。通过 `BENCH_ARGS="--tokens 128 --repeats 5 --prompt-file 路径"` 可更换输出预算、轮数和提示词。脚本在提前 EOS 或计时缺失时会报错，以保持各轮输出长度可比。
