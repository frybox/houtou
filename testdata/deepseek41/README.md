# DeepSeek-V4.1-Flash 文本主干数值夹具

`ht-ds41-tiny.gguf` 是单分片 GGUF，143 个张量，权重按固定序列
`((i * 37 + 11) % 101 - 50) / 128` 生成（精确的 2 的幂分母，便于逐位复现）。
模型配置为 5 层、hidden=32、4 个路由专家取 2、2 个共享专家槽位实际 1 个共享专家、
4 路超连接、2 个注意力分组；压缩比例为 `[0,2,2,1,1]`，KV 源层 `[1,3]`，
索引源层 `[1,2,3,4]`，候选块源层 `3`；Engram 位于层 1（ngram=3、2 头、
head_dim=32，表张量用 ggml type 43 的 Unsloth MXFP8 布局：每块 1 字节 E8M0
缩放 + 32 字节 E4M3）。因此夹具同时覆盖：滑动窗口回绕、比例 2 压缩器与未满组
暂存、比例 1 压缩器、共享 KV/索引缓存的跨层复用、索引器 top-k 与候选块掩码、
Engram 哈希（含序列起点 pad）、超连接 Sinkhorn、sqrt-softplus 路由 MoE。

`logits.f32` 是独立纯 Python 参考实现（逐表达式对照 `maya` 的
`tools/ds4/ref.py` / DeepSeek 官方 `inference/model.py`，同一组确定性权重）
对 token 序列 `3 5 7 2 9 4 11 6` 逐位置输出的全部 32 个 logits（小端 F32，
8 行）。`make test` 用 `src/engines/deepseek41.zig` 的逐 token 前向逐位置比对，
当前最大绝对误差约 1e-7。
