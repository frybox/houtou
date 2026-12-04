# Qwen4 文本主干数值夹具

两个 GGUF 分片合计包含 57 个 F32 张量，使用固定种子 41 生成的小型随机权重。模型有两路超连接、一个带 PLE 的 GDN 层和一个 QSA 层。QSA 每两行组成一个池，预算为四行。每个 MoE 层从四个路由专家中选两个，另有一个共享专家。两片均由 llama.cpp 的 GGUFWriter 输出。

`logits.f32` 是 llama.cpp `59b716523` 的 CPU 参照，使用单序列、F16 KV、每次向 `llama_decode` 输入一个词元。输入 ID 为 22 至 31，文件逐行保存 `llama_get_logits_ith(ctx, -1)` 的全部 256 个小端 F32 值。`make test` 逐行检查归一化均方误差，覆盖空历史、完整池、部分池、首次超出预算及后续递推。
