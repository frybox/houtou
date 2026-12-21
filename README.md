# houtou

> **本项目已停止开发（封版）。** houtou 的全部代码、文档与历史已迁移合入悟空（`wukong`）项目，作为单一 `wukong` 可执行文件的调推一体引擎；后续开发、问题修复与发布均在 wukong 仓库进行。本仓库仅保留作历史参考，不再接受新功能或修复。

houtou 支持 Qwen3、Qwen3.5、Qwen4、DeepSeek-V4.1-Flash（`deepseek41`，含超连接、压缩稀疏注意力、Engram 与 MoE）和 Inkling 2 Mini 的 GGUF 推理，提供 CPU 和 CUDA 后端。对话与 HTTP 接口的运行示例见 [对话 API 文档](docs/chat-api.md)。

DeepSeek-V4.1-Flash 引擎位于 `src/engines/deepseek41.zig`：读取 `deepseek41.*` GGUF 元数据（兼容 Unsloth `ple.*`/Engram 布局与 ds4 的 `engram.*` 命名），支持 7 分片模型、每层超连接（mHC）、滑动窗口 + 压缩 KV + 两级索引器的稀疏注意力、Engram 词级注入（MXFP8/Q6_K 等表布局）、384 专家 sqrt-softplus 路由 MoE 与共享专家；稠密投影走 `MatvecContext`（CPU/CUDA），路由专家走主机 mmap 计算。预填目前逐 token 前向；官方 Jinja 模板暂由 `chat/template.zig` 的 `renderDeepseek41` 简化渲染纯文本对话（工具调用/多模态模板特性返回不支持）。

`houtou` 同时作为悟空的本地调推一体引擎（推理与 LoRA 微调），由悟空按本机硬件从女娲目录选择版本。产品方向、需求、设计与工作计划见：

- [产品方向](docs/product-direction.md)
- [调推一体需求](docs/requirements.md)
- [调推一体设计](docs/tuning-design.md)
- [调推一体工作计划](docs/tuning-plan.md)

以下记录 GGUF 解析里程碑的验收方法与实测结果。

## 状态

| 项 | 状态 |
|---|---|
| GGUF v2/v3 header + KV metadata + tensor info | 完成 |
| mmap 读取（不整体载入内存） | 完成 |
| 未知 `ggml_type` 硬报错 | 完成 |
| 布局自检 `data_offset + Σalign_up(bytes) == file_size` | 完成 |
| 与 gguf-py 逐项对拍（0.8B-Q8_0 / 4B-IQ4_NL） | 通过，零差异 |
| 单元测试 | 8/8 |

## 构建与运行

```bash
make cpu
./zig-out/bin/houtou /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf          # 长字符串截断
./zig-out/bin/houtou /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf --full   # 全部展开
```

输出结构：

```
file <path>
file_size / version / tensor_count / metadata_kv_count / alignment
tensor_info_end / data_offset / sum_aligned_bytes
check data_offset+sum == file_size : OK

=== metadata (N) ===
  0 general.architecture = "qwen35"
  ...
 12 tokenizer.ggml.tokens = ARRAY<STRING> len=248320 "..." "..." ... (248304 more)

=== tensors (N) ===
name                                         type     dims                 offset   abs_offset        bytes
blk.0.attn_q.weight                          Q8_0     [2048,1024]         ...
```

`offset` 是文件里存的**原始字段**（相对数据区起点）；`abs_offset = data_offset + offset`
是文件内绝对位置。gguf-py 的 `tensor.data_offset` 打印的是后者，两者都对，只是口径不同。

## 一键验收

```bash
tests/run_acceptance.sh /mnt/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf
```

它会：① `zig build test`；② 用 gguf-py 生成参考 dump；③ 跑 zig 打印；
④ 逐项比对 header / metadata / 每个 tensor 的 名字·类型·维度·offset·字节数；
⑤ 对 tokens / merges / token_type 三个大数组做逐元素比对。

## 实测结果（Qwen3.5-0.8B-Q8_0.gguf）

```
version=3  tensor_count=320  metadata_kv_count=46  alignment=32  data_offset=10961920
check data_offset+sum == file_size : OK        (sum=800881920, file=811843840)
类型分布: F32 133, Q8_0 187                    ← 混合精度，逐张量按类型算字节数
vocab_size=248320  n_merges=247587
token_type 直方图: {1: 248044, 3: 27, 4: 6, 5: 243}
```

架构关键 KV（`general.architecture = "qwen35"`）：

```
qwen35.block_count                   24      qwen35.embedding_length        1024
qwen35.feed_forward_length           3584    qwen35.context_length          262144
qwen35.attention.head_count          8       qwen35.attention.head_count_kv 2
qwen35.attention.key_length          256     qwen35.attention.value_length  256
qwen35.rope.freq_base                1e7     qwen35.attention.layer_norm_rms_epsilon 1e-6
qwen35.ssm.conv_kernel               4       qwen35.ssm.state_size          128
qwen35.ssm.group_count               16      qwen35.ssm.time_step_rank      16
qwen35.ssm.inner_size                2048
tokenizer.ggml.model "gpt2"   tokenizer.ggml.pre "qwen35"
tokenizer.ggml.eos_token_id 248046   tokenizer.ggml.padding_token_id 248055
```

> 注意：词表是 248320，无 `bos_token_id` 键（不要沿用 Qwen3-0.6B 的 151643/151645）。

张量结构印证了 Qwen3.5 的**混合层型** `LLLF` 循环 ×6 = 24 层：

- **18 层 GDN 线性注意力**：`ssm_a`(F32[16]) `ssm_alpha/ssm_beta`(Q8_0[1024,16])
  `ssm_dt.bias`(F32[16]) `ssm_conv1d.weight`(F32[4,6144]) `ssm_norm.weight`(F32[128])
  `ssm_out.weight`(Q8_0[2048,1024]) `attn_qkv.weight`(Q8_0[1024,6144]) `attn_gate.weight`(Q8_0[1024,2048])
- **6 层全注意力**：`attn_q/k/v`、`attn_q_norm`/`attn_k_norm`、`attn_output`
- 所有层都有：`attn_norm`、`post_attention_norm`、`ffn_gate`/`ffn_up`/`ffn_down`
- 顶层：`token_embd.weight` [1024,248320]、`output_norm.weight`


## 跨文件鲁棒性

`/mnt/Qwen3.5-4B-GGUF/` 与 `/mnt/Qwen3.5-0.8B-GGUF/` 下 21 个文件（含 mmproj 视觉侧文件）
全部解析成功、恒等式全部成立，覆盖的量化类型包括：

```
F32 F16 BF16 IQ2_XXS IQ2_M IQ3_XXS IQ4_NL IQ4_XS
Q3_K_S Q3_K_M Q4_0 Q4_1 Q4_K_S Q4_K_M Q5_K_S Q5_K_M Q6_K Q8_0
以及 UD 动态量化（UD-IQ2_M / UD-Q2_K_XL / UD-Q3_K_XL …）
```

其中 4B-IQ4_NL 与 gguf-py 逐项对拍亦为零差异（426 张量，5 种类型混用）：
`F32 177, IQ4_NL 168, Q5_K 32, Q8_0 48, Q6_K 1`。

## 错误处理

CLI 对以下情况给出可读信息并以 `rc=1` 退出，不 panic、不打印 Zig 回溯：

| 输入 | 输出 |
|---|---|
| 相对路径 | 正常工作（`openFileAbsolute` 遇相对路径会 assert，故用 `cwd().openFile`） |
| 空文件 | `error: '<path>' is empty` |
| 非 GGUF 文件 | 报 `BadMagic` 并打印前 4 字节与期望值 |
| 截断的 GGUF | 报 `UnexpectedEof` |
| 头部合法但数据区对不上 | 报 `SizeMismatch`（提示"tensor 尺寸铺不满数据区"） |
| 未知 ggml_type | 硬报错，拒绝猜测宽度 |
| 文件不存在 | `error: cannot open '<path>': FileNotFound` |

## 目录

| 路径 | 职责 |
|---|---|
| `src/main.zig`、`src/cli/` | 命令分派、推理参数、GGUF 查看与聊天模板诊断 |
| `src/root.zig` | Zig 库的公共接口 |
| `src/engines/` | 各模型的前向与生成、公共生成循环、草稿模型 |
| `src/backend.zig`、`src/backends/` | 执行接口、CPU 与 CUDA 实现及各自的 kernel |
| `src/gguf.zig`、`src/tokenizer/` | GGUF 格式解析、分词与解码 |
| `src/chat/`、`src/vision/` | 对话模板和输出解析、图像解码与视觉编码 |
| `src/server/` | HTTP 服务、各 API 协议的请求解析与响应编码 |
| `src/tests/` | Zig 模块内跨组件测试、C kernel 对拍与独立标量参照，由 `src/root.zig` 登记 |
| `tests/`、`testdata/` | 进程级验收脚本与参考输出、不同测试共用的输入和期望值 |
| `scripts/`、`tools/` | 数据生成、基准和模型辅助脚本，以及独立 CUDA 验证工具 |
| `docs/` | 模型与量化格式规范、项目文档、性能分析 |


## 踩过的坑

1. **tensor 的 `dims` 是 u64**，而 `n_dims` 是 u32。按 u32 读会让 tensor info 区整体错位，
   报出莫名其妙的 `UnknownValueType`。此坑已由单元测试钉死。
2. **未知 `ggml_type` 必须报错**，不能按默认宽度跳过——否则后续解析全部错位，且是静默错误。
3. **`dims` 最内维在前**，与 PyTorch 相反。
4. **混合精度**：同一个文件里 norm 是 F32、权重是 Q8_0，必须逐张量按 `tensor_type` 算字节数。
5. **`offset` 语义**：规范里是相对数据区，gguf-py 暴露的是绝对值。

## 交互式终端界面（TUI）

`houtou tui` 提供一个仿 Strata 监控风格的交互式对话终端：深色/浅色主题、圆角面板、流式输出、
实时会话与性能面板、上下文占用条和输出趋势图，推理与取消都在工作线程里执行。对话中的
围栏代码块按语言进行语法高亮，上下文占用百分比显示一位小数，输入光标使用终端硬件
光标以配合中文输入法候选栏定位。

```bash
./zig-out/bin/houtou tui <file.gguf> [-n N] [--ctx-size N] [-t T] [-k K] [-p P] [-s SEED] \
    [--threads N] [--backend cpu|cuda] [--kv-type f16] [--adapter FILE|active] [--no-spec]
```

操作方式：

| 按键 | 作用 |
|---|---|
| `Enter` | 发送消息 |
| `Ctrl+C` | 生成中停止；空闲时清空输入，空输入时退出 |
| `↑` / `↓` | 浏览已发送消息历史 |
| `PgUp` / `PgDn`、鼠标滚轮、`Ctrl/Shift/Alt+↑/↓` | 滚动对话记录；流式输出时保持当前视口 |
| `Ctrl+T` | 切换深色 / 浅色主题 |
| `Ctrl+L` | 清空对话与上下文 |
| `F1` | 打开/关闭帮助浮层（也可输入 `/help`） |
| `Ctrl+U` / `Ctrl+W` | 删除光标前内容 / 删除前一个词 |

斜杠命令：`/clear`、`/system TEXT`、`/temp F`、`/topk N`、`/topp F`、`/seed N`、`/n N`、`/stats`、`/help`、`/quit`。
终端宽度不足 100 列时自动折叠右侧信息栏，把速率与上下文显示在对话标题行；设置
`HOUTOU_TUI_ASCII=1` 可强制使用 ASCII 边框与符号。TUI 需要 stdin/stdout 都是交互式终端；
重定向输入时会给出明确报错，不会破坏管道用法。
