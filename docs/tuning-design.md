# houtou 调推一体设计

> 状态：2026-12-16 设计草案，已按首轮确认结果更新；待评审后进入实现。
> 关联：[产品方向](product-direction.md)、[需求](requirements.md)、[调推一体工作计划](tuning-plan.md)。
> 悟空侧合同文档：`/mnt/llm-dev/wukong/docs/product-goals.md`、`/mnt/llm-dev/wukong/docs/hardware-selection.md`。

本文描述 houtou 在现有 GGUF 推理引擎基础上增加 **LoRA 调推一体** 的总体设计。核心约束是：冻结量化基座、独立 adapter、Zig + C/CUDA、无 Python、消费级显存可闭环、悟空从女娲拉取并按硬件选择版本。

## 1. 总体架构

```text
┌─────────────────────────────────────────────────────────────────────┐
│ 悟空（wukong）                                                       │
│ 硬件探测 → 女娲目录选型 → 拉取 houtou 构建与模型 → 托管 houtou 进程      │
│ 任务执行/如意验证 → 收集验证结果 → 触发调推窗口 → 读取评测与清单        │
└───────────────┬─────────────────────────────────────────────────────┘
                │ 能力清单 / CLI 或控制接口 / 共享事件日志与 manifest
┌───────────────▼─────────────────────────────────────────────────────┐
│ 猴头（houtou）                                                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │ 推理引擎      │  │ Adapter 运行时│  │ 反馈与数据     │              │
│  │ run/chat/    │  │ 旁路叠加/切换 │  │ JSONL→过滤→    │              │
│  │ serve        │  │ 版本校验      │  │ 数据集 manifest│              │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘              │
│         └─────────────────┼─────────────────┘                      │
│                    ┌──────▼───────┐   ┌──────────────┐             │
│                    │ 训练内核/调度 │   │ 评测与门禁     │             │
│                    │ LoRA/AdamW/  │◄──┤ Golden Set/   │             │
│                    │ 反向/Checkpoint│   │ 对比/切换/回滚 │             │
│                    └──────────────┘   └──────────────┘             │
│  基座 GGUF（只读） + 独立 adapter（FP16/BF16） + 设备/主机显存 Arena    │
└─────────────────────────────────────────────────────────────────────┘
```

### 1.1 进程与职责

- **推理进程**：保持现有 `houtou run/chat/serve` 与模型加载；新增 adapter 加载、旁路前向和活动 adapter 切换。
- **调推进程/子命令**：建议先实现为同一二进制的子命令 `houtou tune`、`houtou eval`、`houtou caps`，由悟空在空闲窗口以独立进程拉起。这样训练可利用完整 GPU 显存、训练崩溃不拖垮推理服务，也便于显存预算隔离。若后续需要零拷贝复用基座显存，再评估同进程协调，但不作为第一版前提。
- **调度**：悟空负责决定何时训练（空闲、样本量、用户策略）；houtou 独立运行时也可提供本地调度器读取同一事件日志并执行相同状态机。两者使用同一套文件/manifest 协议。
- **验证器**：如意语法/类型/执行/测试由悟空或外部命令提供；houtou 只读取验证结果或调用外部验证命令，不实现如意解析。

## 2. 与悟空 / 女娲的接口契约

### 2.1 能力声明（`capabilities.tuning`）

女娲目录中的 houtou 构建条目在现有 `capabilities` 下增加可选对象（schema 1 兼容扩展；悟空当前解析器会忽略未知字段，后续实现解析与排序）：

```json
{
  "capabilities": {
    "quant_types": ["F16", "Q8_0", "Q4_K_M", "IQ3_XXS"],
    "model_architectures": ["qwen35", "qwen4exp"],
    "max_context": 131072,
    "partial_offload": true,
    "tensor_split": false,
    "tool_calling": true,
    "tuning": {
      "supported": true,
      "methods": ["lora"],
      "adapter_formats": ["gguf"],
      "adapter_dtypes": ["f16", "bf16"],
      "base_quant_types": ["F16", "Q8_0", "Q4_K_M", "IQ3_XXS"],
      "host_offload": true,
      "gradient_checkpointing": true,
      "chunked_cross_entropy": true,
      "gradient_accumulation": true,
      "lora_dropout": true,
      "max_seq_len": 4096
    }
  }
}
```

模型条目增加可选的 `tuning` 元数据：

```json
{
  "id": "qwen3-8-27b-iq3xxs",
  "tuning": {
    "supported": true,
    "methods": ["lora"],
    "adapter_format": "gguf",
    "default_rank": 8,
    "max_rank": 16,
    "default_alpha": 16,
    "default_dropout": 0,
    "targets": ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"],
    "train_min_vram_bytes": 0,
    "train_recommended_vram_bytes": 0,
    "host_offload_required": false,
    "notes": "数值为待实测占位；发布目录必须填写实测值"
  }
}
```

约定：

- `capabilities.tuning` 缺失或 `supported=false`：该 houtou 构建只作推理。
- 模型条目 `tuning` 缺失：悟空默认按不支持调推处理，仍可用于推理。
- 实际发布时 `train_min_vram_bytes` / `train_recommended_vram_bytes` 必须由 houtou 基准测量填入，不能写占位值冒充。
- `targets` 使用 houtou 逻辑模块名；对于 `qwen4exp` 的 SelfForge 风格共享模块集合（见 §4.5），目录中列出逻辑名并可按模型区分。默认 rank/alpha/dropout 同样按模型：`qwen35` 默认 8/16/0，`qwen4exp` 默认 64/128/0.05。
- 悟空侧选型规则（详见 `wukong/docs/hardware-selection.md`）：在满足硬性条件后，若调推模式开启，优先选择 `capabilities.tuning.supported=true` 且模型 `tuning.supported=true` 的组合；若显存不足，可退回仅推理或选择更小模型/尾部层配置，并明确提示。

### 2.2 模型与 adapter 清单

模型标识使用 `id + sha256 + arch + quant + file(s)`；adapter 清单（`adapter-manifest.json`）至少包含：

```json
{
  "schema": 1,
  "adapter_id": "adapter-0007",
  "parent_adapter_id": "adapter-0006",
  "base": {
    "model_id": "qwen3-8-27b-iq3xxs",
    "arch": "qwen35",
    "quant": "IQ3_XXS",
    "sha256": "...",
    "files": ["..."]
  },
  "format": "gguf",
  "method": "lora",
  "rank": 8,
  "alpha": 16,
  "targets": ["attn_q", "..."],
  "dtype": "f16",
  "file": "adapter-0007.gguf",
  "sha256": "...",
  "dataset": {
    "manifest_sha256": "...",
    "spec_hash": "...",
    "compiler_version": "..."
  },
  "training": {
    "steps": 0,
    "tokens": 0,
    "lr": 0.0002,
    "seed": 0,
    "peak_vram_bytes": 0,
    "duration_ms": 0,
    "created_at": "..."
  },
  "eval": {
    "golden_set_id": "...",
    "metrics": {}
  },
  "status": "candidate"
}
```

活动版本通过原子替换的指针（例如 `active` 软链接或 `active.json`）指向某个 adapter manifest；回滚只是把指针指回上一版本。基座 GGUF 不参与替换。

### 2.3 反馈事件合同

共享事件日志采用追加型 JSONL，每行一个事件，最小字段：

```json
{
  "schema": 1,
  "event_id": "uuid/递增值",
  "trace_id": "与任务/请求关联",
  "ts": 0,
  "kind": "request|response|verify|test|feedback",
  "model": {
    "base_id": "...",
    "base_sha256": "...",
    "adapter_id": "...",
    "adapter_sha256": "..."
  },
  "prompt_hash": "...",
  "output_tokens": [1, 2, 3],
  "verifier": {
    "name": "ruyi",
    "version": "...",
    "stage": "verify|compile|run|test",
    "result": "pass|fail|error",
    "error_kind": "..."
  },
  "repair_of": "event_id"
}
```

- **已确认的默认策略**：
  - **状态根目录**：`WUKONG_HOME` 环境变量可覆盖；Linux 默认 `${XDG_STATE_HOME:-$HOME/.local/state}/wukong`，macOS 默认 `$HOME/Library/Application Support/wukong`，Windows 默认 `%LOCALAPPDATA%\wukong`。目录权限 0700、文件 0600，全流程本地，不上传。
  - **目录布局**：
    ```text
    $WUKONG_HOME/tuning/
      events/events.jsonl                # 活动追加日志；悟空写验证事件，houtou 只读
      events/events-YYYYMMDD-N.jsonl     # 轮转归档
      datasets/<dataset_id>/dataset.jsonl + manifest.json   # houtou 写
      runs/<run_id>/...                  # 训练检查点/日志；houtou 写
      adapters/<adapter_id>/adapter.gguf + manifest.json + eval.json   # houtou 写
      adapters/active.json               # 活动指针（临时文件+原子重命名）；悟空写
      locks/                             # 训练/切换互斥锁
      golden/                            # 只读 Golden Set；由悟空/如意侧提供，houtou 只读引用
    ```
  - **写入权**：悟空写 `events/`、`adapters/active.json` 与提供 `golden/` 路径；houtou 写 `datasets/`、`runs/`、`adapters/<id>/` 候选文件与评测报告；houtou 不修改事件日志与活动指针。独立开发模式使用 `~/.local/state/houtou` 下的同类目录结构，不替代正式集成路径。
  - **采集模式默认 `verified`**：只对验证通过的轨迹保留完整训练文本/token 序列；未验证或被拒绝的交互只保留哈希、错误类别、模型/adapter 版本和耗时。可通过配置切到 `all`（全部保留，需显式开启）或 `none`。
  - **保留策略**：事件日志默认保留 30 天或总大小 2 GiB（先到先清理最旧归档，保留活动文件）；数据集保留最近 20 份或 90 天；adapter 保留活动版、上一版和最近 3 个候选（候选超过 14 天清理）；训练检查点保留最近 2 份或 7 天。阈值可配置。
  - **脱敏与上限**：可选字段级脱敏规则；单字段超 64 KiB 截断并记录标记；不记录鉴权头、API key 等敏感信息。
- 悟空在任务完成后将如意验证结果写到同一契约；houtou 的推理请求记录带相同的 `trace_id`，便于关联。数据集与 adapter manifest 中记录规范/编译器版本或哈希，保证可复现。
- 并发与原子性：`tuning.locks/` 下用单实例训练锁防止并发训练；所有候选文件先写临时名，校验（大小/哈希/读回）后原子重命名；活动指针原子替换。

### 2.4 CLI 草案

现有命令不变；新增接口先作为设计目标，在实现阶段按里程碑落地：

```sh
# 能力清单（供女娲目录与悟空选型）
houtou caps --json

# 推理时加载 adapter
houtou run MODEL PROMPT --adapter active.gguf
houtou serve MODEL --adapter active.gguf --port 8080

# 离线微调（qwen35 默认示例；qwen4exp 默认 rank=64/alpha=128/dropout=0.05）
houtou tune MODEL.gguf --events "$WUKONG_HOME/tuning/events/events.jsonl" \
  --out adapter-0007.gguf --rank 8 --alpha 16 --dropout 0 \
  --targets attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down \
  --seq 1024 --accum 16 --lr 2e-4 --steps 200 --seed 42 --max-vram 20GB

# 固定评测（候选 vs 当前；Golden Set 由悟空/如意侧提供）
houtou eval MODEL.gguf --adapter adapter-0007.gguf --golden "$WUKONG_HOME/tuning/golden/" --json

# 独立开发模式的版本切换/回滚（正式集成模式由悟空更新 active.json，houtou 按指针加载）
houtou adapter list
houtou adapter promote adapter-0007
houtou adapter rollback adapter-0006
```

`houtou` 不负责如意验证器的实现，也不定义 RuyiBench；`tune` 的输入是已经带验证结果的事件/数据集，或由调用方提供外部验证命令的路径。

## 3. Adapter 设计与推理旁路

### 3.1 数学定义

对基座线性层权重 `W`（形状 `[out, in]`，以 GGUF 行布局存储，量化权重只读），LoRA 为：

```text
h = x · A          # A: [in, rank]
y = W_q · x + s · (h · B)   # B: [rank, out], s = alpha / rank
```

- `A` 随机初始化（小方差），`B` 零初始化；因此初始化时 `y = W_q x`，无 adapter 或空 adapter 与基座逐值一致。
- `A`、`B` 存储为 FP16 或 BF16（adapter 文件精度），训练时 `A/B` 主权重及 AdamW 状态使用 FP32。
- 推理时基座仍走现有量化 matvec/mmq 内核；低秩分支用小型 dense GEMM（可复用现有 cuBLAS 路径或专用内核）。decode（tokens=1）与 prefill/verify（tokens>1）都按 `[tokens, in] · A · B` 计算。

### 3.2 GGUF adapter 文件

采用 GGUF adapter 约定（已确认），与 llama.cpp 生态命名对齐以便离线检查与工具互通：

- 元数据：`general.type = "adapter"`、`adapter.type = "lora"`、`adapter.lora.alpha`；houtou 扩展字段记录 `adapter.base.arch`、`adapter.base.quant`、`adapter.base.sha256`、`adapter.lora.rank`、`adapter.lora.targets`、`adapter.lora.dtype`、`adapter.lora.dropout`（训练记录）等。
- 张量：与基座张量同名配对，`<tensor_name>.lora_a` 与 `<tensor_name>.lora_b`；维度与基座张量核对，加载时拒绝维度不符、基座哈希不符的 adapter。对 GGUF 中融合存储的物理张量（见 §4.5），adapter 可携带物理张量名 + 输出切片范围，或写作逻辑模块名并在加载时解析为物理张量切片。
- 由 Zig/C 直接读写 GGUF，不依赖 Python 转换脚本；首版允许专用最小 GGUF writer/reader，测试覆盖往返读写与校验失败路径。兼容性测试至少覆盖 llama.cpp `convert_lora_to_gguf.py` 产物的元数据/张量命名检查（不依赖 Python 运行期）。

### 3.3 旁路接入点与热切换

- 在引擎的线性层封装处按配置选择目标模块，不改变未命中层；adapter 只加载目标层的低秩参数，显存随 rank 和目标层数线性增长。
- **CUDA 图**：houtou 的 decode/verify 可能有显式捕获图。实现时给 adapter 参数分配固定地址的设备缓冲；切换时更新该缓冲内容并保持地址不变，避免使图失效；若必须改变缓冲布局，则在受控时机放弃并重建图。不能出现图内旧指针与新 adapter 错配。
- **切换一致性**：维护当前请求代际；切换只在新请求开始时生效，正在进行中的请求继续使用旧版本直至完成。切换失败（文件损坏、哈希不符、维度不符）保留当前版本并返回错误。
- **无 adapter 等价性**：推理路径在 `--adapter` 缺省时完全走旧代码；加载 B=0 adapter 时，低秩分支计算结果为 0（实现上可直接跳过或验证为逐位一致，测试要求 logits 相等）。

## 4. LoRA 训练架构

### 4.1 冻结基座与反向范围

基座权重 `W_q` 永远只读，不计算 `dW`。对每个线性层，若该层有 LoRA：

```text
forward:  y = W_q x + s · (x A B)
backward: dB = (s · (x A))^T dY
          dA = (s · x)^T (dY B^T)
          dX_base = dY · W_q^T            # 需要量化权重的转置乘
          dX_lora = s · (dY B^T) A^T
          dX = dX_base + dX_lora
```

因此新增工作分三类：

1. **量化基座的转置乘法**：`dX = dY · W_q^T`。现有推理内核是“激活 × 权重行”的点积方向；必须新增转置量化 GEMM（按块反量化/片上反量化后乘），覆盖目标模型使用的量化类型（先 `IQ3_XXS`、`Q8_0`、`F16/F32` 等）。MoE 只对当前路由选中的专家执行对应转置乘。
2. **LoRA 低秩矩阵的小型 GEMM 与梯度**：`A/B` 的矩阵乘可用 cuBLAS 或专用小矩阵内核；训练主权重/梯度/优化器状态用 FP32。
3. **模型结构的反向算子**：见下节。冻结层虽然不更新参数，但必须把 `dX` 正确传回前面的层；不能跳过。

### 4.2 按架构需要的反向算子

#### 通用算子

- RMSNorm / L2Norm（前向保存或重算均方倒数，反向对输入和权重；权重冻结时只算 `dX`，若 LoRA 不作用于 norm 权重的运行时 scale 也需正确）；
- RoPE（含 Qwen 的 partial rotary 与 mRoPE 位置，反向旋转）；
- 因果注意力（GQA/MQA、输出门控、缩放；可用重算 scores 避免存储 `[H,S,S]`）；
- SwiGLU / SiLU / Sigmoid / 乘法 / 加法残差；
- embedding 查表（基座 embedding 冻结，只需梯度传播到前面的输出侧；若训练 embedding 则另行定义，首期不训练）；
- 最终 norm + lm_head + 分块融合交叉熵；
- 输出 logits 的采样/评测路径保持确定性。

#### `qwen35`（Qwen3.5 / Qwen3.8-27B）

- 层型：65 层中 16 层全注意力（每 4 层一个），其余 49 层为 GDN 线性注意力；最后一层（索引 64）也是 GDN。
- GDN 相关反向：因果卷积 `conv1d`（kernel=4）、`l2norm`、门控归一化（先 L2 归一化再乘 gate）、状态递推/块形式和输出门控。首版可用逐 token 递推反向验证数学正确性；性能不足再实现块状/分块反向（与现有 WY 块前向对应）。
- 推理/前向融合 kernel 不能直接提供反向所需中间量；训练路径使用非融合或“保存边界输入 + 重算”的训练前向，保证数值一致。
- 若目标模块只在最尾部若干层，反向可以只覆盖尾部；但一旦在较早层挂 LoRA，就必须实现从输出到该层的全部反向（包括 GDN）。

#### `qwen4exp`（Qwen4-35B-A3B / Qwen3.8-Flash-Next）

- 基础块：HC（Hyper-Connections）前后注入与门控、注意力/GDN、共享专家、路由专家、PLE（per-layer token embedding / n-gram 哈希嵌入）、输出 HC、最终 norm/lm_head。
- 默认采用 SelfForge-35B 的 Targeted MoE LoRA 策略（详见 §4.5）：冻结 Router、全部 Routed Experts（Qwen4-35B-A3B 256 个、Flash-Next 512 个）、PLE 表、norm、embedding、lm_head 与 MTP 头；LoRA 只挂在 19 类共享主干模块上。
- PLE：表默认冻结并驻留主机/mmap；反向需要把梯度从 PLE 应用路径传回主线（key/value 投影、conv、rmsnorm、dot/sigmoid 门控），以及按当前 token 的 ngram 索引正确路由；不更新哈希表权重（若将来训练 PLE 表，需单独设计稀疏更新）。
- MoE：Router 与 Routed Experts 冻结；反向仍需要根据前向选中的 `(expert_id, gate_weight)` 将 `dY` 乘路由权重，经对应专家权重的转置乘得到 `dX`。Router 权重梯度首版置零（冻结路由），但 `dX` 必须累加所有被选中专家的贡献；如需精确路由梯度，再加 router 小矩阵反向。
- 稀疏/压缩注意力与 indexer：前向按现有 qwen4exp 实现，反向按实际注意力选择路径实现；indexer 的投影属于共享模块（SelfForge 的 `index_qk_proj`），其反向需与注意力路径对齐；其余 indexer 仅作前向或按停止梯度处理，但需在验证用例里明确。
- Qwen4 的 NextN/MTP 头在调推首版不参与训练（加载时可禁用 MTP），避免额外反向图；需要时再单列 MTP 训练任务。

### 4.3 训练前向与反向的数值/内存策略

- **精度**：基座量化权重只读，按推理相同的反量化语义参与前向与反向；LoRA 主权重/梯度/AdamW 用 FP32；矩阵计算用 FP32 或 BF16/FP16（按算子基准选择），累加至少 FP32。
- **梯度检查点**：每层或每 2 层保存输入边界；反向时重算该层前向。对 MoE 重算会重复专家读取（尤其在主机卸载时），因此检查点粒度按模型/显存实测调整。
- **分块融合交叉熵**：lm_head 词表约 248,320，禁止物化 `[seq, vocab]` FP32 logits。按 token 分块（例如 64–256 token/块）计算 logits 投影、在线 logsumexp/softmax、loss 以及直接回写 `d_hidden`（`dY_head = softmax - onehot` 经 `W_head^T`）；若词表嵌入与 lm_head 共享，按模型 tied embedding 语义处理。
- **优化器**：AdamW（FP32 一阶/二阶矩）只存 LoRA 参数；支持学习率调度、梯度裁剪、梯度累积、断点恢复。首版不做权重衰减或默认 0。
- **显存 Arena**：推理的 KV/临时缓冲与训练的激活/梯度/重算缓冲分时管理；`--max-vram` 限制总预算；训练前释放推理缓存（独立进程天然隔离，同进程模式需显式释放）；启动前估算并在预算不足时拒绝。
- **确定性**：固定种子初始化与采样；并行归约的顺序在算子级别固定或记录容差；评测默认 greedy/固定种子。

### 4.4 反向验证方法

每个反向算子遵循现有仓库的测试纪律：

1. 用 f64 或有限差分在小型随机数据上对拍（含边界形状、非对齐长度、mask/位置值）；
2. 与逐 token 的参考实现比较（例如 GDN 反向 vs 逐 token 自动基准）；
3. 小样本过拟合：固定 1–10 条样本，验证 Loss 持续下降且输出可复现；
4. 端到端：零 adapter 输出与基座一致；训练后的 adapter 在推理路径复现训练的 logits/输出；
5. 量化基座转置 GEMM 分别对拍每个量化类型的标量参照与已知形状。

### 4.5 Targeted MoE LoRA 配置（qwen4exp，参考 SelfForge-35B）

**结论：`qwen4exp` 采用“只训练共享主干、冻结全部路由专家”的 Targeted MoE LoRA 策略。** 参考 SelfForge-35B 的公开做法：冻结 Qwen4-35B-A3B 的 256 个路由专家，只在 19 类共享模块上挂 rank-64 LoRA（r=64, alpha=128, lora_dropout=0.05）；adapter 约 889 MB；在 2×L40S 48 GB 上用 255 条 SFT（2 epochs，128 steps）接 134 组 DPO（2 epochs，68 steps），约 2 小时 24 分钟，将其 OptBench-v4 的 240 题 held-out CUDA kernel parity 从 174 提升到 189。该结果是作者自己的基准；本项目的效果以悟空提供的 RuyiBench 实测为准。

原因：稀疏 MoE 在小数据集上如果给所有路由专家都挂 adapter，会集中更新少数被命中的专家、造成路由偏移和通用能力退化；只训练所有 token 都经过的共享主干模块，adapter 小、训练快、遗忘风险低。

#### 逻辑模块与 GGUF 张量映射（`qwen4exp`）

| SelfForge 逻辑模块 | houtou GGUF / 加载名 | 说明 |
| --- | --- | --- |
| 全注意力 `q_proj` / `k_proj` / `v_proj` / `o_proj` | `attn_q.weight` / `attn_k.weight` / `attn_v.weight` / `attn_output.weight` | 仅全注意力层（Qwen4-35B-A3B 主干 10 层、Flash-Next 12 层）；Qwen4-35B 的 MTP 层不训练 |
| GDN `in_proj_qkv` | `attn_qkv.weight` | Qwen4-35B GGUF 可能融合为 `attn_qkv_gate.weight` 的 qkv 切片；Flash-Next 为独立 `attn_qkv.weight` |
| GDN `in_proj_z` | `attn_gate.weight` | Qwen4-35B 融合在 `attn_qkv_gate.weight` 的 gate 切片 |
| GDN `in_proj_a` | `ssm_alpha.weight` | Qwen4-35B 融合在 `ssm_beta_alpha.weight` 的 alpha 切片 |
| GDN `in_proj_b` | `ssm_beta.weight` | Qwen4-35B 融合在 `ssm_beta_alpha.weight` 的 beta 切片 |
| GDN `out_proj` | `ssm_out.weight` | 独立张量 |
| `index_qk_proj` | `indexer.q_proj.weight` + `indexer.k_proj.weight` | 全注意力层 indexer；GGUF 转换把 HF 单个 `index_qk_proj` 拆成 q/k 两个张量；adapter 需按切片/成对映射 |
| `key_proj` / `value_proj` | `ple_key.weight` / `ple_value.weight` | PLE 应用投影（HF `ple.key_proj` / `ple.value_proj`）；PLE 哈希表 `per_layer_token_embd.weight` 冻结 |
| `input_mix_weight_up` | `hc_attn_up.weight` / `hc_ffn_up.weight`（顶层 `output_hc_up.weight` 按配置） | HC 上投影；norm 冻结 |
| `input_mix_weight_down` | `hc_attn_down.weight` / `hc_ffn_down.weight` | Qwen4-35B 与 inject 融合为 `hc_*_down_inject.weight` 的 down 切片 |
| `block_inject_weight` | `hc_attn_inject.weight` / `hc_ffn_inject.weight` | Qwen4-35B 与 down 融合为 `hc_*_down_inject.weight` 的 inject 切片 |
| 共享专家 `gate_proj` / `up_proj` / `down_proj` | `ffn_gate_shexp.weight` / `ffn_up_shexp.weight` / `ffn_down_shexp.weight` | 共享专家 MLP |
| 共享专家门控 `shared_expert_gate` | `ffn_gate_inp_shexp.weight` | 共享专家门控向量/矩阵 |

**冻结项（不挂 adapter、不算权重梯度）**：Router `ffn_gate_inp.weight`；全部 Routed Experts `ffn_gate_exps.weight`、`ffn_up_exps.weight`、`ffn_down_exps.weight`；PLE 表 `per_layer_token_embd.weight`；token embedding 与 `output.weight`（lm_head）；全部 norm 权重；`ssm_conv1d`、`ssm_a`、`ssm_dt.bias`、`ssm_norm`、PLE 的 `ple_norm_*`/`ple_conv1d`；Qwen4-35B 的 NextN/MTP 头。

**融合张量的切片 LoRA**：Qwen4-35B GGUF 把共享输入的投影拼成更宽的物理张量（`attn_qkv_gate` = `[attn_qkv | attn_gate]`、`ssm_beta_alpha` = `[ssm_beta | ssm_alpha]`、`hc_*_down_inject` = `[hc_*_down | hc_*_inject]`）。这些逻辑模块输入相同、仅输出维度切片不同，因此 LoRA 可在逻辑模块粒度训练（A 对输入维度，B 只覆盖对应输出切片），推理时基座仍做一次融合 matvec，低秩分支按切片累加到对应输出位置；adapter 元数据记录物理张量名与切片范围（或逻辑模块名由加载器解析）。Flash-Next GGUF 使用独立张量时直接一一对应。必须在 M5a 用对拍测试确认切片布局与 GGUF 维度顺序一致。

**默认超参（已确认）**：`qwen35` 默认 rank 8 / alpha 16 / dropout 0；`qwen4exp` 默认 rank 64 / alpha 128 / dropout 0.05。模型目录条目按模型记录默认值，训练命令行可覆盖。

### 4.6 两阶段后训练：SFT → DPO

参考 SelfForge-35B 的 post-training 形式，本项目把后训练定义为两阶段（首期先交付 SFT，DPO 作为独立阶段后续落地）：

1. **阶段一 SFT（LoRA）**：使用验证通过的样本与失败→修复链做监督微调；控制样本长度/格式分布与目标输出包络匹配（envelope-matched），避免模型只学会拉长输出；低步数、小 epoch 起步，按固定 Golden Set 早停，不做无界迭代。
2. **阶段二 DPO（偏好优化）**：数据来自同一任务或近似任务的通过/失败对照对（chosen=验证通过或更优实现，rejected=验证失败或较差实现），不使用单一 LLM Judge 作为唯一偏好来源。DPO 以 SFT adapter 为冻结参考策略，在可训练 LoRA 上优化偏好目标；对固定数据集可预计算并缓存参考策略的 chosen/rejected logprob（按 token 或按序列），避免每步双份前向，节省显存。DPO 不修改基座，也不改变推理结构。
3. **顺序与门禁**：SFT 必须先通过 Golden Set 与回归门禁，DPO 产物再单独评测（任务指标、通用回归、格式/长度/重复率），任一阶段退化都保留上一活动版本。
4. **实现边界**：SFT 属于首期核心；DPO 纳入工作计划 M6（独立里程碑），数据合同（偏好对字段、manifest 记录）在首期采集/数据集规范中预留。SelfForge-35B 的 SFT+DPO 效果数据（255 条 SFT + 134 组 DPO、240 题 parity 174→189）作为方法参考，不作为本项目验收数值。

## 5. 数据梳理与自进化闭环

### 5.1 数据来源与质量原则

- **客观信号**：如意 `verify/compile/run` 与单元测试通过/失败、工具执行成功/失败、任务完成状态；这是 Ruyi 学习的首要标签。
- **正样本**：通过验证的完整程序、修复后通过的程序（带修复前/后对照）、被用户明确接受的输出。
- **修复轨迹**：错误类型、编译器错误信息、修改过程与最终通过结果；作为 SFT 的重要数据。
- **对照对**：通过 vs 失败（同一任务或近似任务）生成偏好数据，供 SFT 之后的 DPO 阶段使用（见 §4.6）；首期先完整采集并落数据合同，不阻塞 LoRA SFT 闭环。
- **锚点与回归**：持续混入历史高质量样本与常规编程/指令回归数据，防止灾难性遗忘。
- **禁止**：未验证的模型自产输出直接当作正样本；评测集样本进入训练；单一 LLM Judge 替代编译器/测试；无限增长的无筛选日志。

### 5.2 事件 → 数据集流水线

```text
events.jsonl
  → 解析/校验 schema → 按 trace_id 关联请求、输出与验证结果
  → 去重（内容/序列哈希）→ 过滤（空/截断/重复/乱码/损坏）
  → 分类：验证通过 / 修复链 / 失败对照 / 待审
  → 混入锚点与回归样本（按配置比例）
  → 固定训练/评测切分（Golden Set 永不进入训练）
  → dataset manifest（数量/哈希/来源/规范版本/编译器版本/种子）
```

所有过滤规则可配置、可输出淘汰报告；训练器只接受符合 manifest 的数据集，评测器使用独立只读 Golden Set。数据格式与 manifest 版本化，便于跨悟空/houtou 使用。

### 5.3 闭环状态机

```text
SERVING ──(样本量/空闲时间/手动触发)──► COLLECTING
   ▲                                          │
   │                                          ▼
   └── 失败/不足/退化 ◄── EVALUATING ◄── TRAINING ◄── 数据梳理/预算检查
                              │
                              ├─ 达标 ─► PROMOTE（原子切换活动 adapter）
                              └─ 不达标 ─► 保留旧版，记录原因（ROLLBACK 旧版）
```

- 触发前检查数据量、显存/主机内存、磁盘空间、基座/adapter 兼容性；不满足直接回到 `SERVING` 并记录原因。
- 训练使用独立临时目录写候选 adapter 与训练清单；完成后原子发布 candidate 文件。
- 评测对比当前 active 与 candidate；只有门禁通过才更新活动指针。任何异常（NaN、OOM、崩溃、非法输出率升高、回归超阈值）均不提升。
- 悟空驱动模式下，状态和调度由悟空持有，houtou 提供 `caps/tune/eval` 与清单读写；独立模式下 houtou 本地调度器读取同一事件日志并执行相同流程。

### 5.4 评测与门禁

评测集由悟空/如意侧提供与维护（已确认），通过 `$WUKONG_HOME/tuning/golden/` 或命令行传入的只读路径交给 `houtou eval`；houtou 不定义 RuyiBench 内容，只执行评测并产出 JSON 指标。评测集至少包含：

- 如意任务集：语法/语义/编译/单测通过率、修复成功率、格式与完成率、隐藏任务 pass@k（由悟空/如意侧固定）；
- 通用回归：悟空/如意侧提供的固定常规编程/对话任务，防止能力退化；
- 生成健康度：空输出、重复率、截断、非法字符、超时；
- 性能/资源：adapter 开启前后推理延迟/显存记录（只记录，作为回归观察）。

门禁规则可配置；默认要求目标指标提升或持平、回归不超容差、致命格式错误为 0。门禁判定与活动指针切换由悟空主导；门禁失败不修改活动版本。

## 6. 模型支持与显存预算

### 6.1 模型实测体积与定位

| 模型 | GGUF 架构 | 实测体积 / 构成 | 24 GB 4090D 调推定位 |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | `qwen35` | < 1 GB（Q8_0/IQ3_XXS） | 反向算子/过拟合/CI 参照；容易全驻留 |
| Qwen3.8-27B | `qwen35` | `UD-IQ3_XXS` 10.9 GB；65 层，16 全注意力 + 49 GDN | **首个正式目标**；基座可常驻，需梯度检查点、分块交叉熵；全层 LoRA 必须实现 GDN 反向 |
| Qwen4-35B-A3B | `qwen4exp` | `UD-IQ3_XXS` 28.7 GB：核心分片 17.2 GB + PLE 表 11.5 GB（主机）；专家约 12.7 GB、稠密约 4.5 GB | 24 GB 上空间紧，必须支持专家卸载/主机 PLE；采用 SelfForge 风格冻结路由专家、只训共享主干的 rank-64 LoRA 配置 |
| Qwen3.8-Flash-Next | `qwen4exp` | `UD-IQ3_XXS` 83.6 GB：稀疏专家约 51 GB、PLE 表约 28.8 GB（主机）、稠密约 3.8 GB；48 层、512 专家 top10、无 MTP | 架构可支持 LoRA，沿用 qwen4exp Targeted MoE 配置；但 24 GB 全层训练受主机卸载/PCIe 限制，建议 ≥96 GB 显存或多卡，或只做尾部层/非专家模块试点 |

<details>
<summary>Qwen3.8-Flash-Next 可微调性结论（供评审）</summary>

**可以做 LoRA 微调，但不是 RTX 4090D 24 GB 上的首期常规训练目标。**

- 基座 `UD-IQ3_XXS` 共 83.6 GB，其中 51 GB 路由专家与 28.8 GB PLE 表都不能常驻 24 GB 显存；当前推理已经依赖 CPU/GPU 混合放置、热专家槽、PLE 主机 mmap（`--max-vram`、`WUKONG_QWEN4_PIN_EXPERTS_MIB`、`WUKONG_QWEN4_EXPERT_CACHE_MIB`）。
- 训练时冻结的基座仍需做 `dX = dY·W_q^T`：对路由专家要按激活专家流式读取权重；梯度检查点还会增加前向重算读取。batch/seq 稍大时会覆盖几乎全部专家，等效于在每步里多次跨 PCIe 搬运数十 GB 权重，自动化周期训练不可行。
- 可行的逐级路径：
  1. 在具有足够显存或多卡切分的环境（专家全驻留/高速切分）上做全层 LoRA；
  2. 在 24 GB 上限制到尾部少数层或仅稠密/共享模块，接受前向仍需卸载的慢速，作为验证/小规模试点；
  3. 24 GB 上优先对 Qwen3.8-27B（10.9 GB，基座可驻留）做正式自动调推，Flash-Next 先实现架构适配与资源检查。

以上数字来自本机模型文件和 `src/engines/qwen4exp.zig` 的测试注释；正式目录发布前以基准实测为准。

</details>

### 6.2 显存与主机内存预算框架

训练启动前按以下项目计算并校验：

```text
Base_resident       = 设备侧基座权重 + 设备侧 PLE/embedding（按放置策略）
Host_resident       = 主机侧专家/ PLE 映射 + pinned 注册量
LoRA_params         = 目标层数 × rank × (in+out) × dtype
Optimizer_state     = 2 × FP32 动量/方差 + FP32 主权重 + 梯度
Activation_saved    = 检查点边界输入 + 必要中间量
Recompute_scratch   = 当前层重算与反向临时缓冲
Logits_chunk        = 分块交叉熵单块 [chunk, vocab] 或流式缓冲
KV_scratch          = 若同进程，训练前释放；独立进程不占推理 KV
```

- 详细数字在 M2/M4 阶段用 `nvidia-smi`/CUDA 内存统计和 `--max-vram` 基准测试补齐，回写到设计文档和女娲模型条目。
- 预算不足时优先降低序列长度/批大小/检查点粒度/目标层数；不能通过静默减少反向精度或忽略梯度来“跑起来”。

## 7. 文件布局与工程接入（提案）

保持现有分层：

```text
src/engines/...            现有模型前向；不把训练策略和模型特定 LoRA 目标硬编码到后端
src/tune/ 或 src/tuning/   调推编排：adapter 管理、训练任务、数据梳理、清单、调度（新增，规划）
src/backends/cpu/x86/      新增反向/转置/训练支持内核（C，按 ISA 分层，带标量实现）
src/backends/cuda/kernels/ 新增反向内核与 C launcher（.cu，登记到 build.zig）
src/cli/                   新增 caps / tune / eval / adapter 子命令与参数
src/gguf.zig 或 src/adapter/  GGUF adapter 读写与校验（Zig）
tools/ / tests/            反向对拍、过拟合、闭环集成测试和基准脚本
docs/                      本设计、需求、计划、目录/契约与实测报告
```

- 后端只接收通用张量/量化原语，不含模型名、如意语义或数据筛选规则。
- 所有新内核同时提供 Zig 标量/参考实现测试；遵守 `AGENTS.md` 的缓存、注释、构建登记与测试规则。

## 8. 风险与已确认决策

| 风险/问题 | 影响 | 应对 |
| --- | --- | --- |
| GDN 反向复杂、状态递推/块形式数值敏感 | Qwen3.5/3.8 全层 LoRA 进度 | 先逐 token 反向对拍、再块化；每阶段冻结范围并测试 |
| 量化转置 GEMM 性能与类型覆盖 | 训练速度/支持模型 | 分类型实现与测试；片上反量化；先 IQ3_XXS + Q8_0/F16；记录吞吐 |
| 24 GB 显存与词表 CE 峰值 | OOM | 分块 CE、checkpoint、梯度累积、显存预算与 `--max-vram`；先 0.8B/27B |
| Qwen4/Flash-Next 主机卸载训练带宽 | 训练过慢不可用 | 明确能力分级；24 GB 只做受限试点；正式训练需大显存/多卡 |
| 数据质量/模型坍塌/投毒 | 越调越差 | 验证器优先、锚点混入、评测隔离、门禁与回滚；未验证样本不训练 |
| adapter 与基座/量化不匹配 | 静默错误 | manifest 校验哈希/架构/量化/维度；加载失败安全退出 |
| CUDA 图与热切换 | 旧图读新/旧权重错配 | 固定地址 adapter 缓冲或受控重建图；切换粒度按请求边界 |
| 悟空/houtou 接口漂移 | 跨项目不兼容 | schema 版本化；共享契约文档；集成测试覆盖目录/事件/manifest/CLI |
| 多平台/多后端扩展 | 维护成本 | 能力声明驱动；首期 Linux CUDA，其他按女娲目录逐步开放 |

### 已确认决策（2026-12-16）

1. **首期目标**：Qwen3.5-0.8B 作对拍参照，Qwen3.8-27B `UD-IQ3_XXS` 作 24 GB 首个正式产品目标；Flash-Next 作架构适配与受限验证。
2. **LoRA 默认配置**：`qwen35` 默认 rank 8 / alpha 16 / dropout 0，目标为全注意力 Q/K/V/O + MLP gate/up/down（GDN 投影可配置）；`qwen4exp` 参考 SelfForge-35B Targeted MoE LoRA，默认 rank 64 / alpha 128 / dropout 0.05，冻结全部路由专家/Router/PLE 表/norm/embedding/lm_head/MTP，只训练 §4.5 的 19 类共享主干模块。两阶段 SFT→DPO 纳入计划（SFT 首期，DPO 在 M6 独立阶段）。
3. **调度权**：悟空主导触发、调度、门禁判定与活动 adapter 切换；houtou 提供 `caps`/`tune`/`eval`、训练/评测执行和清单读写；独立模式仅用于开发、CI 与离线验证。
4. **Adapter 格式**：采用 GGUF adapter 约定，Zig/C 直接读写，与 llama.cpp `general.type=adapter`/`adapter.type=lora`/`adapter.lora.alpha`/`<tensor>.lora_a/.lora_b` 命名对齐并扩展基座哈希/架构/目标层/切片元数据。
5. **Golden Set / RuyiBench**：由悟空/如意侧提供与维护；houtou 通过路径/接口消费，仓库内只保留通用内核/数值测试与最小冒烟回归。
6. **共享目录与隐私默认值**：按 §2.3 的 `$WUKONG_HOME/tuning/` 布局、`verified` 采集模式、30 天/2 GiB 事件上限及其他默认清理策略执行。

### 后续实测校准项

- Qwen3.8-27B / Qwen4-35B-A3B / Flash-Next 的实际训练峰值显存与单步时间（用于回填女娲模型目录中的 `train_*_vram_bytes` 与限制说明）；
- Qwen4-35B-A3B 在 24 GB 上的专家卸载训练实际吞吐与可用目标层/序列配置；
- GGUF 融合张量切片 LoRA 与 llama.cpp adapter 产物的兼容性对拍结果；
- DPO 阶段在 4090D 24 GB 上的参考策略 logprob 缓存/双前向内存方案实测。
