# houtou 调推一体工作计划

> 状态：2026-12-16 初稿，已按首轮确认结果更新；待评审后进入开发。
> 关联：[产品方向](product-direction.md)、[需求](requirements.md)、[调推一体设计](tuning-design.md)。
> 跨项目：悟空 `docs/product-goals.md`、`docs/hardware-selection.md`。

本计划按“先正确、再闭环、后扩大模型和自动化”的顺序推进。每个阶段都要求有可复现的验收命令和数值测试；文档中的里程碑是计划，不代表已实现。开发启动前先完成 M0 文档评审。

## 总体原则

- **冻结基座、独立 adapter。** 不修改 GGUF 基座，不把 LoRA 合并回 `IQ3_XXS`；adapter 可热切换、可回滚。
- **先小模型对拍，再上消费卡主力模型。** 反向算子先在 Qwen3.5-0.8B / 小张量上对拍，确认正确后再上 Qwen3.8-27B。
- **先单机闭环，再扩 qwen4exp。** 24 GB 卡上先跑通一个可用的自动调推循环；Qwen4-35B-A3B 与 Flash-Next 在正向/反向和主机卸载路径明确后分阶段接入。
- **验证驱动。** 每个新反向算子都有 Zig 标量参照或 f64/有限差分对拍；每个闭环阶段都有“故意注入坏数据/退化候选”的负向验收。
- **Zig + C/CUDA，无 Python。** 遵守仓库构建、缓存、注释和测试约定。

## 里程碑总览

| 阶段 | 目标 | 主要交付 | 状态 |
| --- | --- | --- | --- |
| M0 | 文档与接口冻结 | 产品方向、需求、设计、计划；悟空/女娲契约更新 | 已按 2026-12-16 确认结果更新，待评审 |
| M1 | Adapter 推理旁路 | adapter GGUF 读写/校验、`--adapter`、零 adapter 等价、切换/回滚基础、能力清单 | 未开始 |
| M2 | 训练底座与反向算子 | LoRA/AdamW/dropout、分块 CE、checkpoint、0.8B 级数值对拍与过拟合 | 未开始 |
| M3 | 数据反馈与评测闭环 | 事件采集、过滤 manifest、`tune`/`eval`、门禁、原子切换、悟空/女娲联调 | 未开始 |
| M4 | Qwen3.8-27B 24 GB 正式目标 | GDN 反向、全层/选定层 LoRA、24 GB 显存与性能基准、自动闭环实跑 | 未开始 |
| M5a | Qwen4-35B-A3B | qwen4exp 反向（HC/PLE/GDN/MoE）、SelfForge 风格 Targeted MoE LoRA、专家卸载训练 | 未开始 |
| M5b | Qwen3.8-Flash-Next | 83.6 GB 架构适配、资源评估、受限层试点/大显存路径 | 未开始 |
| M6 | 偏好优化（DPO）与自进化闭环加固 | SFT→DPO 两阶段后训练、长期自动运行、监控/告警、回滚演练、可选 RLVR | 未开始 |

## M0 文档与接口冻结（当前）

交付：

- 本仓库 `docs/product-direction.md`、`docs/requirements.md`、`docs/tuning-design.md`、`docs/tuning-plan.md`。
- 悟空侧文档更新：`docs/product-goals.md` 明确 houtou 为调推一体引擎；`docs/hardware-selection.md` 增加女娲目录调推能力字段、模型调推元数据和悟空协作流程（实现状态标注为待实现）。
- 已将 2026-12-16 的确认结果（首期目标、LoRA 配置、调度权、GGUF adapter、Golden Set 来源、共享目录/隐私默认值、SFT→DPO 两阶段）写入上述文档。

验收：

- 文档之间术语、接口字段、模型体积/限制一致；
- 不改动现有代码与测试；
- 用户评审通过后开始 M1。

## M1 Adapter 推理旁路

目标：在不改变现有推理路径的前提下，让 houtou 能加载、校验和运行独立 LoRA adapter，并支持受控切换/回滚。

工作项：

1. 定义并实现 adapter GGUF 读写（Zig）与元数据校验（已确认采用 GGUF adapter 约定）：`general.type=adapter`、`adapter.type=lora`、`adapter.lora.alpha`、基座 arch/quant/sha256、rank、alpha、dropout（训练记录）、targets、dtype；`lora_a`/`lora_b` 张量配对与维度检查；支持物理张量切片/逻辑模块映射。实现最小 writer 供测试构造 adapter，无需 Python。
2. 在引擎线性层封装处增加 adapter 旁路：按目标张量/切片匹配层；计算 `y = base + (alpha/rank)·(x A)B`；支持 decode/prefill/verify 路径；按需复用 cuBLAS 或新增小型 dense GEMM。
3. 增强 CLI/配置：`--adapter FILE`；`caps --json`（或等价能力清单输出）；正式集成模式下活动指针由悟空写入 `active.json`，houtou 按指针加载并校验，独立开发模式提供本地切换/回滚命令。
4. CUDA 图兼容：adapter 参数使用固定地址缓冲；切换策略与图重建边界写入实现和测试；验证图路径不会读到错配权重。
5. 测试：
   - 无 adapter 与 B=0 adapter 输出一致；
   - 固定非零 adapter 的确定性输出可复现；
   - 不兼容文件（错误 arch/quant/hash/维度、损坏 GGUF）给出明确错误；
   - 切换失败保留旧 adapter；切换后新请求使用新版本；
   - CPU 与 CUDA 路径（在支持范围内）结果对拍；
   - 与 llama.cpp `convert_lora_to_gguf.py` 风格的 GGUF adapter 命名/元数据检查（不依赖 Python 运行期）。

验收：

- `houtou run/chat/serve --adapter` 可用；
- 所有新增路径不改变无 adapter 模式的现有测试结果；
- adapter 读写在仓库测试中往返验证；
- 能力清单字段可被悟空目录解析脚本/测试消费（若悟空侧解析尚未实现，先以 fixture 验证字段）。

## M2 训练底座与反向算子（0.8B 参照）

目标：在 Qwen3.5-0.8B 上跑通“前向→分块交叉熵→反向→AdamW→更新 LoRA→再次前向”的数值闭环。

工作项：

1. 训练用前向/反向基础设施：激活保存/重算、checkpoint 边界、FP32 主权重与 AdamW、LoRA dropout（训练路径）、梯度累积/裁剪、随机种子、训练清单与断点恢复。确定训练前向复用/重写边界，不把训练逻辑塞进后端模型分支。
2. 量化基座转置乘（`dX = dY·W_q^T`）：先覆盖 0.8B 使用的量化类型（`Q8_0`/`IQ3_XXS`/`F16`/`F32` 等按实际模型），实现标量参照与 CUDA/C 内核，测值测速。
3. 反向算子按优先级补齐：RMSNorm/L2Norm、RoPE、SwiGLU/MLP、因果 GQA 注意力（含输出门控）、GDN（先把逐 token 参考反向与块前向对齐）、最终 norm + lm_head；分块融合交叉熵前向/反向（不物化完整 `[seq, vocab]`）。
4. 测试：
   - 每个反向算子 f64/有限差分对拍（含边界/非对齐长度）；
   - 小样本过拟合：固定 1–10 条样本、固定种子，Loss 持续下降、输出可复现；
   - 零 adapter 与基座一致；训练后的 adapter 经推理路径得到的 logits 与训练时一致；
   - 断点恢复：中断后从 checkpoint 恢复继续，结果/清单一致；
   - 分块 CE 与全量 CE 参照在数值容差内一致，显存不随 `seq×vocab` 爆炸。

验收：

- `houtou tune` 能在 0.8B 级模型上完成完整训练并产生可加载 adapter；
- 反向测试全部通过；记录 Loss、步耗时、峰值显存；
- 不破坏现有 `make test` 与 CUDA 小内核验证目标。

## M3 数据反馈、评测与闭环

目标：把“事件日志 → 高质数据 → LoRA 训练 → 固定评测 → 门禁 → 切换/回滚”串成自动闭环，并与悟空/女娲联调。

工作项：

1. 事件日志与数据集清理（Zig）：按设计文档 §2.3 使用 `$WUKONG_HOME/tuning/` 目录布局（悟空写事件/提供 Golden Set，houtou 写数据集/训练/候选/评测）；JSONL schema、去重、过滤规则、修复轨迹/偏好对生成、锚点混入比例、manifest、训练/评测隔离、坏行诊断；执行默认采集模式（`verified`）、权限（0700/0600）、脱敏与保留策略。
2. 评测器：读取悟空/如意侧提供的 Golden Set（`$WUKONG_HOME/tuning/golden/` 或 `--golden` 路径）并做固定种子确定性生成/评分；统一输出 JSON 指标（语法/语义/编译/单测/修复/格式/重复/空输出/回归等）；支持外部验证命令（如意）结果读取；houtou 自身仅维护内核/数值测试与最小冒烟回归。
3. 门禁与版本管理：候选 vs active 对比、阈值/回归容差配置、候选写入 `adapters/<id>/`、活动指针 `adapters/active.json` 由悟空原子更新、houtou 校验并按指针加载；回滚、manifest/审计记录；覆盖失败/NaN/退化/数据不足路径。
4. 调度与状态机：已确认悟空主导触发与版本切换；独立模式本地调度仅用于开发/CI/离线验证，协议一致；触发条件、显存预算检查、训练前后显存释放/恢复；日志与指标输出。
5. 悟空/女娲集成：
   - 女娲目录 `capabilities.tuning` 与模型 `tuning` 字段的生成/解析/选型（悟空侧实现与测试）；
   - houtou `caps --json` 与目录字段一致性；
   - 悟空触发 `houtou tune/eval`、原子更新 `active.json`、houtou 按指针加载的联调测试；
   - 如意验证结果通过事件合同写入并被数据流水线消费；偏好对数据结构预留。

验收：

- 在 0.8B 模型上无人工完成一次“采集→清洗→训练→评测→切换/回滚”全流程；
- 故意注入错误/退化样本或坏候选，门禁拦截并保留旧版本；
- 悟空能读取调推目录条目、筛出匹配硬件与调推能力的 houtou 构建/模型（截至该阶段实现范围）；
- 端到端集成测试可重复运行。

## M4 Qwen3.8-27B 24 GB 正式目标

目标：在 RTX 4090D 24 GB 上完成 Qwen3.8-27B `UD-IQ3_XXS` 的真实 LoRA 调推闭环，形成首个可交付的消费级调推场景。

工作项：

1. GDN 反向与完整 qwen35 反向链路：卷积、l2norm、门控归一化、状态递推/块反向、输出门控；支持全注意力层和 MLP 的 LoRA 目标；根据实测决定默认层集合。
2. 显存与性能优化：梯度检查点粒度、分块交叉熵、LoRA 小矩阵 GEMM、激活缓冲复用、KV/训练 Arena 分时、`--max-vram` 预算；记录 24 GB 峰值与单步耗时。
3. 真实数据闭环：接入悟空/如意侧提供的验证结果/修复轨迹与固定 Golden Set/RuyiBench，训练→评测→门禁→悟空切换全流程自动跑通。
4. 基准与限制记录：写入文档/目录条目的训练显存最小/推荐值、支持的目标层、序列长度和已知限制；与推理基线对比确认无 adapter 回归。

验收：

- 4090D 24 GB 上 Qwen3.8-27B `UD-IQ3_XXS` 至少完成一次 LoRA 训练（已确认默认 rank=8、alpha=16、dropout=0，全注意力 Q/K/V/O + MLP，GDN 投影按配置；seq≤1024、梯度累积、checkpoint、分块 CE），峰值显存控制在预算内并有实测报告；
- 候选 adapter 能通过评测门禁或按预期被拦截；活动 adapter 切换与回滚测试通过；
- 基座 GGUF 未修改；无 adapter 推理与现有测试/基准一致；
- 训练与评测可复现（固定数据/种子/manifest）。

## M5a Qwen4-35B-A3B

目标：把 qwen4exp 架构纳入调推，按 SelfForge-35B 的 Targeted MoE LoRA 策略冻结路由专家、只训练共享主干，并验证 24 GB 上的主机专家卸载训练与资源边界。

工作项：

1. qwen4exp 反向算子：HC、PLE/ngram、GDN、稀疏/压缩注意力与路由、共享专家、MoE 激活/门控；Router、Routed Experts、PLE 表、norm、embedding、lm_head、MTP 冻结；补全激活梯度的专家转置乘。
2. Targeted MoE LoRA 配置：默认 rank=64、alpha=128、dropout=0.05，目标为已确认的 19 类共享主干模块（注意力 Q/K/V/O，GDN in_proj_qkv/in_proj_z/in_proj_a/in_proj_b/out_proj，index_qk_proj/key_proj/value_proj，残差混合 input_mix_weight_up/down、block_inject_weight，共享专家 gate_proj/up_proj/down_proj/shared_expert_gate）；实现逻辑名到 GGUF 物理张量的映射与融合张量切片 LoRA（`attn_qkv_gate`、`ssm_beta_alpha`、`hc_*_down_inject`），并用对拍测试验证维度/切片。
3. 专家卸载/主机 PLE 与训练前向/反向集成：复用现有 `--max-vram`、热专家缓存、pinned 映射与 PLE 主机读取；训练时专家前向/反向/重算的 PCIe 开销评估；训练预算估算与失败退出。
4. 24 GB 基准：给出可接受的 batch/seq/目标层组合与实际吞吐；明确哪些组合不可行；禁用 MTP/NextN 训练的默认路径。

验收：

- Qwen4-35B-A3B `UD-IQ3_XXS` 在 24 GB 上至少完成受限配置的可复现 LoRA 训练或给出有实测依据的拒绝条件；训练配置与 SelfForge 风格默认一致（rank 64/alpha 128/dropout 0.05、冻结全部路由专家）；
- 共享模块与融合切片映射对拍通过；反向算子对拍通过；模型加载/推理无回归；
- 女娲模型条目的调推显存与说明与技术实测匹配。

## M5b Qwen3.8-Flash-Next

目标：完成 `qwen4exp` 对 83.6 GB Flash-Next 的调推架构适配、资源检查与可行性边界验证；沿用 Targeted MoE LoRA 配置（冻结 512 个路由专家、只训共享主干）。

工作项：

1. 针对 48 层、512 专家 top10、无 MTP、PLE 表 28.8 GB、专家约 51 GB、稠密约 3.8 GB 的布局完成训练前向/反向路径与权重位置处理（沿用 M5a 的 qwen4exp 算子与 SelfForge 风格目标集合，补齐 Flash-Next 差异：隐藏维/头数/GDN inner、稀疏注意力/indexer、PLE 配置与独立张量布局）。
2. 资源评估与拒绝策略：默认识别 24 GB 设备无法常驻专家；给出推荐硬件（专家全驻留/多卡）与 24 GB 上的受限试点选项（尾部层/非专家模块、极小 batch/seq）。
3. 受限试点基准：记录 24 GB 上实际步时/PCIe 行为作为“不建议常规自动训练”的依据；在具备足够显存的环境中验证完整路径（如条件允许）。

验收：

- 明确回答并测试“能否在目标硬件上微调 Flash-Next”：24 GB 给出可复现的受限配置或安全拒绝，大显存/多卡环境给出全层路径验证；
- 相关目录条目/文档准确列出体积构成、显存要求和限制；
- 不把 Flash-Next 的架构适配伪装成 24 GB 可常规训练。

## M6 偏好优化（DPO）与自进化闭环加固

目标：参考 SelfForge 的两阶段后训练落地 SFT→DPO 第二阶段，并让无人值守的长期调推稳定运行。

工作项：

1. **DPO 阶段**：在通过门禁的 SFT adapter 之上实现偏好优化（冻结 SFT adapter 为参考策略，在可训练 LoRA 上优化 DPO 目标）；使用悟空/如意验证结果生成的通过/失败对照对；支持固定数据集参考 logprob 预计算/缓存；输出独立候选 adapter 与清单，复用同样评测/门禁/回滚流程。
2. 长期运行：定时/空闲调度（悟空主导）、样本水位、磁盘/日志保留（按 §2.3 默认策略自动清理）、训练饥饿与数据漂移检测、失败重试上限、告警/指标、多个版本历史与清理。
3. 安全与回滚演练：崩溃/OOM/NaN/数据污染/评测退化/切换竞态的故障注入测试；活动版本始终可恢复。
4. 扩展：可验证奖励 RLVR（以如意编译/测试与隐藏任务为奖励）作为后续训练方式；多 adapter 路由/组合由悟空按任务选择。
5. 文档与目录发布：将实测显存/性能/限制沉淀到文档与女娲目录生成流程。

验收：

- 在固定验证数据上完成一次可复现的 SFT→DPO 两阶段训练、评测与门禁（允许被门禁拦截），DPO 不污染基座、不绕过门禁；
- 长时间自动运行可复现，无人工介入完成多个“训练→评测→升级/回滚”周期；
- 故障注入全部安全退出并保留上一活动版本；
- 训练日志、清单、审计链路可回溯每次版本变更的基座/数据/评测来源。

## 依赖与关键风险排序

1. **GDN 反向与 qwen4exp 反向正确性**：决定 M2/M4/M5 能否推进；先用小模型和逐 token 参考实现把数学钉死。
2. **量化转置 GEMM 与训练性能**：决定每步成本；先在 IQ3_XXS/Q8_0 上实现并测量。
3. **显存预算与主机卸载**：决定 24 GB 可用性及 Flash-Next 的可行范围；所有模型启动前必须有预算评估。
4. **数据质量与门禁**：决定自动闭环是否会越调越差；先做 Golden Set、修复轨迹和锚点混入，再扩自动化频率。
5. **跨项目契约**：悟空/女娲目录与 manifest 字段需要与 houtou `caps` 同步；用集成测试防止漂移。

## 开发前确认清单（M0 评审，2026-12-16 已确认）

- [x] 首期正式模型：Qwen3.8-27B `UD-IQ3_XXS`（0.8B 作对拍）；Flash-Next 定位为架构适配/受限验证。
- [x] LoRA 默认配置：`qwen35` 为 rank 8、alpha 16、全注意力 Q/K/V/O + MLP（GDN 可配置）；`qwen4exp` 参考 SelfForge-35B：rank 64、alpha 128、dropout 0.05，冻结全部路由专家/Router/PLE 表/norm/embedding/lm_head/MTP，只训练 19 类共享主干模块；SFT→DPO 两阶段纳入计划。
- [x] 调度与切换归属：悟空主导调度/版本切换，houtou 提供命令与清单；独立模式仅开发/CI/离线闭环。
- [x] Adapter 格式：采用 GGUF adapter 约定，Zig/C 直接读写；与 llama.cpp 命名对齐并扩展基座哈希/架构/目标层/切片元数据。
- [x] Golden Set / RuyiBench：由悟空/如意侧提供，houtou 通过路径/接口消费；houtou 仅保留通用内核/数值测试与最小冒烟回归。
- [x] 反馈日志存储/保留/隐私与悟空写入路径：已选择 `$WUKONG_HOME/tuning/` 布局，悟空写 `events/`、`adapters/active.json` 与提供 `golden/`，houtou 写 `datasets/`、`runs/`、`adapters/<id>/`；默认 `verified` 采集模式、0700/0600 权限、事件 30 天或 2 GiB 上限，详细规则见设计文档 §2.3。

上述确认已写入 `docs/product-direction.md`、`docs/requirements.md`、`docs/tuning-design.md` 和本计划；评审通过后按 M1 开始开发。
