# CUDA 后端实施简报（backend.Exec 版）

> 目标：在已重构的分层（`gguf → backend → backend_cpu → engine`）上，新增一个实现
> `backend.Exec` 的 CUDA 后端。**不改 `engine.zig`**；量化字节直接驻留显存，GPU 上做
> 量化点积（不再学旧实现把 K/IQ 在宿主 dequant 成 f32 —— 27B 需要 ~108 GB，装不下）。
>
> 本文件记录 2026-10 调研结论；所有锚点均为 `path:line`。

---

## 1. Exec 接口适配表

| vtable 方法 | CPU 实现 | CUDA 侧做法 |
|---|---|---|
| `loadLinear` | `.quant`/`.f32` 都是指向 mmap 的零拷贝视图，不分配（`backend_cpu.zig` 的 `loadLinear`） | `.quant`：`cudaMalloc(data.len)` + h2d 原样字节；返回的 `QuantRow.data` 换成设备指针。`.f32` 同 |
| `freeLinear` | `vFreeLinear`（`backend_cpu.zig`）——零拷贝视图，无宿主内存可释放 | 只需 `cudaFree` 设备指针；`LinearW` 的两个臂都不持有任何宿主分配，宿主侧无 `deinit` |
| `allocScratch(max_cols)` | 宿主 `q8` 缓冲，34 B / 32 elems（`backend_cpu.zig:98`） | `cudaMalloc` 同尺寸设备缓冲 + 复用宿主 pinned staging。**Q8_0 只需 `d`（34 B），但 mmvq 的 `vecdotq` 走 `block_q8_1`（36 B，`ggml-common.h:257-268`）——两套缓冲都备** |
| `allocScratchK(max_cols, k)` | `q8k` / `q8kK`（292 B / 256 elems） | `cudaMalloc`；若走 mmvq，K-类型激活用 `block_q8_K`（`ggml-common.h:370-375`） |
| `dequantRow(dst, w, row)` | `dequantRowInto`，按 `blocks_per_row` 逐 row-block（`backend_cpu.zig:577`） | **频次仅每 token 1 次**（`engine.zig:1189`，prefill 每 token 1 次），output 4 KB / 行（0.8B hidden=1024）。可先 d2h 到宿主由 CPU 算（0 成本），P2 再换 GPU kernel |
| `matvec(out, w, x)` | 每行一次 C kernel（`backend_cpu.zig:142-271`） | `out`/`x` 都是**宿主 slice**（`backend.zig:107-115`）→ h2d x、launch、d2h out |
| `matvecBatchK` | prefill 每 chunk 每线性 1 次（`engine.zig:1232-1265`） | 同上，K 行一次上传 |
| `profPhase/profReset/reportProfile` | `backend_cpu` 的 prof（`backend_cpu.zig:49-80`） | 先空实现；P3 用 `cudaEvent` 计时 |

调用频次（一次 decode，24 层）：`matvec` ≈25 次（`engine.zig:1326,1330,1336,1337,1390,1562,1570,1571,1623,1633,1634,1636` + lm_head `1145/1150`），`dequantRow` 1 次。

---

## 2. 数据流：激活走哪条路

三条候选：

- **(a) 每次 matvec 传激活**（引擎零改动）：0.8B ≈ **2.2 MB/token**（lm_head 输出 0.99 MB 独占），PCIe4 ≈0.11 ms，相对 CPU 单线程 70 ms/token 可忽略；27B ≈ **14 MB/token ≈0.7 ms**（30 tok/s 时占 2%）。真实成本是 ~50 次小 memcpy 的**启动延迟** ≈0.3–0.5 ms/token，用 pinned staging + 批量合并可压。
- **(b) 激活常驻显存**：需要把 `engine.zig:814-822` 起的激活 slice 语义整体改成 device slice，`engine.zig` 大改 → 违背分层目标，**原因被推翻，见 §2bis**。
  ~~暂不做。~~
- **旧实现走的是第三条路**（`main_cuda.zig` + `kernel.cu`）：整套前向平行复刻在 GPU 侧，激活全常驻，CUDA Graph 把 ~900 次 launch 压成 1 次（`main_cuda.zig:66-73, 339-344, 692-702`）。代价是 `uploadLinear:252-273` 只认 `is_q8` 或 f32 —— K/IQ 在宿主 dequant 后上传。

**决策：P0–P2 走 (a)**（先把正确性打通，engine 不动）。

**注意力单独处理（用户 2026-10 决定：27B 要求 GPU attention）**：
25B 长上下文时，K/V cache 每步全量上传不可行（27B、2k 上下文约 0.3 GB/步），所以 K/V cache 必须
**归属后端**而不是引擎。这不等于方案 (b)：只需在 `Exec` 上新增两个方法

- `kvWrite(ctx, layer, pos, k: []const f32, v: []const f32)` — 替代 `engine.zig:1594-1595` 的 `@memcpy`；
- `attention(ctx, out, layer, q: []const f32, n_kv: usize, gating: []const f32)` — 替代
  `engine.zig:1596-1624` 的整段 dot/softmax/加权求和。

CPU 后端把这两者实现为对宿主 `cache.k`/`cache.v`（`engine.zig:872`）的原地操作，行为不变；
CUDA 后端让 cache 常驻显存、用 `k_gqa_partial:704` + `k_gqa_reduce:790` 计算，只上传 q 与取回 out
（每 token 每层 `q_dim + q_dim` 个 f32，27B 约 8 KB × 65 层 ≈ 0.5 MB）。激活仍按 (a) 每次上传。
**P4：把激活整体搬上显存 —— 已升为当前目标，见 §2bis。**

---

## 2bis. 目标转向：host↔device 只传 token id（2026-10-31）

用户的决定改变了上面 (a)/(b) 的取舍：**embedding 与 logits 都常驻显存，host 与 device 之间只传
token id**。整个 forward（embedding 查表 → 逐层 norm/attention/GDN/MLP/residual → final norm →
lm_head → argmax/sample）都在设备侧完成，host 不再碰 hidden state 与 logits。

### 为什么 (b) 当年判「暂不做」的障碍已经不成立

`:33` 的否决理由是「激活 slice 语义整体改成 device slice → `engine.zig` 大改 → 违背分层目标」。
两个前提此后都变了：

1. **`Buf` 已有设备指针语义**（`backend.zig:58`：`ptr` 在 CPU 后端是 host 指针、在 device 后端是
   设备指针，**引擎永不解引用**；`span()` 是纯指针算术，两侧都成立）。所以在 `engine.zig` 里把
   `[]f32` 换成 `Buf` 不需要引擎知道任何硬件细节——这是接口既有的约定，不是新增泄漏。
2. **`Exec` 已覆盖全部算子**（36 个槽，`8296541` 把 elementwise 从 engine 剥离到
   `src/backends/cpu/elementwise.zig` 并经 vtable 转发）。引擎不再直接写数值循环，下沉的接缝已经存在。

结论：**(b) 现在可以在不破坏 `engine.zig` 分层的前提下做**，前提是只经由 `Exec` 与 `Buf`。

### 但顺序不能跳：先常驻，后下沉

踩坑提醒：**在激活还没常驻之前先做 elementwise 下沉，收益是负的**。`exec.allocBuf` 目前无调用者、
`backend_cuda.zig:1340` 把它委托给 CPU 分配器，engine 仍握 host `[]f32`；此时单个 `rmsnorm` 沉到
device 就得在它前后各加一次 H2D/D2H，比在 CPU 上直接算更慢。所以收益要等激活常驻之后才兑现。

**但反过来也不行**：不能先把 `allocBuf` 切到设备内存 —— 那 21 个 elementwise 槽位还指向 CPU 函数，
会立刻解引用设备指针崩掉。因此顺序固定为 §5 的
**P2a（engine 激活 `Buf` 化，分配器仍给 host）→ P2b（逐个下沉 kernel，性能持平）→ P2c（才切
`allocBuf` 到设备内存，一次性兑现收益）**。先重构、再设备化、最后换分配器。

### 验收标准（取代「复现 CPU token id」）

GPU 侧的归约顺序与超越函数本来就不可能逐位复现 host（`docs/cuda-elementwise-ulp.md` 实测
`exp`/`cos` 有 1–2 ulp 差），所以：

- ~~`QWEN35_DUMP_IDS` md5 与 CPU 逐 token 相同~~
- **改为**：同 prompt 的 token id 分布一致（允许个别位置因 logits 接近而翻转）、top-5 logits 在
  容差内、困惑度不退化；**kernel 级**仍要求严格对拍（`QWEN35_MVCHECK` 逐行 + Zig 标量参照）。
- **反模式**：「`rmsnorm` 的平方和必须逐元素串行累加才 bit-identical」—— 照做等于 GPU 上只能单线程
  串行归约，把性能动机整个抵消。宁可在容差内接受树形归约，也不要在设备上复刻 host 的串行顺序。

---

## 3. Kernel 清单与阶段

目录：`src/backends/cuda/kernels/`（AGENTS.md §1 规定 CUDA C/C++ 放这里）。

| 文件 | 内容 | 来源锚点 |
|---|---|---|
| `common.cuh` | `block_q4_0/q8_0/q8_1/q4_K/q6_K/iq*` 的设备侧结构体、`__dp4a`/`__hfma2` 帮助宏；网格帮助 `q35_grid`（现 `kernel.cu:1035`）、f16 存取 `q35_st_scale`（`kernel.cu:146`） | `ggml-common.h:192-270, 370-375` |
| `vecdotq.cuh` | `vec_dot_q8_0_q8_0`、`vec_dot_q4_0_q8_0`、`vec_dot_q4_K_q8_1`、`vec_dot_q6_K_q8_1`、IQ 系列 | `vecdotq.cuh:246, 774, 118, 142, 175, 206, 367-676` |
| `convert.cu` | `dequantize_block_*`（`dequantRow` 用）；**需新增** `quantize_row_q8_1`（旧 `k_quantize_q8` 只写 34 B 的 `d`，缺 `s`，`kernel.cu:170-197`） | `convert.cu` |
| `mmvq.cu` | 单 token / 小 batch matvec（每行一 warp 或一 block，量化权重 × q8 激活） | `mmvq.cu`, `mmvq.cuh` |
| `mmq.cu` | 多 token GEMM（prefill，`matvecBatchK`） | `mmq.cu`, `mmq-load-tiles.cuh` |
| `elementwise.cu` | **需新增**（原判「暂不需要」，§2bis 已推翻）：`rmsnorm`、`l2norm`、`scaleVec`、`addResid`、`silu/mulSilu/mulSigmoid/swiglu`、`rope`、`copyRange/zeroBuf`、`embedRow`（查表）、`argmax`。**前置**是激活先常驻显存（§5 P2），否则每调一次都要 H2D/D2H，净负收益 | `—`（待写） |
| `api.cpp` | 与 Zig 的扁平 `extern "C"` 边界 | — |

阶段划分（每阶段都有端到端可跑 + 对拍）：

- **P0：只做 Q8_0**，`matvec` + `dequantRow` + `matvecBatchK`，端到端跑通 `Qwen3.5-0.8B-Q8_0.gguf`。
  判据：`-n 24 --threads 1` 输出与 CPU 版**逐字相同**，`QWEN35_DUMP_IDS` md5 一致。
- **P1：0.8B 全集**（Q8_0 / BF16 / F16 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / Q3_K_S,M / Q4_K_S,M / Q5_K_S,M / Q6_K / Q2_K_XL / IQ2_XXS / IQ2_M / IQ3_XXS / IQ4_XS / Q8_K_XL）。
  **砍掉**（用户 2026-10 决定）：MXFP4 / NVFP4 / Q1_0 / Q2_0 —— CPU 侧都很少用；且 MXFP4/NVFP4 的硬件
  块缩放指令在 sm_120，4090（sm_89）需软件模拟，不值得。
  判据：`make run0.8b` 剩余变体输出通顺且首个 16 token id 与 CPU 一致。
- **P2：`Exec.attention` / `kvWrite` + 显存常驻 K/V cache**（见 §2 末）。
  判据：CPU 后端经同一接口跑出的结果与原实现逐字相同（这一步是纯重构）；
  CUDA 后端 attention 与 CPU 版 logits top-5 一致。
- **P3：27B 主要类型**（IQ3_XXS / Q4_K_M / Q6_K / Q8_K_XL）。判据同 P1，另加全部权重驻留显存成功。
- **P4：prefill GEMM（mmq）+ CUDA Graph + prof**。判据：prefill tok/s 超过 CPU 版 ≥5 倍，decode 给出基线。

### §5 目标转向后的执行顺序（2026-10-31，取代上面 P2/P4 的排期）

依赖顺序不能跳，每步都可独立对拍：

- **P2a：engine 激活类型 `[]f32` → `Buf`，但 `allocBuf` 仍返回 host 内存**（CUDA 后端也走 CPU 分配器）。
  **纯重构、零行为变化**：这步只是消除「engine 直接索引激活」这个障碍，把 `self.x[a..b]` 改成
  `self.x.span(a, b-a)`、`Buf.wrap(self.x)` 改成 `self.x`。判据 `make test` 不退化
  （18/18 steps、74/74 tests）+ CPU 输出逐字节相同。
  **注意顺序**：不能在这一步就把 `allocBuf` 切到 device —— 那时 21 个 elementwise 槽位还指向 CPU
  函数，它们会去解引用设备指针并立刻崩。`Buf` 化与「分配器换设备内存」必须拆成两步。
- **P2b：逐个下沉 elementwise kernel**（`elementwise.cu`），一个函数一个 commit，各配 Zig 标量参照对拍。
  此时激活仍在 host，故每个 kernel 前后各一次 memcpy —— **功能正确、性能持平**，先不优化。
- **P2c：全部槽位设备化后，才把 `allocBuf` 切到设备内存**，一次性消掉所有 H2D/D2H
  （`backend_cuda.zig:495`/`:504`/`:720`）。判据：`QWEN35_PROF` 的 `up_MiB` 从 ~25 MiB/token 降到 0。
- **P2d：K/V cache 与 GDN 状态常驻**（§2 末的 `Exec.attention`/`kvWrite`；`gdnStep` 的 state 同理）。
- **P3b：`embedRow` 查表与 `argmax`/`sample` 上 device**。至此 host↔device 只传 token id，
  用 `QWEN35_DUMP_IDS` 与 CPU 版比 token 分布（容差口径见 §2bis）。

---

## 4. 构建集成

> 2026-10 更新：本节已实施，且有两处决策被推翻，论证保留存档。现况：
> (a) **`-rdc=true` + `nvcc -dlink` 设备链接是必需的**，不是风险——`src/backends/cuda/kernels/*.cu`
> 之间的 `__device__` 引用（`iq_tables.cuh` 的 12 个表指针在 `convert.cu` / `vecdotq.cuh` /
> `mmvq.cu` 里被读）跨编译单元，必须 nvlink 合并设备镜像；本项目仍不用 CUB。
> 全链四步：`nvcc -rdc=true -c` 编每个 `.cu` → `zig cc` 编 `iq_tables_host.c` →
> `nvcc -rdc=true -dlink` → 全部 `addObjectFile` 进 exe（+ cudart/c++ 导入库）。
> (b) 下面"单 exe"里的 `--backend cuda` 惰性加载 cudart 仍然成立，而 **CUDA kernel 本身
> 不再需要 dlopen**：`.cu` 目标文件直接静态链进 `zig-out/bin/qwen35`，`libcudart` 是唯一
> 仍在运行期打开的库（`src/backends/cuda/cudart.zig`）。

**推荐方案 B**：`build.zig` 用 `addSystemCommand(nvcc -arch=sm_89 -O3 -c src/backends/cuda/kernels/*.cu)` 产出 `.o`，再 `addObjectFile` 链进 exe。风险点与对策：

- **禁 `-rdc`、禁 CUB**（device-link 会破坏 Zig 的链接流程；本项目不需要 CUB）。→ 见上方更新：`-rdc` 已必需。
- 架构写 `-arch=sm_89`（本机 4090D，compute_cap 8.9），不写 `-arch=native` —— 后者让构建不可复现也无法跨机。
- 缓存：`.o` 由 nvcc 生成，Zig 的 cache 不跟踪 `.cu` 依赖，需要 `b.addSystemCommand` 里显式列出输入的 `addFileArg`/`addDirectoryArg`，否则改 `.cuh` 不重编。

备选方案 A（沿用 Makefile 两步链：`zig cc -c` 出 host.o → nvcc 编译+链接）**已随 legacy 二进制删除**，不再是 fallback；`zig build -Dcuda=true`（nvcc -c → nvcc -dlink → addObjectFile）是唯一构建路径。

**单 exe**：`qwen35 run <gguf> ... --backend cuda`，在 `main.zig:130-160` 的 CLI 解析里加一支，映射到 `backend.Kind`（`backend.zig:155-161` 加 `.cuda`）。CUDA 后端**惰性加载** `libcudart`（`std.DynLib`），没有 GPU 的机器上 `--backend cpu` 照常工作，二进制不硬依赖 cudart。

---

## 5. 正确性对拍

1. **逐块对拍**（无 GPU 也可跑）：`src/backends/cuda/kernels/vecdotq.cuh` 用 `-DCPU_ORACLE` 把 `__dp4a` 等 intrinsic 换成标量实现，与 `src/backends/cpu/x86/iq_kernels.c` + Zig `quant.rowDotXxx` 三方对同一块字节求点积。
2. **端到端 token id**：`QWEN35_DUMP_IDS`（`main.zig:38-50, 204-212`）**改动量 0**，CPU/CUDA 各跑一次比 md5。
3. **logits 对比**：新增 `QWEN35_DUMP_LOGITS`，在 `forwardLogits` 返回处（`engine.zig:1178` 附近 `self.logits`）打印 top-5 `(id, value)`，约 30 行。判据：top-5 id 一致，`|Δlogit| < 1e-2`（量化激活差异允许的量级，需实测标定）。
4. **自检子命令**：`qwen35-cuda --selftest <gguf>`，对每种类型随机抽 32 行做 GPU dot vs CPU dot 全量比对。

---

## 6. 旧代码处置

> **状态更新（本次改动）**：`src/main_cuda.zig`、`src/kernel.cu`、`src/kernel_gdn.cu`、
> `src/kernel_matvec.cu` **已删除**（`git rm`），Makefile 里的 `legacy-cuda` 目标与
> `$(CUDA_EXE)`/`$(HOST_OBJ)` 也一并删除。本节保留作为设计理由与 kernel 清单的出处；
> 下面的行号锚点只对该二进制在 git 里的最后一版有效（`git show HEAD^:src/kernel.cu`）。
> 现役唯一 CUDA 路径是 `zig-out/bin/qwen35 --backend cuda`（`src/backends/cuda/kernels/`）。

`src/main_cuda.zig`（1158 行）+ `src/kernel.cu`（1739 行）是**平行前向**，不是后端。

**可迁移的设备 kernel**（`kernel.cu`）：`k_rmsnorm_rows:327`、`k_rmsnorm_strided:355`、`k_l2norm_rows:382`、
`k_l2norm_strided2d:1108`、`k_rope:405`、`k_rope_batch:1240`、`k_rope2:1547`、`k_silu_mul:424`、
`k_sigmoid_mul:430`、`k_add:436`、`k_argmax:441`、`k_conv1d:485`、`k_conv1d_batch:1163`、
`k_beta_gamma:500`、`k_beta_gamma_batch:1190`、`k_gdn_state:526`、`k_gdn_state_batch:1271`、
`k_gated_rmsnorm:594`、`k_attn:626`、`k_attn_batch:1461`、`k_gqa_partial:704`、`k_gqa_reduce:790`、
`k_kvstore:1419`、`k_kvstore_batch:1436`、`k_kvstore2:1578`。
（上面行号是各函数的签名行，共 25 个；此外 `q35_grid:1035`、`q35_st_scale:146` 这类小工具直接进 `common.cuh`。）

**必须废弃**：`k_matvec_f32:297`、`k_embed_row:314` / `k_embed_rows:1597`（f32 权重路径）、
`k_gemm_q8:819`（被 mmq 取代）、`k_quantize_q8:170` / `k_quantize_q8_batch:201`（只写 34 B 的 `d`，缺 `block_q8_1` 的 `s`，mmvq 需要）。

**可作骨架**：`k_matvec_q8:239` —— 结构是"每行一 block、Q8_0 权重 × Q8_0 激活"，正是 mmvq 的简化版，P0 可直接改出来。

`main_cuda.zig` 整套（含 `Gpu` 结构、`pb_*` 乒乓缓冲、CUDA Graph 封装）**不复用**，因为新架构的激活留在宿主，显存里只有权重与 scratch。

---

## 7. 落地步骤清单

| # | 步骤 | 判据 | 依赖 |
|---|---|---|---|
| S1 | `backend.zig` 加 `Kind.cuda`；`src/backends/cuda/backend.zig` 骨架（`loadLinear/freeLinear/scratch/matvec` 全走 CPU 转发） | `--backend cuda` 能跑通 0.8B Q8_0，与 CPU 逐字相同 | — |
| S2 | `build.zig` 接 nvcc（方案 B），`api.cpp` 空实现 + `q35_cuda_init` | `make` 一条命令出带 CUDA 的 exe | S1 |
| S3 | 权重上传：`.quant` 原样字节 h2d，`freeLinear` cudaFree；显存统计日志 | 0.8B 全权重驻留，打印 MB 数与预期一致 | S2 |
| S4 | `k_quantize_q8_1` + `mmvq` Q8_0 路径（改 `k_matvec_q8:239`） | Q8_0 端到端 tok id 一致，top-5 logits 一致 | S3 |
| S5 | `--selftest`：Q8_0 GPU dot vs CPU dot 抽 32 行全等 | 全等（bit-exact i32 累加） | S4 |
| S6 | `convert.cu` 的 dequantize_block_* + `dequantRow` GPU 路径 | 0.8B 各类型 embedding 行与 CPU 逐 float 相等 | S5 |
| S7 | `vecdotq.cuh` 覆盖 32 元素块族（Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/MXFP4） | `make run0.8b` 中这些类型 tok id 一致 | S6 |
| S8 | `vecdotq.cuh` 覆盖 256 元素块族（K / IQ） | 同上 | S7 |
| S9 | `matvecBatchK` → mmq（多 token GEMM） | prefill 后 logits top-5 与 CPU 一致（容差内） | S8 |
| S10 | 27B IQ3_XXS / Q4_K_M / Q6_K / Q8_K_XL 跑通 | 显存装得下，输出通顺 | S9 |
| S11 | CUDA Graph + prof + 性能基线写入 `BENCH.md` | 给出 tok/s 数字，与 llama.cpp 同机对比 | S10 |

---

## 8. 风险与坑

- **R1 Zig↔CUDA 指针/对齐**：`QuantRow.data` 是 `[]const u8`（无对齐保证），设备 pointer 塞回去要 `@ptrFromInt`；`cudaMalloc` 给 256 B 对齐，无问题。反向（设备指针伪装成 `[]u8`）需要在 `QuantRow` 加注释，避免有人拿它做宿主 memcpy。
- **R2 CUDA Graph 与动态形状**：旧实现靠定长 buffer + Graph 压掉 ~900 次 launch；新架构 `matvec` 的 `rows/cols` 随层变化（`n_ff` vs `hidden` vs `vocab`），Graph 需要按 (rows, cols) 分桶或多 Graph，P3 再谈。
- **R3 sm_89 指令集**：`__dp4a` 自 sm_61 可用，`__hfma2`/`__hadd2` 自 sm_53；sm_89 两者都有，无坑。**block-scaled 格式（MXFP4/NVFP4）的硬件指令在 sm_120，本卡不可用**，需软件模拟。
- **R4 Q8_1 scale 布局差异**：`block_q8_1` 是 `{d, s}` 18→36 B，其中 `s = d * sum(qs)`（`ggml-common.h:257-268`）；本项目 Zig/C 侧 Q8_0 只有 `d`（34 B）。**混用会静默算错**——`vecdotq.cuh` 的部分 `vec_dot_*_q8_1` 直接用 `s` 而不是重新求和，必须保证量化 kernel 真的写了 `s`。
- **R5 MTP/nextn 层**：`engine.zig` 已在 `load` 时把 `block_count` 减掉 `nextn_predict_layers`（`engine.zig:757-762`），但 GGUF 里若仍有 `blk.<N>.` 张量，`loadLinear` 需跳过而不是报错。**待验证 27B GGUF 是否真带此类张量**。
- **R6 K/V cache 归属**：新架构里 K/V cache 是引擎宿主内存（`engine.zig` 的 `self.k`/`self.v`），GPU attention 需要每步 h2d —— 与旧实现常驻显存不同。若 27B 长上下文需要 GPU attention，就得提前做 §2 的方案 (b)。
- **R7 设备内存泄漏**：`LinearW.deinit`（`backend.zig:35-39`）只释放 `.f32` 的宿主内存，设备内存在 `freeLinear` 之外没有任何释放点。CUDA 后端必须在 `loadLinear` 里把设备指针登记到一个 owned 列表，`freeLinear` / `deinit` 两处都清。
- **R8 CUDA 版的可移植性**：`-arch=sm_89` 硬编码使二进制在其它显卡上不跑；若要发版，改成 `-arch=sm_89 -code=sm_89` + 运行期用 `cudaGetDeviceProperties` 检查，不支持就回退 CPU 并打印原因。

---

## 9. 需要拍板

1. **exe 是否硬依赖 cudart**：推荐"惰性 `std.DynLib` 加载 + 运行时 `--backend cuda`"，代价是多一层函数指针；若接受 `make` 只在装了 CUDA 的机器上可用，可以静态链。
2. **P1 的类型名单**：上表 22 个变体是否有需要砍掉的（例如 MXFP4/NVFP4/Q1_0/Q2_0 这类本项目 CPU 侧也很少用的）。
3. **27B 是否必须 GPU attention**：若要求长上下文（>8k）在 4090 上跑，R6 会迫使提前做方案 (b)，工作量翻倍；若只要 decode 吞吐，P3 的 GGUF 常驻显存 + 宿主 attention 已够。
