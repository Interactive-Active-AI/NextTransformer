---
title: 方法来源与实现
description: 对照原论文及锁定的参考代码，说明各方法在统一骨干中保留的机制和改动。
---

这些实现研究的是同一套 nanochat 骨干内的架构差异。论文名称用来标识机制；论文中的完整模型、数据集和训练配方可能不同。下面列出对照的版本，以及会影响比较的实现选择。

## 锁定的参考版本

| 来源 | 锁定版本及用途 |
|---|---|
| nanochat | `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`，文件清单见 `configs/native/upstream_sources.json` |
| [DeepLoop](https://github.com/lszshu/DeepLoop/tree/70c170866019ed956ef6a87af7752c149ff6a5e5) | `70c170866019ed956ef6a87af7752c149ff6a5e5` |
| [DeepSeek-V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/tree/87e509a2e5a100d221c97df52c6e8be7835f0057) | `87e509a2e5a100d221c97df52c6e8be7835f0057` |
| [Qwen3.8-Flash-Next](https://github.com/QwenLM/Qwen3.8-Flash-Next/tree/69885871a64393807d988b27b1b5e380e8f28526) | `69885871a64393807d988b27b1b5e380e8f28526` |
| [SeerAttention](https://github.com/microsoft/SeerAttention/tree/aba03e3f2caefd0ccd21e576670aa830b748c84e) | `aba03e3f2caefd0ccd21e576670aa830b748c84e` |
| [MoBA](https://github.com/MoonshotAI/MoBA/tree/b5d58363311d3ca946f1ec444182727c15e338b5) | `b5d58363311d3ca946f1ec444182727c15e338b5` |
| [FLA](https://github.com/fla-org/flash-linear-attention/tree/c885377e65a36f612bd10f57b7d1daa55224c31b) | `c885377e65a36f612bd10f57b7d1daa55224c31b`，用于核对层实现和朴素递推 |
| [FLA GatedDeltaNet layer](https://pypi.org/project/flash-linear-attention/0.5.2/) | 版本 0.5.2 |
| [Hyper-Connections](https://arxiv.org/html/2409.19606v3) | arXiv v3，式 10–14、算法 2–3 |
| [mHC](https://arxiv.org/html/2512.24880v2) | arXiv v2，式 7–9、附录表 5（n = 4，门尺度 0.01，20 次迭代） |
| [Attention Residuals](https://arxiv.org/abs/2603.15031v1) | arXiv v1，第 3 节、图 2； [官方仓库](https://github.com/MoonshotAI/Attention-Residuals/tree/85e22310fe5ee860b4a023de312d791de8a5a5e6) |
| [lucidrains/hyper-connections](https://github.com/lucidrains/hyper-connections/blob/e89e30357d1f79945b0d3558e6721451ff68789a/hyper_connections/manifold_constrained_hyper_connections.py) | 仅用于核对 mHC 的静态偏置初始化 |
| [Hyperloop Transformers](https://github.com/azeitoun/hyperloop-transformer/tree/0fc076739de5f4be2ef062eef1a3fe9a325eb063) | `0fc076739de5f4be2ef062eef1a3fe9a325eb063`；Apache-2.0；`litgpt_model.py`（PreMapping / PostMapping / DiagonalGateResMapping、逐轮位置嵌入、残差流均值合并） |
| [Parcae](https://github.com/sandyresearch/parcae/tree/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062) | `4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062`，用于核对对角注入、初始化与逐序列采样器 |

除下文注明来源的 MSAR 和 LoomFormer 改编代码外，数学参考实现独立编写。CUDA 线性注意力训练调用 MIT 许可的 `fla-core==0.5.2`，版本及哈希锁定在 `requirements/linear.txt`。

## 统一骨干

`nexttransformer/models/lm.py` 在锁定的 GPT 骨干上扩展。历史 `dense`（SSSL）沿用原始前向，校验内容包括 logits 和所有梯度。除下文列明的改动外，各方法保留不共享权重的输入/输出嵌入、值嵌入（VE）、smear、backout、ReLU² MLP、RMSNorm，以及可学习的残差和 x0 系数。VE 绑定到物理块，随块权重共享。`dense_full` 每层使用窗口 `(2048, 0)` 的参考实现，对照 `window_pattern=L` 的原生前向校验。

共享核心按展开后的位置分配 SSSL 窗口，末层固定为长窗口。ACT、Huginn 和 Ouro 用前置层作 backout，Fixed Recursive 和 DeepLoop 取展开后中点。线性方法使用各自的特征与位置规则，稀疏方法仅按自己的规则选择位置。

## 循环深度

| 方法 | 来源与保留的机制 | 在本基准中的实现 |
|---|---|---|
| `ut_act` | [Universal Transformer v3](https://arxiv.org/html/1807.03819v3)：位置、累计停止概率、剩余概率和计算惩罚 | 每轮核心计算前加入 token/深度坐标并计算门值，轮后混合输出。停止后的状态冻结，到最大循环数时消耗剩余概率。参考实现仍计算并计费所有候选，并不跳过已停止 token 的计算。 |
| `fixed_recursive` | 权重共享对照 | 前置层一次，共享核心两次，后置层一次，不增加路由门或条件输入。 |
| `huginn` | [Recurrent depth v2](https://arxiv.org/html/2502.05171v2)：采样深度、状态、输入注入和截断反传 | 每步按路由种子与步数采样一次截断的泊松–对数正态深度，最多循环 4 次，仅最后 2 次反传。初始状态噪声按种子和全局行确定。拼接状态和前置表示并投影，使用夹心式 RMSNorm。 |
| `ouro` | [Ouro v1](https://arxiv.org/html/2510.25741v1)：多深度目标、熵奖励、门控专训 | 每轮运行后置层和输出头，联合目标为退出概率加权 CE 减 0.1 倍熵。最后 1,024 步仅训练停止门，使用分离梯度的下一轮 CE 改善量。评测在累计退出概率达到 0.5 时选 logits，参考实现仍执行所有候选。 |
| `deeploop` | [DeepLoop v2](https://arxiv.org/abs/2607.13491v2)：共享深度的 α/β 稳定化 | 完整堆栈执行两遍。注意力和 MLP 子层使用 `RMSNorm(α·x + F(RMSNorm(x)))`，α = √(2N)。V/O 与两组 FFN 矩阵的 Xavier 增益 β = 1/√(8N)，Q/K 沿用原初始化。关闭原生残差/x0 混合，额外 VE 路径也乘 β。 |
| `hyperloop` | [Hyperloop Transformers](https://arxiv.org/abs/2604.21254)（Zeitoun、Torroba-Hennigen、Kim；Apache-2.0 [代码](https://github.com/azeitoun/hyperloop-transformer)）：在循环中间块外包裹超连接——sigmoid 读门（偏置 1/n）、2·sigmoid 写门（偏置 0）、对角 sigmoid 残差门（偏置 1）、门尺度 α = 0.01、可学习的逐轮位置嵌入，以及对残差流取均值合并 | 前置堆栈运行一次，输出复制到 `streams` 路残差流；共享中间堆栈循环 `loops` 次，内部沿用普通跳连。每轮经 sigmoid PreMapping 读取一路分支输入，运行整个中间块，加上该轮位置嵌入，再经 `HyperConnection.write` 写回：对角 sigmoid 残差门缩放旧流，2·sigmoid PostMapping 加入新分支输出；进入后置堆栈前对各路取均值。采用论文的 `diagonal_gate` 混合（非 mHC 的 Sinkhorn 投影）与均值合并（`average_fin_res_proj`）。算力对齐布局——前置/后置固定、中间块按 SSSL 算力锚点取小——而非论文按比例的前/中/后划分；投影与位置嵌入按本仓库约定 std 从零初始化。外壳保留 VE、backout、SSSL 窗口及块内可学习残差/x0 标量。缓存生成不在参考契约内（仅全序列训练/评测）。 |
| `hyperloop_clean_clb` | [Hyperloop-CLB](https://github.com/yanghu819/butterflyres) | 16 个物理层中的中间 4 层运行 3 次，形成 24 个采用 SSSL 注意力布局的虚拟层。循环之间共享注意力和前馈权重，48 个子层各自使用独立的秩 24 控制器和四流 Cayley 更新。 |
| `parcae` | [Parcae](https://arxiv.org/abs/2604.12946)（式 3、算法 4 / 表 18、算法 2/4；[官方代码](https://github.com/sandyresearch/parcae/tree/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062)）：谱约束对角注入、逐序列深度、截断反传 | 前置层一次，共享核心 3 次，后置层一次。注入 `h' = exp(-dt·exp(A_log))·h + dt·(e@B.T)`，`dt = softplus(dt_bias)`；衰减由构造落在 (0,1)。`A_log=0`、`B` 单位阵、`C` 正交增益 √(2/5)、初始衰减 √(1/5)、按行确定的截断正态 `h0`（std √(2/(5d))）。逐行 `T~clamp(Poisson(3),1,3)`，最后 `min(T,2)` 轮反传。上限截断泊松上尾（官方采样器仅在 1 处截断、无上界），平均有效深度降至 ≈2.38（官方 ≈3.05）。A/dt/B/C 进入受认可的辅助 AdamW 组（无权重衰减）；原生残差/x0 混合冻结为恒等，无 backout。主干始终执行完整 `(loops−backprop)+backprop` 网格并对被掩码的非活跃行计费（官方 `max(n_i)/max(k_i)` 的节省依赖数据、无法认证）；深度用按行的 Python Knuth 泊松。固定算力锚下循环数取 3 而非论文的 8。无参数 RMSNorm；保留骨干 VE/smear/ReLU²/不共享头/RoPE-100k/softcap。非官方完整模型。 |

Ouro 门的 logits 表示**退出**。门 t 使用 `CE(t) − CE(t+1)`，下一轮改善越大，越倾向继续。最后一轮接收剩余概率。阶段切换时保留门的 Adam 动量、更新步、数据游标及 DDP 语义。即使没有梯度，后置层和输出头仍计入算力。

Hyperloop 仅当中间深度为窗口模式长度的整数倍时，各物理中间层在每轮循环中才保持同一窗口类型（准入的 4 块中间层配 SSSL 满足该条件）；`check()` 对未对齐的非 debug 布局给出警告。其配置中的描述性 `pre_layers`/`core_layers`/`post_layers`/`loops` 字段与插件从 `options` 读取的真实 6/4/6、loops=3 布局一致。成本摘要的 `core_layers` 列由共享的 `protocol/calibrate.py` 读取该配置字段生成，而非读取插件 options——这是需要向维护者反映的共享代码问题；插件不得为改动它而修改共享校准器。

## 稀疏注意力

`sparse.py` 先收集入选的 K/V，再计算主注意力；反向采用独立的一阶实现。索引器和内部教师扫描完整历史的计算同样计费。可选的 `sparse_kernels.py` 后端在选中的 128 × 128 块上使用 FlexAttention，教师用融合 Triton 内核，避免构造完整分数张量。输出、辅助损失和梯度都与参考实现对照，不预设速度收益。

| 方法 | 参考 | 选择规则 |
|---|---|---|
| `dsa` | [DeepSeek report and indexer](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/tree/87e509a2e5a100d221c97df52c6e8be7835f0057) | 多头 ReLU 索引器、可学习的有符号头权重、键 LayerNorm 和部分 RoPE，从因果历史选 256 个 token。主干用原生 MHA，不复现 MLA、MoE 或 FP8 索引器。 |
| `qsa` | [Qwen report §2.1.2](https://arxiv.org/html/2608.30320v1#S2.SS1.SSS2) | 每 4 个键取均值，再做 RMSNorm 和部分 RoPE。4 个查询头共享一个键，对 ReLU 分数求和；选完整块并补上未满尾块。教师对头取归一化均值后做最大池化。稀疏 KL 两侧均在选中的完整块上重新归一化。 |
| `nsa` | [NSA v1](https://arxiv.org/html/2502.11089v1) | 压缩、选择和局部三个分支分别使用逐头 sigmoid 门。压缩块与选择块均为不重叠的 32-token 块，局部窗口 512，组合历史选择和当前尾部。 |
| `seer` | [SeerAttention v1](https://arxiv.org/html/2410.13276v1) | token 查询对池化的 64-token 键计算门值，以内部教师的 KL 监督。从头训练的 SeerAttention 风格变体，与原论文的池化查询 AttnGate 及训练配方有别。 |
| `moba` | [Official MoBA](https://github.com/MoonshotAI/MoBA/blob/b5d58363311d3ca946f1ec444182727c15e338b5/moba/moba_efficient.py) | 各头按池化键选择块，强制纳入的当前块也占名额。块长 128，预算 256 tokens，无教师。支持独立的 gather 实现和本地内核。 |

DSA、QSA 和 Seer 均从随机初始化开始，在总计 46,875 次更新中先做 512 次完整注意力预热。辅助 KL 每层权重为 1，跨层求和。教师和索引器输入均分离梯度，辅助梯度只更新索引器。

## 线性注意力

每个打包行开始时重置状态，行内 BOS 不触发重置。保留 Q/K/V、输出投影和原生 VE。S 表示 K × V 状态，g 为遗忘门，β 为写入强度。实现附带独立的历史展开参考计算和梯度检查。

| 方法 | 参考 | 状态更新与适配 |
|---|---|---|
| `deltanet` | [DeltaNet](https://arxiv.org/abs/2406.06484) | `S ← S + k[β(v − kᵀS)]ᵀ`，`y = qᵀS`。因果卷积加 SiLU，Q/K 做 L2 归一化，β 经 sigmoid。 |
| `gla` | [Gated Linear Attention](https://arxiv.org/abs/2312.06635) | `S ← diag(g)S + kvᵀ`。低秩遗忘门和 SiLU 输出门。 |
| `kda` | [Kimi Delta Attention](https://arxiv.org/abs/2510.26692) | delta 更新前对各特征独立衰减；使用短卷积、L2 归一化的 Q/K、β 及可学习的衰减偏置。自定义一阶反向保存一份完整状态历史，FP64 梯度检查覆盖全部输入和初始状态。 |
| `retnet` | [RetNet](https://arxiv.org/abs/2307.08621) | 固定的逐头衰减、旋转位置、retention 更新与输出门。以原生逐头 RMSNorm 替代论文的 GroupNorm。 |
| `elu_qknorm`（ELU-Norm） | [Linear Transformer](https://arxiv.org/abs/2006.16236) | 逐头 RMSNorm 和固定缩放系数 8 位于正特征映射之前，累积状态的读出再经逐头 RMSNorm。 |
| `gdn` | [Gated DeltaNet](https://arxiv.org/abs/2412.06464) | `S ← α(I − βkkᵀ)S + βkvᵀ`，delta 更新前按头施加标量衰减。输出经 RMSNorm、增益和 SiLU 门；K/V 维度 128。 |
| `lightning` | [Lightning Attention (MiniMax-01)](https://arxiv.org/abs/2501.08313) §2.2.1、Algorithm 1；[已发布的 MiniMax-Text-01 代码](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) | NormAttention 线性化为 `O = Norm(Q (Kᵀ V))`，按论文 Algorithm 1 分块为块内左积 `[(Q_t K_tᵀ) ⊙ M ⊙ D] V_t` 与块间右积 `(Q_t ⊙ d_q) (KV)`，使用已发布模型的逐头衰减 `D[t,u] = exp(-s_h (t-u))` 和 `KV ← exp(-s_h B) KV + (K_t ⊙ d_k)ᵀ V_t`，KV 以 FP32 累积。Q/K 做 RMS 归一化，加 RoPE 与 `1/√d` 的 Q 缩放；注意力输出在全宽度上做 RMS 归一化后经 SiLU 输出门（论文的 "SiLU and gating"），与已发布代码一致。MiniMax 的混合比例（每八个块一个 softmax 块）与 MoE FFN 未复现。插件位于 `nexttransformer/methods/lightning`。 |
| `rwkv7_adamw`（RWKV-7） | [RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456) | `S ← S diag(w) − (S κ̂) ⊗ (a ⊙ κ̂) + v ⊗ k̃`。token shift、向量化的上下文学习率、解耦的删除/替换键、共享首层 value 残差、bonus 项与逐头读出归一化；采用官方风格的辅助 AdamW 分组、冻结/替代 x0 标量与插件内辅助梯度裁剪（1.0）。插件 `nexttransformer/methods/rwkv7_adamw`。 |

`elu_norm` 按 NormAttention 的思路去除分母，对每个头的输出做带可学习增益的 RMSNorm。ELU-Norm（`elu_qknorm`）还在 φ **之前**对 q/k 做无参数 FP32 RMSNorm，并乘以固定的 τ = 8，取自早期 pilot 的稳定尺度。这与 [ReBased](https://arxiv.org/abs/2402.10644) 的核前归一化有关，未使用它的可学习仿射变换或二次核。

**RWKV-7**（`rwkv7_adamw`）实现论文的 token shift、通道衰减 `w_t = exp(−exp(−0.5)·sigmoid(tanh(x^w W_w1) W_w2 + λ_w))`、经 sigmoid 门控的上下文学习率 `a_t`、逐头归一化的删除键 κ̂ = k⊙ξ、替换键 k̃ = k⊙(1 + (a−1)⊙α)、对共享首层 value 前驱的 value 残差、bonus 项 `(r·(ρ⊙k̃))v` 与逐头读出归一化（论文的 GroupNorm，eps = 头维度 × 1e-5，头维度 64 时即官方的 64e-5）。状态是每头 N×N 矩阵，BF16/FP16 输入下以 FP32 保存。递推采用官方的块并行（分块）DPLR 形式——块内成对衰减、秩 1 删除项的 Woodbury 逆、每块一次状态读写——只使用成本账本计数的算子（cumsum、exp、matmul、triangular solve），并保留逐 token 扫描作为等价参考（`chunk_size` 默认 16；0 表示参考扫描）。在 CUDA 上、激活为 BF16/FP16 时，`kernel="fla"` 通过 FLA 的融合分块 DPLR Triton 内核（`chunk_rwkv7`，`fla-core==0.5.2`，哈希锁定于 `requirements/linear.txt`）训练同一分块代数，操作数为 BF16、内核内部 FP32 累加；CPU 成本审计和所有 FP32/FP64 运行保持纯 PyTorch 分块形式（其算术不变），且融合路径与纯路径都对照逐 token 扫描校验输出与梯度。对骨干的适配：无参数 RMSNorm 取代论文的 LayerNorm 前归一化和 `ln_out`，保留可学习残差/x0 系数、smear、backout 与 logit softcap，去掉骨干的 value embedding（RWKV-7 没有 Value Embedding 接口），并在插件的 `init` 钩子中复现官方初始化。

为贴合官方 RWKV-7 优化器配方且不编辑任何共享文件（早先默认 Muon 尝试曾出现高达 1.43×10¹³ 的持续梯度爆炸），`rwkv7_adamw` 利用优化器已有的方法辅助 AdamW 命名空间将低秩 MLP 命名为 `decay_proj`/`beta_proj`/`branch_gate`/`output_gate`，将 bonus `r_k` 扁平存储以归入非矩阵 AdamW 规则，沿用 DeepLoop 先例冻结骨干的 `x0_lambdas` 并由辅助 AdamW 组中的 `transformer.branch_gate.x0_lambdas` 替代（`adamw_lr·√2 ≈ 8.485×10⁻⁴`，betas 0.9/0.95，eps 1e-10，零权重衰减），并通过插件内 autograd 钩子对自身辅助梯度做逐参数、逐微批的 1.0 裁剪（原生 Circle/LoopFormer 逐组辅助裁剪的插件侧类比，由成本审计在反向阶段计数）。标准骨干矩阵、嵌入、`lm_head`、`resid_lambdas` 与 smear/backout 均保持仓库默认 Muon/AdamW 路径不变。

## 完整注意力基线与残差连接

| 方法 | 来源与保留的机制 | 在本基准中的实现 |
|---|---|---|
| `dense_full` | 每层完整因果 MHA | 保留 VE、smear、backout 和可学习的残差/x0 系数，只校准深度。 |
| `residual_standard` | 单流 Pre-Norm 残差对照 | 每个注意力和 FFN 子层使用 `h + F(norm(h))`。保留 VE、smear、嵌入和 ReLU² FFN，对照原生块校验 logits 与梯度。 |
| `hc` | [Hyper-Connections](https://arxiv.org/html/2409.19606v3)：动态 HC，扩展倍数 4 | 每个注意力和 FFN 子层各有映射。初始化时子层 k 读取第 `k mod 4` 路，静态 `B = 1`、`A_m = e_(k mod n)`、`A_r = I`，动态投影为零，`s_α = s_β = 0.01`。嵌入复制到四路，在最终归一化前求和，每个分支宽 1536。动态映射采用无参数 RMSNorm 和无权重衰减的辅助 AdamW 参数组。初始化时等价于 `residual_standard`。 |
| `mhc` | [mHC](https://arxiv.org/html/2512.24880v2) 式 7–9：四路，门尺度 0.01，20 次 Sinkhorn-Knopp 迭代 | 展平 4 × 1536 路表示，经无参数 RMSNorm 和 6144 × 24 投影得到读、写和残差 logits。`H_pre = σ`、`H_post = 2σ`；`H_res` 在对数域对指数值执行 20 次先列后行的归一化，避免下溢除零。投影从零开始，静态偏置沿用 HC，系数至少为 FP32。迭代后行和为 1，列和近似 1。校准后的 FFN 宽度为 6016。 |
| `attnres` | [Attention Residuals](https://arxiv.org/abs/2603.15031v1)：Block AttnRes，约 8 组 | 以注意力和 FFN 子层数计深度，各子层及最终读出使用零初始化的伪查询。键用无参数 RMSNorm。23 块划为 3、3、3、3、3、3、3、2；输入源为嵌入、已完成的组之和及当前部分和。 |
| `attnres_full_canon_abcd` | Full AttnRes（[Attention Residuals](https://arxiv.org/abs/2603.15031v1)，每块一组），并在四个位置（A–D）加入 [Canon 层](https://arxiv.org/abs/2512.17351)；由 NextT-Gym 在 arena v1 中找到 | 每个块自成一组，所以每个子层分别读取嵌入和此前每个块的输出，而不是组之和。Canon 层是对最近四个位置的因果逐通道卷积，加回到输入上；权重从零开始，所以模型初始时就是 Full AttnRes。Canon-A/C 作用于每个子层经深度读取后的输入，在子层的 RMSNorm 之前；Canon-B 作用于 q、k、v，在旋转位置编码和 QK-norm 之前；Canon-D 作用于 MLP 的隐藏激活，在平方 ReLU 之前。卷积权重用 AdamW 训练（骨干中非矩阵参数所在的组）。插件 `nexttransformer/methods/attnres_full_canon_abcd`；Canon AttnRes 的代码在辅助模块 `nexttransformer/methods/attnres_canon_abcd` 中。 |
| `canon_abcd` | 在 `dense_full` 骨干的四个位置（A–D）加入 [Canon 层](https://arxiv.org/abs/2512.17351) | 4 抽头因果逐通道卷积并带残差连接，零初始化且无偏置。Canon-A/C 仅在 RMSNorm 之前作用于注意力和 FFN 分支输入；Canon-B 在 VE、旋转位置编码和 QK-norm 之前作用于 q、k、v；Canon-D 在平方 ReLU 之前作用于 FFN 隐藏激活。保留全因果注意力、value embedding、可学习的残差 / x0 系数及 backout。卷积权重归入骨干中非矩阵参数的 AdamW 参数组。插件 `nexttransformer/methods/canon_abcd`。 |
| `ngram_canon_attnres` | AttnRes-Canon 主干，在更多位置加入 Canon 层，并加入哈希 bigram 记忆（参照 modded-nanogpt 的 bigram 哈希嵌入和 [Engram](https://arxiv.org/abs/2601.07372)）；由 NextT-Gym 在 Arena v2 中找到 | 与 `attnres_full_canon_abcd` 相同，另外：每个位置用两个乘法哈希把（前一个、当前）token 对映射到两张从零初始化的表（320,000 行 × 768），每个哈希的一位决定该次查表的符号。两次查表的结果拼接成模型宽度，乘以 0.1 后加到 token 嵌入上；第一个位置把它的 token 与填充 id 配对。这两张表与 value embedding 放在一起（骨干的嵌入参数组，AdamW），不增加矩阵运算。新增的 Canon 层作用于每个已完成块的输出（在它成为深度来源之前）和加入记忆后的嵌入来源（卷积核 12），以及最终的深度读取（卷积核 8）。作用于 value 的 Canon-B 移到门控 value embedding 加入之后，A–D 四个位置的卷积核从 4 改为 8。所有新增部分都从零开始，所以模型初始时就是 Full AttnRes。插件 `nexttransformer/methods/ngram_canon_attnres`。 |
| `simplehc` | [SimpleHC](https://arxiv.org/abs/2611.05984) 第 3.1–3.2 节、式 3–6：恒等残差传递（`H_res = I`）、mHC 全状态读写门、每 `K = 4` 个子层共享门控输入 | 四路 1536 宽残差流（`n = 4`）；46 个注意力和 FFN 子层划分为 11 个 4 子层组与最后 1 个 2 子层组。每组对展平的 `4 × 1536` 入口状态做一次无参数 RMSNorm，投影生成 `H_pre = σ` 与 `H_post = 2σ`（权重 `N(0, 0.006)`、门尺度 `0.01`、零偏置，初始读门 `0.5`、写门 `1`，见附录 A.1）。组内前序子层输出通过标量修正 `d_{j,k} = h_pre_j · h_post_k`（式 4）传入后续子层输入，并在组尾一次性写回四路状态（式 5）。采用等价 PyTorch 代数实现，不包含论文融合的 DeepGEMM/Triton 内核；门控参数归入无权重衰减的辅助 AdamW 参数组。插件 `nexttransformer/methods/simplehc`。 |
| `msar` | [Multi-Stream Attention Residuals](https://arxiv.org/abs/2610.13630v1)：多流深度注意力、时间源增强与自适应流混合 | 原始状态与宽度 4/8/12 的零初始化因果逐通道卷积构成四流。每三个 Transformer 层组成一个 block，子层输出先累加为单流状态，再做时间展开。每流独立 softmax depth read，通过 two-phase read 合并已完成源与当前部分和；HPre 用每流一个 sigmoid 标量混合四流。首层 attention 直接读取 embedding，最后 MLP 返回输入加输出，保留子层 pre-normalization。Query 和 HPre 使用辅助 AdamW，时间卷积参数使用非矩阵 AdamW。插件 `nexttransformer/methods/msar`；时间卷积内核的来源及许可位于 `_temporal_kernels.py` 文件头。 |
| `butterfly_res` | [ButterflyRes](https://github.com/yanghu819/butterflyres)：逐 token 八流 SO(8) 蝶形正交残差工作记忆 | 每个 token 维护 8 条并行残差流（`G = 24` 组 × `Dh = 64` 通道），由 token 嵌入广播初始化，不含任何时间卷积或跨 token 操作。每个子层使用无界 adaLN-Zero 读取路由（`rank = 56`，零初始化 `W_r2`）为注意力 Q/K/V 生成 3 路混合读取、为 MLP 生成 1 路混合读取；标准 pre-norm 子层输出后，匹配路由驱动的写入路由（零初始化 `W_p2`）预测 3 级 12 角超立方体 Butterfly-Givens SO(8) 正交旋转（奇偶子层交替使用步长序 `(1, 2, 4)` 与 `(4, 2, 1)`）、逐流 `(1 + g)` 门控与残差写入，最终经静态八流读出。校准后 FFN 宽度为 6,016（算力偏差 `+0.877%`）。所有 `residual_maps.*` 参数自动归入无权重衰减的辅助 AdamW 参数组。插件 `nexttransformer/methods/butterfly_res`，包含单 warp Triton 融合核与纯 PyTorch 回退实现。 |
| `clean_clb` | [Clean-CLB](https://github.com/yanghu819/butterflyres)：零 x0、纯有理闭环 SO(8) 蝴蝶残差工作记忆 | 每个 token 维护严格马尔可夫的 8 条并行残差流（`G = 24` 组 × `Dh = 64` 通道），去除跨层 `x0` 跳连、逐通道写入矩阵 `W_c`、槽键表 `K` 及状态更新与几何特征中的全部超越函数（`sin/cos/exp/log/tanh`）。每个子层由后验闭环控制器 `f(X_l, Y_l)`（`rank_h = 64`、`silu_rmsnorm` 及有界逆 Cayley 几何不变量 `phi(X_l, Y_l) in [-1, 1]`）驱动三拍 12 角有理 Cayley SO(8) 旋转、零曲率非对称有理阻尼 `gamma(u) in (0.32, 1.12)`（`eps_gamma = 0.12`、`eps_neg = 0.68`）、标量写入先验 `w_0` 与 3 路 Q/K/V 注意力读出（同时支持 1 路黑盒模式）；反向传播采用分组缩放 FP16 精确解析可逆反演（`anchor_every = 2`），提供单 warp Triton 核与纯 PyTorch 回退实现。校准后 FFN 宽度为 5,888（算力偏差 `+0.836%`）。所有 `residual_maps.*` 参数归入无权重衰减的辅助 AdamW 参数组。插件 `nexttransformer/methods/clean_clb`。 |
| `clean_clb_s4` | [Clean-CLB S=4](https://github.com/yanghu819/butterflyres) | 23 层完整注意力模型为每个 token 维护 4 条残差流。秩为 56 的控制器读取归一化的子层输入和子层输出，控制 Cayley 旋转和门控写入。注意力层分别读取 Q、K、V 时，控制器使用 Q 分支的输入。前馈层宽度为 6,016。 |
| `temporal_clb` | Clean-CLB（[ButterflyRes](https://github.com/yanghu819/butterflyres)）+ [Canon 层 A–D](https://arxiv.org/abs/2512.17351)：零 x0 纯有理八流 SO(8) 闭环蝴蝶残差与子层内部 4 抽头因果深度卷积 | 将 `clean_clb` 的严格马尔可夫 8 流闭环 Cayley SO(8) 旋转、非对称零曲率有理阻尼（`eps_gamma = 0.12`、`eps_neg = 0.68`）、3 角色 Q/K/V 注意力读出及精确解析可逆 FP16 反演（`anchor_every = 2`），与四个位置（`A` 注意力读出、`B` 值嵌入和 RoPE 之前的 Q/K/V 投影、`C` MLP 读出、`D` MLP 隐藏激活之前）的零初始化 4 抽头严格因果深度卷积结合。Canon 层完全位于子层内部，保持外层可逆 SO(8) 状态转移完整不变且第 0 步与 `clean_clb` 逐位一致；CUDA 上使用行主序融合 Triton Canon 核，CPU 与算力审计图走精确 `F.conv1d` 参考路径。校准后 FFN 宽度为 5,760（算力偏差 `-0.116%`）。`residual_maps.*` 与 Canon 卷积权重归入无权重衰减的 AdamW 参数组。插件 `nexttransformer/methods/temporal_clb`。 |
| `loomformer_v2` | [Loom Attention](https://arxiv.org/abs/2611.30634) · [Caiyun-AI/LoomFormer](https://github.com/Caiyun-AI/LoomFormer/tree/4123355b26eae03c666695702383bf9aebe6839d/pytorch/training) (Apache-2.0) | 每个 token 同时维护一条控制流和 48 个独立归一化的记忆槽。该插件改编自上游 PyTorch 训练引擎及 Triton 内核，采用零均值路由器、整头 QK RMSNorm 和缩放写入门。 |

残差家族的各方法与 `dense_full` 共用完整 MHA 骨干。对 Standard Residual 的配对差值应与相对 Dense 的总体差值分开报告。原论文在其他规模和 MoE 骨干上的增益不能直接推算本基准结果。

## 混合架构

逐层布局保存在 `layer_mixers`，加载时校验。各变体共用同一个模型构建器、审计、校准网格、准入流程和训练器。

| 方法 | 布局及来源 | 本地适配 |
|---|---|---|
| `deltanet_hybrid` | [DeltaNet](https://arxiv.org/html/2406.06484v1) 的全局混合布局 | 按 1 起算，第 2 层和第 N/2 + 1 层为完整因果 MHA，其余为 DeltaNet。N = 24 时即第 2 和第 13 层。采用原生 MHA 而非论文的局部 MQA；训练使用 FLA `chunk_delta_rule`。 |
| `gdn_hybrid` | Qwen3-Next 的 3:1 布局（`full_attention_interval: 4`） | 三个 GDN 接一个完整注意力，不复现 Qwen 的门控注意力、256 维 16Q/2KV、25% 部分 RoPE、零中心归一化或 MoE。 |
| `gdn_clean_clb` | [GDN-CLB](https://github.com/yanghu819/butterflyres) | 每 4 层由 3 层 Gated DeltaNet 和 1 层完整注意力组成。48 个四流控制器的秩为 24。完整注意力层分别读取 Q、K、V 输入，其余子层各读取一个输入。 |
| `gdn_hybrid_swa` | [Gated DeltaNet](https://arxiv.org/html/2412.06464v1) H1，按官方 `lit_gpt` 的块顺序排列 | 奇数层为 GDN，偶数层为窗口注意力。窗口含当前位置，共 2,048 个键。**在本基准 2,048-token 上下文中，窗口覆盖所有因果位置，实际是 1:1 的 GDN 与完整注意力。** 注意力层保留 QK 归一化与 VE。 |
| `kda_hybrid` | Kimi Linear 的 KDA，搭配注册的 MLA-NoPE | 三层 KDA 接一层完整因果 MLA-NoPE，N 可被 4 整除。查询潜变量 768，联合 KV 潜变量 256，12 个头，QK/V 维度 128，不用 RoPE、VE 表或 VE 门。Kimi 原配置不压缩查询，KV 潜维为 512，有 32 个头，KDA 门控亦不同。 |
| `qsa_hybrid` | GDN/GDN/GDN/QSA | 每第四层为 QSA，预算 256 tokens，压缩比 4。最初 512 步的稠密预热只影响 QSA 层。 |
| `moba_hybrid` | MoBA 接最后三个完整注意力层 | MoBA 块长 128、预算 256（含当前块）；N = 25 时，末三层 MHA 占 12%。无预热或辅助损失。 |

骨干的交替 VE 规则为 `gdn_hybrid` 和 `gdn_hybrid_swa` 的每个注意力层配置 VE；在 `gdn_hybrid` 中，每三个 GDN 层还有一个含 VE。VE 经投影后的 V 进入 GDN。

## 其他结构

| 方法 | 机制与对照 |
|---|---|
| `dense`（SSSL） | 24 块中 18 层用短窗口 512，6 层做全局注意力。它是历史模型和冻结算力锚点；本基准以每层完整注意力的 Dense 为基线，SSSL 单列为其他方法。 |
| `mqa`、`gqa` | 原生注意力减少 KV 头数，沿用 RoPE 和 QK 归一化：[MQA](https://arxiv.org/abs/1911.02150) 让唯一的 KV 头被所有 query 头共用；[GQA](https://arxiv.org/abs/2305.13245) 让 12 个 query 头每 4 个一组，分别共用 3 个 KV 头之一 | 骨干的注意力保持不变，只设 `kv_heads` 个 KV 头：`c_k` 和 `c_v` 每个 KV 头各出一组，RoPE 和乘以 1.2 的 QK RMSNorm 对每个共享 key 只作用一次，融合注意力核把每个 KV 头广播到它那一组 query 头。去掉 value embedding。已发布训练来自冻结源码；插件复现了它的参数量和训练算力，但未与它逐位比对。插件 `nexttransformer/methods/mqa` 和 `gqa`。 |
| `mla_qknorm`、`mla_nope_qknorm` | 带 QK 归一化的多头潜在注意力，分别保留和移除旋转维度。在共享的 MLA 模块上，RoPE 之后对每个重建出的 query 和 key 做骨干的 QK RMSNorm 并乘以 1.2。去掉 value embedding，RoPE 表按 64 维旋转部分计算。已发布训练来自冻结源码，插件移植了这份代码；在 CPU 上以 float32 计算时，插件与它的 seed 42 初始化和最终 checkpoint 输出逐位一致。插件 `nexttransformer/methods/mla_qknorm` 和 `mla_nope_qknorm`。 |
| `gated_attention`、`gated_attention_headwise` | [门控注意力](https://arxiv.org/abs/2505.06708)：每个头的 SDPA 输出在 `c_proj` 之前乘以 `σ(X W_θ)`，X 为块的预归一化输入；门控分数逐通道（elementwise，论文最佳设置，也是 Qwen3-Next 的做法）或逐头（headwise）计算，参见[官方代码](https://github.com/qiuzh20/gated_attention)。其余部分沿用 Dense 基线的注意力（VE、RoPE、QK 归一化、每层完整注意力）。官方代码把 W_θ 并入 `q_proj`，全部权重用 AdamW 训练；此处 W_θ 为独立的无偏置层 `output_gate`，按 `c_q` 的均匀分布规则初始化，与线性注意力的输出门一样归入 AdamW 辅助组，`c_q` 仍由 Muon 训练。逐通道门在 23 层时占预算的 7.0%，校准后深度降为 21 层、FFN 加宽到 6272；逐头门保持 Dense 的 23 层与 FFN 6144。插件位于 `nexttransformer/methods/`。 |
| `hydra` | 更深更窄的 AttnRes-Canon 主干，把哈希 n-gram 记忆作为额外的一个深度来源读取（参照 [Over-Tokenized Transformer](https://arxiv.org/abs/2501.16975) 的 over-encoding 和 [Engram](https://arxiv.org/abs/2601.07372)）；由 NextT-Gym 在 Arena v2 中找到 | 与 `attnres_full_canon_abcd` 相同（每块一个深度来源，4 抽头 Canon-A/B/C/D），但为 27 层、FFN 4608。每个位置把以它结尾的 bigram 和 trigram 各用两个多项式哈希映射到四张 256 列的嵌入表，各表行数是略小于 327,680 的不同质数；序列开头之前的位置读填充 id。四次查表结果拼接后做 RMS 归一化，再由一个从零初始化的矩阵（Muon）投影到模型宽度。结果不加到输入上，而是作为 AttnRes 深度注意力的又一个来源，由每个子层的 pseudo-query 和最终读出按 token 加权。这些表与 value embedding 放在一起（骨干的嵌入参数组，AdamW）。去掉记忆时，插件用同样的权重给出与 AttnRes-Canon 完全相同的计算。源码中还有一个混合专家 FFN 选项，此处未启用。插件 `nexttransformer/methods/hydra`。 |
| `canon_depth_lab` | AttnRes-Canon 主干，在每个注意力层加入[门控注意力](https://arxiv.org/abs/2505.06708)的逐头输出门；由 NextT-Gym 在 Arena v2 中找到 | 与 `attnres_full_canon_abcd` 相同（每块一个深度来源，4 抽头 Canon-A/B/C/D），另外每个注意力层有一个无偏置线性层 `output_gate`，把层输入映射为每个头一个 logit；每个头的注意力输出在 `c_proj` 之前乘以该 logit 的 sigmoid。该线性层按 ±sqrt(3/width) 均匀初始化，门控初始约为二分之一，用 AdamW 辅助组训练。去掉门控时，插件用同样的权重给出与 AttnRes-Canon 完全相同的计算。源码中还有子层级深度来源、分组深度读取、其他 Canon 卷积核和 SwiGLU FFN 等选项，在此配置中都取 AttnRes-Canon 的值。插件 `nexttransformer/methods/canon_depth_lab`。 |

训练时显式重建 MLA 的 K/V，再调用共有注意力接口。重建后的头不再做 QK 归一化，也没有输出门。没有归一化的 MLA 在 Muon 下可能出现 logits 增长，因此 QK 归一化变体作为插件 `mla_qknorm` 和 `mla_nope_qknorm` 单独注册。

## 历史原生模型

SSSL、MoR、LoopFormer-Fixed2 和 Circle Loop 使用早期原生轨道（`nexttransformer/models/native/`）。它们报告矩阵 FLOPs 估算，SSSL 为 4.775 GFLOPs/token。实现、运行 ID 和曲线均有保留；进入严格的等算力比较仍需要独立的完整成本凭证。Circle Loop 的研究过程见[竞技场案例](../../arena/circle-loop/)。

## 后端与数值边界

循环扫描实现提供独立的正确性参考。FLA 分块训练中，KDA 调用 `chunk_kda(disable_recompute=True)`，RetNet 调用带逐头对数衰减的 `chunk_simple_gla`，RWKV-7 调用 `chunk_rwkv7`（融合的分块 DPLR delta rule）。CUDA 因果卷积使用 `causal_conv1d(activation="silu")`；CPU 采用等价的 PyTorch 运算。注册路径明确指定 `scale=1`、`FLA_DISABLE_BACKEND_DISPATCH=1`。

在部分 GPU 和 Triton 3.4.0–3.7.0 的组合上，FLA 0.5.2 限制了 GDN 反向内核（FLA issue #640）。注册环境使用 Triton 3.5.1，因此 GDN 将标量对数衰减广播到各键通道，调用已验证的 KDA 内核。输出门控 RMSNorm 使用 FLA `rms_norm_gated`，CPU 和审计使用等价的 PyTorch 实现。

KDA、RetNet、GDN 的传递状态和累加使用 FP32，操作数与分块边界状态使用 BF16。KDA 和 GDN 的三角求逆使用 TF32。已训练的强门值可能使 KDA 的整块代数在 FP32 溢出，校验这类输入时应使用 FP64 循环参考实现。当前未保证二阶导数或优化的生成缓存。所有 ELU 变体使用稳定的 FP32 特征映射，运算保持 IEEE FP32、关闭 TF32，不做重计算。

## XSA 与 Inkling REL

**XSA** 实现 [Exclusive Self Attention](https://arxiv.org/abs/2603.09078v1) 的公式 2 / 算法 1：在普通因果 softmax 之后，逐头移除注意力输出在当前有效 value 方向上的投影。self 项仍参与 softmax；投影方向包含共享的门控 value embedding，保留 RoPE、QK 归一化、缩放与优化器。归一化及投影在低精度输入下使用 FP32。它适配论文的机制，不复刻论文的完整训练配方。

**Inkling REL** 独立替换 RoPE，使用查询相关的相对位置 logits；每头查询投影维度为 16，层内跨头共享距离表，覆盖 0–2047。实现保留共享 Dense 骨架的 QK 归一化、1.2 gain、1/sqrt(head_dim) 缩放、value embedding 与优化器，未引入源模型的 MoE、短卷积、GQA 或层布局。CPU 可微参考与原创 Triton 前向/反向计算同一函数。[插件说明](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/methods/inkling_rel/README.md) 列出固定的上游配置与源码版本及数值边界。

两个完成的 49.152B-token 运行保留原协议分数。训练后的 BOS 诊断用于解释 CORE 左截断对 SQuAD 的影响，不替换榜单结果。64-rank 布局已登记进运行审计（#57），详见各自的 run notes。
