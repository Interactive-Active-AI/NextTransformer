---
title: 模型 API
description: 在 Python 中构建、加载、评测任意已注册的方法并采样。
---

所有内置方法和插件都通过同一个接口构建。

```python
from nexttransformer.models import build_model, load_model, METHODS, FAMILY
from nexttransformer.models.config import candidate_config, debug_config

model = build_model(debug_config("dsa"))                       # 调试尺寸的已注册方法（CPU 也能跑）
model, saved = load_model("runs/dsa/checkpoint_00046875", "cuda")   # 训练好的检查点
print(len(METHODS), sorted(set(FAMILY.values())))
```

正式使用前要先准入配置；准入会对照代码和 PyTorch 构建检查成本证明：

```python
from nexttransformer.protocol.admission import admit_config
from nexttransformer.models import build_model
from nexttransformer.training.optimizer import build_optimizer

config, proof = admit_config("configs/linear/kda.json")
model = build_model(config, "cuda")
model.set_training_stage(0)   # 在构建优化器和 DDP 之前确定可训练参数
optimizer = build_optimizer(model)
```

## 调用模型

- `model(x, y)` 返回标量训练目标（交叉熵加上已登记的辅助损失）。
- `model(x)` 返回 float32 logits。
- `model(x, y, loss_reduction="none")` 返回不含辅助项的逐 token 交叉熵；BPB 使用它。
- `model(x, embed_override=(mask, values))` 在掩码标记的位置替换 token 嵌入；见下文。
- `model.eval()` 选择已登记的评测深度或退出策略。
- `last_lm_loss`、`last_aux_loss`、`last_stats` 和 `last_trace` 提供最近一次调用的诊断信息。

用 `set_step(step)` 设置优化器步数，用 `set_row_offset(row_id)` 设置每个 microbatch 的首个全局行号；带有键控随机性的方法（例如
Huginn 的采样深度）依赖它们。

## 替换嵌入

对于含有非 token 内容的行，例如图像 patch，可以用一个可选参数在指定位置替换嵌入：

```python
mask = torch.zeros(x.shape, dtype=torch.bool); mask[:, 1:5] = True   # 表示“不是 token”的 id 所在的位置
values = torch.randn(int(mask.sum()), config.width, dtype=model.transformer.wte.weight.dtype, device=x.device)
logits = model(x, embed_override=(mask, values))                      # 加上 targets 时：同上的训练目标
```

- `mask` 是与 `x` 同形状的 `bool` 张量。`values` 形状为 `(N, width)`，每个为 True 的位置对应一行，按行优先顺序
  （即 `masked_scatter` 的顺序）排列，与 `x` 在同一设备上，并使用嵌入的数据类型。
- 在为 True 的位置，token 嵌入 `transformer.wte` 返回 `values` 的对应行：这是每个方法读取嵌入的地方，位于外壳的归一化和
  smear 之前。`value_embeds` 中的每张表在该位置返回零，因为这个 id 不应选出任何学到的 value。其他位置不变。
- 梯度会流回 `values`。没有 value 嵌入的方法只替换 token 嵌入。
- 替换只作用于请求它的那次调用，且只作用于传入的那个模型。`(mask, values)` 在该次调用期间被保存在该模型自有的
  一个上下文变量中，并由其嵌入模块上的前向钩子读取；同一模型上另一个线程或任务中的普通或带替换的调用读取各自的
  上下文，另一个模型上的调用读取那个模型的变量，因此重叠的调用永远不会看到彼此的 mask 或 values。钩子在构建时
  安装；直接构造的 `ReferenceLM(config)` 在第一次带替换的调用时安装，复制的模型（`copy.deepcopy`）拥有自己的
  上下文。不传该参数时钩子什么也不做，每个方法的计算与原来相同。
- 每个为 True 的位置都要有对应的一行 `values`；行数在主机上读取（`mask.sum()`），因此带替换的调用会在读取嵌入之前
  同步一次设备。由于这一主机读取，带替换的调用无法捕获成 CUDA graph。
- 成本审计覆盖了替换所用的全部算子，因此替换不会增加前向计数；流向 `values` 的梯度是一次 `scatter_add`。
- 每个由 `ModelConfig` 构建的方法都接受该参数，包括带 `model` 钩子的插件（[插件指南](../guides/plugins/)）。
  历史 native 轨道不接受它；可选的 `--speedups` 运行时通过相同机制转发它。

## 评测与采样

```bash
python -m nexttransformer.evaluate --checkpoint runs/dsa/checkpoint_00046875 --output eval.json --eval bpb,core
python -m nexttransformer.generate --help
```

检查点按参数名保存张量，配置保存为普通字典，因此加载时不需要 pickle 代码。参数名和配置字段是检查点兼容性的一部分。

## 模型族与模块

| 模块 | 内容 |
|---|---|
| `registry.py` | 已注册的方法及其所属模型族 |
| `config.py` | `ModelConfig`、hybrid 布局、候选配置和调试配置 |
| `backbone.py` | nanochat d24 GPT 主干（按字节锁定的上游文件） |
| `lm.py` | `ReferenceLM`：由主干和各族的 mixer 组装出每个已注册的方法 |
| `looped.py`、`sparse.py`、`linear.py`、`residual.py`、`others.py` | 各模型族的实现 |
| `native/` | 历史 native 轨道：SSSL、MoR、LoopFormer、Circle Loop |
| `plugins.py` | `nexttransformer/methods/` 中贡献方法的插件接口 |
