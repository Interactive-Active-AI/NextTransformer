---
title: Dense 与 MoE 架构库
description: 在 PyTorch 和 Hugging Face Transformers 中用同一套方法名构建模型，对比 logits，并在单个设备上用 Trainer 从头训练。
---

[NextTransformer 的 PyPI 包](https://pypi.org/project/nexttransformer/)为 PyTorch 和 Hugging Face Transformers 提供相同的方法名。比如，`dense/mhc` 和 `moe/mhc` 分别选择 Dense 和 MoE 版 mHC。把方法名换成 `moe/more`，就可以在同一批输入上试用 MoRE。

下面的示例从 8 个 token ID 开始，在 CPU 上随机初始化模型。你可以核对两个接口的输出，再用 `Trainer` 更新一次参数。整个过程无需分词器、训练数据集或预训练权重。

也可以先打开 [Hugging Face Space](https://huggingface.co/spaces/NextTransformer/Methods) 选方法。在 **PyTorch** 和 **Transformers** 之间切换，就能复制对应的安装命令和示例代码。

## 选择安装方式

请在研究仓库之外新建 Python 3.10–3.13 环境。0.2.0 版使用 PyTorch 2.9.1，提供 **52 个 Dense 方法和 13 个 MoE 方法**。按需选择一条安装命令即可。

| 安装命令 | 功能 |
| --- | --- |
| `pip install nexttransformer` | 本地架构库和[独立 PyTorch 组件](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/layers/README.md)，包括 HC、mHC、AttnRes 和因果自注意力 |
| `pip install 'nexttransformer[hf]'` | 基础包和 `huggingface_hub`，可在 Python 中查询线上方法目录 |
| `pip install 'nexttransformer[transformers]'` | 基础包、Transformers 和 Accelerate，可使用 AutoClass 和 Trainer |

方括号内的名字代表可选依赖组。复制命令时请保留引号。下面的命令同时安装两组依赖，并固定示例所用的包版本。

```bash
python -m pip install 'nexttransformer[hf,transformers]==0.2.0'
```

另有 `[gpu]` 选项，可安装部分加速依赖。切换到 CUDA 前请确认对应方法的算子和精度要求。复现基准实验请使用[研究环境](../installation/)。

## 用 PyTorch 运行模型

基础包可以离线使用。方法名前的前缀用于区分同名架构，例如 `dense/mhc` 和 `moe/mhc`。

```python
import torch
from nexttransformer import library as nt

print(len(nt.list_models("dense")), len(nt.list_models("moe")))
ids = torch.arange(1, 9).unsqueeze(0)
for name in ("dense/mhc", "moe/more"):
    model = nt.create_model(name, seed=42)
    print(name, model(ids).shape)
    loss = model(ids[:, :-1], targets=ids[:, 1:])
    loss.backward()
```

全新安装 0.2.0 后，第一行输出为 `52 13`。两个模型的输出形状分别为 `[1, 8, 64]` 和 `[1, 8, 512]`，三维依次表示批大小、序列长度和词表大小。使用原生 PyTorch 接口时，调用方要把目标序列向前移动一位，让每个输入预测下一个 token。用 `-1` 标记忽略的位置。

Dense 小模型和自定义尺寸的 Dense 模型默认关闭标准值嵌入（VE）。调用 `nt.create_model("dense/mhc", value_embeddings="native")` 可沿用该方法的原始策略。参考配置保留原实验的 VE 设置。使用 MoE 时请省略这个参数。自定义尺寸和用 meta 设备查看参考模型的示例见[架构库 API](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/library/README.md)。

## 在本地使用 Transformers

NextTransformer 已[注册为 Hugging Face Hub 第三方模型库](https://github.com/huggingface/huggingface.js/pull/3066)。请安装 `[transformers]` 依赖组，在每个 Python 进程中导入 `nexttransformer.hf`，注册 `AutoConfig`、`AutoModel` 和 `AutoModelForCausalLM` 的本地映射。单独安装 Transformers 无法使用这些架构。

```python
import torch
from nexttransformer.hf import NextTransformerConfig
from transformers import AutoModelForCausalLM

ids = torch.arange(1, 9).unsqueeze(0)
config = NextTransformerConfig.from_method("dense/mhc", seed=42)
model = AutoModelForCausalLM.from_config(config)
output = model(input_ids=ids, labels=ids)
output.loss.backward()
print(output.logits.shape, output.loss.item())
```

这里直接传入**未移位的标签**，适配层内部会完成移位，并忽略标记为 `-100` 的位置。若要提取特征，可用 `AutoModel.from_config(config)` 构建模型，读取输出中的 `last_hidden_state`。

### 用 Trainer 训练一步

训练时请传入 `NextTransformerCallback`，让模型在正确的时机更新训练状态。下面的示例在 CPU 上累积两个微批次的梯度，更新一次参数，并关闭检查点保存。

```python
from nexttransformer.hf import NextTransformerCallback, NextTransformerConfig
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

config = NextTransformerConfig.from_method("moe/more")
rows = [[1, 2, 3, 0, 5, 6, 7, 8], [4, 5, 6, 0, 8, 9, 10, 11]]
trainer = Trainer(
    model=AutoModelForCausalLM.from_config(config),
    args=TrainingArguments(
        output_dir="trainer-output", use_cpu=True, max_steps=1,
        per_device_train_batch_size=1, gradient_accumulation_steps=2,
        optim="adamw_torch", save_strategy="no", report_to="none",
    ),
    train_dataset=[{"input_ids": row, "labels": row} for row in rows],
    callbacks=[NextTransformerCallback()],
)
print(trainer.train().global_step)
```

[适配层](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/hf/README.md)支持在单个设备上用完整序列从头训练。0.2.0 版适配层暂不支持加载预训练权重、文本生成、KV 缓存、分布式训练或断点恢复。要使用已经发布的权重，请按对应的 [Hub 模型卡](https://huggingface.co/NextTransformer/models)操作。

## 对比两个接口的 logits

如果把已有的 PyTorch 实验迁移到 Transformers，可以先分别构建两个模型，在更新参数前核对输出。
下面的示例固定输入、词表大小和随机种子，逐个检查 Dense 版 mHC、MoE 版 mHC 和 MoRE。

```python
import torch
from nexttransformer import library as nt
from nexttransformer.hf import NextTransformerConfig
from transformers import AutoModelForCausalLM

ids = torch.arange(1, 9).unsqueeze(0)
with torch.no_grad():
    for method in ("dense/mhc", "moe/mhc", "moe/more"):
        native = nt.create_model(method, vocab_size=1024, seed=42).eval()
        config = NextTransformerConfig.from_method(method, vocab_size=1024, seed=42)
        lm = AutoModelForCausalLM.from_config(config).eval()
        assert native.library_config.fingerprint == config.to_library_config().fingerprint
        torch.testing.assert_close(native(ids), lm(input_ids=ids).logits)
        print(method, "OK")
```

第一项检查对比配置指纹，覆盖库版本、方法名、尺寸、插件选项和随机种子。第二项检查对比同一个方法在两个接口下的 logits，形状均为 `[1, 8, 1024]`。
每个方法通过检查后都会打印 `OK`。配置指纹只记录构建模型所需的信息，不包含训练后的权重。

## 在 Hub 上查看新方法

安装 `[hf]` 依赖组后，可以对比最新通过验证的版本和本地已安装的方法。

```python
from nexttransformer import library as nt

catalog = nt.hub_catalog()
print(catalog["version"])
print(sorted(set(catalog["methods"]) - set(nt.list_models())))
```

如果输出的列表为空，说明线上目录里的方法本地都已安装。用 `nt.list_models("moe", source="hub")` 可以只查看线上 MoE 方法，用 `nt.hub_catalog(version="0.2.0")` 可以查看指定版本的目录。

每次 PyPI 正式版本通过验证后，Space 会自动更新。查询目录只读取 JSON。要使用新增的实现，请按需升级本地包及其可选依赖，然后重启 Python。

```bash
python -m pip install --upgrade 'nexttransformer[hf,transformers]'
```
