---
title: 提交 Flash Residuals 算子
description: 为 PyTorch 参考实现、Exact 或 Fast 内核和配对训练基准准备可复核的证据。
---

算子可以独立提交。贡献 PyTorch 参考实现无需跑完整的架构榜单训练。提交前请看[完整协议与 PR 清单](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/CONTRIBUTING.md)。

## 要提交什么

| 贡献类型 | PR 中应提供的内容 |
|---|---|
| PyTorch 参考实现 | 公式与来源、形状、数据类型、跨层状态、CPU 示例、输出和梯度测试 |
| 融合内核 | 参考实现、分派规则、不支持的输入、GPU 前反向测试和数值保证范围 |
| 训练接入 | 显式启用的[示例插件](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/flash_residuals/examples/plugins)、检查点回放和独立训练曲线 |
| 提速或显存结果 | 配对的参考与加速数据、软硬件环境、命令、原始 JSON 和失败记录 |

新增算子族或改动共享接口时先[开 issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose)。函数放在 `flash_residuals/ops/<family>/`，可训练模块放在 `modules/`。CPU 导入不应依赖 CUDA、Triton 或主仓库训练器。注明实现来源并保留许可证。

## 验证正确性

在仓库根目录执行以下命令。第一条检查 CPU 路径，第二条在声明支持的 GPU 上运行。注明跳过的测试，覆盖内核边界附近的形状和非连续输入。有状态的读取算子还应验证因果性与重计算。

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q flash_residuals/tests tests/test_flash_residuals_compat.py
python -m pytest -q flash_residuals/tests tests/test_flash_residuals_integration.py
```

**Exact** 要求声明范围内的输出和梯度与参考实现逐位一致。**Fast** 允许舍入顺序不同，需披露容差和最大误差。基准显式要求加速时，如果输入不支持该内核，应明确报告，不能把回退到参考路径的耗时当作加速结果。

## 验证训练和性能

在[基准模型和一致性检查器](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/flash_residuals/benchmarks)里注册配对实现。下面以 mHC 为例。

```bash
python -m flash_residuals.benchmarks.verify_parity --methods mhc --steps 50
python -m flash_residuals.benchmarks.bench_e2e --methods dense,mhc_torch,mhc_fast \
  --width 1536 --layers 23 --batch-size 8 --seq-len 2048 --out-json paired.json
```

两个模型从相同权重出发，读取相同批次，各自独立更新。全部 50 步都应为有限值。损失的最大相对误差应 **≤ 0.001**，全局梯度范数的最大相对误差应 **≤ 0.01**。每一步复制参考模型权重仅用于诊断。

在相同设备、优化器、模型形状下对比完整训练步。标准独立基准预热 3 步，计时 6 步，记录含预热的峰值已分配显存（GiB）。加速比取同一方法参考耗时除以加速耗时。额外开销用同组 Dense 基线计算。保留显存不足的记录，缺失耗时的比值留空。[配对报告示例](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/benchmarks/reports/sm80.md)。

## 提交与发布

追加原始测量文件，保留旧记录。在 [PR 清单](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/CONTRIBUTING.md#4-open-the-pull-request)中列出命令、环境、原始证据和局限性。提速结论只适用于实测配置。架构榜成绩另走 [Dense](../submit-a-result/) 或 [MoE](../../moe/protocol/) 正式流程。[Fast 模式](../flash-residuals/)仍仅用于研究。
