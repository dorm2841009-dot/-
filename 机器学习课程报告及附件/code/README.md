# MDM Token Ordering 复现代码（ICML 2025 Outstanding Paper 课程报告附件）

本目录包含论文 **"Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions"**（Kim et al., ICML 2025）的简化复现代码，以及本报告提出的改进算法实现。

## 文件说明

| 文件 | 说明 |
|---|---|
| `reproduce_mdm_sudoku.py` | 主程序（自包含）：数据生成 → 小型 MDM 训练 → 5 种解码策略评估 → 绘图与结果保存 |
| `../results/accuracy_results.json` | 各策略在不同难度下的完整准确率数字 |
| `../results/*.png` | 训练曲线、准确率柱状图、难度对比曲线 |
| `../results/mdm_sudoku.pt` | 训练好的模型权重（约 1MB，可复现实验无需重新训练） |

## 环境依赖

```
Python >= 3.10
torch >= 2.0
numpy >= 1.24
matplotlib >= 3.7
```
（本机验证环境：Python 3.13 / torch 2.11.0+cpu / numpy 2.4.4 / matplotlib 3.11.0，纯 CPU 运行）

## 运行方式

**方式 1：从头训练 + 多难度评估（约 5 分钟，CPU）**
```bash
python reproduce_mdm_sudoku.py --epochs 12 --n-train 6000 --eval-clues 50,45,40,35
```

**方式 2：加载已保存权重，仅重新评估（约 10 秒）**
```bash
python reproduce_mdm_sudoku.py --skip-train --load-model ../results/mdm_sudoku.pt \
       --eval-clues 50,45,40,35
```

## 六种解码策略（对应报告中的对比）

| 策略名 | 含义 | 来源 |
|---|---|---|
| `vanilla` | 随机顺序解掩码 | 论文 baseline |
| `top_prob` | 按最大概率排序 | 论文 §4.1 |
| `top_margin` | 按 Top-2 概率差排序 | 论文 §4.1（核心方法） |
| `caad` | margin + 行列宫候选数加权打分 | **本报告改进 1**（轻量排序器） |
| `cmad` | 约束屏蔽非法值 + margin 排序 | **本报告改进 2** |
| `mrv` | 最少剩余候选值优先（MRV） | **本报告改进 3**（主推改进点） |

## 核心公式对应代码位置

- 训练目标 L_θ（论文式 (1)） → 函数 `train()` 中的 cross_entropy
- 自适应解码 oracle F（论文 §4.1） → 函数 `decode_one()` 中 `scores = max_p` / `margin`
- 改进点约束打分 → 函数 `_candidate_counts()` / `_mask_invalid()`

## 复现结论（摘要，详见报告与 results/）

- 成功复现论文核心结论：自适应顺序 >> 随机顺序（50 提示数下 90% vs 29%）。
- 改进点 MRV 在 harder 设置（35 提示数）下比论文 top-margin 提升约 5 个百分点（33.3% vs 28.3%）。

---
本代码为课程报告复现用途编写，论文原始代码见 https://github.com/（论文作者未提供公开仓库，本实现按论文 §2/§4 描述独立完成）。
