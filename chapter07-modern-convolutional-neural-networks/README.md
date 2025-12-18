# 第 7 章 现代卷积神经网络

## 这一章在讲什么

第 6 章的 LeNet 只有 5 层、6 万参数。这一章要回答一个问题：
**从 LeNet 到 ResNet，网络是怎么变深 20 倍的，每一步靠什么撑住？**

我的答案是四个东西，按时间顺序登场：

| 年代 | 网络 | 关键手段 | 深度 | 参数量 |
|---|---|---|---|---|
| 1998 | LeNet | 卷积 + 池化 | 5 | 6 万 |
| 2012 | AlexNet | ReLU + Dropout + 数据增广 + 双 GPU | 8 | 6000 万 |
| 2014 | VGG | 重复 $3\times3$ 小块，通道翻倍/分辨率减半 | 16~19 | 1.4 亿 |
| 2014 | NiN / GoogLeNet | $1\times1$ 卷积 + 全局平均池化 + 多分支 | 22 | 500 万 |
| 2015 | ResNet | 残差连接 + BN | 152 | 6000 万 |
| 2016 | DenseNet | 稠密连接，通道线性增长 | 121 | 800 万 |

## 知识点清单

- 7.1 AlexNet：结构没变多少，赢在激活、正则和算力
- 7.2 VGG：块式设计，两个 $3\times3$ 顶一个 $5\times5$
- 7.3 NiN：$1\times1$ 卷积当逐像素 MLP，全局平均池化替掉全连接
- 7.4 GoogLeNet：Inception 多分支并行
- 7.5 批量归一化（BN）：训练用 batch 统计量，推理用滑动统计量
- 7.6 ResNet：$y=f(x)+x$，让「学恒等映射」变便宜
- 7.7 DenseNet：拼接而非相加，特征复用

## 产出物

| 文件 | 内容 |
|---|---|
| `code/01_residual_block.py` | 手写 `Residual`，量化 18 个块时有无残差的梯度范数差别 |
| `code/02_batchnorm_compare.py` | 手写 `batch_norm`，与 `nn.BatchNorm2d` 对齐，BN 前后训练对比 |
| `code/03_blocks_zoo.py` | VGG 块 / NiN 块 / Inception / 稠密块，参数量统计 |
| `notes/ch07-notes.md` | 逐节笔记与公式 |
| `notes/run-log.md` | 运行记录（含两次返工） |
| `exercises/ch07-exercises.md` | 习题与解答 |

## 计划

重点不是背结构，而是把三个「能自己写出来」的东西写出来：
**残差块、BN、稠密块**。其余的 AlexNet/VGG/GoogLeNet 我按块统计参数量，理解设计动机就够了。

## 完成进度

- [x] 7.1 AlexNet：只做结构分析和参数量分布，确认 85% 参数在分类头
- [x] 7.2 VGG：块式设计，两个 $3\times3$ 顶一个 $5\times5$ 的推导写完（18 vs 25 参数）
- [x] 7.3 NiN：$1\times1$ 卷积 + 全局平均池化，参数 1712
- [x] 7.4 GoogLeNet：Inception 四分支手写，通道 16→64，参数 5172
- [x] 7.5 BN 手写并与 `nn.BatchNorm2d` 完全对齐（$10^{-7}$ 量级）
- [x] 7.5 BN 前后对比：同 lr=0.8，第 4 个 epoch acc 0.74 vs 0.96
- [x] 7.6 残差块手写，18 个块时第一层梯度范数差约 700 倍（无 BN 情形）
- [x] 7.7 DenseNet 稠密块 + 过渡层，通道 3→35→16
- [x] 习题 7.1 / 7.2 / 7.5 / 7.6 / 7.7 共 8 题

## 两次返工

| 文件 | 问题 | 修法 |
|---|---|---|
| `code/01_residual_block.py` | 投影分支漏 `stride`，下采样时加法形状不符 | 1x1 卷积同时传 `stride=strides`，并加 `assert` |
| `code/02_batchnorm_compare.py` | `momentum` 方向写反 + `running_var` 缺无偏修正 | 改成 $(1-m)\cdot\text{old}+m\cdot\text{new}$，var 乘 $m/(m-1)$ |

## 本章产出

| 文件 | 有效行数 | 说明 |
|---|---|---|
| `code/01_residual_block.py` | 98 | 残差块 + 深网梯度探测 |
| `code/02_batchnorm_compare.py` | 120 | 手写 BN + 数值对齐 + 训练对比 |
| `code/03_blocks_zoo.py` | 100 | VGG/NiN/Inception/稠密块 + 参数统计 |

## 下一步

第 8 章开始处理序列。我预计最难的是 BPTT 的推导 —— 反向要沿时间轴展开，
梯度是连乘，所以和这一章的「梯度通路」问题其实是同一件事。
先把 RNN 单元和数据流水线写出来，再谈梯度裁剪。
