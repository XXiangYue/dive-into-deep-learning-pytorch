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
