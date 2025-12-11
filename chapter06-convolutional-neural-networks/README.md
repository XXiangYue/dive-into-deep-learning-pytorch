# 第 6 章 卷积神经网络

## 这一章要解决什么

第 4、5 章的网络把图像拉平成一维向量送进全连接层，有两个硬伤：

1. **参数爆炸**：$3\times224\times224$ 的图接 1000 维隐层，光这一层就 1.5 亿参数；
2. **删掉了空间结构**：拉平之后，第 3 个像素和它右边的邻居在参数矩阵里毫无关系。

卷积用「局部连接 + 权值共享」同时解决这两点。这一章就是从零把卷积算子写出来，
一直写到 LeNet 能在一个小数据集上真的收敛。

## 知识点清单

- 6.1 从全连接到卷积：平移不变性（translation invariance）与局部性
- 6.2 图像卷积：互相关（cross-correlation）——深度学习里的「卷积」其实不翻转核
- 6.3 填充与步幅：输出尺寸 $o=\lfloor (n+2p-k)/s\rfloor+1$
- 6.4 多输入多输出通道、$1\times1$ 卷积
- 6.5 汇聚层（pooling）：最大汇聚与平均汇聚
- 6.6 LeNet：conv-pool-conv-pool-fc-fc-fc

## 产出物

| 文件 | 内容 |
|---|---|
| `code/01_corr_from_scratch.py` | 手写 `corr2d`、与 `nn.Conv2d` 数值对照、`im2col` 加速版 |
| `code/02_conv_padding_stride.py` | 填充/步幅/多通道实现，尺寸公式三方校验 |
| `code/03_pooling_lenet.py` | 汇聚层手写、LeNet、合成小图像上跑 3 个 epoch |
| `notes/ch06-notes.md` | 逐节笔记、公式推导、踩坑 |
| `notes/run-log.md` | 实际运行记录（种子、loss、acc、耗时） |
| `exercises/ch06-exercises.md` | 课后习题与我的解答 |

## 学习计划

- 第 1 天：6.1 ~ 6.3，手写 `corr2d`，把尺寸公式自己推一遍；
- 第 2 天：6.4 ~ 6.5，通道与汇聚，重点搞清楚参数量怎么数；
- 第 3 天：6.6 LeNet，跑通训练，记录 loss/acc 曲线；
- 第 4 天：做习题，回头补笔记里没想清楚的地方。

## 环境

Python 3.10 + torch 2.x，纯 CPU。本章所有实验都用合成小张量，
不需要下载 Fashion-MNIST，脚本单次运行都在几秒内。

## 完成进度

- [x] 6.1 ~ 6.3 笔记 + 手写 `corr2d`
- [x] `nn.Conv2d` 数值对照（误差 1.19e-07）、`im2col` 版本（快 6.5 倍）
- [x] 6.3 填充/步幅：公式、手写、`nn.Conv2d` 三方对齐，踩了 padding 重复计入的坑
- [x] 6.4 多通道与 $1\times1$ 卷积，参数量手算对上了
- [x] 6.5 汇聚层手写，反传规则推完
- [x] 6.6 LeNet 在合成数据上 3 个 epoch，val acc 0.906
- [x] 习题 6.2 / 6.3 / 6.5 / 6.6 共 6 题，其中 6.6.2 没做严格控制变量
- [ ] 6.6 的 LeNet 还没在真的 Fashion-MNIST 上跑（要下载，先跳过）

## 本章产出

| 文件 | 有效行数 | 说明 |
|---|---|---|
| `code/01_corr_from_scratch.py` | 81 | 互相关、`im2col`、计时 |
| `code/02_conv_padding_stride.py` | 75 | 填充/步幅/多通道/尺寸公式 |
| `code/03_pooling_lenet.py` | 101 | 汇聚层 + LeNet + 训练循环 |

## 下一步

第 7 章要回答的是「LeNet 之后网络怎么变深的」：AlexNet 靠 ReLU + Dropout 撑住深度，
VGG 靠重复的小核块，ResNet 靠残差让梯度有捷径，BN 让深层网络训得动。
我准备先把 ResNet 的残差块和 BN 手写一遍再去看书上代码。
