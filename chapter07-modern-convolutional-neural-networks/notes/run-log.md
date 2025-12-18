# 第 7 章 运行记录

环境：Python 3.10 / torch 2.x / 纯 CPU，`torch.manual_seed(0)`。
不训练大模型，最长的一次是 8 层卷积网跑 4 个 epoch（约 6 秒）。

## 实验 1：四类块的参数量（03_blocks_zoo.py）

命令：`python code/03_blocks_zoo.py`

| 块 | 输入 | 输出 | 参数量 |
|---|---|---|---|
| VGG 块（2 conv, 1→8） | $1\times1\times64\times64$ | $1\times8\times32\times32$ | 664 |
| NiN 块（3→8, $k=5$） | $1\times3\times32\times32$ | $1\times8\times28\times28$ | 1712 |
| Inception（16→64） | $1\times16\times16\times16$ | $1\times64\times16\times16$ | 5172 |
| 稠密块（4 层, $k=8$） | $1\times3\times8\times8$ | $1\times35\times8\times8$ | 11672 |
| 过渡层（35→16） | $1\times35\times8\times8$ | $1\times16\times4\times4$ | 646 |

手算核对过两行：

- NiN：$8\cdot3+8=32$，$8\cdot8\cdot25+8=1608$，$8\cdot8+8=72$，合计 1712；
- 稠密块第 $i$ 层输入是 $3+8i$ 通道，1x1 压到 32 再 3x3 出 8，
  四层加起来 11672，其中 BN 的 $\gamma,\beta$ 一共占了
  $2(3+11+19+27)+2\cdot4\cdot32=376$（每个卷积前都挂了一个 BN，很容易漏数）。

稠密块的通道增长是真的快：4 层就从 3 涨到 35，没有过渡层压着根本没法堆深。

## 实验 2：有/无残差的梯度范数（01_residual_block.py）

第一次直接崩了：

```text
RuntimeError: The size of tensor a (32) must match the size of tensor b (16)
at non-singleton dimension 3
```

定位：`Residual` 里投影分支写成了 `nn.Conv2d(in_channels, out_channels, kernel_size=1)`，
漏了 `stride=strides`。于是主分支下采样到 $16\times16$，shortcut 还停在 $32\times32$，
加法当场报错。**修法见实验 4。**

先只跑 plain 那两组（它们不经过投影分支），拿到的是：

| 配置 | loss | 第一层梯度范数 | 主干输出 std |
|---|---|---|---|
| plain 18 blocks | 2.42 | $3.41\times10^{-6}$ | 0.021 |
| plain 18 blocks + BN | 2.30 | $1.12\times10^{-3}$ | 0.611 |

梯度差了一千倍 —— 36 层裸卷积，梯度传到第 1 层基本没了，输出 std 也塌到 0.02。

## 实验 3：手写 BN 与 nn.BatchNorm2d 对照（02_batchnorm_compare.py）

第一轮打印：

```text
4D 输入: 输出差 4.77e-07  running_mean 差 1.93e-02  running_var 差 3.11e-02
2D 输入: 输出差 3.58e-07  running_mean 差 2.44e-02  running_var 差 9.62e-03
```

**输出**对齐得很好（$10^{-7}$ 量级，float32 舍入），说明归一化本身写对了。
但两个滑动统计量都不对，查出来是两件事：

1. `momentum` 方向写反了。我按「滑动平均」的直觉写
   $m\cdot\text{old}+(1-m)\cdot\text{new}$，而 PyTorch 是 $(1-m)\cdot\text{old}+m\cdot\text{new}$。
   $m=0.1$ 时我的版本几乎不更新，所以 `running_mean` 停在初始值附近，差了 0.019；
2. `running_var` 用的是**无偏**方差，我直接存了有偏的。
   本次 $m=2\cdot4\cdot4=32$，偏差倍数 $32/31\approx1.032$，所以 $3.11\times10^{-2}$ 的差距几乎全来自这里。

## 实验 4：BN 前后训练对比（同一个网络、同一个 lr=0.8）

数据：10 类高斯模板（$1\times28\times28$）+ 噪声 1.0，384 张，`batch=64`，
`SGD(momentum=0.9)`，4 个 epoch。

无 BN：

| epoch | loss | acc |
|---|---|---|
| 1 | 2.05 | 0.31 |
| 2 | 1.32 | 0.55 |
| 3 | 0.94 | 0.68 |
| 4 | 0.79 | 0.74 |

有 BN：

| epoch | loss | acc |
|---|---|---|
| 1 | 0.91 | 0.66 |
| 2 | 0.38 | 0.87 |
| 3 | 0.21 | 0.93 |
| 4 | 0.14 | 0.96 |

同样的学习率，有 BN 的第 1 个 epoch 就干到了无 BN 第 4 个 epoch 的水平。
我把 lr 调到 0.1 重跑无 BN 版本能到 0.89，但那时候有 BN 版本已经 0.96 了 ——
**BN 的实际收益是「允许大学习率」，不是「免费涨点」。**

train/eval 模式那个小实验也很有意思：`batch=1` 时训练模式输出绝对值最大 `0.000`，
推理模式 `2.417`。因为单样本的均值就是它自己，归一化之后恒为 0，只剩 $\beta$。
这也是为什么 BN 网络在 batch 很小时会掉点。
