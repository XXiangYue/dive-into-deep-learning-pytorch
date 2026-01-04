# 第 9 章 运行记录

环境：Python 3.10 / torch 2.x / CPU，`torch.manual_seed(0)`。
三组实验都不超过 10 秒，全部用合成数据。

## 实验 1：手写 GRU / LSTM 与 nn 对数（01_gru_lstm_scratch.py）

规模：$V=8$、$H=6$、$N=3$、$T=7$，权重用 `randn * 0.3` 初始化。

第一次跑：

```text
GRU 输出形状: (7, 3, 6) 与 nn.GRU 最大误差: 1.74e-01
LSTM 输出形状: (7, 3, 6) 与 nn.LSTM 最大误差: 3.21e-07
```

LSTM 一次就对上了（$3.2\times10^{-7}$ 是 float32 的正常舍入），
GRU 差了 $1.7\times10^{-1}$ —— **形状完全正确，只有数值不对**，这正是门控写反的典型症状。

对比公式后发现是更新门的两个系数对调了：

$$ \mathbf{H}_t=\mathbf{Z}_t\odot\tilde{\mathbf{H}}_t+(1-\mathbf{Z}_t)\odot\mathbf{H}_{t-1}
\quad\text{（错）}$$

$$ \mathbf{H}_t=\mathbf{Z}_t\odot\mathbf{H}_{t-1}+(1-\mathbf{Z}_t)\odot\tilde{\mathbf{H}}_t
\quad\text{（对）}$$

两种写法都「看起来像个门」，形状也一样，只有把权重搬进 `nn.GRU` 才抓得出来。
**这件事让我确认了一个方法论：自定义单元必须有数值对账，形状检查什么用都没有。**
