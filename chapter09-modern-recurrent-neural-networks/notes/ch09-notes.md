# 第 9 章 笔记：现代循环神经网络

## 骨架

```text
现代 RNN
├── 门控（解决梯度）
│   ├── 9.1 GRU  : 2 个门（R 重置, Z 更新），3 组参数
│   └── 9.2 LSTM : 3 个门（I, F, O）+ 候选记忆，4 组参数
│                 c_t = F ⊙ c_{t-1} + I ⊙ c~   ← 加法通路
├── 结构（解决表达力）
│   ├── 9.3 深层 RNN：层数堆叠
│   └── 9.4 双向 RNN：两个方向拼接
└── 任务结构（解决变长对齐）
    ├── 9.5 编码器-解码器
    └── 9.6 seq2seq：teacher forcing + 屏蔽 padding + BLEU
```

## 四条主线问题

1. GRU 的两个门分别对应第 8 章 BPTT 里的哪一项？
2. LSTM 比 GRU 多一个门，多出来的表达力值不值那 33% 的参数？
3. 双向 RNN 为什么不能用在生成任务上？
4. seq2seq 的「定长 context」瓶颈，第 10 章的注意力是怎么打破的？

第 4 个问题是我读这一章时最想搞清楚的 —— 因为书上说注意力是「让解码器每一步都回头看编码器的所有输出」，
那到底看的是什么？先留在这里。

## 9.1 GRU：两个门

$$\mathbf{R}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xr}+\mathbf{H}_{t-1}\mathbf{W}_{hr}+\mathbf{b}_r)$$

$$\mathbf{Z}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xz}+\mathbf{H}_{t-1}\mathbf{W}_{hz}+\mathbf{b}_z)$$

$$\tilde{\mathbf{H}}_t=\tanh(\mathbf{X}_t\mathbf{W}_{xn}+(\mathbf{R}_t\odot\mathbf{H}_{t-1})\mathbf{W}_{hn}+\mathbf{b}_n)$$

$$\mathbf{H}_t=\mathbf{Z}_t\odot\mathbf{H}_{t-1}+(1-\mathbf{Z}_t)\odot\tilde{\mathbf{H}}_t$$

**重置门 $\mathbf{R}_t$ 的位置很关键**：它乘在 $\mathbf{H}_{t-1}$ 上，而且是在**算候选状态之前**。
所以它控制的是「候选状态还能看到多少旧状态」。极端情形 $\mathbf{R}_t\to 0$ 时，
候选状态退化成只看当前输入 $\mathbf{X}_t$ —— 相当于「把历史清空、重新开始读」。

**更新门 $\mathbf{Z}_t$ 是门控的灵魂**。看最后那一行：如果 $\mathbf{Z}_t\approx 1$，
$\mathbf{H}_t\approx\mathbf{H}_{t-1}$，这一层就成了一步恒等映射。于是

$$\frac{\partial \mathbf{H}_t}{\partial \mathbf{H}_{t-1}} = \operatorname{diag}(\mathbf{Z}_t) + \operatorname{diag}(1-\mathbf{Z}_t)\frac{\partial \tilde{\mathbf{H}}_t}{\partial \mathbf{H}_{t-1}}$$

**这就是第 8 章里 ResNet 的 $\mathbf{I}+\partial F$ 搬到时间轴上**。
梯度可以沿 $\mathbf{Z}_t$ 这条「开关」直接穿回去，不用连乘 $\mathbf{W}_{hh}$。

**踩坑**：$\mathbf{Z}$ 到底乘在旧状态上还是新状态上，不同资料的记号不一样。
书上是 $\mathbf{Z}\odot\mathbf{H}_{t-1}+(1-\mathbf{Z})\odot\tilde{\mathbf{H}}$，
如果谁把这两个系数对调，公式看着仍然「合理」，形状也完全一样，但数值立刻不同。
我就是这么错的（见 run-log），只有把权重搬进 `nn.GRU` 对数才抓得出来。

参数量：$3h(i+h)+3h$，比 LSTM 的 $4h(i+h)+4h$ 少 25%。
