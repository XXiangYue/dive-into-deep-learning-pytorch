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

## 9.2 LSTM：三个门 + 候选记忆

$$\mathbf{I}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xi}+\mathbf{H}_{t-1}\mathbf{W}_{hi}+\mathbf{b}_i)$$
$$\mathbf{F}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xf}+\mathbf{H}_{t-1}\mathbf{W}_{hf}+\mathbf{b}_f)$$
$$\mathbf{O}_t=\sigma(\mathbf{X}_t\mathbf{W}_{xo}+\mathbf{H}_{t-1}\mathbf{W}_{ho}+\mathbf{b}_o)$$
$$\tilde{\mathbf{C}}_t=\tanh(\mathbf{X}_t\mathbf{W}_{xc}+\mathbf{H}_{t-1}\mathbf{W}_{hc}+\mathbf{b}_c)$$

$$\mathbf{C}_t=\mathbf{F}_t\odot\mathbf{C}_{t-1}+\mathbf{I}_t\odot\tilde{\mathbf{C}}_t,\qquad
\mathbf{H}_t=\mathbf{O}_t\odot\tanh(\mathbf{C}_t)$$

和 GRU 最大的结构差别是：LSTM 多了一条**只做加法**的 cell state 通路。
$\mathbf{C}_t$ 不经过任何非线性，也不被 $\tanh$ 压缩，它就是一路加过来的。

$$\frac{\partial \mathbf{C}_t}{\partial \mathbf{C}_{t-1}}=\operatorname{diag}(\mathbf{F}_t)$$

只要遗忘门接近 1，这条通路的雅可比就接近单位矩阵 —— **梯度不衰减**。
这和 ResNet 的 $y=x+F(x)$ 是同一个思想，只不过这里的「深度」是时间步数。

**我的理解**：遗忘门 $\mathbf{F}$ 的默认行为是「保留」（sigmoid 输出接近 1 时什么也不做），
而普通 RNN 的默认行为是「重写」（$\mathbf{h}_t$ 完全覆盖 $\mathbf{h}_{t-1}$）。
**把一个「默认保留」的结构训成「选择性遗忘」，比把一个「默认重写」的结构训成「选择性保留」容易得多**
—— 这是我觉得 LSTM 好用的根本原因，比「三个门」这个说法更本质。

$\mathbf{O}_t$ 则决定了「这一时刻要暴露多少记忆给外面」。注意 $\mathbf{C}_t$ 是内部状态，
$\mathbf{H}_t$ 才是输出 —— 两者分离，这也是 LSTM 和 GRU 的一个区别（GRU 只有一个状态）。

参数量对比（输入 $i$、隐层 $h$）：

| 单元 | 组数 | 参数量 |
|---|---|---|
| 普通 RNN | 1 | $h(i+h)+h$ |
| GRU | 3 | $3h(i+h)+3h$ |
| LSTM | 4 | $4h(i+h)+4h$ |

$i=h=64$ 时：RNN 8256、GRU 24768、LSTM 33024。

## 9.3 深层 RNN

第 $l$ 层的输入是第 $l-1$ 层的**整个输出序列**（不是最后一步）：

$$\mathbf{H}_t^{(l)}=f\left(\mathbf{H}_t^{(l-1)},\ \mathbf{H}_{t-1}^{(l)}\right)$$

和 CNN 堆层的作用类似：浅层学局部模式，深层学组合模式。
但 RNN 堆层的代价比 CNN 大 —— 每加一层，梯度回传的路径就多乘一个雅可比。

PyTorch 里就是 `nn.RNN(..., num_layers=2)`，注意它的输出：

- `output`：$(T,N,2h)$（双向时）或 $(T,N,h)$，是**最后一层**每个时间步的输出；
- `h_n`：$(L\cdot 2,N,h)$（双向）或 $(L,N,h)$，是**每一层**最后一步的隐状态。

**踩坑**：双向时 `h_n` 的形状是 $(L\cdot2,N,h)$，前向和反向的隐状态**按层交错**排列：
第 0 层前向在 `h_n[0]`、第 0 层反向在 `h_n[1]`、第 1 层前向在 `h_n[2]`……
我一开始以为前 $L$ 个是前向、后 $L$ 个是反向，取错了层。

## 9.4 双向 RNN

$$\overrightarrow{\mathbf{H}}_t=f\left(\mathbf{X}_t,\overrightarrow{\mathbf{H}}_{t-1}\right),\qquad
\overleftarrow{\mathbf{H}}_t=f\left(\mathbf{X}_t,\overleftarrow{\mathbf{H}}_{t+1}\right)$$

$$\mathbf{H}_t=\left[\overrightarrow{\mathbf{H}}_t;\ \overleftarrow{\mathbf{H}}_t\right]\in\mathbb{R}^{2h}$$

**什么时候能用**：整条序列都在手上时（序列标注、句子的编码器）。
**什么时候不能用**：自回归生成 —— 生成第 $t$ 个 token 时，右边还不存在。

所以 seq2seq 里编码器可以双向，**解码器绝不能双向**。这个区分我记了很久才分清，
因为书上「双向 RNN」和「编码器-解码器」是两节，看起来没关系。

我在 `code/02` 里造了一个**对称任务**来验证双向的必要性：
标签是「左右邻居是否相等」，单向模型理论上看不到右边，准确率上不去。
结果确实如此（0.78 vs 0.93），这比只看形状更有说服力。

## 9.5 编码器-解码器

$$\text{编码器}: \mathbf{c}=q(\mathbf{x}_1,\dots,\mathbf{x}_T),\qquad
\text{解码器}: \mathbf{y}_{t'}=g(\mathbf{c},\mathbf{y}_1,\dots,\mathbf{y}_{t'-1})$$

编码器把变长输入压成一个**定长**的 context 向量 $\mathbf{c}$（通常是最后一步的隐状态），
解码器从这个 $\mathbf{c}$ 出发，一步一步生成输出。

好处：输入输出长度可以完全不同（翻译就是这样）。
坏处：**所有信息必须挤进一个定长向量**。

**这个瓶颈有多严重？** 我做序列反转任务时体会很深：输入 5 个符号、输出 5 个符号，
$h=32$ 的 context 装得下，学得很好。但如果把长度加到 20，
我猜性能会明显下降 —— 因为解码器必须从同一个 $\mathbf{c}$ 里「倒着读」出全部 20 个符号。

第 10 章的注意力就是冲着这个瓶颈去的：不再只给解码器一个 $\mathbf{c}$，
而是让它每一步都能看到编码器的**所有**输出 $\mathbf{h}_1,\dots,\mathbf{h}_T$，
并且自己决定这一步该看哪几个。我读完这节已经能猜到注意力长什么样了，
下一章验证。

**踩坑**：`nn.GRU` 默认输入是 $(T,N,E)$，但我习惯 $(N,T,E)$。
要么 `batch_first=True`，要么在进 RNN 之前 `permute(1,0,2)`，
要么在 `Embedding` 之后转置 —— 三处只要有一处忘了，形状就是「对但错」，
训练能跑、loss 也降，只是学得很慢。这个坑我踩了两次。

## 9.6 seq2seq 的训练细节

**teacher forcing（输入错开一位）**

| | 解码器输入 | 标签 |
|---|---|---|
| 正确 | `[<bos>, y_1, y_2, ..., y_{T-1}]` | `[y_1, y_2, ..., y_T]` |
| 错误 | `[y_1, y_2, ..., y_T]` | `[y_1, y_2, ..., y_T]` |

错开一位是**全部意义所在**：模型要学的是「看到 $y_{<t}$，预测 $y_t$」。
如果不错位，它学的是「看到 $y_t$，输出 $y_t$」—— 一个恒等复制函数，
训练 loss 能掉到 0.02，但推理时第一步只有 `<bos>`，于是全错。

这是本章我踩得最狠的坑，而且**loss 曲线看起来非常漂亮**，
只有把训练集和推理的准确率放在一起看才发现问题（训练 loss 0.04 / 推理准确率 0.00）。

**为什么叫 teacher forcing**：训练时喂的是真实标签（老师给的），不是模型自己的预测。
好处是训练稳定、可并行；坏处是**曝光偏差**（exposure bias）——
推理时喂的是自己的预测，一旦前面错了，后面就沿着错误分布越走越远。

**屏蔽 padding**：一个 batch 里序列长度不同，短的用 `<pad>` 补齐。
这些位置不该进 loss，也不该进准确率：

$$\mathcal{L}=\frac{\sum_{t}\mathbb{1}[y_t\ne\text{pad}]\cdot(-\log p_\theta(y_t))}{\sum_t\mathbb{1}[y_t\ne\text{pad}]}$$

不屏蔽的后果不只是 loss 偏大 —— 模型会花容量去学「什么时候该输出 pad」，
而且 pad 通常占多数，梯度会被它主导。

**BLEU**：$\mathrm{BLEU}=\exp\left(\min(0,1-\frac{\text{len}_{ref}}{\text{len}_{pred}})\right)\prod_{n=1}^{k}p_n^{1/2^n}$，
前一项是长度惩罚（防止输出过短），后一项是 $n$-gram 精确率的加权几何平均。
我这次用的是「整条序列全对」的严格准确率，因为反转任务的输出是唯一的，BLEU 没意义。

## 本章踩坑清单

1. **GRU 更新门的两个系数对调**：写成 $\mathbf{Z}\odot\tilde{\mathbf{H}}+(1-\mathbf{Z})\odot\mathbf{H}_{t-1}$，
   形状完全正常，但和 `nn.GRU` 的输出差 $1.7\times10^{-1}$（见 run-log 实验 1）。
2. **`nn.GRU` 的门顺序是 $(r,z,n)$，`nn.LSTM` 是 $(i,f,g,o)$**，搬权重时顺序错了就对不上。
   而且 `nn.GRU` 有两个 bias（`bias_ih` / `bias_hh`），我只用了一个，要把另一个置零。
3. **双向 `h_n` 的层交错排列**，取错了层会拿到「反向的第 0 层」而不自知。
4. **seq2seq 解码器输入没有错开一位**，训出了恒等复制，训练 loss 0.04、推理准确率 0.00。
5. **`nn.GRU` 的输入维度是 $(T,N,E)$**，和 `Embedding` 输出 $(N,T,E)$ 不同，忘了 `permute` 会静默学慢。
6. **准确率没屏蔽 pad**，整条序列全对的严格准确率永远是 0。

## 还没搞清楚

- GRU 比 LSTM 少一个门，参数少 25%，为什么在很多任务上效果差不多？
  我的猜测是「更新门 + 重置门」已经覆盖了 LSTM 三个门的主要功能
  （遗忘门≈$1-\mathbf{Z}$，输入门≈$\mathbf{Z}$），但输出门确实没有对应物；
- **layer norm 放在 RNN 里**（而不是 batch norm）是怎么回事？
  书上没讲，我只知道变长序列没法做 batch 统计。第 10 章的 Transformer 会用到；
- 曝光偏差有没有便宜的缓解办法？我知道 scheduled sampling，
  但那需要改训练循环，这一章没时间做了。
