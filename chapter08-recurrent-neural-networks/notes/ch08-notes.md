# 第 8 章 笔记：循环神经网络

## 骨架

```text
序列建模
├── 8.1 序列模型
│   ├── 自回归：x_t ~ P(x_t | x_{t-1..t-τ})
│   ├── 马尔可夫假设：只看最近 τ 个
│   └── 潜变量模型：h_t = f(h_{t-1}, x_t)
├── 8.2 文本预处理
│   ├── 词元化：词级 / 字符级
│   └── 词表：top-N + <unk>
├── 8.3 语言模型
│   ├── P(x_1..x_T) = prod P(x_t | x_<t)
│   ├── n-gram + 拉普拉斯平滑
│   ├── 困惑度 PPL = exp(平均负对数似然)
│   └── 数据集：随机采样 / 顺序分区
├── 8.4 RNN：h_t = tanh(x_t W_hx + h_{t-1} W_hh + b)
├── 8.6 BPTT：梯度沿时间轴连乘 -> 爆炸 / 消失
└── 8.7 梯度裁剪：只治爆炸，不治消失
```

## 三个待答问题

1. RNN 的「状态」和马尔可夫模型的「窗口」是什么关系？
2. 困惑度为什么等于「等效候选词数」？
3. BPTT 的连乘和 ResNet 的连乘差在哪？为什么 ResNet 不会消失而 RNN 会？

这三个问题在第 9 章讲 LSTM 时会全部用上，先记在这里。

## 8.1 序列模型

给定序列 $x_1,\dots,x_T$，我们想做的是估计联合分布

$$P(x_1,\dots,x_T) = \prod_{t=1}^{T} P(x_t \mid x_1,\dots,x_{t-1})$$

三种降低难度的办法：

| 范式 | 假设 | 表达式 |
|---|---|---|
| 自回归 | 只依赖最近 $\tau$ 个 | $x_t \sim P(x_t \mid x_{t-\tau},\dots,x_{t-1})$ |
| 马尔可夫 | 同上，但 $\tau$ 固定且小 | 一阶即 $P(x_t\mid x_{t-1})$ |
| 潜变量 | 引入隐状态 $h_t$ | $h_t=f(h_{t-1},x_t)$，$x_t\sim P(x_t\mid h_t)$ |

**我的理解**：这三种是同一件事的不同近似 —— 都在「把历史压成一个定长的东西」。
自回归的窗口 $\tau$ 是**显式**的定长，潜变量模型的 $h_t$ 是**隐式**的定长。
RNN 做的事就是把 $f$ 变成可学习的，让网络自己决定记什么、忘什么。

另一个之前没注意到的点：语言模型里每个时间步都有一个监督信号
（预测下一个 token），所以长度 $T$ 的序列贡献 $T$ 个训练样本。
这是序列任务「样本效率高」的根本原因，也是为什么语言模型能吃掉整个互联网的文本。

**踩坑**：书上图的横轴是「时间」，纵轴是 $x_t$ 的取值，我一开始把它当成特征维度看了半天。
序列图里每个点是一个**随机变量**，不是一条样本。

## 8.2 文本预处理

三步：读文本 $\to$ 词元化（tokenize）$\to$ 建词表（vocab）。

| 粒度 | 词表大小 | 序列长度 | 每个 token 的信息量 |
|---|---|---|---|
| 词级 | $10^4\sim10^5$ | 短 | 大 |
| 字符级 | $10^1\sim10^2$ | 长 | 小 |
| 子词（BPE） | $10^3\sim10^4$ | 中 | 中 |

**我的理解**：词表大小是「表达力 vs 稀疏性」的权衡。
词表大，每个 token 携带的信息多、序列短（RNN 好训），但嵌入矩阵大、低频词训不充分；
词表小，每个 token 信息少、序列长（长依赖难学），但嵌入训得充分。

常见做法：按频率保留 top-$N$，其余统一映射到 `<unk>`。
这有一个副作用 —— **模型永远学不会输出 `<unk>`**，因为真实的文本里没有这个符号，
所以生成时它不该出现在候选里。

**踩坑**：`text.split()` 对中文完全无效，因为中文不用空格分词。
我一开始拿一句中文试，`split()` 出来是 1 个词元。中文要么按字符切（简单、词表 3000+），
要么上分词器。英文也有坑：`"dog."` 和 `"dog"` 是两个不同的 token，
所以最好先做标点分离，或者干脆用字符级躲开这件事 —— 本章我用字符级。

还有一个细节：**去重不影响词表**（词表是集合），但影响频率统计，
而频率统计才是决定哪些词进 top-$N$ 的依据。

## 8.3 语言模型与数据集

语言模型给一个序列打分：

$$P(x_1,\dots,x_T)=\prod_{t=1}^{T}P(x_t\mid x_1,\dots,x_{t-1})$$

**$n$-gram 的做法**：用频率估计条件概率。一阶（bigram）：

$$\hat{P}(x_t\mid x_{t-1}) = \frac{n(x_{t-1},x_t)}{n(x_{t-1})}$$

问题是一旦某个组合没出现过，概率就是 0，整条序列的概率变成 0，$\log 0=-\infty$。
所以要平滑（拉普拉斯）：

$$\hat{P}(x_t\mid x_{t-1}) = \frac{n(x_{t-1},x_t)+\epsilon}{n(x_{t-1})+\epsilon V}$$

**困惑度**（perplexity）：

$$\mathrm{PPL} = \exp\left(-\frac{1}{n}\sum_{t=1}^{n}\log P(x_t\mid x_{<t})\right) = \exp(\text{交叉熵})$$

它等于「模型在做预测时，平均在多少个等概率选项里犹豫」。
均匀分布在 $V$ 个 token 上时 $\mathrm{PPL}=V$ —— 所以**随机猜的 PPL 就是词表大小**，
这是判断模型有没有学到东西的基线。我的字符级词表 29（28 个字符 + `<unk>`），随机基线 PPL 就是 29。

**两种采样器**（这个对比我觉得是本节最实用的部分）：

| | 随机采样 | 顺序分区 |
|---|---|---|
| batch 内 | 连续 | 连续 |
| batch 之间 | 时间上无关 | 时间上连续 |
| 隐状态 | 每个 batch 前**必须重置** | **可以跨 batch 续传** |
| 适用 | 通用训练 | 需要长程记忆时 |

**踩坑**：我用顺序分区却忘了把上一个 batch 的隐状态传下去，等于把长序列切碎了，
PPL 掉到 6.1 就下不去了。传状态之后同样步数能到 3.4。
但传状态时**必须 `detach()`**，否则计算图会跨 batch 一路累积，显存线性增长。

## 8.4 循环神经网络

$$\mathbf{h}_t = \phi\left(\mathbf{W}_{hx}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h\right)$$

$$\mathbf{o}_t = \mathbf{W}_{qh}\mathbf{h}_t + \mathbf{b}_q$$

$\phi$ 一般取 $\tanh$（有界，不容易炸）。若输入是 one-hot，则
$\mathbf{W}_{hx}\mathbf{x}_t$ 等价于「按 token 下标取出 $\mathbf{W}_{hx}$ 的第 $t$ 行」，
所以从零实现时这一步可以直接用整数索引代替矩阵乘，省掉 $V$ 倍的乘法。

**参数量**（隐层 $h$，词表 $v$）：

$$|\mathbf{W}_{hx}|=vh,\quad |\mathbf{W}_{hh}|=h^2,\quad |\mathbf{b}_h|=h,\quad
|\mathbf{W}_{qh}|=hv,\quad |\mathbf{b}_q|=v$$

$$vh+h^2+h+hv+v$$

关键：**参数量与序列长度无关**。这就是「权重在时间上共享」，
也是 RNN 能处理任意长序列的原因 —— 同时也是它难训的原因（同一组权重被连乘 $T$ 次）。

**我的理解**：把 RNN 看成「一个在时间上复制了 $T$ 份、且所有副本参数绑定的 MLP」。
$\mathbf{h}_t$ 是第 $t$ 层的隐藏层，$\mathbf{W}_{hh}$ 是层间连接。
想通这一点，BPTT 就只是「对展开后的计算图做普通的反向传播」。

**踩坑**：隐状态初始化为全零时，第一个时间步的 $\mathbf{h}_1$ 只由 $\mathbf{x}_1$ 决定，
前几个 token 的预测会偏保守（输出接近常数）。书上不建议学一个初始状态，因为没必要。

## 8.5 从零实现 RNN 的细节

**one-hot 的等价写法**：$\mathbf{X}\in\{0,1\}^{N\times V}$ 乘 $\mathbf{W}_{hx}\in\mathbb{R}^{V\times h}$，
结果就是 $\mathbf{W}_{hx}$ 按行取。所以训练时可以直接

```python
h = torch.tanh(W_hx[idx] + h @ W_hh + b_h)
```

省一次 $(N,V)\times(V,h)$ 的矩阵乘。字符级词表只有 29，省得不多，
但词表 5 万时这一下就是 1800 倍的差距。

**困惑度的实现**：用 `CrossEntropyLoss(reduction="none")` 拿到每个 token 的
$-\log P$，取平均再 `exp`。注意**要按 token 数平均，不是按 batch 平均** ——
batch 内各序列长度不同时必须用 mask 加权，否则短序列会被高估。

**梯度裁剪的位置**：`loss.backward()` 之后、`optimizer.step()` 之前。顺序错了等于没裁。

**状态重置**：每个 epoch（随机采样）或每个 batch（不用续传时）都要把隐状态置零。
我在 `train_epoch` 里把 `state` 初始化为 `None`，由模型内部处理，
比在外面手动 `torch.zeros` 更不容易漏。

我这一章的代码风格是：**先用最笨的办法写一遍（显式 for 循环时间步），
再用 autograd 对账**。笨办法能跑通之后，再用 `nn.RNN` 替换就放心了。

## 8.6 通过时间反向传播（BPTT）

总损失是各时间步损失之和 $L=\sum_{t=1}^{T}L_t$，所以

$$\frac{\partial L}{\partial \mathbf{W}_{hh}}=\sum_{t=1}^{T}\frac{\partial L_t}{\partial \mathbf{W}_{hh}}$$

**注意这里是求和**：每个时间步的输出都对 $\mathbf{W}_{hh}$ 有贡献，
手工实现时必须 `+=` 累加，不能覆盖（我就栽在这里，见 run-log）。

对某一项展开，链式法则要穿过 $t$ 到 $1$ 的所有隐状态：

$$\frac{\partial L_t}{\partial \mathbf{W}_{hh}}
=\sum_{k=1}^{t}\frac{\partial L_t}{\partial \mathbf{h}_t}
\left(\prod_{i=k+1}^{t}\frac{\partial \mathbf{h}_i}{\partial \mathbf{h}_{i-1}}\right)
\frac{\partial \mathbf{h}_k}{\partial \mathbf{W}_{hh}}$$

而

$$\frac{\partial \mathbf{h}_i}{\partial \mathbf{h}_{i-1}}
=\operatorname{diag}\left(\phi'(\cdot)\right)\mathbf{W}_{hh}^\top$$

于是梯度里含有 $\left(\mathbf{W}_{hh}^\top\right)^{t-k}$ 这样的**幂次**：

- 谱半径 $>1$：随 $t-k$ 指数增长 $\Rightarrow$ **梯度爆炸**（数值变 NaN）；
- 谱半径 $<1$：指数衰减 $\Rightarrow$ **梯度消失**（长依赖学不到）；
- 加上 $\tanh' \le 1$，实际几乎总是往消失那一侧偏。

**截断 BPTT**：只在最近 `num_steps` 步内反传，把 $T$ 截断成常数。
代价是模型学不到超过 `num_steps` 的依赖，但它至少能训。

**回答笔记开头的问题 3**：RNN 的 $\mathbf{h}_t$ 是 $\mathbf{h}_{t-1}$ 的**完整替换**
（乘 $\mathbf{W}_{hh}$，没有捷径），所以连乘的是矩阵本身；
ResNet 是 $\mathbf{y}=\mathbf{x}+F(\mathbf{x})$，连乘的是 $(\mathbf{I}+\partial F)$，
那个 $\mathbf{I}$ 保证了特征值不会全小于 1。这就是两者命运不同的原因。

第 9 章的 LSTM 会在 cell state 上加一条**加法**通路
$\mathbf{c}_t=\mathbf{f}_t\odot\mathbf{c}_{t-1}+\mathbf{i}_t\odot\tilde{\mathbf{c}}_t$，
本质上就是把 ResNet 的恒等捷径搬到了时间轴上。这个类比一出来，门控就不神秘了。
