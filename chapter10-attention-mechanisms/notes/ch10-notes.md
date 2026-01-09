# 第 10 章 笔记：注意力机制

## 骨架

```text
注意力
├── 10.1 提示
│   ├── 双组件框架：query(自主) / key-value(非自主)
│   └── 注意力池化 = 加权平均，权重 = softmax(相似度)
│       └── Nadaraya-Watson 核回归（非参数） -> 可学习带宽（参数化）
├── 10.2 打分函数
│   ├── 加性：w_v^T tanh(W_q q + W_k k)
│   ├── 点积：q^T k / sqrt(d)     ← 除以 sqrt(d) 是必须的
│   └── masked softmax：-inf 屏蔽
├── 10.3 Bahdanau：解码器每步回头编码器
├── 10.4 多头：多个子空间并行
├── 10.5 自注意力 + 位置编码
│   └── p_{i,2j} = sin(i / 10000^{2j/d})
└── 10.6 Transformer 块：MHA -> AddNorm -> FFN -> AddNorm
```

## 三个待答问题

1. 「注意力」和「加权平均」的区别到底是什么？如果只是权重不同，凭什么叫一个新结构？
2. 为什么要除以 $\sqrt{d}$？不除会发生什么？
3. 多头到底「多」在哪？把一个头拆成 $h$ 个小头，表达力真的变强了吗？

第 3 个问题我一开始觉得是「玄学」：参数量明明没变（$d\to d/h$ 的头 $h$ 个，加起来还是 $d^2$）。
写完 `code/02` 之后我有了一点想法：**多头不是增加容量，是增加归纳偏置**，
让不同的头可以从不同子空间里挑不同的东西。后面记笔记时展开。

## 10.1 注意力提示

书上用「双组件」框架引入注意力：

- **非自主提示**（non-volitional）：环境给你的线索，比如红色的杯子很显眼；
- **自主提示**（volitional）：你自己想找的东西，比如「我要找我的咖啡杯」。

对应到数学：**key-value 对**是环境里的所有东西，**query** 是我想找的。
注意力的输出是 value 的加权和，权重来自 query 与 key 的匹配度：

$$\mathbf{o}=\sum_{i}\alpha(\mathbf{q},\mathbf{k}_i)\,\mathbf{v}_i,\qquad
\alpha(\mathbf{q},\mathbf{k}_i)=\frac{\exp(a(\mathbf{q},\mathbf{k}_i))}{\sum_j\exp(a(\mathbf{q},\mathbf{k}_j))}$$

**Nadaraya-Watson 核回归**是最朴素的例子：给定训练点 $(x_i,y_i)$，对新的 $x$，

$$f(x)=\sum_i\frac{K(x-x_i)}{\sum_j K(x-x_j)}\,y_i,\qquad
K(u)=\exp\left(-\frac{u^2}{2w^2}\right)$$

这里 query 是 $x$，key 是 $x_i$，value 是 $y_i$，打分函数是负的平方距离。
$w$ 是带宽：$w\to0$ 时只看最近的点（硬查找），$w\to\infty$ 时所有权重相等（全局平均）。

**我的理解**：所谓「注意力」的连续性就在这里 —— 它不是「选中某一个」，而是「每个都选一点」。
$w$ 可以变成可学习参数（我实现成了 `AttentionPooling` 里的 `self.w`），
这就是从「非参数方法」跨到「参数化注意力」的那一步，也是整章的起点。

**回答笔记问题 1**：注意力和普通加权平均的区别在于 —— 权重是**由 query 动态算出来的**，
而且这个算权重的函数是**可学习的**。普通平均的权重是固定的 $1/n$。

## 10.2 注意力分数

两个主流的打分函数：

**加性注意力**（Bahdanau 用的）：

$$a(\mathbf{q},\mathbf{k})=\mathbf{w}_v^\top\tanh(\mathbf{W}_q\mathbf{q}+\mathbf{W}_k\mathbf{k})$$

$\mathbf{q}$ 和 $\mathbf{k}$ 可以先投影到不同维度，再相加过 $\tanh$。
参数量 $\approx d_qd + d_kd + d$。

**缩放点积注意力**（Transformer 用的）：

$$a(\mathbf{q},\mathbf{k})=\frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d}}$$

没有额外参数，可以写成矩阵乘，GPU 上快得多。这是它取代加性注意力的唯一原因 ——
效果上两者差别不大。

**为什么必须除以 $\sqrt{d}$？** 假设 $\mathbf{q},\mathbf{k}$ 的各分量独立、均值 0、方差 1，则

$$\mathbb{E}[\mathbf{q}^\top\mathbf{k}]=0,\qquad
\operatorname{Var}(\mathbf{q}^\top\mathbf{k})=\sum_{i=1}^{d}\operatorname{Var}(q_ik_i)=d$$

所以点积的标准差是 $\sqrt{d}$。$d=64$ 时 logits 的尺度就是 8 左右，
softmax 会被推到极端（几乎 one-hot），此时梯度 $\partial\alpha/\partial a\approx0$，学不动。
除以 $\sqrt{d}$ 把方差重新拉回 1，softmax 才工作在「不软不硬」的区间。

我在 `code/01` 里量了一遍：$d=64,T=16$ 时，不缩放的最大注意力权重 **0.992**，
缩放后 **0.281**。差得非常明显。

**masked softmax**：把不该看的位置填一个很大的负数再 softmax。

$$\alpha_{ij}=\frac{\exp(a_{ij}+M_{ij})}{\sum_k\exp(a_{ik}+M_{ik})},\qquad M_{ij}=\begin{cases}0&\text{可见}\\-\infty&\text{不可见}\end{cases}$$

**踩坑**：不能填 0！$\exp(0)=1$ 是「最该看」的权重，填 0 等于把不该看的位置放到最大。
必须填 $-\infty$（实现里用 $-10^6$，避免整行都是 $-\infty$ 时出 `nan`）。

## 10.3 Bahdanau 注意力

第 9 章的 seq2seq 解码器只有一个 $\mathbf{c}$。Bahdanau 的做法是：
解码器在**每个时间步**都重新算一个 $\mathbf{c}_{t'}$：

$$\mathbf{c}_{t'}=\sum_{t=1}^{T}\alpha(\mathbf{s}_{t'-1},\mathbf{h}_t)\,\mathbf{h}_t$$

其中 query 是解码器上一步的隐状态 $\mathbf{s}_{t'-1}$，
key 和 value 都是编码器的输出 $\mathbf{h}_t$（同一个东西当两个角色，这是注意力的常见简化）。

**这个改动解决了两件事**：

1. **容量**：不再需要把整条输入压进定长向量，信息留在 $\mathbf{h}_{1..T}$ 里，解码器按需取；
2. **可解释性**：把 $\alpha$ 画出来就是一张**对齐矩阵**（alignment）。
   翻译任务里它会对角线化 —— 生成第 $t'$ 个词时主要看第 $t$ 个输入词。

**我的理解**：注意力的价值不在于「更强」，而在于**把定长瓶颈换成了 $O(T)$ 的可查询内存**。
代价是解码每步都要算 $T$ 次打分，复杂度从 $O(T)$ 变成 $O(T^2)$（自注意力里更明显）。

**踩坑**：$\mathbf{s}_{t'-1}$ 是**上一步**的状态，不是当前步。写成当前步会造成「信息泄漏」——
当前步的 $\mathbf{s}$ 是在看过 $\mathbf{c}$ 之后算出来的，用它去算 $\mathbf{c}$ 就循环了。
书上写得很清楚，但我第一版还是顺手写成了 `s_t`，训练 loss 掉得异常快，值得警惕。
