# 第 9 章 现代循环神经网络

## 这一章要解决什么

第 8 章的 RNN 有两个硬伤：**梯度沿时间轴消失**，以及**变长输入到变长输出没法直接对齐**。
这一章的两组工具分别对付它们：

1. **门控单元**（GRU / LSTM）：在时间轴上开一条「加法捷径」，让梯度不用穿过 $T$ 次矩阵乘；
2. **编码器-解码器**（seq2seq）：把变长输入压成 context，再从 context 解出变长输出。

## 知识点清单

- 9.1 GRU：重置门 $\mathbf{R}_t$ + 更新门 $\mathbf{Z}_t$
- 9.2 LSTM：输入门 / 遗忘门 / 输出门 + 候选记忆 + **cell state 的加法通路**
- 9.3 深层 RNN：第 $l$ 层吃第 $l-1$ 层的整个输出序列
- 9.4 双向 RNN：$\mathbf{H}_t = [\overrightarrow{\mathbf{H}}_t;\overleftarrow{\mathbf{H}}_t]$，只适合「整条序列在手」的任务
- 9.5 编码器-解码器
- 9.6 seq2seq 训练：teacher forcing、屏蔽 padding、BLEU

## 产出物

| 文件 | 内容 |
|---|---|
| `code/01_gru_lstm_scratch.py` | 手写 GRU / LSTM 单元，权重搬进 `nn.GRU` / `nn.LSTM` 对数 |
| `code/02_deep_bidir.py` | 手写多层 + 双向 RNN，在「对称上下文」任务上对比 |
| `code/03_seq2seq.py` | 编码器-解码器做序列反转，teacher forcing 训练 |
| `notes/ch09-notes.md` | 逐节笔记与门控公式 |
| `notes/run-log.md` | 运行记录（含两次返工） |
| `exercises/ch09-exercises.md` | 习题与解答 |

## 计划

这一章的核心判断是：**GRU/LSTM 不是新结构，而是第 8 章那个 BPTT 连乘问题的工程解**。
所以我把重点放在「手写门控，然后把权重搬进 PyTorch 的 `nn.GRU`，看数值能不能对上」——
对不上就说明我理解的公式和实现不一致。数据依旧全部自己造（合成序列、反转任务），
不需要下载任何平行语料。

## 完成进度

- [x] 9.1 GRU 手写，与 `nn.GRU` 对齐到 $1.19\times10^{-7}$
- [x] 9.2 LSTM 手写，与 `nn.LSTM` 对齐到 $3.21\times10^{-7}$
- [x] 9.2 长序列梯度：$T=60$ 时 `nn.LSTM` 比 `nn.RNN` 的梯度范数大 2500 倍
- [x] 9.3 多层 RNN 手写（逐层跑 `nn.RNNCell`）
- [x] 9.4 双向 RNN 手写，在对称上下文任务上 0.937 vs 单向 0.779（全猜 0 的基线 0.753）
- [x] 9.5 编码器-解码器跑通，定长 context 的瓶颈体会到了
- [x] 9.6 seq2seq 序列反转：loss 0.083、推理全对率 0.984
- [x] 习题 9.1 / 9.2 / 9.4 / 9.5 / 9.6 共 8 题

## 两次返工

| 文件 | 问题 | 修法 |
|---|---|---|
| `code/01_gru_lstm_scratch.py` | 更新门 `Z` 乘在候选状态上，与 `nn.GRU` 差 $1.7\times10^{-1}$ | 改成 `Z*H + (1-Z)*N` |
| `code/03_seq2seq.py` | 解码器输入没和标签错开一位，训成恒等复制 | 用 `shift_right(Y)`，`<bos>` 打头 |

## 本章产出

| 文件 | 有效行数 | 说明 |
|---|---|---|
| `code/01_gru_lstm_scratch.py` | 109 | GRU/LSTM 单元 + 权重搬运 + 梯度对比 |
| `code/02_deep_bidir.py` | 107 | 多层/双向 RNN + 对称任务对比 |
| `code/03_seq2seq.py` | 107 | 编码器-解码器 + teacher forcing |

## 下一步

第 10 章要解决这一章最后冒出来的两个问题：
定长 context 装不下长输入（注意力），以及 context 里没有位置信息（位置编码）。
我打算先手写缩放点积注意力，再套上多头，最后拼一个最简 Transformer 块 ——
这样「注意力就是加权平均，权重由 query 和 key 的相似度决定」这句话才能变成自己的东西。
