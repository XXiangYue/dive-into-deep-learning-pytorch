# 第 14 章 自然语言处理：预训练

> 这一章的核心只有一句话：**一个词的含义，由它周围出现的词决定**（分布式假设）。
> 剩下的所有技术（skip-gram、负采样、层次 softmax、GloVe）都是在回答同一个工程问题：
> 「这个假设怎么算得起」。

## 知识点清单

- [x] 14.1 词嵌入：one-hot 的维度灾难、嵌入矩阵、分布式假设
- [x] 14.2 word2vec：skip-gram 与 CBOW、两个词向量矩阵
- [x] 14.3 负采样：噪声对比估计、$f(w)^{3/4}$ 的来历
- [x] 14.4 层次 softmax：Huffman 树、$O(\log V)$、概率归一化
- [x] 14.5 GloVe：共现矩阵 + 加权最小二乘
- [x] 14.6 子词嵌入：fastText、BPE、OOV
- [x] 14.7 词的相似性与类比：余弦、$a-b+c$、各向异性
- [x] 14.8 来自 Transformer 的双向编码器（BERT）：MLM 与 NSP

## 产出物

| 文件 | 内容 |
|---|---|
| `code/01_skipgram_negative_sampling.py` | 手写 skip-gram + 负采样（numpy SGD）、最近邻、词向量类比 |
| `code/02_hierarchical_softmax.py` | Huffman 树 + 层次 softmax 概率、归一化自检、梯度差分检查 |
| `code/03_glove.py` | 共现矩阵、高频词下采样、GloVe（Adagrad）、去均值对类比的影响 |
| `notes/ch14-notes.md` | 逐节笔记 |
| `notes/run-log.md` | 四组实验（含两次真实的崩溃/失败） |

## 为什么不用 `torchtext`

`torchtext` 的 `Field` / `BucketIterator` / `TabularDataset` 在 0.9 之后全部废弃，
网上能找到的 d2l 代码 90% 跑不起来。我的做法是：

- 词表手写（`Vocab` 类，30 行）；
- 语料自己造（模板生成，几行代码，不用下载）；
- 采样、负采样、层次 softmax 全部用 numpy 实现。

这样反而更好：`torchtext` 把这些「其实很简单」的东西包起来了，
而这一章真正要理解的就是这些。

## 语料为什么要自己造

我造了一个 **2×2 的语义格子**：性别（male/female）× 身份（royal/common）。
8 个模板生成 640 句话，词表 28 个词。

这样「国王 - 男人 + 女人 = 女王」就不是玄学了 —— 语料里有严格的平行结构，
模型只要能学到「性别」和「身份」两个正交方向，就必然能算对。
如果换了真实语料而类比失败，我就知道是语料的问题还是实现的问题。

## 环境
Python 3.12 / numpy。`code/01` 约 3 秒（19840 个训练对 × 15 epoch），
`code/02`、`code/03` 都在 1 秒内。纯 CPU，无 GPU。
