r"""第 14 章：GloVe、高频词下采样与词向量类比评估。

GloVe 的思路和 word2vec 完全不同：它不滑窗训练，而是**先把共现次数数出来**，
再对 $\log X_{ij}$ 做加权最小二乘：

$$J = \sum_{i,j=1}^{V} f(X_{ij})\left(\mathbf{w}_i^\top\tilde{\mathbf{w}}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2,$$

权重函数 $f(x)=\min\left(1,(x/x_{\max})^{\alpha}\right)$，$\alpha=0.75$。
为什么要 $f$：共现次数 $10^5$ 的词对不该主导损失，$f$ 把它的权重压到 1；
共现次数为 0 的词对直接不参与（$f(0)=0$）。

三个和这一章其他小节呼应的地方：
1. **高频词下采样**（word2vec 的技巧）在这里也适用 —— 它砍掉的是 "the" 这种
   到处都出现的词，它们贡献的共现信息少但噪声大；
2. 优化用 **Adagrad**（第 11 章），因为不同词的梯度量级差很多；
3. 评估用**词向量类比**（14.7），这是唯一一个不靠肉眼看最近邻的客观指标。
"""

import numpy as np

TEMPLATES = [
    "he is a {male_royal} and he rules the land",
    "she is a {female_royal} and she rules the land",
    "he is a {male_common} and he works in the field",
    "she is a {female_common} and she works in the field",
    "the {male_royal} sits on the throne with his crown",
    "the {female_royal} sits on the throne with her crown",
    "the {male_common} works on the farm with his hands",
    "the {female_common} works on the farm with her hands",
]

SLOTS = {
    "male_royal": ["king", "prince"],
    "female_royal": ["queen", "princess"],
    "male_common": ["man", "boy"],
    "female_common": ["woman", "girl"],
}


def build_corpus(n_repeat=80, seed=0):
    """和 01 号文件同一套模板（刻意复用，方便比较两种方法的词向量）。"""
    rng = np.random.default_rng(seed)
    corpus = []
    for _ in range(n_repeat):
        for tpl in TEMPLATES:
            for slot, words in SLOTS.items():
                if "{" + slot + "}" in tpl:
                    corpus.append(tpl.replace("{" + slot + "}", str(rng.choice(words))).split())
    return corpus


class Vocab:
    """词表 + 词频（词频同时用于下采样和负采样）。"""

    def __init__(self, corpus):
        counts = {}
        for sent in corpus:
            for w in sent:
                counts[w] = counts.get(w, 0) + 1
        words = [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
        self.itos = words
        self.stoi = {w: i for i, w in enumerate(words)}
        f = np.array([counts[w] for w in words], dtype=np.float64)
        self.freq = f / f.sum()

    def __len__(self):
        return len(self.itos)


def subsample(corpus, vocab, t=0.02, seed=0):
    r"""高频词下采样：以概率 $p_{\text{drop}}(w)=1-\sqrt{t/f(w)}$ 丢掉一个词。

    $f(w)$ 是词频、$t$ 是阈值。词频越高越容易被丢，
    "the" 这种词的 $f\approx0.15$，$t=10^{-3}$ 时会被丢掉 92%。

    **$t$ 必须按语料规模调**。word2vec 的论文用 $t=10^{-3}$ 是因为语料有几十亿词；
    我这份语料一共几千个词，$t=10^{-3}$ 会把 83% 的词都丢掉，只能调大到 0.02。
    这也是「论文超参不能照抄」的一个具体例子。
    """
    rng = np.random.default_rng(seed)
    p_drop = np.clip(1.0 - np.sqrt(t / np.maximum(vocab.freq, 1e-12)), 0.0, 1.0)
    kept, n_before, n_after = [], 0, 0
    for sent in corpus:
        new = [w for w in sent if rng.random() > p_drop[vocab.stoi[w]]]
        n_before += len(sent)
        n_after += len(new)
        if len(new) >= 2:
            kept.append(new)
    return kept, p_drop, (n_before, n_after)


def build_cooccurrence(corpus, vocab, window=2):
    r"""共现矩阵 $X_{ij}=\sum 1/|i-j|$：距离越近权重越大。

    用 $1/d$ 而不是 +1，是因为「相邻」比「隔一个词」更能说明语义关系。
    GloVe 论文用的是同样的衰减。
    """
    V = len(vocab)
    X = np.zeros((V, V), dtype=np.float64)
    for sent in corpus:
        ids = [vocab.stoi[w] for w in sent]
        for i, c in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    X[c, ids[j]] += 1.0 / abs(i - j)
    return X
