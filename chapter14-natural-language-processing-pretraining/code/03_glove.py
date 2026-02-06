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
