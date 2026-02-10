r"""第 15 章：编码器 + 分类器，从零训练情感分类（numpy）。

结构就是 d2l 第 15 章那张图的简化版：

    词 id -> 嵌入 -> 编码器（池化） -> 分类器（线性 + softmax）

三处刻意的简化，以及为什么可以简化：

1. **编码器用「n-gram 池化」而不是 BiRNN**。BiRNN 要手写 BPTT，
   二十行梯度里只要有一个转置写错，loss 会「看起来在降」但结果全错。
   池化版本的梯度干净，而且能把「编码器到底抽出了什么」这件事暴露得更清楚。
2. **bigram 版本是一个 kernel=2、无激活的卷积 + 平均池化**，
   也就是 TextCNN 的最小版本。它比 unigram 多看到「相邻两词」，
   正好是判断 `not good` 所需的信息。
3. **不做 padding 的 mask 传播**：池化时用 mask 把 pad 位置的贡献清零，
   这是整份代码里唯一需要小心的地方（除零、pad 参与平均）。

实验目的：在**同一份数据、同一个分类器**下，只换编码器（unigram / bigram），
看准确率差多少。差异全部来自「编码器能不能看到词序」。
"""

import numpy as np

PAD, UNK = 0, 1
MAX_LEN = 16
DIM = 16

POS_WORDS = ["great", "good", "love", "like", "wonderful", "best", "enjoy", "recommend"]
NEG_WORDS = ["bad", "boring", "hate", "awful", "worst", "waste", "terrible", "dull"]
NOUNS = ["plot", "acting", "story", "movie", "film", "ending", "script", "cast"]
FILLERS = ["the", "is", "and", "i", "it", "this", "was", "with", "but",
           "really", "very", "so", "quite", "just"]
TEMPLATES = [
    ("the {noun} is {w}", "pos"),
    ("i {w} the {noun}", "pos"),
    ("the {noun} is {w}", "neg"),
    ("i {w} the {noun}", "neg"),
    ("the {noun} is not {w}", "neg_flip"),
    ("the {noun} is not {w}", "pos_flip"),
    ("the {noun} is not very {w}", "neg_flip"),
    ("the {noun} is not very {w}", "pos_flip"),
]


def make_corpus(n_samples=1200, seed=0):
    """和 01 号文件同一套生成规则（为了单文件可跑，重复了一份）。

    注意 {noun} 是在**同一个名词池**里抽的，正负模板共用 ——
    否则名词会成为标签的代理特征，unigram 也能拿高分。
    """
    rng = np.random.default_rng(seed)
    data = []
    while len(data) < n_samples:
        tpl, kind = TEMPLATES[rng.integers(len(TEMPLATES))]
        noun = str(rng.choice(NOUNS))
        if kind == "pos":
            w, label = str(rng.choice(POS_WORDS)), 1
        elif kind == "neg":
            w, label = str(rng.choice(NEG_WORDS)), 0
        elif kind == "neg_flip":
            w, label = str(rng.choice(POS_WORDS)), 0
        else:
            w, label = str(rng.choice(NEG_WORDS)), 1
        tokens = tpl.format(noun=noun, w=w).split()
        for _ in range(int(rng.integers(0, 4))):
            tokens.insert(int(rng.integers(len(tokens) + 1)), str(rng.choice(FILLERS)))
        data.append((tokens, label))
    return data


def build_vocab(token_lists):
    counts = {}
    for tokens in token_lists:
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
    words = [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    itos = ["<pad>", "<unk>"] + words
    return itos, {w: i for i, w in enumerate(itos)}


def split_dataset(data, ratios=(0.7, 0.15, 0.15), seed=0):
    """分层切分，先切分再建词表。"""
    rng = np.random.default_rng(seed)
    by_label = {0: [], 1: []}
    for item in data:
        by_label[item[1]].append(item)
    out = {"train": [], "val": [], "test": []}
    for items in by_label.values():
        idx = rng.permutation(len(items))
        n_tr, n_va = int(len(items) * ratios[0]), int(len(items) * ratios[1])
        out["train"] += [items[i] for i in idx[:n_tr]]
        out["val"] += [items[i] for i in idx[n_tr:n_tr + n_va]]
        out["test"] += [items[i] for i in idx[n_tr + n_va:]]
    rng.shuffle(out["train"])
    return out["train"], out["val"], out["test"]
