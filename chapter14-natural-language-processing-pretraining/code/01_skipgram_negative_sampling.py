r"""第 14 章：手写 skip-gram + 负采样，并做词向量类比。

为什么自己造语料：这一章要验证的是「分布式假设」——
一个词的含义由它周围出现的词决定。用一个刻意设计的小词表
（性别 x 身份 的 2x2 交叉），就能看出「国王 - 男人 + 女人 ≈ 女王」
到底是模型学出来的，还是我把答案写进语料里的。
结论是：**语料里必须有平行结构，模型才有东西可学**，
这一点比调参重要得多。

实现说明：
- 不用 torchtext（它的 `Field`/`BucketIterator` 在新版本里已经废了），
  词表、Dataset、负采样全部手写；
- 中心词向量 ``W`` 和上下文词向量 ``C`` 分开（word2vec 的标准做法），
  训练完只保留 ``W``；
- 负采样按 $f(w)^{3/4}$ 的分布抽（论文里的经验指数）。
"""

import numpy as np

# 2x2 语义格子：性别(male/female) x 身份(royal/common)
MALE_ROYAL = ["king", "prince"]
FEMALE_ROYAL = ["queen", "princess"]
MALE_COMMON = ["man", "boy"]
FEMALE_COMMON = ["woman", "girl"]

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
    "male_royal": MALE_ROYAL,
    "female_royal": FEMALE_ROYAL,
    "male_common": MALE_COMMON,
    "female_common": FEMALE_COMMON,
}


def build_corpus(n_repeat=80, seed=0):
    """按模板生成语料，返回 token 列表的列表。"""
    rng = np.random.default_rng(seed)
    corpus = []
    for _ in range(n_repeat):
        for tpl in TEMPLATES:
            for slot, words in SLOTS.items():
                if "{" + slot + "}" in tpl:
                    sentence = tpl.replace("{" + slot + "}", str(rng.choice(words)))
                    corpus.append(sentence.split())
    return corpus

class Vocab:
    """极简词表：词 -> 下标，外加词频（给负采样用）。"""

    def __init__(self, corpus, min_freq=1):
        counts = {}
        for sent in corpus:
            for w in sent:
                counts[w] = counts.get(w, 0) + 1
        # 按词频降序，保证下标稳定（不然每次跑出来的图都不一样）
        words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                 if c >= min_freq]
        self.itos = words
        self.stoi = {w: i for i, w in enumerate(words)}
        freq = np.array([counts[w] for w in words], dtype=np.float64)
        self.freq = freq / freq.sum()

    def __len__(self):
        return len(self.itos)


def make_pairs(corpus, vocab, window=2):
    """把语料展开成 (中心词, 上下文词) 对。

    窗口是 2 意味着每个中心词和左右各 2 个词配对，
    但**距离要记下来** —— GloVe 用它做加权，skip-gram 这里先不用。
    """
    pairs = []
    for sent in corpus:
        ids = [vocab.stoi[w] for w in sent]
        for i, center in enumerate(ids):
            lo, hi = max(0, i - window), min(len(ids), i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    pairs.append((center, ids[j], abs(i - j)))
    return np.array(pairs, dtype=np.int64)


def negative_distribution(vocab, power=0.75):
    r"""负采样分布 $p(w)\propto f(w)^{3/4}$。

    指数 3/4 让高频词被抽到的概率下降、低频词上升。
    没有归一化也没关系，``np.random.choice`` 的 p 参数会自动归一化，
    但显式归一化更好读。
    """
    p = vocab.freq ** power
    return p / p.sum()

def sigmoid(x):
    r"""数值稳定的 sigmoid：$\sigma(x)=1/(1+e^{-x})$，标量和数组都吃。

    直接用 ``1/(1+exp(-x))`` 在 $x=-800$ 时会 overflow 报警，
    而且 ``exp(800)`` 直接是 inf。这里按符号分两支，两支都只用 ``exp(-|x|)``，
    永远不会溢出。
    """
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(-np.abs(x))
    out = np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
    return out if out.ndim else float(out)


def train_sgns(pairs, vocab, dim=16, epochs=15, lr=0.05, n_neg=5, seed=0):
    r"""skip-gram + 负采样，手写 SGD。

    对每个 (中心 $c$, 上下文 $o$) 对，损失是

    $$-\log\sigma(\mathbf{w}_c^\top\mathbf{v}_o)
      -\sum_{k=1}^{K}\log\sigma(-\mathbf{w}_c^\top\mathbf{v}_{k}),$$

    $k$ 按 $f(w)^{3/4}$ 抽。梯度：

    $$\frac{\partial L}{\partial \mathbf{w}_c}
      = (\sigma(\mathbf{w}_c^\top\mathbf{v}_o)-1)\mathbf{v}_o
      + \sum_k \sigma(\mathbf{w}_c^\top\mathbf{v}_k)\mathbf{v}_k.$$
    """
    rng = np.random.default_rng(seed)
    V = len(vocab)
    W = (rng.random((V, dim)) - 0.5) / dim        # 中心词向量
    C = np.zeros((V, dim))                        # 上下文词向量
    neg_p = negative_distribution(vocab)

    for epoch in range(epochs):
        order = rng.permutation(len(pairs))
        total = 0.0
        for idx in order:
            center, context, _ = pairs[idx]
            negs = rng.choice(V, size=n_neg, p=neg_p)

            # 正样本：标签 1；负样本：标签 0
            v_o = C[context]
            v_n = C[negs]
            s_pos = float(W[center] @ v_o)
            s_neg = W[center] @ v_n.T             # (n_neg,)

            # log-sigmoid 的稳定写法：softplus(-x)
            total += np.logaddexp(0.0, -s_pos) + np.logaddexp(0.0, s_neg).sum()

            g_pos = sigmoid(s_pos) - 1.0          # dL/d(score), 正样本
            g_neg = sigmoid(s_neg)                # 负样本
            grad_w = g_pos * v_o + g_neg @ v_n
            # 先算 w 的梯度再更新 C，避免用更新后的 W 算 C 的梯度
            C[context] -= lr * g_pos * W[center]
            np.add.at(C, negs, -(lr * g_neg)[:, None] * W[center][None, :])
            W[center] -= lr * grad_w
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:2d}  avg loss = {total / len(pairs):.4f}")
    return W, C

def normalize(mat):
    """按行做 L2 归一化，之后点积就是余弦相似度。"""
    norm = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norm


def nearest(word, vocab, Wn, topk=4):
    """找余弦最近的词（跳过自己）。"""
    idx = vocab.stoi[word]
    sims = Wn @ Wn[idx]
    order = np.argsort(-sims)
    out = [vocab.itos[i] for i in order if i != idx][:topk]
    return out, [float(sims[vocab.stoi[w]]) for w in out]


def analogy(a, b, c, vocab, Wn, topk=1):
    r"""$a-b+c\approx?$，返回 top-k 候选。

    实现上就是向量算术 + 余弦检索；真正的 word2vec 会先把 $a,b,c$ 从候选里剔掉，
    我这里用「跳过输入词」的简化版。
    """
    target = Wn[vocab.stoi[a]] - Wn[vocab.stoi[b]] + Wn[vocab.stoi[c]]
    target /= np.linalg.norm(target) + 1e-12
    sims = Wn @ target
    skip = {vocab.stoi[a], vocab.stoi[b], vocab.stoi[c]}
    order = [i for i in np.argsort(-sims) if i not in skip][:topk]
    return [vocab.itos[i] for i in order], [float(sims[i]) for i in order]

if __name__ == "__main__":
    corpus = build_corpus(n_repeat=80)
    vocab = Vocab(corpus)
    pairs = make_pairs(corpus, vocab, window=2)
    print(f"语料 {len(corpus)} 句，词表 {len(vocab)} 个词，训练对 {len(pairs)} 个")

    print("\n== 训练 ==")
    W, C = train_sgns(pairs, vocab, dim=16, epochs=15, lr=0.05, n_neg=5)
    Wn = normalize(W)

    print("\n== 最近邻（分布式假设的自检）==")
    for w in ("king", "queen", "man", "woman"):
        words, sims = nearest(w, vocab, Wn)
        pairs_str = ", ".join(f"{x}({s:.2f})" for x, s in zip(words, sims))
        print(f"  {w:8s} -> {pairs_str}")

    print("\n== 词向量类比 ==")
    cases = [
        ("king", "man", "woman", "queen"),
        ("queen", "woman", "man", "king"),
        ("prince", "boy", "girl", "princess"),
        ("king", "queen", "man", "woman"),
    ]
    hit = 0
    for a, b, c, expect in cases:
        got, sims = analogy(a, b, c, vocab, Wn)
        ok = got[0] == expect
        hit += int(ok)
        print(f"  {a} - {b} + {c} = {got[0]} (期望 {expect}) "
              f"cos={sims[0]:.3f} {'OK' if ok else 'MISS'}")
    print(f"\n类比准确率 {hit}/{len(cases)}")
