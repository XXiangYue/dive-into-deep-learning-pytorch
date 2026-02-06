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


def train_glove(X, dim=16, epochs=300, lr=0.05, x_max=10.0, alpha=0.75, seed=0):
    r"""全批量 Adagrad 训练 GloVe。词表只有几十个，$V\times V$ 的矩阵一次就能算完。

    返回 (W + Wt, 最终加权损失)。论文建议把两个词向量相加作为最终表示 ——
    因为 $X_{ij}$ 对 $(i,j)$ 和 $(j,i)$ 都统计了，$W$ 和 $\tilde W$ 的角色近似对称。
    """
    V = X.shape[0]
    rng = np.random.default_rng(seed)
    W = (rng.random((V, dim)) - 0.5) / dim
    Wt = (rng.random((V, dim)) - 0.5) / dim
    b = np.zeros(V)
    bt = np.zeros(V)

    mask = X > 0
    logX = np.where(mask, np.log(np.maximum(X, 1e-12)), 0.0)
    weight = np.where(mask, np.minimum(1.0, (X / x_max) ** alpha), 0.0)

    # Adagrad 的状态（见第 11 章：梯度量级差别大时它最省心）
    accs = [np.zeros_like(p) for p in (W, Wt, b, bt)]
    eps = 1e-8

    def step(param, grad, acc):
        acc += grad * grad
        param -= lr * grad / (np.sqrt(acc) + eps)

    loss = float("nan")
    for epoch in range(epochs):
        diff = W @ Wt.T + b[:, None] + bt[None, :] - logX
        diff = np.where(mask, diff, 0.0)
        loss = float((weight * diff ** 2).sum())
        g = 2.0 * weight * diff
        step(W, g @ Wt, accs[0])
        step(Wt, g.T @ W, accs[1])
        step(b, g.sum(axis=1), accs[2])
        step(bt, g.sum(axis=0), accs[3])
        if epoch % 100 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:3d}  loss = {loss:.4f}")
    return W + Wt, loss


def normalize(mat):
    """行 L2 归一化，之后点积就是余弦。"""
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)


def analogy(a, b, c, vocab, Wn, topk=1):
    r"""$a-b+c\approx?$。返回 (top-k 词, 对应余弦)。"""
    target = Wn[vocab.stoi[a]] - Wn[vocab.stoi[b]] + Wn[vocab.stoi[c]]
    target /= np.linalg.norm(target) + 1e-12
    sims = Wn @ target
    skip = {vocab.stoi[a], vocab.stoi[b], vocab.stoi[c]}
    order = [i for i in np.argsort(-sims) if i not in skip][:topk]
    return [vocab.itos[i] for i in order], [float(sims[i]) for i in order]


def evaluate_analogies(vocab, Wn, cases):
    """跑一遍类比，返回 (命中数, 每个 case 的输出行)。"""
    hits, lines = 0, []
    for a, b, c, expect in cases:
        got, sims = analogy(a, b, c, vocab, Wn)
        ok = got[0] == expect
        hits += int(ok)
        lines.append(
            f"  {a} - {b} + {c} = {got[0]:9s} (期望 {expect:9s}) "
            f"cos={sims[0]:.3f} {'OK' if ok else 'MISS'}"
        )
    return hits, lines


def mean_pairwise_cosine(Wn):
    """平均成对余弦。接近 1 说明所有词向量塌到同一个方向（各向异性）。"""
    sim = Wn @ Wn.T
    n = len(Wn)
    return float((sim.sum() - n) / (n * (n - 1)))


if __name__ == "__main__":
    corpus = build_corpus()
    vocab = Vocab(corpus)
    print(f"原始语料 {len(corpus)} 句，{sum(len(s) for s in corpus)} 个 token，词表 {len(vocab)}")

    kept, p_drop, (n_before, n_after) = subsample(corpus, vocab, t=0.02)
    print("\n== 高频词下采样 ==")
    print(f"  token {n_before} -> {n_after}（保留 {n_after / n_before * 100:.1f}%）")
    for i in np.argsort(-vocab.freq)[:5]:
        print(f"  {vocab.itos[i]:8s} f={vocab.freq[i]:.4f}  丢弃概率 {p_drop[i]:.3f}")

    X = build_cooccurrence(kept, vocab, window=3)
    print("\n== 共现矩阵 ==")
    print(f"  形状 {X.shape}，非零元 {int((X > 0).sum())} 个"
          f"（{100 * (X > 0).mean():.1f}% 的位置非零，说明这份语料几乎是全连接的）")
    print(f"  X[king, throne] = {X[vocab.stoi['king'], vocab.stoi['throne']]:.3f}")
    print(f"  X[king, farm]   = {X[vocab.stoi['king'], vocab.stoi['farm']]:.3f}")

    print("\n== 训练 GloVe（dim=24, window=3, 600 epoch, Adagrad）==")
    E, loss = train_glove(X, dim=24, epochs=600, lr=0.05, x_max=10.0)
    Wn_raw = normalize(E)
    Wn_cent = normalize(E - E.mean(axis=0, keepdims=True))

    print("\n== 最近邻（原始向量）==")
    for w in ("king", "queen", "boy"):
        sims = Wn_raw @ Wn_raw[vocab.stoi[w]]
        order = [i for i in np.argsort(-sims) if i != vocab.stoi[w]][:4]
        print(f"  {w:8s} -> " + ", ".join(f"{vocab.itos[i]}({sims[i]:.2f})" for i in order))

    print(f"\n平均成对余弦 = {mean_pairwise_cosine(Wn_raw):.3f}"
          f"（越接近 1 越『塌』，这是小语料 + 过参数化的典型症状）")

    cases = [
        ("king", "man", "woman", "queen"),
        ("queen", "woman", "man", "king"),
        ("prince", "boy", "girl", "princess"),
        ("king", "queen", "man", "woman"),
    ]
    print("\n== 词向量类比：原始 vs 去均值 ==")
    hit_raw, lines_raw = evaluate_analogies(vocab, Wn_raw, cases)
    hit_cent, lines_cent = evaluate_analogies(vocab, Wn_cent, cases)
    print("原始向量：")
    for line in lines_raw:
        print(line)
    print("去均值后：")
    for line in lines_cent:
        print(line)
    print(f"\n类比准确率：原始 {hit_raw}/{len(cases)}，去均值 {hit_cent}/{len(cases)}，"
          f"最终加权损失 {loss:.4f}")
