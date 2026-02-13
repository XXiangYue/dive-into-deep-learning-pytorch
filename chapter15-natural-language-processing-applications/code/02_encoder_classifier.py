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


def to_ids(data, stoi, max_len=MAX_LEN):
    """(tokens, label) 列表 -> (ids, mask, labels)，补齐到批内最长。"""
    seqs = [[stoi.get(t, UNK) for t in tokens] for tokens, _ in data]
    T = min(max(len(s) for s in seqs), max_len)
    ids = np.zeros((len(seqs), T), dtype=np.int64)
    mask = np.zeros((len(seqs), T))
    for i, s in enumerate(seqs):
        s = s[:T]
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1.0
    labels = np.array([y for _, y in data], dtype=np.int64)
    return ids, mask, labels


def init_params(vocab_size, dim=DIM, n_class=2, bigram=False, seed=0):
    r"""参数初始化。

    bigram 版本多一个 $P\in\mathbb{R}^{d\times 2d}$，
    它把「相邻两个词的拼接」投回 $d$ 维 —— 这就是 kernel=2 的卷积核（无激活）。
    """
    rng = np.random.default_rng(seed)
    params = {
        "E": rng.normal(0, 0.1, (vocab_size, dim)),
        "W": rng.normal(0, 0.1, (dim, n_class)),
        "b": np.zeros(n_class),
    }
    if bigram:
        params["P"] = rng.normal(0, 0.1, (dim, 2 * dim))
    return params


def encode(params, ids, mask, bigram=False, pool="mean"):
    r"""编码器前向：把 (B, T) 的 id 变成 (B, d) 的句向量。

    unigram：$\mathbf{u} = \frac{\sum_t m_t \mathbf{e}_t}{\sum_t m_t}$。

    bigram：先拼相邻词 $\mathbf{z}_t=[\mathbf{e}_t;\mathbf{e}_{t+1}]$、
    投影 $\mathbf{h}_t=P\mathbf{z}_t$，然后

    - ``pool="mean"``：$\mathbf{u}=\frac{1}{L}\sum_t m_t\mathbf{h}_t$（平均，信息被稀释）
    - ``pool="max"``：$\mathbf{u}=\max_t \mathbf{h}_t$（取最显著的 n-gram，TextCNN 的做法）

    **除法和 mask 都是按有效长度算什么**：池化必须只看有效位置，
    否则长句的句向量会被 pad 稀释，模型会隐式学到「句子越长越中性」。
    """
    E = params["E"]
    emb = E[ids]                                # (B, T, d)
    if not bigram:
        m = mask[:, :, None]
        u = (emb * m).sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        return u, (ids, mask, emb, None)

    B, T, d = emb.shape
    z = np.concatenate([emb[:, :-1, :], emb[:, 1:, :]], axis=-1)   # (B, T-1, 2d)
    m2 = mask[:, :-1] * mask[:, 1:]                                 # 两词都有效才算
    h = z @ params["P"].T                                           # (B, T-1, d)

    if pool == "mean":
        u = (h * m2[:, :, None]).sum(axis=1) / np.maximum(m2.sum(axis=1, keepdims=True), 1.0)
        idx = None
    else:
        neg_inf = np.where(m2[:, :, None] > 0, h, -1e30)
        idx = neg_inf.argmax(axis=1)                                # (B,)
        u = np.take_along_axis(h, idx[:, None, :], axis=1)[:, 0, :]
    return u, (ids, mask, emb, z, m2, idx)


def forward(params, ids, mask, bigram=False, pool="mean"):
    """返回 (logits, cache)。"""
    u, cache = encode(params, ids, mask, bigram, pool)
    logits = u @ params["W"] + params["b"]
    return logits, (u, cache)


def softmax_xent(logits, labels):
    """返回 (平均损失, dL/dlogits)。"""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    n = len(labels)
    loss = float(-np.log(p[np.arange(n), labels] + 1e-12).mean())
    g = p.copy()
    g[np.arange(n), labels] -= 1.0
    g /= n
    return loss, g


def backward(params, cache_bundle, g_logits, bigram=False, pool="mean"):
    r"""反向传播，返回与 ``params`` 同结构的梯度字典。

    三个容易写错的地方：

    1. **``np.add.at`` 而不是 ``+=``**。同一个词在一个 batch 里出现很多次
       （"the" 几乎每句都有），``dE[ids] += demb`` 会静默丢掉重复下标的更新，
       表现为「loss 在降但 acc 不动」。
    2. **池化的分母必须和前向一致**（有效长度），否则梯度尺度和前向不匹配。
    3. **max 池化只把梯度回传给 argmax 那个位置**，其余位置是 0。
       用 ``put_along_axis`` 一行就能写，手写循环容易错位。
    """
    u, cache = cache_bundle
    grads = {
        "W": u.T @ g_logits,
        "b": g_logits.sum(axis=0),
    }
    du = g_logits @ params["W"].T
    d = params["E"].shape[1]

    if not bigram:
        ids, mask, emb, _ = cache
        length = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        demb = mask[:, :, None] * du[:, None, :] / length[:, None, :]
    else:
        ids, mask, emb, z, m2, idx = cache
        if pool == "mean":
            length2 = np.maximum(m2.sum(axis=1, keepdims=True), 1.0)
            dh = m2[:, :, None] * du[:, None, :] / length2[:, None, :]
        else:
            dh = np.zeros_like(z @ params["P"].T)
            np.put_along_axis(dh, idx[:, None, :], du[:, None, :], axis=1)
        # h = z @ P.T  =>  dP = sum_t dh_t z_t^T, dz = dh @ P
        grads["P"] = np.einsum("btd,btk->dk", dh, z)
        dz = dh @ params["P"]                                          # (B, T-1, 2d)
        demb = np.zeros_like(emb)
        demb[:, :-1, :] += dz[:, :, :d]
        demb[:, 1:, :] += dz[:, :, d:]

    dE = np.zeros_like(params["E"])
    np.add.at(dE, ids, demb)
    grads["E"] = dE
    return grads


def accuracy_f1(params, ids, mask, labels, bigram=False, pool="mean"):
    """返回 (acc, F1, 预测)。F1 按正类（label=1）算。"""
    logits, _ = forward(params, ids, mask, bigram, pool)
    pred = logits.argmax(axis=1)
    acc = float((pred == labels).mean())
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return acc, f1, pred


def train(ids, mask, labels, vocab_size, bigram=False, pool="mean",
          epochs=30, batch=32, lr=0.05, seed=0):
    """Adam（第 11 章的老朋友）+ 小批量训练。"""
    params = init_params(vocab_size, bigram=bigram, seed=seed)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v2 = {k: np.zeros_like(v) for k, v in params.items()}
    b1, b2, step = 0.9, 0.999, 0
    rng = np.random.default_rng(seed + 1)
    n = len(labels)
    for epoch in range(epochs):
        order = rng.permutation(n)
        total, count = 0.0, 0
        for start in range(0, n - batch + 1, batch):
            idx = order[start:start + batch]
            logits, cache = forward(params, ids[idx], mask[idx], bigram, pool)
            loss, g = softmax_xent(logits, labels[idx])
            grads = backward(params, cache, g, bigram, pool)
            step += 1
            for k in params:
                m[k] = b1 * m[k] + (1 - b1) * grads[k]
                v2[k] = b2 * v2[k] + (1 - b2) * grads[k] ** 2
                mh = m[k] / (1 - b1 ** step)
                vh = v2[k] / (1 - b2 ** step)
                params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
            total += loss * len(idx)
            count += len(idx)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"    epoch {epoch:2d}  train loss = {total / count:.4f}")
    return params


def grad_check(bigram=False, pool="mean", seed=0):
    """中心差分梯度检查：嵌入 -> 池化 -> 线性 -> softmax，整条链都要对。"""
    rng = np.random.default_rng(seed)
    n_words, dim = 6, 4
    ids = rng.integers(2, n_words, size=(3, 5))
    mask = np.ones((3, 5))
    mask[2, 4] = 0.0                     # 人为留一个 pad 位置，顺便测 mask
    labels = np.array([0, 1, 1])
    params = init_params(n_words, dim=dim, bigram=bigram, seed=seed)

    def loss_of(p):
        logits, _ = forward(p, ids, mask, bigram, pool)
        return softmax_xent(logits, labels)[0]

    logits, cache = forward(params, ids, mask, bigram, pool)
    _, g = softmax_xent(logits, labels)
    grads = backward(params, cache, g, bigram, pool)

    worst = 0.0
    for key in grads:
        flat = params[key].reshape(-1)
        for pos in range(min(5, flat.size)):
            old = flat[pos]
            eps = 1e-6
            flat[pos] = old + eps
            lp = loss_of(params)
            flat[pos] = old - eps
            lm = loss_of(params)
            flat[pos] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - grads[key].reshape(-1)[pos]))
    return worst


if __name__ == "__main__":
    data = make_corpus(1200)
    train_set, val_set, test_set = split_dataset(data)
    itos, stoi = build_vocab([t for t, _ in train_set])

    tr = to_ids(train_set, stoi)
    va = to_ids(val_set, stoi)
    te = to_ids(test_set, stoi)
    print(f"词表 {len(itos)}，训练 {len(tr[2])} / 验证 {len(va[2])} / 测试 {len(te[2])} 条")

    configs = [
        ("unigram-mean", dict(bigram=False, pool="mean")),
        ("bigram-mean", dict(bigram=True, pool="mean")),
        ("bigram-max", dict(bigram=True, pool="max")),
    ]

    print("\n== 梯度检查 ==")
    for tag, kw in configs:
        print(f"  {tag:13s} 最大绝对误差 = {grad_check(**kw):.2e}")

    results = {}
    for tag, kw in configs:
        print(f"\n== 训练 {tag} ==")
        params = train(tr[0], tr[1], tr[2], len(itos), epochs=30, **kw)
        acc_tr, _, _ = accuracy_f1(params, *tr, **kw)
        acc_va, f1_va, _ = accuracy_f1(params, *va, **kw)
        acc_te, f1_te, pred = accuracy_f1(params, *te, **kw)
        results[tag] = (acc_tr, acc_va, f1_va, acc_te, f1_te)
        print(f"    train acc {acc_tr:.4f} | val acc {acc_va:.4f} F1 {f1_va:.4f} "
              f"| test acc {acc_te:.4f} F1 {f1_te:.4f}")

    print("\n== 三种编码器的对比 ==")
    print(f"{'编码器':14s}{'train':>8s}{'val':>8s}{'val F1':>8s}{'test':>8s}{'test F1':>9s}")
    for tag, (a_tr, a_va, f_va, a_te, f_te) in results.items():
        print(f"{tag:14s}{a_tr:8.4f}{a_va:8.4f}{f_va:8.4f}{a_te:8.4f}{f_te:9.4f}")
    print("\n差距全部来自两件事：能不能看到相邻词的顺序、以及池化会不会把它稀释掉。")
