r"""第 15 章：自然语言推断的三步推理（编码 / 交互 / 聚合），numpy 实现。

d2l 15.5 把 NLI 模型拆成三步：

1. **编码**：把前提 $\mathbf{a}$ 和假设 $\mathbf{b}$ 各自变成句向量
   $\mathbf{u}=f(\text{premise})$、$\mathbf{v}=f(\text{hypothesis})$；
2. **交互**：把两个句向量对齐、比较，得到「它们哪里不一样」的特征。
   ESIM 用的是 $[\mathbf{u};\mathbf{v};|\mathbf{u}-\mathbf{v}|;\mathbf{u}\odot\mathbf{v}]$；
3. **聚合**：把交互特征送进分类器，输出蕴含/矛盾/中立。

这一节我想验证的**唯一一件事**：交互层到底有没有用。
做法是固定数据、固定编码器，只换特征组合：

| 配置 | 特征 | 能表达什么 |
|---|---|---|
| A | $[\mathbf u;\mathbf v]$ | 只能做加法判断（"假设里有 hate"） |
| B | $[\mathbf u;\mathbf v;|\mathbf u-\mathbf v|]$ | 能表达「哪里不同」 |
| C | $[\mathbf u;\mathbf v;|\mathbf u-\mathbf v|;\mathbf u\odot\mathbf v]$ | 能表达「是否对应」（乘法交互） |
| D | C + 注意力池化 | 聚合方式也换掉，看重不重要 |

为什么交互必须是乘法/差：`concat` + 线性层本质是

$$\mathbf{w}^\top[\mathbf u;\mathbf v] = \mathbf{w}_1^\top\mathbf u + \mathbf{w}_2^\top\mathbf v,$$

是**加性**的，永远算不出 $\mathbf u^\top\mathbf v$ 这种乘积项。
而「前提的主语和假设的主语是不是同一个」恰好是一个乘积关系，
所以 A 在需要对齐的任务上会卡在某个上限。
"""

import numpy as np

PAD, UNK = 0, 1
DIM = 16

SUBJECTS = ["cat", "dog", "man", "woman", "bird"]
OBJECTS = ["ball", "fish", "bird", "cat", "dog", "stick"]
REL_PAIRS = [("chases", "avoids"), ("likes", "hates"),
             ("sees", "ignores"), ("feeds", "eats")]
REL_VERB = {r: r for pair in REL_PAIRS for r in pair}
ANTONYM = {a: b for a, b in REL_PAIRS}
ANTONYM.update({b: a for a, b in REL_PAIRS})

LABELS = ["entailment", "contradiction", "neutral"]


def make_nli(n_samples=1800, seed=0):
    r"""合成 NLI 三元组。标签**只由两个句子之间的关系决定**。

    构造方式（这是改了三版才定下来的）：

    1. 先均匀抽一个假设 $\mathbf{v}$ 的 (主语, 动词, 宾语)；
    2. 再按类别生成前提 $\mathbf{u}$，只改动**一个槽位**：

       | 类别 | 前提 | 关系 |
       |---|---|---|
       | 蕴含 | 与假设完全相同 | 两个槽都一样 |
       | 矛盾 | 动词换成反义词 | 动词不同、宾语相同 |
       | 中立 | 宾语换成别的 | 动词相同、宾语不同 |

    为什么这样设计：假设句的边缘分布在三类里**完全一样**
    （都是均匀抽的 `the S V the O`），前提句的边缘分布也一样。
    所以「假设里出现了哪个词」不携带任何类别信息，
    模型只能比较两个句子 —— 这正是我想测的「交互层有没有用」。

    **第一版设计失败了**：我让矛盾类用反义词、中立类换宾语，
    但假设句是跟着类别生成的，于是「假设里有反义词」就足以分类，
    词袋模型直接 100%，交互层的价值根本测不出来。
    教训：做消融实验时，先确认**基线在理论上就该失败**，
    否则实验只是在测数据集，不是在测模型。
    """
    rng = np.random.default_rng(seed)
    verbs = [p[0] for p in REL_PAIRS]
    data = []
    while len(data) < n_samples:
        subj = str(rng.choice(SUBJECTS))
        verb = str(rng.choice(verbs))
        obj = str(rng.choice(OBJECTS))
        hyp = ["the", subj, verb, "the", obj]

        kind = int(rng.integers(3))
        if kind == 0:      # entailment：两个槽都一样
            prem = ["the", subj, verb, "the", obj]
            label = 0
        elif kind == 1:    # contradiction：只有动词不同（反义词）
            prem = ["the", subj, ANTONYM[verb], "the", obj]
            label = 1
        else:              # neutral：只有宾语不同
            other = str(rng.choice([o for o in OBJECTS if o != obj]))
            prem = ["the", subj, verb, "the", other]
            label = 2
        data.append((prem, hyp, label))
    return data


def build_vocab(data):
    counts = {}
    for prem, hyp, _ in data:
        for w in prem + hyp:
            counts[w] = counts.get(w, 0) + 1
    words = [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    itos = ["<pad>", "<unk>"] + words
    return itos, {w: i for i, w in enumerate(itos)}


def pad_pairs(data, stoi):
    """把 (premise, hypothesis) 各自 pad 到批内最长，返回 ids/mask/labels。

    NLI 和情感分类不同的地方：这里有**两条**序列，长度不同，
    所以 mask 也要两份，池化时各算各的。
    """
    def one(seqs):
        T = max(len(s) for s in seqs)
        ids = np.zeros((len(seqs), T), dtype=np.int64)
        mask = np.zeros((len(seqs), T))
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = s
            mask[i, :len(s)] = 1.0
        return ids, mask

    p_ids, p_mask = one([[stoi.get(w, UNK) for w in p] for p, _, _ in data])
    h_ids, h_mask = one([[stoi.get(w, UNK) for w in h] for _, h, _ in data])
    labels = np.array([y for _, _, y in data], dtype=np.int64)
    return p_ids, p_mask, h_ids, h_mask, labels


def split_data(data, ratios=(0.7, 0.15, 0.15), seed=0):
    """分层切分（三类各按比例切）。"""
    rng = np.random.default_rng(seed)
    by_label = {0: [], 1: [], 2: []}
    for item in data:
        by_label[item[2]].append(item)
    out = {"train": [], "val": [], "test": []}
    for items in by_label.values():
        idx = rng.permutation(len(items))
        n_tr, n_va = int(len(items) * ratios[0]), int(len(items) * ratios[1])
        out["train"] += [items[i] for i in idx[:n_tr]]
        out["val"] += [items[i] for i in idx[n_tr:n_tr + n_va]]
        out["test"] += [items[i] for i in idx[n_tr + n_va:]]
    rng.shuffle(out["train"])
    return out["train"], out["val"], out["test"]


def init_params(vocab_size, dim=DIM, n_class=3, n_feat=4, mode="mean", seed=0):
    r"""``n_feat`` 是交互特征的份数：1 -> [u;v]，2 -> 加 |u-v|，4 -> 再加 u*v。

    classifier 是**线性**的：$\mathbf{o} = W\mathbf{f} + \mathbf{b}$。
    故意不加隐层 —— 这样「性能差异」只能来自特征，不会混进容量因素。

    ``mode="attention"`` 时多一个注意力打分向量 $\mathbf{w}$（长度 $d$）。
    """
    rng = np.random.default_rng(seed)
    # 交互特征的份数：1 -> [u;v] 两份，2 -> 再加 |u-v|，4 -> 再加 u*v
    n_parts = 2 + (1 if n_feat >= 2 else 0) + (1 if n_feat >= 4 else 0)
    params = {
        "E": rng.normal(0, 0.1, (vocab_size, dim)),
        "W": rng.normal(0, 0.1, (dim * n_parts, n_class)),
        "b": np.zeros(n_class),
    }
    if mode == "attention":
        params["w"] = rng.normal(0, 0.1, dim)
    return params


def pool_mean(emb, mask):
    r"""平均池化：$\mathbf{u}=\frac{\sum_t m_t\mathbf{e}_t}{\sum_t m_t}$。"""
    m = mask[:, :, None]
    u = (emb * m).sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
    return u, None


def pool_attention(emb, mask, w):
    r"""注意力池化：$\alpha_t=\mathrm{softmax}_t(\mathbf{w}^\top\mathbf{e}_t)$，
    $\mathbf{u}=\sum_t\alpha_t\mathbf{e}_t$。

    这是「聚合」那一步的另一种做法：不假设每个词一样重要，
    而是学一个查询向量 $\mathbf{w}$ 给每个词打分。
    pad 位置的打分设成 $-10^{30}$，softmax 之后权重正好是 0。
    """
    s = np.where(mask > 0, emb @ w, -1e30)
    s = s - s.max(axis=1, keepdims=True)
    a = np.exp(s) * mask
    a = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)
    u = np.einsum("bt,btd->bd", a, emb)
    return u, a


def encode(params, ids, mask, mode="mean"):
    """编码一条序列，返回 (句向量, cache)。cache 里带 ids，反向时散播梯度用。"""
    emb = params["E"][ids]
    if mode == "mean":
        u, a = pool_mean(emb, mask)
    else:
        u, a = pool_attention(emb, mask, params["w"])
    return u, (ids, mask, emb, a)


def interact(u, v, n_feat):
    r"""交互层：把两个句向量拼成交互特征。

    $$\mathbf{f} = [\mathbf{u};\mathbf{v};|\mathbf{u}-\mathbf{v}|;\mathbf{u}\odot\mathbf{v}]$$

    顺序固定，反向传播时按同样的切分还原梯度。
    """
    parts = [u, v]
    if n_feat >= 2:
        parts.append(np.abs(u - v))
    if n_feat >= 4:
        parts.append(u * v)
    return np.concatenate(parts, axis=1)


def forward(params, p_ids, p_mask, h_ids, h_mask, n_feat=4, mode="mean"):
    """返回 (logits, cache)。"""
    u, cu = encode(params, p_ids, p_mask, mode)
    v, cv = encode(params, h_ids, h_mask, mode)
    f = interact(u, v, n_feat)
    logits = f @ params["W"] + params["b"]
    return logits, (u, v, f, cu, cv)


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


def backprop_pool(du, cache, mode, w=None):
    r"""池化层的反向，返回 (ids, dE 的散播增量, dw 或 None)。

    - 平均池化：$\partial\mathbf u/\partial\mathbf e_t = m_t/L$，梯度平均分配；
    - 注意力池化：$\mathbf u=\sum_t\alpha_t\mathbf e_t$，所以

      $$\frac{\partial L}{\partial\mathbf e_t}
        =\alpha_t\frac{\partial L}{\partial\mathbf u}
        +\frac{\partial L}{\partial\alpha_t}\mathbf w,\qquad
        \frac{\partial L}{\partial\alpha_t}
        =\frac{\partial L}{\partial\mathbf u}\cdot\mathbf e_t,$$

      而 $\alpha=\mathrm{softmax}(s)$ 的梯度是
      $\frac{\partial L}{\partial s_t}
      =\alpha_t\left(\frac{\partial L}{\partial\alpha_t}
      -\sum_k\alpha_k\frac{\partial L}{\partial\alpha_k}\right)$。
      **漏掉最后这个减均值项**是 softmax 反向最常见的错误。
    """
    ids, mask, emb, a = cache
    if mode == "mean":
        length = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        demb = mask[:, :, None] * du[:, None, :] / length[:, None, :]
        return ids, demb, None

    demb = a[:, :, None] * du[:, None, :]
    da = np.einsum("bd,btd->bt", du, emb)
    correction = (a * da).sum(axis=1, keepdims=True)
    ds = a * (da - correction)
    dw = np.einsum("bt,btd->d", ds, emb)
    demb = demb + ds[:, :, None] * w
    return ids, demb, dw


def backward(params, cache, g_logits, n_feat, mode):
    r"""反向传播：分类器 -> 交互 -> 池化 -> 嵌入。

    交互层的梯度是这一节的核心：

    $$\frac{\partial L}{\partial \mathbf u}
      = \mathbf g_{[\mathbf u]} + \mathrm{sign}(\mathbf u-\mathbf v)\odot\mathbf g_{|u-v|}
        + \mathbf v\odot\mathbf g_{u\odot v},$$

    $$\frac{\partial L}{\partial \mathbf v}
      = \mathbf g_{[\mathbf v]} - \mathrm{sign}(\mathbf u-\mathbf v)\odot\mathbf g_{|u-v|}
        + \mathbf u\odot\mathbf g_{u\odot v}.$$

    注意乘积项的梯度是**交叉**的：$\partial(\mathbf u\odot\mathbf v)/\partial\mathbf u=\mathbf v$。
    这就是「加性模型算不出乘法交互」的另一面 —— 有了它，梯度才能把两个句子绑在一起。
    """
    u, v, f, cu, cv = cache
    grads = {
        "W": f.T @ g_logits,
        "b": g_logits.sum(axis=0),
    }
    g = g_logits @ params["W"].T
    d = params["E"].shape[1]

    gu = g[:, :d].copy()
    gv = g[:, d:2 * d].copy()
    off = 2 * d
    if n_feat >= 2:
        gdiff = g[:, off:off + d]
        sign = np.sign(u - v)
        gu += gdiff * sign
        gv -= gdiff * sign
        off += d
    if n_feat >= 4:
        gprod = g[:, off:off + d]
        gu += gprod * v
        gv += gprod * u

    ids_p, demb_p, dw_p = backprop_pool(gu, cu, mode, params.get("w"))
    ids_h, demb_h, dw_h = backprop_pool(gv, cv, mode, params.get("w"))

    dE = np.zeros_like(params["E"])
    np.add.at(dE, ids_p, demb_p)
    np.add.at(dE, ids_h, demb_h)
    grads["E"] = dE
    if mode == "attention":
        grads["w"] = dw_p + dw_h
    return grads


def train(ids_pack, vocab_size, n_feat=4, mode="mean",
          epochs=40, batch=32, lr=0.05, seed=0):
    """Adam + 小批量。``ids_pack`` 是 (p_ids, p_mask, h_ids, h_mask, labels)。"""
    p_ids, p_mask, h_ids, h_mask, labels = ids_pack
    params = init_params(vocab_size, n_feat=n_feat, mode=mode, seed=seed)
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
            logits, cache = forward(params, p_ids[idx], p_mask[idx],
                                    h_ids[idx], h_mask[idx], n_feat, mode)
            loss, g = softmax_xent(logits, labels[idx])
            grads = backward(params, cache, g, n_feat, mode)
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


def evaluate(params, ids_pack, n_feat=4, mode="mean"):
    """返回 (acc, 每类召回率, 预测)。"""
    p_ids, p_mask, h_ids, h_mask, labels = ids_pack
    logits, _ = forward(params, p_ids, p_mask, h_ids, h_mask, n_feat, mode)
    pred = logits.argmax(axis=1)
    acc = float((pred == labels).mean())
    recalls = [float(((pred == k) & (labels == k)).sum() / max((labels == k).sum(), 1))
               for k in range(3)]
    return acc, recalls, pred


def grad_check(n_feat=4, mode="mean", seed=0):
    """中心差分梯度检查。交互层和注意力池化都在里面，一处写错就露馅。"""
    rng = np.random.default_rng(seed)
    n_words, dim, B, T = 8, 4, 3, 4
    p_ids = rng.integers(2, n_words, size=(B, T))
    h_ids = rng.integers(2, n_words, size=(B, T))
    p_mask = np.ones((B, T))
    h_mask = np.ones((B, T))
    p_mask[0, 3] = 0.0
    h_mask[2, 3] = 0.0
    labels = np.array([0, 1, 2])
    params = init_params(n_words, dim=dim, n_feat=n_feat, mode=mode, seed=seed)

    def loss_of(p):
        logits, _ = forward(p, p_ids, p_mask, h_ids, h_mask, n_feat, mode)
        return softmax_xent(logits, labels)[0]

    logits, cache = forward(params, p_ids, p_mask, h_ids, h_mask, n_feat, mode)
    _, g = softmax_xent(logits, labels)
    grads = backward(params, cache, g, n_feat, mode)

    worst = 0.0
    for key in grads:
        flat = params[key].reshape(-1)
        for pos in range(min(4, flat.size)):
            old = flat[pos]
            eps = 1e-6
            flat[pos] = old + eps
            lp = loss_of(params)
            flat[pos] = old - eps
            lm = loss_of(params)
            flat[pos] = old
            worst = max(worst, abs((lp - lm) / (2 * eps) - grads[key].reshape(-1)[pos]))
    return worst

if __name__ == "__main__":
    data = make_nli(1800)
    train_set, val_set, test_set = split_data(data)
    itos, stoi = build_vocab(train_set)
    print(f"词表 {len(itos)}；训练 {len(train_set)} / 验证 {len(val_set)} / 测试 {len(test_set)}")

    tr = pad_pairs(train_set, stoi)
    va = pad_pairs(val_set, stoi)
    te = pad_pairs(test_set, stoi)
    print(f"前提最长 {tr[0].shape[1]}，假设最长 {tr[2].shape[1]}")

    configs = [
        ("A 只有拼接", dict(n_feat=1, mode="mean")),
        ("B 加差值", dict(n_feat=2, mode="mean")),
        ("C 加乘积", dict(n_feat=4, mode="mean")),
        ("D C+注意力池化", dict(n_feat=4, mode="attention")),
    ]

    print("\n== 梯度检查 ==")
    for tag, kw in configs:
        print(f"  {tag:14s} 最大绝对误差 = {grad_check(**kw):.2e}")

    rows = []
    for tag, kw in configs:
        print(f"\n== 训练 {tag} ==")
        params = train(tr, len(itos), epochs=40, **kw)
        acc_tr, _, _ = evaluate(params, tr, **kw)
        acc_va, _, _ = evaluate(params, va, **kw)
        acc_te, rec_te, _ = evaluate(params, te, **kw)
        rows.append((tag, acc_tr, acc_va, acc_te, rec_te))
        print(f"    train {acc_tr:.4f} | val {acc_va:.4f} | test {acc_te:.4f} "
              f"| 每类召回 {[round(r, 3) for r in rec_te]}")

    print("\n== 三步推理的消融 ==")
    print(f"{'配置':16s}{'train':>8s}{'val':>8s}{'test':>8s}"
          f"{'蕴含':>8s}{'矛盾':>8s}{'中立':>8s}")
    for tag, a_tr, a_va, a_te, rec in rows:
        print(f"{tag:16s}{a_tr:8.4f}{a_va:8.4f}{a_te:8.4f}"
              f"{rec[0]:8.3f}{rec[1]:8.3f}{rec[2]:8.3f}")
