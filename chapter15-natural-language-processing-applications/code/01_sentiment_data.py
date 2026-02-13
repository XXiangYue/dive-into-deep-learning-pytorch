r"""第 15 章：情感分类数据集 —— 切分、词表、padding、批处理。

原书用的是 IMDb（25000 条影评），这里用模板生成的合成语料，原因有三：

1. 下载 + 分词 + 建词表的代码有 80 行，而**数据管子**本身只有 40 行，
   我想把注意力放在管子上；
2. 合成语料可以**控制难度**：我特意让「带否定的句子」占一半，
   其中一半的否定词和情感词之间还隔了一个 very（bigram 看不见），
   这样后面「unigram vs bigram」的对比才有意义 ——
   真实数据里这个效应会被 25000 条样本稀释，看不出来；
3. 不需要 torchtext。它的 `Field` / `BucketIterator` 已经废弃，
   d2l 那套代码在新版本上跑不起来，自己写反而短。

**设计语料时踩过一个坑（值得记下来）**：第一版里
"the plot is not {正面词}" 用的是固定的名词 plot，
于是 unigram 模型直接靠 "plot" 这个词就能 94% 准确率 ——
它学到的是「plot 出现在负面句子里」这个模板偏见，而不是情感。
修法是**让每个名词在所有模板里都均匀出现**，把名词的信息量打掉。
这也说明：合成数据的「简单」往往是假象，混杂因子比真实数据更难发现。

数据管子真正要小心的四件事（都在本节实现里）：

- **切分**：先切分再建词表，否则测试集的词会漏进词表（标签泄漏的一种）；
- **词表**：`<pad>` 和 `<unk>` 必须占固定下标，且 `<pad>` 不参与 loss；
- **padding**：变长序列要 pad 到批内最大长度，pad 的位置要有 mask；
- **批处理**：按长度排序能减少 pad 比例，但会破坏 shuffle —— 经典取舍。
"""

import numpy as np

PAD, UNK = 0, 1
MAX_LEN = 16

POS_WORDS = ["great", "good", "love", "like", "wonderful", "best", "enjoy", "recommend"]
NEG_WORDS = ["bad", "boring", "hate", "awful", "worst", "waste", "terrible", "dull"]
NOUNS = ["plot", "acting", "story", "movie", "film", "ending", "script", "cast"]
FILLERS = ["the", "is", "and", "i", "it", "this", "was", "with", "but",
           "really", "very", "so", "quite", "just"]

# 8 个模板，正负各 4 个。关键是 {noun} 在正负模板里**均匀抽样**，
# 所以名词本身不携带标签信息 —— 第一版没做这件事，unigram 直接 94%。
TEMPLATES = [
    ("the {noun} is {w}", "pos"),
    ("i {w} the {noun}", "pos"),
    ("the {noun} is {w}", "neg"),
    ("i {w} the {noun}", "neg"),
    ("the {noun} is not {w}", "neg_flip"),          # 正面词 + not -> 负面
    ("the {noun} is not {w}", "pos_flip"),          # 负面词 + not -> 正面
    ("the {noun} is not very {w}", "neg_flip"),     # not 和情感词隔了一个词
    ("the {noun} is not very {w}", "pos_flip"),
]


def make_corpus(n_samples=1200, seed=0):
    """生成 (tokens, label) 列表，label=1 正面、0 负面。"""
    rng = np.random.default_rng(seed)
    data = []
    while len(data) < n_samples:
        tpl, kind = TEMPLATES[rng.integers(len(TEMPLATES))]
        noun = str(rng.choice(NOUNS))          # 每个模板都用同一个名词池
        if kind == "pos":
            w, label = str(rng.choice(POS_WORDS)), 1
        elif kind == "neg":
            w, label = str(rng.choice(NEG_WORDS)), 0
        elif kind == "neg_flip":
            w, label = str(rng.choice(POS_WORDS)), 0
        else:
            w, label = str(rng.choice(NEG_WORDS)), 1
        tokens = tpl.format(noun=noun, w=w).split()
        # 随机插入 0~3 个中性词，制造长度差异
        for _ in range(int(rng.integers(0, 4))):
            tokens.insert(int(rng.integers(len(tokens) + 1)), str(rng.choice(FILLERS)))
        data.append((tokens, label))
    return data

class Vocab:
    r"""词表：``<pad>=0``、``<unk>=1``，其余按词频降序。

    为什么 ``<pad>`` 必须是 0：后面 ``nn.Embedding(padding_idx=0)`` 会把 0 号向量
    固定为零向量，mask 也是按 ``ids != 0`` 算的。换个值也能跑，但所有框架的
    默认约定都是 0，不要自找麻烦。

    为什么 ``<unk>`` 必须有：测试集里必然出现训练集没见过的词，
    直接丢弃会让「句子长度」变成另一个变量，混进实验结论里。
    """

    def __init__(self, token_lists, min_freq=1):
        counts = {}
        for tokens in token_lists:
            for t in tokens:
                counts[t] = counts.get(t, 0) + 1
        words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                 if c >= min_freq]
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens):
        """词 -> 下标，未见过的词给 ``<unk>``。"""
        return [self.stoi.get(t, UNK) for t in tokens]


def split_dataset(data, ratios=(0.7, 0.15, 0.15), seed=0):
    r"""按比例切分，并做**分层抽样**（保持正负比例一致）。

    顺序很重要：**先切分，再用训练集建词表**。
    我第一版先建词表再切分，测试集里 100% 的词都在词表里，
    报出来的 OOV 率是 0，看着很漂亮，其实是泄漏。
    """
    rng = np.random.default_rng(seed)
    by_label = {0: [], 1: []}
    for item in data:
        by_label[item[1]].append(item)
    train, val, test = [], [], []
    for label, items in by_label.items():
        idx = rng.permutation(len(items))
        n = len(items)
        n_tr = int(n * ratios[0])
        n_va = int(n * ratios[1])
        train += [items[i] for i in idx[:n_tr]]
        val += [items[i] for i in idx[n_tr:n_tr + n_va]]
        test += [items[i] for i in idx[n_tr + n_va:]]
    rng.shuffle(train)
    return train, val, test

def pad_batch(encoded, max_len=MAX_LEN):
    """把一个 batch 的变长下标列表 pad 成 (B, T) 的矩阵，返回 (ids, mask)。

    截断用**前** max_len 个词。对情感分类来说结尾往往有总结性的词，
    截尾可能丢信息，所以真实项目里常用「头 + 尾」各取一半。
    """
    B = len(encoded)
    T = min(max(len(e) for e in encoded), max_len)
    ids = np.zeros((B, T), dtype=np.int64)          # 0 = <pad>
    mask = np.zeros((B, T), dtype=np.float64)
    for i, seq in enumerate(encoded):
        seq = seq[:T]
        ids[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1.0
    return ids, mask


def make_batches(data, vocab, batch_size=32, shuffle=True, seed=0):
    """按批产出 (ids, mask, labels)。最后一批可能不满，直接丢掉更省事。"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data)) if shuffle else np.arange(len(data))
    for start in range(0, len(order) - batch_size + 1, batch_size):
        batch = [data[i] for i in order[start:start + batch_size]]
        ids, mask = pad_batch([vocab.encode(tokens) for tokens, _ in batch])
        labels = np.array([y for _, y in batch], dtype=np.int64)
        yield ids, mask, labels

if __name__ == "__main__":
    data = make_corpus(1200)
    train, val, test = split_dataset(data)
    vocab = Vocab([tokens for tokens, _ in train], min_freq=1)

    print("== 切分（分层抽样）==")
    for name, part in (("train", train), ("val", val), ("test", test)):
        pos = sum(y for _, y in part)
        print(f"  {name:5s} {len(part):4d} 条，正面 {pos:4d} / 负面 {len(part) - pos:4d}"
              f"（正面比例 {pos / len(part):.3f}）")

    print("\n== 词表 ==")
    print(f"  大小 {len(vocab)}（含 <pad>/<unk>），前 10 个：{vocab.itos[:10]}")

    # OOV 率：用训练集建的词表去编码 val/test
    for name, part in (("val", val), ("test", test)):
        total = sum(len(t) for t, _ in part)
        oov = sum(1 for t, _ in part for w in t if w not in vocab.stoi)
        print(f"  {name:5s} OOV 率 = {oov}/{total} = {oov / total * 100:.2f}%")

    lengths = [len(t) for t, _ in train]
    print(f"\n== 长度分布（训练集）==")
    print(f"  min={min(lengths)} max={max(lengths)} mean={np.mean(lengths):.2f} "
          f"p95={int(np.percentile(lengths, 95))}")

    print("\n== 一个 batch ==")
    for ids, mask, labels in make_batches(test, vocab, batch_size=4, shuffle=False):
        print(f"  ids.shape={ids.shape} mask.sum(1)={mask.sum(1).astype(int)}")
        print(f"  第一句 ids = {ids[0].tolist()}")
        print(f"  还原成词  = {[vocab.itos[i] for i in ids[0]]}")
        print(f"  labels = {labels.tolist()}")
        break

    print("\n== pad 带来的浪费 ==")
    total_slots = sum(ids.shape[0] * ids.shape[1] for ids, _, _ in
                      make_batches(train, vocab, batch_size=32, shuffle=False))
    real = sum(len(vocab.encode(t)) for t, _ in train)
    print(f"  pad 后总格数 {total_slots}，真实 token {real}，"
          f"有效占比 {real / total_slots * 100:.1f}%")
    print("  按长度排序能把有效占比提上去，但会破坏 shuffle 的随机性")
