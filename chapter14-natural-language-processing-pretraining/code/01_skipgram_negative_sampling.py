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
