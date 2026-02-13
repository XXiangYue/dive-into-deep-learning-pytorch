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
