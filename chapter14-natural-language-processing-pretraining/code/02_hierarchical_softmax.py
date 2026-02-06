r"""第 14 章：层次 softmax（hierarchical softmax）。

核心想法：把「$V$ 分类」换成一棵二叉树的「$\log V$ 次二分类」。
每个词对应树上一个叶子，从根走到叶子的路径上每个节点做一次 sigmoid 判断，
概率就是路径上所有条件概率的乘积：

$$p(w\mid \mathbf{h}) = \prod_{n\in\text{path}(w)} \sigma\big(d_n\,\mathbf{h}^\top\mathbf{u}_n\big),$$

$d_n\in\{+1,-1\}$ 表示走右边还是左边。

为什么值得写一遍：
1. 它把 $O(V d)$ 的 softmax 降到 $O(\log V\cdot d)$，是 word2vec 能在大词表上跑起来的原因；
2. 它顺便给出了一个**可检验的性质**：所有词的概率之和必须等于 1
   （因为每次分叉都是互补的一对 Bernoulli），这比「看起来收敛了」强得多；
3. Huffman 树让高频词路径更短，等价于「把算力花在常见的词上」。
"""

import heapq

import numpy as np


class HuffmanNode:
    """霍夫曼树节点。叶子节点的 ``word`` 是词，内部节点是 None。"""

    __slots__ = ("freq", "left", "right", "word", "idx")

    def __init__(self, freq, word=None, left=None, right=None):
        self.freq = freq
        self.word = word
        self.left = left
        self.right = right
        self.idx = -1          # 内部节点的参数行号，建树后统一分配


def build_huffman_tree(freqs, words):
    r"""按词频建霍夫曼树，返回 (根节点, {词: [(内部节点, 方向), ...]})。

    方向约定：走**左**孩子记 $-1$，走**右**孩子记 $+1$。
    高频词的路径短 —— 这是「把算力花在常见词上」的具体实现。
    """
    heap = [(f, i, HuffmanNode(f, word=w)) for i, (f, w) in enumerate(zip(freqs, words))]
    heapq.heapify(heap)
    counter = len(heap)
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        # 左孩子放频率低的，右孩子放高的，保证树形稳定
        parent = HuffmanNode(f1 + f2, left=n1, right=n2)
        heapq.heappush(heap, (f1 + f2, counter, parent))
        counter += 1
    root = heap[0][2]

    paths = {}

    def dfs(node, acc):
        if node.word is not None:
            paths[node.word] = list(acc)
            return
        acc.append((node, -1))
        dfs(node.left, acc)
        acc.pop()
        acc.append((node, +1))
        dfs(node.right, acc)
        acc.pop()

    dfs(root, [])
    return root, paths


def assign_param_rows(paths):
    """给每个内部节点分配一个参数行号，返回 (节点->行号, 内部节点数)。"""
    row = {}
    for path in paths.values():
        for node, _ in path:
            if id(node) not in row:
                row[id(node)] = len(row)
    return row, len(row)


def hs_probs(h, paths, row, U):
    r"""算所有词的概率 $p(w\mid h)$，返回 {词: 概率}。

    这是一个**正确的**概率分布（和为 1），因为每个内部节点的两次分叉
    用的是互补的 $\sigma$ 和 $1-\sigma$。
    """
    out = {}
    for word, path in paths.items():
        p = 1.0
        for node, direction in path:
            z = direction * float(h @ U[row[id(node)]])
            p *= 1.0 / (1.0 + np.exp(-z)) if z >= 0 else np.exp(z) / (1.0 + np.exp(z))
        out[word] = p
    return out


def hs_nll(h, word, paths, row, U):
    r"""$-\log p(w\mid h)$，用 log-sigmoid 的稳定写法 ``softplus``。

    $-\log\sigma(z) = \log(1+e^{-z})$，直接对 $z$ 用 ``np.logaddexp(0, -z)``，
    不用先算 $\sigma$ 再取对数（那样在 $z$ 很负时会 log(0)）。
    """
    total = 0.0
    for node, direction in paths[word]:
        z = direction * float(h @ U[row[id(node)]])
        total += float(np.logaddexp(0.0, -z))
    return total
