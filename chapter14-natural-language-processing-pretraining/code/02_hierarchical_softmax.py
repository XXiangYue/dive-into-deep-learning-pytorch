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


def grad_fd(f, x, eps=1e-6):
    """中心差分梯度，用来检验解析梯度有没有写错。"""
    g = np.zeros_like(x)
    for i in range(len(x)):
        old = x[i]
        x[i] = old + eps
        fp = f(x)
        x[i] = old - eps
        fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def hs_grad(h, word, paths, row, U):
    r"""解析梯度 $\partial(-\log p)/\partial h$。

    对路径上每个节点：$-\log\sigma(dz)$ 对 $z$ 的导数是 $-\sigma(-dz)$，
    再乘 $d$ 和 $\mathbf{u}_n$ 就得到对 $\mathbf{h}$ 的贡献。
    """
    g = np.zeros_like(h)
    for node, direction in paths[word]:
        u = U[row[id(node)]]
        z = direction * float(h @ u)
        # -sigma(-dz) * d * u
        sig_neg = 1.0 / (1.0 + np.exp(z)) if z <= 0 else np.exp(-z) / (1.0 + np.exp(-z))
        g += -sig_neg * direction * u
    return g


if __name__ == "__main__":
    words = ["the", "of", "and", "king", "queen", "man", "woman", "throne", "crown", "land"]
    freqs = [5000, 3200, 1800, 420, 380, 300, 260, 90, 70, 50]

    root, paths = build_huffman_tree(freqs, words)
    row, n_inner = assign_param_rows(paths)
    print(f"词表 {len(words)} 个词，内部节点 {n_inner} 个（= V-1，二叉树的性质）")

    lens = {w: len(p) for w, p in paths.items()}
    print("\n== 每个词的路径长度 ==")
    for w in words:
        print(f"  {w:8s} freq={dict(zip(words, freqs))[w]:5d}  路径长度={lens[w]}")
    print(f"  平均路径长度 {np.mean(list(lens.values())):.2f}，"
          f"最长 {max(lens.values())}（$\\lceil\\log_2 V\\rceil$ = {int(np.ceil(np.log2(len(words))))}）")

    rng = np.random.default_rng(0)
    dim = 8
    h = rng.normal(0, 0.5, dim)
    U = rng.normal(0, 0.5, (n_inner, dim))

    probs = hs_probs(h, paths, row, U)
    total = sum(probs.values())
    print(f"\n== 概率归一化自检 ==\n  sum_w p(w|h) = {total:.15f}（必须是 1）")

    print("\n== 和全 softmax 的对比 ==")
    V_out = rng.normal(0, 0.5, (len(words), dim))
    logits = V_out @ h
    full = np.exp(logits - logits.max())
    full /= full.sum()
    print(f"  全 softmax 每个词要算 {len(words)} 次点积，层次 softmax 平均 "
          f"{np.mean(list(lens.values())):.2f} 次")
    print(f"  参数：全 softmax {len(words) * dim} 个，层次 softmax {n_inner * dim} 个")

    print("\n== 梯度检查（中心差分）==")
    word = "king"
    f = lambda v: hs_nll(v, word, paths, row, U)
    g_ana = hs_grad(h, word, paths, row, U)
    g_num = grad_fd(f, h.copy())
    print(f"  解析梯度 = {np.round(g_ana, 6)}")
    print(f"  数值梯度 = {np.round(g_num, 6)}")
    print(f"  最大绝对误差 = {np.abs(g_ana - g_num).max():.2e}")

    print("\n== 高频词路径更短 ==")
    print(f"  the (freq 5000) 路径 {lens['the']} 步，land (freq 50) 路径 {lens['land']} 步")
    print("  这就是 Huffman 树的意义：常见词少算，罕见词多算")
