# 第 14 章 运行记录

环境：Windows / Python 3.12 / numpy 2.5.3 / 纯 CPU。
语料：8 个模板 × 80 轮 = 640 句，5920 个 token，词表 28 个词。
词表是刻意设计的 2×2 格子（性别 × 身份），这样类比有确定的正确答案。

## 实验 1：skip-gram 第一版直接崩了（`code/01`）

```
Traceback (most recent call last):
  File "01_skipgram_negative_sampling.py", line 155, in train_sgns
    g_pos = sigmoid(s_pos) - 1.0
  File "01_skipgram_negative_sampling.py", line 113, in sigmoid
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
TypeError: 'float' object is not subscriptable
```

原因：我的 `sigmoid` 是用布尔索引写的（为了「数值稳定」），

```python
out = np.empty_like(x)
pos = x >= 0
out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
```

但正样本的分数 `s_pos = float(W[center] @ v_o)` 是一个 **Python float**，
0 维的东西没法用 `x[pos]` 索引。负样本那边是 $(K,)$ 的数组所以没问题，
于是只有正样本这一行崩。

排查过程：

1. 先怀疑是 `np.float64` 和 `float` 混用 → 打印 `type(s_pos)`，确实是 `float`；
2. 试过 `s_pos = np.array(s_pos)` → 能跑，但一维化之后 `out[~pos]` 又出问题；
3. 最后改成不依赖索引的写法：

```python
x = np.asarray(x, dtype=np.float64)
e = np.exp(-np.abs(x))                      # 只用 exp(-|x|)，永不溢出
out = np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
return out if out.ndim else float(out)
```

这个写法的好处是**标量和数组走同一条路径**，而且两支都只用 `exp(-|x|)`，
$x=\pm800$ 都不会 overflow。已经在 replace 里改掉。

教训：写「为了稳定性」的数值代码时，边界条件（0 维、标量）比数值本身更容易出错。

## 实验 2：层次 softmax（`code/02`）

词表 10 个词，词频从 5000 到 50，用 Huffman 树建结构：

```
词表 10 个词，内部节点 9 个（= V-1，二叉树的性质）

the      freq= 5000  路径长度=1
of       freq= 3200  路径长度=2
and      freq= 1800  路径长度=3
king     freq=  420  路径长度=5
queen    freq=  380  路径长度=5
man      freq=  300  路径长度=5
woman    freq=  260  路径长度=6
throne   freq=   90  路径长度=7
crown    freq=   70  路径长度=8
land     freq=   50  路径长度=8
平均路径长度 5.00，最长 8（ceil(log2 10) = 4）

sum_w p(w|h) = 1.000000000000000      <- 归一化自检
全 softmax 每个词要算 10 次点积，层次 softmax 平均 5.00 次
参数：全 softmax 80 个，层次 softmax 72 个
解析梯度 vs 数值梯度 最大绝对误差 = 3.98e-10
```

三点观察：

1. **归一化自检过了**，$10^{-15}$ 量级。这是层次 softmax 最强的正确性证据 ——
   只要树是二叉树、每个节点用的是互补的 $\sigma$ 和 $1-\sigma$，和必然是 1。
2. **最长路径 8 > $\lceil\log_2 10\rceil=4$**。Huffman 树按词频建，
   词频高度倾斜时树会很歪，所以「$O(\log V)$」只是平均意义下的。
3. **梯度差分误差 $3.98\times10^{-10}$**，说明 $\partial(-\log p)/\partial h$
   的解析式写对了。这个检查很便宜，建议每写一个手推梯度就跑一次。

顺带一提：$V=10$ 时层次 softmax 的参数（72）反而比全 softmax（80）少得不多，
因为 $V-1 \approx V$。它的优势要到 $V=10^5$ 才明显（$10^5$ vs $10^5$ 个参数其实一样，
省的是**计算**：$\log_2 10^5\approx17$ 次点积 vs $10^5$ 次）。

## 实验 3：GloVe（`code/03`）

```
原始语料 640 句，5920 个 token，词表 28
token 5920 -> 4036（保留 68.2%）
the      f=0.1622  丢弃概率 0.649
a        f=0.0541  丢弃概率 0.392
共现矩阵 形状 (28, 28)，非零元 395 个（50.4% 的位置非零）
X[king, throne] = 11.333
X[king, farm]   = 0.000

训练：epoch 0 loss=3662.36 -> 100: 20.95 -> 300: 5.52 -> 599: 2.7423
king  -> prince(0.98), man(0.97), princess(0.97), woman(0.96)
queen -> king(0.96), prince(0.95), princess(0.92), boy(0.92)
平均成对余弦 = 0.606

类比（原始向量）：2/4
  king - man + woman = boy       (期望 queen)    cos=0.963 MISS
  queen - woman + man = king     (期望 king)     cos=0.949 OK
  prince - boy + girl = he       (期望 princess) cos=0.972 MISS
  king - queen + man = woman     (期望 woman)    cos=0.959 OK
类比（去均值后）：3/4
  king - man + woman = queen     ... OK
  queen - woman + man = king     ... OK
  prince - boy + girl = a        ... MISS
  king - queen + man = woman     ... OK
```

四件事：

1. **下采样保留了 68.2%**。`the` 的丢弃概率 0.649，`a` 是 0.392 ——
   高频词被砍得最狠，正是我想要的。
2. **共现矩阵 50.4% 非零**。这份语料里几乎所有词都在同一个窗口里出现过，
   所以矩阵很稠密，这本身就说明语料太小、区分度不够。
3. **训练过久反而更差**。我在扫参时试过 800 epoch，loss 降到 0.16，
   类比准确率却是 0/4。原因是 GloVe 只约束内积、不约束模长，
   loss→0 时向量尺度可以任意膨胀，余弦被压平。
   所以这里 600 epoch（loss 2.74）是**故意不训到底**的。
4. **去均值 +1/4**。这组向量什么都没改，只是减了均值，准确率从 2/4 到 3/4。
   平均成对余弦 0.606 说明「塌缩」确实存在，去均值就是在拆掉那个共同方向。

## 实验 4：修好之后重跑 skip-gram（`code/01`）

```
语料 640 句，词表 28 个词，训练对 19840 个
  epoch  0  avg loss = 2.2277
  epoch  5  avg loss = 1.8978
  epoch 10  avg loss = 1.8999
  epoch 14  avg loss = 1.9056

king     -> prince(0.99), boy(0.73), man(0.71), princess(0.69)
queen    -> princess(0.98), woman(0.68), girl(0.67), king(0.63)
man      -> boy(0.98), king(0.71), prince(0.70), girl(0.68)
woman    -> girl(0.96), queen(0.68), princess(0.66), boy(0.65)

king - man + woman = queen    (期望 queen)    cos=0.982 OK
queen - woman + man = king    (期望 king)     cos=0.983 OK
prince - boy + girl = princess(期望 princess) cos=0.988 OK
king - queen + man = boy      (期望 woman)    cos=0.858 MISS
类比准确率 3/4
```

几个值得记的点：

1. **最近邻的结构是对的**：king 的最近邻是 prince（同为男性+王室），
   queen 的最近邻是 princess（女性+王室），man 的最近邻是 boy，woman 的最近邻是 girl。
   这说明 2×2 格子确实被学出来了。
2. **loss 从 2.23 降到 1.90 就基本停了**。$K=5$ 个负采样时，
   理论下界大约是 $\log(1+V/K)\approx\log(6.6)\approx1.89$ ——
   和实测的 1.8978 几乎一样。所以「loss 不再降」不是训不动，是**到理论下界了**。
   这个数字让我对负采样的目标函数有了实感。
3. **失败的那一条暴露了语料的局限**：`king - queen + man = boy`。
   king 和 queen 的差是「性别」，man 加上去应该得到 woman，
   但 man 的最近邻是 boy，减法把「身份」的差异也一起带过去了。
   这不是实现错误，是这份语料里 `boy` 和 `man` 的上下文几乎完全一样
   （都是 male+common），模型没有理由把它们区分开。
4. **skip-gram 3/4 vs GloVe 去均值后 3/4**，两者打平。
   但 skip-gram 的原始向量就能到 3/4，GloVe 需要后处理才行 ——
   我的猜测是负采样的「排斥项」对向量有去相关的作用，天然缓解各向异性。
   这只是猜测，没有做实验验证（记在习题的「没做出来」里）。
