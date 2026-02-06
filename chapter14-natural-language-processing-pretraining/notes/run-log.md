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
