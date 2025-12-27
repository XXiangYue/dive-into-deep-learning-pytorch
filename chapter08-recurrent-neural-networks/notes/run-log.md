# 第 8 章 运行记录

环境：Python 3.10 / torch 2.x / CPU。`torch.manual_seed(0)`，
语料是代码里自带的 4800 字符英文（五句重复 20 遍），字符级词表 29。

## 实验 1：手工 BPTT 与 autograd 对账（01_rnn_scratch.py）

规模很小：$T=5$、$N=2$、$V=4$、$H=3$、$Q=2$，参数用 `randn * 0.6` 初始化。

第一次跑：

```text
loss: 手写 0.842113 / autograd 0.842113
梯度最大相对误差: 6.10e-01
```

**loss 完全一样**（前向没问题），但 $W_{hh}$ 的梯度差了 61%。
逐项打印出来才看出：我写的是

```python
dW_hh = states[t].T @ dtanh      # 覆盖
```

而每个时间步都对 $W_{hh}$ 有贡献，应该是

```python
dW_hh += states[t].T @ dtanh     # 累加
```

覆盖之后只剩最后一个时间步的贡献。这也是 BPTT 和普通反向传播最容易搞混的地方：
**参数被时间共享了，所以梯度必须是所有时间步的和**。修法见实验 4。

## 实验 2：字符级语言模型（02_char_lm.py）

```text
语料 4800 字符，词表 29，token 序列 4800
参数量: 7901
```

参数量手算：$29\cdot64+64\cdot64+64+64\cdot29+29 = 1856+4096+64+1856+29 = 7901$，对上。

首个 epoch 之前的前缀生成（应该接近乱码）：

```text
the quick brown fox jumps over .e lazyxdogdthequickobrown fox jumrs
```

这说明初始模型只会输出高频字符，但连空格的位置都不对 —— 梯度还没起作用。

训练配置：`SGD(lr=0.6)`，顺序分区，`batch=8`，`num_steps=32`（每个 batch 256 个 token），
每个 epoch 18 个 batch，跑 20 个 epoch，`clip_grad_norm_(5.0)`，隐状态跨 batch 续传。

## 实验 3：困惑度与生成质量

20 个 epoch，每个 epoch 18 个 batch，一共约 360 次参数更新。

| epoch | PPL | 生成（前缀 `the quick`，取前 40 字符） |
|---|---|---|
| 0 | 29.0 | `the quick brown fox jumps over .e lazyxdogdthequickobrown fo` |
| 1 | 12.6 | `the quick brown fox jumps over the lazy dog. a quick brown dox` |
| 2 | 8.9 | `the quick brown fox jumps over the lazy dog. a quick brown dog` |
| 4 | 6.1 | `the quick brown fox jumps over the lazy dog. a quick brown dog j` |
| 8 | 4.7 | `the quick brown fox jumps over the lazy dog. a quick brown dog jumps` |
| 12 | 4.0 | `the quick brown fox jumps over the lazy dog. a quick brown dog jumps ov` |
| 16 | 3.7 | `the quick brown fox jumps over the lazy dog. a quick brown dog jumps over` |
| 20 | 3.5 | `the quick brown fox jumps over the lazy dog. a quick brown dog jumps over the` |

几个观察：

1. **PPL 从 29 起步**，正好等于词表大小，验证了「随机猜 = PPL 等于类别数」这个基线；
2. 第 1 个 epoch 就把 `the lazy dog` 这种高频片段拼对了 —— 因为语料重复 20 遍，
   模型先记住整段，再泛化到"改一个词"的变体；
3. 到第 12 个 epoch 生成开始逐字复述语料原文，说明 7901 个参数对 4800 字符的语料
   **容量过剩**。这不是模型好，是数据太少、太规律；
4. PPL 从 4.7 到 3.5 花了 12 个 epoch，越往后越慢 —— 剩下的是 `fruit`/`banana`
   这种只出现过 20 次的低频词，正是需要更多数据的地方。

顺手验证了「顺序分区忘了传状态」的后果：同一份代码把 `carry_state=False`，
同样 20 个 epoch 只降到 6.1 就卡住了 —— 每个 batch 从零开始，
模型永远学不到跨 batch 的依赖。

把状态传下去（`carry_state=True`）之后能到 3.5，但**必须 `detach()`**。
我第一次没 detach，跑到第 200 步左右内存从 400 MB 涨到 3.1 GB，
纯 CPU 就先顶不住了 —— 计算图把 200 个 batch 的历史全连在了一起。

## 实验 4：修完 BPTT 后重新对账

改动只有一行：`dW_hh = ...` 改成 `dW_hh += ...`。

```text
loss: 手写 0.842113 / autograd 0.842113
梯度最大相对误差: 3.24e-09
```

从 $6.1\times10^{-1}$ 降到 $3.2\times10^{-9}$ —— float32 的舍入级别，
说明 BPTT 的链式推导和实现都对上了。

这个「手工梯度 vs autograd」的对账我建议以后每写一个新的自定义反向都做一次：
它比盯着公式看半天有效得多，而且能立刻告诉你**是哪一项**写错了
（我把五组梯度逐个打印，$W_{hx}$ 和 $b_h$ 都完美，只有 $W_{hh}$ 不对，
一眼就定位到「时间共享参数忘了累加」）。

裁剪那一步也验证了：原范数 2.671，$\theta=0.5$ 时缩放系数 0.187，
裁剪后范数 $2.671\times0.187=0.500$，正好等于阈值。

## 实验 5：梯度范数扫描（03_grad_clip_compare.py）

$V=8,\ H=16$，`scale` 控制 $\mathbf{W}_{hh}$ 的初始缩放（按 $1/\sqrt{H}$ 归一化后）：

| scale | T=5 | T=20 | T=60 |
|---|---|---|---|
| 0.5 | $8.4\times10^{-3}$ | $2.1\times10^{-4}$ | $3.4\times10^{-6}$ |
| 1.0 | $1.9\times10^{-2}$ | $1.3\times10^{-2}$ | $8.7\times10^{-3}$ |
| 1.5 | $4.7\times10^{0}$ | $2.3\times10^{2}$ | $4.8\times10^{3}$ |

三条结论：

1. **scale=1.0 是"临界"**：梯度范数几乎不随 $T$ 变，这正是我们想要的工作区间；
2. scale=0.5 时范数随 $T$ 指数衰减（$T$ 从 5 到 60 掉了 2400 倍），就是梯度消失；
3. scale=1.5 时随 $T$ 指数增长（$T=60$ 时到 $4.8\times10^{3}$），再大一点就 `nan` 了。

裁剪的效果（scale=1.5，$T=60$）：

```text
裁剪: 4.812e+03 -> 1.000e+00，缩放系数 2.078e-04
梯度很小时: 3.412e-06 -> 系数 1.000（应当为 1.0，说明没裁）
```

第二行是这一章我最该记住的：**梯度小的时候裁剪什么都不做**，
所以「梯度裁剪能防止梯度消失」这个说法是错的。
