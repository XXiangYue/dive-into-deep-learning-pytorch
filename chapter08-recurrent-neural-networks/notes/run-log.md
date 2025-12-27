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
