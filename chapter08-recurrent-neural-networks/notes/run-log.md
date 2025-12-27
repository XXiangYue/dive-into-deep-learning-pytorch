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
