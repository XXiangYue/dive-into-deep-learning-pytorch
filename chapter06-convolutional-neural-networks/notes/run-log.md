# 第 6 章 运行记录

环境：Python 3.10 / torch 2.x / 纯 CPU。随机性只由 `torch.manual_seed(0)` 控制。
每次实验都是 `python code/xx.py` 直接跑，不下载数据集、不需要 GPU。

## 实验 1：手写 corr2d 与 nn.Conv2d 对齐

命令：`python code/01_corr_from_scratch.py`

- `X = torch.rand(4, 5)`，`K = torch.rand(3, 3)`，输出 `(3, 3)`，和公式 $(4-3+1)\times(5-3+1)$ 一致
- 把同一个 `K` 塞进 `nn.Conv2d(1, 1, 3, bias=False)` 之后：
  **最大绝对误差 1.19e-07** —— float32 求和顺序不同带来的舍入，说明索引没错
- 边缘检测：$6\times8$ 全 1 图挖掉 `[:, 2:6]`，核 `[[1, -1]]` 输出 $6\times7$，
  第 1 列 +1、第 3 列 -1，其余全 0，和手推的结果一致
- im2col 版与循环版：**最大误差 2.38e-07**

耗时（20 次平均，输入 $2\times6\times6$、核 $2\times3\times3$）：

| 实现 | 单次耗时 |
|---|---|
| 双重 for 循环 | 512 us |
| im2col + 矩阵乘 | 78 us |

快 6.5 倍。`cols` 每次都要重新分配内存，如果改成预分配缓冲区应该还能再快，
但这已经足够说明「把循环换成矩阵乘」的价值了。
