r"""第 12 章：多 GPU 数据并行（CPU 版）。

本机 0 张 GPU，但数据并行的**数学**和**工程瓶颈**在 CPU 上一样能跑：
把 4 个分片的梯度平均，必须和整批梯度完全相等（float64 下差 $\le 10^{-15}$），
然后量一下「串行 4 片」和「4 线程并行」的墙钟时间，看看加速比离 4 差多远。

真实 GPU 上的对应关系：

| 这里（CPU / numpy） | GPU / PyTorch |
|---|---|
| 4 个 worker 各算一片梯度 | 4 张卡各算一个 micro-batch 的梯度 |
| `np.mean` 合并梯度 | `ncclAllReduce` 求和再除以卡数 |
| 线程池 `ThreadPoolExecutor` | `torch.distributed` + `DistributedDataParallel` |
| 内存带宽是瓶颈 | NVLink/PCIe 带宽是瓶颈 |

模型是 64-32-10 的两层 MLP，交叉熵损失；数据用高斯 blobs 合成，不用下载。
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N_SAMPLES = 4096
D_IN, D_HIDDEN, D_OUT = 64, 32, 10
