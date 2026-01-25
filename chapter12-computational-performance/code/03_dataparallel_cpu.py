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


def make_data(n=N_SAMPLES, seed=0):
    """合成 10 类高斯 blob 数据，返回 (X, y)。"""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3.0, (D_OUT, D_IN))
    y = rng.integers(0, D_OUT, n)
    X = centers[y] + rng.normal(0, 1.0, (n, D_IN))
    return X, y


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, 0.1, (D_IN, D_HIDDEN)),
        "b1": np.zeros(D_HIDDEN),
        "W2": rng.normal(0, 0.1, (D_HIDDEN, D_OUT)),
        "b2": np.zeros(D_OUT),
    }


def loss_and_grads(params, X, y):
    r"""手写前向 + 反向，返回 (平均交叉熵, 梯度字典)。

    这里不用 autograd：数据并行要核对的是「梯度怎么合并」，
    梯度本身越透明越好。
    """
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0.0)
    logits = h @ params["W2"] + params["b2"]

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    prob = exp / exp.sum(axis=1, keepdims=True)
    n = len(y)
    loss = float(-np.log(prob[np.arange(n), y] + 1e-12).mean())

    dlogits = prob.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    grads = {
        "W2": h.T @ dlogits,
        "b2": dlogits.sum(axis=0),
    }
    dh = dlogits @ params["W2"].T
    dz1 = dh * (z1 > 0)
    grads["W1"] = X.T @ dz1
    grads["b1"] = dz1.sum(axis=0)
    return loss, grads
