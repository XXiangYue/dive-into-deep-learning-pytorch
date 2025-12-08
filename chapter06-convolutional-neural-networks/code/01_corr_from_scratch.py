"""第 6 章 6.2：手写二维互相关，与 nn.Conv2d 数值对照，并给出 im2col 版本。

只用 4x5、6x6 这种小张量，CPU 上毫秒级跑完，方便反复看中间结果。
"""

import time

import torch
from torch import nn


def corr2d(X, K):
    """二维互相关（单通道）。

    X: (H, W)，K: (h, w)；输出 (H-h+1, W-w+1)。
    深度学习里说的"卷积"就是它 —— 核不翻转，严格讲是互相关。
    """
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y
