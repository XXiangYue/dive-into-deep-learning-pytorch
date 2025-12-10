"""第 6 章 6.3/6.4：填充、步幅、多输入多输出通道。

原则：手写算子一律和 nn.Conv2d 对一遍 shape 和数值。
卷积的尺寸公式很容易记错，光读代码看不出来。
"""

import torch
import torch.nn.functional as F
from torch import nn


def corr2d(X, K):
    """二维互相关（单通道，无填充无步幅）。"""
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y


def conv2d_pad_stride(X, K, padding=0, stride=1):
    """带填充与步幅的二维互相关，X:(H,W)，K:(kh,kw)。

    填充是四周各补 padding 圈 0；步幅是窗口每次移动 stride 格。
    """
    kh, kw = K.shape
    if padding > 0:
        X = F.pad(X, (padding,) * 4)
    # 输出尺寸 = (n + 2p - k) / s + 1，向下取整
    out_h = (X.shape[0] + 2 * padding - kh + stride) // stride
    out_w = (X.shape[1] + 2 * padding - kw + stride) // stride
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            Y[i, j] = (X[i * stride:i * stride + kh,
                        j * stride:j * stride + kw] * K).sum()
    return Y
