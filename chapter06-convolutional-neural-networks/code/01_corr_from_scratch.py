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


class Conv2d(nn.Module):
    """把 corr2d 包成层，权重用 nn.Parameter 交给优化器管理。"""

    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias


def edge_kernel_demo():
    """书上的边缘检测例子：全 1 图中间挖一块黑，用 [[1,-1]] 找竖直边缘。"""
    X = torch.ones((6, 8))
    X[:, 2:6] = 0
    K = torch.tensor([[1.0, -1.0]])
    return X, corr2d(X, K)


def compare_with_nn(X, K):
    """同一个核分别喂给手写实现和 nn.Conv2d，返回最大绝对误差。

    注意两边都要把形状摆成 (N, C, H, W)，nn.Conv2d 只认四维输入。
    """
    conv = nn.Conv2d(1, 1, kernel_size=K.shape, bias=False)
    with torch.no_grad():
        conv.weight[:] = K.reshape(1, 1, *K.shape)
    y_ref = conv(X.reshape(1, 1, *X.shape)).reshape(corr2d(X, K).shape)
    return (corr2d(X, K) - y_ref).abs().max().item()
