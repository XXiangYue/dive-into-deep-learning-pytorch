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


def conv2d_multi_in(X, K):
    """多输入、单输出：逐通道互相关后求和。X:(C,H,W)，K:(C,kh,kw)。"""
    return sum(corr2d(x, k) for x, k in zip(X, K))


def conv2d_multi_in_out(X, K):
    """多输入多输出：K:(C_out, C_in, kh, kw)，每个输出通道一套核。"""
    return torch.stack([conv2d_multi_in(X, k) for k in K], dim=0)


def out_size(n, k, padding=0, stride=1):
    """标准输出尺寸公式：floor((n + 2p - k)/s) + 1。"""
    return (n + 2 * padding - k) // stride + 1


def conv2d_kaiming(c_in, c_out, k, stride=1, padding=0):
    """一个带 Kaiming 初始化的卷积层，用来和手写实现对比数值。"""
    conv = nn.Conv2d(c_in, c_out, kernel_size=k, stride=stride, padding=padding)
    nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
    nn.init.zeros_(conv.bias)
    return conv


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1) 填充 + 步幅：公式、手写、nn.Conv2d 三方对齐
    configs = [(5, 3, 0, 1), (5, 3, 1, 1), (5, 3, 1, 2), (8, 5, 2, 3)]
    for n, k, p, s in configs:
        X = torch.rand((n, n))
        K = torch.rand((k, k))
        mine = conv2d_pad_stride(X, K, padding=p, stride=s)
        conv = nn.Conv2d(1, 1, kernel_size=k, padding=p, stride=s, bias=False)
        with torch.no_grad():
            conv.weight[:] = K.reshape(1, 1, k, k)
        ref = conv(X.reshape(1, 1, n, n)).shape[-2:]
        print(f"n={n} k={k} p={p} s={s} | 公式={out_size(n, k, p, s)} "
              f"手写={tuple(mine.shape)} nn={tuple(ref)}")

    # 2) 多通道：输出通道数 = 核的第一维，参数量 = C_out*C_in*kh*kw + C_out
    X = torch.rand((3, 6, 6))
    K = torch.rand((2, 3, 3, 3))
    Y = conv2d_multi_in_out(X, K)
    print("多通道输出:", tuple(Y.shape), "核参数量:", K.numel())

    # 3) 1x1 卷积：只动通道，不动空间尺寸
    Xc = torch.rand((1, 3, 8, 8))
    c11 = nn.Conv2d(3, 5, kernel_size=1)
    print("1x1 卷积:", tuple(Xc.shape), "->", tuple(c11(Xc).shape),
          "参数量:", sum(p.numel() for p in c11.parameters()))
