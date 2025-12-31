"""第 9 章 9.1/9.2：手写 GRU 与 LSTM 的门控，再把权重搬进 nn.GRU / nn.LSTM 对数值。

为什么要对数：门控公式里只要有一个系数乘反，形状检查完全发现不了，
但输出会立刻差 0.1 量级。这是检验「我理解的公式 == PyTorch 的实现」的唯一硬标准。
"""

import torch
from torch import nn


def gru_cell(X, H, W_xz, W_hz, b_z, W_xr, W_hr, b_r, W_xn, W_hn, b_n):
    """GRU 单步。X:(N,I)，H:(N,H)。

    更新门 Z 决定保留多少旧状态，重置门 R 决定候选状态能看到多少旧状态。
    """
    Z = torch.sigmoid(X @ W_xz + H @ W_hz + b_z)
    R = torch.sigmoid(X @ W_xr + H @ W_hr + b_r)
    N = torch.tanh(X @ W_xn + (R * H) @ W_hn + b_n)
    # 更新门乘在候选状态上：Z 越大越"用新信息覆盖"
    H_new = Z * N + (1 - Z) * H
    return H_new


def gru_forward(X_seq, H0, params):
    """沿时间展开，X_seq:(T,N,I)，返回 (T,N,H)。"""
    H, outs = H0, []
    for t in range(X_seq.shape[0]):
        H = gru_cell(X_seq[t], H, *params)
        outs.append(H)
    return torch.stack(outs)
