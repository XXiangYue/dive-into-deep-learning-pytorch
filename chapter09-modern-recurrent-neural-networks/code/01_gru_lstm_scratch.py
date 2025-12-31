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


def lstm_cell(X, state, params):
    """LSTM 单步。state=(H,C)，门顺序用 PyTorch 的 i, f, g, o。"""
    H, C = state
    (W_xi, W_hi, b_i, W_xf, W_hf, b_f,
     W_xg, W_hg, b_g, W_xo, W_ho, b_o) = params
    I = torch.sigmoid(X @ W_xi + H @ W_hi + b_i)      # 输入门：写多少
    F = torch.sigmoid(X @ W_xf + H @ W_hf + b_f)      # 遗忘门：留多少
    G = torch.tanh(X @ W_xg + H @ W_hg + b_g)         # 候选记忆
    O = torch.sigmoid(X @ W_xo + H @ W_ho + b_o)      # 输出门：暴露多少
    C_new = F * C + I * G        # 加法通路，C 不被 tanh 压扁
    H_new = O * torch.tanh(C_new)
    return H_new, C_new


def lstm_forward(X_seq, state0, params):
    """沿时间展开 LSTM，返回 (T,N,H) 与最后一步的 (H,C)。"""
    state, outs = state0, []
    for t in range(X_seq.shape[0]):
        state = lstm_cell(X_seq[t], state, params)
        outs.append(state[0])
    return torch.stack(outs), state


def _rand(shape, g, scale=0.3):
    return torch.randn(shape, generator=g) * scale


def init_gru(vocab_size, num_hiddens, seed=0):
    """三组门参数，顺序 (z, r, n)，每组 (W_x, W_h, b)。"""
    g = torch.Generator().manual_seed(seed)
    v, h, out = vocab_size, num_hiddens, []
    for _ in range(3):
        out += [_rand((v, h), g), _rand((h, h), g), torch.zeros(h)]
    return tuple(out)


def init_lstm(vocab_size, num_hiddens, seed=0):
    """四组门参数，顺序 (i, f, g, o)。"""
    g = torch.Generator().manual_seed(seed)
    v, h, out = vocab_size, num_hiddens, []
    for _ in range(4):
        out += [_rand((v, h), g), _rand((h, h), g), torch.zeros(h)]
    return tuple(out)
