"""第 8 章 8.4/8.6：手写 RNN 单元 + 手工 BPTT，并与 autograd 的梯度对账。

思路：把时间步展开成显式循环，自己写一遍反向传播，
数值上和 autograd 差 1e-8 才算推对了。
最后用同一套代码演示梯度裁剪。
"""

import torch
from torch import nn


def rnn_forward(inputs, W_hx, W_hh, b_h, W_qh, b_q, h0=None):
    """把序列按时间步展开。

    inputs: (T, N, V) 的 one-hot；返回 outputs (T, N, Q) 和隐状态列表。
    隐状态列表要留着 —— 反向传播（BPTT）每一步都要用它。
    """
    T, N, _ = inputs.shape
    H = W_hh.shape[0]
    h = torch.zeros((N, H), dtype=inputs.dtype) if h0 is None else h0
    outputs, states = [], [h]
    for t in range(T):
        h = torch.tanh(inputs[t] @ W_hx + h @ W_hh + b_h)
        states.append(h)
        outputs.append(h @ W_qh + b_q)
    return torch.stack(outputs), states
