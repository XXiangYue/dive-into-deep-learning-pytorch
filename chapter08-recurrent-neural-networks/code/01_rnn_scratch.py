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


def bptt_manual(inputs, targets, params, h0=None):
    """手写时间反向传播，返回 (loss, 梯度元组)。

    梯度顺序与 params 一致：(W_hx, W_hh, b_h, W_qh, b_q)。
    损失定义是逐步 MSE 的均值，和 autograd 版本保持完全一致。
    """
    W_hx, W_hh, b_h, W_qh, b_q = params
    T, N, V = inputs.shape
    H = W_hh.shape[0]
    outputs, states = rnn_forward(inputs, W_hx, W_hh, b_h, W_qh, b_q, h0)

    diff = outputs - targets
    loss = (diff ** 2).mean()

    dout = 2 * diff / diff.numel()                      # dL/doutputs
    hs = torch.stack(states[1:])                        # (T, N, H)
    dW_qh = torch.einsum("tnq,tnh->hq", dout, hs)
    db_q = dout.sum(dim=(0, 1))
    dh = torch.einsum("tnq,hq->tnh", dout, W_qh)        # 输出层回传到隐状态

    dW_hx = torch.zeros_like(W_hx)
    dW_hh = torch.zeros_like(W_hh)
    db_h = torch.zeros_like(b_h)
    dh_next = torch.zeros((N, H), dtype=dh.dtype)
    for t in reversed(range(T)):
        dtanh = (dh[t] + dh_next) * (1 - states[t + 1] ** 2)   # tanh 的导数
        dW_hx += inputs[t].T @ dtanh
        dW_hh = states[t].T @ dtanh       # W_hh 的梯度
        db_h += dtanh.sum(dim=0)
        dh_next = dtanh @ W_hh.T          # 沿时间轴往前传
    return loss, (dW_hx, dW_hh, db_h, dW_qh, db_q)
