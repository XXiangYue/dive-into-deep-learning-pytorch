"""第 8 章 8.4/8.6：手写 RNN 单元 + 手工 BPTT，并与 autograd 的梯度对账。

思路：把时间步展开成显式循环，自己写一遍反向传播，
数值上和 autograd 差 1e-8 才算推对了。
最后用同一套代码演示梯度裁剪。

返工记录：W_hh 的梯度第一版写成了 `=`，只留下最后一个时间步的贡献，
与 autograd 的相对误差 0.61。参数在时间上共享，梯度必须是所有时间步的和，改成 `+=`。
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
        dW_hh += states[t].T @ dtanh      # 时间是共享的，每个时间步都要累加
        db_h += dtanh.sum(dim=0)
        dh_next = dtanh @ W_hh.T          # 沿时间轴往前传
    return loss, (dW_hx, dW_hh, db_h, dW_qh, db_q)


def autograd_gradients(inputs, targets, params):
    """同一组参数交给 autograd，返回 (loss, 梯度元组)。"""
    ps = [p.clone().requires_grad_(True) for p in params]
    outputs, _ = rnn_forward(inputs, *ps)
    loss = ((outputs - targets) ** 2).mean()
    loss.backward()
    return loss.item(), tuple(p.grad for p in ps)


def max_rel_error(mine, ref):
    """逐参数比较，返回最大相对误差（用最大绝对值做归一化）。"""
    errs = []
    for a, b in zip(mine, ref):
        errs.append(((a - b).abs().max() / (b.abs().max() + 1e-12)).item())
    return max(errs)


def clip_gradients(grads, theta):
    """全局范数裁剪 g <- min(1, theta/||g||) * g，返回 (裁剪后, 原范数, 系数)。"""
    total = torch.sqrt(sum((g ** 2).sum() for g in grads))
    scale = min(1.0, theta / (total.item() + 1e-12))
    return [g * scale for g in grads], total.item(), scale


if __name__ == "__main__":
    torch.manual_seed(0)
    T, N, V, H, Q = 5, 2, 4, 3, 2
    inputs = torch.eye(V)[torch.randint(0, V, (T, N))]
    targets = torch.randn((T, N, Q))
    params = (torch.randn((V, H)) * 0.6, torch.randn((H, H)) * 0.6,
              torch.zeros(H), torch.randn((H, Q)) * 0.6, torch.zeros(Q))

    loss_mine, grads_mine = bptt_manual(inputs, targets, params)
    loss_ag, grads_ag = autograd_gradients(inputs, targets, params)
    print(f"loss: 手写 {loss_mine.item():.6f} / autograd {loss_ag:.6f}")
    print("梯度最大相对误差:", f"{max_rel_error(grads_mine, grads_ag):.2e}")

    clipped, total, scale = clip_gradients(grads_mine, theta=0.5)
    print(f"裁剪: 原范数 {total:.3f}, 缩放系数 {scale:.3f}")
