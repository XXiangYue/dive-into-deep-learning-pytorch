"""第 8 章 8.7：不同序列长度 / 权重尺度下的梯度范数，以及梯度裁剪的效果。

做法是控制变量：只改 W_hh 的初始缩放和序列长度，看 BPTT 出来的梯度范数怎么变。
"""

import torch
from torch import nn


class TinyRNN(nn.Module):
    """最小 RNN，只保留影响梯度范数的部分。

    scale 控制 W_hh 的谱范数量级：按 1/sqrt(H) 缩放后，
    scale > 1 时梯度容易爆炸，scale < 1 时容易消失。
    """

    def __init__(self, vocab_size=8, num_hiddens=16, scale=1.0, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W_hx = nn.Parameter(torch.randn((vocab_size, num_hiddens), generator=g) * 0.5)
        self.W_hh = nn.Parameter(
            torch.randn((num_hiddens, num_hiddens), generator=g)
            * scale / num_hiddens ** 0.5)
        self.b_h = nn.Parameter(torch.zeros(num_hiddens))
        self.W_qh = nn.Parameter(torch.randn((num_hiddens, vocab_size), generator=g) * 0.5)
        self.b_q = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, inputs):
        """inputs: (T, N) 下标；返回 (T*N, V) 的 logits。"""
        T, N = inputs.shape
        X = torch.nn.functional.one_hot(inputs, self.W_hx.shape[0]).float()
        h = torch.zeros((N, self.W_hh.shape[0]))
        outs = []
        for t in range(T):
            h = torch.tanh(X[t] @ self.W_hx + h @ self.W_hh + self.b_h)
            outs.append(h @ self.W_qh + self.b_q)
        return torch.stack(outs).reshape(T * N, -1)


def grad_norm(net, steps, batch=8, seed=1):
    """跑 steps 个时间步后反传，返回（总梯度范数, loss）。"""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, net.W_hx.shape[0], (steps, batch), generator=g)
    target = torch.randint(0, net.W_qh.shape[1], (steps * batch,), generator=g)
    net.zero_grad()
    out = net(idx)
    loss = torch.nn.functional.cross_entropy(out, target)
    loss.backward()
    total = torch.sqrt(sum((p.grad ** 2).sum()
                           for p in net.parameters() if p.grad is not None))
    return total.item(), loss.item()


def clip_by_global_norm(net, theta):
    """从零实现全局范数裁剪，原地修改 .grad，返回（裁剪前范数, 缩放系数）。"""
    total = torch.sqrt(sum((p.grad ** 2).sum()
                           for p in net.parameters() if p.grad is not None))
    scale = min(1.0, theta / (total.item() + 1e-12))
    if scale < 1.0:
        for p in net.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)
    return total.item(), scale


def current_grad_norm(net):
    """当前 .grad 的总范数，用来验证裁剪确实生效了。"""
    return torch.sqrt(sum((p.grad ** 2).sum()
                          for p in net.parameters() if p.grad is not None)).item()
