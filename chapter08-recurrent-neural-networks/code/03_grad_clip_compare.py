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


if __name__ == "__main__":
    torch.manual_seed(0)

    print("scale  steps   梯度范数        loss")
    for scale in (0.5, 1.0, 1.5):
        for steps in (5, 20, 60):
            net = TinyRNN(scale=scale)
            norm, loss = grad_norm(net, steps)
            print(f"{scale:5.1f}  {steps:5d}   {norm:10.3e}   {loss:.4f}")

    # 同一个爆炸的网络，比较裁剪前后实际用于更新的梯度范数
    net = TinyRNN(scale=1.5)
    grad_norm(net, steps=60)
    before, scale = clip_by_global_norm(net, theta=1.0)
    after = current_grad_norm(net)
    print(f"\n裁剪: {before:.3e} -> {after:.3e}，缩放系数 {scale:.3e}")

    # 梯度已经很小的时候，裁剪不应该动手
    net = TinyRNN(scale=0.5)
    grad_norm(net, steps=60)
    before, scale = clip_by_global_norm(net, theta=1.0)
    print(f"梯度很小时: {before:.3e} -> 系数 {scale:.3f}（应当为 1.0，说明没裁）")
