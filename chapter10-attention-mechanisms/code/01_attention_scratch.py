"""第 10 章 10.1/10.2：注意力的三种写法 —— 核回归、加性打分、缩放点积。

核心一句话：注意力就是「按 query 和 key 的相似度对 value 做加权平均」。
这个文件从最朴素的核回归开始，一步步换成可学习的打分函数。
"""

import torch
from torch import nn


def nadaraya_watson(x_train, y_train, x_test, w=1.0):
    """非参数的注意力池化（Nadaraya-Watson 核回归）。

    alpha_i = softmax(-(x - x_i)^2 / (2w^2))，输出 f(x) = sum_i alpha_i * y_i。
    w 是带宽：越小越"只盯最近的点"，越大越接近全局平均。
    """
    dist = (x_test[:, None] - x_train[None, :]) ** 2 / (2 * w ** 2)
    alpha = (-dist).softmax(dim=1)
    return alpha @ y_train, alpha


class AttentionPooling(nn.Module):
    """把带宽 w 变成可学习参数的版本 —— 这是最简单的"参数化注意力"。"""

    def __init__(self, init_w=1.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([init_w]))

    def forward(self, x_train, y_train, x_test):
        return nadaraya_watson(x_train, y_train, x_test, self.w)


def masked_softmax(scores, valid_len):
    """把超出 valid_len 的位置屏蔽掉再 softmax。

    注意不能填 0：exp(0)=1，等于告诉模型"这些位置最该看"。
    填 -1e6 而不是 -inf，是为了整行都被屏蔽时不出 nan。
    """
    Tq, Tk = scores.shape[-2:]
    mask = torch.arange(Tk)[None, :] < valid_len[:, None]      # (N, Tk)
    mask = mask[:, None, :].expand(-1, Tq, -1)                 # (N, Tq, Tk)
    return scores.masked_fill(~mask, -1e6).softmax(dim=-1)


class AdditiveAttention(nn.Module):
    """加性打分：a(q,k) = w_v^T tanh(W_q q + W_k k)。

    把 q 广播到每个 k 上相加，再过 tanh 压成一个标量分数。
    """

    def __init__(self, num_hiddens, dropout=0.0):
        super().__init__()
        self.W_q = nn.Linear(num_hiddens, num_hiddens, bias=False)
        self.W_k = nn.Linear(num_hiddens, num_hiddens, bias=False)
        self.w_v = nn.Linear(num_hiddens, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, valid_len=None):
        """queries:(N,Tq,d) keys:(N,Tk,d) values:(N,Tk,v)。返回 (N,Tq,v) 与权重。"""
        q = self.W_q(queries).unsqueeze(2)      # (N,Tq,1,d)
        k = self.W_k(keys).unsqueeze(1)         # (N,1,Tk,d)
        scores = self.w_v(torch.tanh(q + k)).squeeze(-1)    # (N,Tq,Tk)
        attn = (masked_softmax(scores, valid_len) if valid_len is not None
                else scores.softmax(dim=-1))
        return self.dropout(attn) @ values, attn


def dot_product_attention(queries, keys, values, valid_len=None):
    """缩放点积注意力：a(q,k) = q·k / sqrt(d)。

    除以 sqrt(d)：q、k 各分量独立同分布时点积的方差是 d、标准差是 sqrt(d)，
    不除的话 softmax 会饱和、梯度趋 0。
    """
    d = queries.shape[-1]
    scores = queries @ keys.transpose(-2, -1) / d ** 0.5
    attn = (masked_softmax(scores, valid_len) if valid_len is not None
            else scores.softmax(dim=-1))
    return attn @ values, attn


def scaling_demo(d=64, T=16, seed=0):
    """不缩放 vs 缩放时 softmax 的"硬度"对比，返回 (不缩放最大权重, 缩放后最大权重)。"""
    g = torch.Generator().manual_seed(seed)
    q, k = torch.randn((1, d), generator=g), torch.randn((T, d), generator=g)
    raw = (q @ k.T).softmax(dim=-1)
    scaled = ((q @ k.T) / d ** 0.5).softmax(dim=-1)
    return raw.max().item(), scaled.max().item()
