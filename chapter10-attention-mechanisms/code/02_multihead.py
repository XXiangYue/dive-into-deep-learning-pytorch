"""第 10 章 10.4：手写多头注意力，与 nn.MultiheadAttention 对数，并扫一遍头数。

多头最容易错的地方是张量的 transpose 顺序 —— 漏一次也能 reshape 成功（因为
num_heads * head_dim == d_model），形状对、数值全错。所以必须做数值对数。
"""

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """多头注意力：把 d_model 切成 num_heads 份，各自做缩放点积注意力，再拼回来。"""

    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, mask=None):
        """queries:(N,Tq,d) keys/values:(N,Tk,d)；返回 (N,Tq,d) 与注意力权重。"""
        N, Tq, _ = queries.shape
        Tk = keys.shape[1]
        h, dh = self.num_heads, self.head_dim
        q = self.W_q(queries).reshape(N, Tq, h, dh).transpose(1, 2)
        k = self.W_k(keys).reshape(N, Tk, h, dh).transpose(1, 2)
        v = self.W_v(values).reshape(N, Tk, h, dh).transpose(1, 2)
        # 转置之后最后两维是 (T, dh)，点积才是「位置之间」的相似度
        scores = q @ k.transpose(-2, -1) / dh ** 0.5
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e6)
        attn = scores.softmax(dim=-1)
        out = attn @ v                                   # (N,h,Tq,dh)
        out = out.reshape(N, Tq, self.d_model)           # 拼回 (N,Tq,d)
        return self.W_o(out), attn
