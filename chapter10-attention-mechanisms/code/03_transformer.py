"""第 10 章 10.5/10.6：正弦位置编码 + Transformer 块，
并在一个「位置敏感」任务上验证位置编码的必要性。

任务：判断序列第一个 token 的奇偶性。不加位置编码时自注意力对顺序是等变的，
模型根本不知道哪个是第一个，这个任务必然学不动。
"""

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """正弦位置编码，直接加在词嵌入上。

    p_{i,2j}   = sin(i / 10000^{2j/d})
    p_{i,2j+1} = cos(i / 10000^{2j/d})
    """

    def __init__(self, d_model, max_len=256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        # arange(0, d, 2) 已经带了那个 2，所以这里只除以 d
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))      # (1, max_len, d)

    def forward(self, X):
        """X:(N,T,d)；按 T 截取编码，不引入额外参数。"""
        return X + self.pe[:, :X.shape[1]]


class MultiHeadAttention(nn.Module):
    """多头自注意力（q/k/v 合并成一次投影，少两次 kernel 启动）。"""

    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model, self.num_heads = d_model, num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, X, mask=None):
        """X:(N,T,d)；返回 (N,T,d) 与注意力权重。"""
        N, T, _ = X.shape
        h, dh = self.num_heads, self.head_dim
        qkv = self.qkv(X).reshape(N, T, 3, h, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]             # 各 (N,h,T,dh)
        scores = q @ k.transpose(-2, -1) / dh ** 0.5
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e6)
        attn = scores.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(N, T, self.d_model)
        return self.W_o(out), attn


class AddNorm(nn.Module):
    """残差 + LayerNorm。序列不能用 BatchNorm：长度可变、batch 又小。"""

    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

    def forward(self, X, Y):
        return self.norm(X + Y)


class PositionWiseFFN(nn.Module):
    """逐位置前馈：d -> 4d -> d，对每个位置独立作用。"""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, X):
        return self.fc2(torch.relu(self.fc1(X)))


class TransformerBlock(nn.Module):
    """一个 Transformer 块：自注意力交换信息，FFN 逐位置加工，各带残差和 LN。"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.0):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.addnorm1 = AddNorm(d_model)
        self.ffn = PositionWiseFFN(d_model, d_ff)
        self.addnorm2 = AddNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, mask=None):
        Y, attn = self.attention(X, mask)
        X = self.addnorm1(X, self.dropout(Y))
        X = self.addnorm2(X, self.dropout(self.ffn(X)))
        return X, attn
