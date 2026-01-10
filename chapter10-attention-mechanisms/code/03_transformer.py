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
