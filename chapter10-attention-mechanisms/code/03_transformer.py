"""第 10 章 10.5/10.6：正弦位置编码 + Transformer 块，
并在一个「位置敏感」任务上验证位置编码的必要性。

任务：判断序列第一个 token 的奇偶性。不加位置编码时自注意力对顺序是等变的，
模型根本不知道哪个是第一个，这个任务必然学不动。

返工记录：第一版把分母写成 10000^{j/d}（`arange(0,d,2)` 已经带了 2，我又多除了一个 2），
频率范围从 [1, 1e-4] 缩成 [1, 1e-2]，相邻位置的编码几乎一样（点积 0.9987），
位置信息等于没有。改成 10000^{2j/d} 之后相邻位置点积降到 0.5392。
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
        # arange(0, d, 2) 给出的是 2j，所以这里只除以 d 就得到 10000^{2j/d}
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


class PosSensitiveNet(nn.Module):
    """位置敏感任务：判断第一个 token 的奇偶性。

    use_pe=False 时模型对输入顺序等变，池化后看不出谁在第一位，这类任务学不动。
    """

    def __init__(self, vocab_size=8, d_model=32, num_heads=4, d_ff=64,
                 use_pe=True, max_len=16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, max_len) if use_pe else None
        self.block = TransformerBlock(d_model, num_heads, d_ff)
        self.fc = nn.Linear(d_model, 2)

    def forward(self, X):
        h = self.embed(X)
        if self.pe is not None:
            h = self.pe(h)
        h, _ = self.block(h)
        return self.fc(h.mean(dim=1))       # 均值池化后做二分类


def make_task(num=1024, T=8, V=8, seed=0):
    """标签 = 第一个 token 的奇偶性。"""
    g = torch.Generator().manual_seed(seed)
    X = torch.randint(0, V, (num, T), generator=g)
    return X, (X[:, 0] % 2)


def train_quick(net, X, Y, epochs=6, lr=3e-3, batch_size=64):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(X.shape[0])
        for i in range(0, X.shape[0], batch_size):
            j = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(net(X[j]), Y[j])
            loss.backward()
            opt.step()
        if epoch % 3 == 0:
            with torch.no_grad():
                acc = (net(X).argmax(dim=1) == Y).float().mean().item()
            print(f"  epoch {epoch}: loss {loss.item():.3f}, acc {acc:.3f}")
    return acc


if __name__ == "__main__":
    torch.manual_seed(0)
    X, Y = make_task()

    # 位置编码的点积结构：相邻位置应该明显不同
    pe = PositionalEncoding(32, 32).pe[0]
    pe = torch.nn.functional.normalize(pe, dim=1)
    print("相邻位置点积:", f"{(pe[:-1] * pe[1:]).sum(dim=1).mean().item():.4f}",
          "| 相隔 16 位点积:",
          f"{(pe[:-16] * pe[16:]).sum(dim=1).mean().item():.4f}")

    for use_pe in (False, True):
        net = PosSensitiveNet(use_pe=use_pe)
        print("有位置编码" if use_pe else "无位置编码")
        print("  参数量:", sum(p.numel() for p in net.parameters()))
        train_quick(net, X, Y)
