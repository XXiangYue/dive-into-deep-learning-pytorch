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


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1) 核回归：w 越小曲线越贴合噪声
    x_train = torch.rand(40) * 5
    y_train = torch.sin(x_train) + 0.5 * torch.randn(40)
    x_test = torch.linspace(0, 5, 6)
    for w in (0.5, 2.0):
        y_hat, alpha = nadaraya_watson(x_train, y_train, x_test, w)
        print(f"w={w}: 预测 {[round(v, 2) for v in y_hat.tolist()]}")
        print(f"      权重最大值 {alpha.max().item():.3f}（越小说明越平滑）")

    # 2) 可学习的带宽：只对这一批点拟合，看 w 会收敛到哪
    pool = AttentionPooling(init_w=1.0)
    opt = torch.optim.SGD(pool.parameters(), lr=0.05)
    target = torch.sin(x_test)
    for _ in range(50):
        opt.zero_grad()
        pred, _ = pool(x_train, y_train, x_test)
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        opt.step()
    print(f"学到的带宽 w = {pool.w.item():.3f}")

    # 3) 加性 vs 点积：形状必须一致
    q = torch.randn((2, 4, 8))
    k = torch.randn((2, 6, 8))
    v = torch.randn((2, 6, 8))
    out_a, attn_a = AdditiveAttention(8)(q, k, v)
    out_d, attn_d = dot_product_attention(q, k, v)
    print("加性:", tuple(out_a.shape), tuple(attn_a.shape),
          "| 点积:", tuple(out_d.shape), tuple(attn_d.shape))

    # 4) 屏蔽：每条样本只看前 3 个位置
    valid_len = torch.tensor([3, 3])
    _, attn_m = dot_product_attention(q, k, v, valid_len)
    print("屏蔽后第 4 位及以后的权重和:", attn_m[:, :, 3:].sum().item())

    # 5) 除以 sqrt(d) 的必要性
    raw_max, scaled_max = scaling_demo()
    print(f"最大注意力权重: 不缩放 {raw_max:.3f} / 缩放后 {scaled_max:.3f}")
