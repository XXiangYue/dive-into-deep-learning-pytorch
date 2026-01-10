"""第 10 章 10.4：手写多头注意力，与 nn.MultiheadAttention 对数，并扫一遍头数。

多头最容易错的地方是张量的 transpose 顺序 —— 漏一次也能 reshape 成功（因为
num_heads * head_dim == d_model），形状对、数值全错。所以必须做数值对数。

返工记录：第一版拼回 (N,Tq,d) 时直接 reshape，漏了 transpose(1,2)，
h 维和位置维被混在一起。形状完全合法，数值和 nn 差 9.8e-01。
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
        # 先转回 (N,Tq,h,dh)，让 head 维挨着 dh，才能直接 reshape 成 d_model
        out = out.transpose(1, 2).reshape(N, Tq, self.d_model)
        return self.W_o(out), attn


def load_into_nn(nn_mha, mine):
    """把手写多头搬进 nn.MultiheadAttention。

    nn 的 in_proj_weight 是 (3d, d)，按 q、k、v 三块纵向拼起来。
    """
    with torch.no_grad():
        nn_mha.in_proj_weight.copy_(torch.cat(
            [mine.W_q.weight, mine.W_k.weight, mine.W_v.weight], dim=0))
        nn_mha.in_proj_bias.copy_(torch.cat(
            [mine.W_q.bias, mine.W_k.bias, mine.W_v.bias], dim=0))
        nn_mha.out_proj.weight.copy_(mine.W_o.weight)
        nn_mha.out_proj.bias.copy_(mine.W_o.bias)
    return nn_mha


def compare_with_nn(seed=0, d_model=16, num_heads=4, T=6):
    """同权重下比较手写多头与 nn.MultiheadAttention 的最大误差。"""
    g = torch.Generator().manual_seed(seed)
    mine = MultiHeadAttention(d_model, num_heads)
    ref = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
    load_into_nn(ref, mine)
    X = torch.randn((2, T, d_model), generator=g)
    out_mine, _ = mine(X, X, X)
    out_ref, _ = ref(X, X, X, need_weights=False)
    return (out_mine - out_ref).abs().max().item()


class RecallNet(nn.Module):
    """联想召回：query 等于某个 key，模型要指出是哪一个。

    query 过一遍注意力，再用输出与每个 value 的内积当位置打分 ——
    这是检验「注意力能不能真的定位」的最小任务。
    """

    def __init__(self, d_model=32, num_heads=4):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)

    def forward(self, query, keys, values):
        out, _ = self.attn(query[:, None, :], keys, values)   # (N,1,d)
        return torch.einsum("nqd,nkd->nqk", out, values).squeeze(1)


def make_recall_data(num=512, T=8, d=32, seed=0):
    """每个样本：T 个随机 key，query 随机挑其中一个。"""
    g = torch.Generator().manual_seed(seed)
    keys = torch.randn((num, T, d), generator=g)
    values = torch.randn((num, T, d), generator=g)
    idx = torch.randint(0, T, (num,), generator=g)
    query = keys[torch.arange(num), idx]
    return query, keys, values, idx


def train_recall(num_heads, epochs=6, lr=3e-3, seed=0):
    """训练一个多头注意力做联想召回，返回最终准确率。"""
    torch.manual_seed(seed)
    query, keys, values, idx = make_recall_data(seed=seed)
    net = RecallNet(d_model=32, num_heads=num_heads)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        perm = torch.randperm(query.shape[0])
        for i in range(0, query.shape[0], 64):
            j = perm[i:i + 64]
            opt.zero_grad()
            logits = net(query[j], keys[j], values[j])
            loss = loss_fn(logits, idx[j])
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = (net(query, keys, values).argmax(dim=-1) == idx).float().mean().item()
    params = sum(p.numel() for p in net.parameters())
    return acc, params


if __name__ == "__main__":
    torch.manual_seed(0)

    print("手写多头 vs nn.MultiheadAttention 最大误差:",
          f"{compare_with_nn():.2e}")

    print("\n头数扫描（d_model=32 固定，任务：联想召回）")
    for heads in (1, 2, 4, 8):
        acc, params = train_recall(heads)
        print(f"  heads={heads}: acc {acc:.3f}, head_dim {32 // heads:2d}, "
              f"参数量 {params}")
