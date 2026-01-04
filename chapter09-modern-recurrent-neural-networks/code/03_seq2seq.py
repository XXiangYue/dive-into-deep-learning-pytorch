"""第 9 章 9.5/9.6：编码器-解码器做序列反转（seq2seq 的最小可跑版）。

任务：输入 5 个符号，输出它的倒序。这个任务是 seq2seq 的经典试金石 ——
输出和输入长度相同、但顺序相反，模型必须真的「记住整条输入」而不是逐位抄。
语料自己造，不需要下载平行语料。

返工记录：第一版把目标序列直接当解码器输入（没有错开一位），
模型学成了恒等复制：训练 loss 掉到 0.028，推理全对率始终 0.000。
teacher forcing 的关键就是「输入要比标签早一位，并用 <bos> 开头」。
"""

import torch
from torch import nn

PAD, BOS = 0, 1          # 0 号是 padding，1 号是句子开头
NUM_SYMBOLS = 4
VOCAB_SIZE = 2 + NUM_SYMBOLS


class Encoder(nn.Module):
    """把输入序列压成一个隐状态（seq2seq 的定长 context）。"""

    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size, num_hiddens)

    def forward(self, X):
        """X:(N,T) 下标；返回最后一步的隐状态 (1,N,H)。"""
        X = self.embed(X)                       # (N,T,E)
        # nn.GRU 默认吃 (T,N,E)，这里必须转置，不然会静默地按错误维度跑
        _, state = self.rnn(X.permute(1, 0, 2))
        return state


class Decoder(nn.Module):
    """从 context 出发逐步解码；每一步都把 context 拼进输入。"""

    def __init__(self, vocab_size, embed_size, num_hiddens):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.GRU(embed_size + num_hiddens, num_hiddens)
        self.fc = nn.Linear(num_hiddens, vocab_size)

    def forward(self, X, state):
        """X:(N,T) 解码器输入；返回 (N,T,V) logits 与最后状态。"""
        h = self.embed(X)
        outs = []
        for t in range(h.shape[1]):
            ctx = state[-1].unsqueeze(1)                    # (N,1,H)
            inp = torch.cat([h[:, t:t + 1], ctx], dim=-1)   # (N,1,E+H)
            out, state = self.rnn(inp, state)
            outs.append(self.fc(out.squeeze(1)))
        return torch.stack(outs, dim=1), state


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, embed_size=16, num_hiddens=32):
        super().__init__()
        self.encoder = Encoder(vocab_size, embed_size, num_hiddens)
        self.decoder = Decoder(vocab_size, embed_size, num_hiddens)

    def forward(self, enc_X, dec_X):
        return self.decoder(dec_X, self.encoder(enc_X))[0]


def make_data(num=256, T=5, seed=0):
    """反转任务：输入随机符号串，输出它的倒序。"""
    g = torch.Generator().manual_seed(seed)
    X = torch.randint(2, 2 + NUM_SYMBOLS, (num, T), generator=g)
    return X, torch.flip(X, dims=[1])


def shift_right(Y, bos=BOS):
    """把目标序列右移一位并在开头补 <bos>，这是 teacher forcing 的核心。"""
    return torch.cat([torch.full_like(Y[:, :1], bos), Y[:, :-1]], dim=1)


def masked_loss(out, Y):
    """只在非 pad 位置上算交叉熵（本任务没有 pad，但一份代码要能应付有 pad 的情况）。"""
    loss = nn.functional.cross_entropy(
        out.reshape(-1, out.shape[-1]), Y.reshape(-1), reduction="none")
    mask = (Y.reshape(-1) != PAD).float()
    return (loss * mask).sum() / mask.sum()


def exact_match(out, Y):
    """整条序列全对才算对，同样屏蔽 pad。"""
    pred = out.argmax(dim=-1)
    ok = 0
    for p, y in zip(pred, Y):
        keep = y != PAD
        ok += int(torch.equal(p[keep], y[keep]))
    return ok / Y.shape[0]


def greedy_decode(net, enc_X, max_len=5):
    """从 <bos> 开始逐步喂自己的预测，直到凑满 max_len。"""
    state = net.encoder(enc_X)
    nxt = torch.full((enc_X.shape[0], 1), BOS, dtype=torch.long)
    outs = []
    for _ in range(max_len):
        out, state = net.decoder(nxt[:, -1:], state)
        nxt = out[:, -1].argmax(dim=-1, keepdim=True)
        outs.append(nxt)
    return torch.cat(outs, dim=1)


def train(net, X, Y, epochs=8, lr=0.02, batch_size=32):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(X.shape[0])
        total = seen = 0
        for i in range(0, X.shape[0], batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            # 解码器输入 = [<bos>, y_1, ..., y_{T-1}]，标签 = [y_1, ..., y_T]
            out = net(X[idx], shift_right(Y[idx]))
            loss = masked_loss(out, Y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * idx.numel()
            seen += idx.numel()
        if epoch % 2 == 0:
            acc = exact_match(greedy_decode(net, X[:128]), Y[:128])
            print(f"epoch {epoch}: loss {total / seen:.3f}, 推理全对率 {acc:.3f}")


if __name__ == "__main__":
    torch.manual_seed(0)
    X, Y = make_data()
    net = Seq2Seq(VOCAB_SIZE)
    print("参数量:", sum(p.numel() for p in net.parameters()))
    print("输入示例:", X[0].tolist(), "目标:", Y[0].tolist())
    print("解码器输入示例:", shift_right(Y[0:1])[0].tolist())
    train(net, X, Y)
    print("推理示例:", greedy_decode(net, X[:3]).tolist())
