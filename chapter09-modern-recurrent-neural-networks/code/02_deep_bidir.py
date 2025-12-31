"""第 9 章 9.3/9.4：手写多层 RNN 与双向 RNN，在一个「对称上下文」任务上对比。

任务：序列里位置 t 的标签 = 它的左右邻居是否相等。
单向模型看不到右边，理论上做不好；双向模型两边都能看，应该明显更好。
这样对比比只看输出形状有说服力。
"""

import torch
from torch import nn


def run_cell(cell, seq):
    """让一个 RNNCell 沿时间跑完，seq:(N,T,E)，返回 (N,T,H)。"""
    state, outs = None, []
    for t in range(seq.shape[1]):
        if state is None:
            state = torch.zeros((seq.shape[0], cell.hidden_size))
        state = cell(seq[:, t], state)
        outs.append(state)
    return torch.stack(outs, dim=1)


class DeepRNN(nn.Module):
    """多层单向 RNN：逐层、逐个时间步地跑，层与层之间传整个输出序列。"""

    def __init__(self, vocab_size, embed=8, num_hiddens=32, num_layers=2,
                 num_classes=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed)
        self.cells = nn.ModuleList([
            nn.RNNCell(embed if i == 0 else num_hiddens, num_hiddens)
            for i in range(num_layers)
        ])
        self.num_layers = num_layers
        self.fc = nn.Linear(num_hiddens, num_classes)

    def forward(self, X):
        """X:(N,T) 下标；返回 (N,T,C) logits。"""
        h = self.embed(X)                      # (N,T,E)
        for i in range(self.num_layers):
            h = run_cell(self.cells[i], h)     # (N,T,H)
        return self.fc(h)


class BiRNN(nn.Module):
    """多层双向 RNN：每层两个方向各跑一遍，输出沿特征维拼接（$2h$ 维）。

    注意反向那一路是把序列倒过来喂，跑完再倒回来对齐时间步。
    """

    def __init__(self, vocab_size, embed=8, num_hiddens=32, num_layers=2,
                 num_classes=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed)
        self.fwd = nn.ModuleList([
            nn.RNNCell(embed if i == 0 else 2 * num_hiddens, num_hiddens)
            for i in range(num_layers)
        ])
        self.bwd = nn.ModuleList([
            nn.RNNCell(embed if i == 0 else 2 * num_hiddens, num_hiddens)
            for i in range(num_layers)
        ])
        self.num_layers = num_layers
        self.fc = nn.Linear(2 * num_hiddens, num_classes)

    def forward(self, X):
        h = self.embed(X)
        for i in range(self.num_layers):
            forward = run_cell(self.fwd[i], h)
            # 反向分支：先翻转时间轴，跑完再翻回来，否则时间步对不齐
            backward = torch.flip(run_cell(self.bwd[i], torch.flip(h, dims=[1])),
                                  dims=[1])
            h = torch.cat([forward, backward], dim=-1)
        return self.fc(h)


def make_task(num=512, T=20, V=4, seed=0):
    """序列标注：位置 t 的标签 = (x_{t-1} == x_{t+1})，两端固定为 0。

    这是刻意的对称任务，单向模型看不到右边，过不了 0.8。
    """
    g = torch.Generator().manual_seed(seed)
    X = torch.randint(0, V, (num, T), generator=g)
    Y = torch.zeros((num, T), dtype=torch.long)
    Y[:, 1:T - 1] = (X[:, :-2] == X[:, 2:]).long()
    return X, Y


def accuracy(net, X, Y):
    """逐位准确率（标签是 0/1，不用管 pad）。"""
    net.eval()
    with torch.no_grad():
        pred = net(X).argmax(dim=-1)
    return (pred == Y).float().mean().item()


def train_model(net, X, Y, epochs=6, lr=0.3, batch_size=64):
    """小批量训练，返回每个 epoch 的 (loss, acc)。"""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(X.shape[0])
        total = seen = 0
        for i in range(0, X.shape[0], batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            out = net(X[idx])
            loss = loss_fn(out.reshape(-1, out.shape[-1]), Y[idx].reshape(-1))
            loss.backward()
            opt.step()
            total += loss.item() * idx.numel()
            seen += idx.numel()
        history.append((total / seen, accuracy(net, X, Y)))
    return history


if __name__ == "__main__":
    torch.manual_seed(0)
    X, Y = make_task()
    print("数据:", tuple(X.shape), tuple(Y.shape),
          "正例比例:", f"{Y.float().mean().item():.3f}")

    for name, net in (("单向 2 层", DeepRNN(4)), ("双向 2 层", BiRNN(4))):
        hist = train_model(net, X, Y)
        print(f"{name}: 最终 loss {hist[-1][0]:.3f}, acc {hist[-1][1]:.3f}")

    # 和 nn.RNN 的官方双向实现对照输出形状
    rnn = nn.RNN(input_size=4, hidden_size=32, num_layers=2,
                 batch_first=True, bidirectional=True)
    out, h_n = rnn(torch.eye(4)[X[:16]])
    print("nn.RNN 双向: out", tuple(out.shape), "h_n", tuple(h_n.shape))
