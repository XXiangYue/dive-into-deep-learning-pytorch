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
