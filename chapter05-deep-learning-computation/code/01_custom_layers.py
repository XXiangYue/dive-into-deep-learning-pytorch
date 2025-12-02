"""自定义层：先写两个最小的层，再写容器和整块网络。

CenteredLayer 演示「无参数但有前向」的层；
MyLinear 演示「参数必须用 nn.Parameter 包装」；
MySequential 演示容器怎么写（关键在 add_module）；
MLPBlock 演示把一个网络写成一个块。

用法：python code/01_custom_layers.py
"""

import torch
from torch import nn
from torch.nn import functional as F


class CenteredLayer(nn.Module):
    """减去全局均值的层：没有参数，但仍然是一个块。"""

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X - X.mean()


class MyLinear(nn.Module):
    """手写全连接层。权重形状用 (in_units, units)，前向就是 X @ W。

    注意官方 nn.Linear 的 weight 是 (out, in)，前向是 X @ W.T。
    两种约定都对，但一个文件里必须统一，否则 state_dict 会形状不匹配。
    """

    def __init__(self, in_units: int, units: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_units, units) * 0.01)
        self.bias = nn.Parameter(torch.zeros(units))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X @ self.weight + self.bias


class MySequential(nn.Module):
    """最简容器：按顺序存子模块，前向时依次调用。

    关键是 add_module：它把模块写进 self._modules，
    parameters() 才能递归找到它们。换成 self.layers = list(args) 就全丢了。
    """

    def __init__(self, *args: nn.Module):
        super().__init__()
        for idx, module in enumerate(args):
            self.add_module(str(idx), module)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # _modules 是 OrderedDict，按插入顺序遍历
        for module in self._modules.values():
            X = module(X)
        return X


class MLPBlock(nn.Module):
    """第一版：把 4 -> 8 -> 2 压成一个整块，前向里直接用 F.linear。

    数值上没问题，但 print(block) 只有一行，children() 是空的，
    没法按层做初始化或统计。下一版会拆成子模块组合。
    """

    def __init__(self, num_inputs: int = 4, num_hiddens: int = 8, num_outputs: int = 2):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(num_inputs, num_hiddens) * 0.1)
        self.b1 = nn.Parameter(torch.zeros(num_hiddens))
        self.W2 = nn.Parameter(torch.randn(num_hiddens, num_outputs) * 0.1)
        self.b2 = nn.Parameter(torch.zeros(num_outputs))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        # F.linear 的第二个参数是 (out, in)，所以要转置
        H = F.relu(F.linear(X, self.W1.T, self.b1))
        return F.linear(H, self.W2.T, self.b2)
