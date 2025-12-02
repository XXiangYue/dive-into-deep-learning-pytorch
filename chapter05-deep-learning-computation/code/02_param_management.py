"""参数管理：nn.Module 怎么知道哪些是参数。

三个问题：
1. parameters() / named_parameters() 遍历的是什么；
2. 什么写法会让参数「消失」（这一版我就写错了）；
3. 初始化函数怎么只作用在特定层上。

用法：python code/02_param_management.py
"""

import torch
from torch import nn


class NestMLP(nn.Module):
    """两层嵌套块 + 一个额外的共享矩阵，用来演示参数收集。"""

    def __init__(self, num_inputs: int = 4, num_hiddens: int = 8, num_outputs: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_inputs, num_hiddens),
            nn.ReLU(),
            nn.Linear(num_hiddens, num_outputs),
        )
        # 第一版：把额外参数放进普通 list。PyTorch 不会注册它，
        # 所以 parameters() 里没有它，optimizer 也就拿不到它。
        self.shared = [nn.Parameter(torch.randn(num_outputs, num_outputs) * 0.1)]

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X) @ self.shared[0]
