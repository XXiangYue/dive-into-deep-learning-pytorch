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


def init_normal(m: nn.Module) -> None:
    """把每个 Linear 的权重初始化成 N(0, 0.01)，偏置清零。"""
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.01)
        nn.init.zeros_(m.bias)


def init_xavier(m: nn.Module) -> None:
    """Xavier 初始化：方差 2/(fan_in+fan_out)。第 4 章推过这个式子。"""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


def show_params(net: nn.Module) -> None:
    """打印每个参数的名字、形状、是否可训练，最后汇总个数。"""
    total = 0
    for name, p in net.named_parameters():
        print(f"  {name:<16} {str(tuple(p.shape)):<12} "
              f"requires_grad={p.requires_grad} numel={p.numel()}")
        total += p.numel()
    print(f"  参数张量个数: {len(list(net.parameters()))}, 元素总数: {total}")
