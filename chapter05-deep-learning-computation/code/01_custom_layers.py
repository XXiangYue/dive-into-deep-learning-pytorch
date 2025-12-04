"""自定义层：先写两个最小的层，再写容器和整块网络。

CenteredLayer 演示「无参数但有前向」的层；
MyLinear 演示「参数必须用 nn.Parameter 包装」；
MySequential 演示容器怎么写（关键在 add_module）；
MLPBlock 演示把一个网络拆成子模块组合。

用法：python code/01_custom_layers.py

2025-12-04 修订：第一版把 4 -> 8 -> 2 压在一个 forward 里用 F.linear 算，
数值完全正确，但 print(block) 只有一行、children() 是空的、没法按层初始化。
现在改成 hidden / act / out 三个子模块，结构、参数名、初始化粒度都回来了。
"""

import torch
from torch import nn
from torch.nn import functional as F


class CenteredLayer(nn.Module):
    """减去全局均值的层：没有参数，但仍然是一个块。

    注意 X.mean() 是对所有元素求均值；要按样本中心化得写
    X.mean(dim=1, keepdim=True)，两者在有批量的数据上完全不同。
    """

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
    """4 -> 8 -> 2，用子模块组合出来。

    和第一版的整块写法相比，参数总量一样（58），但：
    - print(block) 能看到三层；
    - children() 有 3 个，可以对每个 Linear 单独初始化；
    - state_dict 的键是 hidden.weight / out.weight，不再是 W1 / W2。
    """

    def __init__(self, num_inputs: int = 4, num_hiddens: int = 8, num_outputs: int = 2):
        super().__init__()
        self.hidden = nn.Linear(num_inputs, num_hiddens)
        self.act = nn.ReLU()
        self.out = nn.Linear(num_hiddens, num_outputs)
        # 子模块建好之后再统一初始化，apply 会深度优先遍历每一个
        self.apply(self.reset_parameters)

    @staticmethod
    def reset_parameters(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.1)
            nn.init.zeros_(m.bias)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.out(self.act(self.hidden(X)))


if __name__ == "__main__":
    torch.manual_seed(42)

    # 1) 无参层
    layer = CenteredLayer()
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    print("CenteredLayer:", [round(v, 4) for v in layer(x).tolist()])
    print("无参层的 parameters():", len(list(layer.parameters())))

    # 1b) 全局均值 vs 按样本均值：批量数据上差别很明显
    batch = torch.tensor([[1.0, 2.0], [3.0, 6.0]])
    print("全局中心化:\n", layer(batch))
    print("按样本中心化:\n", batch - batch.mean(dim=1, keepdim=True))

    # 2) 带参层：参数名、形状、输出形状
    linear = MyLinear(5, 3)
    print()
    print("MyLinear 参数:", [(n, tuple(p.shape)) for n, p in linear.named_parameters()])
    print("输出形状:", tuple(linear(torch.rand(2, 5)).shape))

    # 3) 自定义容器
    net = MySequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    print()
    print(net)
    print("输出形状:", tuple(net(torch.rand(3, 4)).shape))
    print("参数量:", sum(p.numel() for p in net.parameters()))

    # 4) 组合式整块网络：结构可见了
    block = MLPBlock()
    print()
    print(block)
    print("子模块:", [n for n, _ in block.named_children()])
    print("参数量:", sum(p.numel() for p in block.parameters()))
    print("hidden.weight std:", round(float(block.hidden.weight.detach().std()), 4))
    print("state_dict 的键:", list(block.state_dict().keys()))
    print("输出形状:", tuple(block(torch.rand(3, 4)).shape))
