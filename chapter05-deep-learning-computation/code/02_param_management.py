"""参数管理：nn.Module 怎么知道哪些是参数。

三个问题：
1. parameters() / named_parameters() 遍历的是什么；
2. 什么写法会让参数「消失」（第一版我就写错了）；
3. 初始化函数怎么只作用在特定层上。

用法：python code/02_param_management.py

2025-12-04 修订：第一版把额外参数放进普通 list（self.shared = [nn.Parameter(...)]），
Module.__setattr__ 不会注册它，于是 named_parameters() 里没有它、优化器拿不到它，
一个 step 之后数值一点没变（见 run-log）。改用 nn.ParameterList 之后正常。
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
        # 关键：ParameterList 会被注册，普通 list 不会。
        # 单元素的情况其实也可以直接写 self.shared = nn.Parameter(...)，
        # 用 ParameterList 是为了演示「多个参数放容器」的写法。
        self.shared = nn.ParameterList(
            [nn.Parameter(torch.randn(num_outputs, num_outputs) * 0.1)]
        )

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


if __name__ == "__main__":
    torch.manual_seed(42)

    net = NestMLP()
    print("=== NestMLP 的参数 ===")
    show_params(net)
    # 手算：4*8+8 + 8*2+2 + 2*2 = 40 + 18 + 4 = 62
    expected = 4 * 8 + 8 + 8 * 2 + 2 + 2 * 2
    actual = sum(p.numel() for p in net.parameters())
    print(f"  手算应有 {expected}，实际 {actual}，差 {expected - actual}\n")

    # 初始化：默认初始化的标准差 vs init_normal 之后
    w_before = net.net[0].weight.detach().clone()
    print("初始 std:", round(float(w_before.std()), 4))
    net.apply(init_normal)
    print("init_normal 之后 std:", round(float(net.net[0].weight.detach().std()), 4),
          "（期望 0.01）\n")

    # 关键验证：shared 到底有没有被优化器更新
    x = torch.randn(8, 4)
    target = torch.randn(8, 2)
    before = net.shared[0].detach().clone()
    loss = ((net(x) - target) ** 2).mean()
    loss.backward()
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    opt.step()
    after = net.shared[0].detach()
    print("shared 有没有变化:", not torch.equal(before, after),
          "（最大变化量", round(float((after - before).abs().max()), 6), "）\n")

    # 参数共享：同一个模块用两次，参数只存一份
    shared = nn.Linear(8, 8)
    shared_net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), shared,
                               nn.ReLU(), shared, nn.ReLU(), nn.Linear(8, 2))
    n_params = sum(p.numel() for p in shared_net.parameters())
    n_all = sum(p.numel() for p in shared_net.parameters(remove_duplicate=False))
    print("共享网络的参数量:", n_params, "（期望 40 + 72 + 18 = 130）")
    print("不去重时的参数量:", n_all, "（多算了 8×8 那一层）")
    print("第 2 层和第 4 层是同一个对象:", shared_net[2] is shared_net[4])
