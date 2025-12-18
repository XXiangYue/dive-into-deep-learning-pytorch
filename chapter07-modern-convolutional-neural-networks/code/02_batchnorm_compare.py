"""第 7 章 7.5：手写批量归一化，与 nn.BatchNorm2d 数值对齐，并做 BN 前后对比。

两个重点：
1. momentum 的语义是 new = (1-m)*old + m*batch（和"滑动平均"的直觉相反）；
2. 训练用 batch 统计量，推理必须用滑动统计量 —— 否则 batch=1 时输出恒为 beta。

返工记录：滑动统计量有两处和 nn 不一致，
一是 momentum 方向写反（running_mean 差 1.9e-02），
二是 running_var 忘了乘 m/(m-1) 的无偏修正（差约 3%）。
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def batch_norm(X, gamma, beta, moving_mean, moving_var, eps=1e-5,
               momentum=0.1, training=True):
    """X 形状 (N,C,H,W) 或 (N,F)；返回归一化结果与更新后的滑动统计量。"""
    if not training:
        # 推理：用累积的滑动统计量，这样单张图也能得到和训练一致的结果
        X_hat = (X - moving_mean) / torch.sqrt(moving_var + eps)
    else:
        assert X.dim() in (2, 4), "只处理全连接和卷积两种输入"
        dims = (0,) if X.dim() == 2 else (0, 2, 3)
        keepdim = X.dim() == 4
        n_elem = X.numel() // X.shape[1]     # 每个通道参与统计的元素个数
        mean = X.mean(dim=dims, keepdim=keepdim)
        var = ((X - mean) ** 2).mean(dim=dims, keepdim=keepdim)   # 有偏，用于归一化
        X_hat = (X - mean) / torch.sqrt(var + eps)
        # 滑动平均：new = (1 - momentum) * old + momentum * batch
        moving_mean = (1.0 - momentum) * moving_mean + momentum * mean.detach()
        # running_var 用无偏估计，这是 nn.BatchNorm 的约定，n_elem 小时差别很明显
        moving_var = ((1.0 - momentum) * moving_var
                      + momentum * var.detach() * n_elem / (n_elem - 1))
    return gamma * X_hat + beta, moving_mean, moving_var


class BatchNorm(nn.Module):
    """把 batch_norm 包成层；滑动统计量用 register_buffer 存，才会跟着 .to(device) 走。"""

    def __init__(self, num_features, num_dims):
        super().__init__()
        shape = (1, num_features) if num_dims == 2 else (1, num_features, 1, 1)
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))
        self.register_buffer("moving_mean", torch.zeros(shape))
        self.register_buffer("moving_var", torch.ones(shape))

    def forward(self, X):
        Y, self.moving_mean, self.moving_var = batch_norm(
            X, self.gamma, self.beta, self.moving_mean, self.moving_var,
            training=self.training)
        return Y


def compare_with_nn(seed=0, num_features=8, num_dims=4):
    """同输入、同 gamma/beta，返回手写版与 nn 版的输出/滑动统计量最大差别。"""
    g = torch.Generator().manual_seed(seed)
    shape = (2, num_features, 4, 4) if num_dims == 4 else (8, num_features)
    X = torch.randn(shape, generator=g)

    mine = BatchNorm(num_features, num_dims)
    ref = nn.BatchNorm2d(num_features) if num_dims == 4 else nn.BatchNorm1d(num_features)
    with torch.no_grad():
        mine.gamma.fill_(1.5)
        mine.beta.fill_(0.3)
        ref.weight.fill_(1.5)
        ref.bias.fill_(0.3)

    y_mine = mine(X)
    y_ref = ref(X)
    return ((y_mine - y_ref).abs().max().item(),
            (mine.moving_mean - ref.running_mean).abs().max().item(),
            (mine.moving_var - ref.running_var).abs().max().item())


def make_net(use_bn, num_classes=10):
    """8 个卷积层的普通深网；use_bn 控制每个卷积后面有没有归一化。

    故意做深（8 层）并对输入噪声不做归一化，这样不加 BN 时
    大学习率会明显震荡，BN 的作用才看得出来。
    """

    def norm(c):
        return nn.BatchNorm2d(c) if use_bn else nn.Identity()

    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), norm(16), nn.ReLU(inplace=True),
        nn.Conv2d(16, 16, 3, padding=1), norm(16), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), norm(32), nn.ReLU(inplace=True),
        nn.Conv2d(32, 32, 3, padding=1), norm(32), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), norm(64), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1), norm(64), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, num_classes),
    )


def make_data(num=384, size=28, num_classes=10, noise=1.0, seed=0):
    """10 个类的高斯模板 + 噪声，用来比较 BN 前后收敛速度。"""
    g = torch.Generator().manual_seed(seed)
    templates = torch.randn(num_classes, 1, size, size, generator=g)
    labels = torch.randint(0, num_classes, (num,), generator=g)
    images = templates[labels] + noise * torch.randn(num, 1, size, size, generator=g)
    return TensorDataset(images, labels)


def train_quick(net, epochs=4, lr=0.8, batch_size=64, seed=0):
    """固定种子的短训练，打印每个 epoch 的 loss/acc。"""
    torch.manual_seed(seed)
    loader = DataLoader(make_data(seed=seed), batch_size=batch_size, shuffle=True)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        net.train()
        total = correct = seen = 0
        for X, y in loader:
            opt.zero_grad()
            out = net(X)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            total += loss.item() * y.numel()
            correct += (out.argmax(dim=1) == y).sum().item()
            seen += y.numel()
        print(f"  epoch {epoch + 1}: loss {total / seen:.3f}, acc {correct / seen:.3f}")


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1) 手写 BN 与 nn.BatchNorm2d 对数值（卷积输入）
    d_out, d_mean, d_var = compare_with_nn(num_dims=4)
    print(f"4D 输入: 输出差 {d_out:.2e}  running_mean 差 {d_mean:.2e}  "
          f"running_var 差 {d_var:.2e}")

    # 2) 全连接输入也要能跑
    d_out2, d_mean2, d_var2 = compare_with_nn(num_dims=2)
    print(f"2D 输入: 输出差 {d_out2:.2e}  running_mean 差 {d_mean2:.2e}  "
          f"running_var 差 {d_var2:.2e}")

    # 3) 训练/推理模式的差别：batch=1 时训练模式归一化后恒为 0
    X1 = torch.randn((1, 4, 3, 3))
    bn = BatchNorm(4, 4)
    bn.train()
    print("训练模式 batch=1 输出绝对值最大:", bn(X1).abs().max().item())
    bn.eval()
    print("推理模式 batch=1 输出绝对值最大:", bn(X1).abs().max().item())

    # 4) BN 前后对比：同一个网络、同一个 lr
    for use_bn in (False, True):
        print("有 BN" if use_bn else "无 BN")
        train_quick(make_net(use_bn), epochs=4, lr=0.8)
