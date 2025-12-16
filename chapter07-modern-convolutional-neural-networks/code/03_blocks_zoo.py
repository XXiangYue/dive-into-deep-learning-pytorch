"""第 7 章 7.2/7.3：把 VGG 块、NiN 块、Inception 块、稠密块各写一遍。

不训练，只做前向 + 参数统计 —— 这一章的结构看参数量分布比看代码更能说明问题。
"""

import torch
from torch import nn


def vgg_block(num_convs, in_channels, out_channels):
    """VGG 块：num_convs 个 3x3 卷积（尺寸不变）+ 一个 2x2 最大池化。"""
    layers = []
    for _ in range(num_convs):
        layers += [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                   nn.ReLU(inplace=True)]
        in_channels = out_channels
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


def nin_block(in_channels, out_channels, kernel_size, padding=0):
    """NiN 块：1x1 -> kxk -> 1x1；两侧的 1x1 只管通道，中间那层才看邻域。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size,
                  padding=padding),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=1),
        nn.ReLU(inplace=True),
    )


class Inception(nn.Module):
    """GoogLeNet 的 Inception 块：四条并行分支，最后沿通道拼接。

    c1: 1x1 分支输出通道；
    c2: (1x1 压缩通道, 3x3 输出通道)；
    c3: (1x1 压缩通道, 5x5 输出通道)；
    c4: 3x3 池化后的 1x1 输出通道。
    """

    def __init__(self, in_channels, c1, c2, c3, c4):
        super().__init__()
        self.p1 = nn.Conv2d(in_channels, c1, kernel_size=1)
        self.p2 = nn.Sequential(
            nn.Conv2d(in_channels, c2[0], kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(c2[0], c2[1], kernel_size=3, padding=1))
        self.p3 = nn.Sequential(
            nn.Conv2d(in_channels, c3[0], kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(c3[0], c3[1], kernel_size=5, padding=2))
        self.p4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, c4, kernel_size=1))

    def forward(self, x):
        return torch.cat([torch.relu(self.p1(x)), torch.relu(self.p2(x)),
                          torch.relu(self.p3(x)), torch.relu(self.p4(x))], dim=1)


def conv_block(in_channels, num_channels):
    """稠密块里的一层：BN-ReLU-1x1 压到 4k，再 BN-ReLU-3x3 产出 k 个通道。"""
    return nn.Sequential(
        nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels, 4 * num_channels, kernel_size=1),
        nn.BatchNorm2d(4 * num_channels), nn.ReLU(inplace=True),
        nn.Conv2d(4 * num_channels, num_channels, kernel_size=3, padding=1),
    )


class DenseBlock(nn.Module):
    """稠密块：每层的输出拼到输入后面，通道数按 growth rate 线性增长。"""

    def __init__(self, num_convs, in_channels, num_channels):
        super().__init__()
        self.net = nn.ModuleList([
            conv_block(in_channels + i * num_channels, num_channels)
            for i in range(num_convs)
        ])

    def forward(self, x):
        for blk in self.net:
            x = torch.cat((x, blk(x)), dim=1)   # 拼接，不是相加
        return x


def transition_block(in_channels, out_channels):
    """过渡层：1x1 卷积压通道 + 2x2 平均池化减半分辨率。"""
    return nn.Sequential(
        nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True),
        nn.Conv2d(in_channels, out_channels, kernel_size=1),
        nn.AvgPool2d(kernel_size=2, stride=2),
    )


def count_params(module):
    """只统计 Parameter（含 BN 的 gamma/beta），不含 buffer。"""
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)

    X = torch.randn((1, 1, 64, 64))
    blk = vgg_block(2, 1, 8)
    print(f"VGG 块(2 convs, 1->8): {tuple(X.shape)} -> {tuple(blk(X).shape)}  "
          f"参数 {count_params(blk)}")

    Xn = torch.randn((1, 3, 32, 32))
    nb = nin_block(3, 8, kernel_size=5)
    print(f"NiN 块(3->8, k=5):     {tuple(Xn.shape)} -> {tuple(nb(Xn).shape)}  "
          f"参数 {count_params(nb)}")

    inc = Inception(16, 24, (16, 24), (4, 8), 8)
    Xi = torch.randn((1, 16, 16, 16))
    print(f"Inception(16->64):     {tuple(Xi.shape)} -> {tuple(inc(Xi).shape)}  "
          f"参数 {count_params(inc)}")

    db = DenseBlock(4, 3, 8)
    Xd = torch.randn((1, 3, 8, 8))
    print(f"稠密块(4 层, k=8):     {tuple(Xd.shape)} -> {tuple(db(Xd).shape)}  "
          f"参数 {count_params(db)}")

    tb = transition_block(35, 16)
    print(f"过渡层(35->16):        {tuple(Xd.shape)} -> {tuple(tb(db(Xd)).shape)}  "
          f"参数 {count_params(tb)}")

    # 参数效率对比：同样感受野 5，两个 3x3 vs 一个 5x5
    print("感受野 5 的两种实现: 两个 3x3 =", 2 * 3 * 3,
          "参数/通道对; 一个 5x5 =", 5 * 5)
