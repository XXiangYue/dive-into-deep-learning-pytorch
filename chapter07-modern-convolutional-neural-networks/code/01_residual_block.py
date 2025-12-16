"""第 7 章 7.6：手写残差块，并量化「有/没有残差」在深网络里梯度的差别。

不做完整训练（CPU 上太慢），只做一次前向 + 一次反向：
看第 1 层权重的梯度范数，以及主干输出的标准差。
梯度消失的典型症状就是这两者一起塌掉。
"""

import torch
from torch import nn


class Residual(nn.Module):
    """残差块 y = relu(bn2(conv2(bn1(conv1(x)))) + shortcut(x))。

    use_1x1conv=True 时用 1x1 卷积构造 shortcut 分支（论文里的 projection）。
    batchnorm=False 时退化成不带归一化的版本，方便和普通卷积堆叠对比。
    """

    def __init__(self, in_channels, out_channels, use_1x1conv=False,
                 strides=1, batchnorm=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               padding=1, stride=strides)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        if use_1x1conv:
            # 投影分支：1x1 只改通道数，分辨率的对齐交给 stride
            self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.conv3 = None
        if batchnorm:
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.bn2 = nn.BatchNorm2d(out_channels)
        else:
            self.bn1 = nn.Identity()
            self.bn2 = nn.Identity()

    def forward(self, X):
        Y = torch.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3 is not None:
            X = self.conv3(X)
        return torch.relu(Y + X)


def block(in_c, out_c, strides, use_residual, batchnorm):
    """一个 stage 单元：残差版是 Residual，普通版是两个裸卷积堆叠。"""
    if use_residual:
        return Residual(in_c, out_c, use_1x1conv=(strides != 1),
                        strides=strides, batchnorm=batchnorm)
    layers = [nn.Conv2d(in_c, out_c, 3, padding=1, stride=strides)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_c))
    layers.append(nn.ReLU(inplace=True))
    layers.append(nn.Conv2d(out_c, out_c, 3, padding=1))
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_c))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def make_net(num_blocks=18, use_residual=True, channels=16, batchnorm=True,
             num_classes=10):
    """堆 num_blocks 个 stage；第 0 个和正中间那个下采样并翻倍通道。

    输入固定 32x32，经过三次 stride=2 之后是 4x4，够小也不至于缩没。
    """
    trunk = [nn.Conv2d(1, channels, kernel_size=3, padding=1, stride=2),
             nn.ReLU(inplace=True)]
    in_c = channels
    for i in range(num_blocks):
        out_c, strides = in_c, 1
        if i in (0, num_blocks // 2):
            out_c, strides = in_c * 2, 2
        trunk.append(block(in_c, out_c, strides, use_residual, batchnorm))
        in_c = out_c
    head = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(in_c, num_classes)]
    return nn.Sequential(*trunk, *head)
