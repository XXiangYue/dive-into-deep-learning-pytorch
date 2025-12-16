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
