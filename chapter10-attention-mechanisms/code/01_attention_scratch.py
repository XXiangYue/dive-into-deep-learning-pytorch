"""第 10 章 10.1/10.2：注意力的三种写法 —— 核回归、加性打分、缩放点积。

核心一句话：注意力就是「按 query 和 key 的相似度对 value 做加权平均」。
这个文件从最朴素的核回归开始，一步步换成可学习的打分函数。
"""

import torch
from torch import nn


def nadaraya_watson(x_train, y_train, x_test, w=1.0):
    """非参数的注意力池化（Nadaraya-Watson 核回归）。

    alpha_i = softmax(-(x - x_i)^2 / (2w^2))，输出 f(x) = sum_i alpha_i * y_i。
    w 是带宽：越小越"只盯最近的点"，越大越接近全局平均。
    """
    dist = (x_test[:, None] - x_train[None, :]) ** 2 / (2 * w ** 2)
    alpha = (-dist).softmax(dim=1)
    return alpha @ y_train, alpha


class AttentionPooling(nn.Module):
    """把带宽 w 变成可学习参数的版本 —— 这是最简单的"参数化注意力"。"""

    def __init__(self, init_w=1.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([init_w]))

    def forward(self, x_train, y_train, x_test):
        return nadaraya_watson(x_train, y_train, x_test, self.w)
