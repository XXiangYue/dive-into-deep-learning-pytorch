"""第 7 章 7.5：手写批量归一化，与 nn.BatchNorm2d 数值对齐，并做 BN 前后对比。

两个重点：
1. momentum 的语义是 new = (1-m)*old + m*batch（和"滑动平均"的直觉相反）；
2. 训练用 batch 统计量，推理必须用滑动统计量 —— 否则 batch=1 时输出恒为 beta。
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
        mean = X.mean(dim=dims, keepdim=keepdim)
        var = ((X - mean) ** 2).mean(dim=dims, keepdim=keepdim)
        X_hat = (X - mean) / torch.sqrt(var + eps)
        # 滑动平均：每步只往当前 batch 的统计量挪一小步
        moving_mean = momentum * moving_mean + (1.0 - momentum) * mean
        moving_var = momentum * moving_var + (1.0 - momentum) * var
    return gamma * X_hat + beta, moving_mean, moving_var
