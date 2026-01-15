"""在 moons 数据上对照五种优化器，并扫描学习率。

01/02 用的目标函数是确定的二次函数，梯度没有噪声，
看不出「批量、噪声、自适应步长」三者的相互作用。
这里换 600 个带噪声的二分类样本、批量 64，才有真实训练的味道。

没有 GPU 也能跑：两层 16 单元的 MLP，单次 120 epoch 约 2 秒。
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # 无显示环境下出图；必须在 import pyplot 之前调用

import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.datasets import make_moons
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

OPTIMIZERS = {
    "sgd": lambda p, lr: torch.optim.SGD(p, lr=lr),
    "momentum": lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9),
    "adagrad": lambda p, lr: torch.optim.Adagrad(p, lr=lr),
    "rmsprop": lambda p, lr: torch.optim.RMSprop(p, lr=lr),
    "adam": lambda p, lr: torch.optim.Adam(p, lr=lr),
}


def make_data(n_samples=600, noise=0.25, seed=0):
    """moons 二分类，按列标准化。前 480 条训练，后 120 条测试。"""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )


def build_model(hidden=16, seed=0):
    """2-16-16-2 的小 MLP。固定种子，保证五个优化器从同一个点出发。"""
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, 2),
    )
