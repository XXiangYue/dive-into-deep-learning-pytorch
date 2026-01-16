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


def train(name, lr, epochs=120, batch_size=64, seed=0):
    """返回 (最终 epoch 的平均训练 loss, 测试 acc, 耗时秒, 每个 epoch 的 loss)。"""
    X, y = make_data(seed=seed)
    n_train = 480
    loader = DataLoader(TensorDataset(X[:n_train], y[:n_train]),
                        batch_size=batch_size, shuffle=True)
    test_X, test_y = X[n_train:], y[n_train:]

    model = build_model(seed=seed)
    criterion = nn.CrossEntropyLoss()
    opt = OPTIMIZERS[name](model.parameters(), lr)

    history = []
    t0 = time.perf_counter()
    for _ in range(epochs):
        total, count = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            count += len(yb)
        history.append(total / count)
    seconds = time.perf_counter() - t0

    with torch.no_grad():
        acc = (model(test_X).argmax(1) == test_y).float().mean().item()
    return history[-1], acc, seconds, history


def sweep(lrs=(0.01, 0.05, 0.1, 0.3), epochs=120):
    """穷举 (优化器, 学习率)，返回 {(name, lr): acc} 与各自的 loss 曲线。"""
    acc_table, curves = {}, {}
    for name in OPTIMIZERS:
        for lr in lrs:
            loss, acc, sec, history = train(name, lr, epochs=epochs)
            acc_table[(name, lr)] = acc
            curves[(name, lr)] = history
            print(f"{name:9s} lr={lr:<5} loss={loss:.4f} test_acc={acc:.4f} {sec:.1f}s")
    return acc_table, curves


def plot_sweep(acc_table, lrs, path="out/lr_sweep.png"):
    """学习率-准确率折线：比表格更容易看出「敏感区」在哪。"""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for name in OPTIMIZERS:
        ys = [acc_table[(name, lr)] for lr in lrs]
        ax.plot(range(len(lrs)), ys, marker="o", label=name)
    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([str(lr) for lr in lrs])
    ax.set_xlabel("learning rate")
    ax.set_ylabel("test accuracy")
    ax.set_title("moons: lr sensitivity of five optimizers")
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path("out").mkdir(exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


if __name__ == "__main__":
    torch.manual_seed(0)
    lrs = (0.01, 0.05, 0.1, 0.3)
    acc_table, curves = sweep(lrs)
    print("\n最优学习率：")
    for name in OPTIMIZERS:
        best_lr = max(lrs, key=lambda lr: acc_table[(name, lr)])
        print(f"  {name:9s} best_lr={best_lr:<5} acc={acc_table[(name, best_lr)]:.4f}")
    print("图已保存到", plot_sweep(acc_table, lrs))
