r"""在倾斜椭圆等高线上画五个优化器的轨迹（纯 numpy 版）。

为什么和第 01 个文件分开写：
1. 01 依赖 autograd，梯度是框架算的；这里用闭式梯度 $Q\mathbf{w}$，
   正好交叉验证 torch 版的更新式有没有写错；
2. 画图只需要 numpy + matplotlib，跑起来比 torch 轻。

目标函数 $f(\mathbf{w})=\frac12\mathbf{w}^\top Q\mathbf{w}$，
$Q=R\,\mathrm{diag}(1,12)\,R^\top$，$R$ 是 30 度旋转。
"""

import math
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

plt.switch_backend("Agg")   # 无显示环境也能出图

THETA = math.pi / 6
ROT = np.array([[math.cos(THETA), -math.sin(THETA)],
                [math.sin(THETA), math.cos(THETA)]])
Q = ROT @ np.diag([1.0, 12.0]) @ ROT.T

START = np.array([-9.0, -8.0])
STEPS = 80


def f(w):
    r"""$f(\mathbf{w}) = \tfrac12\mathbf{w}^\top Q\mathbf{w}$。"""
    return 0.5 * float(w @ Q @ w)


def grad(w):
    r"""$\nabla f(\mathbf{w}) = Q\mathbf{w}$（$Q$ 对称）。"""
    return Q @ w


def sgd_rule(w, g, state, lr=0.06):
    r"""无状态，$w \leftarrow w-\eta g$。"""
    return w - lr * g


def momentum_rule(w, g, state, lr=0.012, beta=0.9):
    r"""$v \leftarrow \beta v+g$，$w \leftarrow w-\eta v$。

    稳态 $v\approx g/(1-\beta)$，等效学习率被放大 $1/(1-\beta)$ 倍，
    所以这里的 lr 比 SGD 小一个量级是正常的。
    """
    v = state.get("v", np.zeros_like(w))
    v = beta * v + g
    state["v"] = v
    return w - lr * v


def adagrad_rule(w, g, state, lr=2.0, eps=1e-6):
    r"""$s \leftarrow s+g^2$，学习率被 $\sqrt{s}$ 单调压低。"""
    s = state.get("s", np.zeros_like(w)) + g * g
    state["s"] = s
    return w - lr * g / (np.sqrt(s) + eps)


def rmsprop_rule(w, g, state, lr=0.2, beta=0.9, eps=1e-6):
    r"""$s \leftarrow \beta s+(1-\beta)g^2$：只保留最近约 10 步的量级。"""
    s = beta * state.get("s", np.zeros_like(w)) + (1 - beta) * g * g
    state["s"] = s
    return w - lr * g / (np.sqrt(s) + eps)
