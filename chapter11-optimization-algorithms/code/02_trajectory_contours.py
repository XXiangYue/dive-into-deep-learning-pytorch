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


def adam_rule(w, g, state, lr=0.45, betas=(0.9, 0.999), eps=1e-8):
    r"""Adam：$m,v$ 都做指数加权，再除以 $1-\beta^t$ 做偏差修正。

    没有偏差修正时前几步的 $m/\sqrt{v}$ 会被放大约 3.16 倍，
    轨迹在陡方向上会明显冲过头。
    """
    b1, b2 = betas
    t = state.get("t", 0) + 1
    m = b1 * state.get("m", np.zeros_like(w)) + (1 - b1) * g
    v = b2 * state.get("v", np.zeros_like(w)) + (1 - b2) * g * g
    state.update(t=t, m=m, v=v)
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps)


RULES = {
    "SGD": sgd_rule,
    "Momentum": momentum_rule,
    "AdaGrad": adagrad_rule,
    "RMSProp": rmsprop_rule,
    "Adam": adam_rule,
}


def run(rule, steps=STEPS, start=START, **kwargs):
    """跑一条轨迹，返回 (steps+1, 2) 的数组，第 0 行是起点。"""
    w = np.array(start, dtype=float)
    state = {}
    traj = [w.copy()]
    for _ in range(steps):
        w = rule(w, grad(w), state, **kwargs)
        traj.append(w.copy())
    return np.array(traj)
