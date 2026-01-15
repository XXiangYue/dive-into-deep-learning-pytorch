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


def path_length(traj):
    """轨迹总长度：用来量化 momentum 的「绕路」程度。"""
    return float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))


def plot_trajectories(trajs, path="out/traj_contours.png"):
    """等高线 + 五条轨迹。等高线用对数间隔，否则远处的椭圆会挤成一团。"""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    xs = np.linspace(-10.5, 3.5, 240)
    ys = np.linspace(-9.5, 4.5, 240)
    X, Y = np.meshgrid(xs, ys)
    Z = 0.5 * (Q[0, 0] * X ** 2 + 2 * Q[0, 1] * X * Y + Q[1, 1] * Y ** 2)
    ax.contour(X, Y, Z, levels=np.logspace(-1, 2.2, 14), cmap="Greys", linewidths=0.6)
    for name, t in trajs.items():
        ax.plot(t[:, 0], t[:, 1], marker="o", markersize=2.2, linewidth=1.2, label=name)
        ax.plot(t[0, 0], t[0, 1], "k*", markersize=9)
    ax.set_xlabel("$w_0$")
    ax.set_ylabel("$w_1$")
    ax.set_title("optimizer trajectories on an ill-conditioned quadratic")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    Path("out").mkdir(exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


if __name__ == "__main__":
    configs = {
        "SGD": dict(lr=0.06),
        "Momentum": dict(lr=0.012, beta=0.9),
        "AdaGrad": dict(lr=2.0),
        "RMSProp": dict(lr=0.2, beta=0.9),
        "Adam": dict(lr=0.45),
    }
    trajs = {name: run(RULES[name], **kw) for name, kw in configs.items()}
    print(f"起点 loss = {f(START):.3f}，{STEPS} 步后：")
    for name, t in trajs.items():
        print(f"  {name:9s} w={np.round(t[-1], 4)} loss={f(t[-1]):.3e} 轨迹长度={path_length(t):.2f}")
    print("图已保存到", plot_trajectories(trajs))
