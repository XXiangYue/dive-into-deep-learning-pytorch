"""第 11 章 优化算法：五个一阶优化器的从零实现。

设计原则
--------
1. 只用参数张量的 ``.grad``，不调用 ``torch.optim``，更新式保持白盒；
2. 接口与 PyTorch 对齐：每个优化器只有 ``step()`` / ``zero_grad()``；
3. 状态变量（动量 v、平方梯度 s、一阶矩 m）都显式存成张量列表，
   训练途中可以直接打印出来看它们怎么变。

目标函数是旋转过的病态二次函数，条件数 12，CPU 上 80 步是毫秒级。
"""

import math

import torch


def make_quadratic(kappa=12.0, theta=math.pi / 6):
    r"""构造旋转的二次型矩阵 $Q = R\,\mathrm{diag}(1,\kappa)\,R^\top$。

    旋转这一步不能省。如果 $Q$ 是对角阵，等高线就是正向椭圆，
    动量法「抵消 zigzag」的效果在图上完全看不出来。
    """
    c, s = math.cos(theta), math.sin(theta)
    rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    diag = torch.diag(torch.tensor([1.0, kappa], dtype=torch.float64))
    return rot @ diag @ rot.T


Q = make_quadratic()


def loss_fn(w):
    r"""$f(\mathbf{w}) = \tfrac12 \mathbf{w}^\top Q \mathbf{w}$，返回 0 维张量。"""
    return 0.5 * (w @ Q @ w)


def init_w():
    """固定起点，保证五个优化器的轨迹可以叠在同一张图上比较。"""
    return torch.tensor([-9.0, -8.0], dtype=torch.float64, requires_grad=True)


class Optimizer:
    """公共基类：持有参数列表，负责清梯度。"""

    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    r"""$w \leftarrow w - \eta g$：没有状态，因此对学习率最敏感。"""

    def step(self):
        with torch.no_grad():
            for p in self.params:
                if p.grad is not None:
                    p -= self.lr * p.grad


class Momentum(Optimizer):
    r"""动量法：$v \leftarrow \beta v + g$，$w \leftarrow w - \eta v$。

    这里累积的是**梯度本身**，不是 $\beta v + (1-\beta)g$。
    两种写法只差一个 $1/(1-\beta)$ 的尺度：稳态下 $v \approx g/(1-\beta)$，
    所以本实现的等效学习率是 $\eta/(1-\beta)$。$\beta=0.9$ 时等效 $\eta$ 放大 10 倍，
    沿用 SGD 的 $\eta$ 会直接过冲 —— 我第一次就是这么翻车的。
    """

    def __init__(self, params, lr=0.01, beta=0.9):
        super().__init__(params, lr)
        self.beta = beta
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        with torch.no_grad():
            for p, v in zip(self.params, self.v):
                if p.grad is None:
                    continue
                v.mul_(self.beta).add_(p.grad)   # 原地操作，省一次张量分配
                p -= self.lr * v


class AdaGrad(Optimizer):
    r"""$s \leftarrow s + g^2$，$w \leftarrow w - \eta g/(\sqrt{s}+\epsilon)$。

    $s$ 只增不减，有效学习率 $\eta/\sqrt{s}$ 单调下降。
    凸问题上 regret 有界很漂亮，但深网络里跑几百步后就走不动了 ——
    这个缺点不是调参能救的，只能换 RMSProp。
    """

    def __init__(self, params, lr=0.2, eps=1e-6):
        super().__init__(params, lr)
        self.eps = eps
        self.s = [torch.zeros_like(p) for p in self.params]

    def step(self):
        with torch.no_grad():
            for p, s in zip(self.params, self.s):
                if p.grad is None:
                    continue
                s.addcmul_(p.grad, p.grad, value=1.0)   # s += g * g
                p -= self.lr / (s.sqrt() + self.eps) * p.grad


class RMSProp(Optimizer):
    r"""$s \leftarrow \beta s + (1-\beta) g^2$，其余同 AdaGrad。

    $\epsilon$ 放在根号**外面**，与 ``torch.optim.RMSprop`` 一致。
    d2l 书上写的是 $\sqrt{s+\epsilon}$；$\epsilon$ 很小时两者等价，
    但把 $\epsilon$ 调大会得到完全不同的有效学习率，我对齐时踩过这个坑。
    """

    def __init__(self, params, lr=0.01, beta=0.9, eps=1e-6):
        super().__init__(params, lr)
        self.beta = beta
        self.eps = eps
        self.s = [torch.zeros_like(p) for p in self.params]

    def step(self):
        with torch.no_grad():
            for p, s in zip(self.params, self.s):
                if p.grad is None:
                    continue
                s.mul_(self.beta).addcmul_(p.grad, p.grad, value=1.0 - self.beta)
                p -= self.lr / (s.sqrt() + self.eps) * p.grad
