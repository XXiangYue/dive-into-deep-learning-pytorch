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



class Adam(Optimizer):
    r"""Adam：一阶矩 $m$ + 二阶矩 $v$ + 偏差修正。

    $\hat m_t = m_t/(1-\beta_1^t)$，$\hat v_t = v_t/(1-\beta_2^t)$，
    $w \leftarrow w - \eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$。

    修正在 $t=1$ 时最明显：$m_1=(1-\beta_1)g_1$ 只有真实梯度的 1/10，
    $v_1$ 只有 1/1000，比值被放大 $\sqrt{1000}/10 \approx 3.16$ 倍。
    """

    def __init__(self, params, lr=0.01, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        self.t += 1
        with torch.no_grad():
            for p, m, v in zip(self.params, self.m, self.v):
                if p.grad is None:
                    continue
                m.mul_(self.b1).add_(p.grad, alpha=1 - self.b1)
                v.mul_(self.b2).addcmul_(p.grad, p.grad, value=1 - self.b2)
                m_hat = m / (1 - self.b1 ** self.t)
                v_hat = v / (1 - self.b2 ** self.t)
                p -= self.lr * m_hat / (v_hat.sqrt() + self.eps)



# 每个优化器给自己调过的学习率：它们的 eta 量纲本来就不同，
# 强行共用一个值得到的对比没有意义。
CONFIGS = [
    ("SGD", SGD, dict(lr=0.06)),
    ("Momentum", Momentum, dict(lr=0.012, beta=0.9)),
    ("AdaGrad", AdaGrad, dict(lr=2.0)),
    ("RMSProp", RMSProp, dict(lr=0.2, beta=0.9)),
    ("Adam", Adam, dict(lr=0.45)),
]

SNAPSHOT_AT = (10, 20, 40, 80)


def run(cls, steps=80, **kwargs):
    """跑一个优化器，返回 (最终点, 关键步上的 loss 列表, 轨迹)。"""
    w = init_w()
    opt = cls([w], **kwargs)
    traj = [w.detach().clone()]
    losses = []
    for it in range(1, steps + 1):
        opt.zero_grad()
        loss = loss_fn(w)
        loss.backward()
        opt.step()
        traj.append(w.detach().clone())
        if it in SNAPSHOT_AT:
            losses.append(loss_fn(w).item())
    return w.detach(), losses, torch.stack(traj)


def check_against_torch(steps=40, lr=0.45):
    """把自写 Adam 和 ``torch.optim.Adam`` 放在同一条轨迹上比。

    这是唯一能证明「实现对了」的检查：不一致时差 1e-1 量级，
    一致时差 1e-16 量级（float64），中间没有灰色地带。
    """
    mine = init_w()
    ref = init_w()
    opt_mine = Adam([mine], lr=lr)
    opt_ref = torch.optim.Adam([ref], lr=lr)
    for _ in range(steps):
        opt_mine.zero_grad()
        loss_fn(mine).backward()
        opt_mine.step()
        opt_ref.zero_grad()
        loss_fn(ref).backward()
        opt_ref.step()
    return (mine.detach() - ref.detach()).abs().max().item()


if __name__ == "__main__":
    print(f"起点 loss = {loss_fn(init_w()).item():.3f}, Q 特征值 = {torch.linalg.eigvalsh(Q).tolist()}")
    for name, cls, kw in CONFIGS:
        w, losses, traj = run(cls, **kw)
        snap = " ".join(f"{v:.3e}" for v in losses)
        print(f"{name:9s} loss@10/20/40/80 = {snap}  w={[round(x, 4) for x in w.tolist()]}")
    print(f"Adam vs torch.optim.Adam: max|dw| = {check_against_torch():.2e}")
