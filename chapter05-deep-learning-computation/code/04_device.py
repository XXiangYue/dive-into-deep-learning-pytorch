"""设备无关的代码：同一段脚本在 CPU 和 GPU 上都能跑。

三条规则（见笔记 5.6）：设备只在一处决定、模型和数据必须同设备、存档用 map_location。
这个脚本把前两条做成工具函数，主流程里看不到任何 cuda 判断。

用法：python code/04_device.py
"""

import torch
from torch import nn


def get_device() -> torch.device:
    """全脚本唯一的设备决策点。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> dict:
    """收集设备信息，方便写进 run-log。"""
    info = {"device": str(device), "cuda_available": torch.cuda.is_available()}
    if device.type == "cuda":
        info["name"] = torch.cuda.get_device_name(device)
        info["memory_allocated"] = torch.cuda.memory_allocated(device)
    return info


class ToyNet(nn.Module):
    """4 -> 16 -> 2 的小网络，只用来验证设备迁移，不追求精度。"""

    def __init__(self, num_inputs: int = 4, num_hiddens: int = 16, num_outputs: int = 2):
        super().__init__()
        self.hidden = nn.Linear(num_inputs, num_hiddens)
        self.act = nn.ReLU()
        self.out = nn.Linear(num_hiddens, num_outputs)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.out(self.act(self.hidden(X)))


def train_steps(net: nn.Module, X: torch.Tensor, y: torch.Tensor,
                device: torch.device, steps: int = 5, lr: float = 0.1) -> list:
    """把模型和数据搬到 device 后跑几步，返回每步的损失。

    注意顺序：先 net.to(device)，再建优化器。
    反过来的话优化器状态还挂在旧设备上，第一步更新就会报设备不一致。
    """
    net = net.to(device)
    X, y = X.to(device), y.to(device)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(X), y)
        loss.backward()
        opt.step()
        losses.append(round(float(loss), 4))
    return losses


if __name__ == "__main__":
    torch.manual_seed(42)
    device = get_device()
    X = torch.randn(64, 4)
    y = torch.randint(0, 2, (64,))

    for key, value in describe_device(device).items():
        print(f"{key:>16}: {value}")

    net = ToyNet()
    losses = train_steps(net, X, y, device, steps=5, lr=0.1)
    print("每步损失:", losses)
    print("参数所在设备:", {p.device.type for p in net.parameters()})
    print("输入的设备:", X.device.type, "模型和数据同设备:", X.device == next(net.parameters()).device)

    # 演示三类常见的设备/形状错误，把报错当作知识点记下来
    print()
    try:
        net(torch.randn(8, 4).half())
    except RuntimeError as e:
        print("dtype 不匹配:", str(e).splitlines()[0])

    # 存档时不记设备，读的时候用 map_location 兜底
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    print("state_dict 已全部转回 cpu:", {v.device.type for v in state.values()})
