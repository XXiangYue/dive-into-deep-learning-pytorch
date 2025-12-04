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
