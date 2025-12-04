"""读写文件：state_dict 的语义，以及在内存里做一次存取往返。

要点：
1. state_dict 是「参数名 -> 张量」的有序字典，只含数值、不含结构；
2. 键名和 named_parameters() 完全一致，所以结构一改就会对不上；
3. 用 io.BytesIO 在内存里往返，不落盘也能验证读写逻辑。

用法：python code/03_state_dict_io.py
"""

import io

import torch
from torch import nn


def make_net(num_inputs: int = 4, num_hiddens: int = 8,
             num_outputs: int = 2, seed: int = 0) -> nn.Module:
    """建一个固定结构的网络，seed 不同则初始化不同。"""
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(num_inputs, num_hiddens), nn.ReLU(), nn.Linear(num_hiddens, num_outputs)
    )


def save_state(net: nn.Module) -> io.BytesIO:
    """把 state_dict 存进内存缓冲区，返回已定位到开头的 buffer。"""
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    buf.seek(0)          # 这一步很容易忘，忘了读出来就是空的
    return buf


def load_state(net: nn.Module, buf: io.BytesIO) -> nn.Module:
    """从缓冲区读 state_dict 并灌进 net。

    map_location='cpu' 是为了让「在有卡机器上存的存档」也能在没卡的机器上读。
    weights_only=True 只允许加载张量与基本类型，避免 pickle 执行任意代码。
    """
    state = torch.load(buf, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    return net
