"""第 6 章 6.5/6.6：汇聚层手写 + LeNet 在合成小图像上跑通。

合成数据的做法：每个类先抽一张随机"模板"图，样本 = 模板 + 噪声。
这样类别一定可分，如果 loss 不降，那就一定是网络或训练流程写错了。
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def pool2d(X, pool_size, mode="max"):
    """二维汇聚层，stride 固定等于 pool_size（LeNet 的用法）。"""
    ph, pw = pool_size
    out_h = X.shape[0] - ph + 1
    out_w = X.shape[1] - pw + 1
    Y = torch.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = X[i:i + ph, j:j + pw]
            Y[i, j] = window.max() if mode == "max" else window.mean()
    return Y


def make_synthetic(num=512, size=28, num_classes=10, noise=0.8, seed=0):
    """造类别可分的假图像，返回 (N,1,size,size) 与 (N,) 标签。"""
    g = torch.Generator().manual_seed(seed)
    templates = torch.randn(num_classes, 1, size, size, generator=g)
    labels = torch.randint(0, num_classes, (num,), generator=g)
    images = templates[labels] + noise * torch.randn(num, 1, size, size, generator=g)
    return TensorDataset(images, labels)


def make_loaders(batch_size=64, seed=0):
    """512 张里切 128 张做验证。"""
    ds = make_synthetic(seed=seed)
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [len(ds) - 128, 128], generator=torch.Generator().manual_seed(seed))
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            DataLoader(val_ds, batch_size=batch_size))


class LeNet(nn.Module):
    """LeNet-5 的 PyTorch 版：conv-pool-conv-pool-fc-fc-fc。

    输入 1x28x28 时尺寸走 28 -> 14 -> 10 -> 5，所以全连接层输入是 16*5*5=400。
    激活用 Sigmoid 以贴近原论文，第 7 章会换成 ReLU 做对比。
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5), nn.Sigmoid(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.Sigmoid(),
            nn.Linear(120, 84), nn.Sigmoid(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def count_params(net):
    """分开统计卷积层和全连接层的参数量，方便看"参数都在哪"。"""
    conv = sum(p.numel() for m in net.modules()
               if isinstance(m, nn.Conv2d) for p in m.parameters())
    total = sum(p.numel() for p in net.parameters())
    return conv, total - conv
