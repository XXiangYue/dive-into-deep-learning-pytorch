r"""第 13 章 计算机视觉：边界框、IoU 与 NMS 的手写实现。

坐标约定：本文件内部统一用**角点形式** ``(x1, y1, x2, y2)``，左上 + 右下。
书上和标注工具常用**中间形式** ``(cx, cy, w, h)``，两种形式的换算写在最前面，
因为后面 IoU、锚框、偏移量全都要在这两种形式之间来回切。

为什么先写这三个函数：目标检测的评估、后处理、标签分配全都建立在 IoU 之上，
而 NMS 又是唯一一个「几乎每个检测器都要跑、却在各框架里实现都不一样」的算子。
把它写一遍，比调一百次 `nms_threshold` 有用。
"""

import numpy as np

EPS = 1e-9


def box_corner_to_center(boxes):
    """``(x1, y1, x2, y2)`` -> ``(cx, cy, w, h)``，支持 (n, 4) 批输入。"""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], axis=-1)


def box_center_to_corner(boxes):
    """``(cx, cy, w, h)`` -> ``(x1, y1, x2, y2)``。"""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=-1)

def box_iou(boxes1, boxes2):
    r"""成对 IoU，返回形状 ``(len(boxes1), len(boxes2))``。

    $$\mathrm{IoU} = \frac{|\mathcal{A}\cap\mathcal{B}|}{|\mathcal{A}\cup\mathcal{B}|}$$

    两个细节：
    1. 交集宽高要 ``clip`` 到非负，否则两个不相交的框会算出「负面积」；
    2. 分母加 ``EPS``，否则两个零面积的退化框会除零。
    """
    # 广播成 (n, m, 2)：左上的 max 和右下的 min
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + EPS)
