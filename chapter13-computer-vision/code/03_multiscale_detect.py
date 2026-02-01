r"""第 13 章：多尺度检测与简化 mAP。

没有训练、不下载数据：造一张 96x96 的合成场景，放 4 个大小差很多的目标，
把「检测头的输出」直接定义成锚框与 GT 的 IoU（再加一点噪声）。
这样就能专心验证三件和尺度有关的事：

1. 单个尺度只对自己的尺度敏感 —— 粗尺度对小目标几乎无能为力；
2. 多做几个尺度能显著抬高召回（代价是锚框数和计算量）；
3. 跨尺度合并**必须再跑一次全局 NMS**，否则同一个物体会被不同尺度重复检出。

注意这里**没有回归头**：预测框就是锚框本身。真实检测器还会回归偏移量，
所以定位精度会更好 —— 但「哪个尺度能看见哪个物体」这件事和回归无关，
这也是我敢用这么简陋的替代品的原因。
"""

import math

import numpy as np

IMG_HW = (96, 96)
EPS = 1e-9

# 场景里 4 个目标：小、中、大、细长
SCENE = {
    "小目标": [10.0, 10.0, 20.0, 20.0],
    "中目标": [40.0, 12.0, 64.0, 36.0],
    "大目标": [50.0, 50.0, 90.0, 86.0],
    "细长目标": [12.0, 70.0, 48.0, 80.0],
}


def make_example():
    """返回 (gt_boxes, gt_names)。"""
    names = list(SCENE)
    return np.array([SCENE[n] for n in names], dtype=float), names


def make_anchors(feat_hw, sizes, ratios, img_hw=IMG_HW):
    r"""紧凑版锚框生成：双重循环，可读性优先。

    和 02 号文件的向量化版本是同一套规则：$w=s\sqrt{r}$、$h=s/\sqrt{r}$、
    中心落在像素中心。特征图小的时候循环完全够用（最多几千个框）。
    """
    H, W = img_hw
    gh, gw = feat_hw
    boxes = []
    for i in range(gh):
        cy = (i + 0.5) * H / gh
        for j in range(gw):
            cx = (j + 0.5) * W / gw
            for s in sizes:
                for r in ratios:
                    w = s * math.sqrt(r) * H
                    h = s / math.sqrt(r) * H
                    boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.clip(np.array(boxes, dtype=float), 0.0, [W, H, W, H])


def box_iou(boxes1, boxes2):
    """成对 IoU。"""
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + EPS)


def nms(boxes, scores, iou_thresh=0.5):
    """贪心 NMS，返回保留下标。"""
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return np.array(keep, dtype=int)
