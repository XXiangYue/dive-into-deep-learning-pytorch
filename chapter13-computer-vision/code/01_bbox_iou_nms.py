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


def nms(boxes, scores, iou_thresh=0.5):
    r"""贪心 NMS：每轮取分数最高的框，把与它 IoU 超过阈值的框删掉。

    时间复杂度 $O(n^2)$（每轮算一次 IoU 向量），框多的时候是瓶颈。
    返回值是「保留顺序」的下标，不是按分数排序的。
    """
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        # 只留下 IoU <= 阈值的框，注意下标要跟着一起筛
        order = order[1:][ious <= iou_thresh]
    return np.array(keep, dtype=int)


def soft_nms(boxes, scores, sigma=0.5, score_thresh=0.3):
    r"""Soft-NMS：不直接删框，而是按 IoU 给分数打折后再参与排序。

    $$s_i \leftarrow s_i \cdot \exp\left(-\frac{\mathrm{IoU}^2}{\sigma}\right)$$

    好处是「两个真物体挨得很近」时不会硬删掉一个 —— 代价是阈值更难调，
    而且分数不再有概率含义（打折后的 0.45 不代表 45% 的置信度）。
    """
    scores = scores.astype(np.float64).copy()
    remaining = list(range(len(scores)))
    keep = []
    while remaining:
        arr = np.array(remaining, dtype=int)
        i = int(arr[np.argmax(scores[arr])])
        if scores[i] < score_thresh:
            break
        keep.append(i)
        remaining.remove(i)
        if not remaining:
            break
        rest = np.array(remaining, dtype=int)
        ious = box_iou(boxes[i : i + 1], boxes[rest])[0]
        scores[rest] *= np.exp(-(ious ** 2) / sigma)
    return np.array(keep, dtype=int), scores


def demo_boxes():
    """7 个框，重叠程度是刻意分档的（IoU 约 0.85 / 0.45 / 0.25 / 0.54）。

    - 0/1、2/3、4/5 是三组「真物体 + 重复检测」；
    - 6 号是**另一个真物体**，和 0 号靠得很近（IoU 0.54）——
      这是硬阈值 NMS 最容易误删的场景，也是 Soft-NMS 存在的理由。
    """
    return np.array(
        [
            [10.0, 10.0, 60.0, 60.0],      # 0: 真物体 A
            [12.0, 12.0, 58.0, 58.0],      # 1: A 的重复检测，IoU 0.846
            [100.0, 20.0, 160.0, 90.0],    # 2: 真物体 B
            [109.9, 31.6, 150.1, 78.4],    # 3: B 的重复检测，IoU 0.449
            [30.0, 120.0, 90.0, 180.0],    # 4: 真物体 C
            [45.0, 135.0, 75.0, 165.0],    # 5: C 的重复检测，IoU 0.250
            [25.0, 10.0, 75.0, 60.0],      # 6: 真物体 D，和 A 并排站着
        ]
    )


if __name__ == "__main__":
    boxes = demo_boxes()
    scores = np.array([0.95, 0.88, 0.92, 0.61, 0.75, 0.70, 0.80])

    print("== 格式换算自检 ==")
    corners = box_center_to_corner(box_corner_to_center(boxes))
    print(f"corner -> center -> corner 最大误差 = {np.abs(corners - boxes).max():.2e}")

    print("\n== 关键几对的 IoU ==")
    for i, j in ((0, 1), (2, 3), (4, 5), (0, 6)):
        iou = box_iou(boxes[i : i + 1], boxes[j : j + 1])[0, 0]
        print(f"  IoU(box{i}, box{j}) = {iou:.3f}")

    print("\n== NMS：阈值越松，保留越多 ==")
    for th in (0.3, 0.5, 0.7):
        keep = nms(boxes, scores, iou_thresh=th)
        print(f"  thresh={th}: 保留 {len(keep)} 个 -> {keep.tolist()}")

    print("\n== Soft-NMS（sigma=0.5, score_thresh=0.3）==")
    keep, decayed = soft_nms(boxes, scores)
    print(f"  保留 {len(keep)} 个 -> {keep.tolist()}")
    print(f"  打折后的分数 = {np.round(decayed, 3).tolist()}")
