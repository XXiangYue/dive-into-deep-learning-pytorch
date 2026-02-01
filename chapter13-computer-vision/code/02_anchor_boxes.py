r"""第 13 章：锚框（anchor）的生成、标注与偏移量。

输入一张特征图的尺寸，每个像素位置上放 $k$ 个锚框：

$$k = \underbrace{|S|}_{\text{sizes}} + \underbrace{|R|}_{\text{ratios}} - 1,$$

组合方式是「每个 size 配 ratios[0]」+「sizes[0] 配其余 ratio」，
这样既覆盖了所有 size 和所有 ratio，又不会多出重复的方框。

三个实现细节（都是我第一次写错的地方）：

1. **面积不变**：给定 size $s$ 和 ratio $r$，
   $$w = s\sqrt{r},\qquad h = s/\sqrt{r},$$
   于是 $wh = s^2$、$w/h = r$。如果直接把长宽都设成 $s$ 再乘比例，面积会随比例膨胀。
2. **归一化与宽高比**：我把 $s$ 当成「占图像高度的比例」，所以像素尺寸是 $h = s\cdot H$。
   如果数据集里 $H\ne W$，这里的换算不能省，否则 ratio=1 的框画出来是长方形。
3. **坐标裁剪**：锚框中心在图像边缘时会越界，训练时要 ``clip`` 到图像内，
   否则算 IoU 时会出现负的宽高。
"""

import numpy as np

EPS = 1e-9


def multibox_prior(feat_hw, sizes, ratios, img_hw, clip=True):
    r"""生成锚框，返回 ``(feat_h*feat_w*k, 4)`` 的像素坐标角点框。

    参数
    ----
    feat_hw : (H_f, W_f) 特征图大小，决定中心点个数
    sizes   : 每个锚框的 size（相对图像高度的比例）
    ratios  : 宽高比 $w/h$
    img_hw  : (H, W) 原图像素尺寸
    """
    in_h, in_w = feat_hw
    img_h, img_w = img_hw
    size_t = np.asarray(sizes, dtype=float)
    ratio_t = np.asarray(ratios, dtype=float)

    # 所有 (size, ratio) 组合：先 sizes × ratios[0]，再 sizes[0] × ratios[1:]
    w = np.concatenate([size_t * np.sqrt(ratio_t[0]), size_t[:1] * np.sqrt(ratio_t[1:])]) * img_h
    h = np.concatenate([size_t / np.sqrt(ratio_t[0]), size_t[:1] / np.sqrt(ratio_t[1:])]) * img_h

    # 中心点：特征图上第 (i, j) 个像素对应原图的像素中心
    center_y = (np.arange(in_h) + 0.5) * (img_h / in_h)
    center_x = (np.arange(in_w) + 0.5) * (img_w / in_w)
    grid_y, grid_x = np.meshgrid(center_y, center_x, indexing="ij")
    centers = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=-1)  # (H*W, 2)

    # 每个中心点 k 个框：centers 是 (H*W, 2)，offsets 是 (k, 4)，
    # 两者形状对不上，所以按 x1/y1/x2/y2 四个分量分别相加再拼起来。
    offsets = np.stack([-w / 2, -h / 2, w / 2, h / 2], axis=-1)          # (k, 4)
    boxes = np.stack(
        [
            centers[:, None, 0:1] + offsets[None, :, 0],
            centers[:, None, 1:2] + offsets[None, :, 1],
            centers[:, None, 0:1] + offsets[None, :, 2],
            centers[:, None, 1:2] + offsets[None, :, 3],
        ],
        axis=-1,
    ).reshape(-1, 4)

    if clip:
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0.0, img_w)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0.0, img_h)
    return boxes

def box_iou(boxes1, boxes2):
    """成对 IoU，返回 ``(len(boxes1), len(boxes2))``。

    与 01 号文件同一份逻辑。这里重写一遍是为了让每个文件都能单跑，
    真实项目里应该抽到公共模块。
    """
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + EPS)


def assign_anchor_to_bbox(anchors, gt_boxes, iou_thresh=0.5):
    r"""给每个锚框分配一个 GT（或背景 -1）。

    规则：取与该锚框 IoU 最大的 GT，若最大 IoU 仍小于阈值 → 背景。
    这里没有做「每个 GT 至少保留一个锚框」的兜底，
    也没有做 SSD 里的「先按阈值分正负、再按比例采样」——
    这两个都在后面的数据集构造里，不影响理解锚框本身。
    """
    ious = box_iou(anchors, gt_boxes)          # (n_anchor, n_gt)
    best_iou = ious.max(axis=1)
    best_gt = ious.argmax(axis=1)
    labels = np.where(best_iou >= iou_thresh, best_gt, -1)
    return labels, best_iou

def offset_boxes(anchors, assigned_gt):
    r"""锚框 -> GT 的偏移量（SSD 的回归目标）。

    $$t_x = \frac{g_x - a_x}{a_w},\quad t_y = \frac{g_y - a_y}{a_h},\quad
      t_w = \log\frac{g_w}{a_w},\quad t_h = \log\frac{g_h}{a_h}.$$

    为什么平移要除以 $a_w,a_h$：让偏移量与锚框大小无关，
    大框和小框共用一套回归头。
    为什么尺寸要对数：$g_w/a_w\in(0,+\infty)$，取对数后关于 1 对称，
    把「缩小一倍」和「放大一倍」变成 $-0.69$ 和 $+0.69$。
    """
    a = box_corner_to_center(anchors)
    g = box_corner_to_center(assigned_gt)
    tx = (g[:, 0] - a[:, 0]) / a[:, 2]
    ty = (g[:, 1] - a[:, 1]) / a[:, 3]
    tw = np.log(g[:, 2] / a[:, 2])
    th = np.log(g[:, 3] / a[:, 3])
    return np.stack([tx, ty, tw, th], axis=-1)


def offset_inverse(anchors, offsets):
    r"""偏移量 -> 预测框（推理时的解码），是 ``offset_boxes`` 的逆运算。

    $$\hat g_x = a_w t_x + a_x,\quad \hat g_w = a_w e^{t_w}.$$
    """
    a = box_corner_to_center(anchors)
    gx = offsets[:, 0] * a[:, 2] + a[:, 0]
    gy = offsets[:, 1] * a[:, 3] + a[:, 1]
    gw = np.exp(offsets[:, 2]) * a[:, 2]
    gh = np.exp(offsets[:, 3]) * a[:, 3]
    return box_center_to_corner(np.stack([gx, gy, gw, gh], axis=-1))


def box_corner_to_center(boxes):
    """``(x1, y1, x2, y2)`` -> ``(cx, cy, w, h)``。"""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], axis=-1)


def box_center_to_corner(boxes):
    """``(cx, cy, w, h)`` -> ``(x1, y1, x2, y2)``。"""
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=-1)

if __name__ == "__main__":
    img_hw = (240, 320)                       # 非正方形，正好验证宽高比换算
    sizes = (0.15, 0.3, 0.6)
    ratios = (0.5, 1.0, 2.0)

    anchors = multibox_prior((8, 8), sizes, ratios, img_hw)
    k = len(sizes) + len(ratios) - 1
    print(f"每个位置 k = {k}，锚框总数 = 64*{k} = {len(anchors)}")

    # 抽中间那个中心的 k 个框看形状：ratio 的定义应该能对上 w/h
    mid = (4 * 8 + 4) * k
    one_center = anchors[mid : mid + k]
    wh = one_center[:, 2:] - one_center[:, :2]
    print("中心点 (i=4, j=4) 的 (w, h, w/h, area)：")
    for (x1, y1, x2, y2), (w, h) in zip(one_center, wh):
        print(f"  w={w:6.1f} h={h:6.1f} ratio={w / h:5.2f} area={w * h:8.1f}")

    # 标注：两个 GT 框
    gt = np.array([[40.0, 60.0, 160.0, 180.0], [180.0, 50.0, 300.0, 150.0]])
    labels, best_iou = assign_anchor_to_bbox(anchors, gt, iou_thresh=0.4)
    n_pos = int((labels >= 0).sum())
    print(f"\n正样本 {n_pos} 个 / 负样本 {int((labels < 0).sum())} 个，"
          f"正样本比例 {n_pos / len(anchors) * 100:.2f}%")
    for gi in range(len(gt)):
        print(f"  GT{gi} 分到 {int((labels == gi).sum())} 个锚框")

    # 偏移量的往返一致性：这是回归头能不能用的前提
    pos_idx = np.where(labels >= 0)[0]
    assigned = gt[labels[pos_idx]]
    offs = offset_boxes(anchors[pos_idx], assigned)
    recovered = offset_inverse(anchors[pos_idx], offs)
    print(f"\n偏移量往返最大误差 = {np.abs(recovered - assigned).max():.2e}")
    print("前 3 个正样本的偏移量 (tx, ty, tw, th)：")
    print(np.round(offs[:3], 4))
