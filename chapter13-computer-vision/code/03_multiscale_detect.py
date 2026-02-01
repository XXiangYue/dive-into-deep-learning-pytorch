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


def score_anchors(anchors, gt_boxes, rng, noise=0.01):
    """模拟检测头：分数 = 与最近 GT 的 IoU + 小噪声。

    真实检测器这一步是「分类 + 回归」，这里把它换成 IoU 是为了
    把「尺度」这个变量单独隔离出来，不然分不清是尺度的问题还是训练的问题。
    """
    ious = box_iou(anchors, gt_boxes)          # (n_anchor, n_gt)
    best = ious.max(axis=1)
    scores = np.clip(best + rng.normal(0.0, noise, size=best.shape), 0.0, 1.0)
    return scores, ious.argmax(axis=1)


def detect_one_scale(feat_hw, sizes, ratios, gt_boxes, rng,
                     score_thresh=0.5, nms_thresh=0.5):
    """单尺度检测：生成锚框 -> 打分 -> 阈值 -> NMS。"""
    anchors = make_anchors(feat_hw, sizes, ratios)
    scores, _ = score_anchors(anchors, gt_boxes, rng)
    idx = np.where(scores >= score_thresh)[0]
    if idx.size == 0:
        return np.zeros((0, 4)), np.zeros((0,))
    boxes, sc = anchors[idx], scores[idx]
    keep = nms(boxes, sc, nms_thresh)
    return boxes[keep], sc[keep]


def detect_multiscale(scales, gt_boxes, rng, score_thresh=0.5, nms_thresh=0.5,
                      global_nms=True):
    """多尺度检测：每个尺度单独 NMS，再合并（可选全局 NMS）。

    返回 (合并后的框, 分数, 每个尺度贡献的框数)。
    """
    all_boxes, all_scores, per_scale = [], [], []
    for feat_hw, sizes, ratios in scales:
        b, s = detect_one_scale(feat_hw, sizes, ratios, gt_boxes, rng,
                                score_thresh, nms_thresh)
        per_scale.append(len(b))
        if len(b):
            all_boxes.append(b)
            all_scores.append(s)
    boxes = np.concatenate(all_boxes) if all_boxes else np.zeros((0, 4))
    scores = np.concatenate(all_scores) if all_scores else np.zeros((0,))
    if global_nms and len(boxes):
        keep = nms(boxes, scores, nms_thresh)
        boxes, scores = boxes[keep], scores[keep]
    return boxes, scores, per_scale


def match_detections(boxes, scores, gt_boxes, iou_thresh=0.5):
    """按分数从高到低贪心匹配，返回 (tp 标记, 匹配到的 GT 下标或 -1)。

    每个 GT 只能被匹配一次 —— 这是 mAP 计算里最容易被忽略的一条：
    同一个物体检出的第二个框算 FP，不是 TP。
    """
    order = np.argsort(-scores)
    used = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(boxes), dtype=bool)
    matched = -np.ones(len(boxes), dtype=int)
    ious = box_iou(boxes, gt_boxes)
    for i in order:
        best, best_j = 0.0, -1
        for j in range(len(gt_boxes)):
            if used[j]:
                continue
            if ious[i, j] > best:
                best, best_j = ious[i, j], j
        if best >= iou_thresh and best_j >= 0:
            tp[i] = True
            used[best_j] = True
            matched[i] = best_j
    return tp, matched


def average_precision(tp):
    r"""全点插值 AP：$\mathrm{AP}=\sum_i (R_i-R_{i-1})\,P_i$。

    tp 已经按分数降序排列。用「全点插值」而不是 11 点插值，
    是因为后者在 recall 稀疏时会高估。
    """
    if len(tp) == 0:
        return 0.0
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(~tp)
    recalls = tp_cum / max(tp.sum(), 1)
    precisions = tp_cum / (tp_cum + fp_cum)
    # 让 precision 单调不增（右侧最大值），再对 recall 增量积分
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    ap = 0.0
    prev_r = 0.0
    for r, p in zip(recalls, precisions):
        ap += (r - prev_r) * p
        prev_r = r
    return float(ap)



if __name__ == "__main__":
    rng = np.random.default_rng(0)
    gt, names = make_example()

    # 三个尺度：细 -> 粗。sizes 是相对图像高度的比例
    scales = [
        ((24, 24), (0.10, 0.16), (0.5, 1.0, 2.0), "stride 4"),
        ((12, 12), (0.22, 0.35), (1.0,), "stride 8"),
        ((6, 6), (0.45,), (1.0,), "stride 16"),
    ]

    print("== 场景 ==")
    for n, b in zip(names, gt):
        print(f"  {n}: ({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})  "
              f"{b[2] - b[0]:.0f}x{b[3] - b[1]:.0f}")

    print("\n== 每个尺度单独看：能召回几个目标 ==")
    for feat, sizes, ratios, tag in scales:
        boxes, scores, _ = detect_multiscale(
            [(feat, sizes, ratios)], gt, rng, global_nms=True
        )
        tp, matched = match_detections(boxes, scores, gt)
        found = sorted({names[j] for j in matched if j >= 0})
        print(f"  {tag:9s} 锚框 {int(np.prod(feat)) * len(sizes) * len(ratios):5d} 个，"
              f"检出 {len(boxes):2d} 个框，命中 {len(found)}/4 -> {found}")

    print("\n== 合并多尺度（先各自 NMS，再全局 NMS）==")
    boxes, scores, per_scale = detect_multiscale([s[:3] for s in scales], gt, rng)
    tp, matched = match_detections(boxes, scores, gt)
    found = sorted({names[j] for j in matched if j >= 0})
    precision = tp.sum() / max(len(tp), 1)
    recall = len(found) / len(gt)
    print(f"  各尺度贡献的框数 = {per_scale}，合并后 {len(boxes)} 个")
    print(f"  命中 {len(found)}/4 -> {found}")
    print(f"  precision = {precision:.3f}, recall = {recall:.3f}, AP = {average_precision(tp):.3f}")

    print("\n== 不做全局 NMS 会怎样 ==")
    raw_boxes, raw_scores, _ = detect_multiscale(
        [s[:3] for s in scales], gt, rng, global_nms=False
    )
    print(f"  不做全局 NMS：{len(raw_boxes)} 个框；做全局 NMS：{len(boxes)} 个框")
    print("  多出来的都是跨尺度的重复检测（同一个物体在 2~3 个尺度上都被激活）")
