import os
import math
from typing import List, Tuple

import torch
from PIL import Image

from train_faster_rcnn import get_model, get_test_transform  # 依你的檔案調整 import

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(weight_path="faster_rcnn_ksdd2_improved.pth"):
    num_classes = 2  # background + defect
    model = get_model(num_classes)
    ckpt = torch.load(weight_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model


def yolo_label_to_boxes(label_path: str, img_w: int, img_h: int) -> List[List[float]]:
    """
    讀 YOLO 格式標註：class cx cy w h (皆為 0~1)
    回傳 [[x1, y1, x2, y2], ...]（絕對座標）
    """
    boxes = []
    if not os.path.exists(label_path):
        return boxes

    with open(label_path, "r") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            continue
        _, cx, cy, w, h = map(float, parts)
        cx *= img_w
        cy *= img_h
        w *= img_w
        h *= img_h
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        boxes.append([x1, y1, x2, y2])
    return boxes


def iou(box1, box2) -> float:
    """
    box: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, (box1[2] - box1[0])) * max(0.0, (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0])) * max(0.0, (box2[3] - box2[1]))

    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def match_boxes(pred_boxes, gt_boxes, iou_thresh=0.4) -> Tuple[int, int, int]:
    """
    greedy matching:
    - 每個 prediction 找還沒被配對的 gt 中 IoU 最大者
    - 若 IoU >= threshold -> TP
    - 否則 -> FP
    - 最後沒被配對到的 gt -> FN
    """
    tp = 0
    fp = 0
    matched_gt = set()

    for pb in pred_boxes:
        best_iou = 0.0
        best_j = -1
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            cur_iou = iou(pb, gb)
            if cur_iou > best_iou:
                best_iou = cur_iou
                best_j = j

        if best_iou >= iou_thresh and best_j >= 0:
            tp += 1
            matched_gt.add(best_j)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def evaluate(root=".", score_thresh=0.8, iou_thresh=0.4):
    test_img_dir = os.path.join(root, "test", "image")
    label_dir = os.path.join(root, "test", "label")

    img_names = sorted(
        [n for n in os.listdir(test_img_dir) if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    )
    total_imgs = len(img_names)
    print(f"Found {total_imgs} test images.")

    model = load_model(os.path.join(root, "faster_rcnn_ksdd2_improved.pth"))
    transform = get_test_transform()

    total_tp = total_fp = total_fn = 0

    for i, name in enumerate(img_names, 1):
        img_path = os.path.join(test_img_dir, name)
        stem, _ = os.path.splitext(name)
        label_path = os.path.join(label_dir, stem + ".txt")

        # 讀原始影像以取得寬高
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        gt_boxes = yolo_label_to_boxes(label_path, w, h)

        # 前處理 + inference
        t_img = transform(img).to(device).unsqueeze(0)
        with torch.no_grad():
            outputs = model(t_img)[0]

        boxes = outputs["boxes"].cpu()
        scores = outputs["scores"].cpu()

        # 過濾低分數框
        pred_boxes = [
            b.tolist()
            for b, s in zip(boxes, scores)
            if s.item() >= score_thresh
        ]

        tp, fp, fn = match_boxes(pred_boxes, gt_boxes, iou_thresh=iou_thresh)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        if i % 20 == 0 or i == total_imgs:
            print(
                f"[{i}/{total_imgs}]  累計 TP={total_tp}, FP={total_fp}, FN={total_fn}"
            )

    # 計算指標
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    print("\n=== Evaluation (IoU >= {:.2f}, score >= {:.2f}) ===".format(iou_thresh, score_thresh))
    print(f"TP = {total_tp}")
    print(f"FP = {total_fp}")
    print(f"FN = {total_fn}")
    print(f"Precision = {precision:.4f}")
    print(f"Recall    = {recall:.4f}")
    print(f"F1-score  = {f1:.4f}")


if __name__ == "__main__":
    # 視情況調 score_thresh
    evaluate(root=".", score_thresh=0.7, iou_thresh=0.4)
