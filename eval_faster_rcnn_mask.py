import os
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch

from train_faster_rcnn import get_model, get_test_transform  # 確認這兩個函式名字和你的一樣

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(weight_path="faster_rcnn_ksdd2.pth"):
    num_classes = 2  # background + defect
    model = get_model(num_classes)
    ckpt = torch.load(weight_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model


def mask_to_box(mask_dir: str, stem: str, thr: int = 128):
    """
    會依序嘗試：
    - {stem}.png
    - {stem}_GT.png
    來找 ground truth mask
    """
    cand_paths = [
        os.path.join(mask_dir, stem + ".png"),
        os.path.join(mask_dir, stem + "_GT.png"),
    ]

    mask_path = None
    for p in cand_paths:
        if os.path.exists(p):
            mask_path = p
            break

    if mask_path is None:
        return None  # 沒有 GT

    gt = Image.open(mask_path).convert("L")
    gt_np = np.array(gt)
    ys, xs = np.where(gt_np > thr)

    if len(xs) == 0 or len(ys) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    return [float(x1), float(y1), float(x2), float(y2)]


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


def match_boxes_single_gt(pred_boxes, gt_boxes, iou_thresh=0.5) -> Tuple[int, int, int]:
    """
    KSDD2 單塊缺陷版：
    - 每張圖的 gt_boxes 長度要嘛 0 (正常) 要嘛 1 (有缺陷)
    - pred_boxes 可以有 0~多個
    回傳該圖的 TP, FP, FN
    """
    if len(gt_boxes) == 0:
        # 沒有缺陷，所有預測都是偽陽性
        tp = 0
        fp = len(pred_boxes)
        fn = 0
        return tp, fp, fn

    # 有一個 gt box
    gt = gt_boxes[0]
    tp = 0
    fp = 0
    fn = 0

    if len(pred_boxes) == 0:
        # 有缺陷但沒預測到 -> 偽陰性
        tp = 0
        fp = 0
        fn = 1
        return tp, fp, fn

    # 找與 gt IoU 最大的那個 pred
    best_iou = 0.0
    best_idx = -1
    for i, pb in enumerate(pred_boxes):
        cur = iou(pb, gt)
        if cur > best_iou:
            best_iou = cur
            best_idx = i

    if best_iou >= iou_thresh:
        # 其中一個 pred 抓對了 -> 1 TP，其餘都是 FP
        tp = 1
        fp = len(pred_boxes) - 1
        fn = 0
    else:
        # 全部 pred 都對不到 -> 1 FN，全是 FP
        tp = 0
        fp = len(pred_boxes)
        fn = 1

    return tp, fp, fn


def evaluate_with_mask(root=".", score_thresh=0.5, iou_thresh=0.5):
    test_img_dir = os.path.join(root, "test", "image")
    gt_dir = os.path.join(root, "test", "ground_truth")

    img_names = sorted(
        [n for n in os.listdir(test_img_dir) if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    )
    total_imgs = len(img_names)
    print(f"Found {total_imgs} test images.")

    model = load_model(os.path.join(root, "faster_rcnn_ksdd2.pth"))
    transform = get_test_transform()

    total_tp = total_fp = total_fn = 0
    fp_images = []
    fn_images = []

    for i, name in enumerate(img_names, 1):
        img_path = os.path.join(test_img_dir, name)
        stem, _ = os.path.splitext(name)
        #gt_path = os.path.join(gt_dir, stem + ".png")
        gt_boxes = mask_to_box(gt_dir, stem)

        # 讀 gt mask -> 轉 bbox
        #gt_boxes = mask_to_box(gt_path)

        # 讀 image + 前處理 + 預測
        img = Image.open(img_path).convert("RGB")
        t_img = transform(img).to(device).unsqueeze(0)

        with torch.no_grad():
            outputs = model(t_img)[0]

        boxes = outputs["boxes"].cpu()
        scores = outputs["scores"].cpu()

        pred_boxes = [
            b.tolist()
            for b, s in zip(boxes, scores)
            if s.item() >= score_thresh
        ]

        tp, fp, fn = match_boxes_single_gt(pred_boxes, gt_boxes, iou_thresh=iou_thresh)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        # 記錄偽陽 / 偽陰是哪幾張
        if fp > 0:
            fp_images.append((name, fp))
        if fn > 0:
            fn_images.append(name)

        if i % 20 == 0 or i == total_imgs:
            print(
                f"[{i}/{total_imgs}] 累計 TP={total_tp}, FP={total_fp}, FN={total_fn}"
            )

    # 指標
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    print("\n=== Evaluation by mask (IoU >= {:.2f}, score >= {:.2f}) ===".format(
        iou_thresh, score_thresh
    ))
    print(f"TP = {total_tp}")
    print(f"FP = {total_fp}")
    print(f"FN = {total_fn}")
    print(f"Precision = {precision:.4f}")
    print(f"Recall    = {recall:.4f}")
    print(f"F1-score  = {f1:.4f}")

    # 輸出偽陽 / 偽陰清單
    with open("fp_list_mask.txt", "w") as f:
        for name, cnt in fp_images:
            f.write(f"{name}  FP_boxes={cnt}\n")

    with open("fn_list_mask.txt", "w") as f:
        for name in fn_images:
            f.write(f"{name}\n")

    print("\n已輸出：fp_list_mask.txt（偽陽性）")
    print("已輸出：fn_list_mask.txt（偽陰性）")


if __name__ == "__main__":
    # 這裡可以依需要調整 threshold
    evaluate_with_mask(root=".", score_thresh=0.5, iou_thresh=0.5)
