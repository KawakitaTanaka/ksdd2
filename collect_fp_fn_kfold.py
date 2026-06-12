import os
from pathlib import Path
from typing import List
from PIL import Image, ImageDraw, ImageFont

import torch
import torchvision.transforms as T

from train_frcnn_kfold import get_model  # 一定要用 k-fold 當時的模型定義


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_transform(img):
    return T.ToTensor()(img)


def yolo_label_to_boxes(label_path: str, img_w: int, img_h: int) -> List[List[float]]:
    boxes = []
    if not os.path.exists(label_path):
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 5:
                continue
            cls, cx, cy, w, h = map(float, parts)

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
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union = area1 + area2 - inter_area
    return 0.0 if union <= 0 else inter_area / union


def draw_boxes(img: Image.Image, pred_boxes, pred_scores, gt_boxes=None):
    out = img.copy()
    draw = ImageDraw.Draw(out)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except:
        font = ImageFont.load_default()

    if gt_boxes:
        for (x1, y1, x2, y2) in gt_boxes:
            draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
            draw.text((x1, max(0, y1 - 14)), "GT", fill="lime", font=font)

    for (b, s) in zip(pred_boxes, pred_scores):
        x1, y1, x2, y2 = b
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, max(0, y1 - 14)), f"{s:.2f}", fill="yellow", font=font)

    return out


def collect_fold(
    root=".",
    fold_id=2,
    score_thresh=0.5,
    iou_thresh=0.3,
):
    weight_path = os.path.join(root, f"runs_hard_kfold/fold_{fold_id}/best_model.pth")
    test_img_dir = os.path.join(root, "test", "image")
    label_dir = os.path.join(root, "test", "label")

    out_root = os.path.join(root, f"analysis_fold_{fold_id}")
    tp_dir = os.path.join(out_root, "tp")
    fp_dir = os.path.join(out_root, "fp")
    fn_dir = os.path.join(out_root, "fn")
    tn_dir = os.path.join(out_root, "tn")

    for d in [tp_dir, fp_dir, fn_dir, tn_dir]:
        os.makedirs(d, exist_ok=True)

    model = get_model(num_classes=2)
    ckpt = torch.load(weight_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt)
    model.to(DEVICE)
    model.eval()

    img_names = sorted([
        n for n in os.listdir(test_img_dir)
        if n.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    tp_list, fp_list, fn_list, tn_list = [], [], [], []
    total_tp = total_fp = total_fn = 0

    for i, name in enumerate(img_names, 1):
        img_path = os.path.join(test_img_dir, name)
        stem, _ = os.path.splitext(name)
        label_path = os.path.join(label_dir, stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        gt_boxes = yolo_label_to_boxes(label_path, w, h)

        t_img = test_transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(t_img)[0]

        boxes = outputs["boxes"].cpu().tolist()
        scores = outputs["scores"].cpu().tolist()

        pred_boxes = []
        pred_scores = []
        for b, s in zip(boxes, scores):
            if s >= score_thresh:
                pred_boxes.append(b)
                pred_scores.append(s)

        tp = 0
        fp = 0
        matched_gt = set()

        for pb in pred_boxes:
            best_iou = 0.0
            best_j = -1
            for j, gb in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                cur = iou(pb, gb)
                if cur > best_iou:
                    best_iou = cur
                    best_j = j
            if best_iou >= iou_thresh and best_j >= 0:
                tp += 1
                matched_gt.add(best_j)
            else:
                fp += 1

        fn = len(gt_boxes) - len(matched_gt)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        vis = draw_boxes(img, pred_boxes, pred_scores, gt_boxes)

        if len(gt_boxes) > 0:
            if tp > 0:
                tp_list.append(name)
                vis.save(os.path.join(tp_dir, name))
            else:
                fn_list.append(name)
                vis.save(os.path.join(fn_dir, name))
        else:
            if len(pred_boxes) > 0:
                fp_list.append(name)
                vis.save(os.path.join(fp_dir, name))
            else:
                tn_list.append(name)
                vis.save(os.path.join(tn_dir, name))

        if i % 50 == 0 or i == len(img_names):
            print(f"[{i}/{len(img_names)}] TP={total_tp} FP={total_fp} FN={total_fn}")

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    for fname, arr in [
        ("tp_images.txt", tp_list),
        ("fp_images.txt", fp_list),
        ("fn_images.txt", fn_list),
        ("tn_images.txt", tn_list),
    ]:
        with open(os.path.join(out_root, fname), "w", encoding="utf-8") as f:
            for x in arr:
                f.write(x + "\n")

    print("\n=== Box-level 統計 ===")
    print(f"TP = {total_tp}")
    print(f"FP = {total_fp}")
    print(f"FN = {total_fn}")
    print(f"Precision = {precision:.4f}")
    print(f"Recall    = {recall:.4f}")
    print(f"F1-score  = {f1:.4f}")

    print("\n=== Image-level 分類 ===")
    print(f"TP images = {len(tp_list)}")
    print(f"FP images = {len(fp_list)}")
    print(f"FN images = {len(fn_list)}")
    print(f"TN images = {len(tn_list)}")
    print(f"\n結果已輸出到: {out_root}")


if __name__ == "__main__":
    collect_fold(
        root=".",
        fold_id=3,      # 先分析最差的 fold_2
        score_thresh=0.8,
        iou_thresh=0.3,
    )