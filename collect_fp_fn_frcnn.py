import os
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont

from train_frcnn_improved import get_model, TestTransforms


# =========================
# 基本設定
# =========================
ROOT = "."
WEIGHT_PATH = "runs_kfold/fold_2/best_model.pth"   # 改成你的模型檔
SPLIT = "test"
IOU_THRESH = 0.4
SCORE_THRESH = 0.2   # 想降低 FN 可設低一點
OUT_DIR = "analysis_results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# 讀 YOLO label -> boxes
# =========================
def read_yolo_boxes(label_path: Path, img_w: int, img_h: int) -> List[List[float]]:
    boxes = []
    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                continue

            cls, xc, yc, bw, bh = map(float, parts)

            xc *= img_w
            yc *= img_h
            bw *= img_w
            bh *= img_h

            x0 = xc - bw / 2.0
            y0 = yc - bh / 2.0
            x1 = xc + bw / 2.0
            y1 = yc + bh / 2.0

            boxes.append([x0, y0, x1, y1])

    return boxes


# =========================
# IoU
# =========================
def iou_xyxy(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter

    return 0.0 if union <= 0 else inter / union


# =========================
# 判定 TP/FP/FN
# =========================
def greedy_match(pred_boxes, gt_boxes, iou_thresh=0.4) -> Tuple[int, int, int]:
    matched = set()
    tp = fp = 0

    for pb in pred_boxes:
        best_iou = 0.0
        best_j = -1

        for j, gb in enumerate(gt_boxes):
            if j in matched:
                continue
            cur = iou_xyxy(pb, gb)
            if cur > best_iou:
                best_iou = cur
                best_j = j

        if best_iou >= iou_thresh and best_j >= 0:
            tp += 1
            matched.add(best_j)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched)
    return tp, fp, fn


# =========================
# 畫框
# =========================
def draw_boxes(
    img: Image.Image,
    gt_boxes: List[List[float]],
    pred_boxes: List[List[float]],
    pred_scores: List[float],
):
    img_draw = img.copy()
    draw = ImageDraw.Draw(img_draw)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except:
        font = ImageFont.load_default()

    # GT = 綠色
    for box in gt_boxes:
        x0, y0, x1, y1 = box
        draw.rectangle([x0, y0, x1, y1], outline="lime", width=2)
        draw.text((x0, max(0, y0 - 14)), "GT", fill="lime", font=font)

    # Pred = 紅色
    for box, score in zip(pred_boxes, pred_scores):
        x0, y0, x1, y1 = box
        draw.rectangle([x0, y0, x1, y1], outline="red", width=2)
        draw.text((x0, max(0, y0 - 14)), f"{score:.2f}", fill="yellow", font=font)

    return img_draw


# =========================
# 主程式
# =========================
def main():
    root = Path(ROOT)
    img_dir = root / SPLIT / "image"
    label_dir = root / SPLIT / "label"
    out_root = root / OUT_DIR

    fp_dir = out_root / "fp"
    fn_dir = out_root / "fn"
    tp_dir = out_root / "tp"
    tn_dir = out_root / "tn"

    for d in [fp_dir, fn_dir, tp_dir, tn_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 載入模型
    model = get_model(num_classes=2)
    ckpt = torch.load(WEIGHT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.to(DEVICE)
    model.eval()

    transform = TestTransforms()

    img_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    fp_list, fn_list, tp_list, tn_list = [], [], [], []

    total_tp = total_fp = total_fn = 0

    for i, name in enumerate(img_files, 1):
        img_path = img_dir / name
        label_path = label_dir / f"{Path(name).stem}.txt"

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        gt_boxes = read_yolo_boxes(label_path, w, h)

        x, _ = transform(img, {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64)})
        x = x.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = model(x)[0]

        boxes = out["boxes"].detach().cpu().tolist()
        scores = out["scores"].detach().cpu().tolist()

        pred_boxes = []
        pred_scores = []
        for b, s in zip(boxes, scores):
            if s >= SCORE_THRESH:
                pred_boxes.append(b)
                pred_scores.append(s)

        tp, fp, fn = greedy_match(pred_boxes, gt_boxes, iou_thresh=IOU_THRESH)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        vis = draw_boxes(img, gt_boxes, pred_boxes, pred_scores)

        # 影像層級分類
        has_gt = len(gt_boxes) > 0
        has_pred = len(pred_boxes) > 0

        if has_gt and tp > 0:
            tp_list.append(name)
            vis.save(tp_dir / name)

        elif has_gt and tp == 0:
            fn_list.append(name)
            vis.save(fn_dir / name)

        elif (not has_gt) and has_pred:
            fp_list.append(name)
            vis.save(fp_dir / name)

        else:
            tn_list.append(name)
            vis.save(tn_dir / name)

        if i % 50 == 0 or i == len(img_files):
            print(f"[{i}/{len(img_files)}] TP={total_tp} FP={total_fp} FN={total_fn}")

    # 寫 txt 清單
    def save_list(path, names):
        with open(path, "w", encoding="utf-8") as f:
            for n in names:
                f.write(n + "\n")

    save_list(out_root / "fp_list.txt", fp_list)
    save_list(out_root / "fn_list.txt", fn_list)
    save_list(out_root / "tp_list.txt", tp_list)
    save_list(out_root / "tn_list.txt", tn_list)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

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
    main()