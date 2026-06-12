import os
from pathlib import Path
from typing import List, Tuple
import statistics

import torch
from PIL import Image

from train_frcnn_improved import get_model, TestTransforms


# =========================
# 設定
# =========================
ROOT = "."
WEIGHT_PATH = "faster_rcnn_ksdd2_improved.pth"   # 改成你的模型
SPLIT = "test"
IOU_THRESH = 0.4
SCORE_THRESH = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# 工具函式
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


def percentile(sorted_list, p):
    if not sorted_list:
        return None
    k = (len(sorted_list) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_list) - 1)
    if f == c:
        return sorted_list[f]
    d0 = sorted_list[f] * (c - k)
    d1 = sorted_list[c] * (k - f)
    return d0 + d1


def summarize(values, name):
    values = sorted(values)
    print(f"\n{name}")
    print("-" * 50)
    if not values:
        print("no data")
        return

    print(f"count   : {len(values)}")
    print(f"min     : {min(values):.2f}")
    print(f"max     : {max(values):.2f}")
    print(f"mean    : {statistics.mean(values):.2f}")
    print(f"median  : {statistics.median(values):.2f}")
    print(f"p25     : {percentile(values, 25):.2f}")
    print(f"p50     : {percentile(values, 50):.2f}")
    print(f"p75     : {percentile(values, 75):.2f}")
    print(f"p90     : {percentile(values, 90):.2f}")
    print(f"p95     : {percentile(values, 95):.2f}")


def box_stats(box):
    x0, y0, x1, y1 = box
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    area = w * h
    ratio = w / h if h > 0 else 0.0
    scale = area ** 0.5
    return w, h, area, ratio, scale


# =========================
# 主分析
# =========================
def main():
    root = Path(ROOT)
    img_dir = root / SPLIT / "image"
    label_dir = root / SPLIT / "label"

    model = get_model(num_classes=2)
    ckpt = torch.load(WEIGHT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.to(DEVICE)
    model.eval()

    tfm = TestTransforms()

    img_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    # 收集不同類型 box 的尺寸
    tp_gt_boxes = []
    fn_gt_boxes = []
    fp_pred_boxes = []

    for i, name in enumerate(img_files, 1):
        img_path = img_dir / name
        label_path = label_dir / f"{Path(name).stem}.txt"

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        gt_boxes = read_yolo_boxes(label_path, w, h)

        x, _ = tfm(img, {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64)})
        x = x.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = model(x)[0]

        pred_boxes = []
        pred_scores = []
        for b, s in zip(out["boxes"].detach().cpu().tolist(), out["scores"].detach().cpu().tolist()):
            if s >= SCORE_THRESH:
                pred_boxes.append(b)
                pred_scores.append(s)

        matched_gt = set()

        # 先處理 pred -> gt 配對
        for pb in pred_boxes:
            best_iou = 0.0
            best_j = -1
            for j, gb in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                cur = iou_xyxy(pb, gb)
                if cur > best_iou:
                    best_iou = cur
                    best_j = j

            if best_iou >= IOU_THRESH and best_j >= 0:
                matched_gt.add(best_j)
            else:
                fp_pred_boxes.append(pb)

        # 沒配到的 gt = FN
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                tp_gt_boxes.append(gb)
            else:
                fn_gt_boxes.append(gb)

        if i % 100 == 0 or i == len(img_files):
            print(f"[{i}/{len(img_files)}] processed")

    # 統計函式
    def collect_metrics(box_list):
        widths, heights, areas, ratios, scales = [], [], [], [], []
        for b in box_list:
            w, h, area, ratio, scale = box_stats(b)
            widths.append(w)
            heights.append(h)
            areas.append(area)
            ratios.append(ratio)
            scales.append(scale)
        return widths, heights, areas, ratios, scales

    print("\n" + "=" * 60)
    print("TP / FN / FP box size analysis")
    print("=" * 60)

    for group_name, box_list in [
        ("TP GT boxes", tp_gt_boxes),
        ("FN GT boxes", fn_gt_boxes),
        ("FP predicted boxes", fp_pred_boxes),
    ]:
        widths, heights, areas, ratios, scales = collect_metrics(box_list)

        print(f"\n\n##### {group_name} #####")
        summarize(widths, "width")
        summarize(heights, "height")
        summarize(areas, "area")
        summarize(ratios, "aspect ratio (w/h)")
        summarize(scales, "sqrt(area)")

    # 額外結論提示
    if fn_gt_boxes and tp_gt_boxes:
        fn_scales = sorted([box_stats(b)[4] for b in fn_gt_boxes])
        tp_scales = sorted([box_stats(b)[4] for b in tp_gt_boxes])

        print("\n" + "=" * 60)
        print("Quick comparison")
        print("=" * 60)
        print(f"FN sqrt(area) median = {statistics.median(fn_scales):.2f}")
        print(f"TP sqrt(area) median = {statistics.median(tp_scales):.2f}")

        if statistics.median(fn_scales) < statistics.median(tp_scales):
            print("=> FN tend to be smaller than TP.")
        else:
            print("=> FN are not necessarily smaller than TP; may be due to texture/contrast/background confusion.")

    print("\nDone.")


if __name__ == "__main__":
    main()