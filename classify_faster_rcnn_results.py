import os
import shutil
from typing import List, Tuple
from PIL import ImageDraw, ImageFont

import torch
from PIL import Image

from train_frcnn_improved import get_model, TestTransforms  # 用你自己的函式


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# === 讀 YOLO label 為 bbox（pixel 座標） ===
def yolo_label_to_boxes(label_path: str, img_w: int, img_h: int) -> List[List[float]]:
    boxes = []
    if not os.path.exists(label_path):
        return boxes

    with open(label_path, "r") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = map(float, parts)
        # YOLO normalized -> pixel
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


# === IoU ===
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
    if union <= 0:
        return 0.0
    return inter_area / union

def draw_boxes(img: Image.Image, pred_boxes, pred_scores, gt_boxes=None):
    """
    pred_boxes: List[[x1,y1,x2,y2]]
    pred_scores: List[float]
    gt_boxes: List[[x1,y1,x2,y2]] or None
    """
    out = img.copy()
    draw = ImageDraw.Draw(out)

    # 字型：如果找不到就用預設
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except:
        font = ImageFont.load_default()

    # GT (綠色)
    if gt_boxes:
        for (x1, y1, x2, y2) in gt_boxes:
            draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
            draw.text((x1, max(0, y1 - 14)), "GT", fill="lime", font=font)

    # Pred (紅色 + 分數)
    for (b, s) in zip(pred_boxes, pred_scores):
        x1, y1, x2, y2 = b
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, max(0, y1 - 14)), f"{s:.2f}", fill="red", font=font)

    return out

# 回傳：這張圖是否有「至少一個 TP」
def has_tp_for_image(pred_boxes, gt_boxes, iou_thresh=0.5) -> bool:
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return False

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
            return True  # 有至少一個 TP 即可
    return False


def classify_images(
    root=".",
    weight_path="faster_rcnn_ksdd2_improved.pth",
    score_thresh=0.9,
    iou_thresh=0.3,
):
    test_img_dir = os.path.join(root, "test", "image")
    label_dir = os.path.join(root, "test", "label")

    img_names = sorted(
        [n for n in os.listdir(test_img_dir)
         if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    )
    total_imgs = len(img_names)
    print(f"Found {total_imgs} test images.")

    # 載入模型
    model = get_model(num_classes=2)
    ckpt = torch.load(os.path.join(root, weight_path), map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    transform = TestTransforms()

    # 輸出資料夾
    out_root = os.path.join(root, "classified_test_vis_new2")
    tp_dir = os.path.join(out_root, "tp")
    fn_dir = os.path.join(out_root, "fn")
    fp_dir = os.path.join(out_root, "fp")
    tn_dir = os.path.join(out_root, "tn")

    for d in [tp_dir, fn_dir, fp_dir, tn_dir]:
        os.makedirs(d, exist_ok=True)

    tp_list, fn_list, fp_list, tn_list = [], [], [], []

    # 全體 TP/FP/FN 統計（for sanity check）
    total_tp = total_fp = total_fn = 0

    for i, name in enumerate(img_names, 1):
        img_path = os.path.join(test_img_dir, name)
        stem, _ = os.path.splitext(name)
        label_path = os.path.join(label_dir, stem + ".txt")

        # 讀圖與 GT
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        gt_boxes = yolo_label_to_boxes(label_path, w, h)

        # 推論
        dummy_target = {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }
        t_img, _ = transform(img, dummy_target)
        t_img = t_img.to(device).unsqueeze(0)

        with torch.no_grad():
            outputs = model(t_img)[0]

        boxes = outputs["boxes"].cpu()
        scores = outputs["scores"].cpu()
        pred_boxes = []
        pred_scores = []
        for b, s in zip(boxes, scores):
            sc = s.item()
            if sc >= score_thresh:
                pred_boxes.append(b.tolist())
                pred_scores.append(sc)

        # 先做 TP/FP/FN 數量（box-level）greedy matching
        # （跟之前 eval 程式的邏輯一致）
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

        # 再做「影像層級」分類
        if len(gt_boxes) > 0:
            # 這張圖是「有缺陷」的
            if tp > 0:
                # 至少一個 box 對到 → TP image
                tp_list.append(name)
                vis = draw_boxes(img, pred_boxes, pred_scores, gt_boxes=gt_boxes)
                vis.save(os.path.join(tp_dir, name))
            else:
                # 完全沒對到 → FN image
                fn_list.append(name)
                vis = draw_boxes(img, pred_boxes, pred_scores, gt_boxes=gt_boxes)
                vis.save(os.path.join(fn_dir, name))
        else:
            # 這張圖是「沒有缺陷」的
            if len(pred_boxes) > 0:
                # 卻畫出 box → FP image
                fp_list.append(name)
                vis = draw_boxes(img, pred_boxes, pred_scores, gt_boxes=None)
                vis.save(os.path.join(fp_dir, name))
            else:
                # 乖乖沒畫 → TN image
                tn_list.append(name)
                vis = draw_boxes(img, pred_boxes, pred_scores, gt_boxes=None)
                vis.save(os.path.join(tn_dir, name))

        if i % 20 == 0 or i == total_imgs:
            print(
                f"[{i}/{total_imgs}] box-level 累計 TP={total_tp}, FP={total_fp}, FN={total_fn}"
            )

    # 總體 precision/recall
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\n=== Box-level 統計 (for sanity check) ===")
    print(f"TP = {total_tp}")
    print(f"FP = {total_fp}")
    print(f"FN = {total_fn}")
    print(f"Precision = {precision:.4f}")
    print(f"Recall    = {recall:.4f}")
    print(f"F1-score  = {f1:.4f}")

    # 輸出檔名清單
    out_root_txt = out_root
    with open(os.path.join(out_root_txt, "tp_images.txt"), "w") as f:
        for n in tp_list:
            f.write(n + "\n")

    with open(os.path.join(out_root_txt, "fn_images.txt"), "w") as f:
        for n in fn_list:
            f.write(n + "\n")

    with open(os.path.join(out_root_txt, "fp_images.txt"), "w") as f:
        for n in fp_list:
            f.write(n + "\n")

    with open(os.path.join(out_root_txt, "tn_images.txt"), "w") as f:
        for n in tn_list:
            f.write(n + "\n")

    print("\n分類完成：")
    print(f"TP images: {len(tp_list)} -> {tp_dir}")
    print(f"FN images: {len(fn_list)} -> {fn_dir}")
    print(f"FP images: {len(fp_list)} -> {fp_dir}")
    print(f"TN images: {len(tn_list)} -> {tn_dir}")
    print(f"檔名清單寫在 {out_root_txt}/*.txt")


if __name__ == "__main__":
    # 這邊的門檻可以照你剛才那組：IoU >= 0.4, score >= 0.7
    classify_images(
        root=".",
        weight_path="faster_rcnn_ksdd2_improved.pth",
        score_thresh=0.95,
        iou_thresh=0.3,
    )
