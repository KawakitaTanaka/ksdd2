import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import torchvision
import torchvision.transforms as T

from ensemble_boxes import weighted_boxes_fusion
from torchvision.models import ResNet50_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Model: 必須跟 hard_example_kfold.py 一樣
# =========================
def get_model(num_classes=2):
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (96,), (128,)),
        aspect_ratios=((0.3, 0.5, 1.0, 2.0, 3.0),) * 5,
    )

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        rpn_anchor_generator=anchor_generator,
    )

    model.rpn.pre_nms_top_n_train = 4000
    model.rpn.pre_nms_top_n_test = 2000
    model.rpn.post_nms_top_n_train = 2000
    model.rpn.post_nms_top_n_test = 1000
    model.rpn.nms_thresh = 0.8
    model.roi_heads.detections_per_img = 300

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


# =========================
# Data helpers
# =========================
def load_gt_yolo(label_path, img_w, img_h):
    boxes = []
    if not os.path.exists(label_path):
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

            x0 = xc - bw / 2
            y0 = yc - bh / 2
            x1 = xc + bw / 2
            y1 = yc + bh / 2

            boxes.append([x0, y0, x1, y1])

    return boxes


def iou_xyxy(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter

    return 0.0 if union <= 0 else inter / union


def greedy_match(pred_boxes, gt_boxes, iou_thresh=0.3):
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
# Model loading
# =========================
def load_models(model_paths):
    models = []

    for p in model_paths:
        print(f"Loading model: {p}")
        model = get_model(num_classes=2)
        ckpt = torch.load(p, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ckpt)
        model.to(DEVICE)
        model.eval()
        models.append(model)

    return models


# =========================
# Ensemble inference
# =========================
@torch.no_grad()
def predict_ensemble_wbf(
    models,
    img_tensor,
    img_w,
    img_h,
    skip_box_thr=0.5,
    wbf_iou_thr=0.5,
    final_score_thr=0.6,
):
    boxes_list = []
    scores_list = []
    labels_list = []

    for model in models:
        out = model([img_tensor])[0]

        boxes = out["boxes"].detach().cpu().numpy()
        scores = out["scores"].detach().cpu().numpy()

        # 先過濾一次，減少低分垃圾框進 WBF
        keep = scores >= skip_box_thr
        boxes = boxes[keep]
        scores = scores[keep]

        if len(boxes) == 0:
            boxes_list.append([])
            scores_list.append([])
            labels_list.append([])
            continue

        # WBF 需要 normalized boxes
        boxes_norm = boxes.copy()
        boxes_norm[:, [0, 2]] /= img_w
        boxes_norm[:, [1, 3]] /= img_h

        boxes_norm = np.clip(boxes_norm, 0.0, 1.0)

        boxes_list.append(boxes_norm.tolist())
        scores_list.append(scores.tolist())
        labels_list.append([1] * len(boxes_norm))

    if all(len(b) == 0 for b in boxes_list):
        return [], []

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        iou_thr=wbf_iou_thr,
        skip_box_thr=skip_box_thr,
    )

    fused_boxes = np.array(fused_boxes)
    fused_scores = np.array(fused_scores)

    if len(fused_boxes) == 0:
        return [], []

    # WBF 後再做 final threshold，這是之前缺的關鍵
    keep = fused_scores >= final_score_thr
    fused_boxes = fused_boxes[keep]
    fused_scores = fused_scores[keep]

    if len(fused_boxes) == 0:
        return [], []

    # normalized -> pixel
    fused_boxes[:, [0, 2]] *= img_w
    fused_boxes[:, [1, 3]] *= img_h

    return fused_boxes.tolist(), fused_scores.tolist()


def evaluate_once(
    models,
    test_img_dir="./test/image",
    test_label_dir="./test/label",
    skip_box_thr=0.5,
    wbf_iou_thr=0.5,
    final_score_thr=0.6,
    eval_iou_thr=0.3,
):
    transform = T.ToTensor()

    img_files = sorted([
        f for f in os.listdir(test_img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    total_tp = total_fp = total_fn = 0

    for i, name in enumerate(img_files, 1):
        img_path = Path(test_img_dir) / name
        label_path = Path(test_label_dir) / (Path(name).stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size

        img_tensor = transform(img).to(DEVICE)

        gt_boxes = load_gt_yolo(label_path, img_w, img_h)

        pred_boxes, pred_scores = predict_ensemble_wbf(
            models=models,
            img_tensor=img_tensor,
            img_w=img_w,
            img_h=img_h,
            skip_box_thr=skip_box_thr,
            wbf_iou_thr=wbf_iou_thr,
            final_score_thr=final_score_thr,
        )

        tp, fp, fn = greedy_match(
            pred_boxes,
            gt_boxes,
            iou_thresh=eval_iou_thr
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "skip_box_thr": skip_box_thr,
        "wbf_iou_thr": wbf_iou_thr,
        "final_score_thr": final_score_thr,
        "eval_iou_thr": eval_iou_thr,
    }


def main():
    model_paths = [
        "runs_hard_kfold/fold_1/best_model.pth",
        "runs_hard_kfold/fold_2/best_model.pth",
        "runs_hard_kfold/fold_3/best_model.pth",
        "runs_hard_kfold/fold_4/best_model.pth",
        "runs_hard_kfold/fold_5/best_model.pth",
    ]

    models = load_models(model_paths)

    # 你可以先掃這幾組
    skip_box_thrs = [0.7]
    final_score_thrs = [0.7]
    wbf_iou_thrs = [0.3]

    best = None
    results = []

    print("\n========== Threshold Sweep ==========")

    for skip_thr in skip_box_thrs:
        for final_thr in final_score_thrs:
            # final threshold 不要低於 skip threshold 太多，避免邏輯混亂
            if final_thr < skip_thr:
                continue

            for wbf_iou in wbf_iou_thrs:
                res = evaluate_once(
                    models=models,
                    test_img_dir="./test/image",
                    test_label_dir="./test/label",
                    skip_box_thr=skip_thr,
                    wbf_iou_thr=wbf_iou,
                    final_score_thr=final_thr,
                    eval_iou_thr=0.25,
                )

                results.append(res)

                print(
                    f"skip={skip_thr:.2f}, final={final_thr:.2f}, wbf_iou={wbf_iou:.2f} | "
                    f"TP={res['tp']} FP={res['fp']} FN={res['fn']} "
                    f"P={res['precision']:.4f} R={res['recall']:.4f} F1={res['f1']:.4f}"
                )

                if best is None or res["f1"] > best["f1"]:
                    best = res

    print("\n========== Best Ensemble Result ==========")
    print(
        f"skip_box_thr = {best['skip_box_thr']}\n"
        f"final_score_thr = {best['final_score_thr']}\n"
        f"wbf_iou_thr = {best['wbf_iou_thr']}\n"
        f"eval_iou_thr = {best['eval_iou_thr']}\n"
        f"TP = {best['tp']}\n"
        f"FP = {best['fp']}\n"
        f"FN = {best['fn']}\n"
        f"Precision = {best['precision']:.4f}\n"
        f"Recall    = {best['recall']:.4f}\n"
        f"F1-score  = {best['f1']:.4f}"
    )

    # 存結果
    with open("ensemble_sweep_results.txt", "w", encoding="utf-8") as f:
        for res in results:
            f.write(
                f"skip={res['skip_box_thr']}, "
                f"final={res['final_score_thr']}, "
                f"wbf_iou={res['wbf_iou_thr']}, "
                f"eval_iou={res['eval_iou_thr']}, "
                f"TP={res['tp']}, FP={res['fp']}, FN={res['fn']}, "
                f"P={res['precision']:.4f}, "
                f"R={res['recall']:.4f}, "
                f"F1={res['f1']:.4f}\n"
            )

        f.write("\nBEST:\n")
        f.write(str(best) + "\n")


if __name__ == "__main__":
    main()
