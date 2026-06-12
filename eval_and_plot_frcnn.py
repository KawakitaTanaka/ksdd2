import os
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

from torchmetrics.detection.mean_ap import MeanAveragePrecision
from train_faster_rcnn import get_model, get_test_transform

# ====== 你資料夾結構（照你現在的） ======
ROOT = "."
TEST_IMG_DIR = os.path.join(ROOT, "test", "image")
TEST_LABEL_DIR = os.path.join(ROOT, "test", "label")
WEIGHT_PATH = os.path.join(ROOT, "faster_rcnn_ksdd2_improved.pth")  # <- 你要評估哪個就改這行
OUT_DIR = os.path.join(ROOT, "frcnn_reports")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def yolo_label_to_boxes(label_path: str, img_w: int, img_h: int):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 5:
                continue
            cls, cx, cy, w, h = map(float, parts)
            cx *= img_w; cy *= img_h; w *= img_w; h *= img_h
            x1 = cx - w/2; y1 = cy - h/2
            x2 = cx + w/2; y2 = cy + h/2
            boxes.append([x1, y1, x2, y2])
    return boxes


def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    a1 = max(0.0, box1[2]-box1[0]) * max(0.0, box1[3]-box1[1])
    a2 = max(0.0, box2[2]-box2[0]) * max(0.0, box2[3]-box2[1])
    u = a1 + a2 - inter
    return 0.0 if u <= 0 else inter / u


def greedy_match_counts(pred_boxes, gt_boxes, iou_thresh=0.4):
    matched = set()
    tp = 0
    fp = 0
    for pb in pred_boxes:
        best_i = 0.0
        best_j = -1
        for j, gb in enumerate(gt_boxes):
            if j in matched:
                continue
            cur = iou(pb, gb)
            if cur > best_i:
                best_i = cur
                best_j = j
        if best_i >= iou_thresh and best_j >= 0:
            tp += 1
            matched.add(best_j)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched)
    return tp, fp, fn


def main():
    # ---- load model ----
    model = get_model(num_classes=2)
    ckpt = torch.load(WEIGHT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.to(DEVICE)
    model.eval()

    tfm = get_test_transform()

    img_names = sorted([n for n in os.listdir(TEST_IMG_DIR) if n.lower().endswith((".png", ".jpg", ".jpeg"))])
    print("Test images:", len(img_names))

    # ===== 1) mAP (torchmetrics) =====
    map_metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    # 也順便存每張圖的 gt/pred（供 PR/F1 curve 掃 threshold）
    all_gts = []
    all_preds = []
    has_defect_gt = []   # image-level true
    has_defect_pred_at_t = {}  # 後面掃 threshold 用

    # 先跑一次推論，把 raw outputs 存起來
    raw_outputs = []

    for name in img_names:
        stem = os.path.splitext(name)[0]
        img_path = os.path.join(TEST_IMG_DIR, name)
        label_path = os.path.join(TEST_LABEL_DIR, stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        gt_boxes = yolo_label_to_boxes(label_path, w, h)

        # torchmetrics 格式：labels=1 表 defect
        gt = {
            "boxes": torch.tensor(gt_boxes, dtype=torch.float32),
            "labels": torch.ones((len(gt_boxes),), dtype=torch.int64),
        }
        all_gts.append(gt)
        has_defect_gt.append(1 if len(gt_boxes) > 0 else 0)

        x = tfm(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = model(x)[0]
        raw_outputs.append(out)

        # torchmetrics preds（不先卡 threshold，讓它自己算）
        pred = {
            "boxes": out["boxes"].detach().cpu(),
            "scores": out["scores"].detach().cpu(),
            "labels": torch.ones((out["boxes"].shape[0],), dtype=torch.int64),
        }
        all_preds.append(pred)

    # mAP update
    map_metric.update(all_preds, all_gts)
    map_res = map_metric.compute()
    # 你最常用這兩個
    map50 = float(map_res["map_50"])
    map5095 = float(map_res["map"])
    print("mAP50:", map50, "mAP50-95:", map5095)

    # ===== 2) 掃 threshold 做 PR curve / F1-confidence =====
    thresholds = np.linspace(0.05, 0.95, 19)
    precisions = []
    recalls = []
    f1s = []

    # confusion matrix（image-level）
    # rows: Pred(defect/background), cols: True(defect/background)
    # 我用順序： [[TP_img, FP_img],[FN_img, TN_img]] 方便看
    # 但你也可以自己改成你貼圖那個方向
    best_t = None
    best_f1 = -1

    for t in thresholds:
        total_tp = total_fp = total_fn = 0
        TP_img = FP_img = FN_img = TN_img = 0

        for idx, name in enumerate(img_names):
            stem = os.path.splitext(name)[0]
            img_path = os.path.join(TEST_IMG_DIR, name)
            label_path = os.path.join(TEST_LABEL_DIR, stem + ".txt")

            # 取 gt
            # (all_gts[idx] 已經是 tensor)
            gt_boxes = all_gts[idx]["boxes"].numpy().tolist()

            out = raw_outputs[idx]
            boxes = out["boxes"].detach().cpu().numpy().tolist()
            scores = out["scores"].detach().cpu().numpy().tolist()
            pred_boxes = [b for b, s in zip(boxes, scores) if s >= float(t)]

            tp, fp, fn = greedy_match_counts(pred_boxes, gt_boxes, iou_thresh=0.4)
            total_tp += tp
            total_fp += fp
            total_fn += fn

            # image-level: 有無缺陷
            gt_has = (len(gt_boxes) > 0)
            pred_has = (len(pred_boxes) > 0)
            if gt_has and pred_has:
                TP_img += 1
            elif (not gt_has) and pred_has:
                FP_img += 1
            elif gt_has and (not pred_has):
                FN_img += 1
            else:
                TN_img += 1

        p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = 2*p*r/(p+r) if (p+r) > 0 else 0.0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
            best_cm = (TP_img, FP_img, FN_img, TN_img)

    print("Best threshold by F1:", best_t, "Best F1:", best_f1)

    # ===== 3) 畫圖輸出（像 YOLO 那樣存 png）=====
    # PR curve
    plt.figure()
    plt.plot(recalls, precisions)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve (best F1={best_f1:.3f} at conf={best_t:.2f})")
    plt.grid(True)
    plt.savefig(os.path.join(OUT_DIR, "pr_curve.png"), dpi=200)
    plt.close()

    # F1-confidence curve
    plt.figure()
    plt.plot(thresholds, f1s)
    plt.xlabel("Confidence threshold")
    plt.ylabel("F1")
    plt.title("F1-Confidence Curve")
    plt.grid(True)
    plt.savefig(os.path.join(OUT_DIR, "f1_conf_curve.png"), dpi=200)
    plt.close()

    # confusion matrix（image-level, 用最佳 threshold）
    TP_img, FP_img, FN_img, TN_img = best_cm
    cm = np.array([[TP_img, FP_img],
                   [FN_img, TN_img]], dtype=np.int32)

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix (image-level)")
    plt.xticks([0, 1], ["True defect", "True background"])
    plt.yticks([0, 1], ["Pred defect", "Pred background"])
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.colorbar()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=200)
    plt.close()

    # summary txt
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write(f"mAP50={map50:.4f}\n")
        f.write(f"mAP50-95={map5095:.4f}\n")
        f.write(f"Best_F1={best_f1:.4f} at conf={best_t:.2f}\n")
        f.write(f"CM(image-level) TP={TP_img}, FP={FP_img}, FN={FN_img}, TN={TN_img}\n")

    print("Saved reports to:", OUT_DIR)


if __name__ == "__main__":
    main()
