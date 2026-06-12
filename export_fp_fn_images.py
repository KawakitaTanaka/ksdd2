import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

from train_faster_rcnn import get_model, get_test_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(weight_path="faster_rcnn_ksdd2_v2.pth"):
    num_classes = 2
    model = get_model(num_classes)
    ckpt = torch.load(weight_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model


def mask_to_box(mask_path, thr=128):
    if not os.path.exists(mask_path):
        return None
    gt = Image.open(mask_path).convert("L")
    gt_np = np.array(gt)
    ys, xs = np.where(gt_np > thr)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    return [float(x1), float(y1), float(x2), float(y2)]


def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    area1 = max(0.0, box1[2]-box1[0]) * max(0.0, box1[3]-box1[1])
    area2 = max(0.0, box2[2]-box2[0]) * max(0.0, box2[3]-box2[1])
    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def export_fp_fn(root=".", score_thresh=0.5, iou_thresh=0.5):
    img_dir = os.path.join(root, "test", "image")
    gt_dir  = os.path.join(root, "test", "ground_truth")
    out_fp  = os.path.join(root, "vis_fp")
    out_fn  = os.path.join(root, "vis_fn")
    os.makedirs(out_fp, exist_ok=True)
    os.makedirs(out_fn, exist_ok=True)

    model = load_model()
    transform = get_test_transform()

    names = sorted([n for n in os.listdir(img_dir)
                    if n.lower().endswith((".png", ".jpg", ".jpeg"))])

    for i, name in enumerate(names, 1):
        stem, _ = os.path.splitext(name)
        img_path = os.path.join(img_dir, name)
        gt_path  = os.path.join(gt_dir, stem + ".png")

        gt_box = mask_to_box(gt_path)
        img = Image.open(img_path).convert("RGB")
        t_img = transform(img).to(device).unsqueeze(0)

        with torch.no_grad():
            out = model(t_img)[0]
        boxes = out["boxes"].cpu()
        scores = out["scores"].cpu()

        pred_boxes = [b.tolist() for b, s in zip(boxes, scores)
                      if s.item() >= score_thresh]

        # 判斷這張是 FP / FN / normal / TP
        is_fp = False
        is_fn = False

        if gt_box is None:
            # 正常圖：有任何 pred_box 都算 FP
            if len(pred_boxes) > 0:
                is_fp = True
        else:
            if len(pred_boxes) == 0:
                is_fn = True
            else:
                best = max(iou(pb, gt_box) for pb in pred_boxes)
                if best < iou_thresh:
                    is_fn = True
                    is_fp = len(pred_boxes) > 0   # 都錯位置 => 也是 FP

        if not (is_fp or is_fn):
            continue  # 只畫 FP / FN 就好

        fig, ax = plt.subplots(1, 1)
        ax.imshow(img)

        # 畫 GT (綠色)
        if gt_box is not None:
            x1, y1, x2, y2 = gt_box
            rect = patches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=2, edgecolor="g", facecolor="none"
            )
            ax.add_patch(rect)

        # 畫 Pred (紅色)
        for pb in pred_boxes:
            x1, y1, x2, y2 = pb
            rect = patches.Rectangle(
                (x1, y1), x2-x1, y2-y1,
                linewidth=2, edgecolor="r", facecolor="none"
            )
            ax.add_patch(rect)

        ax.axis("off")
        if is_fp:
            save_dir = out_fp
        else:
            save_dir = out_fn
        fig.savefig(os.path.join(save_dir, name), dpi=300, bbox_inches="tight")
        plt.close(fig)

        if i % 50 == 0 or i == len(names):
            print(f"[{i}/{len(names)}] exported")

    print("FP 圖片在 vis_fp/，FN 圖片在 vis_fn/ 中。")


if __name__ == "__main__":
    export_fp_fn(root=".", score_thresh=0.5, iou_thresh=0.5)
