import os
import math
import time
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import SGD
from torch.optim.lr_scheduler import OneCycleLR

from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import random

import torchvision
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator

import cv2
import numpy as np

# ----------------------------
# 0) Utils: IoU + matching
# ----------------------------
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


def greedy_match(pred_boxes, gt_boxes, iou_thresh: float) -> Tuple[int, int, int]:
    """box-level TP/FP/FN"""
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


# ----------------------------
# 1) Dataset
# ----------------------------
class KSDD2DetectionDataset(Dataset):
    """
    root/split/image/*.png
    root/split/label/*.txt (YOLO: cls xc yc w h normalized)
    沒有 label 的圖 => normal
    """

    def __init__(self, root: str, split="train", transforms=None):
        self.root = Path(root)
        self.split = split
        self.transforms = transforms

        self.img_dir = self.root / split / "image"
        self.label_dir = self.root / split / "label"

        self.img_files = sorted(
            [f for f in os.listdir(self.img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        )

    def __len__(self):
        return len(self.img_files)

    def _read_yolo_label(self, label_path: Path, w: int, h: int) -> Tuple[List[List[float]], List[int]]:
        boxes, labels = [], []
        if not label_path.exists():
            return boxes, labels

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls, xc, yc, bw, bh = map(float, parts)

                # normalized -> pixel
                xc *= w
                yc *= h
                bw *= w
                bh *= h

                x0 = xc - bw / 2.0
                y0 = yc - bh / 2.0
                x1 = xc + bw / 2.0
                y1 = yc + bh / 2.0

                boxes.append([x0, y0, x1, y1])
                labels.append(int(cls) + 1)  # 0=background, 1=defect

        return boxes, labels

    def __getitem__(self, idx):
        name = self.img_files[idx]
        img_path = self.img_dir / name
        label_path = self.label_dir / (Path(name).stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes, labels = self._read_yolo_label(label_path, w, h)

        boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
        labels_t = torch.as_tensor(labels, dtype=torch.int64)

        if len(boxes_t) == 0:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
        }

        if len(boxes_t) > 0:
            area = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
        else:
            area = torch.zeros((0,), dtype=torch.float32)

        target["area"] = area
        target["iscrowd"] = torch.zeros((len(labels_t),), dtype=torch.int64)

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target


# ----------------------------
# 2) Transforms (含較強影像增強)
#   - 這些只動影像，不動 bbox（OK）
#   - flip 會動 bbox
# ----------------------------
'''class TrainTransforms:
    def __init__(self, p_flip=0.5, use_clahe=True):
        self.p_flip = p_flip
        self.use_clahe = use_clahe
        self.to_tensor = T.ToTensor()

    def _clahe(self, img: Image.Image) -> Image.Image:
        img_np = np.array(img)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))
        img_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(img_np)

    def _photometric(self, img: Image.Image) -> Image.Image:
        # 0) CLAHE：強化低對比 defect
        if self.use_clahe and random.random() < 0.6:
            img = self._clahe(img)

        # 1) 對比增強：讓低對比缺陷更明顯
        if random.random() < 0.8:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.45))

        # 2) 亮度調整：模擬不同拍攝光線
        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.90, 1.20))

        # 3) 自動對比：讓瑕疵與背景更分明
        if random.random() < 0.5:
            img = ImageOps.autocontrast(img)

        # 4) 輕微銳化：強化細小裂紋/白點邊緣
        if random.random() < 0.3:
            img = ImageEnhance.Sharpness(img).enhance(random.uniform(1.2, 2.0))

        # 5) 很輕微模糊：降低背景小白點干擾
        if random.random() < 0.15:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.8)))

        return img

    def __call__(self, img: Image.Image, target: Dict):
        img = self._photometric(img)

        # 水平翻轉（要同步改 bbox）
        if random.random() < self.p_flip:
            w, _ = img.size
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            boxes = target["boxes"]
            if boxes.numel() > 0:
                x0 = w - boxes[:, 2]
                x1 = w - boxes[:, 0]
                boxes = boxes.clone()
                boxes[:, 0] = x0
                boxes[:, 2] = x1
                target["boxes"] = boxes

        img = self.to_tensor(img)
        return img, target'''
class TrainTransforms:
    def __init__(self, p_flip=0.5, use_clahe=True):
        self.p_flip = p_flip
        self.use_clahe = use_clahe
        self.to_tensor = T.ToTensor()

    def _clahe(self, img: Image.Image) -> Image.Image:
        img_np = np.array(img)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))
        img_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(img_np)

    def _light_photometric(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.5:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.2))
        if random.random() < 0.3:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.95, 1.10))
        return img

    def _strong_photometric(self, img: Image.Image) -> Image.Image:
        if self.use_clahe and random.random() < 0.7:
            img = self._clahe(img)

        if random.random() < 0.9:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(1.0, 1.6))

        if random.random() < 0.6:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.20))

        if random.random() < 0.5:
            img = ImageOps.autocontrast(img)

        if random.random() < 0.4:
            img = ImageEnhance.Sharpness(img).enhance(random.uniform(1.3, 2.3))

        if random.random() < 0.1:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.6)))

        return img

    def __call__(self, img: Image.Image, target: Dict):
        has_defect = target["boxes"].numel() > 0

        # 有 defect 的圖做更強 augmentation
        if has_defect:
            img = self._strong_photometric(img)
        else:
            img = self._light_photometric(img)

        # flip 仍然保留
        if random.random() < self.p_flip:
            w, _ = img.size
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            boxes = target["boxes"]
            if boxes.numel() > 0:
                x0 = w - boxes[:, 2]
                x1 = w - boxes[:, 0]
                boxes = boxes.clone()
                boxes[:, 0] = x0
                boxes[:, 2] = x1
                target["boxes"] = boxes

        img = self.to_tensor(img)
        return img, target


class TestTransforms:
    def __init__(self):
        self.to_tensor = T.ToTensor()

    def __call__(self, img: Image.Image, target: Dict):
        return self.to_tensor(img), target


def collate_fn(batch):
    return tuple(zip(*batch))


# ----------------------------
# 3) DataLoaders + imbalance sampling
# ----------------------------
def build_dataloaders(
    root=".",
    batch_size=2,
    num_workers=4,
    defect_weight=8.0,
    fp_weight=10.0,
    fp_list_path="analysis_results/fp_list.txt",
):
    train_ds = KSDD2DetectionDataset(root=root, split="train", transforms=TrainTransforms())
    test_ds  = KSDD2DetectionDataset(root=root, split="test",  transforms=TestTransforms())

    # 讀取 hard negative list（如果存在）
    fp_set = set()
    fp_txt = Path(root) / fp_list_path
    if fp_txt.exists():
        with open(fp_txt, "r", encoding="utf-8") as f:
            fp_set = set([ln.strip() for ln in f if ln.strip()])
        print(f"Loaded FP hard negatives: {len(fp_set)} images from {fp_txt}")
    else:
        print(f"No FP hard negative list found at: {fp_txt}")

    sample_weights = []
    for i in range(len(train_ds)):
        img_name = train_ds.img_files[i]
        _, tgt = train_ds[i]
        has_defect = (tgt["labels"].numel() > 0) and (tgt["labels"].sum().item() > 0)

        if img_name in fp_set:
            # Hard negative：模型容易誤判的背景圖
            sample_weights.append(fp_weight)
        elif has_defect:
            sample_weights.append(defect_weight)
        else:
            sample_weights.append(1.0)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    return train_loader, test_loader


# ----------------------------
# 4) Model: Faster R-CNN (small-object friendly)
# ----------------------------
def get_model(num_classes=2):
    # 根據你分析結果：缺陷不算超小，且有一些細長 defect
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (96,), (128,)),
        aspect_ratios=((0.5, 1.0, 2.0, 3.0),) * 5
    )

    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone="DEFAULT",
        rpn_anchor_generator=anchor_generator
    )

    # 保留更多 proposals，偏向降低 FN
    model.rpn.pre_nms_top_n_train = 4000
    model.rpn.pre_nms_top_n_test  = 2000
    model.rpn.post_nms_top_n_train = 2000
    model.rpn.post_nms_top_n_test  = 1000
    model.rpn.nms_thresh = 0.8

    model.roi_heads.nms_thresh = 0.6
    model.roi_heads.detections_per_img = 400

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


# ----------------------------
# 5) Eval: 不用 pycocotools（用你的 label 作 GT）
#    - 會掃描不同 score threshold，畫 PR / F1-confidence
# ----------------------------
@torch.no_grad()
def eval_on_loader(model, loader, device, iou_thresh=0.4, score_thresh=0.3):
    model.eval()
    total_tp = total_fp = total_fn = 0

    for (images, targets) in loader:
        img = images[0].to(device)
        tgt = targets[0]
        gt_boxes = tgt["boxes"].cpu().tolist()

        out = model([img])[0]
        boxes = out["boxes"].detach().cpu().tolist()
        scores = out["scores"].detach().cpu().tolist()

        pred_boxes = [b for b, s in zip(boxes, scores) if s >= score_thresh]

        tp, fp, fn = greedy_match(pred_boxes, gt_boxes, iou_thresh=iou_thresh)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return dict(tp=total_tp, fp=total_fp, fn=total_fn, precision=precision, recall=recall, f1=f1)


@torch.no_grad()
def sweep_thresholds(model, loader, device, iou_thresh=0.4):
    # 掃 0.05~0.95 找最佳 F1，也能看「偏 Recall」的門檻
    thresholds = [round(x, 2) for x in torch.linspace(0.05, 0.95, 19).tolist()]
    rows = []
    for t in thresholds:
        m = eval_on_loader(model, loader, device, iou_thresh=iou_thresh, score_thresh=t)
        rows.append((t, m["precision"], m["recall"], m["f1"], m["tp"], m["fp"], m["fn"]))
    # best by F1
    best = max(rows, key=lambda r: r[3])
    return rows, best


def plot_curves(rows, out_dir, tag="test"):
    # rows: (thr, P, R, F1, tp, fp, fn)
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    thrs = [r[0] for r in rows]
    Ps   = [r[1] for r in rows]
    Rs   = best_Rs = [r[2] for r in rows]
    F1s  = [r[3] for r in rows]

    # PR curve
    plt.figure()
    plt.plot(Rs, Ps)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve ({tag})")
    plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / f"pr_curve_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close()

    # F1-confidence curve
    plt.figure()
    plt.plot(thrs, F1s)
    plt.xlabel("Score threshold")
    plt.ylabel("F1")
    plt.title(f"F1-Confidence Curve ({tag})")
    plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / f"f1_conf_curve_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close()


# ----------------------------
# 6) Train
# ----------------------------
def train(
    root=".",
    epochs=20,
    batch_size=2,
    lr=0.005,
    weight_decay=5e-4,
    num_workers=4,
    defect_weight=8.0,
    iou_eval=0.4,
    save_name="faster_rcnn_ksdd2_improved.pth",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, test_loader = build_dataloaders(
        root=root,
        batch_size=batch_size,
        num_workers=num_workers,
        defect_weight=defect_weight,
    )

    model = get_model(num_classes=2).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)

    # OneCycleLR：通常比固定 LR 更穩、收斂快（小資料集也比較不會亂飄）
    steps_per_epoch = len(train_loader)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=epochs * steps_per_epoch,
        pct_start=0.2,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=100.0,
    )

    best_f1 = -1.0
    out_dir = Path(root) / "training_reports"
    out_dir.mkdir(exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0

        for step, (images, targets) in enumerate(train_loader, 1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            running += loss.item()

            if step % 50 == 0:
                print(f"  [ep {ep}/{epochs}] step {step}/{steps_per_epoch} loss={loss.item():.4f}")

        avg_loss = running / max(1, steps_per_epoch)
        dt = time.time() - t0

        # 每個 epoch 做一次 threshold sweep，找最佳 F1，並輸出曲線圖
        rows, best = sweep_thresholds(model, test_loader, device, iou_thresh=iou_eval)
        best_thr, best_p, best_r, best_f1_ep, tp, fp, fn = best

        plot_curves(rows, out_dir, tag=f"ep{ep:02d}")

        print(f"\n[Epoch {ep}/{epochs}]")
        print(f"  train_loss={avg_loss:.4f}  time={dt:.1f}s  lr={optimizer.param_groups[0]['lr']:.6f}")
        print(f"  BEST@thr={best_thr:.2f}  P={best_p:.4f}  R={best_r:.4f}  F1={best_f1_ep:.4f}  TP={tp} FP={fp} FN={fn}")
        print("-" * 60)

        # 以 F1 存最佳（你也可以改成以 Recall 存最佳）
        if best_f1_ep > best_f1:
            best_f1 = best_f1_ep
            torch.save(model.state_dict(), save_name)
            with open(out_dir / "best.txt", "w") as f:
                f.write(
                    f"best_epoch={ep}\n"
                    f"best_thr={best_thr}\n"
                    f"P={best_p}\nR={best_r}\nF1={best_f1_ep}\n"
                    f"TP={tp}\nFP={fp}\nFN={fn}\n"
                )
            print(f"  ✅ Saved best model => {save_name}")

    print(f"\nDone. Best F1={best_f1:.4f}. Model saved at: {save_name}")
    print(f"Curves saved in: {out_dir}/ (pr_curve_*.png, f1_conf_curve_*.png)")


if __name__ == "__main__":
    train(
        root=".",
        epochs=20,
        batch_size=2,
        lr=0.005,
        defect_weight=8.0,     # 想更拼 recall 可再加大，例如 8~10
        iou_eval=0.4,
        save_name="faster_rcnn_ksdd2_improved.pth",
    )