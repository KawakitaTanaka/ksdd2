import os
import random
import time
from pathlib import Path
from typing import List, Dict, Tuple, Set

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
from torch.optim import SGD
from torch.optim.lr_scheduler import OneCycleLR

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

import torchvision
import torchvision.transforms as T
from torchvision.models import ResNet50_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator

from sklearn.model_selection import StratifiedKFold


# =========================
# Basic utils
# =========================
def seed_everything(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    return tuple(zip(*batch))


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
# Dataset
# =========================
class KSDD2DetectionDataset(Dataset):
    def __init__(self, root=".", split="train", transforms=None):
        self.root = Path(root)
        self.split = split
        self.transforms = transforms

        self.img_dir = self.root / split / "image"
        self.label_dir = self.root / split / "label"

        self.img_files = sorted([
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

    def __len__(self):
        return len(self.img_files)

    def has_defect(self, idx):
        name = self.img_files[idx]
        label_path = self.label_dir / (Path(name).stem + ".txt")
        return label_path.exists() and os.path.getsize(label_path) > 0

    def _read_yolo_label(self, label_path: Path, w: int, h: int):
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

                xc *= w
                yc *= h
                bw *= w
                bh *= h

                x0 = xc - bw / 2.0
                y0 = yc - bh / 2.0
                x1 = xc + bw / 2.0
                y1 = yc + bh / 2.0

                boxes.append([x0, y0, x1, y1])
                labels.append(int(cls) + 1)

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
        target["global_idx"] = torch.tensor([idx])

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target


# =========================
# Transforms
# =========================
class TrainTransforms:
    def __init__(self, p_flip=0.5):
        self.p_flip = p_flip
        self.to_tensor = T.ToTensor()

    def _photometric(self, img: Image.Image):
        if random.random() < 0.8:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.45))

        if random.random() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.90, 1.20))

        if random.random() < 0.5:
            img = ImageOps.autocontrast(img)

        if random.random() < 0.3:
            img = ImageEnhance.Sharpness(img).enhance(random.uniform(1.2, 2.0))

        if random.random() < 0.15:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.8)))

        return img

    def __call__(self, img: Image.Image, target: Dict):
        img = self._photometric(img)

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

        return self.to_tensor(img), target


class TestTransforms:
    def __init__(self):
        self.to_tensor = T.ToTensor()

    def __call__(self, img: Image.Image, target: Dict):
        return self.to_tensor(img), target


# =========================
# Model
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
# Loaders
# =========================
def build_fold_loaders(
    dataset,
    train_idx,
    val_idx,
    hard_indices: Set[int] = None,
    batch_size=2,
    num_workers=5,
    defect_weight=6.0,
    hard_weight=15.0,
):
    if hard_indices is None:
        hard_indices = set()

    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)

    sample_weights = []
    for global_idx in train_idx:
        if global_idx in hard_indices:
            sample_weights.append(hard_weight)
        elif dataset.has_defect(global_idx):
            sample_weights.append(defect_weight)
        else:
            sample_weights.append(1.0)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return train_loader, val_loader


# =========================
# Eval and hard example mining
# =========================
@torch.no_grad()
def eval_on_loader(model, loader, device, iou_thresh=0.3, score_thresh=0.5, collect_hard=False):
    model.eval()

    total_tp = total_fp = total_fn = 0
    hard_indices = set()

    for images, targets in loader:
        img = images[0].to(device)
        tgt = targets[0]

        gt_boxes = tgt["boxes"].cpu().tolist()
        global_idx = int(tgt["global_idx"].item())

        out = model([img])[0]
        boxes = out["boxes"].detach().cpu().tolist()
        scores = out["scores"].detach().cpu().tolist()

        pred_boxes = [b for b, s in zip(boxes, scores) if s >= score_thresh]

        tp, fp, fn = greedy_match(pred_boxes, gt_boxes, iou_thresh=iou_thresh)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        if collect_hard:
            if fp > 0 or fn > 0:
                hard_indices.add(global_idx)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    result = {
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    return result, hard_indices


def train_one_stage(
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    lr,
    iou_eval,
    score_eval,
    save_path,
    stage_name="stage",
):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)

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
    best_result = None

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        t0 = time.time()

        for images, targets in train_loader:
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

        avg_loss = running / max(1, steps_per_epoch)

        result, _ = eval_on_loader(
            model,
            val_loader,
            device,
            iou_thresh=iou_eval,
            score_thresh=score_eval,
            collect_hard=False,
        )

        print(
            f"[{stage_name} | Epoch {ep}/{epochs}] "
            f"loss={avg_loss:.4f} "
            f"P={result['precision']:.4f} "
            f"R={result['recall']:.4f} "
            f"F1={result['f1']:.4f} "
            f"TP={result['tp']} FP={result['fp']} FN={result['fn']} "
            f"time={time.time() - t0:.1f}s"
        )

        if result["f1"] > best_f1:
            best_f1 = result["f1"]
            best_result = result.copy()
            torch.save(model.state_dict(), save_path)

    return best_result


# =========================
# Main k-fold hard example training
# =========================
def train_hard_example_kfold(
    root=".",
    n_splits=5,
    stage1_epochs=10,
    stage2_epochs=10,
    batch_size=2,
    lr=0.005,
    defect_weight=6.0,
    hard_weight=15.0,
    num_workers=5,
    iou_eval=0.3,
    score_eval=0.5,
    out_dir="runs_hard_kfold",
    seed=42,
):
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    full_dataset = KSDD2DetectionDataset(
        root=root,
        split="train",
        transforms=TrainTransforms()
    )

    stratify_labels = [1 if full_dataset.has_defect(i) else 0 for i in range(len(full_dataset))]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(list(range(len(full_dataset))), stratify_labels), 1
    ):
        print(f"\n========== Fold {fold}/{n_splits} ==========")

        fold_dir = out_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        # -----------------------
        # Stage 1: normal training
        # -----------------------
        train_loader, val_loader = build_fold_loaders(
            full_dataset,
            train_idx,
            val_idx,
            hard_indices=set(),
            batch_size=batch_size,
            num_workers=num_workers,
            defect_weight=defect_weight,
            hard_weight=hard_weight,
        )

        model = get_model(num_classes=2).to(device)

        stage1_path = fold_dir / "stage1_best.pth"
        print("\n--- Stage 1: normal training ---")
        stage1_result = train_one_stage(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=stage1_epochs,
            lr=lr,
            iou_eval=iou_eval,
            score_eval=score_eval,
            save_path=stage1_path,
            stage_name=f"Fold {fold} Stage1",
        )

        model.load_state_dict(torch.load(stage1_path, map_location=device, weights_only=True))

        # -----------------------
        # Collect hard examples
        # -----------------------
        print("\n--- Collecting hard examples from validation fold ---")
        _, hard_indices = eval_on_loader(
            model,
            val_loader,
            device,
            iou_thresh=iou_eval,
            score_thresh=score_eval,
            collect_hard=True,
        )

        print(f"Hard examples found: {len(hard_indices)}")

        with open(fold_dir / "hard_indices.txt", "w", encoding="utf-8") as f:
            for idx in sorted(hard_indices):
                f.write(str(idx) + "\n")

        # -----------------------
        # Stage 2: retrain with hard examples weighted
        # -----------------------
        train_loader2, val_loader2 = build_fold_loaders(
            full_dataset,
            train_idx,
            val_idx,
            hard_indices=hard_indices,
            batch_size=batch_size,
            num_workers=num_workers,
            defect_weight=defect_weight,
            hard_weight=hard_weight,
        )

        # 繼續從 stage1 的 best model fine-tune
        stage2_path = fold_dir / "best_model.pth"
        print("\n--- Stage 2: hard example fine-tuning ---")
        stage2_result = train_one_stage(
            model=model,
            train_loader=train_loader2,
            val_loader=val_loader2,
            device=device,
            epochs=stage2_epochs,
            lr=lr * 0.5,
            iou_eval=iou_eval,
            score_eval=score_eval,
            save_path=stage2_path,
            stage_name=f"Fold {fold} Stage2",
        )

        final_result = stage2_result

        with open(fold_dir / "best_result.txt", "w", encoding="utf-8") as f:
            f.write("stage1_result:\n")
            for k, v in stage1_result.items():
                f.write(f"{k}={v}\n")

            f.write("\nstage2_result:\n")
            for k, v in final_result.items():
                f.write(f"{k}={v}\n")

            f.write(f"\nhard_examples={len(hard_indices)}\n")

        fold_results.append(final_result)

    avg_p = sum(r["precision"] for r in fold_results) / len(fold_results)
    avg_r = sum(r["recall"] for r in fold_results) / len(fold_results)
    avg_f1 = sum(r["f1"] for r in fold_results) / len(fold_results)

    with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"n_splits={n_splits}\n")
        f.write(f"avg_precision={avg_p:.4f}\n")
        f.write(f"avg_recall={avg_r:.4f}\n")
        f.write(f"avg_f1={avg_f1:.4f}\n")

        for i, r in enumerate(fold_results, 1):
            f.write(
                f"\nfold_{i}: "
                f"P={r['precision']:.4f}, R={r['recall']:.4f}, F1={r['f1']:.4f}, "
                f"TP={r['tp']}, FP={r['fp']}, FN={r['fn']}\n"
            )

    print("\n========== Hard Example K-Fold Summary ==========")
    print(f"avg_precision = {avg_p:.4f}")
    print(f"avg_recall    = {avg_r:.4f}")
    print(f"avg_f1        = {avg_f1:.4f}")
    print(f"saved to      = {out_dir}")


if __name__ == "__main__":
    train_hard_example_kfold(
        root=".",
        n_splits=5,
        stage1_epochs=10,
        stage2_epochs=10,
        batch_size=2,
        lr=0.005,
        defect_weight=6.0,
        hard_weight=15.0,
        num_workers=5,
        iou_eval=0.3,
        score_eval=0.5,
        out_dir="runs_hard_kfold",
        seed=42,
    )