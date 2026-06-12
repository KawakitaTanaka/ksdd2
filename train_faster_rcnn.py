import os
from pathlib import Path
import time

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR
from torch import nn

from PIL import Image

import torchvision
import torchvision.transforms as T
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
# ⚠️ 移除此行以避免 ModuleNotFoundError:
# from torchvision.models.detection.train_utils import evaluate as eval_utils 

# --------- 1. Dataset：對應 train/image + train/label --------- #

class KSDD2DetectionDataset(Dataset):
    """
    Kolektor Surface-Defect Dataset 2 (KSDD2)
    用於工業表面缺陷檢測。
    
    root/split/image/*.png or .jpg
    root/split/label/*.txt (YOLO 格式: cls xc yc w h, normalized)
    
    split: "train" or "test"
    """

    def __init__(self, root, split="train", transforms=None):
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

    def __getitem__(self, idx):
        img_name = self.img_files[idx]
        img_path = self.img_dir / img_name
        label_path = self.label_dir / (Path(img_name).stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes = []
        labels = []

        if label_path.exists():
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    # YOLO format: <class id> <x center> <y center> <width> <height>
                    cls, xc, yc, bw, bh = map(float, parts)

                    # YOLO normalized -> pixel
                    xc *= w
                    yc *= h
                    bw *= w
                    bh *= h

                    # 轉換為 xmin, ymin, xmax, ymax
                    x0 = xc - bw / 2.0
                    y0 = yc - bh / 2.0
                    x1 = xc + bw / 2.0
                    y1 = yc + bh / 2.0

                    boxes.append([x0, y0, x1, y1])
                    # class 0 (defect) -> label 1. (0 留給 background)
                    labels.append(int(cls) + 1) 

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        if len(boxes) == 0:
            # 必須處理沒有 box 的情況
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
        }

        # Faster R-CNN 需要 area 和 iscrowd 資訊
        if len(boxes) > 0:
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        else:
            area = torch.zeros((0,), dtype=torch.float32)
        target["area"] = area
        target["iscrowd"] = torch.zeros((len(labels),), dtype=torch.int64)

        if self.transforms is not None:
            img = self.transforms(img)

        return img, target


# --------- 2. transforms & collate_fn --------- #

def get_train_transform():
    return T.Compose([
        T.ToTensor(),
        # 新增水平翻轉資料增強 (Data Augmentation)
        T.RandomHorizontalFlip(0.5), 
    ])


def get_test_transform():
    return T.Compose([
        T.ToTensor(),
    ])


def collate_fn(batch):
    return tuple(zip(*batch))


# --------- 3. DataLoader（含 WeightedRandomSampler for Imbalance） --------- #

def build_dataloaders(root, batch_size=2, num_workers=4):

    train_dataset = KSDD2DetectionDataset(
        root=root,
        split="train",
        transforms=get_train_transform()
    )
    test_dataset = KSDD2DetectionDataset(
        root=root,
        split="test",
        transforms=get_test_transform()
    )

    # 處理不平衡問題：缺陷 (Defect) 圖像給予較大權重
    sample_weights = []
    # [cite_start]訓練資料: Normal : 1997 張, Defect : 335 張 [cite: 17, 18]
    for i in range(len(train_dataset)):
        _, tgt = train_dataset[i]
        if len(tgt["labels"]) > 0:
            sample_weights.append(3.0)  # defect 圖，給予 3 倍權重
        else:
            sample_weights.append(1.0)  # normal 圖

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1, 
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    return train_loader, test_loader


# --------- 4. Faster R-CNN model --------- #

def get_model(num_classes=2):
    # num_classes = 2: 背景 (Background, label 0) + 缺陷 (Defect, label 1)
    
    # 載入預訓練的 Faster R-CNN 搭配 ResNet50-FPN
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT"
    )
    
    # 替換分類器 (Box Head) 以適應新的類別數量
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, num_classes
    )
    
    return model


# --------- 5. 訓練 loop --------- #

def train(root=".", num_epochs=20, batch_size=2, lr=0.005):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, test_loader = build_dataloaders(
        root=root,
        batch_size=batch_size,
    )

    model = get_model(num_classes=2)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    
    # 學習率排程器：在第 15 epoch 時將學習率降為 1/10 (0.0005)
    scheduler = MultiStepLR(optimizer, milestones=[15], gamma=0.1) 

    for epoch in range(num_epochs):
        model.train()
        start_time = time.time()
        epoch_loss = 0.0

        for i, (images, targets) in enumerate(train_loader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()
            
            if (i + 1) % 50 == 0:
                 print(f"  Batch {i+1}/{len(train_loader)} Loss: {losses.item():.4f}")

        epoch_loss /= len(train_loader)
        end_time = time.time()
        
        # 執行學習率排程器
        scheduler.step() 

        print(f"\n[Epoch {epoch+1}/{num_epochs}]")
        print(f"  Training Loss = {epoch_loss:.4f} | Time: {(end_time - start_time):.2f}s")
        print(f"  Current Learning Rate: {optimizer.param_groups[0]['lr']}")


        # ⚠️ 評估代碼被註釋掉，避免 ModuleNotFoundError 
        print("  Skipping test set evaluation to avoid ModuleNotFoundError.")
        # try:
        #      # 此行需要正確的 evaluate 函式和 pycocotools 才能運行
        #      eval_utils(model, test_loader, device=device)
        # except Exception as e:
        #      print(f"    Evaluation skipped (Error: {e}).")


        print("-" * 30)


    model_path = "faster_rcnn_ksdd2_e20.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\n模型已存成 {model_path}")


if __name__ == "__main__":
    # 將 epoch 數設定為 20
    train(root=".", num_epochs=20, batch_size=2, lr=0.005)