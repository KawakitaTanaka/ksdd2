import os
import numpy as np
from PIL import Image

def mask_to_yolo(mask_path, img_path, out_txt_path, cls_id=0, thr=128):
    mask = Image.open(mask_path).convert("L")
    img  = Image.open(img_path).convert("RGB")
    mw, mh = mask.size
    iw, ih = img.size
    assert mw == iw and mh == ih, "mask / image size 不一致"

    mask_np = np.array(mask)
    ys, xs = np.where(mask_np > thr)

    with open(out_txt_path, "w") as f:
        if len(xs) == 0 or len(ys) == 0:
            # 無缺陷 → 不寫任何東西（YOLO = 正常樣本）
            return

        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()

        # 轉成 YOLO 格式
        w = x2 - x1
        h = y2 - y1
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0

        cx /= iw
        cy /= ih
        w  /= iw
        h  /= ih

        f.write(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def process_split(split_dir):
    img_dir = os.path.join(split_dir, "image")
    gt_dir  = os.path.join(split_dir, "ground_truth")
    out_dir = os.path.join(split_dir, "label")
    os.makedirs(out_dir, exist_ok=True)

    names = sorted([n for n in os.listdir(img_dir)
                    if n.lower().endswith((".png", ".jpg", ".jpeg"))])
    for name in names:
        stem, _ = os.path.splitext(name)
        img_path  = os.path.join(img_dir, name)
        mask_path = os.path.join(gt_dir, stem + ".png")
        out_txt   = os.path.join(out_dir, stem + ".txt")
        mask_to_yolo(mask_path, img_path, out_txt)
    print(f"Done: {split_dir}")


if __name__ == "__main__":
    process_split("train")
    process_split("test")
