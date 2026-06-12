import os
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")  # 在沒有螢幕的 server 上用，避免彈視窗錯誤
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from train_faster_rcnn import get_model, get_test_transform  # 依你的檔案調整 import

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained_model(weight_path="faster_rcnn_ksdd2_improved.pth"):
    num_classes = 2  # background + defect
    model = get_model(num_classes)
    ckpt = torch.load(weight_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model


def visualize_and_save(img_path, model, transform, out_dir, score_thresh=0.2):
    """
    對單張圖片做推論並畫框存成 PNG。
    回傳是否有畫到至少一個框（for log 用）。
    """
    img = Image.open(img_path).convert("RGB")

    # 前處理
    tensor = transform(img).to(device).unsqueeze(0)

    with torch.no_grad():
        outputs = model(tensor)[0]

    boxes = outputs["boxes"].cpu()
    scores = outputs["scores"].cpu()
    labels = outputs["labels"].cpu()

    fig, ax = plt.subplots(1, 1)
    ax.imshow(img)

    has_box = False
    for box, score, label in zip(boxes, scores, labels):
        if score < score_thresh:
            continue
        has_box = True
        x0, y0, x1, y1 = box
        rect = patches.Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            linewidth=2,
            edgecolor="r",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x0,
            max(0, y0 - 2),
            f"{score:.2f}",
            color="yellow",
            fontsize=8,
            bbox=dict(facecolor="black", alpha=0.5, pad=1),
        )

    ax.axis("off")

    os.makedirs(out_dir, exist_ok=True)
    basename = os.path.basename(img_path)
    save_path = os.path.join(out_dir, basename)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return has_box


if __name__ == "__main__":
    root = "."
    test_img_dir = os.path.join(root, "test", "image")
    out_dir = os.path.join(root, "vis_results_frcnn")

    model = load_trained_model("faster_rcnn_ksdd2_improved.pth")
    transform = get_test_transform()

    img_names = sorted(os.listdir(test_img_dir))
    total = len(img_names)

    print(f"Found {total} test images.")
    for i, name in enumerate(img_names, 1):
        img_path = os.path.join(test_img_dir, name)
        has_box = visualize_and_save(
            img_path, model, transform, out_dir, score_thresh=0.2
        )
        status = "with boxes" if has_box else "no box"
        print(f"[{i}/{total}] {name} -> {status}")

    print(f"All done. Saved results to: {out_dir}")
