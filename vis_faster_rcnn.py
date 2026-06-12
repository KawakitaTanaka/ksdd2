import os
import torch
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from train_faster_rcnn import KSDD2DetectionDataset, get_model, get_test_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_trained_model(weight_path="faster_rcnn_ksdd2_e20.pth"):
    num_classes = 2  # 背景 + defect
    model = get_model(num_classes)
    ckpt = torch.load(weight_path, map_location=device)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model

def visualize_one(img_path, model, score_thresh=0.5):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size

    transform = get_test_transform()
    inp = transform(img).to(device).unsqueeze(0)

    with torch.no_grad():
        outputs = model(inp)[0]

    boxes = outputs["boxes"].cpu()
    scores = outputs["scores"].cpu()
    labels = outputs["labels"].cpu()

    fig, ax = plt.subplots(1, 1)
    ax.imshow(img)

    for box, score, label in zip(boxes, scores, labels):
        if score < score_thresh:
            continue
        x0, y0, x1, y1 = box
        rect = patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            linewidth=2, edgecolor="r", facecolor="none"
        )
        ax.add_patch(rect)
        ax.text(x0, y0, f"{score:.2f}", color="yellow", fontsize=8)

    plt.axis("off")
    plt.savefig("vis_result.png", dpi=300, bbox_inches="tight")
    print("Saved to vis_result.png")

if __name__ == "__main__":
    root = "."
    test_img_dir = os.path.join(root, "test", "image")
    # 隨便挑一張 test 圖
    sample_name = sorted(os.listdir(test_img_dir))[0]
    img_path = os.path.join(test_img_dir, sample_name)

    model = load_trained_model("faster_rcnn_ksdd2_e20.pth")
    visualize_one(img_path, model, score_thresh=0.5)
