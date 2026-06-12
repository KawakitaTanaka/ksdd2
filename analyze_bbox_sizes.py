import os
from pathlib import Path
import statistics

from PIL import Image


def read_yolo_boxes(label_path: Path, img_w: int, img_h: int):
    boxes = []
    if not label_path.exists():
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

            # normalized -> pixel
            bw *= img_w
            bh *= img_h
            xc *= img_w
            yc *= img_h

            x0 = xc - bw / 2.0
            y0 = yc - bh / 2.0
            x1 = xc + bw / 2.0
            y1 = yc + bh / 2.0

            boxes.append((x0, y0, x1, y1))
    return boxes


def percentile(sorted_list, p):
    """
    p: 0~100
    """
    if not sorted_list:
        return None
    k = (len(sorted_list) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_list) - 1)
    if f == c:
        return sorted_list[f]
    d0 = sorted_list[f] * (c - k)
    d1 = sorted_list[c] * (k - f)
    return d0 + d1


def summarize(values, name):
    values = sorted(values)
    if not values:
        print(f"{name}: no data")
        return

    print(f"\n{name}")
    print("-" * 40)
    print(f"count   : {len(values)}")
    print(f"min     : {min(values):.2f}")
    print(f"max     : {max(values):.2f}")
    print(f"mean    : {statistics.mean(values):.2f}")
    print(f"median  : {statistics.median(values):.2f}")
    print(f"p25     : {percentile(values, 25):.2f}")
    print(f"p50     : {percentile(values, 50):.2f}")
    print(f"p75     : {percentile(values, 75):.2f}")
    print(f"p90     : {percentile(values, 90):.2f}")
    print(f"p95     : {percentile(values, 95):.2f}")


def suggest_anchor_sizes(widths, heights):
    """
    用 sqrt(area) 的分布來給 anchor 建議，通常比只看寬/高更穩。
    """
    scales = sorted([(w * h) ** 0.5 for w, h in zip(widths, heights)])
    if not scales:
        return []

    p25 = percentile(scales, 25)
    p50 = percentile(scales, 50)
    p75 = percentile(scales, 75)
    p90 = percentile(scales, 90)

    raw = [p25, p50, p75, p90]

    # 四捨五入到比較常用的整數
    anchors = sorted(set(max(2, int(round(x))) for x in raw))
    return anchors


def main(root="."):
    root = Path(root)
    img_dir = root / "train" / "image"
    label_dir = root / "train" / "label"

    img_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    widths = []
    heights = []
    areas = []
    aspect_ratios = []

    defect_image_count = 0
    total_boxes = 0

    for name in img_files:
        img_path = img_dir / name
        label_path = label_dir / (Path(name).stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size

        boxes = read_yolo_boxes(label_path, img_w, img_h)

        if len(boxes) > 0:
            defect_image_count += 1

        for x0, y0, x1, y1 in boxes:
            w = max(0.0, x1 - x0)
            h = max(0.0, y1 - y0)
            area = w * h
            ratio = (w / h) if h > 0 else 0.0

            widths.append(w)
            heights.append(h)
            areas.append(area)
            aspect_ratios.append(ratio)
            total_boxes += 1

    print("=" * 60)
    print("Train bbox statistics")
    print("=" * 60)
    print(f"train images           : {len(img_files)}")
    print(f"defect images          : {defect_image_count}")
    print(f"total defect bboxes    : {total_boxes}")

    summarize(widths, "bbox width (pixels)")
    summarize(heights, "bbox height (pixels)")
    summarize(areas, "bbox area (pixels^2)")
    summarize(aspect_ratios, "bbox aspect ratio (w/h)")

    anchors = suggest_anchor_sizes(widths, heights)
    print("\nSuggested anchor sizes")
    print("-" * 40)
    print("based on sqrt(area) percentiles:")
    print(anchors)

    if anchors:
        print("\nRecommended starting config:")
        print("-" * 40)
        print("anchor_sizes = (")
        print(f"    ({max(2, anchors[0]//2)},),")
        for a in anchors:
            print(f"    ({a},),")
        print(f"    ({anchors[-1] * 2},),")
        print(")")
        print('aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)')


if __name__ == "__main__":
    main(".")