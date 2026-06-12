
import os
import argparse
from pathlib import Path
import cv2
import numpy as np
from typing import Optional
def find_mask_pairs(root: Path, mask_suffix="_GT", ext=".png"):
    # Yield (image_path, mask_path, rel_subpath) for every *_GT.png under root.
    for mask_path in root.rglob(f"*{mask_suffix}{ext}"):
        rel = mask_path.relative_to(root)
        base = mask_path.stem  # e.g., "20099_GT"
        if not base.endswith(mask_suffix):
            continue
        img_name = base[:-len(mask_suffix)] + ext  # remove _GT
        img_path = mask_path.with_name(img_name)
        yield img_path, mask_path, rel.parent / (base[:-len(mask_suffix)] + ".txt")

def merge_boxes(boxes, iou_thr=0.15, near_px=3):
    # Merge overlapping/nearby boxes. boxes: list of (x0,y0,x1,y1).
    def iou(a,b):
        ax0,ay0,ax1,ay1=a; bx0,by0,bx1,by1=b
        ix0,iy0=max(ax0,bx0),max(ay0,by0)
        ix1,iy1=min(ax1,bx1),min(ay1,by1)
        iw,ih=max(0,ix1-ix0),max(0,iy1-iy0)
        inter=iw*ih
        ua=(ax1-ax0)*(ay1-ay0)+(bx1-bx0)*(by1-by0)-inter
        return inter/max(ua,1)
    merged=[]
    for b in sorted(boxes, key=lambda t:(t[0],t[1])):
        merged_flag=False
        for i,m in enumerate(merged):
            ex=(m[0]-near_px,m[1]-near_px,m[2]+near_px,m[3]+near_px)
            if iou(b,ex)>iou_thr:
                merged[i]=(min(m[0],b[0]),min(m[1],b[1]),max(m[2],b[2]),max(m[3],b[3]))
                merged_flag=True; break
        if not merged_flag: merged.append(b)
    return merged

def mask_to_yolo_boxes(mask, min_area_ratio=5e-4, close_ksize=3, merge_iou=0.15, near_px=3):
    # From a binary or grayscale mask -> list of boxes in absolute pixel coords (x0,y0,x1,y1).
    h, w = mask.shape[:2]
    # threshold (Otsu for robustness)
    _, bin_mask = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    # morphology close to connect fragments
    if close_ksize and close_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    # contours
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(10, int(min_area_ratio*w*h))
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw*bh < min_area or bw==0 or bh==0:
            continue
        # small padding to avoid too tight boxes
        m = 1
        x0 = max(0, x - m); y0 = max(0, y - m)
        x1 = min(w-1, x + bw + m); y1 = min(h-1, y + bh + m)
        boxes.append((x0,y0,x1,y1))
    if not boxes:
        return []
    return merge_boxes(boxes, iou_thr=merge_iou, near_px=near_px)

def write_yolo_txt(txt_path: Path, boxes, img_w, img_h, class_id=0, write_empty=True):
    # Write YOLO normalized labels; optionally create empty file when no boxes.
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    if not boxes:
        return
    with open(txt_path, "w", encoding="utf-8") as f:
        # if not boxes:
        #     # if write_empty:
        #     #     f.write("")  # empty indicates negative sample
        #     return
        for (x0,y0,x1,y1) in boxes:
            xc=(x0+x1)/2.0; yc=(y0+y1)/2.0; bw=(x1-x0); bh=(y1-y0)
            f.write(f"{class_id} {xc/img_w:.6f} {yc/img_h:.6f} {bw/img_w:.6f} {bh/img_h:.6f}\n")

def save_vis(img, boxes, out_path: Path):
    vis = img.copy()
    if not boxes:
        pass
    else:
        for (x0,y0,x1,y1) in boxes:
            cv2.rectangle(vis, (int(x0),int(y0)), (int(x1),int(y1)), (0,0,255), 2)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), vis)

def process_folder(
    input_root: Path,
    out_labels_root: Path,
    class_id: int = 0,
    min_area_ratio: float = 5e-4,
    close_ksize: int = 3,
    merge_iou: float = 0.15,
    near_px: int = 3,
    write_empty: bool = True,
    vis_root: Optional[Path] = None,
    mask_suffix: str = "_GT",
    ext: str = ".png",
):
    n_total = n_pos = 0
    for img_path, mask_path, rel_txt in find_mask_pairs(input_root, mask_suffix=mask_suffix, ext=ext):
        n_total += 1
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            if write_empty:
                write_yolo_txt(out_labels_root / rel_txt, [], 1, 1, class_id, write_empty=True)
            continue
        h, w = mask.shape[:2]
        boxes = mask_to_yolo_boxes(mask, min_area_ratio, close_ksize, merge_iou, near_px)
        if boxes:
            n_pos += 1
        write_yolo_txt(out_labels_root / rel_txt, boxes, w, h, class_id, write_empty=write_empty)
        if vis_root is not None:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            vis_path = vis_root / rel_txt.with_suffix(".png")
            save_vis(img, boxes, vis_path)
    return n_total, n_pos

def main():
    ap = argparse.ArgumentParser(description="Convert KSDD2 *_GT.png masks to YOLO detection labels.")
    ap.add_argument("--input_root", type=Path, #required=True,
                    help="Root folder that contains images/masks (expects *_GT.png). Recursively processed.",
                    default=r'test\ground_truth')
    ap.add_argument("--out_labels", type=Path, #required=True,
                    help="Output root folder for YOLO .txt labels (mirrors subfolders).",
                    default=r'test\label')
    ap.add_argument("--vis_root", type=Path, default=r"test\vis", help="Optional folder to save visualization images.")
    ap.add_argument("--class_id", type=int, default=0, help="YOLO class id (default: 0 = defect).")
    ap.add_argument("--min_area_ratio", type=float, default=5e-4,
                    help="Min area ratio (box area / image area) to keep a box (default 5e-4).")
    ap.add_argument("--close_ksize", type=int, default=3,
                    help="Morphological close kernel size; 0/1 to disable (default 3).")
    ap.add_argument("--merge_iou", type=float, default=0.15, help="IoU threshold to merge nearby boxes (default 0.15).")
    ap.add_argument("--near_px", type=int, default=3, help="Extra px tolerance when merging boxes (default 3).")
    ap.add_argument("--no_empty", action="store_true", help="Do NOT write empty files for negatives.")
    ap.add_argument("--mask_suffix", type=str, default="_GT", help="Suffix of mask files before extension (default _GT).")
    ap.add_argument("--ext", type=str, default=".png", help="Image/mask extension (default .png).")
    args = ap.parse_args()

    total, positives = process_folder(
        input_root=args.input_root,
        out_labels_root=args.out_labels,
        class_id=args.class_id,
        min_area_ratio=args.min_area_ratio,
        close_ksize=args.close_ksize,
        merge_iou=args.merge_iou,
        near_px=args.near_px,
        write_empty=not args.no_empty,
        vis_root=args.vis_root,
        mask_suffix=args.mask_suffix,
        ext=args.ext,
    )
    print(f"Done. Samples processed: {total}, positives (with boxes): {positives}.")
    if args.vis_root is not None:
        print(f"Visualizations saved to: {args.vis_root}")

if __name__ == "__main__":
    main()
