"""
prepare_dataset.py — Download COCO 2017 and build a YOLO-format dataset
where each sample is a cropped person with a single keypoint label:
the torso center (mean of visible shoulder/hip keypoints).

Usage:
    uv run python scripts/prepare_dataset.py [--coco-dir ./coco] [--out-dir ./dataset]
"""

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import requests
from tqdm import tqdm

# COCO keypoint indices (0-based)
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12

TORSO_INDICES = [KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP]

COCO_URLS = {
    "train_images": "http://images.cocodataset.org/zips/train2017.zip",
    "val_images": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

# Lightweight subset: only val images + annotations (~1.3 GB)
COCO_URLS_VAL_ONLY = {
    "val_images": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

IMG_SIZE = 96
PAD_RATIO = 0.15  # expand bbox by 15% on each side


def download_file(url: str, dest: Path) -> None:
    """Download a file with progress bar, skip if exists."""
    if dest.exists():
        print(f"  Already exists: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading {url} ...")
    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            f.write(chunk)
            bar.update(len(chunk))


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip, skip if already extracted."""
    if dest_dir.exists() and any(dest_dir.iterdir()):
        print(f"  Already extracted: {dest_dir}")
        return
    print(f"  Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest_dir)


def download_coco(coco_dir: Path, val_only: bool = False) -> None:
    """Download COCO 2017 images + keypoint annotations."""
    urls = COCO_URLS_VAL_ONLY if val_only else COCO_URLS
    zips_dir = coco_dir / "zips"
    for key, url in urls.items():
        fname = url.split("/")[-1]
        zip_path = zips_dir / fname
        download_file(url, zip_path)
        extract_zip(zip_path, coco_dir)


def compute_torso_center(keypoints: list[float]) -> tuple[float, float] | None:
    """
    Given a flat COCO keypoints list [x1,y1,v1, x2,y2,v2, ...],
    return (cx, cy) torso center from visible shoulder/hip keypoints.
    Requires at least 3 of 4 torso keypoints to be visible (v>=1).
    """
    pts = []
    for idx in TORSO_INDICES:
        x = keypoints[idx * 3]
        y = keypoints[idx * 3 + 1]
        v = keypoints[idx * 3 + 2]
        if v >= 1:  # labeled and visible or labeled but occluded
            pts.append((x, y))
    if len(pts) < 3:
        return None
    cx = np.mean([p[0] for p in pts])
    cy = np.mean([p[1] for p in pts])
    return float(cx), float(cy)


def process_split(
    coco_dir: Path,
    out_dir: Path,
    split: str,
) -> int:
    """
    Process one split (train/val). For each person annotation with a valid
    torso center, crop the person region, resize to IMG_SIZE, and write
    the YOLO-format label (single keypoint).

    Returns the number of samples written.
    """
    ann_file = coco_dir / "annotations" / f"person_keypoints_{split}2017.json"
    img_dir = coco_dir / f"{split}2017"
    out_img_dir = out_dir / "images" / split
    out_lbl_dir = out_dir / "labels" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading annotations: {ann_file}")
    with open(ann_file) as f:
        coco = json.load(f)

    # Build image id → filename mapping
    id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}
    id_to_size = {img["id"]: (img["width"], img["height"]) for img in coco["images"]}

    count = 0
    for ann in tqdm(coco["annotations"], desc=f"Processing {split}"):
        if ann.get("iscrowd", 0):
            continue
        kps = ann.get("keypoints", [])
        if len(kps) < 51:  # 17 keypoints × 3
            continue

        torso = compute_torso_center(kps)
        if torso is None:
            continue

        bbox = ann["bbox"]  # [x, y, w, h] in absolute pixels
        bx, by, bw, bh = bbox
        if bw < 10 or bh < 10:
            continue

        img_id = ann["image_id"]
        img_w, img_h = id_to_size[img_id]
        fname = id_to_file[img_id]

        # Expand bbox with padding
        pad_x = bw * PAD_RATIO
        pad_y = bh * PAD_RATIO
        x1 = max(0, int(bx - pad_x))
        y1 = max(0, int(by - pad_y))
        x2 = min(img_w, int(bx + bw + pad_x))
        y2 = min(img_h, int(by + bh + pad_y))

        crop_w = x2 - x1
        crop_h = y2 - y1
        if crop_w < 5 or crop_h < 5:
            continue

        # Torso center relative to crop, then normalised to [0,1]
        tcx, tcy = torso
        rel_x = (tcx - x1) / crop_w
        rel_y = (tcy - y1) / crop_h
        if not (0.0 <= rel_x <= 1.0 and 0.0 <= rel_y <= 1.0):
            continue

        # Read image and crop
        img_path = img_dir / fname
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        crop = img[y1:y2, x1:x2]
        crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        # Write image
        sample_name = f"{img_id}_{ann['id']}"
        cv2.imwrite(str(out_img_dir / f"{sample_name}.jpg"), crop)

        # Write YOLO-pose label:
        # class  x_center y_center  width height  kp_x kp_y kp_visible
        # The full bbox in the cropped image is the whole image → 0.5 0.5 1.0 1.0
        label_line = f"0 0.5 0.5 1.0 1.0 {rel_x:.6f} {rel_y:.6f} 2\n"
        with open(out_lbl_dir / f"{sample_name}.txt", "w") as f:
            f.write(label_line)

        count += 1

    return count


def write_data_yaml(out_dir: Path) -> None:
    """Write the YOLO data.yaml for the dataset."""
    yaml_content = f"""\
path: {out_dir.resolve()}
train: images/train
val: images/val

# Keypoint config
kpt_shape: [1, 3]  # 1 keypoint, 3 values (x, y, visible)

# Classes
names:
  0: person
"""
    with open(out_dir / "data.yaml", "w") as f:
        f.write(yaml_content)


def main():
    parser = argparse.ArgumentParser(description="Prepare COCO torso-center dataset")
    parser.add_argument("--coco-dir", type=str, default="./coco",
                        help="Directory to download/store COCO data")
    parser.add_argument("--out-dir", type=str, default="./dataset",
                        help="Output dataset directory")
    args = parser.parse_args()

    coco_dir = Path(args.coco_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    print("=== Step 1: Download COCO 2017 ===")
    download_coco(coco_dir)

    print("\n=== Step 2: Process annotations ===")
    for split in ("train", "val"):
        n = process_split(coco_dir, out_dir, split)
        print(f"  {split}: {n} samples written")

    print("\n=== Step 3: Write data.yaml ===")
    write_data_yaml(out_dir)
    print(f"Done! Dataset at {out_dir}")


if __name__ == "__main__":
    main()
