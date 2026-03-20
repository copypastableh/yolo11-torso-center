#!/usr/bin/env bash
# run.sh — Full pipeline: setup → prepare data → train → export INT8 TFLite
#
# Usage:
#   bash run.sh
#
# Prerequisites:
#   - uv installed (https://astral.sh/uv)
#   - ~40 GB disk for COCO download + dataset
#   - GPU recommended for training (CPU works but slow)

set -euo pipefail
cd "$(dirname "$0")"

echo "============================================"
echo " YOLO11n Torso-Center — Full Pipeline"
echo "============================================"

# --------------------------------------------------
# 1. Install dependencies via uv
# --------------------------------------------------
echo ""
echo ">>> Step 1: Installing dependencies..."
if ! command -v uv &>/dev/null; then
    echo "uv not found. Install it first:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

uv sync

# --------------------------------------------------
# 2. Prepare dataset (download COCO + extract torso centers)
# --------------------------------------------------
echo ""
echo ">>> Step 2: Preparing dataset..."
uv run python scripts/prepare_dataset.py \
    --coco-dir ./coco \
    --out-dir ./dataset

# --------------------------------------------------
# 3. Train
# --------------------------------------------------
echo ""
echo ">>> Step 3: Training YOLO11n torso-center model..."
uv run python scripts/train.py \
    --data ./dataset/data.yaml \
    --cfg ./configs/yolo11n-torso.yaml \
    --epochs 100 \
    --batch 128 \
    --imgsz 96 \
    --project ./runs \
    --name torso-center

# --------------------------------------------------
# 4. Export to INT8 TFLite
# --------------------------------------------------
echo ""
echo ">>> Step 4: Exporting to INT8 TFLite..."
uv run python scripts/export_tflite.py \
    --weights ./runs/torso-center/weights/best.pt \
    --calibration-dir ./dataset/images/train \
    --out-dir ./export \
    --n-calibration 200

# --------------------------------------------------
# 5. Validate
# --------------------------------------------------
echo ""
echo ">>> Step 5: Validating INT8 model..."
uv run python scripts/validate.py \
    --model ./export/model_int8.tflite \
    --val-images ./dataset/images/val \
    --val-labels ./dataset/labels/val

echo ""
echo "============================================"
echo " Pipeline complete!"
echo " INT8 model: ./export/model_int8.tflite"
echo "============================================"
