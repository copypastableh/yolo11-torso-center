# YOLO11 Torso-Center Detection — Project Plan

## Goal
Retrain YOLO11 (nano) at **96×96** input resolution to predict a single point:
the **center of the torso** (midpoint of left-hip, right-hip, left-shoulder,
right-shoulder from COCO keypoints). Output a quantized **INT8 TFLite** model
optimized for low-latency edge inference.

---

## Architecture Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Base model | YOLOv11n-pose | Smallest YOLO11 variant; pose head already outputs keypoints |
| Input size | 96×96 | Minimises latency; user requirement |
| Task | Single-keypoint regression (torso center) | Simpler than full pose; 1 keypoint × (x, y, conf) |
| Dataset | COCO 2017 (person keypoints) | Large, public, has 17 keypoints per person |
| Torso center | Mean of L/R shoulder + L/R hip | Robust even when some keypoints are occluded |
| Quantization | Post-training INT8 (TFLite) | On-device speed; no quantization-aware training needed initially |
| Python tooling | `uv` | Fast, reproducible dependency management |

---

## Pipeline Steps

### 1. Environment Setup (`uv`)
- `pyproject.toml` declares all deps (ultralytics, pycocotools, onnx, tensorflow, etc.)
- `uv sync` creates the venv

### 2. Dataset Preparation (`scripts/prepare_dataset.py`)
1. Download COCO 2017 train/val images + annotations (person_keypoints)
2. For every person annotation that has ≥ 3 of the 4 torso keypoints visible:
   - Compute torso center = mean of visible {L-shoulder, R-shoulder, L-hip, R-hip}
   - Crop the person bounding-box region (padded) and resize to 96×96
   - Record the torso center in YOLO keypoint format:
     `class x_center y_center width height kp_x kp_y kp_visible`
3. Write YOLO-format dataset structure:
   ```
   dataset/
     images/train/  images/val/
     labels/train/  labels/val/
     data.yaml
   ```

### 3. Model Configuration (`configs/yolo11n-torso.yaml`)
- Modify head to output **1 keypoint** (instead of 17)
- Set `imgsz: 96`

### 4. Training (`scripts/train.py`)
- Load YOLO11n-pose architecture (random weights — no pretrained for 96×96)
- Train on prepared dataset
- Key hyperparams: `imgsz=96`, `epochs=100`, `batch=128`

### 5. Export & Quantization (`scripts/export_tflite.py`)
1. Export best checkpoint → ONNX
2. ONNX → TFLite (float32)
3. Post-training quantization → INT8 TFLite
   - Use representative dataset (subset of training images) for calibration

### 6. Validation (`scripts/validate.py`)
- Run INT8 TFLite model on val set
- Report mean pixel error of predicted torso center vs ground truth

---

## File Structure
```
yolo11-torso-center/
├── PLAN.md                     ← this file
├── pyproject.toml              ← uv project config
├── configs/
│   └── yolo11n-torso.yaml      ← 1-keypoint model config
├── scripts/
│   ├── prepare_dataset.py      ← COCO → torso-center dataset
│   ├── train.py                ← training entrypoint
│   ├── export_tflite.py        ← ONNX → TFLite INT8
│   └── validate.py             ← evaluate INT8 model
└── run.sh                      ← one-shot: setup + prepare + train + export
```

---

## Quick Start
```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Setup env + install deps
cd yolo11-torso-center
uv sync

# Run full pipeline
bash run.sh
```
