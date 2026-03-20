"""
train.py — Train YOLO11n-pose (1 keypoint: torso center) at 96×96.

Usage:
    uv run python scripts/train.py [--data ./dataset/data.yaml] [--epochs 100]
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLO11n torso-center model")
    parser.add_argument("--data", type=str, default="./dataset/data.yaml",
                        help="Path to data.yaml")
    parser.add_argument("--cfg", type=str, default="./configs/yolo11n-torso.yaml",
                        help="Model config YAML")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--imgsz", type=int, default=96)
    parser.add_argument("--project", type=str, default="./runs")
    parser.add_argument("--name", type=str, default="torso-center")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cpu', '0', '0,1', 'mps', etc. Auto-detected if omitted.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    cfg_path = Path(args.cfg).resolve()

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {data_path}\n"
            "Run `uv run python scripts/prepare_dataset.py` first."
        )

    # Build model from config (random weights — no pretrained for 96×96 / 1-kpt)
    print(f"Building model from {cfg_path}")
    model = YOLO(str(cfg_path))

    # Train
    train_kwargs = dict(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        workers=args.workers,
        exist_ok=True,
        verbose=True,
        # Augmentation tuned for small input
        degrees=10.0,
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.1,
        # Learning rate
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=5,
        # Pose-specific
        pose=12.0,        # pose loss gain
        kobj=1.0,         # keypoint obj loss gain
    )

    if args.device is not None:
        train_kwargs["device"] = args.device

    if args.resume:
        train_kwargs["resume"] = True

    results = model.train(**train_kwargs)
    print(f"\nTraining complete. Best model: {results.save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
