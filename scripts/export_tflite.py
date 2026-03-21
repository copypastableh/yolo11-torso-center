"""
export_tflite.py — Export trained YOLO11n-torso model to INT8 TFLite.

Pipeline: PyTorch (.pt) → ONNX → TFLite (float32) → TFLite (INT8)

The INT8 quantization uses a representative calibration dataset built
from a random subset of training images.

Usage:
    uv run python scripts/export_tflite.py [--weights ./runs/torso-center/weights/best.pt]
"""

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 96


def build_representative_dataset(image_dir: str, n_samples: int = 200):
    """
    Returns a generator function that yields calibration data for TFLite
    INT8 post-training quantization.
    """
    image_paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))
    if not image_paths:
        raise FileNotFoundError(f"No jpg images found in {image_dir}")

    # Deterministic subset
    rng = np.random.default_rng(42)
    indices = rng.choice(len(image_paths), size=min(n_samples, len(image_paths)), replace=False)
    selected = [image_paths[i] for i in indices]

    def representative_gen():
        for path in selected:
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype(np.float32) / 255.0
            # Add batch dimension: (1, H, W, C) — TFLite uses NHWC
            yield [np.expand_dims(img, axis=0)]

    return representative_gen


def export_onnx(weights_path: Path, out_dir: Path) -> Path:
    """Export PyTorch model to ONNX via ultralytics."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    onnx_path = model.export(format="onnx", imgsz=IMG_SIZE, simplify=True)
    return Path(onnx_path)


def onnx_to_tflite_float(onnx_path: Path, out_dir: Path) -> Path:
    """Convert ONNX → TFLite (float32) using tf.lite."""
    import tensorflow as tf
    import onnx
    from onnx_tf.backend import prepare  # onnx-tf

    # Load ONNX
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Convert to TF SavedModel
    tf_rep = prepare(onnx_model)
    saved_model_dir = out_dir / "saved_model"
    tf_rep.export_graph(str(saved_model_dir))

    # Convert SavedModel → TFLite float32
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    tflite_model = converter.convert()
    float_path = out_dir / "model_float32.tflite"
    float_path.write_bytes(tflite_model)
    print(f"  Float32 TFLite: {float_path} ({float_path.stat().st_size / 1024:.0f} KB)")
    return float_path


def export_via_ultralytics(weights_path: Path, out_dir: Path) -> Path:
    """
    Use ultralytics built-in TFLite export (preferred path).
    Ultralytics handles ONNX → TF SavedModel → TFLite internally.
    """
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    tflite_path = model.export(format="tflite", imgsz=IMG_SIZE)
    return Path(tflite_path)


def quantize_int8(
    float_tflite_path: Path,
    calibration_image_dir: str,
    out_dir: Path,
    n_calibration: int = 200,
) -> Path:
    """Post-training INT8 quantization of a TFLite model."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(
        str(float_tflite_path.parent / "saved_model")
        if (float_tflite_path.parent / "saved_model").exists()
        else str(float_tflite_path)
    )

    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = build_representative_dataset(
        calibration_image_dir, n_calibration
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    int8_model = converter.convert()
    int8_path = out_dir / "model_int8.tflite"
    int8_path.write_bytes(int8_model)
    print(f"  INT8 TFLite: {int8_path} ({int8_path.stat().st_size / 1024:.0f} KB)")
    return int8_path


def quantize_from_tflite(
    weights_path: Path,
    calibration_image_dir: str,
    out_dir: Path,
    n_calibration: int = 200,
) -> Path:
    """
    Full pipeline: PT → SavedModel (via ultralytics) → quantized TFLite.

    Produces two models:
      1. model_int8.tflite — dynamic-range quantisation (weights INT8,
         activations float).  Small model, full accuracy.
      2. model_full_int8.tflite — full INT8 quantisation with
         representative-dataset calibration.  Slightly smaller but may
         lose accuracy on confidence/keypoint channels.
    """
    import tensorflow as tf

    # Step 1: Export to SavedModel via ultralytics
    print("Step 1: Exporting to SavedModel via ultralytics...")
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    saved_model_path = model.export(format="saved_model", imgsz=IMG_SIZE)
    saved_model_dir = Path(saved_model_path)
    print(f"  SavedModel: {saved_model_dir}")

    # Step 2a: Dynamic-range quantisation (recommended)
    print("Step 2a: Dynamic-range quantisation (weights INT8)...")
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    dr_model = converter.convert()
    int8_path = out_dir / "model_int8.tflite"
    int8_path.write_bytes(dr_model)
    print(f"  Dynamic-range TFLite: {int8_path} ({int8_path.stat().st_size / 1024:.0f} KB)")

    # Step 2b: Full INT8 quantisation (optional, for fully-integer HW)
    print("Step 2b: Full INT8 quantisation (representative dataset)...")
    converter2 = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter2.optimizations = [tf.lite.Optimize.DEFAULT]
    converter2.representative_dataset = build_representative_dataset(
        calibration_image_dir, n_calibration
    )
    converter2.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
        tf.lite.OpsSet.TFLITE_BUILTINS,  # allow float fallback
    ]
    converter2.inference_input_type = tf.int8
    converter2.inference_output_type = tf.float32  # keep output float
    full_int8_model = converter2.convert()
    full_int8_path = out_dir / "model_full_int8.tflite"
    full_int8_path.write_bytes(full_int8_model)
    print(f"  Full INT8 TFLite: {full_int8_path} ({full_int8_path.stat().st_size / 1024:.0f} KB)")

    # Step 3: Float32 reference model
    print("Step 3: Float32 reference model...")
    converter3 = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    float_model = converter3.convert()
    float_path = out_dir / "model_float32.tflite"
    float_path.write_bytes(float_model)
    print(f"  Float32 TFLite: {float_path} ({float_path.stat().st_size / 1024:.0f} KB)")

    return int8_path


def main():
    parser = argparse.ArgumentParser(description="Export YOLO11n-torso to INT8 TFLite")
    parser.add_argument("--weights", type=str,
                        default="./runs/pose/runs/torso-center/weights/best.pt",
                        help="Trained model weights (.pt)")
    parser.add_argument("--calibration-dir", type=str,
                        default="./dataset/images/train",
                        help="Directory with calibration images for INT8")
    parser.add_argument("--out-dir", type=str, default="./export",
                        help="Output directory for exported models")
    parser.add_argument("--n-calibration", type=int, default=200,
                        help="Number of calibration images for INT8 quantization")
    args = parser.parse_args()

    weights = Path(args.weights).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not weights.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights}\n"
            "Run `uv run python scripts/train.py` first."
        )

    cal_dir = Path(args.calibration_dir).resolve()
    if not cal_dir.exists():
        raise FileNotFoundError(f"Calibration image dir not found: {cal_dir}")

    print("=== Export to INT8 TFLite ===")
    int8_path = quantize_from_tflite(
        weights, str(cal_dir), out_dir, args.n_calibration
    )
    print(f"\nDone! INT8 model at: {int8_path}")


if __name__ == "__main__":
    main()
