"""
validate.py — Run the INT8 TFLite model on the val set and report
mean pixel error for torso-center predictions.

Usage:
    uv run python scripts/validate.py [--model ./export/model_int8.tflite]
"""

import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

IMG_SIZE = 96


def load_tflite_model(model_path: str):
    """Load a TFLite model and allocate tensors."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def predict_tflite(interpreter, image: np.ndarray) -> np.ndarray:
    """Run inference on a single 96×96 image. Returns dequantized float output tensor."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_dtype = input_details[0]["dtype"]
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    if input_dtype == np.int8:
        # INT8 quantized: scale and zero-point
        scale = input_details[0]["quantization_parameters"]["scales"][0]
        zp = input_details[0]["quantization_parameters"]["zero_points"][0]
        img = img.astype(np.float32) / 255.0
        img = (img / scale + zp).astype(np.int8)
    else:
        img = img.astype(np.float32) / 255.0

    img = np.expand_dims(img, axis=0)  # NHWC
    interpreter.set_tensor(input_details[0]["index"], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])

    # Dequantize INT8 output to float
    out_dtype = output_details[0]["dtype"]
    if out_dtype == np.int8:
        out_scale = output_details[0]["quantization_parameters"]["scales"][0]
        out_zp = output_details[0]["quantization_parameters"]["zero_points"][0]
        output = (output.astype(np.float32) - out_zp) * out_scale

    return output


def main():
    parser = argparse.ArgumentParser(description="Validate INT8 torso-center model")
    parser.add_argument("--model", type=str, default="./export/model_int8.tflite")
    parser.add_argument("--val-images", type=str, default="./dataset/images/val")
    parser.add_argument("--val-labels", type=str, default="./dataset/labels/val")
    parser.add_argument("--max-samples", type=int, default=5000)
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    interpreter = load_tflite_model(str(model_path))

    image_paths = sorted(glob.glob(os.path.join(args.val_images, "*.jpg")))
    if not image_paths:
        raise FileNotFoundError(f"No images in {args.val_images}")

    errors_px = []
    n = min(len(image_paths), args.max_samples)
    for img_path in tqdm(image_paths[:n], desc="Validating"):
        label_path = Path(args.val_labels) / (Path(img_path).stem + ".txt")
        if not label_path.exists():
            continue

        # Read ground truth
        with open(label_path) as f:
            parts = f.readline().strip().split()
        if len(parts) < 8:
            continue
        gt_x = float(parts[5]) * IMG_SIZE  # normalised → pixel
        gt_y = float(parts[6]) * IMG_SIZE

        # Predict
        img = cv2.imread(img_path)
        if img is None:
            continue
        output = predict_tflite(interpreter, img)

        # Parse output — YOLO pose output shape: (1, 8, N_anchors)
        # 8 = [x_center, y_center, w, h, cls_conf, kp_x, kp_y, kp_conf]
        # All values are in pixel coordinates (0–96 range), NOT normalised.
        out = output.squeeze(0)  # shape (8, N)
        if out.ndim == 2 and out.shape[0] == 8:
            # Find detection with highest class confidence (index 4)
            best_idx = np.argmax(out[4, :])
            # Keypoint coords are at indices 5 and 6, already in pixels
            pred_x = out[5, best_idx]
            pred_y = out[6, best_idx]
        else:
            continue

        err = np.sqrt((pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2)
        errors_px.append(err)

    if errors_px:
        errors_px = np.array(errors_px)
        print(f"\nResults on {len(errors_px)} samples:")
        print(f"  Mean pixel error:   {errors_px.mean():.2f} px")
        print(f"  Median pixel error: {np.median(errors_px):.2f} px")
        print(f"  Std pixel error:    {errors_px.std():.2f} px")
        print(f"  <5px accuracy:      {(errors_px < 5).mean() * 100:.1f}%")
        print(f"  <10px accuracy:     {(errors_px < 10).mean() * 100:.1f}%")
    else:
        print("No valid samples to evaluate.")


if __name__ == "__main__":
    main()
