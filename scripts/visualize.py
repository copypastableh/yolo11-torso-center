"""
visualize.py — Draw the predicted torso-center keypoint on sample images.

Produces a grid of example images with:
  • Green dot  = predicted torso-center
  • Red dot    = ground-truth torso-center
  • Yellow box = predicted bounding box

Usage:
    uv run python scripts/visualize.py [--model ./export/model_int8.tflite]
    uv run python scripts/visualize.py --n 16 --out examples_grid.png
    uv run python scripts/visualize.py --save-individual --out-dir ./examples
"""

import argparse
import glob
import math
import os
from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 96


def load_tflite_model(model_path: str):
    """Load a TFLite model and allocate tensors."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def predict(interpreter, image_bgr: np.ndarray):
    """
    Run inference on a single image.

    Returns:
        pred_x, pred_y : predicted keypoint in pixel coords (0–96)
        conf           : detection confidence
        bbox           : (x1, y1, x2, y2) in pixel coords
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    input_dtype = input_details[0]["dtype"]
    if input_dtype == np.int8:
        scale = input_details[0]["quantization_parameters"]["scales"][0]
        zp = input_details[0]["quantization_parameters"]["zero_points"][0]
        img_in = (img.astype(np.float32) / 255.0 / scale + zp).astype(np.int8)
    else:
        img_in = img.astype(np.float32) / 255.0

    img_in = np.expand_dims(img_in, 0)  # NHWC
    interpreter.set_tensor(input_details[0]["index"], img_in)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])

    # Dequantize if INT8 output
    out_dtype = output_details[0]["dtype"]
    if out_dtype == np.int8:
        out_scale = output_details[0]["quantization_parameters"]["scales"][0]
        out_zp = output_details[0]["quantization_parameters"]["zero_points"][0]
        output = (output.astype(np.float32) - out_zp) * out_scale

    # Shape: (1, 8, N_anchors)
    # Rows: [cx, cy, w, h, conf, kp_x, kp_y, kp_conf]
    # All spatial values in pixel coords (0–96)
    out = output.squeeze(0)  # (8, N)
    best_idx = np.argmax(out[4, :])
    conf = float(out[4, best_idx])
    cx, cy, w, h = out[0, best_idx], out[1, best_idx], out[2, best_idx], out[3, best_idx]
    kp_x, kp_y = float(out[5, best_idx]), float(out[6, best_idx])

    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    return kp_x, kp_y, conf, (x1, y1, x2, y2)


def draw_result(image_bgr: np.ndarray, pred_xy, gt_xy=None, bbox=None, conf=None):
    """
    Draw prediction on image.

    Args:
        image_bgr : original image (will be resized to display size)
        pred_xy   : (x, y) predicted keypoint in 0–96 coords
        gt_xy     : (x, y) ground-truth keypoint in 0–96 coords (optional)
        bbox      : (x1, y1, x2, y2) in 0–96 coords (optional)
        conf      : confidence score (optional)

    Returns:
        Annotated image (DISPLAY_SIZE × DISPLAY_SIZE)
    """
    DISPLAY_SIZE = 192  # upscale for visibility
    scale = DISPLAY_SIZE / IMG_SIZE

    vis = cv2.resize(image_bgr, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST)

    # Draw bounding box (yellow)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        pt1 = (int(x1 * scale), int(y1 * scale))
        pt2 = (int(x2 * scale), int(y2 * scale))
        cv2.rectangle(vis, pt1, pt2, (0, 255, 255), 1)

    # Draw ground-truth keypoint (red circle, hollow)
    if gt_xy is not None:
        gx, gy = int(gt_xy[0] * scale), int(gt_xy[1] * scale)
        cv2.circle(vis, (gx, gy), 6, (0, 0, 255), 2)

    # Draw predicted keypoint (green filled circle)
    px, py = int(pred_xy[0] * scale), int(pred_xy[1] * scale)
    cv2.circle(vis, (px, py), 5, (0, 255, 0), -1)
    cv2.circle(vis, (px, py), 5, (0, 180, 0), 1)

    # Draw confidence text
    if conf is not None:
        label = f"{conf:.2f}"
        cv2.putText(vis, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # Draw error line (white dashed)
    if gt_xy is not None:
        gx, gy = int(gt_xy[0] * scale), int(gt_xy[1] * scale)
        err = math.sqrt((pred_xy[0] - gt_xy[0]) ** 2 + (pred_xy[1] - gt_xy[1]) ** 2)
        cv2.line(vis, (px, py), (gx, gy), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, f"{err:.1f}px", (4, DISPLAY_SIZE - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)

    return vis


def make_grid(images, ncols=4, pad=4, bg_color=(40, 40, 40)):
    """Arrange a list of images into a grid with padding."""
    n = len(images)
    if n == 0:
        return np.zeros((100, 100, 3), dtype=np.uint8)

    nrows = math.ceil(n / ncols)
    h, w = images[0].shape[:2]

    grid_h = nrows * h + (nrows + 1) * pad
    grid_w = ncols * w + (ncols + 1) * pad
    grid = np.full((grid_h, grid_w, 3), bg_color, dtype=np.uint8)

    for idx, img in enumerate(images):
        r, c = divmod(idx, ncols)
        y = pad + r * (h + pad)
        x = pad + c * (w + pad)
        grid[y : y + h, x : x + w] = img

    return grid


def main():
    parser = argparse.ArgumentParser(
        description="Visualize torso-center predictions on example images"
    )
    parser.add_argument("--model", type=str, default="./export/model_int8.tflite",
                        help="TFLite model path")
    parser.add_argument("--val-images", type=str, default="./dataset/images/val",
                        help="Validation images directory")
    parser.add_argument("--val-labels", type=str, default="./dataset/labels/val",
                        help="Validation labels directory")
    parser.add_argument("--n", type=int, default=16,
                        help="Number of example images to show")
    parser.add_argument("--out", type=str, default="./examples_grid.png",
                        help="Output path for the grid image")
    parser.add_argument("--save-individual", action="store_true",
                        help="Also save individual annotated images")
    parser.add_argument("--out-dir", type=str, default="./examples",
                        help="Directory for individual images (with --save-individual)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sample selection")
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    interpreter = load_tflite_model(str(model_path))

    image_paths = sorted(glob.glob(os.path.join(args.val_images, "*.jpg")))
    if not image_paths:
        raise FileNotFoundError(f"No images in {args.val_images}")

    # Select random subset
    rng = np.random.default_rng(args.seed)
    n = min(args.n, len(image_paths))
    indices = rng.choice(len(image_paths), size=n, replace=False)
    selected = [image_paths[i] for i in sorted(indices)]

    annotated = []
    errors = []

    for img_path in selected:
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Resize to model input for display
        img_96 = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Predict
        kp_x, kp_y, conf, bbox = predict(interpreter, img)

        # Ground truth (if available)
        label_path = Path(args.val_labels) / (Path(img_path).stem + ".txt")
        gt_xy = None
        if label_path.exists():
            with open(label_path) as f:
                parts = f.readline().strip().split()
            if len(parts) >= 7:
                gt_xy = (float(parts[5]) * IMG_SIZE, float(parts[6]) * IMG_SIZE)

        vis = draw_result(img_96, (kp_x, kp_y), gt_xy=gt_xy, bbox=bbox, conf=conf)
        annotated.append(vis)

        if gt_xy is not None:
            err = math.sqrt((kp_x - gt_xy[0]) ** 2 + (kp_y - gt_xy[1]) ** 2)
            errors.append(err)

    # Save grid
    ncols = min(4, n)
    grid = make_grid(annotated, ncols=ncols)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"Grid saved to: {out_path}")

    # Save individual images
    if args.save_individual:
        ind_dir = Path(args.out_dir).resolve()
        ind_dir.mkdir(parents=True, exist_ok=True)
        for i, (vis, img_path) in enumerate(zip(annotated, selected)):
            stem = Path(img_path).stem
            cv2.imwrite(str(ind_dir / f"{stem}.png"), vis)
        print(f"Individual images saved to: {ind_dir}/")

    # Summary
    if errors:
        errs = np.array(errors)
        print(f"\n{len(errs)} samples — mean error: {errs.mean():.2f}px, "
              f"median: {np.median(errs):.2f}px, "
              f"<5px: {(errs < 5).mean() * 100:.1f}%, "
              f"<10px: {(errs < 10).mean() * 100:.1f}%")

    print("\nLegend: green dot = prediction, red circle = ground truth, "
          "yellow box = detection, white line = error")


if __name__ == "__main__":
    main()
