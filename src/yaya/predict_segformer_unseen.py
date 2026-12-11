"""Predict geological class distributions on UNLABELED RGB images using the
trained SegFormer-B2 V2+V3 ensemble bundle.

Place this script in src/yaya/ beside model_v2.py and model_v3.py.

Run from the repository root:
    python src/yaya/predict_segformer_unseen.py --weights "C:/path/to/segformer_V2_V3_ensemble.pt" --images "C:/path/to/unseen_images"

The supplied .pt bundle must have been created by the project's trusted
pack_unpack_segformer_ensemble.py helper. No ground-truth masks are needed.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from dataset import CLASSES, NUM_CLASSES
from model_v2 import HabitatSegFormer as SegFormerV2
from model_v3 import HabitatSegFormer as SegFormerV3

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Visualization colors only. The saved class-ID masks are the raw predictions.
COLORS = np.array([
    (0, 0, 0), (136, 76, 47), (248, 194, 82), (135, 197, 87),
    (183, 183, 183), (212, 107, 75), (178, 101, 151), (90, 90, 90),
    (102, 185, 203), (122, 92, 183), (202, 160, 91), (241, 231, 208),
], dtype=np.uint8)


def load_models(weights_path, device):
    # torch.load with weights_only=False is appropriate ONLY for checkpoints
    # created by your own team. Never load arbitrary untrusted .pt files.
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not all(
        name in checkpoint for name in ("segformer_v2", "segformer_v3")
    ):
        raise ValueError("Expected a team-created V2+V3 ensemble .pt bundle")
    models = []
    for key, ModelClass in (
        ("segformer_v2", SegFormerV2),
        ("segformer_v3", SegFormerV3),
    ):
        model = ModelClass()
        state = checkpoint[key]
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        models.append(model)
    return models


def image_to_tensor(path, device):
    rgb = Image.open(path).convert("RGB")
    pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    x = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0)
    h, w = x.shape[-2:]
    # Original model was trained on 267x267 images right/bottom-padded to 288x288.
    # Padding to a multiple of 32 supports other similarly-sized unseen tiles.
    pad_h, pad_w = (-h) % 32, (-w) % 32
    x = F.pad(x, (0, pad_w, 0, pad_h), value=0.0)
    return x.to(device), h, w


@torch.inference_mode()
def predict(models, image, h, w):
    probs = None
    for model in models:
        forward = model(image).float()
        mirrored = model(image.flip(-1)).float().flip(-1)
        if forward.shape[-2:] != image.shape[-2:]:
            forward = F.interpolate(forward, size=image.shape[-2:], mode="bilinear", align_corners=False)
        if mirrored.shape[-2:] != image.shape[-2:]:
            mirrored = F.interpolate(mirrored, size=image.shape[-2:], mode="bilinear", align_corners=False)
        current = forward.softmax(dim=1) + mirrored.softmax(dim=1)
        probs = current if probs is None else probs + current
    return probs[:, :, :h, :w].argmax(1)[0].to("cpu", dtype=torch.uint8).numpy()


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "class_id", "class_name", "pixel_count", "percentage"])
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Predict unseen images and class distributions with SegFormer V2+V3")
    ap.add_argument("--weights", type=Path, required=True, help="Your combined segformer_V2_V3_ensemble.pt file")
    ap.add_argument("--images", type=Path, required=True, help="Image file or folder containing unseen RGB images")
    ap.add_argument("--output", type=Path, default=Path("segformer_predictions"))
    args = ap.parse_args()

    if not args.weights.is_file():
        ap.error(f"Weights file not found: {args.weights}")
    if not args.images.exists():
        ap.error(f"Image path not found: {args.images}")
    files = ([args.images] if args.images.is_file() else sorted(
        p for p in args.images.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS
    ))
    files = [p for p in files if p.suffix.lower() in EXTENSIONS]
    if not files:
        ap.error("No supported images found")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    print(f"Device: {device} | Unseen images: {len(files)}", flush=True)
    models = load_models(args.weights, device)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    detail = []
    total = np.zeros(NUM_CLASSES, dtype=np.int64)
    for i, path in enumerate(files, 1):
        x, h, w = image_to_tensor(path, device)
        mask = predict(models, x, h, w)
        counts = np.bincount(mask.ravel(), minlength=NUM_CLASSES)
        total += counts
        relative = (path.relative_to(args.images) if args.images.is_dir() else Path(path.name))
        stem = output / relative.with_suffix("")
        stem.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(str(stem) + "_class_ids.png")
        Image.fromarray(COLORS[mask]).save(str(stem) + "_color_mask.png")
        for cls, count in enumerate(counts):
            detail.append((str(relative), cls, CLASSES[cls], int(count), round(100 * count / (h * w), 6)))
        if i == 1 or i % 20 == 0 or i == len(files):
            print(f"Predicted {i}/{len(files)} images", flush=True)
    save_csv(output / "per_image_class_distribution.csv", detail)
    summary = [
        ("ALL_IMAGES", cls, CLASSES[cls], int(count), round(100 * count / total.sum(), 6))
        for cls, count in enumerate(total)
    ]
    save_csv(output / "overall_class_distribution.csv", summary)
    print("\nOverall predicted pixel distribution:")
    for _, _, name, count, pct in summary:
        print(f"  {name:26} {pct:7.3f}% ({count:,} pixels)")
    print(f"\nSaved class-ID masks, color masks, and CSVs to {output}")
    print("These percentages are PREDICTIONS on unlabeled images, not accuracy scores.")


if __name__ == "__main__":
    main()
