"""Predict terrain masks at original image dimensions using overlapping tiles."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .data import CLASSES, COLORS
from .train import device_for, load_checkpoint, positive, supported_logits


def starts(length, tile, stride):
    return sorted(set(range(0, max(length - tile, 0) + 1, stride)) | {max(length - tile, 0)})


def predict_image(model, image, device, tile, active_classes):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = rgb.shape[:2]
    scores = np.zeros((len(CLASSES), height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)
    with torch.inference_mode():
        for y in starts(height, tile, max(tile // 2, 1)):
            for x in starts(width, tile, max(tile // 2, 1)):
                crop = rgb[y:y + tile, x:x + tile]
                h, w = crop.shape[:2]
                inputs = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).unsqueeze(0).to(device)
                inputs = F.pad(inputs, (0, tile - w, 0, tile - h), mode="replicate")
                logits = supported_logits(model(inputs), active_classes)
                probabilities = logits.softmax(1)[0, :, :h, :w].cpu().numpy()
                scores[:, y:y + h, x:x + w] += probabilities
                counts[y:y + h, x:x + w] += 1
    scores /= counts[None]
    return scores.argmax(0).astype(np.uint8), scores.max(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=positive, default=4)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory")
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    with Image.open(args.image) as image:
        if image.mode != "RGB":
            parser.error("Expected RGB imagery; grayscale/multispectral inputs require a separate validated pipeline")
        mask, confidence = predict_image(model, image, device, config["image_size"], config["active_classes"])
        rgb = np.array(image)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.output_dir / "labels.png")
    Image.fromarray(COLORS[mask]).save(args.output_dir / "terrain.png")
    Image.fromarray((.6 * rgb + .4 * COLORS[mask]).astype(np.uint8)).save(args.output_dir / "overlay.png")
    np.save(args.output_dir / "max_softmax.npy", confidence)
    metadata = {"image": str(args.image.resolve()), "checkpoint": str(args.checkpoint.resolve()),
                "classes": list(CLASSES), "active_classes": config["active_classes"],
                "smoke_checkpoint": config["smoke_test"], "height": mask.shape[0], "width": mask.shape[1],
                "interpretation": "Terrain predictions. Maximum softmax is uncalibrated and does not establish reliability under domain shift. No Mars validation has been performed."}
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved terrain mask, overlay, and uncalibrated scores to {args.output_dir}")


if __name__ == "__main__":
    main()
