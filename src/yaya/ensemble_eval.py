"""Evaluate the best V2 + V3 SegFormer ensemble with horizontal-flip TTA.

Requires pretrained/fine-tuned weights at:
  results/experiment_2/best_model.pth
  results/experiment_3/best_model.pth

Run from the repository root:
  python src/yaya/ensemble_eval.py

Only evaluates validation labels. Does not train or reconstruct lost weights.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import HabitatDataset, NUM_CLASSES, IGNORE_INDEX
from model_v2 import HabitatSegFormer as ModelV2
from model_v3 import HabitatSegFormer as ModelV3

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_cls, checkpoint):
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing trained weights: {checkpoint}\n"
            "The original Colab weights were lost. Source code alone does not "
            "recreate trained model weights."
        )
    network = model_cls().to(DEVICE)
    network.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    network.eval()
    return network


def tta_probabilities(network, images):
    # Same probability-based horizontal-flip TTA used for the 56.97% result.
    normal = network(images).float().softmax(dim=1)
    flipped = network(images.flip(-1)).float().softmax(dim=1).flip(-1)
    return (normal + flipped) / 2


def main():
    v2 = load_model(ModelV2, RESULTS / "experiment_2" / "best_model.pth")
    v3 = load_model(ModelV3, RESULTS / "experiment_3" / "best_model.pth")

    loader = DataLoader(
        HabitatDataset("val", augment=False),
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            # Average probabilities from both models, each with a flipped view.
            probabilities = (tta_probabilities(v2, images) + tta_probabilities(v3, images)) / 2
            predictions = probabilities.argmax(dim=1)
            valid = targets != IGNORE_INDEX
            ids = targets[valid] * NUM_CLASSES + predictions[valid]
            counts = torch.bincount(ids, minlength=NUM_CLASSES ** 2)
            confusion += counts.reshape(NUM_CLASSES, NUM_CLASSES).cpu()

    cm = confusion.numpy()
    intersection = np.diag(cm)
    union = cm.sum(axis=0) + cm.sum(axis=1) - intersection
    eligible = union > 0
    eligible[0] = False  # Border pixels are ignored.
    class_iou = np.divide(intersection, union, out=np.zeros(NUM_CLASSES), where=union > 0)
    pixel_accuracy = intersection.sum() / cm.sum()
    miou = class_iou[eligible].mean()
    four_habitat_miou = class_iou[[1, 2, 6, 8]].mean()

    print(f"Device: {DEVICE}")
    print(f"Validation pixel accuracy: {pixel_accuracy:.4%}")
    print(f"Validation mIoU (historical definition): {miou:.4%}")
    print(f"Four-habitat mIoU: {four_habitat_miou:.4%}")
    print(f"Dome IoU: {class_iou[6]:.4%}")


if __name__ == "__main__":
    main()
