"""Compute native-pixel distributions for Yaya's single SegFormer-B2 V3 model."""

import argparse
import csv
import sys
from collections import defaultdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
import numpy as np
import torch
from PIL import Image
from scipy.stats import entropy
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
RESULTS = HERE
ROOT = HERE.parents[2]
MODEL_DIR = ROOT / "src" / "yaya"
MSL = ROOT / "data" / "msl-images"
plt.style.use(HERE.parent / "stylesheet.mplstyle")
sys.path.insert(0, str(MODEL_DIR))
from dataset_v3 import CLASSES, MEAN, STD
from model_v3 import HabitatSegFormer


class CheckpointV3(HabitatSegFormer):
    """Use Yaya's V3 forward method with a B2 initialized from the local bundle."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        config = SegformerConfig(
            depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512],
            decoder_hidden_size=768, classifier_dropout_prob=0.30, num_labels=len(CLASSES),
        )
        self.network = SegformerForSemanticSegmentation(config)


def pajonales_samples():
    root = ROOT / "data" / "pajonales"
    with (MODEL_DIR / "results" / "image_groups.csv").open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(Path(r["image"]).stem.removeprefix("6p9cmVis")))
    for row in rows:
        path = root / "ImageData/6cm/Vis" / row["image"]
        index = int(path.stem.removeprefix("6p9cmVis")) - 1
        with Image.open(root / "LabelData/6cm/Vis" / row["mask"]) as source:
            labels = np.asarray(source)
        yield path, labels, {"source_index": index, "filename": path.name}


def msl_samples(split):
    keys = (MSL / f"{split}-calibrated-shuffled.txt").read_text().splitlines()
    entries = (line.split() for line in keys)
    ground_horizon = ((key, label) for key, label in entries if label in {"8", "9"})
    for index, (key, label) in enumerate(ground_horizon):
        if label == "8":
            yield MSL / key, None, {"source_index": index, "filename": key,
                                    "sol": int(Path(key).name[:4]), "class_id": 8}


@torch.inference_mode()
def infer(samples, model, device, batch_size):
    reference = np.zeros(len(CLASSES), dtype=np.int64)
    predicted = np.zeros_like(reference)
    mean = torch.tensor(MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(STD, device=device).view(3, 1, 1)
    records = []
    while batch := list(islice(samples, batch_size)):
        groups = defaultdict(list)
        batch_records = [None] * len(batch)
        for i, (path, labels, meta) in enumerate(batch):
            with Image.open(path) as source:
                rgb = np.array(source.convert("RGB"))
            h, w = rgb.shape[:2]
            if labels is not None:
                if labels.shape != (h, w) or labels.max() >= len(CLASSES) or labels.min() < 0:
                    raise ValueError(f"Invalid reference mask for {path}")
                reference += np.bincount(labels.ravel(), minlength=len(CLASSES))
            # Match the unseen-image script: pad each image to its own multiple of 32.
            groups[(h + (-h) % 32, w + (-w) % 32)].append((i, rgb, meta))

        for (height, width), group in groups.items():
            inputs = []
            for _, rgb, _ in group:
                h, w = rgb.shape[:2]
                image = torch.from_numpy(rgb).to(device, dtype=torch.float32).permute(2, 0, 1) / 255
                inputs.append(F.pad((image - mean) / std, (0, width - w, 0, height - h)))
            masks = model(torch.stack(inputs)).argmax(1).to(torch.uint8).cpu().numpy()
            for mask, (i, rgb, meta) in zip(masks, group, strict=True):
                h, w = rgb.shape[:2]
                native = mask[:h, :w].copy()
                predicted += np.bincount(native.ravel(), minlength=len(CLASSES))
                batch_records[i] = {**meta, "mask": native}
        records.extend(batch_records)
        if len(records) % 512 == 0:
            print(f"  {len(records):,} images", flush=True)
    return records, reference, predicted


def plot_distribution(path, title, image_count, counts, classes, x_max, color, kl):
    shares = counts / counts.sum()
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.subplots_adjust(left=0.27, right=0.92, top=0.86, bottom=0.12)
    
    ax.barh(y, shares, color=color, height=0.67, zorder=2)
    
    ax.set_yticks(y, classes)
    ax.set_ylim(len(classes) - 0.4, -0.6)
    ax.set_xlim(0, x_max)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of pixels", labelpad=8)
    ax.grid(axis="x", color="#dde2e5", linewidth=0.8, zorder=0)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    fig.text(0.055, 0.943, title, weight="bold", fontsize=18)
    if kl is not None:
        fig.text(0.055, 0.895, f"{image_count:,} images  ·  {counts.sum():,} source pixels  ·  " + f"KL(Pajonales labels ‖ predictions) = {kl:.3f} bits",
             fontsize=10, color="#425463")
    else:
        fig.text(0.055, 0.895, f"{image_count:,} images  ·  {counts.sum():,} source pixels",
             fontsize=10, color="#425463")
    for row, share in enumerate(shares):
        label = "0%" if share == 0 else ("<0.01%" if share < 0.0001 else f"{share:.2%}")
        ax.annotate(label, (share, row), xytext=(5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, color="#111111")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = torch.device(args.device)
    classes = CLASSES
    model = CheckpointV3()
    checkpoint = torch.load(MODEL_DIR / "segformer_V2_V3_ensemble.pt",
                            weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["segformer_v3"], strict=True)
    del checkpoint
    model.to(device).eval()
    print(f"Loaded segformer_v3 on {device} (single forward pass)", flush=True)
    RESULTS.mkdir(exist_ok=True)
    pajonales_reference = None
    with TemporaryDirectory(dir=RESULTS) as tmp:
        stage = Path(tmp)
        plots = []
        distributions = []
        ground_image_count = 0
        ground_pixels = np.zeros(len(classes), dtype=np.int64)
        for dataset in ("pajonales", "train", "val", "test"):
            print(f"Running {dataset} on {device}", flush=True)
            is_pajonales = dataset == "pajonales"
            samples = pajonales_samples() if is_pajonales else msl_samples(dataset)
            records, reference, predicted = infer(samples, model, device, args.batch_size)
            name = dataset if is_pajonales else f"msl-ground-{dataset}"
            if is_pajonales:
                pajonales_reference = reference
                if reference.sum() != predicted.sum():
                    raise ValueError("Pajonales reference and prediction pixel totals differ")
                kl = entropy(reference, qk=predicted, base=2) # bits as entropy unit
                plots.extend([
                    ("pajonales-labels", "Salar de Pajonales · reference labels", len(records), reference, "midnightblue", None),
                    ("pajonales-predicted", "Salar de Pajonales · SegFormer V3 predictions", len(records), predicted, "coral", kl),
                ])
                distributions.append(("pajonales-labels", len(records), reference))
            else:
                ground_image_count += len(records)
                ground_pixels += predicted
            distributions.append((f"{name}-predicted", len(records), predicted))
            joblib.dump({"classes": classes, "records": records},
                        stage / f"{name}-predictions.joblib", compress=3)
            print(f"{dataset}: {len(records):,} images, {predicted.sum():,} pixels", flush=True)
            del records
        kl_msl = entropy(pajonales_reference, qk=ground_pixels, base=2)
        distributions.append(("msl-ground-predicted", ground_image_count, ground_pixels))
        with (stage / "class-distributions.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset", "images", "total_pixels", "class_id", "class_name", "pixels", "share"])
            for dataset, images, counts in distributions:
                total = counts.sum()
                for i, count in enumerate(counts):
                    writer.writerow([dataset, images, total, i, classes[i], count, count / total])
        plots.append(("msl-ground-predicted", "Curiosity rover ground · SegFormer V3 predictions", ground_image_count,
                      ground_pixels, "#ac552f", kl_msl))


        largest = max(p[3].max() / p[3].sum() for p in plots)
        x_max = min(1+0.2, largest+0.2)
        for name, title, image_count, counts, color, kl in plots:
            plot_distribution(stage / f"{name}.png", title, image_count, counts, classes, x_max, color, kl)
            print(f"{name}: {counts.tolist()}", flush=True)
        for path in stage.iterdir():
            path.replace(RESULTS / path.name)


if __name__ == "__main__":
    main()
