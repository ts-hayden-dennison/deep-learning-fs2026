"""Compute native-pixel distributions for Korina's DAE-DeepLab model."""

import argparse
import csv
import sys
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "microhabitat-results"
ROOT = HERE.parents[2]
MODEL_DIR = HERE / "deep-learning-fs2026-korina-nn" / "src" / "kb_bestmodel"
MSL = ROOT / "data" / "msl-images"
plt.style.use(HERE.parent / "stylesheet.mplstyle")
sys.path.insert(0, str(MODEL_DIR))
from bestmodel import CLASSES, DAEDeepLab


def pajonales_samples():
    root = ROOT / "data" / "pajonales"
    paths = (root / "ImageData/6cm/Vis").glob("6p9cmVis*.png")
    for path in sorted(paths, key=lambda p: int(p.stem.removeprefix("6p9cmVis"))):
        tile = int(path.stem.removeprefix("6p9cmVis"))
        with Image.open(root / "LabelData/6cm/Vis" / f"6p9cmVisLabel{tile}.png") as source:
            labels = np.asarray(source)
        yield path, labels, {"source_index": tile - 1, "filename": path.name}


def msl_samples(split):
    keys = (MSL / f"{split}-calibrated-shuffled.txt").read_text().splitlines()
    entries = (line.split() for line in keys)
    ground_horizon = ((key, label) for key, label in entries if label in {"8", "9"})
    for index, (key, label) in enumerate(ground_horizon):
        if label == "8":
            yield MSL / key, None, {"source_index": index, "filename": key,
                                    "sol": int(Path(key).name[:4]), "class_id": 8}


@torch.inference_mode()
def infer(samples, model, device, batch_size, size, mean, std):
    reference = np.zeros(len(CLASSES), dtype=np.int64)
    predicted = np.zeros_like(reference)
    records = []
    while batch := list(islice(samples, batch_size)):
        inputs, dimensions = [], []
        for path, labels, _ in batch:
            with Image.open(path) as source:
                rgb = source.convert("RGB")
                dimensions.append(rgb.size)
                if labels is not None:
                    if labels.shape != rgb.size[::-1] or labels.max() >= len(CLASSES) or labels.min() < 0:
                        raise ValueError(f"Invalid reference mask for {path}")
                    reference += np.bincount(labels.ravel(), minlength=len(CLASSES))
                    # BeranFinalScriptClean.SegmentationDataset resizes the RGB image with Pillow.
                    rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
                image = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).contiguous().float() / 255
            if labels is None:
                # evaluate_msl.preprocess_image resizes the unit-range tensor instead.
                image = F.interpolate(image[None], size=(size, size), mode="bilinear",
                                      align_corners=False)[0]
            inputs.append((image - mean) / std)

        masks = model(torch.stack(inputs).to(device)).argmax(1).to(torch.uint8).cpu().numpy()
        for mask, native_size, (_, _, meta) in zip(masks, dimensions, batch, strict=True):
            native = np.array(Image.fromarray(mask).resize(native_size, Image.Resampling.NEAREST))
            predicted += np.bincount(native.ravel(), minlength=len(CLASSES))
            records.append({**meta, "mask": native})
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
    parser.add_argument("--batch-size", type=int, default=8, help="Pajonales inference batch size")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = torch.device(args.device)
    classes = CLASSES
    torch.set_num_threads(2)
    checkpoint = torch.load(HERE / "best_dae_deeplab_bs16_lr1e-4_noaug.pt",
                            weights_only=True, map_location="cpu")
    size = checkpoint["image_size"]
    if checkpoint["model_name"] != "dae_deeplab" or checkpoint["classes"] != classes or size != 224:
        raise ValueError("Expected the 224-pixel DAE-DeepLab checkpoint with Korina's class order")
    mean = torch.tensor(checkpoint["imagenet_mean"]).view(3, 1, 1)
    std = torch.tensor(checkpoint["imagenet_std"]).view(3, 1, 1)
    model = DAEDeepLab(num_classes=checkpoint["num_classes"], pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    print(f"Loaded DAE-DeepLab epoch {checkpoint['best_epoch']} on {device}", flush=True)
    del checkpoint
    model.to(device).eval()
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
            # Korina's evaluate_msl.py runs one ground image per forward pass.
            batch_size = args.batch_size if is_pajonales else 1
            records, reference, predicted = infer(samples, model, device, batch_size, size, mean, std)
            name = dataset if is_pajonales else f"msl-ground-{dataset}"
            if is_pajonales:
                pajonales_reference = reference
                if reference.sum() != predicted.sum():
                    raise ValueError("Pajonales reference and prediction pixel totals differ")
                kl = entropy(reference, qk=predicted, base=2) # bits as entropy unit
                plots.extend([
                    ("pajonales-labels", "Salar de Pajonales · reference labels", len(records), reference, "midnightblue", None),
                    ("pajonales-predicted", "Salar de Pajonales · DAE-DeepLab predictions", len(records), predicted, "coral", kl),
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
        plots.append(("msl-ground-predicted", "Curiosity rover ground · DAE-DeepLab predictions", ground_image_count,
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
