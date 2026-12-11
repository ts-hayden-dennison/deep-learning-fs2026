"""Predict native-size microhabitat masks and plot pixel frequencies for both datasets."""

import argparse
import csv
import json
import sys
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from scipy.stats import entropy

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
HERE = Path(__file__).resolve().parent
plt.style.use(HERE.parent / "stylesheet.mplstyle")
MODEL_DIR = HERE / "deep-learning-fs2026-chrismika-final-model-v1" / "src" / "chrismika"
sys.path.insert(0, str(MODEL_DIR))
from dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD
from model import build_model

base_dir = HERE.parents[2]
MSL = base_dir / "data" / "msl-images"
RESULTS = HERE / "microhabitat-results"


def pajonales_samples():
    image_dir = base_dir / "data" / "pajonales" / "ImageData" / "6cm" / "Vis"
    label_dir = base_dir / "data" / "pajonales" / "LabelData" / "6cm" / "Vis"
    with (MODEL_DIR / "split_grouped.csv").open() as f:
        ids = sorted(int(row["id"]) for row in csv.DictReader(f))
    for i in ids:
        with Image.open(image_dir / f"6p9cmVis{i}.png") as image:
            pixels = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
        with Image.open(label_dir / f"6p9cmVisLabel{i}.png") as source:
            labels = np.asarray(source)
        if pixels.shape[1:] != labels.shape:
            raise ValueError(f"Image and label dimensions disagree for tile {i}")
        yield pixels, labels, {"source_index": i - 1}


def msl_samples(split):
    keys = (MSL / f"{split}-calibrated-shuffled.txt").read_text().splitlines()
    entries = [(key, int(label)) for key, label in map(str.split, keys) if label in {"8", "9"}] # 8 and 9 are ground/horizon images from mastcams
    rows = joblib.load(base_dir / "src" / "hayden" / f"{split}-ground-horizon.joblib")
    for index, ((key, class_id), row) in enumerate(zip(entries, rows, strict=True)):
        if row["class_id"] != class_id or row["sol"] != int(Path(key).name[:4]):
            raise ValueError(f"MSL metadata disagrees with {key} at index {index}")
        if class_id != 8: # only use ground images for comparing microhabitat predictions not horizon
            continue
        canvas = row["pixels"]
        with Image.open(MSL / key) as source:
            width, height = source.size
            left = (canvas.shape[2] - width) // 2
            top = (canvas.shape[1] - height) // 2
            box = (left, top, left + width, top + height)
            pixels = canvas[:, top:top + height, left:left + width]
            if not np.array_equal(pixels.transpose(1, 2, 0), np.asarray(source.convert("RGB"))):
                raise ValueError(f"MSL source pixels disagree with {key} at index {index}")
        yield pixels, None, {"source_index": index, "filename": key, "sol": row["sol"],
                             "class_id": class_id, "source_box": box} # msl samples do not have pixel-level provided labels


@torch.inference_mode()
def infer(samples, model, config, device):
    classes = CLASSES
    size = config.get("size", 224)
    batch_size = config["batch_size"]
    reference = np.zeros(len(classes), dtype=np.int64)
    predicted = np.zeros_like(reference)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    records = []
    while batch := list(islice(samples, batch_size)):
        resized = []
        for pixels, labels, meta in batch:
            if pixels.min() < 0 or pixels.max() > 255:
                raise ValueError(f"RGB values outside [0, 255] at index {meta['source_index']}")
            rgb = Image.fromarray(pixels.transpose(1, 2, 0).astype(np.uint8, copy=False))
            resized.append(np.asarray(rgb.resize((size, size), Image.Resampling.BILINEAR))) # shouldn't have to resize too much since all images are about 250x250
            if labels is not None:
                if labels.min() < 0 or labels.max() >= len(classes):
                    raise ValueError(f"Unknown Pajonales label at index {meta['source_index']}")
                reference += np.bincount(labels.ravel(), minlength=len(classes)) # actually count the pixel-level reference

        inputs = torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2)
        inputs = inputs.to(device, dtype=torch.float32).div_(255)
        probabilities = model((inputs - mean) / std).softmax(1)
        for prob, (pixels, _, meta) in zip(probabilities, batch, strict=True):
            native = F.interpolate(prob.unsqueeze(0), size=pixels.shape[1:],
                                   mode="bilinear", align_corners=False)
            mask = native.argmax(1)[0].to(torch.uint8).cpu().numpy()
            predicted += np.bincount(mask.ravel(), minlength=len(classes)) # actually count the pixel-level predictions
            records.append({**meta, "mask": mask})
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
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(parser.parse_args().device)
    config = json.loads((HERE / "config.json").read_text())
    checkpoint = torch.load(HERE / "deeplabv3plus_resnet50_seed0_best.pt",
                            weights_only=True, map_location="cpu")
    classes = CLASSES
    model = build_model(encoder_weights=None)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    print(f"Loaded DeepLabV3+/ResNet-50 epoch {checkpoint['epoch']} on {device}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    pajonales_reference = None
    with TemporaryDirectory(dir=RESULTS) as tmp:
        stage = Path(tmp)
        plots = []
        distributions = []
        ground_image_count = 0
        ground_pixels = np.zeros(len(classes), dtype=np.int64)
        for dataset in ("pajonales", "train", "val", "test"): # collect predictions for all the datasets and also add plots for pajonales specifically
            print(f"Running {dataset} on {device}", flush=True)
            is_pajonales = dataset == "pajonales"
            samples = pajonales_samples() if is_pajonales else msl_samples(dataset)
            records, reference, predicted = infer(samples, model, config, device)
            name = dataset if is_pajonales else f"msl-ground-{dataset}"
            if is_pajonales:
                pajonales_reference = reference
                if reference.sum() != predicted.sum():
                    raise ValueError("Pajonales reference and prediction pixel totals differ")
                kl = entropy(reference, qk=predicted, base=2) # bits as entropy unit
                plots.extend([
                    ("pajonales-labels", "Salar de Pajonales · reference labels", len(records), reference, "midnightblue", None),
                    ("pajonales-predicted", "Salar de Pajonales · predicted labels", len(records), predicted, "coral", kl),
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
            #
        kl_msl = entropy(pajonales_reference, qk=ground_pixels, base=2)
        distributions.append(("msl-ground-predicted", ground_image_count, ground_pixels))
        with (stage / "class-distributions.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset", "images", "total_pixels", "class_id", "class_name", "pixels", "share"])
            for dataset, images, counts in distributions:
                total = counts.sum()
                for i, count in enumerate(counts):
                    writer.writerow([dataset, images, total, i, classes[i], count, count / total])
        plots.append(("msl-ground-predicted", "Curiosity rover ground · predicted labels", ground_image_count,
                      ground_pixels, "#ac552f", kl_msl))

        
        largest = max(p[3].max() / p[3].sum() for p in plots)
        x_max = min(1+0.2, largest+0.2)
        for name, title, image_count, counts, color, kl in plots: # giant tuple unapck
            plot_distribution(stage / f"{name}.png", title, image_count, counts, classes, x_max, color, kl)
            print(f"{name}: {counts.tolist()}", flush=True)
        for path in stage.iterdir():
            path.replace(RESULTS / path.name)


if __name__ == "__main__":
    main()
