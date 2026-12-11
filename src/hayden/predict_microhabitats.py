"""Predict native-size microhabitat masks and plot pixel frequencies for both datasets."""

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
from dietrich_best_model import TerrainCNN
from copy import deepcopy

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
plt.style.use("stylesheet.mplstyle")

base_dir = Path("/raid/dennisty/deeplearning/deep-learning-fs2026")
MSL = base_dir / "data" / "msl-images"
RESULTS = base_dir / "src" / "hayden" / "microhabitat-results"


def pajonales_samples():
    rows = joblib.load(f"{base_dir}/src/hayden/pajonales.joblib")
    label_dir = base_dir / "data" / "pajonales" / "LabelData" / "6cm" / "Vis"
    #offset = None
    for index, (pixels, labels) in enumerate(rows):
        if pixels.shape != (3, *labels.shape) or labels.ndim != 2:
            raise ValueError(f"Image and label dimensions disagree at Pajonales index {index}")
        with Image.open(label_dir / f"6p9cmVisLabel{index + 1}.png") as source:
            original = np.asarray(source)
        # # dataset-prep.py subtracted one from the already zero-based PNG class IDs.
        # if offset is None:
        #     offset = int(original.flat[0]) - int(labels.flat[0])
        #     if offset not in (0, 1):
        #         raise ValueError(f"Unexpected Pajonales label offset {offset}")
        # if offset:
        #     labels = labels.astype(np.int64, copy=False) + offset
        if not np.array_equal(labels, original):
            raise ValueError(f"Pajonales labels disagree with the source mask at index {index}")
        yield pixels, labels, {"source_index": index}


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
    classes = config["classes"]
    size = config["image_size"]
    batch_size = config["batch_size"]
    reference = np.zeros(len(classes), dtype=np.int64) # notice that class 0 (borderpixel) is retained even though it was not used for loss function
    predicted = np.zeros_like(reference)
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
        logits = model(inputs.to(device, dtype=torch.float32).div_(255)) # dietrich divided rgb values by 255 to convert to 0-1 range so that's why i'm doing this
        masks = torch.argmax(F.softmax(logits, dim=1), dim=1).to(torch.uint8).cpu().numpy() # reduce class dimension by doing torch argmax
        for mask, (pixels, _, meta) in zip(masks, batch, strict=True):
            height, width = pixels.shape[1:]
            native = Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST)
            mask = np.array(native)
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
    if kl != None:
        fig.text(0.055, 0.895, f"{image_count:,} images  ·  {counts.sum():,} source pixels  ·  " + "$\\mathrm{KL}(\\mathrm{training}\\Vert\\mathrm{predictions}) =$" + f"{kl:.3f} bits",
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
    checkpoint = torch.load(base_dir / "src" / "hayden" / "best.pt", weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    classes = config["classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(config["threads"])
    model = TerrainCNN(num_classes=len(classes), width=config["width"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    RESULTS.mkdir(exist_ok=True)
    pajonales_reference = None
    with TemporaryDirectory(dir=RESULTS) as tmp:
        stage = Path(tmp)
        plots = []
        ground_image_count = 0
        ground_pixels = np.zeros(len(classes), dtype=np.int64)
        for dataset in ("pajonales", "train", "val", "test"): # collect predictions for all the datasets and also add plots for pajonales specifically
            print(f"Running {dataset} on {device}", flush=True)
            is_pajonales = dataset == "pajonales"
            samples = pajonales_samples() if is_pajonales else msl_samples(dataset)
            records, reference, predicted = infer(samples, model, config, device)
            name = dataset if is_pajonales else f"msl-ground-{dataset}"
            if is_pajonales:
                pajonales_reference = deepcopy(reference)
                if reference.sum() != predicted.sum():
                    raise ValueError("Pajonales reference and prediction pixel totals differ")
                kl = entropy(reference, qk=predicted, base=2) # bits as entropy unit
                plots.extend([
                    ("pajonales-labels", "Salar de Pajonales · reference labels", len(records), reference, "midnightblue", None),
                    ("pajonales-predicted", "Salar de Pajonales · predicted labels", len(records), predicted, "coral", kl),
                ])
            else:
                ground_image_count += len(records)
                ground_pixels += predicted
            joblib.dump({"classes": classes, "records": records},
                        stage / f"{name}-predictions.joblib", compress=3)
            print(f"{dataset}: {len(records):,} images, {predicted.sum():,} pixels", flush=True)
            del records
            #
        kl_msl = entropy(pajonales_reference, qk=ground_pixels)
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
