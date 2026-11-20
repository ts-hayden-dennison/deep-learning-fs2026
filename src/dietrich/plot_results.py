"""Create local PNG/SVG charts from saved results; optionally compare example masks."""

import argparse
import hashlib
import json
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from .data import CLASSES, COLORS

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#2263A1", "#D16B21"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def label(name):
    return textwrap.fill(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name), 23)


def score(value):
    if value is None:
        return np.nan
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("Result values must be finite or null")
    return value


def suffix(limited):
    return " (limited-batch check)" if limited else ""


def save_figure(fig, output, name):
    paths = []
    for extension in ("png", "svg"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
        paths.append(path.name)
    plt.close(fig)
    return paths


def plot_history(history, output):
    if not isinstance(history, list) or not history:
        raise ValueError("History must be a nonempty list of epoch records")
    epochs = [entry["epoch"] for entry in history]
    if any(not isinstance(epoch, int) or epoch < 1 for epoch in epochs) or epochs != sorted(set(epochs)):
        raise ValueError("History epochs must be positive and strictly increasing")
    limited = any(entry[split].get("limited", False) for entry in history for split in ("train", "val"))
    paths = []
    for metric, title, ylabel in (("loss", "Training and validation loss", "Weighted cross entropy"),
                                  ("mean_iou", "Training and validation mean IoU", "Mean intersection over union"),
                                  ("pixel_accuracy", "Training and validation pixel accuracy", "Pixel accuracy")):
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        for split, color, display in (("train", BLUE, "Training"), ("val", ORANGE, "Validation")):
            values = [score(entry[split].get(metric)) for entry in history]
            ax.plot(epochs, values, color=color, label=display, marker="o", markersize=3)
        if metric == "loss":
            values = np.array([score(entry["val"].get(metric)) for entry in history])
            if np.isfinite(values).any():
                best = int(np.nanargmin(values))
                ax.axvline(epochs[best], color="#646464", linestyle="--", linewidth=1,
                           label=f"Lowest validation loss: epoch {epochs[best]}")
        else:
            ax.set_ylim(0, 1)
        ax.set(title=title + suffix(limited), xlabel="Epoch", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
        paths += save_figure(fig, output, metric + "_curve")
    return paths


def confusion_data(metrics, normalized=False):
    matrix = np.asarray(metrics["confusion_matrix"], dtype=float)
    if matrix.shape != (len(CLASSES), len(CLASSES)):
        raise ValueError("Expected the framework's 12-by-12 confusion matrix")
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix != np.floor(matrix)).any():
        raise ValueError("Confusion counts must be finite nonnegative integers")
    rows = matrix[1:]  # Ground-truth border pixels are ignored by evaluation.
    if normalized:
        totals = rows.sum(axis=1, keepdims=True)
        rows = np.divide(rows, totals, out=np.full_like(rows, np.nan), where=totals != 0)
    columns = list(range(12)) if matrix[1:, 0].sum() else list(range(1, 12))
    return rows[:, columns], [CLASSES[i] for i in columns]


def plot_metrics(metrics, output):
    tag = str(metrics.get("split", "evaluation")).capitalize()
    limited = metrics.get("limited", False) or metrics.get("smoke_checkpoint", False)
    paths = []
    for normalized in (False, True):
        values, predicted_classes = confusion_data(metrics, normalized)
        fig, ax = plt.subplots(figsize=(13, 10), layout="constrained")
        cmap = plt.get_cmap("Blues").with_extremes(bad="#EEEEEE")
        image = ax.imshow(values, cmap=cmap, vmin=0, vmax=1 if normalized else max(values.max(), 1), aspect="auto")
        threshold = .5 if normalized else max(values.max(), 1) / 2
        for y in range(values.shape[0]):
            for x in range(values.shape[1]):
                value = values[y, x]
                text = "N/A" if np.isnan(value) else f"{value:.1%}" if normalized else f"{value:,.0f}"
                ax.text(x, y, text, ha="center", va="center", fontsize=7,
                        color="white" if value > threshold else "#242424")
        ax.set_xticks(range(len(predicted_classes)), [label(name) for name in predicted_classes], rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(11), [label(name) for name in CLASSES[1:]], fontsize=9)
        title = "Confusion matrix: row-normalized" if normalized else "Confusion matrix: pixel counts"
        ax.set(title=f"{tag} {title}" + suffix(limited), xlabel="Predicted class", ylabel="Ground-truth class")
        fig.colorbar(image, ax=ax, label="Fraction of ground-truth class" if normalized else "Pixels", shrink=.8)
        paths += save_figure(fig, output, "confusion_normalized" if normalized else "confusion_counts")
    per_class = metrics["per_class"]
    if set(per_class) - set(CLASSES[1:]):
        raise ValueError("Unrecognized per-class labels")
    names = [name for name in CLASSES[1:] if name in per_class]
    if not names:
        raise ValueError("No per-class metrics found")
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 7.5), layout="constrained")
    for offset, metric, color, display in ((-.24, "iou", BLUE, "IoU"),
                                          (0, "precision", ORANGE, "Precision"),
                                          (.24, "recall", "#43876B", "Recall")):
        values = np.array([score(per_class[name].get(metric)) for name in names])
        if ((values[np.isfinite(values)] < 0) | (values[np.isfinite(values)] > 1)).any():
            raise ValueError("Class metrics must be between 0 and 1")
        ax.barh(y + offset, values, height=.22, color=color, label=display)
        for index in np.flatnonzero(np.isnan(values)):
            ax.text(.01, y[index] + offset, "N/A", va="center", fontsize=6, color=color)
    ax.set_yticks(y, [label(name) for name in names])
    # NaN bars do not contribute to autoscaling; retain rows containing only N/A.
    ax.set_ylim(len(names) - .5, -.5)
    ax.set(xlim=(0, 1), xlabel="Score", title=f"{tag} metrics by terrain class" + suffix(limited))
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower right", frameon=False)
    paths += save_figure(fig, output, "per_class_metrics")
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    supports = [score(per_class[name].get("support")) for name in names]
    if any(value < 0 for value in supports):
        raise ValueError("Class support must be nonnegative")
    ax.barh(y, supports, color=BLUE)
    ax.set_yticks(y, [label(name) for name in names])
    ax.invert_yaxis()
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 4))
    ax.set(xlabel="Ground-truth pixels", title=f"{tag} class support" + suffix(limited))
    ax.grid(axis="x", alpha=.2)
    paths += save_figure(fig, output, "class_support")
    return paths


def trial_data(summary):
    trials = sorted(summary["trials"], key=lambda trial: trial["number"])
    if not trials or len({trial["number"] for trial in trials}) != len(trials):
        raise ValueError("Study summary needs distinct trial numbers")
    return trials


def plot_study(summary, output):
    trials = trial_data(summary)
    limited = summary.get("contract", {}).get("max_batches") is not None
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for state, color, marker in (("COMPLETE", BLUE, "o"), ("PRUNED", "#999999", "x")):
        subset = [trial for trial in trials if trial["state"] == state and trial.get("value") is not None]
        if subset:
            ax.scatter([trial["number"] for trial in subset], [score(trial["value"]) for trial in subset],
                       color=color, marker=marker, label="Completed: best loss" if state == "COMPLETE" else "Pruned: last reported loss")
    best = float("inf")
    numbers, values = [], []
    for trial in trials:
        if trial["state"] == "COMPLETE" and trial.get("value") is not None:
            best = min(best, score(trial["value"]))
        numbers.append(trial["number"])
        values.append(best if np.isfinite(best) else np.nan)
    ax.step(numbers, values, where="post", color=ORANGE, label="Best completed trial so far")
    failures = sum(trial["state"] == "FAIL" for trial in trials)
    ax.set(title="Optuna validation-loss progress" + suffix(limited), xlabel="Trial number", ylabel="Validation weighted cross entropy")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if failures:
        ax.text(.98, .98, f"Failed trials without scores: {failures}", transform=ax.transAxes, ha="right", va="top")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    paths = save_figure(fig, output, "optuna_progress")
    completed = [trial for trial in trials if trial["state"] == "COMPLETE" and trial.get("value") is not None]
    parameters = sorted({key for trial in completed for key, value in trial.get("params", {}).items()
                         if isinstance(value, (int, float)) and not isinstance(value, bool)})
    if parameters:
        columns = min(2, len(parameters))
        fig, axes = plt.subplots(int(np.ceil(len(parameters) / columns)), columns, squeeze=False,
                                 figsize=(10, 3.8 * int(np.ceil(len(parameters) / columns))), layout="constrained")
        for ax, name in zip(axes.flat, parameters):
            subset = [trial for trial in completed if name in trial.get("params", {})]
            x = [float(trial["params"][name]) for trial in subset]
            ax.scatter(x, [score(trial["value"]) for trial in subset], color=BLUE, alpha=.8)
            if name in ("learning_rate", "weight_decay") and min(x) > 0:
                ax.set_xscale("log")
            ax.set(xlabel=name.replace("_", " "), ylabel="Best validation loss")
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(parameters):]:
            ax.set_visible(False)
        fig.suptitle("Optuna parameters and trial loss (associations only)" + suffix(limited))
        paths += save_figure(fig, output, "optuna_parameters")
    return paths


def plot_examples(args):
    # Lazy imports keep JSON-only plotting independent of model inference.
    import torch
    from matplotlib.colors import ListedColormap
    from .data import TerrainDataset, load_manifest
    from .train import device_for, load_checkpoint, supported_logits

    device = device_for(args.device)
    torch.set_num_threads(args.threads)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Example manifest must match the checkpoint's training manifest")
    manifest = load_manifest(args.manifest)
    records = sorted([record for record in manifest["records"] if record["split"] == args.split], key=lambda record: record["image"])
    if not records:
        raise ValueError(f"No examples available for split {args.split}")
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(len(records), size=min(args.examples, len(records)), replace=False).tolist())
    dataset = TerrainDataset(args.data_root, [records[i] for i in chosen], size=config["image_size"])
    fig, axes = plt.subplots(len(chosen), 4, figsize=(14, 3.6 * len(chosen) + 1.3), squeeze=False, layout="constrained")
    samples = []
    for row in range(len(chosen)):
        rgb, truth = dataset[row]
        with torch.inference_mode():
            logits = supported_logits(model(rgb[None].to(device)), config["active_classes"])
            prediction = logits.argmax(1)[0].cpu().numpy()
        truth = truth.numpy()
        valid = truth != 0
        errors = np.zeros(truth.shape, dtype=np.uint8)
        errors[valid] = 1
        errors[valid & (truth != prediction)] = 2
        for column, data, title in ((0, rgb.permute(1, 2, 0).numpy(), "RGB input"),
                                    (1, COLORS[truth], "Ground truth"),
                                    (2, COLORS[prediction], "Predicted terrain"),
                                    (3, errors, "Errors: red / correct: pale green / ignored: gray")):
            kwargs = {"cmap": ListedColormap(["#CFCFCF", "#DAE9DF", "#C43B3B"]), "vmin": 0, "vmax": 2} if column == 3 else {}
            axes[row, column].imshow(data, interpolation="nearest", **kwargs)
            axes[row, column].set_title(title if column != 0 else title + "\n" + Path(dataset.records[row]["image"]).name, fontsize=9)
            axes[row, column].axis("off")
        samples.append(dataset.records[row]["image"])
    title = f"{args.split.capitalize()} examples: fixed random sample, seed {args.seed}; evaluation resize {config['image_size']} x {config['image_size']}"
    fig.suptitle(title + suffix(config.get("smoke_test", False)))
    handles = [Patch(facecolor=COLORS[i] / 255, label=label(name).replace("\n", " ")) for i, name in enumerate(CLASSES)]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8, frameon=False)
    return save_figure(fig, args.output_dir, "prediction_examples"), samples


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, help="Training or winning trial history.json")
    parser.add_argument("--metrics", type=Path, help="Existing evaluation JSON; does not rerun evaluation")
    parser.add_argument("--study-summary", type=Path, help="Optuna summary.json")
    parser.add_argument("--output-dir", type=Path, default=HERE / "runs/charts")
    parser.add_argument("--checkpoint", type=Path, help="Optional checkpoint for ground-truth comparisons")
    parser.add_argument("--manifest", type=Path, help="Checkpoint's saved manifest; required with --checkpoint")
    parser.add_argument("--data-root", type=Path, default=HERE / "data/data")
    parser.add_argument("--examples", type=positive, default=4)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--threads", type=positive, default=4)
    args = parser.parse_args(argv)
    if not any((args.history, args.metrics, args.study_summary, args.checkpoint)):
        parser.error("Supply saved history, evaluation metrics, study summary, or a checkpoint")
    if args.checkpoint and not args.manifest:
        parser.error("--manifest is required with --checkpoint")
    if args.manifest and not args.checkpoint:
        parser.error("--manifest requires --checkpoint")
    if args.examples > 12:
        parser.error("Use at most 12 examples to keep the figure readable")
    return args


def generate(args):
    inputs = {name: getattr(args, name) for name in
              ("history", "metrics", "study_summary", "checkpoint", "manifest")
              if getattr(args, name) is not None}
    missing = [f"{name.replace('_', '-')}: {path}" for name, path in inputs.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Input files not found:\n" + "\n".join(missing)
                                + "\nCopy the missing files locally or omit their optional arguments.")
    # Read all JSON inputs before making the output directory or writing charts.
    payloads = {name: read_json(path) for name, path in inputs.items()
                if name in ("history", "metrics", "study_summary")}
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose an empty chart output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.formatter.useoffset": False, "svg.fonttype": "none"})
    paths = []
    sources = {}
    for name, plotter in (("history", plot_history), ("metrics", plot_metrics), ("study_summary", plot_study)):
        path = getattr(args, name)
        if path:
            paths += plotter(payloads[name], args.output_dir)
            sources[name] = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    samples = []
    if args.checkpoint:
        example_paths, samples = plot_examples(args)
        paths += example_paths
        from .checksums import file_checksum
        sources["checkpoint"] = {"path": str(args.checkpoint.resolve()), "sha256": file_checksum(args.checkpoint)}
        sources["manifest"] = {"path": str(args.manifest.resolve()), "sha256": file_checksum(args.manifest)}
    report = {"sources": sources, "files": paths, "example_images": samples,
              "examples_split": args.split if samples else None, "examples_seed": args.seed if samples else None,
              "example_preprocessing": "evaluation RGB resize, no augmentation; border labels ignored in error map" if samples else None,
              "evaluation_rerun": False}
    (args.output_dir / "chart_sources.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {len(paths)} chart files to {args.output_dir}")
    return report


if __name__ == "__main__":
    try:
        generate(parse_args())
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from None
