"""Evaluate a trained checkpoint on the held-out TEST split (used once, at the end).

Run from the Mars_rover folder:
  python deep-learning-fs2026\\src\\chrismika\\evaluate.py --run-name baseline_seed0

Metrics follow MATLAB evaluateSemanticSegmentation (used in the original script):
GlobalAccuracy, MeanAccuracy, MeanIoU, WeightedIoU. (MeanBFScore is not computed.)
Evaluated at the network resolution (224x224, masks resized with nearest neighbor).
Outputs: results/<run-name>/test/
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from torch.utils.data import DataLoader

from dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, PajonalesDataset
from model import build_model

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
COLORS = ["#000000", "#e6194b", "#f5deb3", "#9a6324", "#808080", "#3cb44b",
          "#f58231", "#ff00ff", "#4363d8", "#42d4f4", "#911eb4", "#fffac8"]
CMAP = ListedColormap(COLORS)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--data-root", default=str(PROJECT / "data" / "data"))
    p.add_argument("--split-csv", default=str(HERE / "split_seed42.csv"))
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-examples", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def compute_metrics(conf):
    """conf: rows = true class, cols = predicted class."""
    tp, gt, pr = np.diag(conf), conf.sum(1), conf.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = tp / gt               # per-class accuracy (recall), as in MATLAB
        prec = tp / pr
        iou = tp / (gt + pr - tp)
    present = gt > 0
    summary = {
        "GlobalAccuracy": float(tp.sum() / conf.sum()),
        "MeanAccuracy": float(np.nanmean(acc[present])),
        "MeanIoU": float(np.nanmean(iou[present])),
        "WeightedIoU": float(np.nansum((gt / gt.sum()) * iou)),
        "MeanIoU_excl_BorderPixels": float(np.nanmean(iou[1:][present[1:]])),
        "classes_present_in_split": int(present.sum()),
    }
    per_class = pd.DataFrame({"class_id": range(NUM_CLASSES), "name": CLASSES,
                              "true_pixels": gt.astype(np.int64), "pred_pixels": pr.astype(np.int64),
                              "accuracy": acc, "precision": prec, "IoU": iou})
    return summary, per_class


def denorm(x):
    return (x.cpu() * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


def main():
    a = parse_args()
    device = "cuda"
    run_dir = PROJECT / "results" / a.run_name
    out_dir = run_dir / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = PROJECT / "checkpoints" / a.run_name / "best.pt"

    ckpt = torch.load(ckpt_path, map_location=device)
    net = build_model().to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    print(f"Loaded {ckpt_path} (best epoch {ckpt['epoch']})")

    ds = PajonalesDataset(a.data_root, a.split_csv, a.split)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
    conf = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.int64, device=device)
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            pred = net(x).argmax(1)
            conf += torch.bincount(y.view(-1) * NUM_CLASSES + pred.view(-1),
                                   minlength=NUM_CLASSES * NUM_CLASSES)
    conf = conf.view(NUM_CLASSES, NUM_CLASSES).cpu().numpy()

    summary, per_class = compute_metrics(conf.astype(np.float64))
    summary |= {"run_name": a.run_name, "split": a.split, "n_images": len(ds), "best_epoch": ckpt["epoch"]}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    per_class.to_csv(out_dir / "per_class.csv", index=False)
    pd.DataFrame(conf, index=CLASSES, columns=CLASSES).to_csv(out_dir / "confusion_matrix_counts.csv")

    print(f"\n=== {a.split.upper()} results ({len(ds)} images), best epoch {ckpt['epoch']} ===")
    for k in ["GlobalAccuracy", "MeanAccuracy", "MeanIoU", "WeightedIoU", "MeanIoU_excl_BorderPixels"]:
        print(f"  {k:<28} {summary[k]:.4f}")
    print("\nPer class:")
    print(per_class[["name", "true_pixels", "accuracy", "precision", "IoU"]].round(4).to_string(index=False))

    # Confusion matrix, row-normalized (% of each true class)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm = 100 * conf / conf.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(np.nan_to_num(cm), cmap="Blues", vmin=0, vmax=100)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if not np.isnan(cm[i, j]) and cm[i, j] >= 0.5:
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 50 else "black")
    ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=60, ha="right")
    ax.set_yticks(range(NUM_CLASSES), CLASSES)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix, {a.split} set (% of true-class pixels)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=200); plt.close(fig)

    # Example predictions
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(ds), size=a.n_examples, replace=False)
    fig, axes = plt.subplots(a.n_examples, 3, figsize=(9, 3 * a.n_examples))
    with torch.no_grad():
        for r, k in enumerate(idx):
            x, y = ds[k]
            pred = net(x.unsqueeze(0).to(device)).argmax(1)[0].cpu()
            for c, (img, title) in enumerate([(denorm(x), f"Image {ds.ids[k]}"),
                                              (y.numpy(), "True mask"), (pred.numpy(), "Predicted")]):
                ax = axes[r, c]
                if c == 0:
                    ax.imshow(img)
                else:
                    ax.imshow(img, cmap=CMAP, vmin=0, vmax=NUM_CLASSES - 1, interpolation="nearest")
                ax.set_title(title, fontsize=9); ax.axis("off")
    fig.legend(handles=[Patch(color=COLORS[i], label=CLASSES[i]) for i in range(NUM_CLASSES)],
               loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out_dir / "predictions.png", dpi=150); plt.close(fig)

    # Training curves
    hist_path = run_dir / "history.csv"
    if hist_path.exists():
        h = pd.read_csv(hist_path)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(h.epoch, h.train_loss, "o-", label="train")
        ax[0].plot(h.epoch, h.val_loss, "o-", label="validation")
        ax[0].axvline(ckpt["epoch"], ls="--", c="gray", label="best (saved)")
        ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Weighted cross-entropy loss"); ax[0].legend()
        ax[1].plot(h.epoch, h.val_miou, "o-", c="C2", label="val mIoU")
        ax[1].plot(h.epoch, h.val_pixel_acc, "o-", c="C3", label="val pixel accuracy")
        ax[1].set_xlabel("Epoch"); ax[1].set_ylim(0, 1); ax[1].legend()
        fig.tight_layout(); fig.savefig(out_dir / "training_curves.png", dpi=200); plt.close(fig)

    print(f"\nSaved everything to {out_dir}")


if __name__ == "__main__":
    main()