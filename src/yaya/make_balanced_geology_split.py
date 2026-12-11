"""Make a new group-safe, class-balanced split without changing existing files.

Put this file in src/yaya, then from the project root run:
    python src/yaya/make_balanced_geology_split.py

Outputs only to src/yaya/results/cnn_split/. Keep the original splits unchanged.
The target is 75% train / 12.5% validation / 12.5% test, matching the
published aerial segmentation experiment's approximate proportions.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
MASKS = ROOT / "data" / "LabelData" / "6cm" / "Vis"
OUTPUT = RESULTS / "cnn_split"
SEED = 42
TARGET = np.array([0.75, 0.125, 0.125])
LABELS = [
    "BorderPixels", "PolygonRidge", "AeolianCover", "MottledGround",
    "Road", "ErodedRidgesAndTumuli", "Tumulus", "Objects",
    "PatternedGround", "DrainageChannelRidge", "MudCrack", "SaltPan",
]


def main():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"{OUTPUT} already contains files; refusing to overwrite")

    frames = []
    for name in ["train", "val", "test"]:
        df = pd.read_csv(RESULTS / f"{name}.csv", dtype={"group": str})
        if not {"image", "mask", "group"}.issubset(df.columns):
            raise ValueError(f"{name}.csv needs image, mask, and group columns")
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    if data["image"].duplicated().any() or data["mask"].duplicated().any():
        raise ValueError("Repeated image or mask filenames; inspect original splits")

    group_names, group_idx = np.unique(data["group"].astype(str), return_inverse=True)
    G = len(group_names)
    group_sizes = np.bincount(group_idx, minlength=G).astype(np.float64)
    group_pixels = np.zeros((G, len(LABELS)), dtype=np.float64)
    print(f"Reading {len(data):,} masks from {G} non-overlapping groups...", flush=True)
    for i, (mask_name, g) in enumerate(zip(data["mask"], group_idx), 1):
        path = MASKS / str(mask_name)
        with Image.open(path) as im:
            mask = np.asarray(im)
        if mask.ndim != 2 or mask.min() < 0 or mask.max() >= len(LABELS):
            raise ValueError(f"Invalid mask or class IDs: {path}")
        group_pixels[g] += np.bincount(mask.ravel(), minlength=len(LABELS))
        if i % 2500 == 0:
            print(f"  Read {i:,}/{len(data):,} masks", flush=True)

    global_p = group_pixels.sum(axis=0)[1:]
    global_p = global_p / global_p.sum()
    possible_groups = (group_pixels[:, 1:] > 0).sum(axis=0)
    required_coverage = possible_groups >= 3
    print("\nGroups containing each geological class:")
    for k, name in enumerate(LABELS[1:]):
        print(f"  {name:<27} {possible_groups[k]:>3}")
    for k in np.where(~required_coverage)[0]:
        print(f"  NOTE: {LABELS[k+1]} exists in fewer than 3 groups; "
              "it cannot be guaranteed in all three splits.")

    rng = np.random.default_rng(SEED)
    n_total = group_sizes.sum()
    best_score = float("inf")
    best_assignment = None
    best_stats = None

    def objective(sizes, pixels):
        # Relative size error keeps validation and test from becoming tiny.
        size_error = 4.0 * np.sum(((sizes / n_total - TARGET) / TARGET) ** 2)
        # Average discrepancy from the overall class distribution.
        p = pixels[:, 1:] / np.maximum(pixels[:, 1:].sum(axis=1, keepdims=True), 1)
        smooth = np.maximum(global_p * 0.15, 0.000001)
        class_error = np.mean(np.log((p + smooth) / (global_p + smooth)) ** 2)
        # Penalize absent classes when >=3 independent groups contain them.
        absent = (pixels[:, 1:] == 0) & required_coverage[None, :]
        coverage_error = 0.7 * absent.sum()
        return float(size_error + class_error + coverage_error)

    for restart in range(6):
        assignment = rng.choice(3, size=G, p=TARGET)
        totals = np.bincount(assignment, weights=group_sizes, minlength=3).astype(float)
        pixels = np.vstack([group_pixels[assignment == s].sum(axis=0) for s in range(3)])
        score = objective(totals, pixels)
        local_best_score = score
        local_best_assignment = assignment.copy()
        local_best_totals = totals.copy()
        local_best_pixels = pixels.copy()

        for step in range(14000):
            a = int(rng.integers(G))
            sa = int(assignment[a])
            if rng.random() < 0.25:
                sb = int((sa + rng.integers(1, 3)) % 3)
                b = None
            else:
                b = int(rng.integers(G))
                sb = int(assignment[b])
                if sa == sb:
                    continue

            next_totals = totals.copy()
            next_pixels = pixels.copy()
            next_totals[sa] -= group_sizes[a]
            next_pixels[sa] -= group_pixels[a]
            next_totals[sb] += group_sizes[a]
            next_pixels[sb] += group_pixels[a]
            if b is not None:
                next_totals[sb] -= group_sizes[b]
                next_pixels[sb] -= group_pixels[b]
                next_totals[sa] += group_sizes[b]
                next_pixels[sa] += group_pixels[b]
            if np.any(next_totals <= 0):
                continue
            candidate = objective(next_totals, next_pixels)
            temp = 0.11 * (1 - step / 14000) ** 2 + 0.0002
            if candidate < score or rng.random() < np.exp((score - candidate) / temp):
                assignment[a] = sb
                if b is not None:
                    assignment[b] = sa
                totals = next_totals
                pixels = next_pixels
                score = candidate
                if score < local_best_score:
                    local_best_score = score
                    local_best_assignment = assignment.copy()
                    local_best_totals = totals.copy()
                    local_best_pixels = pixels.copy()

        print(f"  Optimization {restart + 1}/6: best score {local_best_score:.4f}", flush=True)
        if local_best_score < best_score:
            best_score = local_best_score
            best_assignment = local_best_assignment
            best_stats = (local_best_totals, local_best_pixels)

    sizes, pixels = best_stats
    print("\nNEW SPLIT SIZES")
    for s, name in enumerate(["train", "val", "test"]):
        print(f"  {name:<5}: {int(sizes[s]):5,} images ({100 * sizes[s] / n_total:5.1f}%)")
    print("\nNEW CLASS DISTRIBUTIONS (% of pixels in each split)")
    print(f"{'Class':<27}{'Train':>9}{'Val':>9}{'Test':>9}")
    p = pixels / pixels.sum(axis=1, keepdims=True)
    for k, label in enumerate(LABELS):
        print(f"{label:<27}{100*p[0,k]:8.2f}%{100*p[1,k]:8.2f}%{100*p[2,k]:8.2f}%")

    missing = []
    for s, split in enumerate(["train", "val", "test"]):
        for k, label in enumerate(LABELS[1:], 1):
            if pixels[s, k] == 0:
                missing.append(f"{split}: {label}")
    if missing:
        print("\nWARNING: Some classes still have no pixels:")
        for item in missing:
            print(" ", item)
        print("Keeping the warning visible; groups may make perfect balancing impossible.")

    # Old train/val/test.csv stay untouched. A new CNN runner must read cnn_split/.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    new_df = data.copy()
    new_df["split_id"] = best_assignment[group_idx]
    for s, split in enumerate(["train", "val", "test"]):
        new_df.loc[new_df["split_id"] == s, data.columns].to_csv(OUTPUT / f"{split}.csv", index=False)

    # Separate class weights because the training split has changed.
    counts = pixels[0, 1:]
    freq = counts / max(counts.sum(), 1)
    weights = 1.0 / np.sqrt(np.maximum(freq, 1e-7))
    weights /= weights.mean()
    weights = np.clip(weights, 0.3, 5.0)
    np.save(OUTPUT / "class_weights.npy", np.insert(weights.astype(np.float32), 0, 0.0))
    (OUTPUT / "split_report.txt").write_text(
        "Group-safe new split; original results/train.csv, val.csv, test.csv remain unchanged.\n"
        "Target proportions: 75% train, 12.5% val, 12.5% test.\n"
        + "\n".join(f"{name}: {int(sizes[s])} images" for s, name in enumerate(["train", "val", "test"]))
        + "\nMissing classes: " + (", ".join(missing) if missing else "none") + "\n",
        encoding="utf-8",
    )
    assert all(len(new_df.loc[new_df.split_id == s]) > 0 for s in range(3))
    print(f"\nSaved NEW splits to {OUTPUT}")
    print("Original split CSVs and trained models were NOT changed.")
    print("Do not compare old SegFormer scores directly against new-split CNN scores.")


if __name__ == "__main__":
    main()
