"""Read-only audit of the existing geological segmentation dataset.

Place in src/yaya/ and run from project root:
    python src/yaya/audit_geology_data.py

Does not modify the dataset or saved splits.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
IMAGES = ROOT / "data" / "ImageData" / "6cm" / "Vis"
MASKS = ROOT / "data" / "LabelData" / "6cm" / "Vis"

CLASSES = [
    "BorderPixels", "PolygonRidge", "AeolianCover", "MottledGround",
    "Road", "ErodedRidgesAndTumuli", "Tumulus", "Objects",
    "PatternedGround", "DrainageChannelRidge", "MudCrack", "SaltPan",
]


def main():
    print("Project:", ROOT)
    print("Image directory exists:", IMAGES.is_dir())
    print("Mask directory exists:", MASKS.is_dir())
    splits = {}
    for split in ("train", "val", "test"):
        path = RESULTS / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        df = pd.read_csv(path)
        required = {"image", "mask", "group"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path.name} columns: {list(df.columns)}; expected {sorted(required)}")
        splits[split] = df

    print("\nSPLIT SIZES")
    total = sum(len(df) for df in splits.values())
    all_groups = {}
    all_images = set()
    all_masks = set()
    for split, df in splits.items():
        groups = set(df["group"].astype(str))
        all_groups[split] = groups
        duplicated = int(df.duplicated(subset=["image"]).sum())
        print(f"{split:5}: {len(df):5,} images ({100*len(df)/total:5.1f}%), "
              f"{len(groups):3} groups, {duplicated} repeated image names")
        this_images = set(df["image"].astype(str))
        this_masks = set(df["mask"].astype(str))
        if all_images & this_images:
            print(f"  WARNING: repeated image names across splits: {len(all_images & this_images)}")
        if all_masks & this_masks:
            print(f"  WARNING: repeated mask names across splits: {len(all_masks & this_masks)}")
        all_images.update(this_images)
        all_masks.update(this_masks)
    print("Total:", total)

    print("\nGROUP LEAKAGE CHECK")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = all_groups[a] & all_groups[b]
        print(f"{a} vs {b}: {len(overlap)} overlapping groups", "WARNING" if overlap else "OK")

    print("\nSCANNING LABEL PIXELS (this may take a minute)")
    counts = {}
    for split, df in splits.items():
        pixel_counts = np.zeros(len(CLASSES), dtype=np.int64)
        missing = 0
        invalid = set()
        for i, (image_name, mask_name) in enumerate(zip(df["image"], df["mask"]), 1):
            if not (IMAGES / str(image_name)).is_file():
                missing += 1
            path = MASKS / str(mask_name)
            if not path.is_file():
                missing += 1
                continue
            with Image.open(path) as im:
                mask = np.asarray(im)
            if mask.ndim != 2:
                raise ValueError(f"Mask must contain class IDs in one channel: {path}, shape={mask.shape}")
            values = np.unique(mask)
            invalid.update(int(v) for v in values if v < 0 or v >= len(CLASSES))
            if not invalid:
                pixel_counts += np.bincount(mask.ravel(), minlength=len(CLASSES))
            if i % 2500 == 0:
                print(f"  {split}: scanned {i}/{len(df)} masks", flush=True)
        print(f"  {split}: missing image/mask files = {missing}; invalid class IDs = {sorted(invalid)}")
        counts[split] = pixel_counts

    print("\nPIXEL DISTRIBUTION BY CLASS (percent of each split)")
    print(f"{'ID':>2} {'Class':<27} {'Train':>8} {'Val':>8} {'Test':>8}")
    percentages = {s: 100.0 * n / max(n.sum(), 1) for s, n in counts.items()}
    for k, name in enumerate(CLASSES):
        print(f"{k:2} {name:<27} " + " ".join(f"{percentages[s][k]:7.2f}%" for s in ("train", "val", "test")))

    print("\nIMPORTANT WARNINGS")
    for k, name in enumerate(CLASSES[1:], 1):
        if counts["train"][k] == 0:
            print(f"  {name}: MISSING from training")
        if counts["val"][k] == 0:
            print(f"  {name}: MISSING from validation")
        if counts["test"][k] == 0:
            print(f"  {name}: MISSING from testing")
    val_salt = percentages["val"][11]
    test_salt = percentages["test"][11]
    if val_salt > 0 and test_salt / val_salt > 2:
        print(f"  SaltPan: test contains {test_salt / val_salt:.1f}x the validation pixel share")
    print("\nDONE. Splits and data were not modified.")


if __name__ == "__main__":
    main()
