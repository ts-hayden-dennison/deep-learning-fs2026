"""Verified SETI image/mask pairing and conservative split construction."""

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# IDs from SETI/endo/UAV_CNN_matlab_scripts/NNtrainingScripts.m, 0:11.
CLASSES = (
    "BorderPixels", "PolygonRidge", "AeolianCover", "MottledGround",
    "Road", "ErodedRidgesAndTumuli", "Tumulus", "Objects",
    "PatternedGround", "DrainageChannelRidge", "MudCrack", "SaltPan",
)
COLORS = np.array([
    [0, 0, 0], [255, 115, 223], [0, 197, 255], [55, 108, 189],
    [25, 25, 25], [240, 204, 230], [181, 53, 53], [50, 50, 50],
    [85, 255, 0], [231, 216, 240], [190, 232, 255], [216, 240, 231],
], dtype=np.uint8)


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        mask = np.array(image)
    if mask.ndim != 2 or mask.dtype != np.uint8 or mask.max() >= len(CLASSES):
        raise ValueError(f"Expected a single-channel label-ID mask (0..11): {path}")
    return mask


def mask_group(mask: np.ndarray) -> str:
    """Group exact label maps under all 90-degree rotations and reflections.

    This keeps rotations and brightness variants with the same mask together.
    Unrelated tiles with identical masks are conservatively merged. This does
    not establish geographic independence or detect arbitrary-angle crops.
    """
    hashes = []
    for flip in (mask, np.fliplr(mask)):
        for k in range(4):
            array = np.ascontiguousarray(np.rot90(flip, k))
            hashes.append(hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest())
    return min(hashes)


def improve_class_coverage(groups: dict, keys: list[str]):
    """Swap equally sized groups to fill missing classes without losing others."""
    presence = {key: np.array(groups[key][0]["pixels"]) > 0 for key in keys}
    partitions = {key: groups[key][0]["split"] for key in keys}
    coverage = {split: sum((presence[key].astype(int) for key in keys
                            if partitions[key] == split), np.zeros(12, dtype=int))
                for split in ("train", "val", "test")}
    eligible = sum((presence[key].astype(int) for key in keys), np.zeros(12, dtype=int)) >= 3
    for split in coverage:
        for label in range(1, 12):
            if coverage[split][label] or not eligible[label]:
                continue
            changed = False
            for incoming in keys:
                donor = partitions[incoming]
                if donor == split or not presence[incoming][label]:
                    continue
                for outgoing in keys:
                    if partitions[outgoing] != split or len(groups[outgoing]) != len(groups[incoming]):
                        continue
                    delta = presence[incoming].astype(int) - presence[outgoing].astype(int)
                    after_receiver, after_donor = coverage[split] + delta, coverage[donor] - delta
                    # Keep every already represented class in both partitions.
                    if np.any((coverage[split][1:] > 0) & (after_receiver[1:] == 0)):
                        continue
                    if np.any((coverage[donor][1:] > 0) & (after_donor[1:] == 0)):
                        continue
                    coverage[split], coverage[donor] = after_receiver, after_donor
                    partitions[incoming], partitions[outgoing] = split, donor
                    for record in groups[incoming]:
                        record["split"] = split
                    for record in groups[outgoing]:
                        record["split"] = donor
                    changed = True
                    break
                if changed:
                    break


def build_manifest(root: Path, seed: int = 42) -> dict:
    root = root.resolve()
    image_dir = root / "ImageData/6cm/Vis"
    label_dir = root / "LabelData/6cm/Vis"
    image_paths = list(image_dir.glob("*.png"))
    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")
    records, groups, histogram = [], defaultdict(list), np.zeros(12, dtype=np.int64)
    skipped = []
    paired_masks = set()
    for path in sorted(image_paths):
        match = re.fullmatch(r"6p9cmVis(\d+)\.png", path.name)
        if not match:
            raise ValueError(f"Unexpected image filename: {path.name}")
        label = label_dir / f"6p9cmVisLabel{match[1]}.png"
        mask = read_mask(label)
        paired_masks.add(label.name)
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (mask.shape[1], mask.shape[0]):
                raise ValueError(f"Image must be RGB with matching mask dimensions: {path}")
        if not np.any(mask != 0):
            skipped.append(path.name)
            continue
        counts = np.bincount(mask.ravel(), minlength=12)
        histogram += counts
        group = mask_group(mask)
        record = {"image": path.relative_to(root).as_posix(),
                  "mask": label.relative_to(root).as_posix(), "group": group,
                  "height": mask.shape[0], "width": mask.shape[1],
                  "pixels": counts.tolist()}
        records.append(record)
        groups[group].append(record)
    extra_masks = {p.name for p in label_dir.glob("*.png")} - paired_masks
    if extra_masks:
        raise ValueError(f"Found {len(extra_masks)} masks without images")
    if len(groups) < 3:
        raise ValueError("At least three distinct mask groups are needed for train/val/test")
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: len(groups[key]), reverse=True)
    targets = {"train": .75 * len(records), "val": .125 * len(records), "test": .125 * len(records)}
    sizes = dict.fromkeys(targets, 0)
    for i, key in enumerate(keys):
        # Guarantee nonempty partitions, then fill the largest remaining deficit.
        empty = [name for name in sizes if sizes[name] == 0]
        candidates = empty if len(keys) - i == len(empty) else list(sizes)
        split = max(candidates, key=lambda name: targets[name] - sizes[name])
        for record in groups[key]:
            record["split"] = split
        sizes[split] += len(groups[key])
    improve_class_coverage(groups, keys)
    split_counts = {}
    for split in sizes:
        counts = np.sum([r["pixels"] for r in records if r["split"] == split], axis=0)
        split_counts[split] = {"images": sizes[split], "pixels": counts.tolist()}
    return {"version": 1, "seed": seed, "classes": list(CLASSES), "ignore_index": 0,
            "grouping": "exact masks invariant to 90-degree rotations and reflections; no geographic guarantee",
            "class_coverage": "best-effort equal-size group swaps; no guarantee for rare classes",
            "groups": len(groups), "skipped_border_only": skipped,
            "pixel_counts": histogram.tolist(), "splits": split_counts, "records": records}


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or manifest.get("classes") != list(CLASSES):
        raise ValueError("Unsupported manifest or class mapping")
    seen = {}
    for record in manifest["records"]:
        if record["split"] not in ("train", "val", "test"):
            raise ValueError("Invalid split in manifest")
        previous = seen.setdefault(record["group"], record["split"])
        if previous != record["split"]:
            raise ValueError("A mask group crosses data partitions")
    return manifest


class TerrainDataset(Dataset):
    def __init__(self, root: Path, records: list[dict], size: int = 224, augment: bool = False):
        if size < 8:
            raise ValueError("image size must be at least 8")
        self.root, self.records, self.size, self.augment = root, records, size, augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record["image"]) as image:
            image = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
            rgb = np.asarray(image, dtype=np.float32) / 255.0
        mask = read_mask(self.root / record["mask"])
        mask = np.array(Image.fromarray(mask).resize((self.size, self.size), Image.Resampling.NEAREST))
        if self.augment:
            k = random.randrange(4)
            rgb, mask = np.rot90(rgb, k), np.rot90(mask, k)
            if random.random() < .5:
                rgb, mask = np.fliplr(rgb), np.fliplr(mask)
        return (torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64))))
