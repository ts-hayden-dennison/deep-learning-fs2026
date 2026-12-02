##########################
#  Final Data Cleaning   #
# Korina Beran  Nov 2026 #
##########################
# py ManageData.py --vis-dir data/ImageData/6cm/Vis --mask-dir data/LabelData/6cm/Vis --out-dir clean_splits

import argparse
import hashlib
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

class Tee:
    # Mirror stdout to both the terminal and a log file
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()

def extract_numeric_id(filename: str) -> int:
    # Extract trailing numeric index from filenames (e.g., 6p9cmVis1024.png -> 1024)
    match = re.search(r"(\d+)(?=\.[^.]+$)", filename)
    if not match:
        raise ValueError(f"Could not extract numeric ID from filename: {filename}")
    return int(match.group(1))

def compute_exact_hash(filepath: Path) -> str:
    # Stream file bytes in 64 KB chunks to compute SHA-256 for exact duplicate detection
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def compute_dihedral_invariant_fingerprint(img_path: Path, grid_size: int = 24) -> np.ndarray:
    # Build a descriptor invariant to rotations, flips, and brightness/contrast shifts
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((grid_size, grid_size), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32)
    # Z-score normalize pixel values so illumination shifts do not distort distance
    std = arr.std()
    norm_arr = (arr - arr.mean()) / (std if std > 1e-6 else 1.0)
    # Append L2-normalized intensity histogram across [-3, 3] sigma
    hist, _ = np.histogram(np.clip(norm_arr, -3.0, 3.0), bins=16, range=(-3.0, 3.0), density=True)
    hist_vec = hist.astype(np.float32) / (np.linalg.norm(hist) + 1e-8)
    # Generate all 8 D4 symmetries (4 rotations x 2 horizontal flips) and pick canonical min
    symmetries = []
    for k in range(4):
        rot = np.rot90(norm_arr, k)
        symmetries.append(np.concatenate([rot.ravel(), hist_vec]))
        symmetries.append(np.concatenate([np.fliplr(rot).ravel(), hist_vec]))
    return min(symmetries, key=lambda v: tuple(np.round(v[:64], 3)))

def pair_images_and_masks(vis_dir: Path, mask_dir: Path | None) -> pd.DataFrame:
    # Pair Vis images and masks by integer ID rather than string/alphabetical order
    vis_files = sorted(vis_dir.glob("*.png"), key=lambda p: extract_numeric_id(p.name))
    if not vis_files:
        raise FileNotFoundError(f"No .png files found in {vis_dir}")
    mask_by_id = {}
    if mask_dir is not None and mask_dir.exists():
        for mp in mask_dir.glob("*.png"):
            mask_by_id[extract_numeric_id(mp.name)] = mp
    records = []
    missing_masks = 0
    for vp in vis_files:
        idx = extract_numeric_id(vp.name)
        mp = mask_by_id.get(idx)
        if mask_dir is not None and mp is None:
            missing_masks += 1
        records.append({
            "numeric_id": idx,
            "vis_filename": vp.name,
            "vis_path": str(vp.resolve()),
            "mask_filename": mp.name if mp else "",
            "mask_path": str(mp.resolve()) if mp else "",
            "byte_size": vp.stat().st_size,
        })
    df = pd.DataFrame(records).sort_values("numeric_id").reset_index(drop=True)
    if missing_masks > 0:
        print(f"[WARNING] {missing_masks} Vis images did not have a matching mask ID in {mask_dir}", flush=True)
    return df

def cluster_augmented_variants(df: pd.DataFrame, aug_factor: int = 18, distance_threshold: float = 0.55, enforce_target_groups: bool = True) -> pd.DataFrame:
    # Group augmented variants of each base subframe so they stay in one split
    n = len(df)
    print(f"Computing invariant fingerprints for {n} images...", flush=True)
    fps = np.vstack([compute_dihedral_invariant_fingerprint(Path(p)) for p in df["vis_path"]])
    norms = np.linalg.norm(fps, axis=1, keepdims=True)
    fps_norm = fps / np.where(norms > 1e-8, norms, 1.0)
    assigned = np.full(n, -1, dtype=int)
    # Check deterministic block-of-18 vs stride-(N/18) index layouts first
    if n % aug_factor == 0:
        n_groups = n // aug_factor
        block_dists, stride_dists = [], []
        for g in range(min(25, n_groups)):
            b_sub = fps_norm[np.arange(g * aug_factor, (g + 1) * aug_factor)]
            block_dists.append(np.mean(np.linalg.norm(b_sub - b_sub[0], axis=1)))
            s_sub = fps_norm[np.arange(g, n, n_groups)]
            stride_dists.append(np.mean(np.linalg.norm(s_sub - s_sub[0], axis=1)))
        mean_block = float(np.mean(block_dists))
        mean_stride = float(np.mean(stride_dists))
        print(f"Pattern diagnostic -> Mean block-{aug_factor} dist: {mean_block:.4f} | Mean stride-{n_groups} dist: {mean_stride:.4f}", flush=True)
        if mean_block < distance_threshold and mean_block < mean_stride * 0.7:
            print(f"Detected contiguous block-{aug_factor} augmentation ordering.", flush=True)
            df["group_id"] = np.arange(n) // aug_factor
            df["variant_idx"] = np.arange(n) % aug_factor
            return df
        if mean_stride < distance_threshold and mean_stride < mean_block * 0.7:
            print(f"Detected strided-{n_groups} augmentation ordering.", flush=True)
            df["group_id"] = np.arange(n) % n_groups
            df["variant_idx"] = np.arange(n) // n_groups
            return df
    # Fallback: greedy similarity clustering on L2-normalized invariant fingerprints
    print(f"Clustering variants with distance_threshold={distance_threshold}...", flush=True)
    group_counter = 0
    for i in range(n):
        if assigned[i] != -1:
            continue
        dists = np.linalg.norm(fps_norm - fps_norm[i], axis=1)
        matches = np.where((assigned == -1) & (dists <= distance_threshold))[0]
        assigned[matches] = group_counter
        group_counter += 1
    # Merge smallest overflow clusters into nearest centroid until N // aug_factor remains
    if enforce_target_groups and (n % aug_factor == 0):
        target_groups = n // aug_factor
        if group_counter > target_groups:
            print(f"Merging {group_counter - target_groups} overflow clusters to match expected {target_groups} base subframes ({n} / {aug_factor})...", flush=True)
            while group_counter > target_groups:
                unique_ids, counts = np.unique(assigned, return_counts=True)
                smallest_id = int(unique_ids[int(np.argmin(counts))])
                small_mask = assigned == smallest_id
                small_centroid = fps_norm[small_mask].mean(axis=0)
                best_target, best_dist = None, np.inf
                for gid in unique_ids:
                    gid_int = int(gid)
                    if gid_int == smallest_id:
                        continue
                    d = float(np.linalg.norm(small_centroid - fps_norm[assigned == gid_int].mean(axis=0)))
                    if d < best_dist:
                        best_dist, best_target = d, gid_int
                assigned[small_mask] = best_target
                _, assigned = np.unique(assigned, return_inverse=True)
                group_counter = int(assigned.max()) + 1
    df["group_id"] = assigned
    df["variant_idx"] = df.groupby("group_id").cumcount()
    print(f"Finalized {group_counter} unique base subframe groups across {n} images.", flush=True)
    return df

def create_leak_free_splits(df: pd.DataFrame, train_ratio: float = 0.70, val_ratio: float = 0.15, test_ratio: float = 0.15, seed: int = 42) -> pd.DataFrame:
    # Split strictly by group_id so no augmented copy of a subframe spans train/val/test
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Ratios must sum to 1.0"
    gss_train = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    train_idx, temp_idx = next(gss_train.split(df, groups=df["group_id"]))
    temp_df = df.iloc[temp_idx]
    relative_val = val_ratio / (val_ratio + test_ratio)
    gss_val = GroupShuffleSplit(n_splits=1, train_size=relative_val, random_state=seed)
    val_sub_idx, test_sub_idx = next(gss_val.split(temp_df, groups=temp_df["group_id"]))
    val_idx, test_idx = temp_idx[val_sub_idx], temp_idx[test_sub_idx]
    df["split"] = ""
    df.iloc[train_idx, df.columns.get_loc("split")] = "train"
    df.iloc[val_idx, df.columns.get_loc("split")] = "val"
    df.iloc[test_idx, df.columns.get_loc("split")] = "test"
    # Assert zero group overlap across all three splits
    train_groups = set(df.loc[df["split"] == "train", "group_id"])
    val_groups = set(df.loc[df["split"] == "val", "group_id"])
    test_groups = set(df.loc[df["split"] == "test", "group_id"])
    assert len(train_groups & val_groups) == 0, "LEAKAGE DETECTED: train & val share groups!"
    assert len(train_groups & test_groups) == 0, "LEAKAGE DETECTED: train & test share groups!"
    assert len(val_groups & test_groups) == 0, "LEAKAGE DETECTED: val & test share groups!"
    return df

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Deduplicate and create leak-free splits for ENDO segmentation data.")
    parser.add_argument("--vis-dir", type=Path, default=Path("data/ImageData/6cm/Vis"), help="Path to Vis PNG folder.")
    parser.add_argument("--mask-dir", type=Path, default=None, help="Optional path to Mask PNG folder (if None, tries sibling 'Masks' or 'Labels').")
    parser.add_argument("--out-dir", type=Path, default=Path("clean_splits"), help="Output directory for leak-free CSV manifests.")
    parser.add_argument("--aug-factor", type=int, default=18)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--no-target-merge", action="store_true", help="Disable merging overflow clusters down to N // aug_factor.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    # Create output directory and attach Tee logger before printing pipeline output
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(args.out_dir / "data_cleaning_log.txt")
    print("Starting dataset management pipeline...", flush=True)
    # Auto-detect sibling mask folder if --mask-dir is omitted
    mask_dir = args.mask_dir
    if mask_dir is None:
        for candidate in ["Masks", "Mask", "Labels", "Label", "GT", "Annotations"]:
            cand_path = args.vis_dir.parent / candidate
            if cand_path.exists():
                mask_dir = cand_path
                print(f"Auto-detected mask directory: {mask_dir}", flush=True)
                break
    print(f"Pairing images from: {args.vis_dir}", flush=True)
    df = pair_images_and_masks(args.vis_dir, mask_dir)
    print(f"Loaded {len(df)} image records.", flush=True)
    # Step 1: Remove exact byte-identical duplicates via SHA-256
    print("Checking for exact byte-identical duplicates...", flush=True)
    df["sha256"] = [compute_exact_hash(Path(p)) for p in df["vis_path"]]
    exact_dups = df.duplicated(subset=["sha256"], keep="first").sum()
    if exact_dups > 0:
        print(f"Removed {exact_dups} exact byte-identical duplicate images.", flush=True)
        df = df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)
    else:
        print("0 exact byte-identical duplicates found.", flush=True)
    # Step 2: Cluster augmented variants into base subframe groups
    df = cluster_augmented_variants(df, aug_factor=args.aug_factor, distance_threshold=args.threshold, enforce_target_groups=not args.no_target_merge)
    # Step 3: Create leak-free train/val/test split on group_id
    print("Creating leak-free train/val/test splits...", flush=True)
    df = create_leak_free_splits(df, seed=args.seed)
    # Step 4: Write full grouped manifest and unaugmented base-only manifest
    full_csv = args.out_dir / "manifest_grouped_all.csv"
    base_csv = args.out_dir / "manifest_base_unaugmented.csv"
    df.to_csv(full_csv, index=False)
    base_df = df[df["variant_idx"] == 0].reset_index(drop=True)
    base_df.to_csv(base_csv, index=False)
    print("\n=== Leak-Free Split Summary ===", flush=True)
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        print(f"{split_name.upper():5s}: {len(sub):4d} images | {sub['group_id'].nunique():3d} unique base subframes", flush=True)
    print(f"\nSaved full grouped manifest: {full_csv.resolve()}", flush=True)
    print(f"Saved base-only manifest: {base_csv.resolve()}", flush=True)
    print(f"Saved terminal log: {(args.out_dir / 'data_cleaning_log.txt').resolve()}", flush=True)

if __name__ == "__main__":
    try:
        main()
    finally:
        if isinstance(sys.stdout, Tee):
            sys.stdout.close()
            sys.stdout = sys.stdout.terminal