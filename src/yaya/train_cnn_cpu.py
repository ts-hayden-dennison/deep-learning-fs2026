"""CPU-friendly geological segmentation experiment: DeepLabV3+ with ResNet18.

Put in src/yaya/ and run from project root:
    python src/yaya/train_cnn_cpu.py --train --epochs 3 --batch-size 2 --per-group 1 --val-per-group 1
    python src/yaya/train_cnn_cpu.py --validate
    python src/yaya/train_cnn_cpu.py --evaluate

Reads ONLY results/cnn_split; never modifies old split or models.
Runs on CPU; use a lighter ResNet18 encoder for speed. Val-per-group 1 uses a subset,
so provisional scores during training are NOT full-validation benchmark scores.
--validate computes the full validation set with saved best weights.
Test set is touched only by --evaluate.
"""
import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLIT = HERE / "results" / "cnn_split"
IMAGES = ROOT / "data" / "ImageData" / "6cm" / "Vis"
MASKS = ROOT / "data" / "LabelData" / "6cm" / "Vis"
OUT = HERE / "results" / "deeplab_resnet18_cpu"
CLASSES = [
    "BorderPixels", "PolygonRidge", "AeolianCover", "MottledGround", "Road",
    "ErodedRidgesAndTumuli", "Tumulus", "Objects", "PatternedGround",
    "DrainageChannelRidge", "MudCrack", "SaltPan",
]
NUM_CLASSES = len(CLASSES)
IGNORE = 255
SIZE = 288
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class GeologyDataset(Dataset):
    def __init__(self, split, augment=False):
        self.df = pd.read_csv(SPLIT / f"{split}.csv", dtype={"group": str})
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        with Image.open(IMAGES / row["image"]) as im:
            img = im.convert("RGB")
        with Image.open(MASKS / row["mask"]) as im:
            mask = im.copy()
        if img.size != mask.size:
            raise ValueError(f"Image and label dimensions differ: {row['image']}")
        if self.augment:
            # Mirror and rotate image AND mask identically.
            if random.random() < 0.5:
                img, mask = ImageOps.mirror(img), ImageOps.mirror(mask)
            if random.random() < 0.5:
                img, mask = ImageOps.flip(img), ImageOps.flip(mask)
            k = random.randrange(4)
            if k:
                img = img.rotate(90 * k, expand=True)
                mask = mask.rotate(90 * k, expand=True)
            # Only RGB colors change; integer mask IDs are untouched.
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.90, 1.10))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.90, 1.10))

        rgb = np.asarray(img, dtype=np.uint8)
        lbl = np.asarray(mask, dtype=np.int64)
        if lbl.ndim != 2 or lbl.min() < 0 or lbl.max() >= NUM_CLASSES:
            raise ValueError(f"Unexpected label values: {row['mask']}")
        h, w = lbl.shape
        if h > SIZE or w > SIZE:
            raise ValueError(f"Image larger than {SIZE}x{SIZE}: {row['image']}")
        padded_rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        padded_lbl = np.full((SIZE, SIZE), IGNORE, dtype=np.int64)
        padded_rgb[:h, :w] = rgb
        padded_lbl[:h, :w] = lbl
        padded_lbl[padded_lbl == 0] = IGNORE  # Ignore BorderPixels.
        x = torch.from_numpy(padded_rgb).permute(2, 0, 1).float() / 255.0
        x = (x - MEAN) / STD
        y = torch.from_numpy(padded_lbl)
        return x, y


def group_subset(dataset, per_group, seed):
    if per_group <= 0:
        return dataset
    rng = np.random.default_rng(seed)
    selected = []
    for indices in dataset.df.groupby("group", sort=False).indices.values():
        selected.extend(rng.choice(indices, size=min(per_group, len(indices)), replace=False).tolist())
    return Subset(dataset, selected)


def loader(dataset, batch_size, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      pin_memory=torch.cuda.is_available())


def build_model(pretrained):
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise RuntimeError("Install model dependency: python -m pip install segmentation-models-pytorch") from exc
    return smp.DeepLabV3Plus(encoder_name="resnet18",
                             encoder_weights="imagenet" if pretrained else None,
                             in_channels=3, classes=NUM_CLASSES, activation=None)


def calculate_scores(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    union = cm.sum(axis=0) + cm.sum(axis=1) - tp
    iou = np.divide(tp, union, out=np.zeros(NUM_CLASSES), where=union > 0)
    # The balanced split contains all 11 geological classes in validation/test.
    miou = iou[1:].mean()  # Fixed 11-class denominator, excluding BorderPixels.
    accuracy = tp.sum() / max(cm.sum(), 1)
    return float(miou), float(accuracy), iou


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for images, targets in data:
        images = images.to(device)
        predicted = model(images).argmax(dim=1).cpu()
        valid = targets != IGNORE
        labels = targets[valid]
        pred = predicted[valid]
        confusion += torch.bincount(labels * NUM_CLASSES + pred, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES).numpy()
    return calculate_scores(confusion)


def save_atomic(payload, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_check():
    for fname in ("train.csv", "val.csv", "test.csv", "class_weights.npy"):
        if not (SPLIT / fname).is_file():
            raise FileNotFoundError(SPLIT / fname)
    groups = {}
    for name in ("train", "val", "test"):
        ds = GeologyDataset(name)
        x, y = ds[0]
        groups[name] = set(ds.df["group"].astype(str))
        print(f"{name}: {len(ds):,} images | image {tuple(x.shape)} | mask {tuple(y.shape)}")
    assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"]), "Group leakage!"
    weights = np.load(SPLIT / "class_weights.npy")
    assert weights.shape == (NUM_CLASSES,), f"Unexpected class weights {weights.shape}"
    # A no-training baseline, for interpreting future CNN scores.
    val_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for maskname in pd.read_csv(SPLIT / "val.csv")["mask"]:
        with Image.open(MASKS / maskname) as im:
            m = np.asarray(im)
        val_counts += np.bincount(m.ravel(), minlength=NUM_CLASSES)
    majority = int(np.argmax(val_counts[1:]) + 1)
    majority_acc = val_counts[majority] / max(val_counts[1:].sum(), 1)
    print("No-training majority-class baseline:", CLASSES[majority])
    print(f"  Validation pixel accuracy: {majority_acc:.2%}")
    print(f"  Validation mean IoU (11 classes): {majority_acc/11:.2%}")
    print("CHECK PASSED. No training or saved files changed.")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check new split and majority baseline (no model)")
    mode.add_argument("--model-check", action="store_true", help="Test CNN forward pass on CPU without training")
    mode.add_argument("--train", action="store_true", help="Train CPU-friendly DeepLabV3+ ResNet18")
    mode.add_argument("--validate", action="store_true", help="Full validation for best saved CPU model")
    mode.add_argument("--evaluate", action="store_true", help="One-time test of saved best CNN")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--per-group", type=int, default=1,
                        help="Max augmented versions of each image group per training epoch; 0=all")
    parser.add_argument("--val-per-group", type=int, default=1,
                        help="Validation images per group during training; 0=all (slow)")
    parser.add_argument("--resume", action="store_true", help="Continue from last saved epoch; --epochs is total desired")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(min(args.threads, os.cpu_count() or 4))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if args.check:
        run_check()
        return
    if args.model_check:
        run_check()
        model = build_model(pretrained=False).eval()
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, SIZE, SIZE))
        assert output.shape == (1, NUM_CLASSES, SIZE, SIZE), output.shape
        print("CNN FORWARD PASS OK:", tuple(output.shape), "(untrained, no weights saved)")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.train:
        print("CPU-friendly DeepLabV3+ ResNet18; NOT the original ResNet50 paper baseline.", flush=True)
    print("Device:", device)
    OUT.mkdir(parents=True, exist_ok=True)
    best_path = OUT / "best_model.pth"

    if args.evaluate or args.validate:
        if not best_path.exists():
            raise FileNotFoundError(f"Train first; missing {best_path}")
        model = build_model(pretrained=False).to(device)
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        split_name = "test" if args.evaluate else "val"
        print(f"FULL {split_name.upper()} SET ({len(GeologyDataset(split_name))} images)", flush=True)
        miou, acc, iou = evaluate(model, loader(GeologyDataset(split_name), args.batch_size), device)
        print(f"{split_name.upper()} mIoU: {miou:.2%} | pixel accuracy: {acc:.2%}")
        for name, v in zip(CLASSES[1:], iou[1:]):
            print(f"  {name:<27} IoU={v:.2%}")
        pd.DataFrame({"class": CLASSES[1:], f"{split_name}_iou": iou[1:]}).to_csv(OUT / f"{split_name}_per_class.csv", index=False)
        return

    # Training. Class-weighted CE is the primary loss, like the original CNN code.
    model = build_model(pretrained=not args.resume).to(device)
    weights = torch.tensor(np.load(SPLIT / "class_weights.npy"), device=device, dtype=torch.float32)
    weights[0] = 0.0
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    val_dataset = group_subset(GeologyDataset("val"), args.val_per_group, 9001)
    val_data = loader(val_dataset, args.batch_size)
    print(f"Training uses up to {args.per_group} image(s)/group per epoch; "
          f"provisional validation uses {len(val_dataset)} images (NOT full validation).", flush=True)
    best_miou = -1.0
    start_epoch = 1
    last_path = OUT / "last_checkpoint.pth"
    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"No saved checkpoint to resume: {last_path}")
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_miou = float(checkpoint["best_miou"])
        start_epoch = int(checkpoint["epoch"]) + 1
        print(f"Resuming from epoch {start_epoch} (best provisional mIoU {best_miou:.2%})", flush=True)
    history = OUT / "history.csv"
    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()
        train_ds = group_subset(GeologyDataset("train", augment=True), args.per_group, 42 + epoch)
        train_data = loader(train_ds, args.batch_size, shuffle=True)
        model.train()
        loss_sum = 0.0
        for step, (images, targets) in enumerate(train_data, 1):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            if step == 1 or step % 25 == 0 or step == len(train_data):
                print(f"Epoch {epoch}/{args.epochs} batch {step}/{len(train_data)}", flush=True)
        miou, accuracy, iou = evaluate(model, val_data, device)
        record = {"epoch": epoch, "train_loss": round(loss_sum / len(train_data), 5),
                  "val_miou": round(miou, 5), "val_accuracy": round(accuracy, 5),
                  "elapsed_seconds": round(time.time() - start, 1)}
        with history.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=record.keys())
            if fh.tell() == 0:
                writer.writeheader()
            writer.writerow(record)
        if miou > best_miou:
            best_miou = miou
            save_atomic(model.state_dict(), best_path)
            pd.DataFrame({"class": CLASSES[1:], "val_iou": iou[1:]}).to_csv(OUT / "best_val_per_class.csv", index=False)
            print(f"Epoch {epoch}: {record}  NEW BEST (saved)", flush=True)
        else:
            print(f"Epoch {epoch}: {record}", flush=True)
        save_atomic({"epoch": epoch, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "best_miou": best_miou},
                    last_path)
    print("Best PROVISIONAL validation mIoU:", f"{best_miou:.2%}", "at", best_path)
    print("Run --validate for FULL validation mIoU; do not compare subset score with other models.")
    print("Test set has NOT been used. Run --evaluate only when ready for final test.")


if __name__ == "__main__":
    main()
