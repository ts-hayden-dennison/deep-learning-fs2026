"""Train a terrain CNN, or evaluate a frozen checkpoint on a saved split."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import CLASSES, TerrainDataset, load_manifest
from .model import TerrainCNN

HERE = Path(__file__).resolve().parent


def save_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def supported_logits(logits, active_classes):
    allowed = torch.zeros(logits.shape[1], device=logits.device, dtype=torch.bool)
    allowed[active_classes] = True
    return logits.masked_fill(~allowed[None, :, None, None], -1e4)


def summarize(confusion: torch.Tensor) -> dict:
    matrix = confusion.double()
    tp = matrix.diag()
    actual, predicted = matrix.sum(1), matrix.sum(0)
    union = actual + predicted - tp
    per_class = {}
    for i, name in enumerate(CLASSES):
        if i == 0:
            continue
        per_class[name] = {"support": int(actual[i]),
                           "iou": float(tp[i] / union[i]) if union[i] else None,
                           "precision": float(tp[i] / predicted[i]) if predicted[i] else None,
                           "recall": float(tp[i] / actual[i]) if actual[i] else None}
    usable = union[1:] > 0
    return {"pixel_accuracy": float(tp.sum() / actual.sum()) if actual.sum() else None,
            "mean_iou": float((tp[1:][usable] / union[1:][usable]).mean()) if usable.any() else None,
            "per_class": per_class, "confusion_matrix": confusion.tolist()}


def run_epoch(model, loader, device, weights, active_classes, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    confusion = torch.zeros((12, 12), dtype=torch.int64)
    total_loss, total_mass, batches = 0.0, 0.0, 0
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            if max_batches is not None and batches >= max_batches:
                break
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = supported_logits(model(images), active_classes)
            mass = weights[masks].sum()
            # Border-only batches and unsupported classes have no supervised loss.
            if mass > 0:
                loss_sum = F.cross_entropy(logits, masks, weight=weights, ignore_index=0, reduction="sum")
                loss = loss_sum / mass
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                if training:
                    loss.backward()
                    optimizer.step()
                total_loss += loss_sum.detach().item()
                total_mass += mass.item()
            prediction = logits.detach().argmax(1)
            valid = masks != 0
            encoded = masks[valid] * 12 + prediction[valid]
            confusion += torch.bincount(encoded, minlength=144).reshape(12, 12).cpu()
            batches += 1
    result = summarize(confusion)
    result.update(loss=total_loss / total_mass if total_mass else None, batches=batches,
                  limited=max_batches is not None)
    return result


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def make_loader(root, manifest, split, size, batch_size, training=False):
    records = [record for record in manifest["records"] if record["split"] == split]
    if not records:
        raise ValueError(f"No samples for {split}")
    dataset = TerrainDataset(root, records, size=size, augment=training)
    # Zero workers works on Windows and keeps seeded augmentation reproducible.
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=0)


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def nonnegative_float(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return value


def train(args, epoch_callback=None):
    manifest = load_manifest(args.manifest)
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise ValueError("Choose an empty run directory to preserve previous experiments")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = device_for(args.device)
    counts = torch.tensor(manifest["splits"]["train"]["pixels"], dtype=torch.float32)
    counts[0] = 0
    active = torch.where(counts > 0)[0].tolist()
    if not active:
        raise ValueError("No labeled training pixels")
    weights = torch.zeros(12)
    weights[active] = counts[active].rsqrt()
    weights[active] /= weights[active].mean()
    weights = weights.to(device)
    loaders = {split: make_loader(args.data_root, manifest, split, args.image_size,
                                  args.batch_size, split == "train") for split in ("train", "val")}
    model = TerrainCNN(width=args.width).to(device)
    weight_decay = getattr(args, "weight_decay", 0.01)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=weight_decay)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = args.manifest.read_bytes()
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(classes=list(CLASSES), active_classes=active, manifest_sha256=digest, weight_decay=weight_decay,
                  device_used=str(device), torch_version=str(torch.__version__),
                  parameters=sum(p.numel() for p in model.parameters()),
                  loss="inverse-square-root training frequency weighted cross entropy; border ID 0 ignored",
                  grouping=manifest["grouping"], smoke_test=args.max_batches is not None)
    save_json(args.run_dir / "config.json", config)
    (args.run_dir / "manifest.json").write_bytes(manifest_bytes)
    print(f"Training on {device}; {config['parameters']:,} parameters; classes: {[CLASSES[i] for i in active]}", flush=True)
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    stopping_reference = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_result = run_epoch(model, loaders["train"], device, weights, active, optimizer, args.max_batches)
        val_result = run_epoch(model, loaders["val"], device, weights, active, max_batches=args.max_batches)
        if train_result["loss"] is None or val_result["loss"] is None:
            raise ValueError("A partition has no supervised pixels; inspect manifest and image size")
        entry = {"epoch": epoch, "train": train_result, "val": val_result}
        history.append(entry)
        save_json(args.run_dir / "history.json", history)
        print(f"Epoch {epoch}: train loss {train_result['loss']:.4f}; val loss {val_result['loss']:.4f}; val mIoU {val_result['mean_iou']:.4f}", flush=True)
        if val_result["loss"] < best:
            best, best_epoch = val_result["loss"], epoch
            torch.save({"model_state": model.state_dict(), "config": config,
                        "epoch": epoch, "val_metrics": val_result,
                        "class_weights": weights.cpu()}, args.run_dir / "best.pt")
        # Accumulate small improvements against the last meaningful improvement.
        # Checkpoint selection still retains the absolute lowest validation loss.
        if val_result["loss"] < stopping_reference - args.min_delta:
            stopping_reference, stale = val_result["loss"], 0
        else:
            stale += 1
        if epoch_callback is not None:
            epoch_callback(epoch, val_result)
        if stale >= args.patience:
            print(f"Early stopping: validation loss did not improve by more than {args.min_delta:g} "
                  f"for {args.patience} consecutive epochs", flush=True)
            break
    print(f"Saved best checkpoint to {args.run_dir / 'best.pt'}. Test split has not been evaluated.", flush=True)
    return {"best_val_loss": best, "best_epoch": best_epoch,
            "checkpoint": args.run_dir / "best.pt"}


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    if config["classes"] != list(CLASSES):
        raise ValueError("Checkpoint class mapping does not match this experiment")
    model = TerrainCNN(width=config["width"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def evaluate(args):
    device = device_for(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != config["manifest_sha256"]:
        raise ValueError("Use the unchanged training manifest for held-out evaluation")
    manifest = load_manifest(args.manifest)
    loader = make_loader(args.data_root, manifest, args.split, config["image_size"], args.batch_size)
    metrics = run_epoch(model, loader, device, checkpoint["class_weights"].to(device),
                        config["active_classes"], max_batches=args.max_batches)
    metrics.update(split=args.split, checkpoint_epoch=checkpoint["epoch"],
                   smoke_checkpoint=config["smoke_test"], active_classes=config["active_classes"],
                   loss_scope="training-supported classes; metrics include all non-border ground truth",
                   grouping=manifest["grouping"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, metrics)
    print(json.dumps(metrics, indent=2, allow_nan=False))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--data-root", type=Path, default=HERE / "data/data")
        sub.add_argument("--manifest", type=Path, default=HERE / "data/manifest.json")
        sub.add_argument("--batch-size", type=positive, default=8)
        sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        sub.add_argument("--threads", type=positive, default=4)
        sub.add_argument("--max-batches", type=positive, help="Smoke test only; truncates each split")
        if command == "train":
            sub.add_argument("--run-dir", type=Path, default=HERE / "runs/baseline")
            sub.add_argument("--epochs", type=positive, default=50)
            sub.add_argument("--patience", type=positive, default=5)
            sub.add_argument("--min-delta", type=nonnegative_float, default=1e-4,
                             help="Minimum absolute validation loss decrease to reset early stopping")
            sub.add_argument("--image-size", type=positive, default=224)
            sub.add_argument("--width", type=positive, default=16)
            sub.add_argument("--learning-rate", type=float, default=1e-3)
            sub.add_argument("--weight-decay", type=float, default=0.01)
            sub.add_argument("--seed", type=int, default=42)
        else:
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--split", choices=("val", "test"), default="test")
            sub.add_argument("--output", type=Path, default=HERE / "runs/test_metrics.json")
    args = parser.parse_args(argv)
    if args.command == "train" and (not np.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("learning rate must be finite and positive")
    if args.command == "train" and (not np.isfinite(args.weight_decay) or args.weight_decay < 0):
        parser.error("weight decay must be finite and nonnegative")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
