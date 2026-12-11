import random
import math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from dataset_v3 import (
    HabitatDataset,
    RESULTS,
    NUM_CLASSES,
    IGNORE_INDEX
)

from model_v3 import HabitatSegFormer, CombinedLoss


DATA_RESULTS = RESULTS
RESULTS = RESULTS / "experiment_3"
RESULTS.mkdir(exist_ok=True)

SEED = 42
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 6e-5
WEIGHT_DECAY = 0.05
PATIENCE = 5
WARMUP = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Calculate pixel accuracy and mean IoU
def calculate_metrics(confusion):

    confusion = confusion.double()

    tp = confusion.diag()

    union = (
        confusion.sum(dim=0)
        + confusion.sum(dim=1)
        - tp
    )

    valid = union > 0
    valid[0] = False

    iou = tp[valid] / union[valid]

    accuracy = tp.sum() / confusion.sum()

    return accuracy.item(), iou.mean().item()


# Run one training or validation epoch
def run_epoch(model, loader, criterion,
              optimizer=None, scaler=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0

    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64,
        device=DEVICE
    )

    for images, masks in tqdm(
        loader,
        desc="Training" if training else "Validation",
        leave=False
    ):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        # Mixed precision for faster GPU training
        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):

                logits = model(images)
                loss = criterion(logits, masks)

            if training:

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                # Prevent excessively large gradients
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item()

        # Update confusion matrix
        with torch.no_grad():

            predictions = logits.argmax(dim=1)
            valid = masks != IGNORE_INDEX

            indices = (
                masks[valid] * NUM_CLASSES
                + predictions[valid]
            )

            confusion += torch.bincount(
                indices,
                minlength=NUM_CLASSES ** 2
            ).reshape(NUM_CLASSES, NUM_CLASSES)

    accuracy, miou = calculate_metrics(confusion)

    return total_loss / len(loader), accuracy, miou


def main():

    # Set random seeds
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print("Training device:", DEVICE)

    # Load prepared datasets
    train_data = HabitatDataset(
        "train", augment=True
    )

    val_data = HabitatDataset(
        "val", augment=False
    )

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        sampler=RandomSampler(
            train_data,
            replacement=False,
            num_samples=3072
        ),
        num_workers=2,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=DEVICE.type == "cuda"
    )

    model = HabitatSegFormer().to(DEVICE)

    # Load previously calculated class weights
    weights = torch.tensor(
        np.load(DATA_RESULTS / "class_weights.npy"),
        dtype=torch.float32
    ).to(DEVICE)

    weights = torch.sqrt(weights)
    weights[1:] /= weights[1:].mean()
    weights = weights.clamp(max=3.0)

    print("Adjusted class weights:", weights.cpu().numpy())

    criterion = CombinedLoss(weights)

    # AdamW optimizer with regularization
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.network.segformer.parameters(),
                "lr": 2e-5
            },
            {
                "params": model.network.decode_head.parameters(),
                "lr": 1e-4
            }
        ],
        weight_decay=WEIGHT_DECAY
    )

    # Warmup and cosine learning rate schedule
    def lr_schedule(epoch):

        if epoch < WARMUP:
            return (epoch + 1) / WARMUP

        progress = (
            (epoch - WARMUP) / (EPOCHS - WARMUP)
        )

        return 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_schedule
    )

    scaler = torch.amp.GradScaler(
        DEVICE.type,
        enabled=DEVICE.type == "cuda"
    )

    best_miou = -1
    no_improvement = 0
    history = []
    start_epoch = 0

    checkpoint_path = RESULTS / "last_checkpoint.pth"

    # Resume training if a checkpoint exists
    if checkpoint_path.exists():

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        best_miou = checkpoint["best_miou"]
        no_improvement = checkpoint["no_improvement"]
        history = checkpoint["history"]

        print("Resuming from epoch:", start_epoch + 1)

    # Training loop
    for epoch in range(start_epoch, EPOCHS):

        train_loss, train_acc, train_miou = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )

        val_loss, val_acc, val_miou = run_epoch(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Train mIoU: {train_miou:.4f} | "
            f"Val mIoU: {val_miou:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "train_miou": train_miou,
            "val_miou": val_miou
        })

        pd.DataFrame(history).to_csv(
            RESULTS / "training_history.csv",
            index=False
        )

        # Save the best model
        if val_miou > best_miou:

            best_miou = val_miou
            no_improvement = 0

            torch.save(
                model.state_dict(),
                RESULTS / "best_model.pth"
            )

            print("Best model saved.")

        else:
            no_improvement += 1

        scheduler.step()

        # Save checkpoint after every epoch
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_miou": best_miou,
            "no_improvement": no_improvement,
            "history": history
        }, checkpoint_path)

        # Early stopping
        if no_improvement >= PATIENCE:
            print("Early stopping.")
            break

    print(f"\nBest validation mIoU: {best_miou:.4f}")

    # Save training and validation plots
    history = pd.DataFrame(history)

    for metric in ["loss", "accuracy", "miou"]:

        plt.figure(figsize=(8, 5))

        plt.plot(
            history["epoch"],
            history[f"train_{metric}"],
            label="Training"
        )

        plt.plot(
            history["epoch"],
            history[f"val_{metric}"],
            label="Validation"
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.title(f"Training and Validation {metric}")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            RESULTS / f"{metric}_curve.png"
        )

        plt.close()


if __name__ == "__main__":
    main()