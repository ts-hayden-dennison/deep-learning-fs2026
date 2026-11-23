"""Train segmentation models on the Salar de Pajonales data.

Run from the Mars_rover folder. Defaults reproduce the original MATLAB settings:
  python deep-learning-fs2026\\src\\chrismika\\train_baseline.py --run-name baseline_seed0

Original (NNtrainingScripts.m): DeepLabV3+/ResNet-50, Adam, lr 1e-4 (final layer x100),
piecewise LR (x0.1 every 10 epochs), 50 epochs, batch 16, shuffle every epoch, median-frequency
class weights, validation patience 3, keep the best-validation-loss network, no augmentation.
Differences: class weights from the TRAIN split (original: test); validation once per epoch.

Experiment switches (defaults = original):
  --monitor val_miou          select/stop on validation mIoU instead of validation loss
  --augment                   random zoom-crop, flip/rot90, brightness/contrast jitter (train only)
  --class-weights sqrt|none   soften or remove the median-frequency class weights
  --loss ce_dice              weighted cross-entropy + Dice loss
  --arch unet --attention scse   U-Net decoder with scSE attention
  --head-lr-factor 10         final-layer LR multiplier (original 100)
  --weight-decay 1e-4         AdamW with weight decay (0 = Adam, original)
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from dataset import CLASSES, NUM_CLASSES, PajonalesDataset
from model import build_model, param_groups

HERE = Path(__file__).resolve().parent   # .../deep-learning-fs2026/src/chrismika
PROJECT = HERE.parents[2]                # .../Mars_rover


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=str(PROJECT / "data" / "data"))
    p.add_argument("--split-csv", default=str(HERE / "split_seed42.csv"))
    p.add_argument("--run-name", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr-factor", type=float, default=100)
    p.add_argument("--lr-drop-period", type=int, default=10)
    p.add_argument("--lr-drop-factor", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--monitor", choices=["val_loss", "val_miou"], default="val_loss")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--class-weights", choices=["median", "sqrt", "none"], default="median")
    p.add_argument("--loss", choices=["ce", "ce_dice"], default="ce")
    p.add_argument("--arch", choices=["deeplabv3plus", "unet"], default="deeplabv3plus")
    p.add_argument("--attention", choices=["none", "scse"], default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-batches", type=int, default=0, help="batches per epoch for smoke tests; 0 = all")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def median_freq_weights(ds):
    """MATLAB: imFreq = PixelCount ./ ImagePixelCount; w = median(imFreq) ./ imFreq (native 267x267 masks)."""
    pix = np.zeros(NUM_CLASSES, np.int64)
    img_pix = np.zeros(NUM_CLASSES, np.int64)
    for i in ds.ids:
        with Image.open(ds.lbl_dir / f"6p9cmVisLabel{i}.png") as lb:
            m = np.asarray(lb)
        c = np.bincount(m.ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
        pix += c
        img_pix[c > 0] += m.size
    imfreq = pix / img_pix
    return np.median(imfreq) / imfreq


@torch.no_grad()
def evaluate(net, loader, criterion, device, max_batches=0):
    net.eval()
    conf = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.int64, device=device)
    loss_sum, n = 0.0, 0
    for b, (x, y) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = net(x)
        loss_sum += criterion(out, y).item() * x.size(0)
        n += x.size(0)
        conf += torch.bincount(y.view(-1) * NUM_CLASSES + out.argmax(1).view(-1),
                               minlength=NUM_CLASSES * NUM_CLASSES)
    conf = conf.view(NUM_CLASSES, NUM_CLASSES).cpu().numpy().astype(np.float64)  # rows = true, cols = predicted
    tp, gt, pr = np.diag(conf), conf.sum(1), conf.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (gt + pr - tp)
    return {"loss": loss_sum / n, "pixel_acc": tp.sum() / conf.sum(),
            "miou": float(np.nanmean(iou[gt > 0])), "iou": iou}


def main():
    a = parse_args()
    set_seed(a.seed)
    device = "cuda"
    run_dir = PROJECT / "results" / a.run_name
    ckpt_dir = PROJECT / "checkpoints" / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PajonalesDataset(a.data_root, a.split_csv, "train", augment=a.augment)
    val_ds = PajonalesDataset(a.data_root, a.split_csv, "val")
    g = torch.Generator()
    g.manual_seed(a.seed)
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, generator=g,
                          num_workers=a.num_workers, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False,
                        num_workers=a.num_workers, pin_memory=True)
    print(f"Train {len(train_ds)} | Val {len(val_ds)} | arch={a.arch} attention={a.attention} | "
          f"loss={a.loss} | class_weights={a.class_weights} | augment={a.augment} | "
          f"head_lr_x{a.head_lr_factor:g} | wd={a.weight_decay:g} | monitor={a.monitor} p{a.patience} | seed={a.seed}")

    w = median_freq_weights(train_ds)
    if a.class_weights == "sqrt":
        w = np.sqrt(w)
    elif a.class_weights == "none":
        w = np.ones(NUM_CLASSES)
    print(f"Class weights ({a.class_weights}, training split):")
    for name, wi in zip(CLASSES, w):
        print(f"  {name:<22} {wi:9.4f}")
    ce = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    if a.loss == "ce_dice":
        dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
        criterion = lambda out, y: ce(out, y) + dice(out, y)
    else:
        criterion = ce

    net = build_model(arch=a.arch, attention=None if a.attention == "none" else a.attention).to(device)
    groups = param_groups(net, a.lr, a.head_lr_factor)
    if a.weight_decay > 0:
        opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    else:
        opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a.lr_drop_period, gamma=a.lr_drop_factor)

    config = vars(a) | {"class_weight_values": w.tolist(), "torch": torch.__version__,
                        "gpu": torch.cuda.get_device_name(0)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    log = run_dir / "history.csv"
    log.write_text("epoch,train_loss,val_loss,val_pixel_acc,val_miou,lr,seconds\n")

    best, bad = float("inf"), 0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        net.train()
        tl, tn = 0.0, 0
        for b, (x, y) in enumerate(train_dl):
            if a.max_batches and b >= a.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(x), y)
            loss.backward()
            opt.step()
            tl += loss.item() * x.size(0)
            tn += x.size(0)

        v = evaluate(net, val_dl, criterion, device, a.max_batches)
        lr = opt.param_groups[0]["lr"]
        sched.step()
        secs = time.time() - t0
        print(f"Epoch {epoch:2d} | train loss {tl/tn:.4f} | val loss {v['loss']:.4f} | "
              f"val pixAcc {v['pixel_acc']:.4f} | val mIoU {v['miou']:.4f} | lr {lr:.0e} | {secs:.0f}s",
              flush=True)
        with log.open("a") as f:
            f.write(f"{epoch},{tl/tn:.6f},{v['loss']:.6f},{v['pixel_acc']:.6f},{v['miou']:.6f},{lr},{secs:.1f}\n")

        score = v["loss"] if a.monitor == "val_loss" else -v["miou"]
        if score < best:
            best, bad = score, 0
            torch.save({"model": net.state_dict(), "epoch": epoch,
                        "val_iou": v["iou"].tolist(), "val_miou": v["miou"]}, ckpt_dir / "best.pt")
            print("  -> best so far, saved checkpoint")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"Early stopping: {a.monitor} did not improve for {a.patience} epochs.")
                break
    print(f"Done. Best {a.monitor} {abs(best):.4f}. Log: {log}")


if __name__ == "__main__":
    main()