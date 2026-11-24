"""Collect all runs into one table: results/summary.csv. Run from Mars_rover:
  python deep-learning-fs2026\\src\\chrismika\\summarize.py
max_val_mIoU is the highest validation mIoU over the epochs (use it to CHOOSE between experiments).
"""
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
rows = []
for run in sorted((PROJECT / "results").iterdir()):
    cfg_p, hist_p = run / "config.json", run / "history.csv"
    if run.name.startswith("smoke") or not (cfg_p.exists() and hist_p.exists()):
        continue
    cfg = json.loads(cfg_p.read_text())
    h = pd.read_csv(hist_p)
    cw = cfg.get("class_weights", "median")
    row = {"run": run.name,
           "split": Path(cfg.get("split_csv", "split_seed42.csv")).name,
           "arch": cfg.get("arch", "deeplabv3plus"), "attention": cfg.get("attention", "none"),
           "loss": cfg.get("loss", "ce"), "weights": cw if isinstance(cw, str) else "median",
           "augment": cfg.get("augment", False), "head_lr_x": cfg.get("head_lr_factor", 100),
           "wd": cfg.get("weight_decay", 0.0), "monitor": cfg.get("monitor", "val_loss"),
           "patience": cfg.get("patience"), "seed": cfg.get("seed"),
           "encoder": cfg.get("encoder", "resnet50"), "size": cfg.get("size", 224),
           "train_frac": cfg.get("train_fraction", 1.0),
           "epochs_run": len(h), "max_val_mIoU": round(h["val_miou"].max(), 4)}
    for name in ["val", "val_tta", "test", "test_tta", "val_native", "test_native"]:
        m = run / name / "metrics.json"
        if m.exists():
            d = json.loads(m.read_text())
            row[f"{name}_mIoU"] = round(d["MeanIoU"], 4)
            row[f"{name}_mIoU_noBorder"] = round(d["MeanIoU_excl_BorderPixels"], 4)
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(PROJECT / "results" / "summary.csv", index=False)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
print(f"\nSaved {PROJECT / 'results' / 'summary.csv'}")