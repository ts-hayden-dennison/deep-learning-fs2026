"""Evaluate an ensemble: average the class probabilities of several trained runs (optionally with TTA).
Run from Mars_rover, e.g.:
  python deep-learning-fs2026\\src\\chrismika\\ensemble_eval.py --runs grouped_miou_p10_seed0 grouped_miou_p10_seed1 grouped_miou_p10_seed2 --name ens3_p10 --split-csv deep-learning-fs2026\\src\\chrismika\\split_grouped.csv --split val --tta
Outputs: results/ensembles/<name>/<split>[_tta]/
"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import NUM_CLASSES, PajonalesDataset
from evaluate import PROJECT, compute_metrics, predict_proba
from model import build_model


def load_run(run, device):
    cfg = json.loads((PROJECT / "results" / run / "config.json").read_text())
    att = cfg.get("attention", "none")
    net = build_model(arch=cfg.get("arch", "deeplabv3plus"),
                      attention=None if att in (None, "none") else att).to(device)
    net.load_state_dict(torch.load(PROJECT / "checkpoints" / run / "best.pt", map_location=device)["model"])
    return net.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data-root", default=str(PROJECT / "data" / "data"))
    p.add_argument("--split-csv", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--tta", action="store_true")
    a = p.parse_args()
    device = "cuda"

    nets = [load_run(r, device) for r in a.runs]
    ds = PajonalesDataset(a.data_root, a.split_csv, a.split)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    conf = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.int64, device=device)
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        prob = sum(predict_proba(n, x, a.tta) for n in nets) / len(nets)
        conf += torch.bincount(y.view(-1) * NUM_CLASSES + prob.argmax(1).view(-1),
                               minlength=NUM_CLASSES * NUM_CLASSES)
    conf = conf.view(NUM_CLASSES, NUM_CLASSES).cpu().numpy().astype(np.float64)

    summary, per_class = compute_metrics(conf)
    summary |= {"runs": a.runs, "split": a.split, "tta": a.tta}
    out = PROJECT / "results" / "ensembles" / a.name / (a.split + ("_tta" if a.tta else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    per_class.to_csv(out / "per_class.csv", index=False)

    print(f"=== Ensemble {a.name} ({len(nets)} models), {a.split}{' + TTA' if a.tta else ''} ===")
    for k in ["GlobalAccuracy", "MeanAccuracy", "MeanIoU", "WeightedIoU", "MeanIoU_excl_BorderPixels"]:
        print(f"  {k:<28} {summary[k]:.4f}")
    print(per_class[["name", "accuracy", "precision", "IoU"]].round(4).to_string(index=False))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()