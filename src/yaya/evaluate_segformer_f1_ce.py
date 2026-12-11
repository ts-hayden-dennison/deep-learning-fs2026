"""Calculate validation F1 and *unweighted* Cross-Entropy for saved SegFormer weights.

Place this next to dataset.py / model.py in src/yaya/.

From repository root:
  python src/yaya/evaluate_segformer_f1_ce.py --model v1
  python src/yaya/evaluate_segformer_f1_ce.py --model ensemble

The ensemble requires BOTH separately trained V2 and V3 checkpoints.
It evaluates the ORIGINAL group split used for the historical SegFormer scores.
"""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import CLASSES, HabitatDataset, IGNORE_INDEX, NUM_CLASSES

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SPECS = {
    "v1": ("model", RESULTS / "segformer_v1_recovered" / "best_model.pth"),
    "v2": ("model_v2", RESULTS / "experiment_2" / "best_model.pth"),
    "v3": ("model_v3", RESULTS / "experiment_3" / "best_model.pth"),
}


def load_model(name, device):
    module_name, path = SPECS[name]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {name.upper()} trained checkpoint: {path}\n"
            "The .py model definition alone is not a trained model."
        )
    model_class = importlib.import_module(module_name).HabitatSegFormer
    net = model_class()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.to(device).eval()
    return net


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("v1", "v2", "v3", "ensemble"), default="v1")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0,
                        help="Temporary check only: N validation images; 0 means ALL images")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("--batch-size must be positive and --limit cannot be negative")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(6, max(1, torch.get_num_threads())))
    names = ("v2", "v3") if args.model == "ensemble" else (args.model,)
    nets = [load_model(name, device) for name in names]

    dataset = HabitatDataset("val", augment=False)  # ORIGINAL split, not results/cnn_split
    if args.limit:
        dataset = torch.utils.data.Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)
    ce_sum = 0.0
    valid_count = 0

    print(f"Model: {args.model} | Device: {device} | Validation images: {len(dataset)}", flush=True)
    with torch.inference_mode():
        for step, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            if args.model == "ensemble":
                # Replicates the original V2 + V3, four-prediction horizontal-flip TTA.
                prob = torch.zeros((images.size(0), NUM_CLASSES, *labels.shape[-2:]),
                                   device=device, dtype=torch.float32)
                for net in nets:
                    prob += net(images).float().softmax(1)
                    prob += net(images.flip(-1)).float().softmax(1).flip(-1)
                prob /= 4.0
            else:
                prob = nets[0](images).float().softmax(1)

            predicted = prob.argmax(1)
            valid = (labels != IGNORE_INDEX) & (labels != 0)  # Ignore padding and border class.
            if not valid.any():
                continue
            true_labels = labels[valid].long()
            predicted_labels = predicted[valid].long()
            encoded = true_labels * NUM_CLASSES + predicted_labels
            confusion += torch.bincount(
                encoded, minlength=NUM_CLASSES * NUM_CLASSES
            ).reshape(NUM_CLASSES, NUM_CLASSES).cpu()

            # CE = -log(predicted probability of the true class), averaged per valid pixel.
            safe_labels = labels.long().clamp(min=0, max=NUM_CLASSES - 1)
            target_prob = prob.gather(1, safe_labels.unsqueeze(1)).squeeze(1)
            ce_sum += (-target_prob[valid].clamp_min(1e-12).log()).double().sum().item()
            valid_count += valid.sum().item()
            if step % 50 == 0:
                print(f"Evaluated {min(step * args.batch_size, len(dataset))}/{len(dataset)} images", flush=True)

    if valid_count == 0:
        raise RuntimeError("No valid geological pixels were found")

    cm = confusion.numpy().astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    union = tp + fp + fn
    evaluated = (union > 0)
    evaluated[0] = False
    f1 = np.divide(2 * tp, 2 * tp + fp + fn,
                   out=np.full(NUM_CLASSES, np.nan), where=(2 * tp + fp + fn) > 0)
    iou = np.divide(tp, union, out=np.full(NUM_CLASSES, np.nan), where=union > 0)
    precision = np.divide(tp, tp + fp, out=np.full(NUM_CLASSES, np.nan), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.full(NUM_CLASSES, np.nan), where=(tp + fn) > 0)

    macro_f1 = float(np.mean(f1[evaluated]))
    miou = float(np.mean(iou[evaluated]))
    accuracy = float(tp.sum() / cm.sum())
    cross_entropy = ce_sum / valid_count

    out = pd.DataFrame({
        "Class": CLASSES, "Support": cm.sum(axis=1).astype(np.int64),
        "Precision": precision, "Recall": recall, "F1": f1, "IoU": iou,
    })
    out = out.iloc[1:].copy()  # Drop BorderPixels from reported classes.
    save_path = RESULTS / f"validation_f1_ce_{args.model}.csv"
    out.to_csv(save_path, index=False)

    print(f"\nVALIDATION RESULTS — {args.model.upper()}")
    print(f"Pixel accuracy:          {accuracy:.2%}")
    print(f"Mean IoU:                {miou:.2%}")
    print(f"Macro F1:                {macro_f1:.2%}")
    print(f"Cross-Entropy (CE):      {cross_entropy:.4f}  (unweighted; lower is better)")
    print(f"F1 uses {evaluated.sum()} evaluated classes with nonzero prediction/label union.")
    print(f"Per-class results saved: {save_path}")
    if args.limit:
        print("PREVIEW ONLY. Re-run WITHOUT --limit to get full validation metrics.")


if __name__ == "__main__":
    main()
