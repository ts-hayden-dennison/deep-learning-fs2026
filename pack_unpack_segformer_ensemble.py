"""Pack two trusted SegFormer checkpoints into one .pt file, or unpack it.

Run from any directory:
    python pack_unpack_segformer_ensemble.py pack
    python pack_unpack_segformer_ensemble.py unpack

`unpack` should be run from the root of deep-learning-fs2026. It writes to
src/yaya/results/experiment_2 and experiment_3 to work with existing scripts.
"""
import argparse
from pathlib import Path
import torch

DOWNLOADS = Path.home() / "Downloads"
V2 = DOWNLOADS / "segformer_V2_best_model.pth"
V3 = DOWNLOADS / "segformer_V3_best_model.pth"
BUNDLE = DOWNLOADS / "segformer_V2_V3_ensemble.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "unpack"))
    args = parser.parse_args()

    if args.action == "pack":
        for p in (V2, V3):
            if not p.is_file():
                raise FileNotFoundError(f"Missing trained weights: {p}")
        # These files are your own trusted checkpoints, not downloaded from strangers.
        v2_checkpoint = torch.load(V2, map_location="cpu", weights_only=False)
        v3_checkpoint = torch.load(V3, map_location="cpu", weights_only=False)
        torch.save({"segformer_v2": v2_checkpoint, "segformer_v3": v3_checkpoint}, BUNDLE)
        print(f"Created ONE ensemble checkpoint: {BUNDLE}")
        print(f"Size: {BUNDLE.stat().st_size / 1024**2:.1f} MiB")
    else:
        if not BUNDLE.is_file():
            raise FileNotFoundError(f"Place the shared .pt file in Downloads: {BUNDLE}")
        project_root = Path.cwd()
        if not (project_root / "src/yaya").is_dir():
            raise FileNotFoundError("Run unpack from your deep-learning-fs2026 project root.")
        # Only unpack a bundle received from a trusted teammate.
        bundle = torch.load(BUNDLE, map_location="cpu", weights_only=False)
        for name, folder in (("segformer_v2", "experiment_2"), ("segformer_v3", "experiment_3")):
            dest = project_root / "src/yaya/results" / folder / "best_model.pth"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise FileExistsError(f"Refusing to overwrite an existing checkpoint: {dest}")
            torch.save(bundle[name], dest)
            print(f"Restored: {dest}")
        print("Use the existing evaluation/inference scripts from the GitHub repo.")


if __name__ == "__main__":
    main()
