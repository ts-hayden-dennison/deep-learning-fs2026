# Experiment log (chrismika)
All commands run from the Mars_rover folder with `conda activate marsrover`.
S = deep-learning-fs2026\src\chrismika
Choose between experiments using validation mIoU; test results are reported only.

| Run name | Change | Command | Best val mIoU | Test mIoU |
|---|---|---|---|---|
| baseline_seed0 | Faithful reproduction, random (leaky) split | `python S\train_baseline.py --run-name baseline_seed0` | 0.751* | 0.747 (inflated) |
| baseline_grouped_seed0 | Original settings, grouped split | `python S\train_baseline.py --run-name baseline_grouped_seed0 --split-csv S\split_grouped.csv` | 0.361* | 0.427 |
| grouped_miou_p10_seed0 | Select on val mIoU, patience 10 (Run 3, reference) | `... --run-name grouped_miou_p10_seed0 --split-csv S\split_grouped.csv --monitor val_miou --patience 10` | 0.475 | 0.540 |
| grouped_aug_seed0 | Run 3 + zoom-crop augmentation (Exp A) | `... --monitor val_miou --patience 10 --augment` | 0.449 | 0.505 |
| grouped_sqrtw_seed0 | Run 3 + sqrt class weights (Exp B) | `... --monitor val_miou --patience 10 --class-weights sqrt` | 0.455 | (to evaluate) |

*val mIoU of the saved (best val loss) epoch.
Evaluate any run: `python S\evaluate.py --run-name <run> --split-csv <same split csv> [--split val] [--tta]`