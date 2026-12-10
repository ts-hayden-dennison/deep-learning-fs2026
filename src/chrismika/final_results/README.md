# Results (chrismika) — start here

## ⭐ Best model: `best_model/`
DeepLabV3+ / ResNet-50 (ImageNet-pretrained), original settings, trained on the leakage-free split
`../split_grouped.csv`, model selected on validation mIoU (patience 10), training seed 0, best epoch 11.

| | mIoU | Pixel accuracy |
|---|---|---|
| Validation | 0.475 (0.499 with TTA) | 80.3% (81.9% with TTA) |
| Test | 0.540 (**0.561** with TTA) | 76.6% (78.1% with TTA) |

- Settings: `best_model/config.json` · Training log: `best_model/history.csv`
- Scores: `best_model/val/`, `val_tta/`, `test/`, `test_tta/` (`metrics.json`, `per_class.csv`)
- Plots: `best_model/test/` (predictions, confusion matrix, training curves)
- **Weights (107 MB):** download `deeplabv3plus_resnet50_seed0_best.pt` from the release
  https://github.com/ts-hayden-dennison/deep-learning-fs2026/releases/tag/chrismika-final-model-v1

## Other files
- `summary.csv`: every run in one table.
- `all_experiments/`: all other runs, kept as evidence for the report:
  - `baseline_seed0`: faithful reproduction on the original random split (test mIoU 0.747, inflated by leakage)
  - `baseline_grouped_seed0`: same model on the leakage-free split, original stopping rule (0.427)
  - `grouped_miou_p10_seed1`, `_seed2`: repeats of the best setup (3-seed test mIoU 0.537 ± 0.003)
  - `ensembles/ens3_p10`: 3-seed ensemble (+TTA: test mIoU 0.565)
  - `grouped_aug/sqrtw/cedice/unet_scse/headlr10/wd1e-4/size288/r101/rx50_seed0`: 9 experiments, none beat seed noise
  - `grouped_frac25/50/75_seed0`: learning curve
  - `class_pixel_counts*.csv`, `split_class_distribution.csv`: class balance of the data and splits

Inside each run folder: `config.json` (settings), `history.csv` (per-epoch log), and `val/` / `test/`
(`metrics.json`: `MeanIoU` = mIoU, `GlobalAccuracy` = pixel accuracy).