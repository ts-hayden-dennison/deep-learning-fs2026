# Results of all experiments (chrismika)

Numbers only (settings, training logs, scores). Trained weights are NOT stored in Git (~100 MB each).
Full explanation: ../REPRODUCTION_NOTES.md. Overview of every run in one table: `summary.csv`.

## ⭐ Final model (use this)
**3-seed ensemble + test-time augmentation, leakage-free split (`split_grouped.csv`)**
- Result: `ensembles/ens3_p10/test_tta/metrics.json` -> **test mIoU 0.565** (0.616 excl. BorderPixels)
- Made of three models: `grouped_miou_p10_seed0`, `grouped_miou_p10_seed1`, `grouped_miou_p10_seed2`
  (DeepLabV3+ / ResNet-50, original settings, model chosen on validation mIoU with patience 10)
- Plots (predictions, confusion matrix, training curves): `grouped_miou_p10_seed0/test/` and `test_tta/`

## Reference runs
| Folder | What it is | Test mIoU |
|---|---|---|
| `baseline_seed0` | Faithful reproduction, ORIGINAL random split (leaky, inflated) | 0.747 |
| `baseline_grouped_seed0` | Same model, leakage-free split, original stopping rule | 0.427 |
| `grouped_miou_p10_seed0/1/2` | Reference model (3 seeds): selection on val mIoU, patience 10 | 0.537 ± 0.003 |

## Experiments (one change vs reference, seed 0): none beat seed noise
| Folder | Change |
|---|---|
| `grouped_aug_seed0` | A: zoom-crop augmentation (worse) |
| `grouped_sqrtw_seed0` | B: sqrt class weights |
| `grouped_cedice_seed0` | C: cross-entropy + Dice loss |
| `grouped_unet_scse_seed0` | D: U-Net + scSE attention |
| `grouped_headlr10_seed0` | E: head learning rate x10 |
| `grouped_wd1e-4_seed0` | F: weight decay 1e-4 |
| `grouped_size288_seed0` | G: input 288 px (scored at native 267: see `*_native`) |
| `grouped_r101_seed0` | H: ResNet-101 encoder |
| `grouped_rx50_seed0` | I: ResNeXt-50 encoder |

## Learning curve
`grouped_frac25_seed0`, `grouped_frac50_seed0`, `grouped_frac75_seed0`: trained on 25/50/75% of training tiles.

## Inside each run folder
- `config.json`: every setting used (to reproduce the run)
- `history.csv`: loss and validation mIoU per epoch
- `val/`, `test/`: `metrics.json` (overall scores), `per_class.csv`, `confusion_matrix_counts.csv`
- `*_tta/`: same with test-time augmentation; `*_native/`: scored at the original 267x267 resolution

## Data-analysis files
`class_pixel_counts*.csv`, `split_class_distribution.csv`: class balance of the dataset and splits.