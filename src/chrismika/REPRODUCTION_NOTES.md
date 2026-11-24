# Baseline reproduction: DeepLabV3+ / ResNet-50 (chrismika)

Reproduces the CNN from Warren-Rhodes et al. (2023), *Nature Astronomy*, using the original
MATLAB script `UAV_CNN_matlab_scripts/NNtrainingScripts.m` (github.com/SETI/endo) as the reference.

## Data
- Zenodo record 7384288 ("Conv Net Data"), `data.zip` (613,900,455 bytes), unmodified.
- 8,496 RGB image / label pairs, 267 x 267, 6.9 cm/pixel (`6p9cmVis*.png`).
- 12 classes (IDs 0-11, order from the original script): BorderPixels, PolygonRidge, AeolianCover,
  MottledGround, Road, ErodedRidgesAndTumuli, Tumulus, Objects, PatternedGround,
  DrainageChannelRidge, MudCrack, SaltPan.
- Verified: all pairs matched, all 267x267, all pixels in classes 0-11
  (total 605,671,344 px = 8,496 x 267 x 267).
- Strong class imbalance: AeolianCover 42.7% of pixels; Objects 0.02%; BorderPixels 0.0008%
  (54 images). Predicting AeolianCover everywhere would give ~43% pixel accuracy.

## Split
- `split_seed42.csv`: random 75 / 12.5 / 12.5 split (train 6,372 / val 1,062 / test 1,062),
  numpy seed 42.
- Ratios from the original (commented-out) split code; the original set no seed, so its exact
  split cannot be recovered.
- All 12 classes occur in every split (test: BorderPixels in 8 images, Objects in 13).
- The same split must be used for all experiments so results are comparable.

## Settings matching the original
| Setting | Original (MATLAB) | This reproduction (PyTorch) |
|---|---|---|
| Architecture | `deeplabv3plusLayers`, ResNet-50, ImageNet-pretrained | `smp.DeepLabV3Plus`, ResNet-50, ImageNet-pretrained |
| Input size | 224 x 224 x 3 | 224 x 224 x 3 |
| Frozen layers | `layers(2:16)` | conv1, bn1, layer1[0] (same layers; 0.08 M params) |
| Final layer LR | LearnRateFactor 100 | head LR = 100 x base LR |
| Optimizer | Adam, lr 1e-4 | Adam, lr 1e-4 |
| LR schedule | 'piecewise' (default: x0.1 every 10 epochs) | StepLR(10, 0.1) |
| Epochs / batch | 50 / 16, shuffle every epoch | 50 / 16, shuffle every epoch |
| Loss | weighted pixel classification | weighted cross-entropy |
| Class weights | median frequency: median(imFreq)./imFreq | same formula |
| Early stopping | ValidationPatience 3 | patience 3 |
| Model kept | best validation loss | best validation loss |
| Augmentation | none (code commented out) | none |

## Differences from the original (and why)
1. **Resizing 267 -> 224:** not specified in the original. We resize the whole tile
   (bilinear for images, nearest-neighbor for masks so class IDs stay integers).
2. **Class weights computed on the training split:** the original computed them on the test
   set, which leaks test information into training.
3. **Validation once per epoch:** the original's ValidationFrequency used an undefined variable.
   Patience therefore counts epochs.
4. **Input normalization:** ImageNet mean/std (what the PyTorch pretrained ResNet-50 expects);
   MATLAB zero-centers inputs.
5. **Final upsampling:** bilinear (smp) instead of MATLAB's learnable transposed convolution.
6. **Evaluation:** GlobalAccuracy, MeanAccuracy, MeanIoU and WeightedIoU as in
   `evaluateSemanticSegmentation`, computed at 224 x 224; MeanBFScore not computed.
7. **Training seed:** seed 0 for weight initialization and shuffling (recorded in config.json).

## Important interpretation note
The paper's 56.9-87.5% figure is the probability of detecting biosignatures with a
deep-learning-targeted search strategy, NOT CNN segmentation accuracy. CNN results are compared
with the paper's Extended Data Table 4 (6.9 cm/pixel), and improvements are compared with this
reproduced baseline on the same test split.

## Environment
Windows 11, NVIDIA RTX 4090 (24 GB), conda env `marsrover`, Python 3.12.16,
PyTorch 2.11.0+cu128, segmentation-models-pytorch.

## How to run (from the Mars_rover folder)
    python deep-learning-fs2026\src\chrismika\train_baseline.py --run-name baseline_seed0
    python deep-learning-fs2026\src\chrismika\evaluate.py --run-name baseline_seed0

## Results

All leakage-free results use `split_grouped.csv`. Decisions between experiments were made on
VALIDATION mIoU; test results are reported only. Full numbers for every run (configs, histories,
metrics, per-class results, confusion matrices) are in `final_results/` (`summary.csv` = one-table overview).

### Run 1: faithful reproduction, original protocol (random split `split_seed42.csv`)
Best epoch 22 of 25 (val loss 0.1825). Test (1,062 images):
GlobalAccuracy 0.919 | MeanAccuracy 0.961 | MeanIoU 0.747 | WeightedIoU 0.854 | mIoU excl. BorderPixels 0.802.
Rare classes over-predicted (high recall, low precision): BorderPixels 100% / 14%, Objects 98.8% / 42%.
Comparison with paper (Extended Data Table 4, 6.9 cm, precision / recall):
PolygonRidge paper 92.3% / 88.8% vs ours 86.9% / 93.9%; PatternedGround paper 54.6% / 56.7% vs ours 77.1% / 95.4%.
(The paper reports BF-score, precision, recall and confidence for 3 classes only; no mIoU. The paper
describes 7 classes incl. "Dome"; the public code/data use 12 classes without "Dome".)

### Data leakage in the original protocol (key finding)
- Images with identical per-class pixel counts form groups of exactly 18 (IDs i, i+64, i+128, ...):
  the public dataset is 472 unique tiles x 18 augmented copies (rotation/reflection/illumination),
  consistent with the paper's "18-fold" augmentation applied BEFORE splitting.
- With a random image-level split, 1,062 / 1,062 test images have a copy of the same tile in training.
  Test scores under the original protocol therefore partly measure memorization.
- Fix: `split_grouped.csv`, a group-level 75 / 12.5 / 12.5 split (all copies of a tile in one split;
  3 multi-tile groups with identical counts kept together). Split seed 123 chosen from 1,000 seeds by a
  label-only rule decided before training: every class present in every split, and minimum deviation of
  each split's class mix from the overall mix. 0 groups shared between splits.
- Limitation: test = ~59 unique tiles; BorderPixels 1 tile per split, Objects 2 test tiles -> noisy IoUs.

### Run 2: original settings, leakage-free split (`baseline_grouped_seed0`)
Stopped on val loss (patience 3): best epoch 1 of 4. Test: GlobalAccuracy 0.684 | MeanIoU 0.427 |
WeightedIoU 0.535. Real overfitting visible (train loss 0.93 -> 0.39, val loss 0.97 -> 1.10), previously
hidden by leakage. Val loss was dominated by a few heavily weighted rare-class pixels.

### Run 3: model selection on val mIoU, patience 10 (`grouped_miou_p10_seed0/1/2`), reference model
Same model and settings as Run 2; only the stopping/selection rule changed. Repeated with 3 training seeds:

| Seed | Best epoch | Val mIoU | Test mIoU |
|---|---|---|---|
| 0 | 11 | 0.475 | 0.540 |
| 1 | 10 | 0.457 | 0.536 |
| 2 | 19 | 0.452 | 0.536 |
| **Mean ± SD** | | **0.462 ± 0.012** | **0.537 ± 0.003** |

Run-to-run noise: val mIoU varies by ~0.01-0.02 between seeds. An experiment counts as an improvement
only if its val mIoU is clearly outside the seed range (0.452-0.475).
Still overfits (train loss ~0.14, val loss ~1.6). BorderPixels never predicted (1 training tile).
Scoring at native 267x267 instead of 224x224 changes mIoU by < 0.001 (sanity check).

### Test-time augmentation (TTA) and ensemble: the only clear improvements
TTA = average predictions over 8 flips / 90-degree rotations (no retraining).

| Model | Val mIoU | Test mIoU | Test mIoU excl. BorderPixels |
|---|---|---|---|
| Run 3, single model (3 seeds) | 0.462 ± 0.012 | 0.537 ± 0.003 | 0.586 |
| + TTA (3 seeds) | 0.479 ± 0.019 | 0.557 ± 0.003 | 0.607 |
| 3-seed ensemble | 0.473 | 0.556 | 0.607 |
| **3-seed ensemble + TTA (final model)** | **0.480** | **0.565** | **0.616** |

TTA improved every seed on both val and test (+0.020 test mIoU, ~6x the seed SD). The ensemble adds little
beyond TTA on validation (0.480 vs 0.479) but removes dependence on a lucky seed.
Final model per-class test IoU: SaltPan 0.81, MudCrack 0.78, PatternedGround 0.73, Road 0.72,
AeolianCover 0.71, MottledGround 0.65, PolygonRidge 0.63, DrainageChannelRidge 0.54,
ErodedRidgesAndTumuli 0.48, Objects 0.38, Tumulus 0.34, BorderPixels 0.00.

### Controlled experiments (one change vs Run 3, seed 0, no TTA)

| Exp | Change | Val mIoU | Test mIoU | Verdict |
|---|---|---|---|---|
| A | Zoom-crop augmentation (60-100%), flip/rot90, brightness/contrast | 0.449 | 0.505 | Worse (lowest test); smaller train-val gap but scale mismatch |
| B | sqrt class weights | 0.455 | 0.546 | No significant change (rare-class precision rose) |
| C | Cross-entropy + Dice loss | 0.473 | 0.537 | No significant change |
| D | U-Net + scSE attention | 0.447 | 0.528 | No significant change |
| E | Head LR x10 (instead of x100) | 0.459 | 0.542 | No significant change |
| F | Weight decay 1e-4 (AdamW) | 0.458 | 0.528 | No significant change |
| G | Input 288 px (scored at native 267) | 0.463 | 0.539 | No significant change |
| H | ResNet-101 encoder | 0.460 | 0.538 | No significant change |
| I | ResNeXt-50 encoder | 0.480 | 0.509 | Not an improvement: val just above seed range but lowest test -> likely chance (multiple comparisons) |

### Learning curve (Run 3 settings, subsets of training TILES, seed 0)

| Training tiles | Groups / images | Val mIoU | Test mIoU |
|---|---|---|---|
| 25% | 82 / 1,620 | 0.350 | 0.354 |
| 50% | 163 / 3,384 | 0.425 | 0.525 |
| 75% | 244 / 4,896 | 0.434 | 0.520 |
| 100% | all / 6,372 | 0.462 ± 0.012 | 0.537 ± 0.003 |

Performance rises with the number of unique training tiles, steeply up to 50% and more slowly after,
still rising on validation at 100%. With 25% of tiles, Road was absent from training (IoU 0) and
MudCrack collapsed on test: rare classes need enough distinct tiles. (One seed per fraction: read the trend.)

### Summary

| Stage | Test mIoU |
|---|---|
| Faithful reproduction, original (leaky) protocol | 0.747 (inflated by leakage) |
| Same model, leakage-free split | 0.427 |
| + model selection on val mIoU, patience 10 | 0.537 ± 0.003 (3 seeds) |
| + test-time augmentation | 0.557 ± 0.003 (3 seeds) |
| + 3-seed ensemble | 0.565 |
| 9 training / architecture variants (A-I) | no significant gain |

### Conclusions
1. The public dataset contains 18 augmented copies of each of 472 tiles; the original random split leaks
   copies of every test tile into training, so reported performance is overstated (0.747 -> 0.427 mIoU).
2. Selecting the model on val mIoU instead of the heavily class-weighted val loss is essential on the
   leakage-free split (0.427 -> 0.537, robust over 3 seeds).
3. TTA (+0.020, consistent) and a 3-seed ensemble give the final model: 0.565 test mIoU.
4. Loss, weighting, regularization, augmentation, decoder, resolution and encoder changes gave no gain
   beyond seed noise. The learning curve indicates that the main limit is the amount of unique labeled
   data (472 tiles), especially for rare classes, rather than the model.

### Limitations
- Test set = ~59 unique tiles; rare-class IoUs (BorderPixels, Objects) are very noisy.
- Experiments A-I and the learning curve use one seed each (only Run 3 and TTA were repeated).
- BorderPixels (54 images = 3 tiles) is likely a mosaic-edge artifact and is never predicted;
  mIoU excluding it is reported alongside.
- Possible residual spatial correlation between neighbouring tiles was not tested.

### Trained weights
Final model = checkpoints of `grouped_miou_p10_seed0`, `seed1`, `seed2` (~100 MB each), not stored in Git.
Packaged as `chrismika_final_weights.zip`; shared location to be agreed with the team (GitHub Release or
shared drive). Reproduce the final result with:
`python S\ensemble_eval.py --runs grouped_miou_p10_seed0 grouped_miou_p10_seed1 grouped_miou_p10_seed2 --name ens3_p10 --split-csv S\split_grouped.csv --split test --tta`

### Next steps
- Repeat the most promising variants (C, E, G) with 3 seeds before any claim.
- Group convention: all members use `split_grouped.csv` and report val mIoU over 3 seeds.
- Optional: spatially blocked split to test residual neighbour correlation.