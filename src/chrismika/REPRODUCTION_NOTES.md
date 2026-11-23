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
(to be filled in after evaluation)