# Geological habitat segmentation: best validation approach

**Best observed validation result:** 56.97% mean IoU, 78.00% pixel accuracy. This was achieved using a **SegFormer-B2 V2 + V3 ensemble with horizontal-flip test-time augmentation** on the saved grouped validation split.

**Important:** These were historical scores produced in Google Colab. The fine-tuned `best_model.pth` checkpoints were not preserved after Colab reset. Source files alone **do not contain a trained model** and this score cannot be reproduced until the checkpoints are restored or the models are retrained.

## Source files

- `dataset.py`: dataset loading, normalization, splits, class weighting.
- `dataset_v3.py`: V3 training-time augmentations (same validation preprocessing).
- `model_v2.py`: SegFormer-B2 with ImageNet-pretrained encoder and 12-class segmentation head.
- `train_v2.py`: V2 training setup.
- `model_v3.py`: ADE20K segmentation-pretrained SegFormer-B2, with a 12-class head.
- `train_v3.py`: V3 training setup.
- `ensemble_eval.py`: exact V2/V3 probability averaging with horizontal-flip TTA on the validation set.

## Required data

Obtain Zenodo record 7384288, "Conv Net Data". Extract image folders at `data/ImageData/6cm/Vis/` and label folders at `data/LabelData/6cm/Vis/`. Keep datasets outside Git. The `results/` folder includes saved split CSVs and `class_weights.npy` needed to reproduce training.

## Required trained weights for evaluation

- `src/yaya/results/experiment_2/best_model.pth`
- `src/yaya/results/experiment_3/best_model.pth`

`python src/yaya/ensemble_eval.py` evaluates the ensemble **only if both weights are present**. The weights should be stored via an approved artifact repository or Git LFS if recovered or retrained, not pushed as ordinary Git files.

## Metric limitation

The validation set contains zero labeled Road and Objects pixels. The mIoU follows the original scripts' convention: exclude border class and average across classes with nonzero prediction-or-target union. This split does not guarantee geographic independence of nearby tiles.
