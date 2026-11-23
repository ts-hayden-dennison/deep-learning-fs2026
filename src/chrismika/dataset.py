"""Dataset for the Salar de Pajonales UAV segmentation data (Zenodo 7384288).

Preprocessing decisions (see REPRODUCTION_NOTES.md):
- Images 267x267 are resized to 224x224 (the MATLAB network input size).
  Image: bilinear. Mask: nearest-neighbor, so class IDs stay integers.
- Normalization: ImageNet mean/std, which the PyTorch ImageNet-pretrained
  ResNet-50 expects. (MATLAB zero-centers inputs instead; documented difference.)
- No augmentation: augmentation is commented out in the original script.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASSES = ['BorderPixels', 'PolygonRidge', 'AeolianCover', 'MottledGround', 'Road',
           'ErodedRidgesAndTumuli', 'Tumulus', 'Objects', 'PatternedGround',
           'DrainageChannelRidge', 'MudCrack', 'SaltPan']
NUM_CLASSES = len(CLASSES)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class PajonalesDataset(Dataset):
    def __init__(self, data_root, split_csv, split, size=224):
        data_root = Path(data_root)
        self.img_dir = data_root / "ImageData" / "6cm" / "Vis"
        self.lbl_dir = data_root / "LabelData" / "6cm" / "Vis"
        df = pd.read_csv(split_csv)
        self.ids = sorted(df.loc[df["split"] == split, "id"].tolist())
        self.size = size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        i = self.ids[idx]
        with Image.open(self.img_dir / f"6p9cmVis{i}.png") as im:
            img = im.convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        with Image.open(self.lbl_dir / f"6p9cmVisLabel{i}.png") as lb:
            # Do NOT convert the mask's color mode: that could change the class values.
            lbl = lb.resize((self.size, self.size), Image.NEAREST)

        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        y = torch.from_numpy(np.asarray(lbl, dtype=np.int64))
        return x, y
    