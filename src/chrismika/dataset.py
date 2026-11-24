"""Dataset for the Salar de Pajonales UAV segmentation data (Zenodo 7384288).

Preprocessing (see REPRODUCTION_NOTES.md):
- 267x267 tiles resized to size x size (default 224; image bilinear, mask nearest-neighbor).
- ImageNet mean/std normalization (expected by the PyTorch ImageNet-pretrained encoders).
- augment=False (default) reproduces the original: no augmentation.
- augment=True (training only, experiment): random zoom-crop (60-100%), flip/rot90,
  brightness/contrast jitter (+-20%); same geometric transform on image and mask.
- mask_size: size of the returned mask (default = size). Use 267 to score at native resolution.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

CLASSES = ['BorderPixels', 'PolygonRidge', 'AeolianCover', 'MottledGround', 'Road',
           'ErodedRidgesAndTumuli', 'Tumulus', 'Objects', 'PatternedGround',
           'DrainageChannelRidge', 'MudCrack', 'SaltPan']
NUM_CLASSES = len(CLASSES)
NATIVE_SIZE = 267
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
ROTATIONS = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]


class PajonalesDataset(Dataset):
    def __init__(self, data_root, split_csv, split, size=224, augment=False, mask_size=None):
        data_root = Path(data_root)
        self.img_dir = data_root / "ImageData" / "6cm" / "Vis"
        self.lbl_dir = data_root / "LabelData" / "6cm" / "Vis"
        df = pd.read_csv(split_csv)
        self.ids = sorted(df.loc[df["split"] == split, "id"].tolist())
        self.size = size
        self.mask_size = mask_size or size
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def _augment(img, lbl):
        w, h = img.size
        crop = random.randint(int(0.6 * w), w)
        x0, y0 = random.randint(0, w - crop), random.randint(0, h - crop)
        box = (x0, y0, x0 + crop, y0 + crop)
        img, lbl = img.crop(box), lbl.crop(box)
        if random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            lbl = lbl.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rot = ROTATIONS[random.randint(0, 3)]
        if rot is not None:
            img, lbl = img.transpose(rot), lbl.transpose(rot)
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
        return img, lbl

    def __getitem__(self, idx):
        i = self.ids[idx]
        with Image.open(self.img_dir / f"6p9cmVis{i}.png") as im:
            img = im.convert("RGB")
        with Image.open(self.lbl_dir / f"6p9cmVisLabel{i}.png") as lb:
            lbl = lb.copy()   # keep the original mode: converting could change class values

        if self.augment:
            img, lbl = self._augment(img, lbl)
        img = img.resize((self.size, self.size), Image.BILINEAR)
        lbl = lbl.resize((self.mask_size, self.mask_size), Image.NEAREST)

        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        y = torch.from_numpy(np.asarray(lbl, dtype=np.int64))
        return x, y