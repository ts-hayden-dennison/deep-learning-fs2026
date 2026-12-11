from pathlib import Path
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
import random


ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "data/ImageData/6cm/Vis"
LABEL_DIR = ROOT / "data/LabelData/6cm/Vis"
RESULTS = ROOT / "src/yaya/results"

NUM_CLASSES = 12
IMAGE_SIZE = 288
SEED = 42
IGNORE_INDEX = 255

CLASSES = [
    "BorderPixels",
    "PolygonRidge",
    "AeolianCover",
    "MottledGround",
    "Road",
    "ErodedRidgesAndTumuli",
    "Tumulus",
    "Objects",
    "PatternedGround",
    "DrainageChannelRidge",
    "MudCrack",
    "SaltPan"
]

# ImageNet normalization for pretrained models
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def create_splits():

    df = pd.read_csv(RESULTS / "image_groups.csv")

    # Split by original image groups, not individual images
    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=0.75,
        random_state=SEED
    )

    train_idx, remaining_idx = next(
        splitter.split(df, groups=df["group"])
    )

    train = df.iloc[train_idx].copy()
    remaining = df.iloc[remaining_idx].copy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        train_size=0.5,
        random_state=SEED
    )

    val_idx, test_idx = next(
        splitter.split(
            remaining,
            groups=remaining["group"]
        )
    )

    val = remaining.iloc[val_idx].copy()
    test = remaining.iloc[test_idx].copy()

    # Verify that no image groups overlap
    assert not set(train.group) & set(val.group)
    assert not set(train.group) & set(test.group)
    assert not set(val.group) & set(test.group)

    train.to_csv(RESULTS / "train.csv", index=False)
    val.to_csv(RESULTS / "val.csv", index=False)
    test.to_csv(RESULTS / "test.csv", index=False)

    for name, split in [
        ("Train", train),
        ("Validation", val),
        ("Test", test)
    ]:
        print(
            f"{name}: {len(split)} images, "
            f"{split.group.nunique()} groups"
        )

    print("No overlapping mask groups.")


class HabitatDataset(Dataset):

    def __init__(self, split, augment=False):

        self.data = pd.read_csv(
            RESULTS / f"{split}.csv"
        )

        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        with Image.open(IMAGE_DIR / row["image"]) as img:
            image = img.convert("RGB")

        with Image.open(LABEL_DIR / row["mask"]) as img:
            mask = torch.from_numpy(
                np.array(img).astype(np.int64)
            )

        image = TF.to_tensor(image)

        # Ignore border pixels
        mask[mask == 0] = IGNORE_INDEX

        # Training-only augmentation
        if self.augment:

            if random.random() < 0.5:
                image = torch.flip(image, dims=[2])
                mask = torch.flip(mask, dims=[1])

            if random.random() < 0.5:
                image = torch.flip(image, dims=[1])
                mask = torch.flip(mask, dims=[0])

            k = random.randint(0, 3)

            image = torch.rot90(image, k, dims=[1, 2])
            mask = torch.rot90(mask, k, dims=[0, 1])

            image = TF.adjust_brightness(
                image, random.uniform(0.9, 1.1)
            )

            image = TF.adjust_contrast(
                image, random.uniform(0.9, 1.1)
            )

        # Additional training augmentation
        if self.augment:

            # Random zoom while preserving image-mask alignment
            if random.random() < 0.5:
                h, w = mask.shape
                scale = random.uniform(0.80, 1.0)
                crop_h = int(h * scale)
                crop_w = int(w * scale)
                top = random.randint(0, h - crop_h)
                left = random.randint(0, w - crop_w)
                image = TF.resized_crop(
                    image, top, left,
                    crop_h, crop_w, [h, w],
                    interpolation=TF.InterpolationMode.BILINEAR
                )
                mask = TF.resized_crop(
                    mask.unsqueeze(0).float(),
                    top, left, crop_h, crop_w, [h, w],
                    interpolation=TF.InterpolationMode.NEAREST
                ).squeeze(0).long()

            if random.random() < 0.4:
                image = (image + torch.randn_like(image) * 0.025).clamp(0, 1)

            if random.random() < 0.4:
                image = TF.adjust_gamma(image, random.uniform(0.85, 1.15))

        # Standardize RGB channels
        image = TF.normalize(image, MEAN, STD)

        # Preserve the original resolution through padding
        height, width = mask.shape

        pad = [
            0, 0,
            IMAGE_SIZE - width,
            IMAGE_SIZE - height
        ]

        image = TF.pad(image, pad, fill=0)

        mask = TF.pad(
            mask.unsqueeze(0),
            pad,
            fill=IGNORE_INDEX
        ).squeeze(0)

        return image, mask


def calculate_class_weights():

    train = pd.read_csv(RESULTS / "train.csv")

    counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for name in train["mask"]:

        with Image.open(LABEL_DIR / name) as img:
            mask = np.array(img)

        counts += np.bincount(
            mask.flatten(),
            minlength=NUM_CLASSES
        )

    counts[0] = 0

    frequencies = counts / counts.sum()

    # Smoothed inverse-frequency weights
    weights = 1 / np.sqrt(
        np.maximum(frequencies, 0.0001)
    )

    weights[0] = 0

    weights[1:] /= weights[1:].mean()

    weights = np.clip(weights, 0, 5)

    np.save(RESULTS / "class_weights.npy", weights)

    print("\nTraining class weights:")

    for name, weight in zip(CLASSES, weights):
        print(f"{name}: {weight:.4f}")

    return torch.tensor(weights, dtype=torch.float32)


if __name__ == "__main__":

    create_splits()
    calculate_class_weights()

    dataset = HabitatDataset("train", augment=True)

    image, mask = dataset[0]

    print("\nProcessed image shape:", image.shape)
    print("Processed mask shape:", mask.shape)
    print("Mask values:", torch.unique(mask))
    print("Dataset preparation completed.")