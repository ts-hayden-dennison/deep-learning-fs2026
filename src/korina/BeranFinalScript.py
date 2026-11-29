##########################
#  Final Project Script  #
# Korina Beran  Nov 2026 #
##########################

# python BeranFinalScript.py --images-dir data/ImageData/6cm/Vis --masks-dir data/LabelData --output-dir outputs_rev --reverse

# IMPORTS
import argparse
import random
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights

# REPRODUCIBILITY AND LOGGING
def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Tee:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()

# GLOBAL CONFIGURATION
CLASSES = [
    "BorderPixels", "PolygonRidge", "AeolianCover", "MottledGround",
    "Road", "ErodedRidgesAndTumuli", "Tumulus", "Objects",
    "PatternedGround", "DrainageChannelRidge", "MudCrack", "SaltPan",]
NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = 255
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Original MATLAB training settings.
ORIGINAL_BATCH_SIZE = 16
ORIGINAL_LEARNING_RATE = 1e-4
ORIGINAL_EPOCHS = 50

# MATLAB evaluation focused on these class IDs.
FOCAL_BOUNDARY_CLASSES = {
    "PolygonRidge": 1,
    "Tumulus": 6,
    "PatternedGround": 8,}

# Four training configurations.
TRAINING_CONFIGS = [
    {"name": "bs16_lr1e-4_noaug", "batch_size": 16, "lr": 1e-4, "augment": False},
    {"name": "bs16_lr3e-4_aug",   "batch_size": 16, "lr": 3e-4, "augment": True},
    {"name": "bs32_lr1e-4_aug",   "batch_size": 32, "lr": 1e-4, "augment": True},
    {"name": "bs32_lr3e-4_aug",   "batch_size": 32, "lr": 3e-4, "augment": True},]

MODEL_NAMES = ["deeplabv3plus", "dae_deeplab", "attention_fusion"]
LOSS_NAMES = ["ce_dice", "focal_dice"]
OPTIMIZER_NAMES = ["adamw", "sgd"]

### STEP ONE: DATA ANALYSIS AND PREPROCESSING ###
def _normalize_stem_key(stem_or_rel):
    # Turn e.g. ".../6p9cmvislabel3335" or "6p9cmvislabel3335" into ".../6p9cmvis3335"
    return re.sub(r"vislabel(?=\d+)", "vis", stem_or_rel.lower())

def pair_image_mask_files(images_dir, masks_dir):
    image_root = Path(images_dir)
    mask_root = Path(masks_dir)
    if not image_root.exists():
        raise FileNotFoundError(image_root)
    if not mask_root.exists():
        raise FileNotFoundError(mask_root)

    image_files = sorted(p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    mask_files = sorted(p for p in mask_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    mask_index = {}
    for path in mask_files:
        relative = _normalize_stem_key(path.relative_to(mask_root).with_suffix("").as_posix())
        stem = _normalize_stem_key(path.stem)
        mask_index.setdefault(relative, []).append(path)
        mask_index.setdefault(stem, []).append(path)

    pairs, used_masks, missing = [], set(), []
    for image_path in image_files:
        relative = _normalize_stem_key(image_path.relative_to(image_root).with_suffix("").as_posix())
        stem = _normalize_stem_key(image_path.stem)
        candidates = mask_index.get(relative, []) or mask_index.get(stem, [])
        candidates = [p for p in dict.fromkeys(candidates) if str(p) not in used_masks]
        if len(candidates) == 1:
            mask_path = candidates[0]
            pairs.append((image_path, mask_path))
            used_masks.add(str(mask_path))
        elif len(candidates) == 0:
            missing.append(str(image_path))
        else:
            raise RuntimeError(f"Multiple masks match {image_path}. Use unique matching filenames.")

    if not pairs:
        raise RuntimeError("No image/mask pairs found. Check the directories and matching filenames.")

    print(f"Images paired with masks: {len(pairs)}")
    if missing:
        print(f"WARNING: {len(missing)} images lacked masks.")
    return pairs

def decode_mask(mask_path):
    array = np.asarray(Image.open(mask_path))
    if array.ndim == 3:
        if array.shape[2] == 4:
            array = array[:, :, :3]
        if not (np.array_equal(array[:, :, 0], array[:, :, 1]) and np.array_equal(array[:, :, 1], array[:, :, 2])):
            raise ValueError(
                f"RGB mask detected: {mask_path}. "
                "The exact dataset color palette is required to convert this mask into class IDs 0-11.")
        array = array[:, :, 0]

    array = array.astype(np.int64)
    allowed = set(range(NUM_CLASSES)) | {IGNORE_INDEX}
    invalid = [int(v) for v in np.unique(array) if int(v) not in allowed]
    if invalid:
        raise ValueError(
            f"Unexpected labels in {mask_path}: {invalid[:20]}. "
            "Expected integer IDs 0-11 or ignore value 255.")
    return array

def dominant_class(mask_path):
    mask = decode_mask(mask_path)
    valid = mask[mask != IGNORE_INDEX]
    if valid.size == 0:
        return "all_ignore"
    counts = np.bincount(valid, minlength=NUM_CLASSES)
    return CLASSES[int(np.argmax(counts))]

def split_pairs(pairs, seed=42):
    rows = [
        {"image": str(img), "mask": str(msk), "dominant_class": dominant_class(msk)}
        for img, msk in pairs]
    df = pd.DataFrame(rows)
    try:
        train_df, temp_df = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["dominant_class"])
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed, stratify=temp_df["dominant_class"])
    except ValueError:
        print("WARNING: Some classes are too rare for stratification. Using reproducible random splitting.")
        train_df, temp_df = train_test_split(df, test_size=0.30, random_state=seed, shuffle=True)
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed, shuffle=True)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

def plot_split_diagnostics(train_df, val_df, test_df, output_dir):
    output_dir = Path(output_dir)
    names = ["Training", "Validation", "Test"]
    counts = [len(train_df), len(val_df), len(test_df)]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, counts)
    ax.set_ylabel("Number of images")
    ax.set_title("Dataset Split")
    for bar, value in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_dir / "data_split_sizes.png", dpi=300)
    plt.close(fig)

    distributions = pd.DataFrame({
        "Training": train_df["dominant_class"].value_counts(),
        "Validation": val_df["dominant_class"].value_counts(),
        "Test": test_df["dominant_class"].value_counts(),
    }).fillna(0).reindex(CLASSES, fill_value=0)
    ax = distributions.plot(kind="bar", figsize=(14, 6))
    ax.set_title("Dominant Class Distribution by Split")
    ax.set_ylabel("Number of images")
    ax.set_xlabel("Class")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution_by_split.png", dpi=300)
    plt.close()
    distributions.to_csv(output_dir / "split_class_distribution.csv")

def compute_class_weights(train_df):
    frequencies = np.zeros(NUM_CLASSES, dtype=np.float64)
    for mask_path in train_df["mask"]:
        mask = decode_mask(mask_path)
        valid = mask[mask != IGNORE_INDEX]
        if valid.size == 0:
            continue
        counts = np.bincount(valid, minlength=NUM_CLASSES)
        present = counts > 0
        frequencies[present] += counts[present] / valid.size
    frequencies /= max(len(train_df), 1)
    nonzero = frequencies[frequencies > 0]
    median_frequency = np.median(nonzero) if len(nonzero) else 1.0
    weights = np.ones(NUM_CLASSES, dtype=np.float32)
    for i, freq in enumerate(frequencies):
        if freq > 0:
            weights[i] = median_frequency / freq
    weights = np.clip(weights, 0.05, 20.0)
    return torch.tensor(weights, dtype=torch.float32), frequencies

### DATASET AND AUGMENTATION ###
class SegmentationDataset(Dataset):
    def __init__(self, dataframe, image_size=224, augment=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_size = image_size
        self.augment = augment
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    def __len__(self):
        return len(self.dataframe)
    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image = Image.open(row["image"]).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR)
        mask = Image.open(row["mask"]).resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST)
        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            rotations = random.randint(0, 3)
            if rotations:
                image = image.rotate(90 * rotations)
                mask = mask.rotate(90 * rotations)
            # Image-only brightness and contrast changes.
            if random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        image_array = np.asarray(image).astype(np.float32) / 255.0
        mask_array = np.asarray(mask)
        if mask_array.ndim != 2:
            raise ValueError(f"Mask {row['mask']} is not indexed. Expected a single-channel mask.")
        x = (torch.from_numpy(image_array).permute(2, 0, 1) - self.mean) / self.std
        y = torch.from_numpy(mask_array.astype(np.int64)).long()
        return x, y

### STEP TWO: MODEL ARCHITECTURES ###
def to_unit_rgb(x):
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return torch.clamp(x * std + mean, 0.0, 1.0)

def from_unit_rgb(x):
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std

class ResNetFeatureEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        network = resnet50(weights=weights)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4
        # Approximate the early-layer freezing in MATLAB.
        for module in [self.stem, self.layer1]:
            for parameter in module.parameters():
                parameter.requires_grad = False
    def forward(self, x):
        low = self.layer1(self.stem(x))
        high = self.layer4(self.layer3(self.layer2(low)))
        return low, high

class ASPP(nn.Module):
    def __init__(self, in_channels=2048, out_channels=256):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True))])
        for dilation in (6, 12, 18):
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, out_channels, kernel_size=3,
                        padding=dilation, dilation=dilation, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),))
        # No BatchNorm after global pooling: avoids batch-size-one failures in 1x1 branch.
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),)
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),)
    def forward(self, x):
        size = x.shape[-2:]
        outputs = [branch(x) for branch in self.branches]
        pooled = F.interpolate(self.global_pool(x), size=size, mode="bilinear", align_corners=False)
        outputs.append(pooled)
        return self.project(torch.cat(outputs, dim=1))

class DeepLabV3PlusHead(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.aspp = ASPP(2048, 256)
        self.low_project = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),)
        self.decoder = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),)
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)
    def forward(self, low, high, output_size):
        x = F.interpolate(self.aspp(high), size=low.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder(torch.cat([x, self.low_project(low)], dim=1))
        return F.interpolate(self.classifier(x), size=output_size, mode="bilinear", align_corners=False)

class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.encoder = ResNetFeatureEncoder(pretrained)
        self.head = DeepLabV3PlusHead(num_classes)
    def forward(self, x):
        low, high = self.encoder(x)
        return self.head(low, high, x.shape[-2:]), None, None

class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),)
    def forward(self, x):
        reconstruction = self.decoder(self.encoder(x))
        return F.interpolate(reconstruction, size=x.shape[-2:], mode="bilinear", align_corners=False)

class DAEDeepLab(nn.Module):
    def __init__(self, num_classes, pretrained=True, noise_std=0.08):
        super().__init__()
        self.dae = DenoisingAutoencoder()
        self.segmenter = DeepLabV3Plus(num_classes, pretrained)
        self.noise_std = noise_std
    def forward(self, x):
        clean_target = to_unit_rgb(x)
        # Corruption is applied only during training.
        if self.training:
            noisy = torch.clamp(clean_target + torch.randn_like(clean_target) * self.noise_std, 0.0, 1.0)
        else:
            noisy = clean_target
        reconstruction = self.dae(from_unit_rgb(noisy))
        logits, _, _ = self.segmenter(reconstruction)
        return logits, reconstruction, clean_target

class AttentionFusion(nn.Module):
    def __init__(self, num_classes, pretrained=True, noise_std=0.08):
        super().__init__()
        self.dae = DenoisingAutoencoder()
        self.encoder = ResNetFeatureEncoder(pretrained)
        self.noise_std = noise_std
        self.low_gate = nn.Conv2d(256 * 2, 2, kernel_size=1)
        self.high_gate = nn.Conv2d(2048 * 2, 2, kernel_size=1)
        self.head = DeepLabV3PlusHead(num_classes)
    def forward(self, x):
        clean_target = to_unit_rgb(x)
        if self.training:
            noisy = torch.clamp(clean_target + torch.randn_like(clean_target) * self.noise_std, 0.0, 1.0)
        else:
            noisy = clean_target
        reconstruction = self.dae(from_unit_rgb(noisy))
        raw_low, raw_high = self.encoder(x)
        den_low, den_high = self.encoder(reconstruction)
        low_weights = torch.softmax(self.low_gate(torch.cat([raw_low, den_low], dim=1)), dim=1)
        high_weights = torch.softmax(self.high_gate(torch.cat([raw_high, den_high], dim=1)), dim=1)
        low = raw_low * low_weights[:, 0:1] + den_low * low_weights[:, 1:2]
        high = raw_high * high_weights[:, 0:1] + den_high * high_weights[:, 1:2]
        return self.head(low, high, x.shape[-2:]), reconstruction, clean_target

def create_model(model_name, pretrained=True):
    if model_name == "deeplabv3plus":
        return DeepLabV3Plus(NUM_CLASSES, pretrained)
    if model_name == "dae_deeplab":
        return DAEDeepLab(NUM_CLASSES, pretrained)
    if model_name == "attention_fusion":
        return AttentionFusion(NUM_CLASSES, pretrained)
    raise ValueError(f"Unknown model: {model_name}")

# STEP THREE: LOSS FUNCTIONS
class DiceLoss(nn.Module):
    def __init__(self, num_classes, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
    def forward(self, logits, targets):
        probabilities = torch.softmax(logits, dim=1)
        valid = targets != IGNORE_INDEX
        safe_targets = targets.masked_fill(~valid, 0)
        one_hot = F.one_hot(safe_targets.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid_mask = valid.unsqueeze(1)
        probabilities = probabilities * valid_mask
        one_hot = one_hot * valid_mask
        intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
        denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        # Exclude classes absent from ground-truth batch.
        present = one_hot.sum(dim=(0, 2, 3)) > 0
        return 1.0 - dice[present].mean() if present.any() else 1.0 - dice.mean()

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, class_weights=None):
        super().__init__()
        self.gamma = gamma
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.clone().detach())
        else:
            self.class_weights = None
    def forward(self, logits, targets):
        log_probabilities = F.log_softmax(logits, dim=1)
        valid = targets != IGNORE_INDEX
        safe_targets = targets.masked_fill(~valid, 0)
        log_pt = log_probabilities.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
        pt = torch.exp(log_pt)
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.class_weights is not None:
            loss = loss * self.class_weights[safe_targets]
        return loss[valid].mean() if valid.any() else loss.mean()

class ExperimentLoss(nn.Module):
    def __init__(self, loss_name, class_weights):
        super().__init__()
        self.loss_name = loss_name
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)
        self.dice = DiceLoss(NUM_CLASSES)
        self.focal = FocalLoss(gamma=2.0, class_weights=class_weights)
    def forward(self, logits, targets):
        if self.loss_name == "ce_dice":
            return 0.5 * self.ce(logits, targets) + 0.5 * self.dice(logits, targets)
        if self.loss_name == "focal_dice":
            return 0.5 * self.focal(logits, targets) + 0.5 * self.dice(logits, targets)
        raise ValueError(f"Unknown loss function: {self.loss_name}")

# STEP FOUR: OPTIMIZATION AND TRAINING SETUP
def create_optimizer(model, optimizer_name, learning_rate):
    parameters = filter(lambda p: p.requires_grad, model.parameters())
    if optimizer_name == "adamw":
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)
    if optimizer_name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    raise ValueError(f"Unknown optimizer: {optimizer_name}")

def unpack_model_output(output):
    logits, reconstruction, target = output
    return logits, reconstruction, target

def calculate_total_loss(logits, masks, reconstruction, clean_target, criterion, reconstruction_weight):
    segmentation_loss = criterion(logits, masks)
    if reconstruction is not None:
        reconstruction_loss = F.mse_loss(to_unit_rgb(reconstruction), clean_target)
        return segmentation_loss + reconstruction_weight * reconstruction_loss
    return segmentation_loss

def train_one_epoch(model, loader, optimizer, criterion, device, reconstruction_weight=0.1):
    model.train()
    total_loss = 0.0
    total_pixels = 0
    correct_pixels = 0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device).long()
        optimizer.zero_grad(set_to_none=True)
        logits, reconstruction, target = unpack_model_output(model(images))
        loss = calculate_total_loss(logits, masks, reconstruction, target, criterion, reconstruction_weight)
        loss.backward()
        optimizer.step()
        valid = masks != IGNORE_INDEX
        predictions = logits.argmax(dim=1)
        valid_count = int(valid.sum().item())
        if valid_count:
            correct_pixels += int(((predictions == masks) & valid).sum().item())
            total_pixels += valid_count
            total_loss += loss.item() * valid_count
    return {
        "loss": total_loss / max(total_pixels, 1),
        "pixel_accuracy": correct_pixels / max(total_pixels, 1),}

# METRICS
def update_confusion_matrix(confusion, targets, predictions):
    valid = (targets != IGNORE_INDEX) & (targets >= 0) & (targets < NUM_CLASSES)
    encoded = NUM_CLASSES * targets[valid] + predictions[valid]
    confusion += torch.bincount(encoded, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    return confusion

def metrics_from_confusion(confusion):
    confusion = confusion.float()
    true_positive = torch.diag(confusion)
    actual = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)
    union = actual + predicted - true_positive
    iou = true_positive / union.clamp(min=1)
    precision = true_positive / predicted.clamp(min=1)
    recall = true_positive / actual.clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
    present = actual > 0
    mean_iou = iou[present].mean().item() if present.any() else 0.0
    macro_f1 = f1[present].mean().item() if present.any() else 0.0
    pixel_accuracy = (true_positive.sum() / confusion.sum().clamp(min=1)).item()
    return {
        "mean_iou": mean_iou,
        "macro_f1": macro_f1,
        "pixel_accuracy": pixel_accuracy,
        "per_class_iou": iou.cpu().numpy(),
        "per_class_f1": f1.cpu().numpy(),
        "confusion_matrix": confusion.cpu().numpy(),}

@torch.no_grad()
def evaluate_model(model, loader, criterion, device, reconstruction_weight=0.1):
    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64, device=device)
    total_loss = 0.0
    total_pixels = 0
    all_true, all_pred = [], []
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device).long()
        logits, reconstruction, target = unpack_model_output(model(images))
        loss = calculate_total_loss(logits, masks, reconstruction, target, criterion, reconstruction_weight)
        predictions = logits.argmax(dim=1)
        valid = masks != IGNORE_INDEX
        valid_count = int(valid.sum().item())
        if valid_count:
            total_loss += loss.item() * valid_count
            total_pixels += valid_count
        confusion = update_confusion_matrix(confusion, masks, predictions)
        all_true.extend(masks.cpu().numpy())
        all_pred.extend(predictions.cpu().numpy())
    metrics = metrics_from_confusion(confusion)
    metrics["loss"] = total_loss / max(total_pixels, 1)
    metrics["all_true"] = all_true
    metrics["all_pred"] = all_pred
    return metrics

# STEP FIVE: CHECKPOINTS AND EXPERIMENT RECORDS
def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name))

def save_checkpoint(path, model, optimizer, epoch, best_val_iou, history, experiment_config):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_mean_iou": best_val_iou,
        "history": history,
        "experiment_config": experiment_config,
        "classes": CLASSES,
        "num_classes": NUM_CLASSES,
    }, path)

def save_record_csv(path, record):
    row = {
        k: (", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v) if isinstance(v, dict) else v)
        for k, v in record.items()}
    pd.DataFrame([row]).to_csv(path, index=False)

def save_experiment_config(run_dir, config):
    save_record_csv(run_dir / "experiment_config.csv", config)

def save_training_history(run_dir, history):
    history_df = pd.DataFrame(history)
    history_df.to_csv(run_dir / "training_history.csv", index=False)
    return history_df

# INDIVIDUAL EXPERIMENT GRAPHS
def save_experiment_graphs(history, run_dir, experiment_name):
    history_df = pd.DataFrame(history)
    epochs = history_df["epoch"]

    # Loss
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(epochs, history_df["train_loss"], label="Training Loss")
    ax.plot(epochs, history_df["val_loss"], label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Loss - {experiment_name}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / f"{experiment_name}_loss.png", dpi=300)
    plt.close(fig)

    # Validation Mean IoU
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(epochs, history_df["val_mean_iou"], marker="o", label="Validation Mean IoU")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean IoU")
    ax.set_ylim(0, 1)
    ax.set_title(f"Mean IoU - {experiment_name}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / f"{experiment_name}_mean_iou.png", dpi=300)
    plt.close(fig)

    # Validation Macro F1
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(epochs, history_df["val_macro_f1"], marker="o", label="Validation Macro F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1)
    ax.set_title(f"Macro F1 - {experiment_name}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / f"{experiment_name}_macro_f1.png", dpi=300)
    plt.close(fig)

# FINAL TEST FIGURES
def plot_confusion_matrix(confusion, path, title):
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(confusion, interpolation="nearest")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(np.arange(NUM_CLASSES))
    ax.set_yticks(np.arange(NUM_CLASSES))
    ax.set_xticklabels(CLASSES, rotation=55, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)

def save_per_class_metrics(metrics, output_path):
    pd.DataFrame({
        "class": CLASSES,
        "IoU": metrics["per_class_iou"],
        "F1": metrics["per_class_f1"],
    }).to_csv(output_path, index=False)

# STEP SIX: TRAIN ONE EXPERIMENT
def train_experiment(model_name, loss_name, optimizer_name, training_config, train_df, val_df, class_weights, args, device, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    experiment_name = safe_name(f"{model_name}_{loss_name}_{optimizer_name}_{training_config['name']}")
    print(f"EXPERIMENT: {experiment_name}")
    seed_all(args.seed)
    train_dataset = SegmentationDataset(train_df, image_size=args.image_size, augment=training_config["augment"])
    val_dataset = SegmentationDataset(val_df, image_size=args.image_size, augment=False)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=training_config["batch_size"], shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), generator=generator)
    val_loader = DataLoader(
        val_dataset, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"))
    model = create_model(model_name, pretrained=not args.no_pretrained).to(device)
    criterion = ExperimentLoss(loss_name, class_weights.to(device)).to(device)
    optimizer = create_optimizer(model, optimizer_name, training_config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    experiment_config = {
        "model": model_name,
        "loss_function": loss_name,
        "optimizer": optimizer_name,
        "batch_size": training_config["batch_size"],
        "learning_rate": training_config["lr"],
        "augmentation": training_config["augment"],
        "epochs_requested": args.epochs,
        "early_stopping_patience": args.early_stopping,
        "image_size": args.image_size,
        "num_classes": NUM_CLASSES,
        "classes": CLASSES,
        "seed": args.seed,
        "reconstruction_weight": args.reconstruction_weight,
        "pretrained_resnet": not args.no_pretrained,}
    save_experiment_config(run_dir, experiment_config)
    history = []
    best_val_iou = -1.0
    best_epoch = 0
    patience_counter = 0
    best_checkpoint_path = run_dir / "best_checkpoint.pt"
    last_checkpoint_path = run_dir / "last_checkpoint.pt"
    epoch_checkpoint_dir = run_dir / "epoch_checkpoints"
    if args.save_epoch_checkpoints:
        epoch_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            reconstruction_weight=args.reconstruction_weight)
        val_metrics = evaluate_model(
            model, val_loader, criterion, device,
            reconstruction_weight=args.reconstruction_weight)
        scheduler.step(val_metrics["mean_iou"])
        current_lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_pixel_accuracy": train_metrics["pixel_accuracy"],
            "val_loss": val_metrics["loss"],
            "val_pixel_accuracy": val_metrics["pixel_accuracy"],
            "val_mean_iou": val_metrics["mean_iou"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": current_lr,
            "epoch_seconds": time.time() - epoch_start,}
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train Loss: {row['train_loss']:.4f} | "
            f"Val Loss: {row['val_loss']:.4f} | "
            f"Val mIoU: {row['val_mean_iou']:.4f} | "
            f"Val F1: {row['val_macro_f1']:.4f} | "
            f"LR: {current_lr:.2e}")
        save_training_history(run_dir, history)
        if val_metrics["mean_iou"] > best_val_iou:
            best_val_iou = val_metrics["mean_iou"]
            best_epoch = epoch
            patience_counter = 0
            save_checkpoint(best_checkpoint_path, model, optimizer, epoch, best_val_iou, history, experiment_config)
        else:
            patience_counter += 1
        if args.save_epoch_checkpoints:
            save_checkpoint(
                epoch_checkpoint_dir / f"epoch_{epoch:03d}.pt",
                model, optimizer, epoch, best_val_iou, history, experiment_config,)
        save_checkpoint(last_checkpoint_path, model, optimizer, epoch, best_val_iou, history, experiment_config)
        if patience_counter >= args.early_stopping:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}")
            break

    best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    save_training_history(run_dir, history)
    save_experiment_graphs(history, run_dir, experiment_name)
    elapsed = time.time() - start_time

    best_history_row = next(row for row in history if row["epoch"] == best_epoch)
    validation_summary = {
        "best_epoch": best_epoch,
        "best_val_mean_iou": best_val_iou,
        "val_loss_at_best_epoch": best_history_row["val_loss"],
        "val_macro_f1_at_best_epoch": best_history_row["val_macro_f1"],
        "val_pixel_accuracy_at_best_epoch": best_history_row["val_pixel_accuracy"],
        "training_seconds": elapsed,}
    save_record_csv(run_dir / "validation_metrics.csv", validation_summary)

    return {
        "model": model_name,
        "loss": loss_name,
        "optimizer": optimizer_name,
        "config": training_config["name"],
        "batch_size": training_config["batch_size"],
        "learning_rate": training_config["lr"],
        "augmentation": training_config["augment"],
        "best_epoch": best_epoch,
        "best_val_mean_iou": best_val_iou,
        "val_macro_f1": best_history_row["val_macro_f1"],
        "val_pixel_accuracy": best_history_row["val_pixel_accuracy"],
        "training_seconds": elapsed,
        "run_directory": str(run_dir),
        "best_checkpoint": str(best_checkpoint_path),}

# STEP SEVEN: EXPERIMENT COMPARISON GRAPHS
def _plot_grouped_bar(grouped_df, group_col, output_dir, suffix, title, xlabel, rotate=0):
    for model_name in MODEL_NAMES:
        subset = grouped_df[grouped_df["model"] == model_name]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.bar(subset[group_col], subset["best_val_mean_iou"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean Validation IoU")
        if xlabel:
            ax.set_xlabel(xlabel)
        ax.set_title(f"{title} - {model_name}")
        if rotate:
            plt.xticks(rotation=rotate, ha="right")
        fig.tight_layout()
        fig.savefig(output_dir / f"{model_name}_{suffix}.png", dpi=300)
        plt.close(fig)

def plot_overall_results(results, output_dir):
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "all_experiment_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(18, 8))
    labels = [
        f"{row.model}\n{row.loss}\n{row.optimizer}\n{row.config}"
        for row in results_df.itertuples()]
    values = results_df["best_val_mean_iou"].values
    ax.bar(np.arange(len(values)), values)
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=6)
    ax.set_ylabel("Best Validation Mean IoU")
    ax.set_ylim(0, 1)
    ax.set_title("Validation Mean IoU Across All Experiments")
    fig.tight_layout()
    fig.savefig(output_dir / "all_experiment_mean_iou.png", dpi=300)
    plt.close(fig)

    _plot_grouped_bar(
        results_df.groupby(["model", "loss"])["best_val_mean_iou"].mean().reset_index(),
        "loss", output_dir, "loss_comparison", "Loss Function Comparison", "Loss Function", rotate=30,)
    _plot_grouped_bar(
        results_df.groupby(["model", "optimizer"])["best_val_mean_iou"].mean().reset_index(),
        "optimizer", output_dir, "optimizer_comparison", "Optimizer Comparison", "", rotate=0,)
    _plot_grouped_bar(
        results_df.groupby(["model", "config"])["best_val_mean_iou"].mean().reset_index(),
        "config", output_dir, "training_config_comparison", "Training Configuration Comparison", "", rotate=30,)

# STEP EIGHT: FINAL HELD-OUT TEST EVALUATION
def evaluate_best_experiment(best_result, test_df, class_weights, args, device, output_dir):
    print("FINAL HELD-OUT TEST EVALUATION")
    print("Selected model:", best_result["model"])
    print("Selected loss:", best_result["loss"])
    print("Selected optimizer:", best_result["optimizer"])
    print("Selected configuration:", best_result["config"])

    checkpoint = torch.load(best_result["best_checkpoint"], map_location=device)
    model = create_model(best_result["model"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    criterion = ExperimentLoss(best_result["loss"], class_weights.to(device)).to(device)

    test_dataset = SegmentationDataset(test_df, image_size=args.image_size, augment=False)
    test_loader = DataLoader(
        test_dataset, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),)
    test_metrics = evaluate_model(
        model, test_loader, criterion, device, reconstruction_weight=args.reconstruction_weight)

    test_directory = output_dir / "final_test"
    test_directory.mkdir(exist_ok=True)
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        test_directory / "test_confusion_matrix.png",
        "Final Held-Out Test Confusion Matrix",)
    save_per_class_metrics(test_metrics, test_directory / "test_per_class_metrics.csv")

    summary = {
        "selected_model": best_result["model"],
        "selected_loss": best_result["loss"],
        "selected_optimizer": best_result["optimizer"],
        "selected_config": best_result["config"],
        "test_loss": test_metrics["loss"],
        "test_mean_iou": test_metrics["mean_iou"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_pixel_accuracy": test_metrics["pixel_accuracy"],}
    save_record_csv(test_directory / "final_test_metrics.csv", summary)

    print("\nFinal test results:")
    for key, value in summary.items():
        print(f"{key}: {value}")
    return summary

# STEP NINE: MAIN EXPERIMENT PIPELINE
def main():
    parser = argparse.ArgumentParser(description="ENDO semantic segmentation experiments")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--early-stopping", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reconstruction-weight", type=float, default=0.1)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Run only the first training configuration (36 experiments).")
    parser.add_argument("--save-epoch-checkpoints", action="store_true", help="Save model and optimizer state after every epoch.")
    parser.add_argument("--reverse", action="store_true", help="Run experiment combinations in reverse (bottom-up) order.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(output_dir / "training_log.txt")
    seed_all(args.seed)

    print("ENDO SEMANTIC SEGMENTATION EXPERIMENTS")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Classes:", CLASSES)
    print("Save every epoch:", args.save_epoch_checkpoints)

    pairs = pair_image_mask_files(args.images_dir, args.masks_dir)
    train_df, val_df, test_df = split_pairs(pairs, args.seed)
    print("\nDataset split:")
    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))

    train_df.to_csv(output_dir / "train_split.csv", index=False)
    val_df.to_csv(output_dir / "validation_split.csv", index=False)
    test_df.to_csv(output_dir / "test_split.csv", index=False)
    plot_split_diagnostics(train_df, val_df, test_df, output_dir)

    class_weights, class_frequencies = compute_class_weights(train_df)
    pd.DataFrame({
        "class": CLASSES,
        "training_image_frequency": class_frequencies,
        "class_weight": class_weights.numpy(),
    }).to_csv(output_dir / "class_weights.csv", index=False)

    print("\nClass weights:")
    for name, weight in zip(CLASSES, class_weights):
        print(f"{name}: {weight.item():.4f}")

    configs = TRAINING_CONFIGS[:1] if args.quick else TRAINING_CONFIGS
    combinations = [
        (model_name, loss_name, optimizer_name, training_config)
        for model_name in MODEL_NAMES
        for loss_name in LOSS_NAMES
        for optimizer_name in OPTIMIZER_NAMES
        for training_config in configs
    ]
    if args.reverse:
        combinations.reverse()

    total_experiments = len(combinations)
    print("\nExperiment matrix:")
    print("Architectures:", len(MODEL_NAMES))
    print("Loss functions:", len(LOSS_NAMES))
    print("Optimizers:", len(OPTIMIZER_NAMES))
    print("Training configurations:", len(configs))
    print("Reverse order:", args.reverse)
    print("Total experiments:", total_experiments)

    all_results = []
    for experiment_number, (model_name, loss_name, optimizer_name, training_config) in enumerate(combinations, start=1):
        print(f"\nEXPERIMENT {experiment_number} OF {total_experiments}")
        run_name = safe_name(
            f"{model_name}_{loss_name}_{optimizer_name}_{training_config['name']}"
        )
        run_dir = (
            output_dir / "experiments" / model_name / loss_name
            / optimizer_name / training_config["name"]
        )
        result = train_experiment(
            model_name=model_name,
            loss_name=loss_name,
            optimizer_name=optimizer_name,
            training_config=training_config,
            train_df=train_df,
            val_df=val_df,
            class_weights=class_weights,
            args=args,
            device=device,
            run_dir=run_dir,)
        all_results.append(result)
        pd.DataFrame(all_results).to_csv(
            output_dir / "experiment_results_partial.csv", index=False)
        print("Completed:", run_name)

    results_df = pd.DataFrame(all_results).sort_values(by="best_val_mean_iou", ascending=False)
    results_df.to_csv(output_dir / "all_experiment_results.csv", index=False)

    print("ALL EXPERIMENTS COMPLETED")
    print(
        results_df[[
            "model", "loss", "optimizer", "config",
            "best_epoch", "best_val_mean_iou", "val_macro_f1", "val_pixel_accuracy",
        ]].to_string(index=False))

    plot_overall_results(all_results, output_dir)

    best_result = max(all_results, key=lambda result: result["best_val_mean_iou"])
    save_record_csv(output_dir / "best_experiment.csv", best_result)

    print("\nBest validation experiment:")
    print(best_result)

    final_test = evaluate_best_experiment(best_result, test_df, class_weights, args, device, output_dir)
    print("\nFinal test summary:")
    print(final_test)
    print("\nAll results saved in:")
    print(output_dir.resolve())
    print("\nTraining complete.")

if __name__ == "__main__":
    try:
        main()
    finally:
        if isinstance(sys.stdout, Tee):
            sys.stdout.close()
            sys.stdout = sys.stdout.terminal