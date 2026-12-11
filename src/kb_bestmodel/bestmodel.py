##########################
#  Best Novel Model !!!  #
# Korina Beran  Dec 2026 #
##########################

# py bestmodel.py --checkpoint outputs_clean/experiments/dae_deeplab/crossentropy/adamw/bs16_lr1e-4_noaug/best_checkpoint.pt --output best_dae_deeplab_bs16_lr1e-4_noaug.pt

import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

CLASSES = [
    "BorderPixels", "PolygonRidge", "AeolianCover", "MottledGround",
    "Road", "ErodedRidgesAndTumuli", "Tumulus", "Objects",
    "PatternedGround", "DrainageChannelRidge", "MudCrack", "SaltPan"]
NUM_CLASSES = len(CLASSES)
DEFAULT_CHECKPOINT = "outputs_clean/experiments/dae_deeplab/crossentropy/adamw/bs16_lr1e-4_noaug/best_checkpoint.pt"
DEFAULT_OUTPUT = "best_dae_deeplab_bs16_lr1e-4_noaug.pt"

def to_unit_rgb(x):
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return torch.clamp(x * std + mean, 0.0, 1.0)

def from_unit_rgb(x):
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std

class ResNetFeatureEncoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        network = resnet50(weights=None)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4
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
                nn.ReLU(inplace=True),)])
        for dilation in (6, 12, 18):
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, out_channels, kernel_size=3,
                        padding=dilation, dilation=dilation, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),))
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
    def __init__(self, num_classes=NUM_CLASSES, pretrained=False):
        super().__init__()
        self.encoder = ResNetFeatureEncoder(pretrained=pretrained)
        self.head = DeepLabV3PlusHead(num_classes)
    def forward(self, x):
        low, high = self.encoder(x)
        logits = self.head(low, high, x.shape[-2:])
        return logits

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
    def __init__(self, num_classes=NUM_CLASSES, pretrained=False, noise_std=0.08):
        super().__init__()
        self.dae = DenoisingAutoencoder()
        self.segmenter = DeepLabV3Plus(num_classes=num_classes, pretrained=pretrained)
        self.noise_std = noise_std
    def forward(self, x):
        clean_target = to_unit_rgb(x)
        if self.training:
            noisy = torch.clamp(clean_target + torch.randn_like(clean_target) * self.noise_std, 0.0, 1.0)
        else:
            noisy = clean_target
        reconstruction = self.dae(from_unit_rgb(noisy))
        logits = self.segmenter(reconstruction)
        return logits

def main():
    parser = argparse.ArgumentParser(description="Export best novel model (DAE-DeepLab) to a .pt file.")
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="Path to best_checkpoint.pt for dae_deeplab_crossentropy_adamw_bs16_lr1e-4_noaug.",)
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="Path for the exported .pt file.",)
    args = parser.parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model = DAEDeepLab(num_classes=NUM_CLASSES, pretrained=False).to(device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, 224, 224, device=device)
        logits = model(dummy_input)
        assert logits.shape == (1, NUM_CLASSES, 224, 224), f"Unexpected output shape: {logits.shape}"
    ckpt_cfg = checkpoint.get("experiment_config", {})
    export_bundle = {
        "model_name": ckpt_cfg.get("model", "dae_deeplab"),
        "config_name": "bs16_lr1e-4_noaug",
        "batch_size": ckpt_cfg.get("batch_size", 16),
        "learning_rate": ckpt_cfg.get("learning_rate", 1e-4),
        "augmentation": ckpt_cfg.get("augmentation", False),
        "optimizer": ckpt_cfg.get("optimizer", "adamw"),
        "loss": ckpt_cfg.get("loss_function", "crossentropy"),
        "num_classes": NUM_CLASSES,
        "classes": CLASSES,
        "image_size": ckpt_cfg.get("image_size", 224),
        "imagenet_mean": [0.485, 0.456, 0.406],
        "imagenet_std": [0.229, 0.224, 0.225],
        "best_epoch": checkpoint.get("epoch", 47),
        "best_val_mean_iou": checkpoint.get("best_val_mean_iou", 0.269969),
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(export_bundle, out_path)
    print(f"Saved clean novel model artifact to: {out_path.resolve()}")

if __name__ == "__main__":
    main()