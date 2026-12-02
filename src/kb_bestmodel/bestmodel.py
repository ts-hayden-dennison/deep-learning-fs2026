##########################
#     Best Model !!!     #
# Korina Beran  Nov 2026 #
##########################



# py bestmodel.py --checkpoint outputs_clean/experiments/deeplabv3plus/crossentropy/adamw/bs32_lr3e-4_aug/best_checkpoint.pt --output best_deeplabv3plus_model.pt

import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

CLASSES = [
    "BorderPixels", "PolygonRidge", "AeolianCover", "MottledGround",
    "Road", "ErodedRidgesAndTumuli", "Tumulus", "Objects",
    "PatternedGround", "DrainageChannelRidge", "MudCrack", "SaltPan"
]
NUM_CLASSES = len(CLASSES)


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
                nn.ReLU(inplace=True),
            )
        ])
        for dilation in (6, 12, 18):
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, out_channels, kernel_size=3,
                        padding=dilation, dilation=dilation, bias=False
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),
        )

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
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),
        )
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


def main():
    parser = argparse.ArgumentParser(description="Export best DeepLabV3+ model to a .pt file.")
    parser.add_argument(
        "--checkpoint",
        default="outputs/experiments/deeplabv3plus/crossentropy/adamw/bs32_lr3e-4_aug/best_checkpoint.pt",
        help="Path to best_checkpoint.pt for deeplabv3plus_crossentropy_adamw_bs32_lr3e-4_aug.",
    )
    parser.add_argument(
        "--output",
        default="best_deeplabv3plus_bs32_lr3e-4_aug.pt",
        help="Path for the exported .pt file.",
    )
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)

    model = DeepLabV3Plus(num_classes=NUM_CLASSES, pretrained=False).to(device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Quick forward-pass sanity check (matches image_size=224 in training script)
    with torch.no_grad():
        dummy_input = torch.randn(1, 3, 224, 224, device=device)
        logits = model(dummy_input)
        assert logits.shape == (1, NUM_CLASSES, 224, 224), f"Unexpected output shape: {logits.shape}"

    export_bundle = {
        "model_name": "deeplabv3plus",
        "config_name": "bs32_lr3e-4_aug",
        "optimizer": "adamw",
        "loss": "crossentropy",
        "num_classes": NUM_CLASSES,
        "classes": CLASSES,
        "image_size": 224,
        "imagenet_mean": [0.485, 0.456, 0.406],
        "imagenet_std": [0.229, 0.224, 0.225],
        "best_epoch": checkpoint.get("epoch", 32),
        "best_val_mean_iou": checkpoint.get("best_val_mean_iou", 0.5419),
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(export_bundle, out_path)
    print(f"Saved clean model artifact to: {out_path.resolve()}")


if __name__ == "__main__":
    main()