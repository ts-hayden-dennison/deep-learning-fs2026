"""Segmentation models. Default = DeepLabV3+ / ResNet-50 matching the original MATLAB script.

Original (NNtrainingScripts.m):
- deeplabv3plusLayers([224 224 3], 12, 'resnet50')  -> ImageNet-pretrained ResNet-50
- layers(2:16) frozen  -> conv1, bn_conv1 and the first residual block (res2a)
- new Scorer / upsampling layers with LearnRateFactor 100
Differences: final upsampling is bilinear (smp) instead of a learnable transposed conv.
Experiment options: arch="unet" (U-Net decoder, optional scSE attention); other ResNet-family
encoders (resnet101, resnext50_32x4d) with the same frozen layers.
"""
import segmentation_models_pytorch as smp

from dataset import NUM_CLASSES


def build_model(arch="deeplabv3plus", encoder="resnet50", attention=None, freeze_like_matlab=True):
    if arch == "deeplabv3plus":
        model = smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights="imagenet", classes=NUM_CLASSES)
    elif arch == "unet":
        model = smp.Unet(encoder_name=encoder, encoder_weights="imagenet", classes=NUM_CLASSES,
                         decoder_attention_type=attention)
    else:
        raise ValueError(f"Unknown arch {arch}")

    if freeze_like_matlab and hasattr(model.encoder, "layer1"):   # ResNet-family encoders
        enc = model.encoder
        for module in (enc.conv1, enc.bn1, enc.layer1[0]):
            for p in module.parameters():
                p.requires_grad = False
    return model


def param_groups(model, base_lr=1e-4, head_lr_factor=100):
    """Base LR for the network, base_lr * head_lr_factor for the final classifier (MATLAB: x100)."""
    head = [p for p in model.segmentation_head.parameters() if p.requires_grad]
    head_ids = {id(p) for p in head}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    return [{"params": rest, "lr": base_lr},
            {"params": head, "lr": base_lr * head_lr_factor}]