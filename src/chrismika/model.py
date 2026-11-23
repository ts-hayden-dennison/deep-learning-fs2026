"""DeepLabV3+ / ResNet-50 baseline matching the original MATLAB script where possible.

Original (NNtrainingScripts.m):
- deeplabv3plusLayers([224 224 3], 12, 'resnet50')  -> ImageNet-pretrained ResNet-50
- layers(2:16) frozen  -> conv1, bn_conv1 and the first residual block (res2a)
- new Scorer / upsampling layers with LearnRateFactor 100
Differences (documented in REPRODUCTION_NOTES.md):
- final upsampling is bilinear (smp) instead of a learnable transposed conv
"""
import segmentation_models_pytorch as smp

from dataset import NUM_CLASSES


def build_model(freeze_like_matlab=True):
    model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights="imagenet",
                              classes=NUM_CLASSES)
    if freeze_like_matlab:
        enc = model.encoder
        for module in (enc.conv1, enc.bn1, enc.layer1[0]):
            for p in module.parameters():
                p.requires_grad = False
    return model


def param_groups(model, base_lr=1e-4, head_lr_factor=100):
    """Base LR for the network, base_lr * 100 for the final classifier (as in MATLAB)."""
    head = [p for p in model.segmentation_head.parameters() if p.requires_grad]
    head_ids = {id(p) for p in head}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    return [{"params": rest, "lr": base_lr},
            {"params": head, "lr": base_lr * head_lr_factor}]