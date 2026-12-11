import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import SegformerForSemanticSegmentation
from dataset import NUM_CLASSES, IGNORE_INDEX


class HabitatSegFormer(nn.Module):

    def __init__(self):
        super().__init__()

        # Load pretrained SegFormer-B2
        self.network = (
            SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/segformer-b2-finetuned-ade-512-512",
                num_labels=NUM_CLASSES,
                ignore_mismatched_sizes=True,
                classifier_dropout_prob=0.30
            )
        )

    def forward(self, images):

        logits = self.network(
            pixel_values=images
        ).logits

        # Restore the spatial dimensions
        return F.interpolate(
            logits,
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=False
        )


class CombinedLoss(nn.Module):

    def __init__(self, weights):
        super().__init__()

        self.cross_entropy = nn.CrossEntropyLoss(
            weight=weights,
            ignore_index=IGNORE_INDEX, label_smoothing=0.05
        )

    def forward(self, logits, masks):

        valid = masks != IGNORE_INDEX

        if not valid.any():
            return logits.sum() * 0

        # Weighted cross-entropy loss
        ce_loss = self.cross_entropy(logits, masks)

        # Dice loss
        probabilities = torch.softmax(
            logits.float(), dim=1
        )

        targets = masks.clone()
        targets[~valid] = 0

        targets = F.one_hot(
            targets,
            num_classes=NUM_CLASSES
        ).permute(0, 3, 1, 2).float()

        probabilities = probabilities * valid.unsqueeze(1)
        targets = targets * valid.unsqueeze(1)

        intersection = (
            probabilities * targets
        ).sum(dim=(0, 2, 3))

        denominator = (
            probabilities.sum(dim=(0, 2, 3))
            + targets.sum(dim=(0, 2, 3))
        )

        dice = (
            2 * intersection + 1e-6
        ) / (denominator + 1e-6)

        # Exclude absent classes and border pixels
        present = targets.sum(dim=(0, 2, 3)) > 0
        present[0] = False

        dice_loss = 1 - dice[present].mean()

        return ce_loss + dice_loss