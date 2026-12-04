from __future__ import annotations

import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 with the ImageNet classifier replaced by a fresh `num_classes` linear layer."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def build_mobilenet_v3_small(num_classes: int, pretrained: bool = True) -> nn.Module:
    """MobileNetV3-Small with the ImageNet classifier's last layer replaced by `num_classes` outputs.
    Has the same `.features` / `.classifier` layout, so the freeze/unfreeze helpers below work unchanged."""
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features  # 1024
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Stage 1: only the classifier head is trainable."""
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_last_blocks(model: nn.Module, n_blocks: int) -> None:
    """Stage 2: make the last `n_blocks` blocks of `model.features` trainable (the head stays trainable)."""
    if n_blocks > 0:
        for block in list(model.features.children())[-n_blocks:]:
            for p in block.parameters():
                p.requires_grad = True


def set_train_mode(model: nn.Module) -> None:
    """model.train(), except fully frozen blocks stay in eval mode so their BatchNorm statistics
    (learned on ImageNet) are not updated by this small dataset."""
    model.train()
    for block in model.features.children():
        if not any(p.requires_grad for p in block.parameters()):
            block.eval()


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
