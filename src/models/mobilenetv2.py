"""MobileNetV2 classifier for with_mask / without_mask / incorrect_mask."""

from __future__ import annotations


def build_mobilenetv2(num_classes: int = 3, pretrained: bool = True,
                      dropout: float = 0.3):
    import torch.nn as nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone(model) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = False


def unfreeze_last_blocks(model, blocks: int = 4) -> None:
    """Fine-tune only the last feature blocks plus the classifier head."""
    children = list(model.features.children())
    for child in children[-blocks:]:
        for parameter in child.parameters():
            parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]
