"""Training-time augmentation policy (train split only, never val/test)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AugmentationConfig:
    horizontal_flip_p: float = 0.5
    rotation_degrees: float = 10.0
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.1
    random_resized_crop_scale: tuple[float, float] = (0.85, 1.0)
    gaussian_blur_p: float = 0.1


def build_train_transforms(image_size: int = 224,
                           config: AugmentationConfig | None = None):
    """Torchvision transforms for MobileNetV2 training crops."""
    from torchvision import transforms

    config = config or AugmentationConfig()
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size, scale=config.random_resized_crop_scale
            ),
            transforms.RandomHorizontalFlip(p=config.horizontal_flip_p),
            transforms.RandomRotation(degrees=config.rotation_degrees),
            transforms.ColorJitter(
                brightness=config.brightness,
                contrast=config.contrast,
                saturation=config.saturation,
            ),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3)],
                p=config.gaussian_blur_p,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )


def build_eval_transforms(image_size: int = 224):
    """Deterministic transforms for validation and test crops."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
