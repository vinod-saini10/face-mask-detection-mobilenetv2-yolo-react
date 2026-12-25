"""Phase 4: train MobileNetV2 on Phase 3 face crops.

Two stages: train the new head with a frozen backbone, then fine-tune
the last blocks with a smaller learning rate. Class-weighted loss
handles the small incorrect_mask class. Best checkpoint is chosen by
validation macro F1, not accuracy alone.
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

from src.config import PROJECT_ROOT
from src.data.augmentation import build_eval_transforms, build_train_transforms
from src.data.classification_dataset import (
    CLASS_TO_ID,
    FaceCropDataset,
    class_counts,
    class_weights,
    list_crop_samples,
)
from src.evaluation.classification_metrics import classification_metrics
from src.models.mobilenetv2 import (
    build_mobilenetv2,
    freeze_backbone,
    trainable_parameters,
    unfreeze_last_blocks,
)


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate(model, loader, device) -> tuple[float, dict]:
    import torch
    import torch.nn as nn

    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * len(labels)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return total_loss / max(len(y_true), 1), classification_metrics(y_true, y_pred)


def train_mobilenet(
    project_root: Path = PROJECT_ROOT,
    epochs: int = 30,
    freeze_epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 0.0003,
    patience: int = 7,
    seed: int = 42,
    pretrained: bool = True,
) -> dict:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    crops_root = project_root / "data" / "processed" / "classification"
    train_samples = list_crop_samples(crops_root / "train")
    val_samples = list_crop_samples(crops_root / "val")
    print(f"Train crops: {len(train_samples)} {class_counts(train_samples)}")
    print(f"Val crops:   {len(val_samples)} {class_counts(val_samples)}")

    train_loader = DataLoader(
        FaceCropDataset(train_samples, build_train_transforms()),
        batch_size=batch_size, shuffle=True, num_workers=2,
    )
    val_loader = DataLoader(
        FaceCropDataset(val_samples, build_eval_transforms()),
        batch_size=batch_size, shuffle=False, num_workers=2,
    )

    model = build_mobilenetv2(pretrained=pretrained).to(device)
    freeze_backbone(model)
    weights = torch.tensor(class_weights(train_samples),
                           dtype=torch.float32, device=device)
    print(f"Class weights: {[round(w, 3) for w in weights.tolist()]}")
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        trainable_parameters(model), lr=learning_rate * 3, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    weights_dir = project_root / "weights"
    reports_dir = project_root / "reports" / "mobilenetv2"
    weights_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    best_path = weights_dir / "mobilenetv2_best.pth"

    history: list[dict] = []
    best_macro_f1 = -1.0
    epochs_without_improvement = 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        if epoch == freeze_epochs + 1:
            unfreeze_last_blocks(model, blocks=4)
            optimizer = torch.optim.AdamW(
                trainable_parameters(model), lr=learning_rate, weight_decay=1e-4
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=3
            )
            print(f"Epoch {epoch}: fine-tuning last blocks, lr={learning_rate}")

        model.train()
        train_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(labels)
            seen += len(labels)

        val_loss, val_metrics = _evaluate(model, val_loader, device)
        scheduler.step(val_metrics["macro_f1"])
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss / max(seen, 1), 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "incorrect_recall": val_metrics["per_class"]["incorrect_mask"]["recall"],
        }
        history.append(row)
        print(f"Epoch {epoch}/{epochs}  train_loss={row['train_loss']:.4f}  "
              f"val_acc={row['val_accuracy']:.4f}  "
              f"val_macro_f1={row['val_macro_f1']:.4f}  "
              f"incorrect_recall={row['incorrect_recall']:.4f}")

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_to_id": CLASS_TO_ID,
                    "image_size": 224,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                best_path,
            )
            print(f"  saved best checkpoint (macro F1 {best_macro_f1:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience and epoch > freeze_epochs:
                print(f"Early stopping at epoch {epoch}")
                break

    elapsed = round(time.time() - start, 1)
    summary = {
        "device": str(device),
        "epochs_run": len(history),
        "training_seconds": elapsed,
        "best_val_macro_f1": best_macro_f1,
        "best_checkpoint": str(best_path),
        "train_counts": class_counts(train_samples),
        "val_counts": class_counts(val_samples),
    }
    with (reports_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    (reports_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary
