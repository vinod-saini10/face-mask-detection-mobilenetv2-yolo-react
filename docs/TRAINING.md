# Training

## Phase 4 — MobileNetV2

One command on the Windows laptop (RTX 3050):

```powershell
git pull
powershell -ExecutionPolicy Bypass -File scripts\run_phase4.ps1
```

First run downloads PyTorch with CUDA (large). Then it trains and tests.

How training works:

1. **Stage 1 (5 epochs):** backbone frozen, only the new 3-class head learns.
2. **Stage 2:** last 4 MobileNetV2 blocks fine-tune with a smaller
   learning rate (0.0003, AdamW).
3. **Class-weighted loss:** `incorrect_mask` is rare (123 of 4,072 faces),
   so its mistakes cost more during training.
4. **Augmentation on train crops only:** flip, small rotation, colour
   jitter, random resized crop, mild blur.
5. **Best checkpoint by validation macro F1** (not accuracy alone),
   early stopping with patience 7, max 30 epochs, batch size 32.

Outputs:

```text
weights/mobilenetv2_best.pth
reports/mobilenetv2/training_history.csv
reports/mobilenetv2/training_summary.json
reports/mobilenetv2/test_metrics.json
```

Test metrics include accuracy, macro F1, per-class precision/recall/F1,
and the confusion matrix. Weights stay local and are not committed.


## Phase 5 — YOLO

One command on the Windows laptop (RTX 3050):

```powershell
git pull
powershell -ExecutionPolicy Bypass -File scripts\run_phase5.ps1
```

First run installs Ultralytics and downloads the pretrained nano detector
(`yolo11n.pt`, about 5 MB). Then it trains and tests automatically.

How training works:

1. **Data:** the Phase 3 YOLO split — 597 train / 128 val / 128 test full
   images with normalized boxes, fixed classes
   `0 with_mask, 1 without_mask, 2 incorrect_mask`. Labels are validated
   (class ids and coordinates) before training starts.
2. **Settings:** image size 640, batch size 8, max 100 epochs, early
   stopping patience 15, seed 42, mosaic augmentation with a clean final
   10 epochs, mild copy-paste (0.1) to help the rare incorrect-mask class.
3. **Best checkpoint** (`best.pt` by validation fitness) is copied to
   `weights/yolo_best.pt`.

Outputs:

```text
weights/yolo_best.pt
reports/yolo/training_summary.json
reports/yolo/test_metrics.json
reports/yolo/train/   (curves, confusion matrix, sample predictions)
reports/yolo/test/    (test-split plots)
```

Test metrics are detection metrics — precision, recall, mAP@50,
mAP@50-95, per-class AP. They are **not** directly comparable with
MobileNetV2 classification accuracy; Phase 6 benchmarks both complete
pipelines on the same held-out images. Weights stay local and are not
committed.

### Phase 4 verified result (for reference)

MobileNetV2, early stopping at epoch 25, best val macro F1 0.878.
Held-out test (605 crops): accuracy 0.939, macro F1 0.762,
incorrect-mask precision 0.306 / recall 0.688 — the model over-predicts
the rare incorrect-mask class.


### Phase 5 verified result

YOLO11n fine-tune, early stopping at epoch 63 (best epoch 48),
training time 1,683 seconds on the RTX 3050. Validation (516 faces):
mAP@50 0.890, mAP@50-95 0.628. Held-out test (128 images, 605 faces):
precision 0.814, recall 0.676, mAP@50 0.739, mAP@50-95 0.486;
per-class AP@50 — with_mask 0.953, without_mask 0.780,
incorrect_mask 0.485 (recall 0.438, only 16 test faces). The
incorrect-mask class is the weak point for both pipelines, which points
to more incorrect-mask data as the highest-value improvement.
