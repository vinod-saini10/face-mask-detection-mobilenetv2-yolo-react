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
