# Phase 6 — Fair Benchmark

One command on the Windows laptop (RTX 3050):

```powershell
git pull
powershell -ExecutionPolicy Bypass -File scripts\run_phase6.ps1
```

## Why this phase exists

Phase 4 reported classification accuracy on pre-cropped faces and Phase 5
reported detection mAP on full images. Those numbers are **not** directly
comparable. Phase 6 runs both complete pipelines end-to-end on the same
128 held-out test images (605 faces) and scores them identically.

## Method

- **Pipeline A:** YuNet face detection (OpenCV DNN) → 15%-margin crop
  (same as training) → MobileNetV2 classification. Haar cascade is kept
  as a baseline option (`detector="haar"`).
- **Pipeline B:** YOLO11n detection.
- Same confidence threshold (0.25) for both.
- Predictions matched to ground-truth boxes by IoU >= 0.5, greedy by
  confidence. A matched box with the wrong class counts as a false
  positive for the predicted class and a false negative for the true
  class; unmatched predictions are false positives and unmatched ground
  truth is missed faces.
- Per-class precision/recall/F1, macro F1, mean matched IoU.
- Latency: warm-up pass, then 3 repeats over the test set; median
  per-image latency and FPS (image decode + inference included).

## Recommendation policy

1. Macro F1 decides when the gap is at least 0.02.
2. If macro F1 is close, incorrect-mask recall decides (gap >= 0.05).
3. If still close, FPS decides.

The report also names the best-accuracy and best-speed models separately,
with trade-offs stated. Until this benchmark has run, the honest status
is: **benchmark required — no verified winner yet.**

## Outputs

```text
reports/benchmark/benchmark.json
reports/benchmark/benchmark.md
```

## First run note (Haar baseline)

The first Phase 6 run used Haar for Pipeline A: macro F1 0.018, only 7 of
605 faces matched, 36.9 FPS. YOLO scored macro F1 0.725 at 55.2 FPS.
Haar fails on masked and small faces in this dataset, so that result
measures the Haar detector, not the MobileNetV2 classifier (which scored
macro F1 0.762 on pre-cropped faces). The benchmark therefore re-runs
Pipeline A with YuNet before a final recommendation is recorded.
