# Weights

Trained weights are **not** committed to Git and are never fabricated.

Expected after training:

- `mobilenetv2_best.pth` — Pipeline A classifier (Phase 4)
- `yolo_best.pt` — Pipeline B detector (Phase 5)

Until these files exist locally, the backend reports both models as
`model_not_available` and the UI shows that state honestly.
