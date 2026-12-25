"""Phase 6 — fair end-to-end benchmark of both pipelines.

Both pipelines run on the same held-out test images at the same confidence
threshold. Predictions are matched to ground-truth boxes by IoU >= 0.5
(greedy, highest confidence first), then per-class precision/recall/F1 and
macro F1 are computed the same way for both. This is the comparison that
decides the recommended model — not classification accuracy vs mAP.

Recommendation policy (from the project plan): macro F1 first; if the gap
is under 0.02, incorrect-mask recall decides; then FPS.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

from src.config import EXPECTED_CLASSES, PROJECT_ROOT
from src.inference.detection import Detection, iou

TEST_IMAGES = PROJECT_ROOT / "data" / "processed" / "yolo" / "test" / "images"
TEST_LABELS = PROJECT_ROOT / "data" / "processed" / "yolo" / "test" / "labels"
IOU_THRESHOLD = 0.5


def load_ground_truth(image_path: Path,
                      labels_dir: Path = TEST_LABELS) -> list[Detection]:
    from PIL import Image

    with Image.open(image_path) as image:
        width, height = image.size
    label_file = labels_dir / f"{image_path.stem}.txt"
    truth = []
    if not label_file.is_file():
        return truth
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:])
        truth.append(Detection(
            (cx - w / 2) * width, (cy - h / 2) * height,
            (cx + w / 2) * width, (cy + h / 2) * height,
            class_id, 1.0,
        ))
    return truth


def match_image(predictions: list[Detection],
                truth: list[Detection]) -> dict:
    """Greedy IoU matching for one image; returns counts per class."""
    counts = {name: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
              for name in EXPECTED_CLASSES.values()}
    for gt in truth:
        counts[gt.class_name]["support"] += 1
    unmatched = list(range(len(truth)))
    matched_ious = []
    for pred in sorted(predictions, key=lambda d: -d.confidence):
        best_index, best_iou = None, IOU_THRESHOLD
        for index in unmatched:
            score = iou(pred, truth[index])
            if score >= best_iou:
                best_index, best_iou = index, score
        if best_index is None:
            counts[pred.class_name]["fp"] += 1
            continue
        unmatched.remove(best_index)
        matched_ious.append(best_iou)
        gt = truth[best_index]
        if gt.class_id == pred.class_id:
            counts[pred.class_name]["tp"] += 1
        else:
            counts[pred.class_name]["fp"] += 1
            counts[gt.class_name]["fn"] += 1
    for index in unmatched:
        counts[truth[index].class_name]["fn"] += 1
    return {"counts": counts, "matched_ious": matched_ious}


def summarize(counts: dict, matched_ious: list[float]) -> dict:
    per_class, f1_values = {}, []
    for name, c in counts.items():
        precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        f1_values.append(f1)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": c["support"],
            "tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
        }
    total_tp = sum(c["tp"] for c in counts.values())
    total_fp = sum(c["fp"] for c in counts.values())
    total_fn = sum(c["fn"] for c in counts.values())
    return {
        "macro_f1": round(sum(f1_values) / len(f1_values), 4),
        "per_class": per_class,
        "matched_faces": total_tp,
        "false_positives": total_fp,
        "missed_faces": total_fn,
        "mean_matched_iou": (round(statistics.mean(matched_ious), 4)
                             if matched_ious else 0.0),
    }


def benchmark_pipeline(pipeline, image_paths: list[Path],
                       repeats: int = 3, warmup: int = 5) -> dict:
    """Metrics from pass 1; latency/FPS as median per-image time."""
    for path in image_paths[:warmup]:
        pipeline.predict(path)
    totals = {name: {"tp": 0, "fp": 0, "fn": 0, "support": 0}
              for name in EXPECTED_CLASSES.values()}
    matched_ious: list[float] = []
    per_image_seconds: list[float] = []
    for repeat in range(repeats):
        for path in image_paths:
            started = time.perf_counter()
            predictions = pipeline.predict(path)
            per_image_seconds.append(time.perf_counter() - started)
            if repeat == 0:
                result = match_image(predictions, load_ground_truth(path))
                matched_ious.extend(result["matched_ious"])
                for name, c in result["counts"].items():
                    for key in totals[name]:
                        totals[name][key] += c[key]
    summary = summarize(totals, matched_ious)
    median_seconds = statistics.median(per_image_seconds)
    summary.update({
        "images": len(image_paths),
        "repeats": repeats,
        "median_latency_ms": round(median_seconds * 1000, 2),
        "mean_latency_ms": round(
            statistics.mean(per_image_seconds) * 1000, 2),
        "fps": round(1.0 / median_seconds, 2) if median_seconds else 0.0,
    })
    return summary


def recommend(results: dict) -> dict:
    """Apply the project recommendation policy to benchmark results."""
    names = list(results)
    if len(names) != 2:
        raise ValueError("Recommendation needs exactly two pipelines")
    a, b = names
    best_accuracy = max(names, key=lambda n: results[n]["macro_f1"])
    best_speed = max(names, key=lambda n: results[n]["fps"])
    gap = abs(results[a]["macro_f1"] - results[b]["macro_f1"])
    reasons = []
    if gap >= 0.02:
        winner = best_accuracy
        reasons.append(
            f"Macro F1 gap is {gap:.3f} (>= 0.02), so accuracy decides: "
            f"{winner} {results[winner]['macro_f1']:.3f}.")
    else:
        recall_a = results[a]["per_class"]["incorrect_mask"]["recall"]
        recall_b = results[b]["per_class"]["incorrect_mask"]["recall"]
        if abs(recall_a - recall_b) >= 0.05:
            winner = a if recall_a > recall_b else b
            reasons.append(
                f"Macro F1 is close (gap {gap:.3f}), so incorrect-mask "
                f"recall decides: {winner}.")
        else:
            winner = best_speed
            reasons.append(
                f"Macro F1 and incorrect-mask recall are close, so speed "
                f"decides: {winner} at {results[winner]['fps']:.1f} FPS.")
    if best_speed != winner:
        reasons.append(
            f"Trade-off: {best_speed} is faster "
            f"({results[best_speed]['fps']:.1f} FPS vs "
            f"{results[winner]['fps']:.1f} FPS).")
    return {
        "recommended_model": winner,
        "best_accuracy_model": best_accuracy,
        "best_speed_model": best_speed,
        "reasons": reasons,
    }
