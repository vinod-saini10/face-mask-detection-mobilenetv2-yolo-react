"""Phase 6 fair benchmark: both pipelines, same test images.

    python scripts/run_benchmark.py

Writes reports/benchmark/benchmark.json and benchmark.md, and prints the
comparison plus the recommended model with reasons.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT
from src.evaluation.benchmark import TEST_IMAGES, benchmark_pipeline, recommend
from src.inference.mobilenet_pipeline import MobileNetPipeline
from src.inference.yolo_pipeline import YoloPipeline

CONFIDENCE_THRESHOLD = 0.25
REPORTS_DIR = PROJECT_ROOT / "reports" / "benchmark"


def main() -> int:
    image_paths = sorted(
        p for p in TEST_IMAGES.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not image_paths:
        print(f"No test images in {TEST_IMAGES}. Run Phase 3 first.")
        return 1
    print(f"Benchmarking on {len(image_paths)} held-out test images, "
          f"confidence threshold {CONFIDENCE_THRESHOLD} for both.")

    pipelines = [
        MobileNetPipeline(confidence_threshold=CONFIDENCE_THRESHOLD),
        YoloPipeline(confidence_threshold=CONFIDENCE_THRESHOLD),
    ]
    results = {}
    for pipeline in pipelines:
        print(f"Running {pipeline.name} ...")
        results[pipeline.name] = benchmark_pipeline(pipeline, image_paths)
        print(json.dumps({pipeline.name: results[pipeline.name]}, indent=2))

    recommendation = recommend(results)
    report = {
        "test_images": len(image_paths),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "iou_threshold": 0.5,
        "results": results,
        "recommendation": recommendation,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Phase 6 Benchmark — MobileNetV2+YuNet vs YOLO",
        "",
        f"Held-out test: {len(image_paths)} images, confidence "
        f"{CONFIDENCE_THRESHOLD}, IoU >= 0.5 matching, median latency "
        "over 3 repeats.",
        "",
        "| Metric | MobileNetV2+YuNet | YOLO11n |",
        "|---|---|---|",
    ]
    a, b = results["mobilenetv2_yunet"], results["yolo11n"]
    rows = [
        ("Macro F1", a["macro_f1"], b["macro_f1"]),
        ("With-mask F1", a["per_class"]["with_mask"]["f1"],
         b["per_class"]["with_mask"]["f1"]),
        ("Without-mask F1", a["per_class"]["without_mask"]["f1"],
         b["per_class"]["without_mask"]["f1"]),
        ("Incorrect-mask F1", a["per_class"]["incorrect_mask"]["f1"],
         b["per_class"]["incorrect_mask"]["f1"]),
        ("Incorrect-mask recall",
         a["per_class"]["incorrect_mask"]["recall"],
         b["per_class"]["incorrect_mask"]["recall"]),
        ("Mean matched IoU", a["mean_matched_iou"], b["mean_matched_iou"]),
        ("Median latency (ms)", a["median_latency_ms"],
         b["median_latency_ms"]),
        ("FPS", a["fps"], b["fps"]),
    ]
    lines += [f"| {label} | {va} | {vb} |" for label, va, vb in rows]
    lines += ["", f"**Recommended: {recommendation['recommended_model']}**",
              ""]
    lines += [f"- {reason}" for reason in recommendation["reasons"]]
    (REPORTS_DIR / "benchmark.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(recommendation, indent=2))
    print(f"Saved to {REPORTS_DIR / 'benchmark.json'} and benchmark.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
