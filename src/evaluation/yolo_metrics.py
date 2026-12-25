"""Extract plain-number metrics from an Ultralytics validation result.

Kept dependency-free (duck-typed) so it can be unit-tested with a fake
result object and reused by the benchmark phase later.
"""

from __future__ import annotations

from src.config import EXPECTED_CLASSES


def _float(value) -> float:
    return round(float(value), 4)


def _float_list(value) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [_float(item) for item in value]


def extract_yolo_metrics(results) -> dict:
    """Return overall + per-class detection metrics as plain numbers.

    Per-class AP arrays from Ultralytics only cover classes present in the
    split, indexed by ``ap_class_index``; classes with no ground truth in
    the split are reported as None instead of a fabricated 0.
    """
    box = results.box
    metrics = {
        "precision": _float(box.mp),
        "recall": _float(box.mr),
        "map50": _float(box.map50),
        "map50_95": _float(box.map),
        "per_class": {
            name: {"ap50": None, "ap50_95": None}
            for name in EXPECTED_CLASSES.values()
        },
    }
    class_index = [int(i) for i in _float_list(box.ap_class_index)]
    ap50 = _float_list(box.ap50)
    ap = _float_list(box.ap)
    for position, class_id in enumerate(class_index):
        name = EXPECTED_CLASSES.get(class_id)
        if name is None or position >= len(ap50):
            continue
        metrics["per_class"][name] = {
            "ap50": ap50[position],
            "ap50_95": ap[position] if position < len(ap) else None,
        }
    return metrics
