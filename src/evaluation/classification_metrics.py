"""Classification metrics without sklearn dependency in the hot path."""

from __future__ import annotations

CLASSES = ("with_mask", "without_mask", "incorrect_mask")


def confusion_matrix(y_true: list[int], y_pred: list[int],
                     num_classes: int = 3) -> list[list[int]]:
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label][pred_label] += 1
    return matrix


def metrics_from_confusion(matrix: list[list[int]]) -> dict:
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    per_class = {}
    f1_values = []
    for index, class_name in enumerate(CLASSES):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(len(matrix))) - tp
        fn = sum(matrix[index]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        f1_values.append(f1)
        per_class[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(matrix[index]),
        }
    return {
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(f1_values) / len(f1_values), 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def classification_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    return metrics_from_confusion(confusion_matrix(y_true, y_pred))
