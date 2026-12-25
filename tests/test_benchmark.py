import unittest

from src.evaluation.benchmark import match_image, recommend, summarize
from src.inference.detection import Detection, iou


def det(x1, y1, x2, y2, class_id, conf=0.9):
    return Detection(x1, y1, x2, y2, class_id, conf)


class MatchingTest(unittest.TestCase):
    def test_iou_identical_boxes(self):
        box = det(0, 0, 100, 100, 0)
        self.assertEqual(iou(box, box), 1.0)

    def test_correct_wrong_and_missed(self):
        truth = [det(0, 0, 100, 100, 0, 1.0),
                 det(200, 0, 300, 100, 2, 1.0),
                 det(400, 0, 500, 100, 1, 1.0)]
        preds = [det(0, 0, 100, 100, 0),          # correct with_mask
                 det(200, 0, 300, 100, 1),        # wrong class for gt 2
                 det(600, 0, 700, 100, 0)]        # false positive
        result = match_image(preds, truth)
        counts = result["counts"]
        self.assertEqual(counts["with_mask"]["tp"], 1)
        self.assertEqual(counts["with_mask"]["fp"], 1)
        self.assertEqual(counts["incorrect_mask"]["fn"], 1)
        self.assertEqual(counts["without_mask"]["fp"], 1)
        self.assertEqual(counts["without_mask"]["fn"], 1)  # missed gt 3

    def test_summary_macro_f1(self):
        counts = {name: {"tp": 8, "fp": 2, "fn": 2, "support": 10}
                  for name in ("with_mask", "without_mask",
                               "incorrect_mask")}
        summary = summarize(counts, [0.9, 0.8])
        self.assertEqual(summary["macro_f1"], 0.8)
        self.assertEqual(summary["mean_matched_iou"], 0.85)


def fake_result(macro_f1, incorrect_recall, fps):
    return {
        "macro_f1": macro_f1,
        "fps": fps,
        "per_class": {"incorrect_mask": {"recall": incorrect_recall}},
    }


class RecommendTest(unittest.TestCase):
    def test_clear_accuracy_gap_wins(self):
        rec = recommend({"a": fake_result(0.80, 0.5, 10),
                         "b": fake_result(0.70, 0.9, 60)})
        self.assertEqual(rec["recommended_model"], "a")
        self.assertEqual(rec["best_speed_model"], "b")

    def test_close_gap_uses_incorrect_recall(self):
        rec = recommend({"a": fake_result(0.80, 0.4, 60),
                         "b": fake_result(0.79, 0.7, 10)})
        self.assertEqual(rec["recommended_model"], "b")

    def test_very_close_uses_speed(self):
        rec = recommend({"a": fake_result(0.80, 0.50, 60),
                         "b": fake_result(0.795, 0.52, 10)})
        self.assertEqual(rec["recommended_model"], "a")


if __name__ == "__main__":
    unittest.main()
