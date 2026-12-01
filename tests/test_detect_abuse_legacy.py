import unittest

import detect_abuse


def fixed_detector(*scores):
    """Build a fake detector that returns the same label scores for every text."""
    def detector(batch):
        return [[dict(item) for item in scores] for _ in batch]
    return detector


class LegacyDetectorTests(unittest.TestCase):
    def test_score_equal_to_threshold_is_abusive(self):
        detector = fixed_detector({"label": "toxic", "score": 0.8})

        results = detect_abuse.analyze_texts(detector, ["x"], threshold=0.8, batch_size=1)

        self.assertTrue(results[0]["abusive"])

    def test_non_abusive_labels_are_never_matched(self):
        detector = fixed_detector({"label": "Neutral", "score": 0.99})

        results = detect_abuse.analyze_texts(detector, ["hello"], threshold=0.5)

        self.assertFalse(results[0]["abusive"])
        self.assertEqual(results[0]["matched_labels"], [])
        self.assertEqual(results[0]["top_label"], "Neutral")

    def test_normalize_prediction_accepts_supported_shapes(self):
        first = {"label": "toxic", "score": 0.9}
        second = {"label": "clean", "score": 0.1}
        third = {"label": "insult", "score": 0.4}

        self.assertEqual(detect_abuse._normalize_prediction(first), [first])
        self.assertEqual(detect_abuse._normalize_prediction([first, second]), [first, second])
        self.assertEqual(
            detect_abuse._normalize_prediction([[first, second], [third]]),
            [first, second, third],
        )
        self.assertEqual(detect_abuse._normalize_prediction([]), [])

    def test_normalize_prediction_rejects_unexpected_shapes(self):
        for bad in ("toxic", {"foo": 1}, [1, 2], 42):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    detect_abuse._normalize_prediction(bad)

    def test_empty_prediction_raises_value_error(self):
        def detector(batch):
            return [[] for _ in batch]

        with self.assertRaises(ValueError):
            detect_abuse.analyze_texts(detector, ["x"])

    def test_non_positive_batch_size_raises_value_error(self):
        detector = fixed_detector({"label": "toxic", "score": 0.9})

        for size in (0, -1):
            with self.subTest(batch_size=size):
                with self.assertRaises(ValueError):
                    detect_abuse.analyze_texts(detector, ["x"], batch_size=size)

    def test_non_callable_detector_raises_type_error(self):
        with self.assertRaises(TypeError):
            detect_abuse.analyze_texts(123, ["x"])

    def test_batching_preserves_order_and_call_count(self):
        calls = []

        def detector(batch):
            calls.append(list(batch))
            return [[{"label": "clean", "score": 0.1}] for _ in batch]

        texts = ["a", "b", "c", "d", "e"]
        results = detect_abuse.analyze_texts(detector, texts, batch_size=2)

        self.assertEqual([result["text"] for result in results], texts)
        self.assertEqual(calls, [["a", "b"], ["c", "d"], ["e"]])


if __name__ == "__main__":
    unittest.main()