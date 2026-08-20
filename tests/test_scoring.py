import unittest

from backend.config import action_for_score, band_for_score, score_with_bonus


class ScoringTests(unittest.TestCase):
    def test_band_edges_and_actions_are_stable(self):
        self.assertEqual(band_for_score(0), "none")
        self.assertEqual(band_for_score(19), "none")
        self.assertEqual(band_for_score(20), "low")
        self.assertEqual(band_for_score(39), "low")
        self.assertEqual(band_for_score(40), "moderate")
        self.assertEqual(band_for_score(64), "moderate")
        self.assertEqual(band_for_score(65), "high")
        self.assertEqual(band_for_score(84), "high")
        self.assertEqual(band_for_score(85), "severe")
        self.assertEqual(action_for_score(20), "monitor")
        self.assertEqual(action_for_score(40), "review")
        self.assertEqual(action_for_score(85), "urgent_review")

    def test_independent_text_bonus_is_capped_at_five(self):
        self.assertEqual(score_with_bonus(60, 0), 60)
        self.assertEqual(score_with_bonus(60, 1), 60)
        self.assertEqual(score_with_bonus(60, 2), 65)
        self.assertEqual(score_with_bonus(95, 3), 100)
        self.assertEqual(score_with_bonus(100, 3), 100)

