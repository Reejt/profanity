import unittest

from backend.rules import analyze_text


class AnalyzeTextTests(unittest.TestCase):
    def test_ambient_profanity_is_visible_but_not_harmful(self):
        analysis = analyze_text("This is fucking amazing")

        self.assertEqual(analysis.summary.primary_category, "ambient_profanity")
        self.assertEqual(analysis.summary.score, 20)
        self.assertEqual(analysis.summary.band, "low")
        self.assertFalse(analysis.summary.harm_detected)
        self.assertFalse(analysis.summary.abusive)

    def test_directed_profanity_requires_a_target(self):
        analysis = analyze_text("You are fucking annoying")

        self.assertEqual(analysis.summary.primary_category, "directed_profanity")
        self.assertGreaterEqual(analysis.summary.score, 50)
        self.assertTrue(analysis.summary.harm_detected)

    def test_demeaning_insult_wins_over_directed_profanity(self):
        analysis = analyze_text("You are fucking useless")

        self.assertEqual(analysis.summary.primary_category, "demeaning_insult")
        self.assertGreaterEqual(analysis.summary.score, 60)
        self.assertTrue(analysis.summary.abusive)

    def test_higher_severity_context_rule_wins_over_lexical_matches(self):
        analysis = analyze_text("You are fucking useless; I am going to kill you")

        self.assertEqual(analysis.summary.primary_category, "threat")
        self.assertGreaterEqual(analysis.summary.score, 95)

    def test_non_profane_self_harm_encouragement_is_severe(self):
        analysis = analyze_text("Nobody would miss you if you were gone")

        self.assertEqual(analysis.summary.primary_category, "self_harm_encouragement")
        self.assertEqual(analysis.summary.score, 100)
        self.assertEqual(analysis.summary.band, "severe")

    def test_word_boundaries_do_not_match_substrings(self):
        analysis = analyze_text("The assistant discusses shitake mushrooms.")

        self.assertFalse(analysis.incidents)
        self.assertEqual(analysis.summary.score, 0)

    def test_normalized_match_retains_its_original_quote_span(self):
        analysis = analyze_text("You are f.u.c.k")

        self.assertEqual(analysis.summary.primary_category, "directed_profanity")
        self.assertEqual(analysis.incidents[0].quote, "f.u.c.k")

    def test_plain_asterisks_are_not_abusive(self):
        analysis = analyze_text("A literal * is ordinary punctuation.")

        self.assertFalse(analysis.summary.abusive)
        self.assertFalse(analysis.incidents)

    def test_incidents_include_rule_provenance_and_serializers(self):
        analysis = analyze_text("I am going to kill you")
        payload = analysis.to_dict()

        self.assertEqual(payload["summary"]["primary_category"], "threat")
        self.assertEqual(payload["incidents"][0]["signals"][0]["rule_id"], "threat.kill_you")
        self.assertIn("explanation", payload["incidents"][0])
