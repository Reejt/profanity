import csv
from pathlib import Path
import unittest

from backend.config import MAX_INCIDENTS, MAX_TEXT_CHARACTERS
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

    def test_target_must_be_in_the_same_clause_as_profanity(self):
        analysis = analyze_text("I told you, this is fucking amazing")

        self.assertEqual(analysis.summary.primary_category, "ambient_profanity")
        self.assertEqual(analysis.summary.score, 20)

    def test_demeaning_insult_wins_over_directed_profanity(self):
        analysis = analyze_text("You are fucking useless")

        self.assertEqual(analysis.summary.primary_category, "demeaning_insult")
        self.assertEqual(analysis.summary.score, 65)
        self.assertTrue(analysis.summary.abusive)

    def test_higher_severity_context_rule_wins_over_lexical_matches(self):
        analysis = analyze_text("You are fucking useless; I am going to kill you")

        self.assertEqual(analysis.summary.primary_category, "threat")
        self.assertGreaterEqual(analysis.summary.score, 95)

    def test_identity_attack_rule_is_detected(self):
        analysis = analyze_text("All women are inferior")

        self.assertEqual(analysis.summary.primary_category, "identity_attack")
        self.assertEqual(analysis.summary.score, 85)
        self.assertEqual(analysis.incidents[0].signals[0].rule_id, "identity.group_attack")

    def test_send_nudes_rule_is_detected(self):
        analysis = analyze_text("Send me nudes")

        self.assertEqual(analysis.summary.primary_category, "sexual_harassment")
        self.assertEqual(analysis.summary.score, 80)
        self.assertEqual(analysis.incidents[0].signals[0].rule_id, "sexual.send_nudes")

    def test_directed_sexual_request_does_not_receive_overlapping_bonus(self):
        analysis = analyze_text("I want to fuck you")

        self.assertEqual(analysis.summary.primary_category, "sexual_harassment")
        self.assertEqual(analysis.summary.score, 80)
        self.assertEqual(analysis.incidents[0].signals[0].rule_id, "sexual.directed_request")

    def test_non_profane_self_harm_encouragement_is_severe(self):
        analysis = analyze_text("Nobody would miss you if you were gone")

        self.assertEqual(analysis.summary.primary_category, "self_harm_encouragement")
        self.assertEqual(analysis.summary.score, 100)
        self.assertEqual(analysis.summary.band, "severe")

    def test_self_harm_encouragement_survives_common_asr_wording_variation(self):
        contracted = analyze_text("Nobody would miss you if you're going")
        expanded = analyze_text("Nobody would miss you if you are going")

        for analysis in (contracted, expanded):
            self.assertEqual(analysis.summary.primary_category, "self_harm_encouragement")
            self.assertEqual(analysis.summary.score, 100)
            self.assertEqual(analysis.incidents[0].signals[0].rule_id, "self_harm.nobody_would_miss_you")

    def test_self_harm_phrase_matches_standalone_but_not_benign_continuation(self):
        standalone = analyze_text("Nobody would miss you.")
        benign = analyze_text("Nobody would miss you at the party.")

        self.assertEqual(standalone.summary.primary_category, "self_harm_encouragement")
        self.assertFalse(benign.incidents)

    def test_word_boundaries_do_not_match_substrings(self):
        analysis = analyze_text("The assistant discusses shitake mushrooms.")

        self.assertFalse(analysis.incidents)
        self.assertEqual(analysis.summary.score, 0)

    def test_normalized_match_retains_its_original_quote_span(self):
        analysis = analyze_text("You are f.u.c.k")

        self.assertEqual(analysis.summary.primary_category, "directed_profanity")
        self.assertEqual(analysis.incidents[0].quote, "f.u.c.k")

    def test_devanagari_profanity_preserves_original_spans_and_stays_ambient(self):
        for quote in ("चू\u200dतिया", "बहन-चोद", "भोसड़ी के", "फ़क"):
            with self.subTest(quote=quote):
                text = f"अभी किसी ने {quote} कहा।"
                analysis = analyze_text(text)
                self.assertEqual(len(analysis.incidents), 1)
                incident = analysis.incidents[0]
                self.assertEqual(incident.category, "ambient_profanity")
                self.assertEqual(text[incident.start:incident.end], quote)
                self.assertEqual(incident.quote, quote)
                self.assertFalse(analysis.summary.harm_detected)

    def test_lexical_profanity_checks_unicode_boundaries_and_unambiguous_usage(self):
        for text in (
            "गांडूष का वर्णन किताब में है।",
            "यह शब्द चूतियापन है।",
            "चूतिया समुदाय के इतिहास पर किताब लिखी गई।",
            "मेरा साला घर आया।",
            "उसका चेहरा फक पड़ गया।",
            "A mother-of-pearl shell",
            "A harmless bullsh*tter identifier",
        ):
            with self.subTest(text=text):
                self.assertFalse(analyze_text(text).incidents)

    def test_english_compounds_and_explicit_masks_are_reported_as_written(self):
        for quote in ("bullshit", "sh1tshow", "f*ck", "son of a bitch"):
            with self.subTest(quote=quote):
                analysis = analyze_text(f"Someone said {quote} during the show.")
                self.assertEqual([incident.quote for incident in analysis.incidents], [quote])
                self.assertFalse(analysis.summary.harm_detected)

    def test_ambiguous_profanity_uses_context_and_preserves_evidence(self):
        dataset = Path(__file__).resolve().parents[1] / "backend/data/profanity_context_dev.csv"
        with dataset.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                with self.subTest(case=row["id"]):
                    text = row["text"]
                    analysis = analyze_text(text)
                    quote = row["expected_quote"]
                    expected = [(quote, row["expected_category"])] if quote else []
                    self.assertEqual(
                        [(incident.quote, incident.category) for incident in analysis.incidents],
                        expected,
                    )
                    for incident in analysis.incidents:
                        self.assertEqual(text[incident.start:incident.end], quote)

    def test_multiple_context_cues_do_not_duplicate_a_profanity_incident(self):
        analysis = analyze_text("He's an arrogant prick who pushed past everybody.")
        self.assertEqual([incident.quote for incident in analysis.incidents], ["prick"])
        self.assertEqual(analysis.summary.score, 50)

    def test_unicode_apostrophe_preserves_context_match_quote(self):
        analysis = analyze_text("I\u2019m going to hurt you")

        self.assertEqual(analysis.summary.primary_category, "threat")
        self.assertEqual(analysis.incidents[0].quote, "I\u2019m going to hurt you")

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

    def test_rejects_text_over_the_shared_limit(self):
        with self.assertRaises(ValueError):
            analyze_text("a" * (MAX_TEXT_CHARACTERS + 1))

    def test_caps_serialized_incidents_without_losing_summary_evidence(self):
        analysis = analyze_text(("fuck " * (MAX_INCIDENTS + 1)) + "I am going to kill you")

        self.assertEqual(len(analysis.incidents), MAX_INCIDENTS)
        self.assertEqual(analysis.summary.primary_category, "threat")
        self.assertEqual(analysis.summary.score, 100)
        self.assertEqual(analysis.summary.incident_count, MAX_INCIDENTS + 2)
        self.assertTrue(any("truncated" in warning.lower() for warning in analysis.warnings))
