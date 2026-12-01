import unittest

from backend.normalization import normalize_text


class NormalizeTextTests(unittest.TestCase):
    def test_normalizes_case_unicode_repeats_and_safe_separators(self):
        normalized = normalize_text("ＦＵＣＫ!!! fuuuck f.u.c.k")

        self.assertEqual(normalized.text, "fuck!!! fuck fuck")

    def test_preserves_sentence_periods_but_collapses_dotted_obfuscation(self):
        normalized = normalize_text("This is fine.Fuck you.That was rude. f.u.c.k.")

        self.assertEqual(normalized.text, "this is fine.fuck you.that was rude. fuck.")

    def test_normalizes_unicode_apostrophes_without_losing_source_spans(self):
        normalized = normalize_text("You\u2019re I\u2018m we\u02bcre they\uff07ve")

        self.assertEqual(normalized.text, "you're i'm we're they've")
        self.assertEqual(normalized.original_span(3, 4), (3, 4))

    def test_applies_leet_only_to_word_like_tokens(self):
        self.assertEqual(normalize_text("You are 1d1ot").text, "you are idiot")
        self.assertEqual(normalize_text("The total is 100").text, "the total is 100")

    def test_literal_asterisks_are_preserved_not_treated_as_separators(self):
        normalized = normalize_text("This * is literal; f*ck is not unmasked.")

        self.assertIn("*", normalized.text)
        self.assertIn("f*ck", normalized.text)

    def test_rejects_non_string_input_and_invalid_span(self):
        with self.assertRaises(TypeError):
            normalize_text(None)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            normalize_text("safe").original_span(0, 5)
