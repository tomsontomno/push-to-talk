"""Unit tests for pushtotalk.text_cleanup.collapse_repetitions.

Run from the repo root with either:
    python -m unittest tests.test_text_cleanup
    python -m pytest tests/test_text_cleanup.py
"""

import unittest

from pushtotalk.text_cleanup import collapse_repetitions


class CollapseRepetitionsTest(unittest.TestCase):
    def test_empty_and_whitespace_unchanged(self):
        self.assertEqual(collapse_repetitions(""), "")
        self.assertEqual(collapse_repetitions("   "), "   ")

    def test_normal_text_is_untouched(self):
        text = "Okay, ich hätte das gerne zu Ende und genau das ist der Plan."
        self.assertEqual(collapse_repetitions(text), text)

    def test_natural_short_repetition_preserved(self):
        # Emphatic speech the model legitimately produced — must not be eaten.
        self.assertEqual(collapse_repetitions("no no no"), "no no no")
        self.assertEqual(
            collapse_repetitions("ja ja ja das stimmt"), "ja ja ja das stimmt"
        )

    def test_multiword_phrase_loop_collapsed_to_two(self):
        phrase = "ich weiß nicht ob das bei vielen"  # 7 words
        looped = " ".join([phrase] * 490)
        result = collapse_repetitions(looped)
        self.assertEqual(result, " ".join([phrase] * 2))

    def test_loop_after_real_content_keeps_the_real_content(self):
        real = "Genau das wollte ich sagen."
        phrase = "und so weiter"
        text = real + " " + " ".join([phrase] * 50)
        result = collapse_repetitions(text)
        self.assertEqual(result, real + " " + " ".join([phrase] * 2))

    def test_single_word_loop_collapsed(self):
        # 30× the same word is a loop; >= 6 triggers, kept down to 2.
        result = collapse_repetitions(" ".join(["you"] * 30))
        self.assertEqual(result, "you you")

    def test_single_word_under_threshold_preserved(self):
        # 5 repeats stays under the single-word threshold (6).
        self.assertEqual(
            collapse_repetitions("la la la la la"), "la la la la la"
        )

    def test_two_word_phrase_three_times_collapsed(self):
        # A 2-word block repeated 3× hits the multi-word threshold.
        result = collapse_repetitions("bla bla bla bla bla bla")
        # Period-1 "bla" (6×) actually covers more, and 6 >= single-word
        # threshold, so it collapses on the single-word interpretation to 2.
        self.assertEqual(result, "bla bla")

    def test_real_sentence_then_loop_then_more_text(self):
        text = "Hallo Welt. " + " ".join(["test echo"] * 20) + " Ende hier."
        result = collapse_repetitions(text)
        self.assertEqual(result, "Hallo Welt. test echo test echo Ende hier.")

    def test_whitespace_is_normalised(self):
        self.assertEqual(collapse_repetitions("a   b\tc\n d"), "a b c d")

    def test_no_false_positive_on_alternating_distinct_pairs(self):
        # "a b c d e f" has no consecutive repeat — untouched.
        text = "a b c d e f g"
        self.assertEqual(collapse_repetitions(text), text)

    def test_performance_on_large_loop(self):
        # ~3800-word loop (the real incident size) must process quickly and
        # collapse fully.
        phrase = "ich weiß nicht ob das bei vielen"
        looped = " ".join([phrase] * 540)
        result = collapse_repetitions(looped)
        self.assertEqual(result, " ".join([phrase] * 2))


if __name__ == "__main__":
    unittest.main()
