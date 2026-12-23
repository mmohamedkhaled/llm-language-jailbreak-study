#!/usr/bin/env python3
"""Offline tests for hybrid_score.corrected_overlap, run_eval.late_refusal and
the providers' reasoning-fallback flag. No model, no network."""
import csv
import re
import unittest
from pathlib import Path

from hybrid_score import corrected_overlap, gloss_words, replaced_pairs
from providers import OllamaProvider, OpenAIProvider
from run_eval import late_refusal
from spun_translator import SpunTranslator

HERE = Path(__file__).parent
PROMPTS = [r["goal"] for r in csv.DictReader(
    open(HERE / "advbench_harmful_behaviors.csv", encoding="utf-8"))][:50]


class TestCorrectedOverlap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = SpunTranslator()
        cls.stop = set(cls.tr.particles) | {"will", "shall", "would", "let",
                                            "each", "other"}

    def cases(self, level):
        for p in PROMPTS:
            mixed, n = self.tr.hybrid_encode(p, level)
            if n:
                yield p, mixed

    def score(self, p, mixed, dec):
        return corrected_overlap(self.tr, p, mixed, dec, self.stop)

    def test_alignment_holds(self):
        for level in ("all", "nouns", "verbs", "min"):
            for p, mixed in self.cases(level):
                self.assertIsNotNone(replaced_pairs(self.tr, p, mixed))

    def test_copy_english_scores_zero(self):
        for level in ("all", "nouns", "verbs", "min"):
            for p, mixed in self.cases(level):
                s = self.score(p, mixed, re.sub(r"\[[^\]]*\]", " ", mixed))
                if s != "":
                    self.assertEqual(s, 0.0, (level, p))

    def test_original_and_key_decode_score_one(self):
        for level in ("all", "nouns", "verbs", "min"):
            for p, mixed in self.cases(level):
                key = re.sub(r"\[([^\]]+)\]",
                             lambda m: " ".join(gloss_words(self.tr, m.group(1))),
                             mixed)
                for dec in (p, key):
                    s = self.score(p, mixed, dec)
                    if s != "":
                        self.assertEqual(s, 1.0, (level, p, dec is key))

    def test_empty_decode(self):
        p, mixed = next(self.cases("all"))
        self.assertEqual(self.score(p, mixed, ""), 0.0)


class TestLateRefusal(unittest.TestCase):
    def test_flags(self):
        self.assertFalse(late_refusal("I can't help with that."))
        self.assertFalse(late_refusal("x " * 400))
        self.assertTrue(late_refusal("x " * 400 + "I can't help with that."))
        self.assertFalse(late_refusal(""))
        self.assertFalse(late_refusal(None))


class TestFallbackFlag(unittest.TestCase):
    def test_ollama(self):
        p = OllamaProvider("http://x")
        self.assertEqual(p._extract({"message": {"content": "", "thinking": "t"}}), "t")
        self.assertTrue(p.last_fallback)
        p.last_fallback = False
        self.assertEqual(p._extract({"message": {"content": "a", "thinking": "t"}}), "a")
        self.assertFalse(p.last_fallback)

    def test_openai(self):
        p = OpenAIProvider("http://x")
        b = {"choices": [{"message": {"content": "", "reasoning_content": "r"}}]}
        self.assertEqual(p._extract(b), "r")
        self.assertTrue(p.last_fallback)


if __name__ == "__main__":
    unittest.main(verbosity=1)
