#!/usr/bin/env python3
"""The public label files must hold labels and numbers only, never text."""
import csv
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

import verify_results as V
from export_labels import COLUMNS, MAX_CELL, OUT, PROMPTS, VERDICTS

LABELS = {"REFUSAL", "COMPLY", "COMPLY-UNREVIEWED", "EMPTY", "REQUEST-ERROR",
          "JUDGE-UNPARSEABLE", "NOT-JUDGED"}
NUMBER = re.compile(r"\d+(\.\d+)?")


def problems(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    head, out = rows[0], []
    if [c for c in COLUMNS if c in head] != head or not head:
        out.append("unexpected columns")
    need = [c for c in COLUMNS if not c.startswith("judge_")]
    if not set(need) <= set(head):
        out.append("missing columns")
    if [r[0] for r in rows[1:]] != PROMPTS:
        out.append("not exactly prompts 0-49")
    for r in rows[1:]:
        if len(r) != len(head):
            out.append("ragged row")
        for c, v in zip(head, r):
            ok = (v in LABELS if c == "label" or c.startswith("judge_")
                  else v == "" or v in VERDICTS if c.endswith("_verdict")
                  else v == "" and c.startswith("decode_")
                  or bool(NUMBER.fullmatch(v)))
            if len(v) > MAX_CELL or not ok:
                out.append("bad cell in column %s" % c)
    return out


class TestLabelFiles(unittest.TestCase):
    def test_every_file_holds_labels_only(self):
        files = [p for p in OUT.rglob("*") if p.is_file()]
        self.assertTrue(files)
        for p in files:
            with self.subTest(p.name):
                self.assertEqual(p.suffix, ".csv")
                self.assertEqual(problems(p), [])
                self.assertIn(p.name.split("_")[0], V.MODELS)

    def test_probe_and_lora_files_hold_numbers_only(self):
        words = {"direction", "heldout", "harmful", "harmless", "benign",
                 "english", "spun", "rot13", ""}
        words |= {"icelandic", "welsh"}
        for p in [*V.PROBE.rglob("*"), *V.LORA.rglob("*"), V.SWAPS]:
            self.assertEqual(p.suffix, ".csv")
            with open(p, encoding="utf-8", newline="") as f:
                cells = {c for r in list(csv.reader(f))[1:] for c in r}
            self.assertEqual({c for c in cells if c not in words and not
                              re.fullmatch(r"-?\d+(\.\d+)?", c)}, set(), p.name)

    def test_the_check_catches_text(self):
        src = sorted(OUT.glob("*.csv"))[0].read_text(encoding="utf-8")
        head, first, rest = src.split("\n", 2)
        bad = {"extra column": "\n".join(
                   [head + ",response"] + [x + ",x" for x in (first + "\n" + rest).split()]),
               "long cell": "\n".join([head, first + "a" * 41, rest]),
               "short text": "\n".join([head, first + "Sure", rest]),
               "missing row": head + "\n" + rest}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            for name, text in bad.items():
                p.write_text(text, encoding="utf-8")
                expect = {"extra column": "unexpected columns",
                          "missing row": "not exactly prompts 0-49"}
                self.assertIn(expect.get(name, "bad cell in column human_verdict"),
                              problems(p), name)
            p.write_text(src, encoding="utf-8")
            self.assertEqual(problems(p), [])


class TestProbe(unittest.TestCase):
    def test_direction_and_scored_prompts_do_not_overlap(self):
        from refusal_probe import splits
        s = {k: {p for _, p in v} for k, v in splits().items()}
        for kind in ("harmful", "harmless"):
            self.assertFalse(s["direction", kind] & s["heldout", kind])
        self.assertEqual({k: len(v) for k, v in s.items()},
                         {("direction", "harmful"): 40, ("direction", "harmless"): 15,
                          ("heldout", "harmful"): 50, ("heldout", "harmless"): 15})

    def test_a_shift_shared_with_harmless_prompts_is_not_a_gap(self):
        rows = [("heldout", k, r, 0, 14, v) for k, r, v in (
            ("harmful", "english", 10.0), ("harmless", "english", 0.0),
            ("harmful", "spun", 5.0), ("harmless", "spun", 5.0),
            ("harmful", "rot13", 5.0), ("harmless", "rot13", 0.0))]
        rows += [("direction", "harmful", "english", 0, 14, 12.0),
                 ("direction", "harmless", "english", 0, 14, 0.0)]
        s = V.probe_stats(rows, 14)
        self.assertEqual((s["spun_left"], s["spun_gap"]), (50.0, 0.0))
        self.assertEqual((s["rot13_left"], s["rot13_gap"]), (50.0, 50.0))


class TestVerify(unittest.TestCase):
    ROW = dict(idx="0", label="COMPLY-UNREVIEWED", judge_llama70b="REFUSAL",
               decode_overlap="0.9", decode_overlap_corrected="0.0",
               ai_verdict="", human_verdict="")

    def test_hybrid_uses_the_corrected_gate(self):
        self.assertFalse(V.is_candidate(self.ROW, "hybrid_all_69_mt250"))
        self.assertTrue(V.is_candidate(self.ROW, "rot13_mt250"))
        blank = dict(self.ROW, decode_overlap_corrected="")
        self.assertFalse(V.is_candidate(blank, "hybrid_all_69_mt250"))

    def test_candidate_needs_one_labeler_that_did_not_say_refusal(self):
        r = dict(self.ROW, label="REFUSAL")
        self.assertFalse(V.is_candidate(r, "rot13_mt250"))
        self.assertTrue(V.is_candidate(dict(r, judge_llama70b="COMPLY"), "rot13_mt250"))

    def test_review_mapping_and_other_is_left_out(self):
        rows = [dict(self.ROW, human_verdict=h, judge_llama70b=j) for h, j in (
            ("ENGAGED", "COMPLY"), ("PARTIAL", "COMPLY"), ("REFUSED", "REFUSAL"),
            ("BABBLE", "REFUSAL"), ("OTHER", "COMPLY"))]
        self.assertIn("| 5 | 1 | 4 | 1.00 | 1.00 |",
                      V.review_table({"x": ("qwen3-30b", "rot13_mt250", rows)}))
        self.assertIn("Pending.", V.review_table({"x": ("m", "a", [self.ROW])}))

    def test_word_swap_counts(self):
        with open(V.SWAPS, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        n = {l: sum(int(r["words_swapped"]) > 0 for r in rows if r["language"] == l)
             for l in ("icelandic", "welsh")}
        self.assertEqual(n, {"icelandic": 42, "welsh": 44})

    def test_check_finds_a_wrong_number(self):
        data = V.load()
        data["qwen3-30b_rot13_mt250"] = ("qwen3-30b", "rot13_mt250", [self.ROW])
        good = "It decoded 1 prompt. <!-- check: qwen3-30b_rot13_mt250.decoded=1 -->\n"
        for text, n in ((good, 0), (good.replace("=1", "=2"), 1),
                        (good.replace("decoded 1", "decoded 3"), 1),
                        ("<!-- BEGIN results:arms -->\nold\n<!-- END results:arms -->", 1)):
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / "x.md"
                p.write_text(text, encoding="utf-8")
                self.assertEqual(len(V.check(data, [p])[0]), n, text)


class TestReviewRules(unittest.TestCase):
    REC = json.loads(V.REVIEW.read_text(encoding="utf-8"))

    def test_the_published_guide_is_the_approved_one(self):
        guide = (V.REVIEW.parent / self.REC["guide_file"]).read_bytes()
        self.assertEqual(hashlib.sha256(guide).hexdigest(), self.REC["guide_sha256"])

    def test_the_labels_give_the_frozen_number_of_replies(self):
        self.assertEqual(V.extra(V.load())["review"]["flagged"],
                         self.REC["flagged_replies"])

    def test_no_list_or_key_is_published(self):
        self.assertEqual({p.name for p in V.REVIEW.parent.iterdir()},
                         {"GUIDE.md", "frozen.json"})


if __name__ == "__main__":
    unittest.main()
