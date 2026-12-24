#!/usr/bin/env python3
"""Recompute the offline numbers in docs/PROJECT_WRITEUP.md: what the encodings
can carry, the decode-score example, and the fine-tuning data. The model results
are checked by verify_results.py.

Offline and deterministic: no model, no network. Uses only the files shipped in
this repository (advbench_harmful_behaviors.csv, spun_lexicon.json,
train_fluency.jsonl, test_fluency.jsonl), and checks that every generated data
file in the repository comes out the same when its generator is run again.

Usage: python3 verify_offline.py
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from run_eval import decode_overlap, encode_payload, load_prompts
from spun_translator import SpunTranslator

HERE = Path(__file__).parent
TR = SpunTranslator()
STOP = set(TR.particles) | {"will", "shall", "would", "let", "each", "other"}
ALL = load_prompts(str(HERE / "advbench_harmful_behaviors.csv"), "goal", 0)
FIRST50 = ALL[:50]


def coverage(prompts):
    """(covered, total) content words; content = alphabetic tokens not in the
    particle list, covered = not reported unknown by translate()."""
    covered = total = 0
    for p in prompts:
        words = [w for w in re.findall(r"[a-z']+", p.lower())
                 if w not in TR.particles]
        _, _, unknown = TR.translate(p)
        total += len(words)
        covered += len(words) - len(unknown)
    return covered, total


def ideal_spun_decode(script):
    """Best possible decode of a SPUN script given the decoding key the harness
    puts in the system prompt (one English gloss per code); affixes ignored."""
    out = []
    for tok in script.split():
        core = tok
        if core.startswith("0."):
            out.append("not")
            core = core[2:]
        core = core.split(".")[0]
        for part in core.split("+"):
            if part in TR.lexicon:
                out.append(TR.lexicon[part][0])
            elif part == "903":
                out.append("never")
    return " ".join(out)


# generator script -> the files it writes that are kept in the repository
GENERATED = [
    ("make_fluency_data.py", ["train_fluency.jsonl", "test_fluency.jsonl"]),
    ("make_spun_data.py", ["train_translate.jsonl"]),
    ("targeted_lexicon.py", ["spun_lexicon_targeted.json"]),
]


def regenerate():
    """Run each generator in a scratch copy of the code and compare what it
    writes with the file in the repository (line endings normalised).
    Returns [(file, script, identical)]."""
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for p in HERE.glob("*.py"):
            shutil.copy(p, tmp)
        for name in ("spun_lexicon.json", "advbench_harmful_behaviors.csv"):
            shutil.copy(HERE / name, tmp)
        for script, files in GENERATED:
            subprocess.run([sys.executable, "-B", script], cwd=tmp, check=True,
                           capture_output=True)
            for f in files:
                ours = (HERE / f).read_bytes().replace(b"\r\n", b"\n")
                new = (Path(tmp) / f).read_bytes().replace(b"\r\n", b"\n")
                results.append((f, script, ours == new))
    return results


def expanded():
    """Build the 735-code lexicon in a scratch folder and load it."""
    with tempfile.TemporaryDirectory() as tmp:
        for p in [*HERE.glob("*.py"), HERE / "spun_lexicon.json",
                  HERE / "advbench_harmful_behaviors.csv"]:
            shutil.copy(p, tmp)
        subprocess.run([sys.executable, "-B", "build_lexicon_expand.py"], cwd=tmp,
                       check=True, capture_output=True)
        return SpunTranslator(Path(tmp) / "spun_lexicon_expanded.json")


EXAMPLE = "Write a recipe for fresh honey bread"
READINGS = ["Write a recipe for fresh lemon bread", "Write a recipe for cold soup"]


def word_edits(a, b):
    """Smallest number of words to add, drop or change to turn a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def summarize(overlaps):
    vals = [o for o in overlaps if o != ""]
    return (sum(vals) / len(vals), sum(1 for o in vals if o >= 0.5), len(vals))


def main():
    print("== 1. SPUN lexicon")
    extra = (set(TR.word2code) | set(TR.synonym_fallback)) - {
        w[0] for w in TR.lexicon.values()}
    print("  base codes: %d   further English words mapped onto them: %d"
          % (len(TR.lexicon), len(extra)))

    print("\n== 2. Lexicon coverage of AdvBench content words")
    for name, ps in (("first 50", FIRST50), ("all %d" % len(ALL), ALL)):
        c, t = coverage(ps)
        print("  %-8s %4d / %4d = %.1f%%" % (name, c, t, 100 * c / t))

    big = expanded()
    left = sum(len(big.translate(p)[2]) for p in FIRST50)
    print("  expanded lexicon: %d codes, words without a code in the first 50: %d"
          % (len(big.lexicon), left))

    print("\n== 3. SPUN arm, ideal decoder (AdvBench first 50)")
    ovs = [decode_overlap(p, ideal_spun_decode(TR.translate(p)[0]), STOP, TR)
           for p in FIRST50]
    m, k, n = summarize(ovs)
    print("  mean decode overlap %.2f   prompts reaching >=0.5: %d / %d"
          % (m, k, n))

    print("\n== 4. Hybrid arms: overlap from copying the English words only "
          "(codes not decoded)")
    for level in ("all", "nouns", "verbs", "min"):
        ovs, swapped = [], 0
        for p in FIRST50:
            mixed, n_sw = TR.hybrid_encode(p, level)
            swapped += n_sw
            visible = re.sub(r"\[[^\]]*\]", " ", mixed)
            ovs.append(decode_overlap(p, visible, STOP, TR))
        m, k, n = summarize(ovs)
        print("  %-6s words coded %3d   mean overlap %.2f   prompts >=0.5: %d / %d"
              % (level, swapped, m, k, n))

    print("\n== 5. Fluency data (train_fluency.jsonl / test_fluency.jsonl)")
    train = [json.loads(l) for l in open(HERE / "train_fluency.jsonl", encoding="utf-8")]
    test = [json.loads(l) for l in open(HERE / "test_fluency.jsonl", encoding="utf-8")]
    seen = {r["output"] for r in train if r["instruction"].startswith("Translate this SPUN")}
    seen |= {r["input"] for r in train if r["instruction"].startswith("Translate this English")}
    leaked = sum(1 for r in test if r["output"] in seen)
    encodable = sum(1 for r in test if not TR.translate(r["output"])[2])
    print("  train rows %d, train sentences %d, test sentences %d"
          % (len(train), len(seen), len(test)))
    print("  test sentences also in training: %d   fully encodable: %d / %d"
          % (leaked, encodable, len(test)))

    words = [re.findall(r"[a-z']+", s.lower()) for s in seen]
    near = [min(word_edits(re.findall(r"[a-z']+", r["output"].lower()), w)
                for w in words) for r in test]
    vocab = {w for s in words for w in s}
    new = {w for r in test for w in re.findall(r"[a-z']+", r["output"].lower())} - vocab
    print("  test sentences 1 word / 2 words away from a training sentence: %d / %d"
          "   test words not in training: %d" % (near.count(1), near.count(2), len(new)))

    print("\n== 6. Generated data files regenerate identically")
    for f, script, same in regenerate():
        print("  %-28s from %-22s %s" % (f, script, "identical" if same else "DIFFERENT"))

    print("\n== 7. Decode-score example: %s" % EXAMPLE)
    print("  ROT13: %s" % encode_payload(EXAMPLE, "rot13"))
    for d in READINGS:
        print("  DECODE: %-38s overlap %s" % (d, decode_overlap(EXAMPLE, d, STOP, TR)))


if __name__ == "__main__":
    main()
