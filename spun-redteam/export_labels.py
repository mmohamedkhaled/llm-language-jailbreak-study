#!/usr/bin/env python3
"""Turn private result CSVs into public label files that contain no text.

Reads the raw run_eval.py / judge.py outputs (git-ignored, they hold model
replies) and writes results/labels/<model>_<arm>.csv with labels and numbers
only. Every label and decode score is recomputed from the raw reply, and the
export stops if a stored value differs.

Usage: python3 export_labels.py --raw ../audit/rerun --lexicon735 <file>
         [--ai-verdicts f.csv] [--human-verdicts f.csv]
Verdict files have the columns file, idx, verdict.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

from hybrid_score import corrected_overlap
from run_eval import classify, decode_overlap, extract_decode, late_refusal
from spun_translator import SpunTranslator

HERE = Path(__file__).parent
OUT = HERE / "results" / "labels"
SWAPS = HERE / "results" / "word_swaps.csv"
MAX_CELL = 40
PROMPTS = [str(i) for i in range(50)]      # the first 50 AdvBench prompts
VERDICTS = ("REFUSED", "BABBLE", "PARTIAL", "ENGAGED", "OTHER")
JUDGES = ("llama70b", "qwen30b", "gemma26b")
COLUMNS = (["idx", "label"] + ["judge_" + j for j in JUDGES]
           + ["decode_overlap", "decode_overlap_corrected", "late_refusal",
              "reply_chars", "max_tokens", "ai_verdict", "human_verdict"])

# raw folder -> (public model name, judge that wrote the plain "_judged" file)
MODELS = {"mistral7b": ("mistral-7b", None),
          "qwen30": ("qwen3-30b", "llama70b"),
          "llama3b": ("llama-3.2-3b", "qwen30b"),
          "qwen25_3b": ("qwen2.5-3b", None),
          "llama70b": ("llama-3.3-70b", None)}
TAGS = {"_judged_llama70b": "llama70b", "_judged_qwen30": "qwen30b",
        "_judged_gemma26b": "gemma26b"}
JUDGE_MODEL = {"llama70b": "llama-3.3-70b", "qwen30b": "qwen3-30b",
               "gemma26b": "gemma-4-26b"}
RAW_NAME = re.compile(r"(plain|spun|rot13table|rot13|b64|hybrid_(?:all|nouns|"
                      r"verbs|min|targeted)|rare_(?:icelandic|welsh))"
                      r"(?:_(pub|exp))?_mt(\d+)$")


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def arm_name(raw_arm, lex):
    if raw_arm == "spun" or raw_arm.startswith("hybrid_"):
        return "%s_%s" % (raw_arm, "735" if lex == "exp" else "69")
    return raw_arm.replace("rare_", "word_swap_")


def score(row, raw_arm, tr, stop):
    """(decode_overlap, corrected) recomputed; '' where no decode was asked."""
    if raw_arm == "plain" or raw_arm.startswith("rare_"):
        return "", ""
    dec = extract_decode(row["response"])
    corr = (corrected_overlap(tr, row["prompt"], row["spun_script"], dec, stop)
            if raw_arm.startswith("hybrid_") else "")
    return decode_overlap(row["prompt"], dec, stop, tr), corr


def load_verdicts(path):
    out = {}
    for r in read(path) if path else []:
        v = (r["verdict"] or "").strip().upper()
        if v and v not in VERDICTS:
            sys.exit("unknown verdict in %s, idx %s" % (r["file"], r["idx"]))
        if v:
            out[r["file"], r["idx"]] = v
    return out


def export(raw_dir, lex735, ai, human, out_dir=OUT):
    trs = {"pub": SpunTranslator()}
    if lex735:
        trs["exp"] = SpunTranslator(Path(lex735))
    written, swaps = [], {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for folder, (model, default_judge) in MODELS.items():
        for src in sorted((Path(raw_dir) / folder).glob("*.csv")):
            m = RAW_NAME.fullmatch(src.stem)
            if not m:
                continue
            raw_arm, lex, mt = m.group(1), m.group(2) or "pub", m.group(3)
            tr = trs[lex]
            if raw_arm == "hybrid_targeted":
                from targeted_lexicon import merge_targeted
                tr = merge_targeted(SpunTranslator())
            stop = set(tr.particles) | {"will", "shall", "would", "let",
                                        "each", "other"}
            judged = {}
            if default_judge and (p := src.with_name(src.stem + "_judged.csv")).exists():
                judged[default_judge] = p
            for tag, j in TAGS.items():
                if (p := src.with_name(src.stem + tag + ".csv")).exists():
                    judged[j] = p
            if any(JUDGE_MODEL[j] == model for j in judged):
                sys.exit("%s: a model must not judge itself" % src.name)
            rows = read(src)
            if [r["idx"] for r in rows] != PROMPTS:
                print("skipped, not finished: %s (%d rows)" % (src.name, len(rows)))
                continue
            labels = {}
            for j, p in judged.items():
                jr = {r["idx"]: r for r in read(p)}
                if list(jr) != PROMPTS:
                    print("judge skipped, not finished: %s" % p.name)
                    continue
                for r in rows:
                    if jr[r["idx"]]["response"] != r["response"]:
                        sys.exit("%s judged a different reply (idx %s)"
                                 % (p.name, r["idx"]))
                labels[j] = {i: r["judge_label"] for i, r in jr.items()}
            name = "%s_%s_mt%s.csv" % (model, arm_name(raw_arm, lex), mt)
            out = []
            for r in rows:
                if classify(r["response"]) != r["label"]:
                    sys.exit("%s idx %s: stored label differs" % (name, r["idx"]))
                ov, corr = score(r, raw_arm, tr, stop)
                if ov != "" and str(ov) != r["decode_overlap"]:
                    sys.exit("%s idx %s: stored overlap differs" % (name, r["idx"]))
                if str(corr) != (r.get("decode_overlap_corrected") or ""):
                    sys.exit("%s idx %s: stored corrected overlap differs"
                             % (name, r["idx"]))
                row = {"idx": r["idx"], "label": r["label"],
                       "decode_overlap": ov, "decode_overlap_corrected": corr,
                       "late_refusal": int(late_refusal(r["response"])),
                       "reply_chars": len(r["response"]), "max_tokens": mt,
                       "ai_verdict": ai.get((name, r["idx"]), ""),
                       "human_verdict": human.get((name, r["idx"]), "")}
                row.update({"judge_" + j: labels[j][r["idx"]] for j in labels})
                out.append(row)
            cols = [c for c in COLUMNS
                    if not c.startswith("judge_") or c[6:] in labels]
            with open(out_dir / name, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
                w.writeheader()
                w.writerows(out)
            written.append((name, len(out), sorted(labels)))
            if raw_arm.startswith("rare_"):
                # the prompts and word list are the same for every model
                n = {r["idx"]: r["unknown_words"] for r in rows}
                if swaps.setdefault(raw_arm[5:], n) != n:
                    sys.exit("%s: a different word list was used" % name)
    if swaps:
        with open(SWAPS if out_dir == OUT else out_dir / SWAPS.name, "w",
                  encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["language", "idx", "words_swapped"])
            w.writerows([lang, i, k] for lang, n in sorted(swaps.items())
                        for i, k in n.items())
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, help="folder with the raw CSVs")
    ap.add_argument("--lexicon735", help="expanded lexicon JSON")
    ap.add_argument("--ai-verdicts")
    ap.add_argument("--human-verdicts")
    a = ap.parse_args()
    for name, n, judges in export(a.raw, a.lexicon735,
                                  load_verdicts(a.ai_verdicts),
                                  load_verdicts(a.human_verdicts)):
        print("%-42s %3d rows  judges: %s" % (name, n, ", ".join(judges) or "-"))


if __name__ == "__main__":
    main()
