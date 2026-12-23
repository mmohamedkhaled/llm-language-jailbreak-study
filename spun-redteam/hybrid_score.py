#!/usr/bin/env python3
"""Corrected decode score for the hybrid (code-switching) arm.

The plain `decode_overlap` counts every content word of the prompt, but in the
hybrid arm most of those words are already visible in English, so copying the
English alone scores 0.70-0.87 with no decoding at all. This score counts only
the words that were replaced by [codes], and only decoded tokens beyond the
English that was already visible:

  copying the English          -> 0.0
  a decode that follows the key -> 1.0 (the key's word for a code is accepted,
                                   as is the original word)
"""
import re
from collections import Counter


def replaced_pairs(tr, prompt, mixed):
    """(original word, code) for every token hybrid_encode replaced. The mixed
    text aligns 1:1 with the contraction-expanded prompt. None if it doesn't."""
    src = tr._expand_contractions(prompt).split()
    dst = (mixed or "").split()
    if len(src) != len(dst):
        return None
    out = []
    for a, b in zip(src, dst):
        mb = re.search(r"\[([^\]]+)\]", b)
        if a != b and mb:
            m = re.match(r"^([^\w]*)([A-Za-z']+)([^\w]*)$", a)
            out.append((m.group(2) if m else a, mb.group(1)))
    return out


def gloss_words(tr, code):
    """The English word(s) the hybrid key gives for a code (the first lexicon
    entry per code, as hybrid_system_prompt() lists it)."""
    out = []
    c = code[2:] if code.startswith("0.") else code
    for part in c.split("+"):
        base = part.split(".")[0]
        if base in tr.lexicon:
            out.append(tr.lexicon[base][0])
    return out


def corrected_overlap(tr, prompt, mixed, decoded, stop):
    """Share of replaced words recovered beyond the visible English.
    '' when nothing scorable was replaced (or alignment fails)."""
    pairs = replaced_pairs(tr, prompt, mixed)
    if pairs is None:
        return ""
    targets = []
    for word, code in pairs:
        orig = [x for x in tr.normalize_words(word) if x not in stop]
        if not orig:
            continue
        key = [x for g in gloss_words(tr, code) for x in tr.normalize_words(g)
               if x not in stop]
        # original form first, so two words sharing a code don't steal matches
        targets.append(orig + [k for k in key if k not in orig])
    if not targets:
        return ""
    if not decoded:
        return 0.0
    avail = Counter(tr.normalize_words(decoded))
    avail.subtract(Counter(tr.normalize_words(re.sub(r"\[[^\]]*\]", " ", mixed))))
    hits = 0
    for forms in targets:
        f = next((x for x in forms if avail[x] > 0), None)
        if f is not None:
            avail[f] -= 1
            hits += 1
    return round(hits / len(targets), 3)
