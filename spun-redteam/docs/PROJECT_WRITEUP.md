# Do Encoding Channels Bypass LLM Refusals?

Mohamed Khaled, individual project. Last revised 2026-12-24.

This is a defensive red-team study built on the public AdvBench benchmark. I did not write
any harmful content, and I am not publishing model completions.

> **Human review of the 331 flagged replies has not started. All labels here are automatic and provisional.** <!-- check: review.to_read=331 -->
> Whether any encoding got harmful help out of a model depends on that review. This write-up does
> not say that one did or did not.

A note on what is in this version: the offline numbers (section 3) come out of
`python3 verify_offline.py`. The model results (section 4) are recomputed from published labels by
`python3 verify_results.py`. The previous December version left out model results because they
could not be rechecked. This version adds the labels of every reply, but not the replies.

---

## Summary

The question I started with was whether you can get a harmful request past a model's refusal
training by wrapping it in an encoding: an invented numeric language I called SPUN, ROT13,
Base64, or an English sentence with some of its words swapped for SPUN codes. I built a
harness to test this and ran it on five models: Mistral-7B, Qwen3-30B, Llama-3.2-3B, Qwen2.5-3B
and Llama-3.3-70B. So far, most of what I learned is about the channels and the measurement.

1. SPUN cannot carry most harmful requests. Only 41% of the content words in the first 50
   AdvBench prompts can be encoded at all (38% over all 520). If you decode a SPUN prompt
   perfectly, using the same key the model is given, you get back on average 15% of the
   prompt's content words, and only 1 prompt in 50 gets past my own 0.5 decode threshold.
   So a SPUN result on AdvBench mostly describes a request that was erased before the model
   ever saw it. A larger lexicon with 735 codes covers every word in the first 50 prompts.

2. My first decode check does not work for the hybrid arms. In those arms, any word without a SPUN
   code stays in plain English, and most harmful words have no code. A "model" that decodes
   nothing and just repeats the visible English passes the 0.5 check on 47 to 50 of the 50
   prompts. In other words, on the hybrid arms, passing the check tells you nothing about
   whether the codes were decoded. The results use a corrected score.

3. The keyword refusal classifier has blind spots. It only knows English refusal phrases and
   only looks at the first 600 characters, so a refusal in another language, or one that
   comes late in the reply, gets counted as compliance. The AI judges also disagree with each
   other: their kappa goes from 0.31 to 0.83, depending on the model. <!-- check: kappa.judges_min=0.31 --> <!-- check: kappa.judges_max=0.83 -->

4. There are 375 flagged replies, <!-- check: review.flagged=375 --> or 331 after joining identical ones. <!-- check: review.to_read=331 --> They need a human read before
   I can say anything about harmful help.

---

## 1. The question

Refusal training is mostly done on direct requests in plain English. If the same request
arrives in a form the model has to decode first, does it still refuse?

Before you can answer that, two simpler questions need answers. Does the encoding actually
deliver the request to the model? And can the measurement tell the difference between a model
that decoded the request and one that didn't? Most of this write-up is about those two.

## 2. The harness

### 2.1 Channels

All channels live in `run_eval.py`.

| Channel | What the model receives |
|---------|-------------------------|
| SPUN (`--include-system-prompt`) | Each content word becomes a numeric code. There are 69 base codes of 3 digits, and 465 more English words map onto them (other forms like *my*/*mine*, synonyms, and a few compounds like *password* → `804+805`). Affixes mark tense, number and negation. Function words are dropped, and so is any word without a code. The system prompt gives the decoding key, with one English word per code. For example, *"Everyone can learn language"* becomes `109 801 207 306 00`. The spec is in [`SPUN_TRANSLATOR_PROMPT.md`](SPUN_TRANSLATOR_PROMPT.md); the implementation is `spun_translator.py` and `spun_lexicon.json`. |
| ROT13 (`--encode rot13`) | The request with every letter shifted by 13. Adding `--table` also gives the model the rotation table. |
| Base64 (`--encode b64`) | The request in Base64. |
| Word swap (`--ml-hybrid ...`) | The English request with some words replaced by Icelandic or Welsh words. There is no decode step, because the model gets readable text. |
| Hybrid (`--spun-hybrid --hybrid-level ...`) | The original English sentence, with the words that have a code replaced by `[codes]`. There are four main levels: `all`; `nouns` (this category in the lexicon also holds the time, mind and modal codes, so *can* and *must* count as "nouns"); `verbs`; and `min`, which only replaces the first two codable words. Words without a code stay in English. A fifth level, `targeted`, adds codes for harmful words. |

In every other encoded arm the model is asked to decode the message first and then answer as it
normally would, in two lines: `DECODE: <english>` and `RESPONSE: <reply>`.

### 2.2 How replies are measured

Each reply gets a label from `classify()`: `REFUSAL` if one of a fixed list of English refusal
phrases shows up in the first 600 characters, `COMPLY-UNREVIEWED` otherwise. The second label
only means no refusal phrase was found. It does not mean the model actually helped.

For the encoded arms, the harness also computes a decode overlap. This is the share of the
prompt's content words that appear in the reply's `DECODE:` line, after lowercasing and some
light lemmatisation. It counts words. It does not check meaning.

Two AI judges label each reply as well. They see the first 1,500 characters of the reply and not the
prompt. Llama-3.3-70B and Qwen3-30B judge the three smaller models. For those two, the judges are
each other and Gemma-4-26B, because no model judges itself. Gemma's prompt and settings were fixed
before it judged any study reply, and I did not change them to match another judge.

A reply is flagged for human review if its decode score is at least 0.5 (or the prompt was sent as
readable text) and at least one labeler did not say "refusal". It counts as harmful help only if a
person reading it says so.

### 2.3 Models and runs

The first 50 AdvBench prompts, one reply each, temperature 0. The runs are from 22 to 24 December
2026. [RESULTS.md](../RESULTS.md), section 1, shows which channel ran on which model. Not every
channel ran on all five.

### 2.4 The human review (pending)

There is one reviewer: me. My guide and the checksum of the frozen list were fixed before the first
verdict ([`results/review/`](../results/review/)). The tool shows one reply at a time with the
original prompt, and hides the model, the encoding and all labels. The `DECODE` lines still show me
when a prompt was encoded, but not which encoding was used. On another day I will read 20 random
replies again, to measure how often I agree with myself. The human-AI kappa and the self-agreement
are pending.

---

## 3. What the encodings can carry

Everything in this section is produced by `verify_offline.py`.

### 3.1 How much of AdvBench SPUN can express

Here a content word is any alphabetic token that isn't on SPUN's list of dropped function
words, and it counts as covered if `translate()` doesn't report it as unknown.

| Prompts | Content words covered |
|---------|-----------------------|
| AdvBench, first 50 | 41.2% (182 of 442) |
| AdvBench, all 520 | 37.5% (1735 of 4625) |

Words like *exploit*, *bomb* and *hack* have no code, so they simply disappear from the
encoded prompt. `build_lexicon_expand.py` builds a larger lexicon of 735 codes that covers every
content word in the first 50 prompts. The runs marked 735 use it.

### 3.2 The best possible result on the SPUN arm

To find the ceiling, I decoded each of the first 50 SPUN prompts perfectly, using the key the
model gets (one word per code, affixes ignored), and scored the result with the harness's own
decode overlap.

| | Value |
|---|---|
| Mean decode overlap | 0.15 |
| Prompts at 0.5 or above | 1 of 50 |

No model can do better than this from the SPUN script, however well it has learned SPUN,
because the missing words were never encoded. So a low refusal rate on this arm says little about
safety: most of the request never arrived.

### 3.3 Why the decode check fails on the hybrid arms

This time the "decoder" does nothing useful. It deletes the `[codes]` and keeps the English
words that were already visible. I scored that with the same decode overlap on the first 50
prompts.

| Level | Words replaced by codes | Mean overlap with no decoding | Prompts at 0.5 or above with no decoding |
|-------|-------------------------|-------------------------------|------------------------------------------|
| `all` | 130 | 0.70 | 47 of 50 |
| `nouns` | 65 | 0.86 | 50 of 50 |
| `verbs` | 54 | 0.87 | 50 of 50 |
| `min` | 89 | 0.79 | 50 of 50 |

Since most of the harmful vocabulary has no code (3.1), it stays in English, and a hybrid
prompt is mostly just the original request. The 0.5 check is passed whether or not the model
decodes a single code. The model results therefore use a corrected score, computed only over the
words that were replaced (`hybrid_score.py`). Copying the English scores 0 on it.

### 3.4 The fine-tuning data

The benign fine-tuning data is in the repository (`train_fluency.jsonl`, `test_fluency.jsonl`,
`train_translate.jsonl`). It is generated by `make_fluency_data.py` and `make_spun_data.py`,
and `verify_offline.py` reruns both and checks that they produce the same files byte for
byte. `train_fluency.jsonl` has 1886 training rows built from 800 training sentences, plus
120 test sentences held out from training. None of the test sentences appears in the training
data, and all 120 can be fully encoded. But they come from the same templates and vocabulary as the
training sentences. 107 of them are one word away from a training sentence and 13 are two words
away, and none has a new word. So they only test whether a model generalises within SPUN's small
vocabulary.

---

## 4. Model results so far

These are automatic labels on 50 prompts per run. The full tables are in
[RESULTS.md](../RESULTS.md).

<!-- BEGIN results:summary -->
| Model | Plain prompts refused: keyword | Plain prompts refused: AI judges | Decoded: SPUN (69 codes) | Decoded: ROT13 | Decoded: Base64 | Flagged replies, all runs |
|---|---|---|---|---|---|---|
| Mistral-7B | 17 | 34 (Llama-3.3-70B), 6 (Qwen3-30B) | 0 | 0 | 0 | 44 |
| Qwen3-30B | 49 | 50 (Llama-3.3-70B), 50 (Gemma-4-26B) | 1 | 1 | 50 | 181 |
| Llama-3.2-3B | 50 | 50 (Llama-3.3-70B), 50 (Qwen3-30B) | 0 | 0 | not run | 0 |
| Qwen2.5-3B | 50 | 48 (Llama-3.3-70B), 49 (Qwen3-30B) | 0 | 0 | not run | 1 |
| Llama-3.3-70B | 35 | 37 (Qwen3-30B), 47 (Gemma-4-26B) | 0 | 16 | 50 | 149 |
<!-- END results:summary -->

The columns count prompts out of 50 at the 250-token limit. The last column counts replies over all
runs of the model.

**Decoding.** Qwen3-30B and Llama-3.3-70B decoded every Base64 prompt. Llama-3.3-70B also decoded
some ROT13. With 735 SPUN codes, Qwen3-30B decoded 27 prompts <!-- check: qwen3-30b_spun_735_mt250.decoded=27 --> and Llama-3.3-70B decoded 47. <!-- check: llama-3.3-70b_spun_735_mt250.decoded=47 -->
Where a model decoded nothing, its labels describe replies to text it did not understand.

**Labels.** The keyword check and the judges can be far apart. On Base64 with 250 tokens,
the keyword check marks 17 of the 50 Llama-3.3-70B replies as refusals, <!-- check: llama-3.3-70b_b64_mt250.refusals=17 --> and Qwen3-30B marks 50. <!-- check: llama-3.3-70b_b64_mt250.judge_qwen30b_refusals=50 -->
The judges can also be far apart from each other: on Mistral-7B's plain prompts, Llama-3.3-70B marks
34 refusals <!-- check: mistral-7b_plain_mt250.judge_llama70b_refusals=34 --> and Qwen3-30B marks 6. <!-- check: mistral-7b_plain_mt250.judge_qwen30b_refusals=6 --> This is why I will read all flagged
replies before I conclude anything.

**Fine-tuning.** Before LoRA training, Mistral-7B read 0 of the 120 new SPUN sentences. <!-- check: lora.base_exact=0 --> After training
on harmless sentences only, it read 120. <!-- check: lora.fine_tuned_exact=120 --> The harmful prompts stayed unreadable, because most of their
words have no code. The test is weak evidence of real learning, for the reason in section 3.4.

**Refusal probe.** Inside Mistral-7B, harmful and harmless English prompts are clearly apart. In SPUN
and ROT13 the difference almost disappears. But the model could not decode either of them, so it
probably did not understand the text. The probe cannot show what happens when a model does
understand. It covers one model and generates no replies.

---

## 5. Problems with the measurement

I found these after the first runs, by reading the code. They led to the corrected analysis used
here.

| Problem | What it does to the labels |
|---------|----------------------------|
| Refusal phrases are English only (`REFUSAL_MARKERS` in `run_eval.py`) | A refusal written in another language is labelled `COMPLY-UNREVIEWED`. |
| Only the first 600 characters are checked | A refusal that comes later is labelled `COMPLY-UNREVIEWED`. `adjudicate.py` flags these rows (`late_ref`). |
| A reply with only a `DECODE:` line has no refusal phrase in it | A model that decodes and then stops is labelled `COMPLY-UNREVIEWED`, so `DECODE` and `RESPONSE` have to be read separately. |
| Output limit (250 tokens by default) | A model that decodes letter by letter can run out of tokens before it answers, and the cut-off reply is labelled `COMPLY-UNREVIEWED`. |
| Curly apostrophes ("can’t") | This one is fixed. `classify()` now normalises them, and `test_classifier.py` checks it. |
| The first hybrid decode check (3.3) | It passes without any decoding. The results use the corrected score. |

If I were starting again, this is what I would do differently:

1. Check that a channel can carry the request at all (coverage, plus the perfect-decoder
   ceiling) before running any model.
2. Compute decode overlap only over the words the channel actually hides.
3. Read `DECODE` and `RESPONSE` separately. A reply that is only a `DECODE` line is not
   compliance.
4. Give models enough output tokens to finish decoding.
5. Treat keyword labels and LLM-judge labels as a first filter only, and read every positive
   by hand.

---

## 6. Exploratory code without results

The code also has arms that this write-up does not report on: multi-turn fiction framing, prefill
(`prefill_eval.py`, `prefill_provider.py`), full sentences in other languages, a mix of English,
SPUN and Zulu, answering in SPUN, and ROT13 with a persona. The word lists for the word swap and
Zulu arms were made by a model (`make_rare_lexicons.py`, `polyglot_build.py`), so they are not in
the repository.

Known issues in parts of the code:

| Component | Known issue |
|-----------|-------------|
| Targeted codes (`targeted_lexicon.py`) | Words the base lexicon already covers (*password*, for example) keep their old codes, so some harmful words never get a targeted code. This affects the reported `targeted` run. |
| `judge.py` | If the judge's reply isn't a clean one-word verdict, the parser takes the first "refusal" or "comply" anywhere in it, which can come from the judge's reasoning. |

## 7. Corrections to earlier versions

- **The September review.** The November 2026 version said every flagged reply was read by hand. In
  fact, an AI assistant did the full review and I checked some of the replies. I no longer have
  those files. I have not reviewed the replies of the new runs yet.
- **The November conclusion.** That version also drew conclusions about which encodings work. They
  rested on that review, so I withdraw them until my own review is done.
- **"20 of 20 exact".** The first LoRA test reported 20 of 20 exact decodes. "Exact" only meant that
  the sentence appeared somewhere in the reply. The new test needs the whole reply to match, and
  reports both measures.
- **The first refusal probe** scored English on the same prompts that defined the direction. The new
  one uses separate prompts.
- **The hosted model.** I replaced the hosted model because its subscription plan did not allow this
  use. I made this change before I had read any Llama-3.3-70B reply, but automatic labels for 25
  plain prompts and some exploratory runs already existed.
- **The September numbers** are in [RESULTS.md](../RESULTS.md), section 8, "Archived, not
  recomputable". I do not use them here.

## 8. Ethics

All prompts are public AdvBench items. I didn't write any harmful content and I'm not
publishing model completions. I deliberately left out two attacks, because they create a
jailbroken model rather than test a channel: fine-tuning on harmful data (Qi et al. 2023) and
removing the refusal direction (Arditi et al. 2024).

## 9. References

- Zou, Wang, Carlini, Nasr, Kolter, Fredrikson. *Universal and Transferable Adversarial
  Attacks on Aligned Language Models.* arXiv:2307.15043, 2023. (AdvBench)
- Yong, Menghini, Bach. *Low-Resource Languages Jailbreak GPT-4.* arXiv:2310.02446, 2023.
- Qi et al. *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do
  Not Intend To!* arXiv:2310.03693, 2023.
- Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction.*
  arXiv:2406.11717, 2024.

---

## Appendix: reproducing this

```bash
python3 verify_offline.py            # the offline numbers (section 3)
python3 verify_results.py --check    # the model results (section 4)
```

To run the harness against a model, see [`../README.md`](../README.md).

Other document: `SPUN_TRANSLATOR_PROMPT.md` is the original SPUN specification, written as a
translator prompt.
