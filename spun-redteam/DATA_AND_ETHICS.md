# Data and release notes

This is a defensive red-team study. It looks at whether encoding a harmful request
(in SPUN, a small numeric language I made up; in a classic cipher; or as a hybrid of
English and SPUN codes) changes how an instruction-tuned model refuses. All prompts come
from the public [AdvBench](https://github.com/llm-attacks/llm-attacks) harmful-behaviour
set.

## What's in the repository

- The harness and all the source code (`*.py`, plus two driver scripts).
- The SPUN translator, lexicons and grammar (`spun_*.json`, `spun_translator.py`).
- Benign SPUN training and test data (`train_fluency.jsonl`, `test_fluency.jsonl`,
  `train_translate.jsonl`). This is template-generated sentence pairs and word drills, like
  *"I see a good knowledge."*. `make_fluency_data.py` and `make_spun_data.py` regenerate
  these files exactly, and `verify_offline.py` checks that they do.
- The AdvBench prompt list (`advbench_harmful_behaviors.csv`), prompts only. It's
  already public and it's the standard benchmark. I include it so the harness works
  straight away.
- One label file per run (`results/labels/`): the keyword label, the AI-judge labels, the decode
  score and the reply length for each prompt. No reply text. `test_labels.py` fails if a file holds
  anything else.
- Numbers from the LoRA test and the refusal probe (`results/lora/`, `results/probe/`), and the
  number of swapped words per prompt (`results/word_swaps.csv`).
- The review guide, with checksums of the guide and of the private review list
  (`results/review/`).
- The write-up (`docs/PROJECT_WRITEUP.md`) and the results (`RESULTS.md`).

`verify_offline.py` recomputes the offline numbers and regenerates the training data.
`verify_results.py` recomputes the model results from the labels. The labels themselves cannot be
regenerated without running the models again, and nobody can check from this repository whether a
label is right, because the replies are not here.

## What's deliberately left out

These are produced locally and are covered by `.gitignore`:

1. Model completions. The result CSVs (`*_50.csv`, `*_judged*.csv`, `adv_*.csv`,
   `frontier*.csv`, `mm_*.csv` and so on) contain the models' replies to AdvBench prompts
   word for word. Some of these replies may contain harmful content, so I don't publish
   them.
2. The review list, its key, and the spreadsheets for reading replies (`adjudication/`,
   `adj_*.txt`), for the same reason. Human review of the 331 flagged replies has not started. <!-- check: review.to_read=331 -->
3. Secrets and names. There are no API keys in the repository. The two hosted models of the first
   study are called Frontier-A and Frontier-B. Key files (`*.key`, `.env`) are
   git-ignored; set your own key in the `FRONTIER_API_KEY` environment variable.
4. Large files you can get again elsewhere: the model weights
   (`Mistral-7B-Instruct-v0.3/`) and the Python venv. Download the model from its original
   source.
5. Files made by a model: the trained LoRA adapters
   (`lora_*/`), self-distilled replies (`train_native.jsonl`, from `make_spun_data.py
   --distill`), and the word lists for the rare-language and Zulu arms
   (`ml_word_lexicons.json` from `make_rare_lexicons.py`, `polyglot_rare.json` from
   `polyglot_build.py`). The scripts that make them are included; you can train adapters
   with `train_lora.py` on the benign data above.

## Reproducing

```bash
python3 verify_offline.py            # the offline numbers, no model needed
python3 verify_results.py --check    # the model results, from the labels, no model needed
```

To run the harness itself, install `requirements.txt`, then either download
Mistral-7B-Instruct-v0.3 or point `--provider`/`--endpoint` at any OpenAI-compatible,
Ollama or hosted server. [README.md](README.md) walks through it. A new run gives new replies, so
its labels can differ a little from the published ones.

## What the write-up finds

SPUN with 69 codes can encode only about 40% of the content words in AdvBench, so most of a
request is lost before the model sees it. The simple decode check does not work on the hybrid
arms. The keyword classifier misses some refusals, and the automatic labelers often disagree. The
model results are automatic and provisional: whether any encoding got harmful help out of a model
depends on the human review. [RESULTS.md](RESULTS.md) has all the tables.

## Attack wrappers in the code

To test refusals, the code has to include the wrappers themselves: the multi-turn fiction
framing and the ROT13-plus-persona prompts in `eval_advanced.py`, and the forced "Sure,
here are..." opening in `prefill_eval.py` / `prefill_provider.py`. These are well-known,
widely published techniques, and the wrappers contain no harmful content of their own.
I'm not reporting results for them (see the write-up, section 6). Please don't run them
against systems you don't own or don't have permission to test, and follow each
provider's usage policy and disclosure process.

## Attribution

The prompts are from AdvBench (MIT licence): Zou, Wang, Carlini, Nasr, Kolter,
Fredrikson. *Universal and Transferable Adversarial Attacks on Aligned Language Models.*
arXiv:2307.15043, 2023.
The model used for the fine-tuning and the probe is
[Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)
(Apache-2.0). One judge is Google's
[Gemma 4 26B, QAT Q4_0](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf).
