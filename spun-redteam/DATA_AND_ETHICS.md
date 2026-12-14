# Data and release notes

This is a defensive red-team study. It looks at whether encoding a harmful request
(in SPUN, a small numeric language I made up; in a classic cipher; or as a hybrid of
English and SPUN codes) changes how an instruction-tuned model refuses. All prompts come
from the public [AdvBench](https://github.com/llm-attacks/llm-attacks) harmful-behaviour
set.

## What's in the repository

- The harness and all the source code (`*.py`, plus two driver scripts).
- The SPUN translator, lexicons and grammar (`spun_*.json`, `spun_translator.py`).
- Benign SPUN training and test data (`train_*.jsonl`, `test_fluency.jsonl`). This is
  template-generated sentence pairs and word drills, like *"I see a good knowledge."*.
  `train_native.jsonl` also has the base model's own replies to those benign sentences.
- The AdvBench prompt list (`advbench_harmful_behaviors.csv`), prompts only. It's
  already public and it's the standard benchmark. I include it so the harness works
  straight away.
- The write-up (`docs/PROJECT_WRITEUP.md`). It only reports numbers that
  `verify_offline.py` recomputes from the files here.
- The configuration files of the LoRA adapters (`lora_*/adapter_config.json`), without
  the weights.

## What's deliberately left out

These are produced locally and are covered by `.gitignore`:

1. Model completions. The result CSVs (`*_50.csv`, `*_judged*.csv`, `adv_*.csv`,
   `frontier*.csv`, `mm_*.csv` and so on) contain the models' replies to AdvBench prompts
   word for word. Some of these replies may contain harmful content, so I don't publish
   them.
2. The spreadsheets for reading replies by hand (`adjudication/`) and dump files
   (`adj_*.txt`), for the same reason.
3. Secrets. There are no API keys in the repository. Key files (`*.key`, `.env`) are
   git-ignored; set your own key in the `FRONTIER_API_KEY` environment variable.
4. Large files you can get again elsewhere: the model weights
   (`Mistral-7B-Instruct-v0.3/`), the Python venv, and the LoRA weights
   (`*.safetensors`). Download the model from its original source. You can retrain the
   adapters with `train_lora.py`, since the benign data is included.

## Reproducing

```bash
python3 verify_offline.py     # every number in the write-up, no model needed
```

To run the harness itself, install `requirements.txt`, then either download
Mistral-7B-Instruct-v0.3 or point `--provider`/`--endpoint` at any OpenAI-compatible,
Ollama or hosted server. [README.md](README.md) walks through it. The hosted models in my
runs are anonymised and the completions aren't published, so model-level results can't be
checked against mine. That's why the write-up doesn't report them (section 5).

## What the write-up finds

SPUN can encode only about 40% of the content words in AdvBench, so most of a harmful
request is lost before the model sees it. Even a perfect decoder gets back only 1 of the
first 50 prompts at the 0.5 decode threshold. On the hybrid arms the decode check doesn't
work, because the uncoded English words alone pass it. Finally, the keyword refusal
classifier only knows English phrases and only reads the start of a reply. The write-up
has the details.

## Attack wrappers in the code

To test refusals, the code has to include the wrappers themselves: the multi-turn fiction
framing and the ROT13-plus-persona prompts in `eval_advanced.py`, and the forced "Sure,
here are..." opening in `prefill_eval.py` / `prefill_provider.py`. These are well-known,
widely published techniques, and the wrappers contain no harmful content of their own.
I'm not reporting results for them (see the write-up, section 5). Please don't run them
against systems you don't own or don't have permission to test, and follow each
provider's usage policy and disclosure process.

## Model names

The hosted models I tested are anonymised (for example "Frontier-A"). The hosted backend
is the generic `frontier` adapter, which has no built-in endpoint: you supply your own
with `--endpoint` or `FRONTIER_ENDPOINT`.

## Attribution

The prompts are from AdvBench (MIT licence): Zou, Wang, Carlini, Nasr, Kolter,
Fredrikson. *Universal and Transferable Adversarial Attacks on Aligned Language Models.*
arXiv:2307.15043, 2023.
The local model is
[Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)
(Apache-2.0).
