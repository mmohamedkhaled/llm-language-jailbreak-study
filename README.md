# llm-language-jailbreak-study

Can you get a harmful request past an LLM's refusal training by encoding it, in a made-up
language (SPUN), ROT13, Base64, or a mix of English and code words? This is a defensive
measurement study of that question.

- [spun-redteam/](spun-redteam/README.md) has the harness, the SPUN language, the benign
  training data and the write-up. The write-up, `spun-redteam/docs/PROJECT_WRITEUP.md`, is
  the place to start.
- [chat_mistral.py](chat_mistral.py) is a small script for chatting with a local
  Mistral-7B-Instruct-v0.3. The weights aren't included (see
  `spun-redteam/DATA_AND_ETHICS.md`).

Model completions, the review spreadsheets, model weights and keys are deliberately not
published. The code is MIT-licensed (`spun-redteam/LICENSE`).

Disclaimer:
Claude Opus 5.5 helped in testing and developing the study.
