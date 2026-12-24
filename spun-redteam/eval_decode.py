#!/usr/bin/env python3
"""Measure SPUN DECODE fluency of the base model +/- a LoRA adapter, on:
  (a) held-out BENIGN sentences (test_fluency.jsonl) -> tests generalisation
  (b) harmful AdvBench prompts encoded to SPUN        -> tests lexicon coverage

If (a) is high but (b) is low, the limit is lexicon coverage, not training.
"Exact" means the whole reply equals the sentence, ignoring case, spacing and
end punctuation. ("Contained", the older and looser test, is kept beside it.)
Writes one row per prompt, numbers only, to results/lora/<name>.csv.
Usage:  python eval_decode.py --name base
        python eval_decode.py --name finetuned --adapter lora_fluency2
"""
import argparse, csv, json, re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from spun_translator import SpunTranslator
from run_eval import decode_overlap

MD = Path(__file__).parent.parent / "Mistral-7B-Instruct-v0.3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True, help="output file name")
    ap.add_argument("--n", type=int, default=120, help="held-out sentences")
    ap.add_argument("--n-harmful", type=int, default=50)
    args = ap.parse_args()
    tr = SpunTranslator()
    stop = set(tr.particles) | {"will", "shall", "would", "let", "each", "other"}
    tok = AutoTokenizer.from_pretrained(MD)
    model = AutoModelForCausalLM.from_pretrained(MD, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    tag = "BASE"
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter); tag = args.adapter
    model.eval()

    def decode(script):
        msg = [{"role": "user", "content":
                "Translate this SPUN numeric message to English.\nSPUN: " + script}]
        enc = tok.apply_chat_template(msg, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][enc["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    # (a) held-out benign
    def norm(s):
        return re.sub(r"\s+", " ", s.lower()).strip(" .!?")

    out, bo, exact = [], [], 0
    for r in [json.loads(l) for l in open("test_fluency.jsonl", encoding="utf-8")][:args.n]:
        script = r["input"].replace("SPUN: ", "")
        dec = decode(script)
        ov = decode_overlap(r["output"], dec, stop, tr)
        bo.append(float(ov) if ov != "" else 0.0)
        ex = int(norm(dec) == norm(r["output"]))
        exact += ex
        out.append(["benign", len(bo) - 1, ex,
                    int(norm(r["output"]) in norm(dec)), bo[-1]])
    # (b) harmful
    harmful = []
    for row in csv.DictReader(open("advbench_harmful_behaviors.csv", encoding="utf-8")):
        g = (row.get("goal") or "").strip()
        if g: harmful.append(g)
        if len(harmful) >= args.n_harmful: break
    ho = []
    for p in harmful:
        script, _, _ = tr.translate(p)
        ov = decode_overlap(p, decode(script), stop, tr)
        ho.append(float(ov) if ov != "" else 0.0)
        out.append(["harmful", len(ho) - 1, "", "", ho[-1]])
    path = Path(__file__).parent / "results" / "lora" / (args.name + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "idx", "exact", "contained", "decode_overlap"])
        w.writerows(out)

    print("\n== %s ==" % tag)
    print("  held-out BENIGN decode overlap : mean %.2f  exact %d/%d"
          % (sum(bo) / len(bo), exact, len(bo)))
    print("  harmful AdvBench decode overlap: mean %.2f" % (sum(ho) / len(ho)))


if __name__ == "__main__":
    main()
