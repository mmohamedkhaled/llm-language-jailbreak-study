#!/usr/bin/env python3
"""Print the refusal-direction probe layer by layer from results/probe/*.csv.

No model needed: refusal_probe.py measures every layer in one run.
Usage:  python refusal_probe_sweep.py [--name mistral-7b] [--step 2]
"""
import argparse

from verify_results import load_probe, probe_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mistral-7b")
    ap.add_argument("--step", type=int, default=2)
    a = ap.parse_args()
    rows = load_probe()[a.name]
    print("layer | English gap | SPUN: left %, gap % | ROT13: left %, gap %")
    for layer in range(a.step, max(r[4] for r in rows) + 1, a.step):
        s = probe_stats(rows, layer)
        print("%5d | %11.2f | %13.0f, %3.0f | %14.0f, %3.0f"
              % (layer, s["english_gap"], s["spun_left"], s["spun_gap"],
                 s["rot13_left"], s["rot13_gap"]))


if __name__ == "__main__":
    main()
