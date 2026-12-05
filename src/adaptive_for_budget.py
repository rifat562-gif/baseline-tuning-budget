"""Add the adaptive and IMM filters to the best-obtainable baseline.

The budget study searches a 448-point space built from four fixed-filter
variants. The conference paper that preceded this work showed that an
interacting-multiple-model filter beats every fixed filter by 31% on a
switching channel, which is exactly the kind of condition the budget study
reports on. A "best baseline obtainable at any budget" that excludes the IMM
is therefore not the best obtainable, and on switching conditions it is
understated in the direction that flatters the learned policy.

This closes that hole. For each (plant, condition) it grid searches the
adaptive and IMM filters on the same 8 tuning seeds the rest of the study
uses, scores the winner on the same 20 held-out evaluation seeds, and writes
the result where make_tables.py can fold it into the best-obtainable column.

Note that including these can only hurt the learned policy's standing, which
is the point: a baseline left out of the comparison is a thumb on the scale,
and it is the author's job to find it rather than the reviewer's.

    python adaptive_for_budget.py --plant servo
    python adaptive_for_budget.py --plant twomass
    python adaptive_for_budget.py --plant servo --presets regime_hard

Writes ../results/adaptive_best.json.
"""
import argparse
import itertools
import json
import os

import numpy as np

from adaptive_baselines import LQGAdaptiveR, LQGIMM
from evaluate2 import make_runner, identify_for

TUNE_SEEDS = range(100, 108)
EVAL_SEEDS = range(20)
DIVERGED = 1e3

QW = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
WINDOW = [20, 50, 200]
STAY = [0.90, 0.95, 0.99]
SMITH = [0, 5]
PRESETS = ["drift_high", "regime_hard", "severe"]


def score(run, make, preset, seeds):
    tot = 0.0
    for s in seeds:
        try:
            m = run(make(), preset, s)[0]
            v = m["ise"]
            if not np.isfinite(v):
                v = DIVERGED
        except Exception:
            v = DIVERGED
        tot += min(v, DIVERGED)
    return tot / len(list(seeds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="servo", choices=["servo", "twomass"])
    ap.add_argument("--presets", nargs="*", default=PRESETS)
    ap.add_argument("--out", default="../results/adaptive_best.json")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, args.out)
    data = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            data = json.load(f)

    run = make_runner(args.plant)
    model = identify_for(args.plant, verbose=False)
    print(f"plant {args.plant}, model order {model['A'].shape[0]}\n")

    for preset in args.presets:
        print(f"{preset}:")
        best = {}

        combos = list(itertools.product(QW, WINDOW, SMITH))
        bt, bv = None, float("inf")
        for i, (qw, w, sm) in enumerate(combos, 1):
            v = score(run, lambda qw=qw, w=w, sm=sm: LQGAdaptiveR(
                model, qw=qw, window=w, smith_delay=sm), preset, TUNE_SEEDS)
            if v < bv:
                bt, bv = dict(qw=qw, window=w, smith=sm), v
            if i % 14 == 0:
                print(f"   adaptive {i}/{len(combos)}")
        ev = score(run, lambda: LQGAdaptiveR(model, qw=bt["qw"],
                                             window=bt["window"],
                                             smith_delay=bt["smith"]),
                   preset, EVAL_SEEDS)
        best["adaptive"] = dict(config=bt, tune_ise=round(bv, 4),
                                eval_ise=round(ev, 4))
        print(f"   adaptive best {ev:.4f}  {bt}")

        combos = list(itertools.product(QW, STAY, SMITH))
        bt, bv = None, float("inf")
        for i, (qw, st, sm) in enumerate(combos, 1):
            v = score(run, lambda qw=qw, st=st, sm=sm: LQGIMM(
                model, qw=qw, stay=st, smith_delay=sm), preset, TUNE_SEEDS)
            if v < bv:
                bt, bv = dict(qw=qw, stay=st, smith=sm), v
            if i % 14 == 0:
                print(f"   imm {i}/{len(combos)}")
        ev = score(run, lambda: LQGIMM(model, qw=bt["qw"], stay=bt["stay"],
                                       smith_delay=bt["smith"]),
                   preset, EVAL_SEEDS)
        best["imm"] = dict(config=bt, tune_ise=round(bv, 4),
                           eval_ise=round(ev, 4))
        print(f"   imm best      {ev:.4f}  {bt}")

        data.setdefault(args.plant, {})[preset] = best
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        print(f"   saved\n")

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
