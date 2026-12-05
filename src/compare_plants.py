"""Does the tuning-budget finding transfer from the servo to the second plant?

Reads both budget_tuning files and answers the questions the paper actually
makes claims about, rather than inviting a reader to eyeball 210 rows:

  1. How much does the textbook default cost, per plant?
  2. What budget is needed before a baseline is close to its own best?
  3. Where does MORE search produce a WORSE baseline? That anomaly is the
     paper's most surprising claim and it is the one most likely to be a
     property of one plant.
  4. Where does a single pooled configuration beat per-condition tuning?
  5. How much of a lottery is a budget of 1?

Absolute ISE is not compared across plants, since the plants differ. Every
statistic here is within-plant and the two plants are compared on those.

    python compare_plants.py
"""
import argparse
import json
import os

import numpy as np

BUDGETS = ["1", "8", "32", "112", "448"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def first_budget_within(row, tol):
    """Smallest budget whose mean is within tol of this condition's best."""
    best = min(row[b]["mean"] for b in BUDGETS)
    for b in BUDGETS:
        if row[b]["mean"] <= best * (1.0 + tol):
            return int(b)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--servo", default="../results/budget_tuning.json")
    ap.add_argument("--other", default="../results/budget_tuning_twomass.json")
    ap.add_argument("--tol", type=float, default=0.05,
                    help="'close to best' means within this fraction")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    P = {"servo": load(os.path.join(here, args.servo)),
         "twomass": load(os.path.join(here, args.other))}
    conds = list(P["servo"])

    # ---- 1. what the textbook default costs --------------------------------
    print("1. COST OF NOT TUNING  (default / exhaustive, per condition)")
    print(f"{'condition':<14}{'servo':>9}{'twomass':>10}")
    print("-" * 33)
    ratios = {k: [] for k in P}
    for c in conds:
        line = f"{c:<14}"
        for k in P:
            r = P[k][c]["default"]["mean"] / P[k][c]["448"]["mean"]
            ratios[k].append(r)
            line += f"{r:>9.2f}x" if k == "servo" else f"{r:>9.2f}x"
        print(line)
    for k in P:
        v = np.array(ratios[k])
        print(f"  {k:<10} median {np.median(v):.2f}x, max {v.max():.2f}x "
              f"(on {conds[int(np.argmax(v))]})")

    # ---- 2. budget needed to get close to best -----------------------------
    print(f"\n2. BUDGET NEEDED to come within {args.tol:.0%} of that "
          f"condition's best")
    print(f"{'condition':<14}{'servo':>9}{'twomass':>10}")
    print("-" * 33)
    need = {k: [] for k in P}
    for c in conds:
        line = f"{c:<14}"
        for k in P:
            n = first_budget_within(P[k][c], args.tol)
            need[k].append(n)
            line += f"{str(n):>9}" if k == "servo" else f"{str(n):>10}"
        print(line)
    for k in P:
        v = [n for n in need[k] if n]
        print(f"  {k:<10} median {int(np.median(v))}, worst {max(v)}")

    # ---- 3. more search, worse baseline ------------------------------------
    print("\n3. WHERE MORE SEARCH MADE IT WORSE")
    print("   (a larger budget scoring worse than a smaller one, by >1%)")
    print(f"{'condition':<14}{'servo':>28}{'twomass':>28}")
    print("-" * 70)
    counts = {k: 0 for k in P}
    for c in conds:
        cells = {}
        for k in P:
            row, bad = P[k][c], []
            for i in range(len(BUDGETS) - 1):
                lo, hi = BUDGETS[i], BUDGETS[i + 1]
                if row[hi]["mean"] > row[lo]["mean"] * 1.01:
                    bad.append(f"{lo}>{hi}")
            if bad:
                counts[k] += 1
            cells[k] = ",".join(bad) if bad else "-"
        print(f"{c:<14}{cells['servo']:>28}{cells['twomass']:>28}")
    for k in P:
        print(f"  {k:<10} {counts[k]} of {len(conds)} conditions")

    # ---- 3b. the strongest form: exhaustive worse than no tuning -----------
    print("\n3b. EXHAUSTIVE SEARCH WORSE THAN THE TEXTBOOK DEFAULT")
    any_bad = False
    for k in P:
        hits = [c for c in conds
                if P[k][c]["448"]["mean"] > P[k][c]["default"]["mean"]]
        print(f"  {k:<10} {len(hits)} of {len(conds)}"
              + (f": {', '.join(hits)}" if hits else ""))
        any_bad |= bool(hits)
    if not any_bad:
        print("  neither plant. See the note in the summary.")

    # ---- 4. one pooled config vs per-condition tuning ----------------------
    print("\n4. POOLED GLOBAL CONFIG vs PER-CONDITION SEARCH")
    print("   (how often the single global config beats each budget)")
    print(f"{'plant':<10}" + "".join(f"{'b=' + b:>9}" for b in BUDGETS)
          + f"{'vs exhaustive':>15}")
    print("-" * 70)
    for k in P:
        line = f"{k:<10}"
        for b in BUDGETS:
            w = sum(1 for c in conds
                    if P[k][c]["global"]["mean"] < P[k][c][b]["mean"] * 0.99)
            line += f"{w:>9}"
        w448 = sum(1 for c in conds
                   if P[k][c]["global"]["mean"] < P[k][c]["448"]["mean"] * 0.99)
        print(line + f"{w448:>15}")
    print("   counts are conditions out of 15 where global wins by >1%")
    for k in P:
        cfg = P[k][conds[0]]["global"]["config"]
        print(f"   {k:<10} global config: {cfg}")

    # ---- 5. is a budget of 1 a measurement or a lottery? -------------------
    print("\n5. BUDGET OF 1: spread across the 5 draws, relative to its mean")
    print(f"{'plant':<10}{'median sd/mean':>16}{'max sd/mean':>14}"
          f"{'worst condition':>18}")
    print("-" * 58)
    for k in P:
        rel = [P[k][c]["1"]["sd"] / P[k][c]["1"]["mean"] for c in conds]
        i = int(np.argmax(rel))
        print(f"{k:<10}{np.median(rel):>16.2f}{max(rel):>14.2f}"
              f"{conds[i]:>18}")


if __name__ == "__main__":
    main()
