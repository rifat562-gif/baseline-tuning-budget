"""How many tuning seeds does each condition need, on each plant?

This is the measurement that explains why the budget findings differ between
the two plants. tune_budget.py tunes on 8 seeds. Where a condition needs more
than 8, searching a large configuration space overfits those 8 seeds and a
bigger budget produces a worse baseline. Where it needs fewer, no amount of
searching can overfit.

Both sides come from independent score caches, so this does not reuse the
budget outcomes it is explaining.

One caveat that matters for reading the numbers. "oracle" is the minimum, over
448 configurations, of a mean taken on only 20 evaluation seeds. The minimum of
many noisy estimates is biased low, so the oracle flatters itself and every
"excess over oracle" here is an overestimate of the true shortfall. The
comparison between plants is still fair, because both are biased the same way.

    python compare_seeds.py
"""
import argparse
import json
import os

import numpy as np

SIZES = ["2", "4", "8", "16", "32", "64"]
TUNE_BUDGET_SEEDS = "8"          # what tune_budget.py actually uses


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def required(row, tol):
    for n in SIZES:
        if abs(row[n]["gap"]) < tol:
            return int(n)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--servo", default="../results/tuning_seed_sweep.json")
    ap.add_argument("--other", default="../results/tuning_seed_sweep_twomass.json")
    ap.add_argument("--tol", type=float, default=0.02)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    S = load(os.path.join(here, args.servo))
    T = load(os.path.join(here, args.other))
    shared = [c for c in S if c in T]

    print(f"SEEDS REQUIRED  (smallest N with |gap| < {args.tol})")
    print(f"{'condition':<14}{'servo':>8}{'two-mass':>11}{'ratio':>9}")
    print("-" * 42)
    for c in shared:
        a, b = required(S[c], args.tol), required(T[c], args.tol)
        r = f"{a/b:.0f}x" if (a and b and b) else "-"
        print(f"{c:<14}{str(a):>8}{str(b):>11}{r:>9}")

    print(f"\nWHAT TUNING ON {TUNE_BUDGET_SEEDS} SEEDS COSTS YOU")
    print("   excess over that condition's oracle, and the worst of 20 draws")
    print(f"{'condition':<14}{'servo mean':>12}{'servo worst':>13}"
          f"{'2-mass mean':>13}{'2-mass worst':>14}")
    print("-" * 66)
    for c in shared:
        out = f"{c:<14}"
        for D in (S, T):
            r, orc = D[c][TUNE_BUDGET_SEEDS], D[c]["oracle"]
            out += f"{100*(r['eval_mean']/orc - 1):>11.1f}%"
            out += f"{100*(r['worst']/orc - 1):>12.1f}%"
        print(out)

    print("\nDOES ADDING SEEDS EVER MAKE THE RESULT WORSE?")
    print("   (eval ISE at the larger N above the best seen at a smaller N)")
    for name, D in (("servo", S), ("two-mass", T)):
        bad = []
        for c in shared:
            best_small = min(D[c][n]["eval_mean"] for n in SIZES[:-1])
            if D[c]["64"]["eval_mean"] > best_small * 1.005:
                bad.append(f"{c} ({best_small:.4f} -> {D[c]['64']['eval_mean']:.4f})")
        print(f"  {name:<9} {len(bad)} of {len(shared)}"
              + (": " + "; ".join(bad) if bad else ""))

    print("\nSUMMARY")
    rs = [required(S[c], args.tol) for c in shared]
    rt = [required(T[c], args.tol) for c in shared]
    print(f"  servo    needs median {int(np.median([x for x in rs if x]))} "
          f"seeds, worst {max(x for x in rs if x)}")
    print(f"  two-mass needs median {int(np.median([x for x in rt if x]))} "
          f"seeds, worst {max(x for x in rt if x)}")
    over = [c for c, x in zip(shared, rs) if x and x > int(TUNE_BUDGET_SEEDS)]
    overt = [c for c, x in zip(shared, rt) if x and x > int(TUNE_BUDGET_SEEDS)]
    print(f"  conditions needing MORE than the {TUNE_BUDGET_SEEDS} seeds "
          f"tune_budget uses:")
    print(f"    servo    {len(over)} of {len(shared)}  {', '.join(over)}")
    print(f"    two-mass {len(overt)} of {len(shared)}  "
          f"{', '.join(overt) if overt else '(none)'}")


if __name__ == "__main__":
    main()
