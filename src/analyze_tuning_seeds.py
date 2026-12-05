"""How many tuning seeds does a fair baseline need?

Reads score_cache.npz and answers, without running a single new episode:

  1. At tuning-set size N, how good is the selected configuration on the
     held-out evaluation seeds?
  2. How large is the generalisation gap, meaning the tuning-set ISE of the
     selected configuration minus its evaluation ISE? A large negative gap is
     overfitting: it looked good on the tuning seeds and is not.
  3. How much does the answer depend on WHICH N seeds you drew? Resampling the
     tuning pool gives the spread, which is the quantity a practitioner needs:
     "tune on N seeds and your baseline is this good, give or take this much."

The budget study found exhaustive search losing to smaller budgets on 7 of 15
conditions with 8 tuning seeds. If that is overfitting, the gap shrinks and the
anomaly disappears as N grows. If it persists at N = 64, the cause is something
else and the finding needs a different explanation.

    python analyze_tuning_seeds.py
    python analyze_tuning_seeds.py --budget 32    # subset the config axis too

Writes ../results/tuning_seed_sweep.json.
"""
import argparse
import json
import os

import numpy as np

OUT = "../results/tuning_seed_sweep.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="servo", choices=["servo", "twomass"],
                    help="picks the matching cache and output file")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--index", default=None)
    ap.add_argument("--sizes", type=int, nargs="*",
                    default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--budget", type=int, default=0,
                    help="configs searched; 0 = all of them (exhaustive)")
    ap.add_argument("--resamples", type=int, default=20,
                    help="independent draws of the tuning set per size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = "" if args.plant == "servo" else f"_{args.plant}"
    if args.cache is None:
        args.cache = f"../results/score_cache{tag}.npz"
    if args.index is None:
        args.index = f"../results/score_cache{tag}_index.json"
    if args.out is None:
        args.out = (OUT if args.plant == "servo"
                    else f"../results/tuning_seed_sweep{tag}.json")

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, args.index), encoding="utf-8") as f:
        idx = json.load(f)
    n_tune = len(idx["tune_seeds"])
    with np.load(os.path.join(here, args.cache)) as z:
        cache = {k: z[k] for k in z.files}

    rng = np.random.default_rng(args.seed)
    out = {}

    hdr = (f"{'condition':<14}{'N':>4}{'eval ISE':>11}{'sd':>9}"
           f"{'gap':>9}{'worst draw':>12}")
    print(hdr)
    print("-" * len(hdr))

    for p, grid in cache.items():
        tune_all, eval_all = grid[:, :n_tune], grid[:, n_tune:]
        eval_mean = eval_all.mean(axis=1)                 # per config
        row = {}
        for N in args.sizes:
            if N > n_tune:
                continue
            picks, gaps = [], []
            for _ in range(args.resamples):
                cols = rng.choice(n_tune, size=N, replace=False)
                pool = (rng.choice(len(grid), size=args.budget, replace=False)
                        if args.budget else np.arange(len(grid)))
                t = tune_all[np.ix_(pool, cols)].mean(axis=1)
                best = pool[int(np.argmin(t))]
                picks.append(float(eval_mean[best]))
                gaps.append(float(tune_all[best, cols].mean() - eval_mean[best]))
            m, sd = float(np.mean(picks)), float(np.std(picks, ddof=1))
            row[str(N)] = dict(eval_mean=round(m, 4), eval_sd=round(sd, 4),
                               gap=round(float(np.mean(gaps)), 4),
                               worst=round(float(np.max(picks)), 4))
            print(f"{p:<14}{N:>4}{m:>11.4f}{sd:>9.4f}"
                  f"{np.mean(gaps):>+9.4f}{np.max(picks):>12.4f}")
        # the oracle: best achievable on the eval seeds, the floor to compare to
        row["oracle"] = round(float(eval_mean.min()), 4)
        print(f"{p:<14}{'orc':>4}{eval_mean.min():>11.4f}"
              f"{'':>9}{'':>9}{'':>12}   best any config achieves\n")
        out[p] = row

    with open(os.path.join(here, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
