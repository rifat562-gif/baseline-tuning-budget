"""After tuning, check the configuration you selected before you trust it.

Every selection failure in this study has the same shape. Search returns a
configuration whose MEAN over the tuning seeds is the best of all 448, and
which has an intermittent failure the tuning seeds happened to miss. On
servo regime_hard the winner is a gated filter scoring 0.335 on the eight
tuning seeds, the best of the whole family, and 0.903 on held-out seeds,
261st of 448. Across the fifty-six tuning seeds it did not see, that same
configuration averages 0.729 and reaches 6.31 on its worst.

A mean cannot see an intermittent failure. A maximum can. So the check is:
score the selected configuration, alone, on K fresh seeds, and compare its
WORST to its tuning mean.

    ratio = max over K fresh seeds / mean over the tuning seeds

Validated here by replaying selection on resampled tuning sets. On the plant
where selection fails, a ratio above 5 is right 93 per cent of the time; on
the plant where it does not fail, the test almost never fires. It is a
one-sided warning and not a clearance: at that threshold it catches about a
quarter of bad selections, and about a third at a threshold of 4. A low
ratio means this particular failure mode was not detected, not that the
selection is sound.

Cost is K episodes for one configuration, against the 448 x 8 the search
already spent.

    python check_selection.py
    python check_selection.py --k 16 --threshold 4

Writes ../results/selection_check.json.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLANTS = [("servo", "score_cache.npz", "score_cache_index.json"),
          ("twomass", "score_cache_twomass.npz", "score_cache_twomass_index.json")]
DISPLAY = {"drift_low": "noise_low", "drift_med": "noise_med",
           "drift_high": "noise_high", "regime_drift": "regime_noise"}


def replay_check(tune, ev, n_tune, k, draws, rng):
    """Select on n_tune seeds, then check the winner on k disjoint seeds."""
    n_pool = tune.shape[1]
    oracle = float(ev.min())
    ratio = np.empty(draws)
    excess = np.empty(draws)
    for t in range(draws):
        perm = rng.permutation(n_pool)
        ts, ks = perm[:n_tune], perm[n_tune:n_tune + k]
        m = tune[:, ts].mean(axis=1)
        p = int(m.argmin())
        ratio[t] = tune[p, ks].max() / m[p]
        excess[t] = ev[p] / oracle
    return ratio, excess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=32, help="fresh seeds for the check")
    ap.add_argument("--tune-seeds", type=int, default=8)
    ap.add_argument("--threshold", type=float, nargs="+", default=[3, 4, 5])
    ap.add_argument("--bad", type=float, default=1.10,
                    help="a selection is bad if its eval exceeds this x oracle")
    ap.add_argument("--draws", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="../results/selection_check.json")
    args = ap.parse_args()

    out, pooled = {}, {}
    print(f"{'plant':<9}{'condition':<14}{'P(bad pick)':>12}{'median ratio':>14}")
    print("-" * 49)
    for plant, cache, index in PLANTS:
        with open(os.path.join(HERE, "../results", index), encoding="utf-8") as f:
            n_pool = len(json.load(f)["tune_seeds"])
        R, B = [], []
        out[plant] = {}
        with np.load(os.path.join(HERE, "../results", cache)) as z:
            for cond in z.files:
                g = z[cond].astype(np.float64)
                tune, ev = g[:, :n_pool], g[:, n_pool:].mean(axis=1)
                rng = np.random.default_rng(args.seed)
                ratio, excess = replay_check(tune, ev, args.tune_seeds,
                                             args.k, args.draws, rng)
                bad = excess > args.bad
                name = DISPLAY.get(cond, cond)
                out[plant][name] = dict(p_bad=float(bad.mean()),
                                        median_ratio=float(np.median(ratio)))
                R.append(ratio); B.append(bad)
                print(f"{plant:<9}{name:<14}{bad.mean():>12.3f}"
                      f"{np.median(ratio):>14.2f}")
        pooled[plant] = (np.concatenate(R), np.concatenate(B))

    print(f"\nthe check, by plant (bad = eval worse than "
          f"{args.bad:.2f} x the best achievable)")
    print(f"{'plant':<9}{'thresh':>7}{'fires':>8}{'detection':>11}"
          f"{'false alarm':>13}{'precision':>11}")
    for plant, (R, B) in pooled.items():
        for th in args.threshold:
            f = R > th
            det = (f & B).sum() / max(B.sum(), 1)
            fa = (f & ~B).sum() / max((~B).sum(), 1)
            pr = (f & B).sum() / max(f.sum(), 1)
            out[plant].setdefault("check", {})[str(th)] = dict(
                fires=float(f.mean()), detection=float(det),
                false_alarm=float(fa), precision=float(pr),
                base_rate=float(B.mean()))
            print(f"{plant:<9}{th:>7.0f}{f.mean():>8.3f}{det:>11.3f}"
                  f"{fa:>13.3f}{pr:>11.3f}")
    with open(os.path.join(HERE, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}")
    print("Precision on the two-mass plant is meaningless: fewer than one "
          "selection in a thousand\nis bad there, so there is nothing to "
          "detect. What matters is that the check rarely fires.")


if __name__ == "__main__":
    main()
