"""How often does a larger search return a worse baseline than a small one?

Table II reports one run of the protocol: one fixed set of eight tuning
seeds, one outcome per budget. That is what an author gets, but it is a
single draw, and the whole argument of this paper is that eight seeds is
few. So a single run cannot distinguish "searching harder is worse" from
"this particular draw of eight seeds was unlucky".

This script separates the two. The score caches hold every configuration
scored on every seed, so the protocol can be replayed thousands of times
without rerunning anything. Each replay draws eight tuning seeds, selects
the best of eight configurations and the best of all 448 ON THE SAME SEEDS,
and scores both on the twenty held-out evaluation seeds. The paired
difference is what an author would have gained or lost by searching harder
on the seeds they happened to draw.

Reports per plant and condition:

    P(worse)      fraction of draws where the 448-search lost
    P(worse 1%)   fraction where it lost by more than 1 per cent
    median        median gain from searching harder, per cent
    p05           5th percentile of that gain, the bad-luck case
    protocol      where the actual protocol run sits in this distribution

    python search_risk.py
    python search_risk.py --draws 10000 --tune-seeds 16

Writes ../results/search_risk.json. Reads the caches only, runs in about a
minute, and trains or simulates nothing.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLANTS = [("servo", "score_cache.npz", "score_cache_index.json"),
          ("twomass", "score_cache_twomass.npz", "score_cache_twomass_index.json")]
# Same mapping as make_tables.py: the cache keys are historical and wrong.
DISPLAY = {"drift_low": "noise_low", "drift_med": "noise_med",
           "drift_high": "noise_high", "regime_drift": "regime_noise"}


def replay(tune, ev, n_small, n_big, n_seeds, draws, rng):
    """Paired gain, in per cent, from searching n_big instead of n_small."""
    n_cfg, n_pool = tune.shape
    gain = np.empty(draws)
    for t in range(draws):
        seeds = rng.choice(n_pool, n_seeds, replace=False)
        means = tune[:, seeds].mean(axis=1)
        small = rng.choice(n_cfg, n_small, replace=False)
        e_small = ev[small[means[small].argmin()]]
        big = (np.arange(n_cfg) if n_big >= n_cfg
               else rng.choice(n_cfg, n_big, replace=False))
        e_big = ev[big[means[big].argmin()]]
        gain[t] = (e_small - e_big) / e_small * 100.0
    return gain


def protocol_gain(tune, ev, n_small, n_big, n_seeds, rng, draws=2000):
    """The same quantity for the protocol's own fixed tuning seeds.

    The configuration subset is still random, because the protocol drew one,
    so this holds the seeds fixed and varies only the subset. Reported as a
    median, like the replay distribution, so the two are comparable; a mean
    of per-draw ratios is dominated by the draws where the small search
    happened to land on a good configuration.
    """
    n_cfg = tune.shape[0]
    means = tune[:, :n_seeds].mean(axis=1)
    e_big = ev[means.argmin()] if n_big >= n_cfg else None
    vals = np.empty(draws)
    for t in range(draws):
        small = rng.choice(n_cfg, n_small, replace=False)
        e_small = ev[small[means[small].argmin()]]
        vals[t] = (e_small - e_big) / e_small * 100.0
    return float(np.median(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--tune-seeds", type=int, default=8,
                    help="tuning-set size; 8 is the protocol's")
    ap.add_argument("--small", type=int, nargs="+", default=[8, 32, 112],
                    help="smaller budgets to compare against, one column each")
    ap.add_argument("--big", type=int, default=448)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="../results/search_risk.json")
    args = ap.parse_args()

    out = {}
    hdr = (f"{'plant':<9}{'condition':<14}"
           + "".join(f"{'P(<' + str(m) + ')':>9}" for m in args.small)
           + "".join(f"{'p05/' + str(m):>10}" for m in args.small)
           + f"{'protocol':>10}")
    print(hdr)
    print("-" * len(hdr))
    for plant, cache, index in PLANTS:
        with open(os.path.join(HERE, "../results", index), encoding="utf-8") as f:
            idx = json.load(f)
        n_pool = len(idx["tune_seeds"])
        with np.load(os.path.join(HERE, "../results", cache)) as z:
            out[plant] = {}
            for cond in z.files:
                g = z[cond].astype(np.float64)
                tune, ev = g[:, :n_pool], g[:, n_pool:].mean(axis=1)
                name = DISPLAY.get(cond, cond)
                rec, cols = {}, {}
                for m in args.small:
                    rng = np.random.default_rng(args.seed)
                    gain = replay(tune, ev, m, args.big,
                                  args.tune_seeds, args.draws, rng)
                    cols[m] = dict(
                        p_worse=float((gain < 0).mean()),
                        p_worse_1pct=float((gain < -1).mean()),
                        median=float(np.median(gain)),
                        p05=float(np.percentile(gain, 5)))
                    if m == args.small[0]:
                        prot = protocol_gain(tune, ev, m, args.big,
                                             args.tune_seeds, rng)
                        # Where the protocol's own run sits in the replay.
                        cols[m]["protocol"] = prot
                        cols[m]["protocol_percentile"] = float(
                            (gain < prot).mean() * 100)
                rec["vs"] = cols
                # Worst case over the smaller budgets, which is what the
                # text quotes: an author picks one of them, not the best.
                rec["p_worse_1pct_max"] = max(c["p_worse_1pct"]
                                              for c in cols.values())
                rec["p05_min"] = min(c["p05"] for c in cols.values())
                out[plant][name] = rec
                first = cols[args.small[0]]
                print(f"{plant:<9}{name:<14}"
                      + "".join(f"{cols[m]['p_worse_1pct']:>9.3f}"
                                for m in args.small)
                      + "".join(f"{cols[m]['p05']:>10.2f}" for m in args.small)
                      + f"{first['protocol']:>9.2f}%")
    with open(os.path.join(HERE, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}")
    print("Negative numbers mean the larger search returned a worse baseline.")


if __name__ == "__main__":
    main()
