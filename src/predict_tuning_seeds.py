"""How many tuning seeds does THIS condition need? Predict it before tuning.

The seed sweep showed the requirement ranges 16x across conditions: 2 seeds on
clean, 32 on the switching channels. Useful, but it needs you to already know
your condition is hard. This asks whether the requirement can be predicted
from something measurable BEFORE any tuning happens.

The statistical argument. Tuning picks the configuration with the lowest mean
ISE over N seeds. The standard error of that mean is s/sqrt(N), where s is the
across-seed spread. If two configurations differ in true ISE by d, telling them
apart needs s/sqrt(N) to be small against d, so

    N  ~  (z * s / d)^2

s is cheap: run one reference configuration, the textbook default an author
already has, on a handful of seeds and take the standard deviation. No search
required. d is the resolution you care about, expressed as a fraction of the
condition's own ISE scale.

The script reports, per condition:

    s         across-seed spread of the reference configuration
    s/mean    the same, relative, which is the number to predict from
    N_req     what the sweep actually needed (smallest N with |gap| < tol)
    N_pred    what the formula above predicts
    top gap   how close the runner-up configurations really are, which is the
              d the formula is trying to resolve

With five conditions this is an illustration, not an established law. It is
reported with that caveat and tested properly once more conditions are cached.

    python predict_tuning_seeds.py
    python predict_tuning_seeds.py --resolution 0.02

Writes ../results/tuning_seed_prediction.json.
"""
import argparse
import json
import os

import numpy as np

REFERENCE = dict(ctrl="LQG", qw=1e-4, rv=1e-4, smith=0)   # the textbook default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="../results/score_cache.npz")
    ap.add_argument("--index", default="../results/score_cache_index.json")
    ap.add_argument("--sweep", default="../results/tuning_seed_sweep.json")
    ap.add_argument("--tol", type=float, default=0.02,
                    help="|gap| below this counts as converged")
    ap.add_argument("--resolution", type=float, default=0.03,
                    help="d, as a fraction of the condition's oracle ISE")
    ap.add_argument("--z", type=float, default=1.96)
    ap.add_argument("--ref-seeds", type=int, default=10,
                    help="seeds an author would spend measuring s")
    ap.add_argument("--out", default="../results/tuning_seed_prediction.json")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, args.index), encoding="utf-8") as f:
        idx = json.load(f)
    with open(os.path.join(here, args.sweep), encoding="utf-8") as f:
        sweep = json.load(f)
    with np.load(os.path.join(here, args.cache)) as z:
        cache = {k: z[k] for k in z.files}

    configs, n_tune = idx["configs"], len(idx["tune_seeds"])
    try:
        ref = configs.index(REFERENCE)
    except ValueError:
        ref = next(i for i, c in enumerate(configs)
                   if c["ctrl"] == "LQG" and c["smith"] == 0
                   and abs(c["qw"] - 1e-4) < 1e-12 and abs(c["rv"] - 1e-4) < 1e-12)

    sizes = [2, 4, 8, 16, 32, 64]
    out = {}
    hdr = (f"{'condition':<14}{'s':>9}{'s/mean':>9}{'top gap':>10}"
           f"{'N_req':>7}{'N_pred':>8}")
    print(hdr); print("-" * len(hdr))

    for p, grid in cache.items():
        # what an author can measure before tuning: one config, a few seeds
        ref_row = grid[ref, :args.ref_seeds]
        s = float(ref_row.std(ddof=1))
        rel = s / float(ref_row.mean())

        eval_mean = grid[:, n_tune:].mean(axis=1)
        order = np.sort(eval_mean)
        oracle = float(order[0])
        # how far the next distinct configurations sit from the best
        top_gap = float(np.mean(order[1:6]) - oracle)

        d = args.resolution * oracle
        n_pred = int(np.ceil((args.z * s / d) ** 2)) if d > 0 else -1

        sw = sweep.get(p, {})
        n_req = next((N for N in sizes
                      if str(N) in sw and abs(sw[str(N)]["gap"]) < args.tol), None)

        out[p] = dict(s=round(s, 4), rel_s=round(rel, 4),
                      top_gap=round(top_gap, 4), oracle=round(oracle, 4),
                      n_required=n_req, n_predicted=n_pred)
        print(f"{p:<14}{s:>9.4f}{rel:>9.3f}{top_gap:>10.4f}"
              f"{str(n_req):>7}{n_pred:>8}")

    with open(os.path.join(here, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    req = [(v["rel_s"], v["n_required"]) for v in out.values()
           if v["n_required"] is not None]
    if len(req) > 2:
        x = np.array([a for a, _ in req]); y = np.array([b for _, b in req])
        r = float(np.corrcoef(x, np.log2(y))[0, 1])
        print(f"\ncorrelation between relative spread and log2(seeds needed): "
              f"r = {r:+.3f}  (n = {len(req)} conditions)")
        print("n is small. This is an illustration, not an established law.")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
