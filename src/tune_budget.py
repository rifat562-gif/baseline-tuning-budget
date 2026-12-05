"""Baseline tuning budget: the core experiment.

tune_lqg.py always searches the full grid. Papers do not. This searches a
*budget* of B configurations per condition and reports what the baseline
achieves at that budget, so the apparent advantage of a learned controller
can be plotted as a function of how hard the baseline was tried.

The configuration space is the joint space of the LQG family:

    controller x q_w x R_v x Smith  =  4 x 7 x 8 x 2  =  448 configurations

A budget of B means B evaluations of that space, each evaluation being the
mean ISE over the eight held-out tuning seeds. Reporting is always on seeds
0-19, which no budget ever tunes on.

Budget levels, chosen to span what published papers actually do:

    default   no search at all. Textbook covariances, reused everywhere.
              This is a filter configured once and never revisited.
    global    the single configuration that is best *averaged over all
              conditions*, then applied to every condition. This is what the
              original ICEEICT baseline was, and where the 31% came from.
    1,8,32    a per-condition budget. Which B configurations you happen to
    112       draw matters at small B, so each is repeated over DRAWS
              independent random draws and the spread is reported.
    448       exhaustive. The best the family can do.

Because small budgets are luck-dependent, the headline quantity is the mean
over draws, and the spread across draws is itself a finding: a field where
everyone spends budget 8 is a field with a lot of variance in its baselines.

    python tune_budget.py                      # all presets, ~2.5 hours
    python tune_budget.py --presets drift_high --draws 3

Writes ../results/budget_tuning.json.
"""
import argparse
import itertools
import json
import os

import numpy as np

from evaluate2 import make_runner, identify_for
from strong_baselines import LQGTuned, LQGBiasAug, LQGGated, DEFAULT_TUNING

try:
    from noise2 import PRESETS
except ImportError:
    from noise import PRESETS

# The plant is chosen by --plant and bound here before any scoring. The servo
# path through make_runner is verified bit-identical to evaluate.run_episode
# (evaluate2.py checks it on every run), so routing both plants through one
# runner leaves the servo results unchanged and avoids a second copy of the
# scoring loop that could drift away from this one.
run_episode = make_runner("servo")

TUNE_SEEDS = range(100, 108)
EVAL_SEEDS = range(20)

QW = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
RV = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0]
SMITH = [0, 5]

# the four members of the family that share (qw, rv, smith)
FAMILY = {
    "LQG": lambda m, qw, rv, sm: LQGTuned(m, qw=qw, rv=rv, smith_delay=0),
    "LQG+Smith": lambda m, qw, rv, sm: LQGTuned(m, qw=qw, rv=rv, smith_delay=sm),
    "LQG bias-aug": lambda m, qw, rv, sm: LQGBiasAug(m, qw=qw, rv=rv, smith_delay=sm),
    "LQG gated": lambda m, qw, rv, sm: LQGGated(m, qw=qw, rv=rv, smith_delay=sm),
}

BUDGETS = [1, 8, 32, 112, 448]
DIVERGED = 1e3


def all_configs():
    """The full 448-point joint space, in a fixed order."""
    return [dict(ctrl=c, qw=qw, rv=rv, smith=sm)
            for c, qw, rv, sm in itertools.product(FAMILY, QW, RV, SMITH)]


def build(model, cfg):
    return FAMILY[cfg["ctrl"]](model, cfg["qw"], cfg["rv"], cfg["smith"])


def score(model, cfg, preset, seeds):
    """Mean ISE, with divergence treated as a large finite loss."""
    c = build(model, cfg)
    tot = 0.0
    for s in seeds:
        c.reset()
        ise = run_episode(c, preset, s)[0]["ise"]
        if not np.isfinite(ise) or ise > DIVERGED:
            return DIVERGED
        tot += ise
    return tot / len(seeds)


def search(model, preset, configs, seeds=TUNE_SEEDS):
    """Best configuration in `configs`, judged on the tuning seeds."""
    best, best_v = None, float("inf")
    for cfg in configs:
        v = score(model, cfg, preset, seeds)
        if v < best_v:
            best, best_v = cfg, v
    return best, best_v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="*", default=list(PRESETS))
    ap.add_argument("--draws", type=int, default=5,
                    help="independent random draws per non-exhaustive budget")
    ap.add_argument("--seed", type=int, default=0, help="draw RNG seed")
    ap.add_argument("--plant", default="servo", choices=["servo", "twomass"])
    ap.add_argument("--out", default=None,
                    help="default: budget_tuning.json, or "
                         "budget_tuning_<plant>.json for a second plant")
    args = ap.parse_args()
    if args.out is None:
        args.out = ("../results/budget_tuning.json" if args.plant == "servo"
                    else f"../results/budget_tuning_{args.plant}.json")

    global run_episode
    run_episode = make_runner(args.plant)
    model = identify_for(args.plant, verbose=False)
    print(f"plant: {args.plant}, model order {model['A'].shape[0]}")
    space = all_configs()
    rng = np.random.default_rng(args.seed)
    out = {}

    # ---- budget "default": textbook covariances, no search ------------------
    d = DEFAULT_TUNING
    default_cfg = dict(ctrl="LQG", qw=d["qw"], rv=d["rv"], smith=d["smith"])

    # ---- budget "global": one config for every condition --------------------
    # Chosen by averaging the tuning objective across all presets, then reused.
    print("searching the global configuration (one setting for all conditions)")
    glob, glob_v = None, float("inf")
    for cfg in space:
        v = float(np.mean([score(model, cfg, p, TUNE_SEEDS) for p in args.presets]))
        if v < glob_v:
            glob, glob_v = cfg, v
    print(f"  global: {glob}  pooled tuning ISE {glob_v:.4f}\n")

    hdr = f"{'preset':<14}{'budget':>9}{'eval ISE':>11}{'sd over draws':>15}  best config"
    print(hdr); print("-" * len(hdr))

    for p in args.presets:
        row = {}

        for name, cfg in (("default", default_cfg), ("global", glob)):
            ise = score(model, cfg, p, EVAL_SEEDS)
            row[name] = dict(mean=round(ise, 4), sd=0.0, draws=1, config=cfg)
            print(f"{p:<14}{name:>9}{ise:>11.4f}{'':>15}  {cfg}")

        for B in BUDGETS:
            if B >= len(space):
                best, _ = search(model, p, space)
                ise = score(model, best, p, EVAL_SEEDS)
                row[str(B)] = dict(mean=round(ise, 4), sd=0.0, draws=1,
                                   config=best, exhaustive=True)
                print(f"{p:<14}{B:>9}{ise:>11.4f}{'':>15}  {best}")
                continue

            vals, cfgs = [], []
            for _ in range(args.draws):
                idx = rng.choice(len(space), size=B, replace=False)
                best, _ = search(model, p, [space[i] for i in idx])
                vals.append(score(model, best, p, EVAL_SEEDS))
                cfgs.append(best)
            m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[str(B)] = dict(mean=round(m, 4), sd=round(sd, 4),
                               draws=args.draws,
                               per_draw=[round(v, 4) for v in vals],
                               config=cfgs[int(np.argmin(vals))])
            print(f"{p:<14}{B:>9}{m:>11.4f}{sd:>15.4f}  {cfgs[int(np.argmin(vals))]}")

        out[p] = row
        path = os.path.join(os.path.dirname(__file__), args.out)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)

    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
