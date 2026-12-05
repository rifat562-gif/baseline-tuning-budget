"""Score every baseline configuration on every seed, once, and cache it.

The budget study showed that searching harder can make the baseline WORSE on
held-out seeds: exhaustive search lost to a smaller budget on 7 of 15
conditions, and on regime_hard it lost to doing no tuning at all. The
suspected cause is that 448 configurations are being fitted against only 8
tuning seeds.

Testing that means re-tuning at several tuning-set sizes, which naively costs
a full re-run per size. It does not have to. A configuration's ISE on a given
(preset, seed) does not depend on what else was searched or on how the tuning
set was drawn. So score each (preset, config, seed) ONCE into a cache, and
every question about tuning protocol afterwards is a lookup:

    how many tuning seeds are enough?        subset the tuning axis
    what does budget B buy?                  subset the config axis
    how much is tuning-seed overfitting?     tuning mean vs eval mean
    does the answer depend on which seeds?   resample the tuning axis

Cost: 448 configs x (TUNE + EVAL) seeds per preset, about 67 minutes per
preset at the measured 0.107 s per episode. Resumable: finished presets are
skipped on restart, so this can be run overnight in pieces.

    python score_cache.py                                 # all presets
    python score_cache.py --presets regime_hard severe    # the overfitters
    python score_cache.py --tune-seeds 64                 # bigger tuning pool

Writes ../results/score_cache.npz plus a sidecar index of the config order.
"""
import argparse
import json
import os
import time

import numpy as np

from evaluate2 import make_runner, identify_for
from tune_budget import all_configs, build
try:
    from noise2 import PRESETS
except ImportError:
    from noise import PRESETS

EVAL_SEEDS = list(range(20))          # unchanged: what everything reports on
DIVERGED = 1e3
OUT = "../results/score_cache.npz"
IDX = "../results/score_cache_index.json"

# Bound before scoring, by --plant. A second plant writes its own cache files:
# the servo cache costs hours per condition and must never be overwritten by a
# run against a different plant, which would be indistinguishable afterwards.
run_episode = make_runner("servo")


def episode_ise(ctrl, preset, seed):
    ctrl.reset()
    ise = run_episode(ctrl, preset, seed)[0]["ise"]
    return DIVERGED if (not np.isfinite(ise) or ise > DIVERGED) else float(ise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="*", default=list(PRESETS))
    ap.add_argument("--tune-seeds", type=int, default=64,
                    help="size of the tuning seed pool, drawn from 100 upward")
    ap.add_argument("--plant", default="servo", choices=["servo", "twomass"])
    ap.add_argument("--out", default=None,
                    help="default: score_cache.npz, or "
                         "score_cache_<plant>.npz for a second plant")
    args = ap.parse_args()
    if args.out is None:
        args.out = (OUT if args.plant == "servo"
                    else f"../results/score_cache_{args.plant}.npz")
    idx = (IDX if args.plant == "servo"
           else f"../results/score_cache_{args.plant}_index.json")

    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, args.out)
    idx_path = os.path.join(here, idx)

    global run_episode
    run_episode = make_runner(args.plant)

    tune_seeds = list(range(100, 100 + args.tune_seeds))
    seeds = tune_seeds + EVAL_SEEDS          # tuning pool first, then eval
    space = all_configs()
    model = identify_for(args.plant, verbose=False)
    print(f"plant: {args.plant}, model order {model['A'].shape[0]}, "
          f"writing {args.out}")

    cache = {}
    if os.path.exists(out_path):             # resume
        with np.load(out_path) as z:
            cache = {k: z[k] for k in z.files}
        print(f"resuming, {len(cache)} preset(s) already cached\n")

    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump({"configs": space, "tune_seeds": tune_seeds,
                   "eval_seeds": EVAL_SEEDS,
                   "layout": "rows = configs in this order, "
                             "cols = tune_seeds then eval_seeds"}, f, indent=1)

    for p in args.presets:
        if p in cache:
            print(f"{p:<14} cached, skipping")
            continue
        t0 = time.time()
        grid = np.empty((len(space), len(seeds)), dtype=np.float32)
        for i, cfg in enumerate(space):
            ctrl = build(model, cfg)
            for j, s in enumerate(seeds):
                grid[i, j] = episode_ise(ctrl, p, s)
            if (i + 1) % 56 == 0:
                el = time.time() - t0
                print(f"  {p:<14} {i+1:>4}/{len(space)} configs "
                      f"({el/60:.1f} min, eta {el/(i+1)*(len(space)-i-1)/60:.1f} min)",
                      flush=True)
        cache[p] = grid
        np.savez_compressed(out_path, **cache)
        print(f"{p:<14} done in {(time.time()-t0)/60:.1f} min, saved\n", flush=True)

    print(f"wrote {args.out} and {idx}")
    print(f"shape per preset: {len(space)} configs x {len(seeds)} seeds "
          f"({args.tune_seeds} tuning + {len(EVAL_SEEDS)} eval)")


if __name__ == "__main__":
    main()
