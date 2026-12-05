"""Reproduce the baseline tuning. This is what a referee will ask for.

Grid searches the Kalman filter's process and measurement noise covariances
per preset, tunes on held-out seeds, reports on the evaluation seeds, and
writes the table that strong_baselines.TUNED was filled from.

    python tune_lqg.py                       # all presets, about 40 minutes
    python tune_lqg.py --presets drift_high

Writes ../results/lqg_tuning.json.
"""
import argparse
import json
import os

import numpy as np

from evaluate import run_episode
from strong_baselines import LQGTuned

try:                              # regime presets live here once patched in
    from noise2 import PRESETS
except ImportError:
    from noise import PRESETS
from sysid import identify

TUNE_SEEDS = range(100, 108)     # never used for reporting
EVAL_SEEDS = range(20)           # same seeds run_all.py scored on
QW = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
RV = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 5.0]
SMITH = [0, 5]


def mean_ise(make, preset, seeds):
    return float(np.mean([run_episode(make(), preset, s)[0]["ise"] for s in seeds]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="*", default=list(PRESETS))
    args = ap.parse_args()

    model = identify(verbose=False)
    out = {}
    print(f"{'preset':<12}{'qw':>9}{'rv':>9}{'smith':>7}{'tuned ISE':>11}")
    print("-" * 48)
    for p in args.presets:
        best = None
        for smith in SMITH:
            for qw in QW:
                for rv in RV:
                    v = mean_ise(lambda: LQGTuned(model, qw=qw, rv=rv,
                                                  smith_delay=smith),
                                 p, TUNE_SEEDS)
                    if np.isfinite(v) and (best is None or v < best[0]):
                        best = (v, qw, rv, smith)
        _, qw, rv, smith = best
        ise = mean_ise(lambda: LQGTuned(model, qw=qw, rv=rv, smith_delay=smith),
                       p, EVAL_SEEDS)
        out[p] = dict(qw=qw, rv=rv, smith=smith, eval_ise=round(ise, 4))
        print(f"{p:<12}{qw:>9.0e}{rv:>9.0e}{smith:>7d}{ise:>11.3f}", flush=True)

    # merge, so tuning one preset never erases the others
    path = "../results/lqg_tuning.json"
    old = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
    old.update(out)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(old, f, indent=1)
    print(f"\nwrote {path} ({len(old)} presets)")


if __name__ == "__main__":
    main()
