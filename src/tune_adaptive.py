"""Per-condition tuning for the adaptive baselines, same protocol as tune_lqg.py.

The Kalman gain depends on the ratio Qw/Rv, not on Rv alone. An adaptive filter
that estimates Rv online therefore needs its Qw chosen for the Rv it will
converge to, not for the Rv the fixed filter was tuned with. Scoring it at the
fixed filter's qw hands it a gain that is wrong by the same ratio this paper is
about, so it gets the same treatment as every other classical baseline: grid
searched on held-out channel seeds 100-107, reported on seeds 0-19.

    python tune_adaptive.py
"""
import itertools
import json
import os

import numpy as np

from sysid import identify
from evaluate import run_episode
from adaptive_baselines import LQGAdaptiveR, LQGIMM
from strong_baselines import TUNED, DEFAULT_TUNING

TUNE_SEEDS = range(100, 108)
EVAL_SEEDS = range(20)
QW = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
SMITH = [0, 5]
WINDOW = [20, 50, 200]
STAY = [0.90, 0.95, 0.99]
BANK = (1e-6, 1e-4, 1e-2, 5e-1)
DIVERGED = 1e3

PRESETS = ["clean", "loss_high", "drift_low", "drift_med", "drift_high",
           "delay_high", "severe", "regime_mixed", "regime_hard"]


def score(ctrl, preset, seeds):
    tot = 0.0
    for s in seeds:
        ctrl.reset()
        ise = run_episode(ctrl, preset, s)[0]["ise"]
        if not np.isfinite(ise) or ise > DIVERGED:
            return DIVERGED
        tot += ise
    return tot / len(seeds)


def main():
    model = identify(verbose=False)
    out = {}
    for p in PRESETS:
        row = {}

        best = (None, float("inf"))
        for qw, w, sm in itertools.product(QW, WINDOW, SMITH):
            c = LQGAdaptiveR(model, qw=qw, rv0=TUNED.get(p, DEFAULT_TUNING)["rv"],
                             window=w, smith_delay=sm)
            v = score(c, p, TUNE_SEEDS)
            if v < best[1]:
                best = (dict(qw=qw, window=w, smith=sm), v)
        cfg = best[0]
        c = LQGAdaptiveR(model, qw=cfg["qw"],
                         rv0=TUNED.get(p, DEFAULT_TUNING)["rv"],
                         window=cfg["window"], smith_delay=cfg["smith"])
        row["adaptive"] = dict(cfg, tune_ise=best[1],
                               eval_ise=score(c, p, EVAL_SEEDS))

        best = (None, float("inf"))
        for qw, stay, sm in itertools.product(QW, STAY, SMITH):
            c = LQGIMM(model, qw=qw, bank=BANK, stay=stay, smith_delay=sm)
            v = score(c, p, TUNE_SEEDS)
            if v < best[1]:
                best = (dict(qw=qw, stay=stay, smith=sm), v)
        cfg = best[0]
        c = LQGIMM(model, qw=cfg["qw"], bank=BANK, stay=cfg["stay"],
                   smith_delay=cfg["smith"])
        row["imm"] = dict(cfg, tune_ise=best[1],
                          eval_ise=score(c, p, EVAL_SEEDS))

        out[p] = row
        a, i = row["adaptive"], row["imm"]
        print(f"{p:<14} adaptive qw={a['qw']:<7g} w={a['window']:<4} "
              f"smith={a['smith']}  ISE {a['eval_ise']:.3f}   |   "
              f"IMM qw={i['qw']:<7g} stay={i['stay']:<5} smith={i['smith']}  "
              f"ISE {i['eval_ise']:.3f}", flush=True)

    path = os.path.join(os.path.dirname(__file__), "..", "results",
                        "adaptive_tuning.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
