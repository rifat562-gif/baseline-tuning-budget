"""Does the budget result survive a different regulator?

The paper holds the LQR weights fixed at q=5e3, r=1e-2 across every condition
and both plants, and says so: holding the regulator fixed isolates the
estimator, which is where corrupted feedback acts. A reviewer can turn that
against the paper. We argue that baseline tuning effort decides the reported
result, and then tune only the Kalman filter. Worse, Section 3.1 admits the
fixed weights make the unconstrained optimal input peak near 600 units
against a 12 V limit, so the family saturates by construction.

This script answers that objection with measurement rather than argument. It
re-runs the whole budget protocol at several control weights r and asks two
questions:

    1. Does a different r give a materially better baseline?
       If yes, the paper's "best obtainable baseline" is too weak and every
       policy-vs-baseline number is too kind to the policy.

    2. Does exhaustive search still lose to a smaller budget at every r?
       If yes, the central result is a property of selection under noise,
       not an artefact of one unlucky regulator.

It also measures saturation directly, for the default and best-obtainable
configurations, so "saturates by construction" becomes a number instead of
an assertion.

Cost. 448 configs x 28 seeds per (preset, r). At the measured 0.107 s per
episode that is about 22 min per (preset, r). The default below is 3 presets
x 2 new r values, so roughly 2.2 hours, and r=1e-2 is read from the existing
score cache rather than rescored. Resumable: finished (preset, r) pairs are
skipped on restart.

    python regulator_sweep.py                      # defaults, servo
    python regulator_sweep.py --r-values 0.1 1.0
    python regulator_sweep.py --presets regime_hard

Writes ../results/regulator_sweep.json and ../results/regulator_cache.npz.
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

from evaluate2 import make_runner, identify_for
from tune_budget import QW, RV, SMITH, DIVERGED
from strong_baselines import LQGTuned, LQGBiasAug, LQGGated

try:
    from noise2 import PRESETS
except ImportError:
    from noise import PRESETS

TUNE_SEEDS = list(range(100, 108))     # the 8 the protocol actually uses
EVAL_SEEDS = list(range(20))
BUDGETS = [1, 8, 32, 112, 448]
# 4000, not the 5 the main budget experiment used. The smaller-budget
# figures are means over random draws of the configuration set, and five
# draws of a high-variance quantity is exactly the error this paper is
# about. Resampling the cached grid is free, so there is no reason to be
# imprecise here. This matches the resampling count in the probability
# analysis, so the two are read on the same footing.
DRAWS = 4000
BASELINE_R = 1e-2                      # what the paper uses throughout
DEFAULT_CFG = dict(ctrl="LQG", qw=1e-4, rv=1e-4, smith=0)   # textbook setting

CACHE = "../results/regulator_cache.npz"
OUT = "../results/regulator_sweep.json"
SCORE_CACHE = "../results/score_cache.npz"
SCORE_IDX = "../results/score_cache_index.json"

run_episode = None                     # bound in main, by --plant


# The family, with r exposed. tune_budget.FAMILY hard-codes the default r,
# which is exactly the thing under test here, so it cannot be reused.
FAMILY_R = {
    "LQG":          lambda m, qw, rv, sm, r: LQGTuned(m, qw=qw, rv=rv, smith_delay=0,  r=r),
    "LQG+Smith":    lambda m, qw, rv, sm, r: LQGTuned(m, qw=qw, rv=rv, smith_delay=sm, r=r),
    "LQG bias-aug": lambda m, qw, rv, sm, r: LQGBiasAug(m, qw=qw, rv=rv, smith_delay=sm, r=r),
    "LQG gated":    lambda m, qw, rv, sm, r: LQGGated(m, qw=qw, rv=rv, smith_delay=sm, r=r),
}


def all_configs():
    """Identical order to tune_budget.all_configs(), so rows line up."""
    return [dict(ctrl=c, qw=qw, rv=rv, smith=sm)
            for c, qw, rv, sm in itertools.product(FAMILY_R, QW, RV, SMITH)]


def build_r(model, cfg, r):
    return FAMILY_R[cfg["ctrl"]](model, cfg["qw"], cfg["rv"], cfg["smith"], r)


U_LIMIT = 12.0          # V_MAX on the servo, F_MAX on the two-mass plant


def episode(ctrl, preset, seed):
    """(ise, saturated_steps), divergence as a large finite loss.

    Do not use metrics()["saturation_steps"]. Every controller in this family
    calls saturate() before returning u, so the plant receives a command that
    is already inside the limit and its own flag, abs(v_cmd) > V_MAX, can
    never fire. That field is identically zero for this family on both
    plants. Count instead the steps where the applied input sits on the rail,
    which is what saturation means here.
    """
    ctrl.reset()
    m, _, us = run_episode(ctrl, preset, seed)
    sat = int(np.sum(np.abs(np.asarray(us)) >= U_LIMIT - 1e-9))
    ise = m["ise"]
    if not np.isfinite(ise) or ise > DIVERGED:
        return DIVERGED, sat
    return float(ise), sat


def score_grid(model, preset, r, space, log_every=56):
    """(448, 28) of ISE: 8 tuning seeds then 20 evaluation seeds."""
    seeds = TUNE_SEEDS + EVAL_SEEDS
    grid = np.empty((len(space), len(seeds)), dtype=np.float32)
    t0 = time.time()
    for i, cfg in enumerate(space):
        ctrl = build_r(model, cfg, r)
        for j, s in enumerate(seeds):
            grid[i, j] = episode(ctrl, preset, s)[0]
        if (i + 1) % log_every == 0:
            el = time.time() - t0
            eta = el / (i + 1) * (len(space) - i - 1) / 60
            print(f"    {i+1:>4}/{len(space)} configs "
                  f"({el/60:.1f} min, eta {eta:.1f} min)", flush=True)
    return grid


def from_score_cache(preset, here):
    """The r=1e-2 grid, sliced out of the existing cache instead of rescored.

    The cache stores 64 tuning seeds then 20 evaluation seeds. The protocol
    uses the first 8 tuning seeds, so take columns 0:8 and the eval block.
    Returns None if the cache or this preset is missing, and the caller
    rescores.
    """
    cpath = os.path.join(here, SCORE_CACHE)
    ipath = os.path.join(here, SCORE_IDX)
    if not (os.path.exists(cpath) and os.path.exists(ipath)):
        return None
    with open(ipath, encoding="utf-8") as f:
        idx = json.load(f)
    n_tune = len(idx["tune_seeds"])
    if idx["tune_seeds"][:8] != TUNE_SEEDS or idx["eval_seeds"] != EVAL_SEEDS:
        return None
    with np.load(cpath) as z:
        if preset not in z.files:
            return None
        g = z[preset]
    if g.shape[1] != n_tune + len(EVAL_SEEDS):
        return None
    return np.hstack([g[:, :8], g[:, n_tune:]]).astype(np.float32)


def protocol(grid, rng):
    """Replay the budget protocol on one (448, 28) grid.

    Returns the evaluation score the author would report at each budget, the
    best obtainable over all 448, and the exhaustive result, all on the same
    8 tuning seeds the paper uses.
    """
    tune = grid[:, :len(TUNE_SEEDS)].mean(axis=1)
    ev = grid[:, len(TUNE_SEEDS):].mean(axis=1)
    n = grid.shape[0]

    out = {}
    for b in BUDGETS:
        if b >= n:
            out[str(b)] = float(ev[int(np.argmin(tune))])
            continue
        vals = []
        for _ in range(DRAWS):
            pick = rng.choice(n, size=b, replace=False)
            vals.append(float(ev[pick[int(np.argmin(tune[pick]))]]))
        out[str(b)] = float(np.mean(vals))
    return {
        "by_budget": out,
        "exhaustive": float(ev[int(np.argmin(tune))]),
        "best_obtainable": float(ev.min()),
        "best_obtainable_config": int(np.argmin(ev)),
        "exhaustive_config": int(np.argmin(tune)),
        "exhaustive_rank_on_eval": int((ev < ev[int(np.argmin(tune))]).sum() + 1),
    }


def saturation_of(model, cfg, preset, r):
    """Mean saturated steps per episode over the evaluation seeds."""
    ctrl = build_r(model, cfg, r)
    return float(np.mean([episode(ctrl, preset, s)[1] for s in EVAL_SEEDS]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="*",
                    default=["clean", "drift_low", "regime_hard"],
                    help="code keys; drift_low is the paper's noise_low")
    ap.add_argument("--r-values", nargs="*", type=float, default=[1e-1, 1.0],
                    help="control weights to ADD; %g is always included"
                         % BASELINE_R)
    ap.add_argument("--plant", default="servo", choices=["servo", "twomass"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for p in args.presets:
        if p not in PRESETS:
            raise SystemExit(f"unknown preset {p!r}; known: {list(PRESETS)}")

    here = os.path.dirname(os.path.abspath(__file__))
    cache_path = os.path.join(here, CACHE)
    out_path = os.path.join(here, OUT)

    global run_episode
    run_episode = make_runner(args.plant)

    space = all_configs()
    model = identify_for(args.plant, verbose=False)
    r_values = [BASELINE_R] + [r for r in args.r_values
                               if abs(r - BASELINE_R) > 1e-12]

    print(f"plant {args.plant}, {len(space)} configs, "
          f"{len(TUNE_SEEDS)} tuning + {len(EVAL_SEEDS)} eval seeds")
    print(f"presets  {args.presets}")
    print(f"r values {r_values}  (baseline {BASELINE_R:g} first)\n")

    cache = {}
    if os.path.exists(cache_path):
        with np.load(cache_path) as z:
            cache = {k: z[k] for k in z.files}
        print(f"resuming, {len(cache)} grid(s) already cached\n")

    for r, preset in itertools.product(r_values, args.presets):
        key = f"{preset}|r={r:g}"
        if key in cache:
            print(f"{key:<28} cached, skipping")
            continue
        if abs(r - BASELINE_R) < 1e-12:
            g = from_score_cache(preset, here)
            if g is not None:
                cache[key] = g
                np.savez_compressed(cache_path, **cache)
                print(f"{key:<28} taken from score_cache.npz")
                continue
            print(f"{key:<28} not in score_cache, scoring")
        else:
            print(f"{key:<28} scoring")
        t0 = time.time()
        cache[key] = score_grid(model, preset, r, space)
        np.savez_compressed(cache_path, **cache)
        print(f"{key:<28} done in {(time.time()-t0)/60:.1f} min\n", flush=True)

    # ---- analysis -------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    report = {"plant": args.plant, "presets": args.presets,
              "r_values": r_values, "baseline_r": BASELINE_R,
              "tune_seeds": TUNE_SEEDS, "eval_seeds": EVAL_SEEDS,
              "draws_per_budget": DRAWS, "cells": {}}

    print("\n" + "=" * 78)
    print("best obtainable baseline (lower is better), by control weight r")
    print("=" * 78)
    hdr = f"{'preset':<14}" + "".join(f"{('r=%g' % r):>12}" for r in r_values)
    print(hdr)
    for preset in args.presets:
        row = f"{preset:<14}"
        for r in r_values:
            res = protocol(cache[f"{preset}|r={r:g}"], np.random.default_rng(args.seed))
            report["cells"][f"{preset}|r={r:g}"] = res
            row += f"{res['best_obtainable']:>12.4f}"
        print(row)

    # "a smaller search" means a smaller random search, not no search at all,
    # so budget 1 is excluded, matching the criterion used in the paper.
    smaller_budgets = [b for b in BUDGETS if 1 < b < max(BUDGETS)]
    print("\n" + "=" * 78)
    print("does exhaustive search still lose to a smaller budget?")
    print(f"(excess of the {max(BUDGETS)} result over the best of budgets "
          f"{'/'.join(str(b) for b in smaller_budgets)})")
    print("=" * 78)
    print(hdr)
    for preset in args.presets:
        row = f"{preset:<14}"
        for r in r_values:
            res = report["cells"][f"{preset}|r={r:g}"]
            smaller = min(res["by_budget"][str(b)] for b in smaller_budgets)
            exc = (res["exhaustive"] - smaller) / res["exhaustive"] * 100.0
            res["excess_over_smaller_pct"] = float(exc)
            res["loses_to_smaller"] = bool(exc > 1.0)
            row += f"{exc:>11.1f}%"
        print(row)

    print("\n" + "=" * 78)
    print("saturated steps per 400-step episode (default config / best obtainable)")
    print("=" * 78)
    print(hdr)
    for preset in args.presets:
        row = f"{preset:<14}"
        for r in r_values:
            res = report["cells"][f"{preset}|r={r:g}"]
            d = saturation_of(model, DEFAULT_CFG, preset, r)
            b = saturation_of(model, space[res["best_obtainable_config"]], preset, r)
            res["saturation_default"] = d
            res["saturation_best"] = b
            row += f"{d:>6.0f} /{b:>5.0f}"
        print(row)

    print("\n" + "=" * 78)
    print("selected configuration at each r (best obtainable)")
    print("=" * 78)
    for preset in args.presets:
        for r in r_values:
            res = report["cells"][f"{preset}|r={r:g}"]
            cfg = space[res["best_obtainable_config"]]
            res["best_obtainable_config_desc"] = cfg
            print(f"  {preset:<14} r={r:<6g} {cfg['ctrl']:<14} "
                  f"qw={cfg['qw']:<8g} rv={cfg['rv']:<8g} smith={cfg['smith']}")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"\nwrote {OUT} and {CACHE}")

    # ---- the two sentences the paper needs ------------------------------
    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    for preset in args.presets:
        base = report["cells"][f"{preset}|{'r=%g' % BASELINE_R}"]["best_obtainable"]
        others = [report["cells"][f"{preset}|r={r:g}"]["best_obtainable"]
                  for r in r_values if abs(r - BASELINE_R) > 1e-12]
        gain = (base - min(others)) / base * 100.0 if others else 0.0
        verdict = ("another r is BETTER by %.1f%%" % gain if gain > 1.0
                   else "no other r beats the paper's r by more than 1%%")
        print(f"  {preset:<14} {verdict}")
    n_lose = sum(report["cells"][f"{preset}|r={r:g}"]["loses_to_smaller"]
                 for preset in args.presets for r in r_values)
    print(f"\n  exhaustive loses to a smaller budget in "
          f"{n_lose} of {len(args.presets) * len(r_values)} (preset, r) cells")


if __name__ == "__main__":
    main()
