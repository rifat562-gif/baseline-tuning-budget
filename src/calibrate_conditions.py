"""Does a condition name mean the same difficulty on both plants?

The budget study reuses condition names across plants ("drift_high" on the
servo, "drift_high" on the two-mass spring). That comparison is only
meaningful if the name denotes comparable difficulty. It is easy to assume it
does and be wrong, because the channel's noise magnitude is defined as a
fraction of SIGNAL_RANGE = 2*pi, which is one revolution of the servo and has
no physical meaning for a linear stage at all.

Two things make the conditions comparable anyway, and both are worth stating
rather than relying on:

  1. Packet loss and delay are dimensionless. A 40% drop rate is a 40% drop
     rate on any plant.
  2. The noise magnitude works out to the same multiple of the setpoint,
     because both plants are driven to a setpoint of 1.0 and both get
     sigma = fraction * 2*pi. drift_high is 0.94 units of noise against a
     1.0 unit setpoint on either plant.

Point 2 is an accident of two constants agreeing. If anyone changes
STEP_REFERENCE for one plant, it breaks silently, so this script measures the
difficulty empirically instead of trusting the arithmetic: for each plant it
takes one reference controller, scores every condition, and reports the cost
relative to that plant's own clean condition. If "drift_high" costs the servo
2.3x its clean ISE and costs plant 2 2.4x, the name means the same thing. If
one is 2x and the other 20x, it does not, and the cross-plant claim needs the
conditions re-scaled before anything else happens.

Relative cost is the right statistic here precisely because the absolute ISE
scales are not expected to match: the plants have different dynamics and the
comparison is about whether the TUNING BUDGET conclusion transfers, not about
which plant is harder.

    python calibrate_conditions.py
    python calibrate_conditions.py --seeds 20

Writes ../results/condition_calibration.json.
"""
import argparse
import json
import os

import numpy as np

from evaluate2 import make_runner, identify_for
from strong_baselines import LQGTuned, DEFAULT_TUNING

CONDITIONS = ["clean", "loss_low", "loss_med", "loss_high",
              "drift_low", "drift_med", "drift_high",
              "delay_low", "delay_med", "delay_high", "severe",
              "regime_drift", "regime_loss", "regime_mixed", "regime_hard"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--plants", nargs="*", default=["servo", "twomass"])
    ap.add_argument("--out", default="../results/condition_calibration.json")
    args = ap.parse_args()

    # The reference controller is the textbook default, not a tuned one. A
    # tuned controller would absorb part of each condition's difficulty and
    # understate the differences between plants, which is the opposite of
    # what this measures.
    t = DEFAULT_TUNING
    out = {}
    for plant in args.plants:
        run = make_runner(plant)
        model = identify_for(plant, verbose=False)
        rows = {}
        for cond in CONDITIONS:
            try:
                c = LQGTuned(model, qw=t["qw"], rv=t["rv"],
                             smith_delay=t["smith"])
                vals = [run(c, cond, s)[0]["ise"] for s in range(args.seeds)]
            except KeyError:
                continue
            rows[cond] = dict(mean=float(np.mean(vals)),
                              sd=float(np.std(vals, ddof=1)))
        base = rows["clean"]["mean"]
        for cond in rows:
            rows[cond]["relative"] = rows[cond]["mean"] / base
        out[plant] = rows

    plants = [p for p in args.plants if p in out]
    print(f"{'condition':<14}" + "".join(
        f"{p + ' ISE':>12}{p + ' rel':>11}" for p in plants)
        + f"{'ratio':>9}")
    print("-" * (14 + 23 * len(plants) + 9))
    worst = (0.0, None)
    for cond in CONDITIONS:
        if not all(cond in out[p] for p in plants):
            continue
        line = f"{cond:<14}"
        rels = []
        for p in plants:
            r = out[p][cond]
            line += f"{r['mean']:>12.3f}{r['relative']:>11.2f}"
            rels.append(r["relative"])
        if len(rels) == 2 and min(rels) > 0:
            ratio = max(rels) / min(rels)
            line += f"{ratio:>9.2f}"
            if cond != "clean" and ratio > worst[0]:
                worst = (ratio, cond)
        print(line)

    if worst[1]:
        print(f"\nlargest disagreement: {worst[1]} at {worst[0]:.2f}x")
        print("conditions are comparable across plants"
              if worst[0] < 3.0 else
              "conditions are NOT comparable; rescale before comparing plants")

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
