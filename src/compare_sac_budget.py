"""Was SAC undertrained at 250,000 steps, or is it just worse here?

SAC lost to the tuned baselines everywhere, and on the servo it lost to the
untuned default as well. The obvious objection is the step budget: SAC got
250,000 environment steps and RecurrentPPO got 1,000,000. The justification
was that SAC takes a gradient step per environment step while PPO learns in
batches, so equal environment steps would favour SAC. A reviewer is entitled
to disbelieve that, and the cheapest answer is to run SAC at PPO's budget and
show the number does not move.

This scores the 1,000,000-step models against the 250,000-step ones already
trained, on the same evaluation seeds, and against the same baselines.

Reads models named sac_<plant>_<preset>_seed<N>.zip (the 250k run) and
sac_<plant>_<preset>_<tag>_seed<N>.zip (the long run).

    python compare_sac_budget.py --plant servo --preset drift_high --tag 1m

Writes ../results/sac_budget_check.json.
"""
import argparse
import json
import os

import numpy as np
from scipy import stats


def score(plant, preset, tag, seeds, outdir):
    from stable_baselines3 import SAC
    from evaluate2 import make_runner
    from env2 import RLController2
    run = make_runner(plant)
    out = []
    for s in range(seeds):
        suffix = f"_{tag}" if tag else ""
        p = os.path.join(outdir, f"sac_{plant}_{preset}{suffix}_seed{s}")
        if not os.path.exists(p + ".zip"):
            continue
        c = RLController2(SAC.load(p), plant, n_stack=8)
        out.append(float(np.mean([run(c, preset, e)[0]["ise"]
                                  for e in range(20)])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="servo", choices=["servo", "twomass"])
    ap.add_argument("--preset", default="drift_high")
    ap.add_argument("--tag", default="1m")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--outdir", default="../models")
    ap.add_argument("--out", default="../results/sac_budget_check.json")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, args.outdir)

    short = score(args.plant, args.preset, "", args.seeds, outdir)
    long_ = score(args.plant, args.preset, args.tag, args.seeds, outdir)

    bl_file = ("../results/budget_tuning.json" if args.plant == "servo"
               else f"../results/budget_tuning_{args.plant}.json")
    with open(os.path.join(here, bl_file), encoding="utf-8") as f:
        b = json.load(f)[args.preset]
    tuned = b["448"]["mean"]

    print(f"{args.plant} / {args.preset}, fully tuned baseline {tuned:.4f}\n")
    print(f"{'budget':<12}{'n':>3}{'policy ISE':>14}{'vs tuned':>11}")
    print("-" * 40)
    rows = {}
    for label, vals in (("250,000", short), (f"1,000,000", long_)):
        if not vals:
            print(f"{label:<12}{'--':>3}   no models found")
            continue
        m, sd = float(np.mean(vals)), (float(np.std(vals, ddof=1))
                                       if len(vals) > 1 else 0.0)
        rows[label] = dict(n=len(vals), mean=round(m, 4), sd=round(sd, 4),
                           vs_tuned=round(m / tuned, 3),
                           per_seed=[round(v, 4) for v in vals])
        print(f"{label:<12}{len(vals):>3}{m:>9.4f}+-{sd:<4.3f}{m/tuned:>10.2f}x")

    if len(rows) == 2:
        a, c = short, long_
        t, p = stats.ttest_ind(a, c, equal_var=False)
        better = 100 * (np.mean(a) - np.mean(c)) / np.mean(a)
        print(f"\n4x the training budget changed the result by {better:+.1f}%"
              f"  (Welch t = {t:.2f}, p = {p:.3f})")
        if p > 0.05:
            print("No significant improvement. The 250,000-step result was not")
            print("undertraining, and the SAC comparison in the paper stands.")
        elif np.mean(c) < tuned:
            print("SAC improves AND now beats the tuned baseline. The original")
            print("SAC result was undertrained and every SAC cell needs rerunning.")
        else:
            print("SAC improves but still loses to the tuned baseline. Report the")
            print("1,000,000-step numbers and note the budget was matched.")
        rows["welch_t"] = round(float(t), 3)
        rows["p"] = round(float(p), 4)

    rows["tuned_baseline"] = tuned
    here_out = os.path.join(here, args.out)
    data = {}
    if os.path.exists(here_out):
        with open(here_out, encoding="utf-8") as f:
            data = json.load(f)
    data.setdefault(args.plant, {})[args.preset] = rows
    with open(here_out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
