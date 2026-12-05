"""Score a trained policy against the baselines.

    python score_rl.py --preset drift_high --model ../models/ppo_lstm_drift_high_seed0
    python score_rl.py --preset drift_high --model ../models/ppo_lstm_drift_high_seed0 --seeds 10

Prints one table. Lower ISE is better.
"""
import argparse
import json

import numpy as np
from sb3_contrib import RecurrentPPO

from controllers import build_baselines
from env import RLController
from evaluate import run_episode, summarize
from sysid import identify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="drift_high")
    ap.add_argument("--model", required=True, help="path to the saved .zip, without .zip")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--save", default=None, help="optional json output path")
    args = ap.parse_args()

    model_sysid = identify(verbose=False)
    policy = RecurrentPPO.load(args.model)

    rows = []
    for seed in range(args.seeds):
        controllers = build_baselines(model_sysid) + [RLController(policy)]
        for ctrl in controllers:
            m, _, _ = run_episode(ctrl, args.preset, seed)
            rows.append(dict(controller=ctrl.name, preset=args.preset, seed=seed, **m))

    print(f"\npreset: {args.preset}   seeds: {args.seeds}   metric: ISE (lower is better)\n")
    summarize(rows)

    best_base = min(
        {r["controller"] for r in rows if r["controller"] != "Belief-state RL"},
        key=lambda n: np.mean([r["ise"] for r in rows if r["controller"] == n]),
    )
    rl = np.mean([r["ise"] for r in rows if r["controller"] == "Belief-state RL"])
    base = np.mean([r["ise"] for r in rows if r["controller"] == best_base])
    verdict = "RL wins" if rl < base else "classical wins"
    print(f"\nbest classical: {best_base} ({base:.3f})   RL: {rl:.3f}   -> {verdict}")

    if args.save:
        with open(args.save, "w") as f:
            json.dump(rows, f, indent=1)
        print("saved", args.save)


if __name__ == "__main__":
    main()
