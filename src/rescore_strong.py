"""Rescore the policies you already trained against the tuned baselines.

No retraining. It loads each saved model from ../models and scores it on the
same eval seeds against the stronger classical set, then prints the revised
table with a t-test per preset.

    python rescore_strong.py                 # all presets found in rl_results.json
    python rescore_strong.py --presets drift_high drift_med severe
    python rescore_strong.py --report-only

Writes ../results/rescore_strong.json. Does not touch rl_results.json.
Run this after ablate_flag.py finishes, so they do not fight for CPU.
"""
import argparse
import json
import os
import time
import traceback
from collections import defaultdict

import numpy as np
from scipy import stats

from evaluate import run_episode
from strong_baselines import build_strong_baselines
from sysid import identify

MAIN = "../results/rl_results.json"
OUT = "../results/rescore_strong.json"
MODELS = "../models"
RL = "Belief-state RL"


def load(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def report(rows, old):
    per = defaultdict(list)
    for r in rows:
        per[r["preset"]].append(r)
    old_per = defaultdict(list)
    for r in old:
        old_per[r["preset"]].append(r)

    print("\n" + "=" * 100)
    print(f"{'preset':<12}{'RL':>8}{'sd':>7}{'old best':>10}{'new best':>10}"
          f"{'  which':<22}{'change':>9}{'p':>9}{'winner':>11}")
    print("-" * 100)
    flips = []
    for p, jobs in per.items():
        rl = np.array([j["scores"][RL][0] for j in jobs])
        new_base = {k: v[0] for k, v in jobs[0]["scores"].items() if k != RL}
        best = min(new_base, key=new_base.get)
        target = new_base[best]

        old_jobs = old_per.get(p, [])
        if old_jobs:
            ob = {k: v[0] for k, v in old_jobs[0]["scores"].items() if k != RL}
            old_best = min(ob.values())
            old_win = np.mean([j["scores"][RL][0] for j in old_jobs]) < old_best
        else:
            old_best, old_win = float("nan"), None

        if len(rl) > 1 and rl.std(ddof=1) > 0:
            _, pv = stats.ttest_1samp(rl, target)
        else:
            pv = float("nan")
        new_win = rl.mean() < target
        if old_win is not None and old_win != new_win:
            flips.append((p, old_win, new_win))

        print(f"{p:<12}{rl.mean():>8.3f}{rl.std(ddof=1):>7.3f}{old_best:>10.3f}"
              f"{target:>10.3f}  {best:<22}"
              f"{100*(target-old_best)/old_best:>8.1f}%{pv:>9.4f}"
              f"{('RL' if new_win else 'classical'):>11}")
    print("-" * 100)
    n_rl = sum(np.mean([j['scores'][RL][0] for j in v]) <
               min(x[0] for k, x in v[0]['scores'].items() if k != RL)
               for v in per.values())
    print(f"RL wins {n_rl} of {len(per)} presets against the tuned baselines.")
    for p, o, n in flips:
        print(f"  FLIPPED {p}: {'RL' if o else 'classical'} -> {'RL' if n else 'classical'}")
    print("=" * 100 + "\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="*", default=None)
    ap.add_argument("--eval-seeds", type=int, default=20)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    old = load(MAIN, [])
    rows = load(OUT, [])
    if args.report_only:
        report(rows, old)
        return
    if not old:
        raise SystemExit(f"{MAIN} not found, run this from the src folder")

    jobs = [(r["preset"], r["seed"]) for r in old]
    if args.presets:
        jobs = [j for j in jobs if j[0] in args.presets]
    done = {(r["preset"], r["seed"]) for r in rows}

    from sb3_contrib import RecurrentPPO
    from env import RLController

    model = identify(verbose=False)
    print(f"{len(jobs)} models to rescore, {len(done)} already done", flush=True)

    for i, (preset, seed) in enumerate(jobs, 1):
        if (preset, seed) in done:
            continue
        path = os.path.join(MODELS, f"ppo_lstm_{preset}_seed{seed}")
        if not os.path.exists(path + ".zip"):
            print(f"[{i}/{len(jobs)}] missing {path}.zip, skipping", flush=True)
            continue
        try:
            t0 = time.time()
            policy = RecurrentPPO.load(path)
            scores = {}
            for ev in range(args.eval_seeds):
                for ctrl in build_strong_baselines(model, preset) + [RLController(policy)]:
                    m, _, _ = run_episode(ctrl, preset, ev)
                    scores.setdefault(ctrl.name, []).append(m["ise"])
            scores = {k: (float(np.mean(v)), float(np.std(v))) for k, v in scores.items()}
            rows.append(dict(preset=preset, seed=seed, scores=scores))
            with open(OUT, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=1)
            print(f"[{i}/{len(jobs)}] {preset} seed {seed}: RL {scores[RL][0]:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        except KeyboardInterrupt:
            print("interrupted, progress saved")
            return
        except Exception:
            print(f"[{i}/{len(jobs)}] FAILED {preset} seed {seed}\n{traceback.format_exc()}")
            continue

    report(rows, old)


if __name__ == "__main__":
    main()
