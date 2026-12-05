"""The whole algorithm-and-plant study, unattended, in one command.

Closes the gap that the paper's claim about learned control rests on one
algorithm (RecurrentPPO) on one plant (the servo). This fills a 2x2:

                    servo            two-mass
    RecurrentPPO    already trained  trains here
    SAC + history   trains here      trains here

Three design decisions, stated because they are choices and not defaults:

  Jobs run in priority order, not in a tidy nested loop. If the machine is
  stopped at any point, what finished is the most informative subset rather
  than an arbitrary prefix. drift_high comes first because it is where the
  servo policy beat the tuned baselines most clearly.

  Everything is resumable and results are written after EVERY cell, not at
  the end. A 50 hour run that only reports on completion is a 50 hour run you
  lose to one power cut.

  The servo RecurrentPPO cell is scored from the models already in ../models.
  It costs no training time and completes the 2x2.

    python run_rl_study.py                 # the whole thing
    python run_rl_study.py --plan          # print the plan and the hours, stop
    python run_rl_study.py --seeds 3       # a cheaper version

Writes ../results/rl_study.json and appends to ../results/rl_study.log.
"""
import argparse
import json
import os
import time
import traceback

import numpy as np
from scipy import stats

PRESETS = ["drift_high", "regime_hard", "severe"]

# (plant, algo) cells, in the order they are worth having
CELLS = [("twomass", "ppo"), ("twomass", "sac"), ("servo", "sac")]

MIN_PER_SEED = {("twomass", "ppo"): 106, ("twomass", "sac"): 47,
                ("servo", "ppo"): 100, ("servo", "sac"): 47}

OUT = "../results/rl_study.json"
LOG = "../results/rl_study.log"
MODELS = "../models"


def jobs(presets, seeds):
    """Priority order: first preset across all cells, then the next."""
    out = []
    for p in presets:
        for plant, algo in CELLS:
            out.append((plant, algo, p, seeds))
    return out


def model_path(outdir, algo, plant, preset, seed):
    return os.path.join(outdir, f"{algo}_{plant}_{preset}_seed{seed}")


def servo_ppo_path(outdir, preset, seed):
    """The naming train_rl.py already used."""
    return os.path.join(outdir, f"ppo_lstm_{preset}_seed{seed}")


def log(msg, path):
    print(msg, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def load_policy(algo, path):
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import SAC
    return (RecurrentPPO if algo == "ppo" else SAC).load(path)


def score_cell(plant, algo, preset, seeds, outdir, logpath):
    """Mean ISE per training seed, over the 20 evaluation seeds."""
    from evaluate2 import make_runner
    from env2 import RLController2
    run = make_runner(plant)
    n_stack = 8 if algo == "sac" else 0

    per_seed = []
    for s in range(seeds):
        # Two namings coexist for servo PPO: ppo_lstm_<preset>_seed<N> from the
        # original train_rl.py, and ppo_servo_<preset>_seed<N> from train_rl2.
        # Checking only one silently reports an empty cell for models that are
        # sitting on disk, which is how the regime_hard gap looked like missing
        # training rather than a lookup bug.
        cands = [model_path(outdir, algo, plant, preset, s)]
        if (plant, algo) == ("servo", "ppo"):
            cands.insert(0, servo_ppo_path(outdir, preset, s))
        p = next((c for c in cands if os.path.exists(c + ".zip")), None)
        if p is None:
            continue
        try:
            policy = load_policy(algo, p)
            c = RLController2(policy, plant, n_stack=n_stack)
            vals = [run(c, preset, e)[0]["ise"] for e in range(20)]
            per_seed.append(float(np.mean(vals)))
        except Exception as e:
            log(f"    scoring {os.path.basename(p)} failed: "
                f"{type(e).__name__}: {e}", logpath)
    return per_seed


def baselines_for(plant, preset):
    """default / budget-8 / exhaustive, from the budget sweep already run."""
    f = ("../results/budget_tuning.json" if plant == "servo"
         else f"../results/budget_tuning_{plant}.json")
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, f), encoding="utf-8") as fh:
            d = json.load(fh)[preset]
    except Exception:
        return {}
    return {"default": d["default"]["mean"], "budget8": d["8"]["mean"],
            "exhaustive": d["448"]["mean"]}


def record(plant, algo, preset, per_seed, outpath, logpath):
    here = os.path.dirname(os.path.abspath(__file__))
    full = os.path.join(here, outpath)
    data = {}
    if os.path.exists(full):
        with open(full, encoding="utf-8") as f:
            data = json.load(f)

    base = baselines_for(plant, preset)
    entry = dict(n_seeds=len(per_seed), per_seed=[round(v, 4) for v in per_seed],
                 baselines={k: round(v, 4) for k, v in base.items()})
    if per_seed:
        entry["mean"] = round(float(np.mean(per_seed)), 4)
        entry["sd"] = round(float(np.std(per_seed, ddof=1)), 4) if len(per_seed) > 1 else 0.0
        for k, v in base.items():
            entry[f"vs_{k}"] = round(float(np.mean(per_seed)) / v, 3)
        # does the policy beat the fairly tuned baseline? one-sample t-test
        if len(per_seed) > 1 and "exhaustive" in base:
            t, p = stats.ttest_1samp(per_seed, base["exhaustive"])
            entry["t_vs_exhaustive"] = round(float(t), 3)
            entry["p_vs_exhaustive"] = round(float(p), 4)

    data.setdefault(plant, {}).setdefault(algo, {})[preset] = entry
    with open(full, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)

    if per_seed:
        bits = "  ".join(f"vs {k} {entry[f'vs_{k}']:.2f}x" for k in base)
        log(f"    policy ISE {entry['mean']:.4f} +/- {entry['sd']:.4f} "
            f"over {len(per_seed)} seeds   {bits}", logpath)
    else:
        log("    no models scored", logpath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--presets", nargs="*", default=PRESETS)
    ap.add_argument("--outdir", default=MODELS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--log", default=LOG)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--score-only", action="store_true",
                    help="score every model already on disk and train nothing. "
                         "Use this after extending a single cell's seed count: "
                         "raising --seeds would otherwise start training the "
                         "extra seeds on every other cell too.")
    args = ap.parse_args()
    # Scoring skips models that are absent, so asking for more seeds than a
    # cell has is safe here and picks up extended cells automatically.
    score_seeds = 10 if args.score_only else args.seeds

    here = os.path.dirname(os.path.abspath(__file__))
    logpath = os.path.join(here, args.log)
    os.makedirs(os.path.join(here, args.outdir), exist_ok=True)

    todo = jobs(args.presets, args.seeds)
    total = sum(MIN_PER_SEED[(pl, al)] * args.seeds for pl, al, _, _ in todo)

    print(f"{'#':>3}  {'plant':<9}{'algo':<6}{'preset':<14}{'seeds':>6}{'hours':>8}")
    print("-" * 50)
    for i, (pl, al, pr, sd) in enumerate(todo, 1):
        print(f"{i:>3}  {pl:<9}{al:<6}{pr:<14}{sd:>6}"
              f"{MIN_PER_SEED[(pl, al)]*sd/60:>8.1f}")
    print("-" * 50)
    print(f"{'':>3}  {'TOTAL':<9}{'':<6}{'':<14}{'':>6}{total/60:>8.1f} hours")
    if args.score_only:
        print("\nSCORE ONLY: nothing will be trained.")
    print("\nalready-trained models are skipped, so a rerun resumes.")
    print("the servo RecurrentPPO cell is scored from existing models, "
          "no training.")
    if args.plan:
        return

    log(f"\n==== started {time.strftime('%Y-%m-%d %H:%M')} "
        f"({total/60:.1f} h planned) ====", logpath)

    # free: score the servo PPO policies already trained
    for preset in args.presets:
        log(f"\n[servo/ppo/{preset}] scoring existing models", logpath)
        try:
            ps = score_cell("servo", "ppo", preset, 10, args.outdir, logpath)
            record("servo", "ppo", preset, ps, args.out, logpath)
        except Exception:
            log(traceback.format_exc(), logpath)

    if args.score_only:
        for plant, algo, preset, _ in todo:
            log(f"\n[score] {plant}/{algo}/{preset}", logpath)
            try:
                ps = score_cell(plant, algo, preset, score_seeds, args.outdir,
                                logpath)
                record(plant, algo, preset, ps, args.out, logpath)
            except Exception:
                log(traceback.format_exc(), logpath)
        log("\n==== scoring complete, nothing trained ====", logpath)
        return

    from train_rl2 import train, DEFAULT_STEPS
    done = 0
    t_start = time.time()
    for plant, algo, preset, seeds in todo:
        done += 1
        log(f"\n[{done}/{len(todo)}] {plant}/{algo}/{preset}  "
            f"({(time.time()-t_start)/3600:.1f} h elapsed)", logpath)
        for s in range(seeds):
            p = model_path(args.outdir, algo, plant, preset, s)
            if os.path.exists(p + ".zip"):
                log(f"    seed {s}: already trained, skipping", logpath)
                continue
            try:
                _, mins = train(algo, plant, preset, s,
                                DEFAULT_STEPS[algo], args.outdir)
                log(f"    seed {s}: {mins:.1f} min", logpath)
            except Exception:
                log(f"    seed {s} FAILED:\n{traceback.format_exc()}", logpath)
        try:
            ps = score_cell(plant, algo, preset, seeds, args.outdir, logpath)
            record(plant, algo, preset, ps, args.out, logpath)
        except Exception:
            log(traceback.format_exc(), logpath)

    log(f"\n==== finished in {(time.time()-t_start)/3600:.1f} h ====", logpath)
    log(f"results in {args.out}", logpath)


if __name__ == "__main__":
    main()
