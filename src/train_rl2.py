"""Train a policy on either plant, with either algorithm.

Closes the "one algorithm on one plant" gap. train_rl.py trains RecurrentPPO
on the servo only, so the paper's claim about learned control rests on a
single algorithm and a single plant. This runs the same protocol over both
plants and over a second algorithm.

The second algorithm is SAC with a stacked observation window. SAC has no
recurrent variant in stable-baselines3, and an off-policy learner with a
single-frame observation would be solving a strictly harder problem than the
LSTM policy, so the comparison would measure that handicap rather than the
algorithm. The window is the standard substitute for recurrence and the
stacking code is shared with the evaluation controller in env2.

Checkpoint selection is unchanged from train_rl.py: evaluation runs on held-out
seeds (seed + 500) so the kept checkpoint is never chosen on training episodes.

    python train_rl2.py --plant twomass --algo ppo --preset drift_high --seeds 5
    python train_rl2.py --plant servo  --algo sac --preset drift_high --seeds 5
    python train_rl2.py --time-only --plant twomass --algo ppo   # measure first

Models are named <algo>_<plant>_<preset>_seed<N>.zip so nothing collides with
the servo policies already in ../models.
"""
import argparse
import os
import shutil
import time

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO

from env2 import make_env_class, make_stacked_env_class

N_ENVS = 4
EVAL_EVERY = 25_000
EVAL_EPISODES = 10
N_STACK = 8                      # frames of history given to SAC

PPO_HYPERPARAMS = dict(
    learning_rate=3e-4, n_steps=512, batch_size=256, n_epochs=10,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
    vf_coef=0.5, max_grad_norm=0.5,
    policy_kwargs=dict(lstm_hidden_size=128, n_lstm_layers=1,
                       shared_lstm=False, enable_critic_lstm=True),
)

# SAC takes a gradient step per environment step, so it needs far fewer
# environment steps than PPO for this class of problem. Defaults below are
# per algorithm rather than shared, because giving SAC PPO's 1,000,000 steps
# would take days and giving PPO SAC's 250,000 would undertrain it.
SAC_HYPERPARAMS = dict(
    learning_rate=3e-4, buffer_size=300_000, batch_size=256, tau=0.005,
    gamma=0.99, train_freq=1, gradient_steps=1, learning_starts=5_000,
    policy_kwargs=dict(net_arch=[256, 256]),
)

DEFAULT_STEPS = {"ppo": 1_000_000, "sac": 250_000}


def build(algo, plant, preset, seed):
    """Returns (model, eval_env, env) ready to train."""
    if algo == "ppo":
        Env = make_env_class(plant)
        mk = lambda s, r: (lambda: Monitor(Env(preset=preset, seed=s * 100 + r)))
        env = DummyVecEnv([mk(seed, i) for i in range(N_ENVS)])
        eval_env = DummyVecEnv([mk(seed + 500, 0)])
        model = RecurrentPPO("MlpLstmPolicy", env, seed=seed, verbose=1,
                             **PPO_HYPERPARAMS)
    elif algo == "sac":
        Env = make_stacked_env_class(plant, N_STACK)
        mk = lambda s, r: (lambda: Monitor(Env(preset=preset, seed=s * 100 + r)))
        env = DummyVecEnv([mk(seed, 0)])      # off-policy: one env is standard
        eval_env = DummyVecEnv([mk(seed + 500, 0)])
        model = SAC("MlpPolicy", env, seed=seed, verbose=1, **SAC_HYPERPARAMS)
    else:
        raise ValueError(f"unknown algo {algo!r}")
    return model, eval_env, env


def train(algo, plant, preset, seed, steps, outdir, name_tag=""):
    """name_tag keeps runs at different step budgets in separate files.

    Without it, training the same cell at a new step count overwrites the old
    model, and the resume check then sees a file that exists and skips the
    work entirely. Both of those are silent, which is the bad kind of bug: you
    get a result and no indication it came from the wrong model.
    """
    model, eval_env, _ = build(algo, plant, preset, seed)
    os.makedirs(outdir, exist_ok=True)
    suffix = f"_{name_tag}" if name_tag else ""
    tag = f"{algo}_{plant}_{preset}{suffix}_seed{seed}"
    tmpdir = os.path.join(outdir, f"_best_{tag}")
    callback = EvalCallback(eval_env, best_model_save_path=tmpdir,
                            n_eval_episodes=EVAL_EPISODES,
                            eval_freq=max(EVAL_EVERY // N_ENVS, 1),
                            deterministic=True, render=False, verbose=1)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=callback)
    mins = (time.time() - t0) / 60.0

    path = os.path.join(outdir, tag)
    best = os.path.join(tmpdir, "best_model.zip")
    if os.path.exists(best):
        shutil.copyfile(best, path + ".zip")
        print(f"kept best checkpoint (eval return "
              f"{callback.best_mean_reward:.2f})")
        shutil.rmtree(tmpdir, ignore_errors=True)
    else:
        model.save(path)
        print("no evaluation checkpoint found, saved the final policy")
    print(f"saved {path}  [{mins:.1f} min]")
    return path, mins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="servo", choices=["servo", "twomass"])
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    ap.add_argument("--preset", default="drift_high")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--outdir", default="../models")
    ap.add_argument("--tag", default="",
                    help="suffix for the model filenames, e.g. 1m, so runs at "
                         "different step budgets do not overwrite each other")
    ap.add_argument("--time-only", action="store_true",
                    help="train 20000 steps and report the rate, then stop")
    args = ap.parse_args()

    steps = args.steps or DEFAULT_STEPS[args.algo]

    if args.time_only:
        probe = 20_000
        print(f"timing probe: {args.algo} on {args.plant}/{args.preset}, "
              f"{probe} steps\n")
        model, _, _ = build(args.algo, args.plant, args.preset, 0)
        t0 = time.time()
        model.learn(total_timesteps=probe)
        rate = probe / (time.time() - t0)
        full = steps / rate / 60.0
        print(f"\n{rate:.0f} steps/s")
        print(f"one seed at {steps:,} steps would take {full:.0f} min")
        print(f"{args.seeds} seeds would take {args.seeds * full / 60:.1f} hours")
        print("\nNo model was saved. Rerun without --time-only to train.")
        return

    total = 0.0
    for seed in range(args.seeds):
        suffix = f"_{args.tag}" if args.tag else ""
        path = os.path.join(args.outdir,
                            f"{args.algo}_{args.plant}_{args.preset}"
                            f"{suffix}_seed{seed}.zip")
        if os.path.exists(path):
            print(f"\n=== seed {seed}: already trained, skipping ===")
            continue
        print(f"\n=== {args.algo} / {args.plant} / {args.preset} / "
              f"seed {seed} / {steps:,} steps ===")
        _, mins = train(args.algo, args.plant, args.preset, seed, steps,
                        args.outdir, name_tag=args.tag)
        total += mins
    print(f"\nall {args.seeds} seeds done in {total/60:.1f} hours")


if __name__ == "__main__":
    main()
