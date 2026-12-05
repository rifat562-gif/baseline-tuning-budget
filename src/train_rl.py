"""Train the belief-state controller, keeping the best checkpoint.

The last policy in training is not the best one. With 10 seeds on drift_high,
two runs ended in a diverged policy (ISE > 2.2) that a periodic evaluation
would have rejected. This script evaluates on a held-out environment during
training and saves the checkpoint with the highest evaluation return.

    pip install gymnasium stable-baselines3 sb3-contrib
    python train_rl.py --preset drift_high --seeds 10 --steps 1000000
"""
import argparse
import os
import shutil

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env import MotorControlEnv

N_ENVS = 4          # parallel copies, raises throughput on CPU
EVAL_EVERY = 25_000  # environment steps between evaluations
EVAL_EPISODES = 10

HYPERPARAMS = dict(
    learning_rate=3e-4,
    n_steps=512,            # x N_ENVS = 2048 samples per update
    batch_size=256,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.005,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(lstm_hidden_size=128, n_lstm_layers=1, shared_lstm=False,
                       enable_critic_lstm=True),
)


def make_env(preset, seed, rank):
    def _init():
        return Monitor(MotorControlEnv(preset=preset, seed=seed * 100 + rank))
    return _init


def train(preset, seed, steps, outdir):
    env = DummyVecEnv([make_env(preset, seed, i) for i in range(N_ENVS)])
    # held-out seeds, so checkpoint selection never sees the training episodes
    eval_env = DummyVecEnv([make_env(preset, seed + 500, 0)])

    os.makedirs(outdir, exist_ok=True)
    tmpdir = os.path.join(outdir, f"_best_{preset}_seed{seed}")
    callback = EvalCallback(
        eval_env,
        best_model_save_path=tmpdir,
        n_eval_episodes=EVAL_EPISODES,
        eval_freq=max(EVAL_EVERY // N_ENVS, 1),
        deterministic=True,
        render=False,
        verbose=1,
    )

    model = RecurrentPPO("MlpLstmPolicy", env, seed=seed, verbose=1, **HYPERPARAMS)
    model.learn(total_timesteps=steps, callback=callback)

    path = os.path.join(outdir, f"ppo_lstm_{preset}_seed{seed}")
    best = os.path.join(tmpdir, "best_model.zip")
    if os.path.exists(best):
        shutil.copyfile(best, path + ".zip")
        print(f"kept best checkpoint (eval return {callback.best_mean_reward:.2f})")
        shutil.rmtree(tmpdir, ignore_errors=True)
    else:                      # evaluation never ran, fall back to the final policy
        model.save(path)
        print("no evaluation checkpoint found, saved the final policy")
    print("saved", path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="drift_high")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--outdir", default="../models")
    args = ap.parse_args()
    for seed in range(args.seeds):
        train(args.preset, seed, args.steps, args.outdir)
