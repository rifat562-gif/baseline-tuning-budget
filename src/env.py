"""Gymnasium environment: the motor with a corrupted feedback channel.

The agent sees only what survives the channel, plus a missingness flag. The
reward uses the TRUE state, exactly as in FT-RLS, so training is honest but
the policy never gets privileged information at run time.
"""
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # keeps the file importable without gymnasium installed
    gym, spaces = None, None

from plant import DCMotor, DT, V_MAX, encode
from noise2 import Channel

EPISODE_STEPS = 400
REF_RANGE = (-2.0, 2.0)
ERR_SCALE = 4.0        # errors measured in these units; keeps returns O(10)
VEL_SCALE = 10.0       # rad/s, for normalizing the measured velocity

# Ablation switch. True reproduces every result in the paper. ablate_flag.py
# sets this to False to measure what the explicit missingness flag is worth.
# Only the flag changes: the carry-forward of the last good measurement stays.
USE_MISSING_FLAG = True


def set_missing_flag(on):
    global USE_MISSING_FLAG
    USE_MISSING_FLAG = bool(on)
    print(f"env.USE_MISSING_FLAG = {USE_MISSING_FLAG}")
RUNAWAY = 6.0          # rad, well outside any reachable setpoint
RUNAWAY_PENALTY = 20.0


def build_obs(y, y_prev, missing, y_ref, prev_u, frac, dt=DT):
    """[error, position, velocity, missing, prev_u, time] all normalized.

    The velocity term is the finite difference of the imputed measurement.
    Without it the agent has no damping signal, which is what a PD or LQG
    controller uses most.
    """
    vel = (y - y_prev) / dt
    return np.array([
        (y_ref - y) / ERR_SCALE,
        y / ERR_SCALE,
        np.clip(vel / VEL_SCALE, -5.0, 5.0),
        missing if USE_MISSING_FLAG else 0.0,
        prev_u / V_MAX,
        frac,
    ], dtype=np.float32)


class MotorControlEnv(gym.Env if gym else object):
    """Observation: [error, position, velocity, missing, prev_u, time]."""

    metadata = {"render_modes": []}

    def __init__(self, preset="clean", seed=0, steps=EPISODE_STEPS, fixed_ref=None):
        self.preset = preset
        self.steps = steps
        self.fixed_ref = fixed_ref
        self.rng = np.random.default_rng(seed)
        self._seed = seed
        if spaces is not None:
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._seed = seed
        self.motor = DCMotor()
        self.channel = Channel(self.preset, seed=int(self.rng.integers(1 << 30)))
        self.k = 0
        self.prev_u = 0.0
        self.last_y = 0.0
        self.prev_y = 0.0
        self.y_ref = self.fixed_ref if self.fixed_ref is not None else float(
            self.rng.uniform(*REF_RANGE))
        return self._observe(), {}

    def _observe(self):
        y_true = encode(self.motor.position)
        y, received = self.channel.transmit(y_true)
        self.prev_y = self.last_y
        if received:
            self.last_y = y
            missing = 0.0
        else:
            missing = 1.0          # carry-forward plus an explicit flag
        return build_obs(self.last_y, self.prev_y, missing, self.y_ref,
                         self.prev_u, self.k / self.steps)

    def step(self, action):
        u = float(np.clip(action[0], -1.0, 1.0)) * V_MAX
        _, saturated = self.motor.step(u)
        self.prev_u = u
        self.k += 1

        err = self.y_ref - self.motor.position          # true state, reward only
        # Smooth quadratic, scaled so returns stay in the tens. Do NOT clip
        # this: a clipped reward is flat wherever the error is large, which
        # removes the gradient that tells the agent which action was better.
        reward = -((err / ERR_SCALE) ** 2)
        reward -= 0.01 * (u / V_MAX) ** 2
        reward -= 0.05 * float(saturated)
        terminated = abs(self.motor.position) > RUNAWAY
        if terminated:
            reward -= RUNAWAY_PENALTY
        truncated = self.k >= self.steps
        return self._observe(), float(reward), terminated, truncated, {}


class RLController:
    """Wraps a trained policy so evaluate.py can score it like a baseline."""

    def __init__(self, policy, name="Belief-state RL"):
        self.policy = policy
        self.name = name
        self.reset()

    def reset(self):
        self.state = None
        self.prev_u = 0.0
        self.last_y = 0.0
        self.prev_y = 0.0
        self.k = 0

    def act(self, y, received, y_ref):
        self.prev_y = self.last_y
        if received:
            self.last_y = y
        obs = build_obs(self.last_y, self.prev_y, 0.0 if received else 1.0,
                        y_ref, self.prev_u, self.k / EPISODE_STEPS)
        action, self.state = self.policy.predict(obs, state=self.state, deterministic=True)
        u = float(np.clip(action[0], -1.0, 1.0)) * V_MAX
        self.prev_u = u
        self.k += 1
        return u
