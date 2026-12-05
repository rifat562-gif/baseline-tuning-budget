"""Plant-agnostic training environment.

env.py hardwires DCMotor and the servo's normalisation constants. Closing the
"one algorithm on one plant" gap needs the same environment over the two-mass
plant, so this parameterises both the plant and the scaling, and keeps the
servo path identical to env.py so nothing already trained is invalidated.

The scaling constants are NOT shared between plants, and that is deliberate.
ERR_SCALE, VEL_SCALE and RUNAWAY exist to keep the observation and the return
in a sane numeric range. The servo measures radians and reaches ten-ish rad/s;
the two-mass plant measures metres and moves an order of magnitude slower.
Reusing the servo's numbers would hand the agent an observation whose velocity
channel is always near zero, which is a training handicap disguised as a fair
comparison. Each plant gets constants matched to its own units, and the
REWARD is identical in form, so what is being compared stays the same.

    from env2 import make_env_class
    Env = make_env_class("twomass")
    env = Env(preset="drift_high", seed=0)

Verified against env.py: for the servo the observation and reward sequences
are identical, so the policies already trained remain valid.
"""
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym, spaces = None, None

from noise2 import Channel

EPISODE_STEPS = 400
RUNAWAY_PENALTY = 20.0

SPECS = {}


def _spec(name):
    if name in SPECS:
        return SPECS[name]
    if name == "servo":
        from plant import DCMotor, DT, V_MAX, encode
        SPECS[name] = dict(plant=DCMotor, dt=DT, u_max=V_MAX, encode=encode,
                           err_scale=4.0, vel_scale=10.0, runaway=6.0,
                           ref_range=(-2.0, 2.0))
    elif name == "twomass":
        from plant2 import TwoMassSpring, DT, F_MAX, encode
        # The far mass settles around 1 unit under a 5 N hold and its
        # velocities peak near 2 units/s, an order of magnitude under the
        # servo's. runaway is set past the largest setpoint by the same
        # margin the servo uses (3x the setpoint range).
        SPECS[name] = dict(plant=TwoMassSpring, dt=DT, u_max=F_MAX,
                           encode=encode, err_scale=4.0, vel_scale=2.0,
                           runaway=6.0, ref_range=(-2.0, 2.0))
    else:
        raise KeyError(f"unknown plant {name!r}")
    return SPECS[name]


def make_obs_builder(plant_name):
    s = _spec(plant_name)
    err_scale, vel_scale, u_max, dt = (s["err_scale"], s["vel_scale"],
                                       s["u_max"], s["dt"])

    def build_obs(y, y_prev, missing, y_ref, prev_u, frac):
        vel = (y - y_prev) / dt
        return np.array([
            (y_ref - y) / err_scale,
            y / err_scale,
            np.clip(vel / vel_scale, -5.0, 5.0),
            missing,
            prev_u / u_max,
            frac,
        ], dtype=np.float32)

    return build_obs


def make_env_class(plant_name):
    s = _spec(plant_name)
    build_obs = make_obs_builder(plant_name)
    PlantCls, encode = s["plant"], s["encode"]
    u_max, err_scale, runaway = s["u_max"], s["err_scale"], s["runaway"]
    ref_range = s["ref_range"]

    class ControlEnv(gym.Env if gym else object):
        """Observation: [error, position, velocity, missing, prev_u, time]."""

        metadata = {"render_modes": []}
        plant_name = None

        def __init__(self, preset="clean", seed=0, steps=EPISODE_STEPS,
                     fixed_ref=None):
            self.preset = preset
            self.steps = steps
            self.fixed_ref = fixed_ref
            self.rng = np.random.default_rng(seed)
            self._seed = seed
            if spaces is not None:
                self.observation_space = spaces.Box(-np.inf, np.inf,
                                                    shape=(6,), dtype=np.float32)
                self.action_space = spaces.Box(-1.0, 1.0, shape=(1,),
                                               dtype=np.float32)

        def reset(self, seed=None, options=None):
            if seed is not None:
                self.rng = np.random.default_rng(seed)
                self._seed = seed
            self.plant = PlantCls()
            self.channel = Channel(self.preset,
                                   seed=int(self.rng.integers(1 << 30)))
            self.k = 0
            self.prev_u = 0.0
            self.last_y = 0.0
            self.prev_y = 0.0
            self.y_ref = (self.fixed_ref if self.fixed_ref is not None
                          else float(self.rng.uniform(*ref_range)))
            return self._observe(), {}

        def _observe(self):
            y_true = encode(self.plant.position)
            y, received = self.channel.transmit(y_true)
            self.prev_y = self.last_y
            if received:
                self.last_y = y
                missing = 0.0
            else:
                missing = 1.0
            return build_obs(self.last_y, self.prev_y, missing, self.y_ref,
                             self.prev_u, self.k / self.steps)

        def step(self, action):
            u = float(np.clip(action[0], -1.0, 1.0)) * u_max
            _, saturated = self.plant.step(u)
            self.prev_u = u
            self.k += 1

            err = self.y_ref - self.plant.position     # true state, reward only
            reward = -((err / err_scale) ** 2)
            reward -= 0.01 * (u / u_max) ** 2
            reward -= 0.05 * float(saturated)
            terminated = abs(self.plant.position) > runaway
            if terminated:
                reward -= RUNAWAY_PENALTY
            truncated = self.k >= self.steps
            return self._observe(), float(reward), terminated, truncated, {}

    ControlEnv.plant_name = plant_name
    ControlEnv.__name__ = f"ControlEnv_{plant_name}"
    return ControlEnv


class Stacker:
    """Fixed-length history of observations, newest last.

    RecurrentPPO carries history in its LSTM state. An off-policy learner such
    as SAC has no recurrence, so it needs the history in the observation or it
    is solving a harder problem than the LSTM policy is, and the comparison
    would measure that handicap instead of the algorithm.

    This lives in one place and is used by BOTH the training wrapper and the
    evaluation controller. Stacking implemented twice is stacking implemented
    two different ways, and the bug surfaces as a policy that trains well and
    scores badly.
    """

    def __init__(self, n_stack, dim=6):
        self.n, self.dim = int(n_stack), int(dim)
        self.reset()

    def reset(self):
        self.buf = np.zeros(self.n * self.dim, dtype=np.float32)

    def push(self, obs):
        self.buf = np.concatenate([self.buf[self.dim:],
                                   np.asarray(obs, dtype=np.float32)])
        return self.buf.copy()


def make_stacked_env_class(plant_name, n_stack):
    """The same environment, observing the last n_stack frames."""
    Base = make_env_class(plant_name)

    class StackedEnv(Base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.stacker = Stacker(n_stack)
            if spaces is not None:
                self.observation_space = spaces.Box(
                    -np.inf, np.inf, shape=(n_stack * 6,), dtype=np.float32)

        def reset(self, seed=None, options=None):
            obs, info = super().reset(seed=seed, options=options)
            self.stacker.reset()
            return self.stacker.push(obs), info

        def step(self, action):
            obs, r, t, u, info = super().step(action)
            return self.stacker.push(obs), r, t, u, info

    StackedEnv.__name__ = f"StackedEnv_{plant_name}_{n_stack}"
    return StackedEnv


class RLController2:
    """Wraps a trained policy so evaluate2 can score it like a baseline."""

    def __init__(self, policy, plant_name, name="Belief-state RL", n_stack=0):
        self.policy = policy
        self.name = name
        s = _spec(plant_name)
        self.u_max = s["u_max"]
        self.build_obs = make_obs_builder(plant_name)
        self.stacker = Stacker(n_stack) if n_stack else None
        self.reset()

    def reset(self):
        self.state = None
        self.prev_u = 0.0
        self.last_y = 0.0
        self.prev_y = 0.0
        self.k = 0
        if self.stacker is not None:
            self.stacker.reset()

    def act(self, y, received, y_ref):
        self.prev_y = self.last_y
        if received:
            self.last_y = y
        obs = self.build_obs(self.last_y, self.prev_y,
                             0.0 if received else 1.0, y_ref, self.prev_u,
                             self.k / EPISODE_STEPS)
        if self.stacker is not None:
            obs = self.stacker.push(obs)
        try:
            action, self.state = self.policy.predict(
                obs, state=self.state, deterministic=True)
        except TypeError:          # non-recurrent algorithms take no state
            action, _ = self.policy.predict(obs, deterministic=True)
        u = float(np.clip(np.ravel(action)[0], -1.0, 1.0)) * self.u_max
        self.prev_u = u
        self.k += 1
        return u


if __name__ == "__main__":
    # the servo path must reproduce env.py exactly, or trained policies break
    from env import MotorControlEnv
    Env = make_env_class("servo")
    same = True
    for preset in ("clean", "drift_high", "regime_hard"):
        a, b = MotorControlEnv(preset=preset, seed=3), Env(preset=preset, seed=3)
        oa, _ = a.reset(seed=3)
        ob, _ = b.reset(seed=3)
        if not np.allclose(oa, ob):
            same = False
        rng = np.random.default_rng(0)
        for _ in range(400):
            act = rng.uniform(-1, 1, size=1)
            oa, ra, ta, ua, _ = a.step(act)
            ob, rb, tb, ub, _ = b.step(act)
            if not (np.allclose(oa, ob) and abs(ra - rb) < 1e-12
                    and ta == tb and ua == ub):
                same = False
                break
    print("servo env identical to env.py:", same)

    E2 = make_env_class("twomass")
    e = E2(preset="clean", seed=0)
    o, _ = e.reset(seed=0)
    tot = 0.0
    for _ in range(400):
        o, r, t, u, _ = e.step(np.array([0.45]))
        tot += r
        if t:
            break
    print(f"twomass env runs; return under a constant action: {tot:.1f}")
    print(f"observation range after 400 steps: {np.round(o, 3)}")
