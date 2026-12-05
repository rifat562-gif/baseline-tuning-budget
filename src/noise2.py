"""Corrupted channel, now with regimes that change inside an episode.

noise.py holds the corruption fixed for the whole episode, and the same level
appears in training and in testing. Under those conditions one correctly
tuned Kalman filter is close to optimal and a learned belief state has
nothing left to add. That is why the tuned baselines win everywhere.

The regime presets below switch the corruption mid-episode and never tell the
controller. A filter has to commit to one noise covariance, so whatever it
picks is wrong part of the time. A recurrent policy can read the regime off
the measurement sequence and change how far it trusts the sensor. That is a
real difference in what the two approaches can represent, which is what the
comparison should be testing.

Drop-in replacement for noise.py. Every original preset behaves bit for bit
the same, which test_equivalence() checks.
"""
import numpy as np

from noise import PRESETS as FIXED_PRESETS, Q01, Q10, SIGNAL_RANGE

# Each regime is a (p_loss, sigma, delay) triple, same units as PRESETS.
# MEAN_DWELL is in steps; at dt = 0.01 s, 50 steps is half a second, so a
# 400 step episode sees several switches.
MEAN_DWELL = 50

REGIME_PRESETS = {
    # quiet <-> heavy measurement noise
    "regime_drift": [
        dict(p_loss=0.00, sigma=0.00, delay=0),
        dict(p_loss=0.00, sigma=0.15, delay=0),
    ],
    # quiet <-> heavy packet loss
    "regime_loss": [
        dict(p_loss=0.00, sigma=0.00, delay=0),
        dict(p_loss=0.40, sigma=0.00, delay=0),
    ],
    # the real one: three unannounced regimes
    "regime_mixed": [
        dict(p_loss=0.00, sigma=0.00, delay=0),
        dict(p_loss=0.00, sigma=0.15, delay=0),
        dict(p_loss=0.40, sigma=0.00, delay=0),
    ],
    # everything, including congestion delay
    "regime_hard": [
        dict(p_loss=0.00, sigma=0.00, delay=0),
        dict(p_loss=0.00, sigma=0.15, delay=0),
        dict(p_loss=0.40, sigma=0.00, delay=0),
        dict(p_loss=0.10, sigma=0.05, delay=5),
    ],
}

PRESETS = dict(FIXED_PRESETS)
for _name, _regs in REGIME_PRESETS.items():
    # the average of the regimes, so anything that reads PRESETS for a
    # summary still gets a sensible number
    PRESETS[_name] = dict(
        p_loss=float(np.mean([r["p_loss"] for r in _regs])),
        sigma=float(np.mean([r["sigma"] for r in _regs])),
        delay=int(round(np.mean([r["delay"] for r in _regs]))),
    )


class Channel:
    """Fixed corruption for the original presets, switching for the new ones."""

    def __init__(self, preset="clean", seed=0, buffer_len=64):
        if preset in REGIME_PRESETS:
            self.regimes = REGIME_PRESETS[preset]
            cfg = self.regimes[0]
        elif preset in FIXED_PRESETS:
            self.regimes = None
            cfg = FIXED_PRESETS[preset]
        else:
            raise KeyError(f"unknown preset {preset!r}")
        self.name = preset
        self.p_loss = cfg["p_loss"]
        self.sigma = cfg["sigma"] * SIGNAL_RANGE
        self.mean_delay = cfg["delay"]
        self.rng = np.random.default_rng(seed)
        self.buffer_len = buffer_len
        self.reset()

    def reset(self):
        self.history = []
        self.congested = False
        if self.regimes is not None:
            self.regime = 0
            self._apply_regime()

    def _apply_regime(self):
        cfg = self.regimes[self.regime]
        self.p_loss = cfg["p_loss"]
        self.sigma = cfg["sigma"] * SIGNAL_RANGE
        self.mean_delay = cfg["delay"]

    def _maybe_switch(self):
        """Uniform jump to a different regime, mean dwell MEAN_DWELL steps."""
        if self.rng.random() < 1.0 / MEAN_DWELL:
            others = [i for i in range(len(self.regimes)) if i != self.regime]
            self.regime = int(others[self.rng.integers(len(others))])
            self._apply_regime()

    def _delay_steps(self):
        if self.mean_delay == 0:
            return 0
        if self.congested:
            self.congested = self.rng.random() > Q10
        else:
            self.congested = self.rng.random() < Q01
        lam = self.mean_delay if self.congested else 0.0
        return int(self.rng.poisson(lam)) if lam > 0 else 0

    def transmit(self, y_true):
        if self.regimes is not None:
            self._maybe_switch()

        self.history.append(float(y_true))
        if len(self.history) > self.buffer_len:
            self.history.pop(0)

        if self.rng.random() < self.p_loss:
            return None, False

        d = min(self._delay_steps(), len(self.history) - 1)
        y = self.history[-1 - d]
        if self.sigma > 0:
            y = y + self.rng.normal(0.0, self.sigma)
        return float(y), True


def test_equivalence(seeds=5, steps=500):
    """Every original preset must behave exactly as noise.Channel did."""
    from noise import Channel as Old
    bad = []
    for preset in FIXED_PRESETS:
        for seed in range(seeds):
            old, new = Old(preset, seed=seed), Channel(preset, seed=seed)
            rng = np.random.default_rng(1234 + seed)
            for k in range(steps):
                y = float(rng.normal(0, 2))
                a, ra = old.transmit(y)
                b, rb = new.transmit(y)
                if ra != rb or (ra and abs(a - b) > 0):
                    bad.append((preset, seed, k))
                    break
    if bad:
        print("MISMATCH:", bad[:5])
    else:
        print(f"ok: all {len(FIXED_PRESETS)} original presets identical "
              f"over {seeds} seeds x {steps} steps")
    return not bad


if __name__ == "__main__":
    test_equivalence()
    print("\nregime presets added:", ", ".join(REGIME_PRESETS))
    ch = Channel("regime_mixed", seed=0)
    seen = []
    for k in range(400):
        ch.transmit(0.0)
        seen.append(ch.regime)
    runs = [[seen[0], 1]]
    for r in seen[1:]:
        if r == runs[-1][0]:
            runs[-1][1] += 1
        else:
            runs.append([r, 1])
    print(f"one 400 step episode of regime_mixed: {len(runs)} regime spells, "
          f"lengths {[n for _, n in runs][:12]}")
