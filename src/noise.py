"""Corrupted measurement channel.

Three fault modes on the feedback path, same taxonomy as the FT-RLS paper,
applied here to a control loop instead of a scheduling observation vector:

  1. packet loss   - measurement missing with probability p_loss
  2. sensor drift  - additive Gaussian noise, sigma as a fraction of range
  3. bursty delay  - two-state Markov chain (normal / congested) drives a
                     Poisson delay, so stale samples arrive in bursts

Returned value is (measurement, received_flag). When received_flag is False
the controller got nothing this step and must decide what to do about it.
"""
import numpy as np

PRESETS = {
    "clean":      dict(p_loss=0.00, sigma=0.00, delay=0),
    "loss_low":   dict(p_loss=0.05, sigma=0.00, delay=0),
    "loss_med":   dict(p_loss=0.20, sigma=0.00, delay=0),
    "loss_high":  dict(p_loss=0.40, sigma=0.00, delay=0),
    "drift_low":  dict(p_loss=0.00, sigma=0.01, delay=0),
    "drift_med":  dict(p_loss=0.00, sigma=0.05, delay=0),
    "drift_high": dict(p_loss=0.00, sigma=0.15, delay=0),
    "delay_low":  dict(p_loss=0.00, sigma=0.00, delay=1),
    "delay_med":  dict(p_loss=0.00, sigma=0.00, delay=3),
    "delay_high": dict(p_loss=0.00, sigma=0.00, delay=5),
    "severe":     dict(p_loss=0.20, sigma=0.05, delay=5),
}

# Markov-modulated delay: P(normal->congested), P(congested->normal)
Q01 = 0.05
Q10 = 0.30
SIGNAL_RANGE = 2.0 * np.pi  # drift sigma is a fraction of this


class Channel:
    def __init__(self, preset="clean", seed=0, buffer_len=64):
        if preset not in PRESETS:
            raise KeyError(f"unknown preset {preset!r}")
        cfg = PRESETS[preset]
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

    def _delay_steps(self):
        if self.mean_delay == 0:
            return 0
        # two-state chain: delay only while congested, bursts by construction
        if self.congested:
            self.congested = self.rng.random() > Q10
        else:
            self.congested = self.rng.random() < Q01
        lam = self.mean_delay if self.congested else 0.0
        return int(self.rng.poisson(lam)) if lam > 0 else 0

    def transmit(self, y_true):
        """Push the current true measurement through the channel."""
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
