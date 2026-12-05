"""Honest classical baselines.

The LQG in controllers.py is built with rv = 1e-4 for every preset. That is
the filter's belief about the measurement noise variance. In drift_high the
true variance is 0.888, so the filter was wrong by a factor of 8883 and
trusted a sensor 94 times noisier than it believed. Any comparison against
that filter measures the mistuning, not the learning.

This module gives the classical side its best shot:

  LQG (tuned)        per-preset qw and rv, grid searched on held-out seeds
  LQG+Smith (tuned)  same, with delay compensation
  LQG (bias-aug)     measurement bias as an extra state, for real drift
  LQG (gated)        innovation gate, rejects outliers instead of chasing them

Also replaces the Kalman gain solver. The identified A has a pole at 0.9998,
so the observer ARE is ill conditioned for some (qw, rv) ratios and scipy
refuses outright. The Riccati recursion always returns a gain.

    python strong_baselines.py            # sanity check on a few presets
"""
import numpy as np

from plant import V_MAX, saturate
from controllers import PID, lqr_gain, steady_state_target

# Grid searched over qw in [1e-6 .. 1.0] and rv in [1e-6 .. 5.0], tuned on
# seeds 100-107, scored on seeds 0-19. smith is the delay compensation that
# won for that preset.
TUNED = {
    "clean":      dict(qw=1e-5, rv=1e-6, smith=5),
    "loss_low":   dict(qw=1e-4, rv=1e-6, smith=5),
    "loss_med":   dict(qw=1e-4, rv=1e-6, smith=5),
    "loss_high":  dict(qw=1e-4, rv=1e-6, smith=5),
    "drift_low":  dict(qw=1e-5, rv=1e-6, smith=5),
    "drift_med":  dict(qw=1e-2, rv=5e-1, smith=5),
    "drift_high": dict(qw=1e-2, rv=5e-1, smith=5),
    "delay_low":  dict(qw=1.0, rv=5e-1, smith=5),
    "delay_med":  dict(qw=1.0, rv=5e-1, smith=5),
    "delay_high": dict(qw=1.0, rv=5e-1, smith=5),
    "severe":     dict(qw=1e-5, rv=1e-4, smith=5),
}
DEFAULT_TUNING = dict(qw=1e-4, rv=1e-4, smith=0)

# tune_lqg.py writes this. If it exists it wins, so new presets get tuned
# baselines without anyone editing the table above by hand.
try:
    import json as _json
    import os as _os
    _p = _os.path.join(_os.path.dirname(__file__), "..", "results", "lqg_tuning.json")
    if _os.path.exists(_p):
        with open(_p, encoding="utf-8") as _f:
            TUNED.update({k: dict(qw=v["qw"], rv=v["rv"], smith=v["smith"])
                          for k, v in _json.load(_f).items()})
except Exception:
    pass

_GAIN_CACHE = {}


def kalman_gain(A, C, Qw, Rv, iters=5000, tol=1e-13):
    """Riccati recursion. Returns the steady-state gain for any (Qw, Rv).

    The cache key is the bytes of every argument. It used to be
    (n, trace(Qw), rv, C.sum()), which is unique as long as there is only one
    plant model in the process. The second plant broke that: its model and the
    servo's are both fourth order with C summing to 1, so the first model to be
    cached silently handed its observer gain to the second. Keying on content
    costs a hash per call and cannot collide.
    """
    key = (A.tobytes(), C.tobytes(), np.asarray(Qw).tobytes(),
           np.asarray(Rv).tobytes())
    if key in _GAIN_CACHE:
        return _GAIN_CACHE[key]
    n = A.shape[0]
    P = np.eye(n)
    K = np.zeros((n, 1))
    for _ in range(iters):
        K_new = P @ C.T @ np.linalg.inv(C @ P @ C.T + Rv)
        P = A @ ((np.eye(n) - K_new @ C) @ P) @ A.T + Qw
        if np.max(np.abs(K_new - K)) < tol:
            K = K_new
            break
        K = K_new
    _GAIN_CACHE[key] = K
    return K


class LQGTuned:
    """LQG with the filter actually told how noisy the sensor is."""

    def __init__(self, model, qw=1e-4, rv=1e-4, q=5e3, r=1e-2, smith_delay=0,
                 label=None):
        A, B, C = model["A"], model["B"], model["C"]
        self.A, self.B, self.C = A, B, C
        n = A.shape[0]
        Q = q * (C.T @ C) + 1e-4 * np.eye(n)
        self.K = lqr_gain(A, B, Q, np.array([[r]]))
        self.L = kalman_gain(A, C, qw * np.eye(n), np.array([[rv]]))
        self.smith_delay = int(smith_delay)
        self.name = label or ("LQG tuned" + (f"+Smith({self.smith_delay})"
                                             if self.smith_delay else ""))
        self.reset()

    def reset(self):
        self.xhat = np.zeros(self.A.shape[0])
        self.u_hist = []

    def _smith(self, xhat):
        x = xhat.copy()
        for u in self.u_hist[-self.smith_delay:]:
            x = self.A @ x + self.B.flatten() * u
        return x

    def _update(self, y):
        innov = y - float((self.C @ self.xhat).item())
        self.xhat = self.xhat + self.L.flatten() * innov

    def act(self, y, received, y_ref):
        if received:
            self._update(y)
        x_used = self._smith(self.xhat) if self.smith_delay else self.xhat
        x_ss, u_ss = steady_state_target(self.A, self.B, self.C, y_ref)
        u = saturate(u_ss - float((self.K @ (x_used - x_ss)).item()))
        self.xhat = self.A @ self.xhat + self.B.flatten() * u
        self.u_hist.append(u)
        if len(self.u_hist) > 64:
            self.u_hist.pop(0)
        return u


class LQGBiasAug:
    """Measurement bias estimated as an extra state: y = C x + b.

    This is the textbook answer to a drifting sensor. On zero-mean noise it
    has nothing to estimate and should roughly match a plain tuned LQG. It
    matters only once the channel applies a real bias or random walk.
    """

    def __init__(self, model, qw=1e-4, rv=1e-4, qb=1e-3, q=5e3, r=1e-2,
                 smith_delay=0, label=None):
        A, B, C = model["A"], model["B"], model["C"]
        n = A.shape[0]
        self.A, self.B, self.C, self.n = A, B, C, n
        Q = q * (C.T @ C) + 1e-4 * np.eye(n)
        self.K = lqr_gain(A, B, Q, np.array([[r]]))

        self.Aa = np.block([[A, np.zeros((n, 1))], [np.zeros((1, n)), np.eye(1)]])
        self.Ba = np.vstack([B, np.zeros((1, 1))])
        self.Ca = np.hstack([C, np.ones((1, 1))])
        Qa = np.diag(list(qw * np.ones(n)) + [qb])
        self.La = kalman_gain(self.Aa, self.Ca, Qa, np.array([[rv]]))
        self.smith_delay = int(smith_delay)
        self.name = label or ("LQG bias-aug" + (f"+Smith({self.smith_delay})"
                                                if self.smith_delay else ""))
        self.reset()

    def reset(self):
        self.za = np.zeros(self.n + 1)
        self.u_hist = []

    def act(self, y, received, y_ref):
        if received:
            innov = y - float((self.Ca @ self.za).item())
            self.za = self.za + self.La.flatten() * innov
        x = self.za[:self.n]
        if self.smith_delay:
            for u in self.u_hist[-self.smith_delay:]:
                x = self.A @ x + self.B.flatten() * u
        x_ss, u_ss = steady_state_target(self.A, self.B, self.C, y_ref)
        u = saturate(u_ss - float((self.K @ (x - x_ss)).item()))
        self.za = self.Aa @ self.za + self.Ba.flatten() * u
        self.u_hist.append(u)
        if len(self.u_hist) > 64:
            self.u_hist.pop(0)
        return u


class LQGGated(LQGTuned):
    """Innovation gate. Treats an implausible measurement as a dropout.

    The standard robust fix for outliers. Without it a Kalman filter has
    unbounded influence functions, which is the one place where a plain
    filter is genuinely indefensible.
    """

    def __init__(self, model, gate=3.0, **kw):
        self.gate = gate
        super().__init__(model, **kw)
        self.name = kw.get("label") or f"LQG gated({gate:g}s)"
        self.S = None

    def reset(self):
        super().reset()
        self.innov_var = 1e-3

    def _update(self, y):
        innov = y - float((self.C @ self.xhat).item())
        # running estimate of the innovation scale, so the gate needs no oracle
        self.innov_var = 0.99 * self.innov_var + 0.01 * innov ** 2
        if abs(innov) <= self.gate * np.sqrt(self.innov_var + 1e-12):
            self.xhat = self.xhat + self.L.flatten() * innov


def build_strong_baselines(model, preset, dt=0.01, include_extras=True):
    """The classical set a referee would ask for, tuned for this preset."""
    t = TUNED.get(preset, DEFAULT_TUNING)
    out = [
        PID(model, dt=dt),
        LQGTuned(model, qw=t["qw"], rv=t["rv"], smith_delay=0),
        LQGTuned(model, qw=t["qw"], rv=t["rv"], smith_delay=t["smith"]),
    ]
    if include_extras:
        out += [
            LQGBiasAug(model, qw=t["qw"], rv=t["rv"], smith_delay=t["smith"]),
            LQGGated(model, qw=t["qw"], rv=t["rv"], smith_delay=t["smith"]),
        ]
    return out


if __name__ == "__main__":
    from evaluate import run_episode
    from sysid import identify
    from controllers import build_baselines

    model = identify(verbose=False)
    presets = ["clean", "loss_high", "drift_med", "drift_high", "delay_high", "severe"]
    print(f"{'preset':<12}{'old LQG':>10}{'old best':>10}{'new best':>10}"
          f"{'  winner of the new set':<28}")
    print("-" * 78)
    for p in presets:
        old = {}
        for c in build_baselines(model):
            old[c.name] = np.mean([run_episode(c, p, s)[0]["ise"] for s in range(20)])
        new = {}
        for c in build_strong_baselines(model, p):
            new[c.name] = np.mean([run_episode(c, p, s)[0]["ise"] for s in range(20)])
        bn = min(new, key=new.get)
        print(f"{p:<12}{old['LQG']:>10.3f}{min(old.values()):>10.3f}"
              f"{new[bn]:>10.3f}  {bn:<28}")
