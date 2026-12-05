"""Adaptive classical baselines, for the one condition where the fixed filter
is structurally the wrong tool.

A reviewer's objection to the regime_mixed result: the channel's statistics
change inside the episode, so the strongest classical competitor is not a
filter tuned to a single operating point but one that tracks the change. Two
standard answers, neither of which needs training:

  LQG adaptive(R)   innovation-based estimation of the measurement covariance.
                    S = C P C' + Rv is the innovation covariance, so a running
                    estimate of E[innov^2] minus C P C' gives Rv directly.
                    Myers-Tapley / Mehra, with a positive floor.

  LQG IMM(n)        interacting multiple model: a bank of Kalman filters at
                    different Rv, a Markov prior over which is live, and
                    likelihood-weighted mixing each step. The textbook answer
                    to a regime-switching observation channel.

Both run a time-varying covariance recursion rather than a precomputed steady
state gain, because a gain that adapts is the entire point. Both reuse the LQR
gain, the Smith compensation and the reference handling of LQGTuned, so the
only thing that differs from the tuned baseline is the filter.

strong_baselines.py is left alone: it produced the numbers already in the
paper and should not be edited to add these.

    python adaptive_baselines.py          # score against the tuned baseline
"""
import numpy as np

from plant import saturate
from controllers import lqr_gain, steady_state_target
from strong_baselines import TUNED, DEFAULT_TUNING

RV_FLOOR = 1e-7
P_CEIL = 1e6


def _sym(P):
    return 0.5 * (P + P.T)


class _LQGBase:
    """Shared LQR, reference handling and Smith compensation."""

    def __init__(self, model, q=5e3, r=1e-2, smith_delay=0):
        A, B, C = model["A"], model["B"], model["C"]
        self.A, self.B, self.C = A, B, C
        self.n = n = A.shape[0]
        Q = q * (C.T @ C) + 1e-4 * np.eye(n)
        self.K = lqr_gain(A, B, Q, np.array([[r]]))
        self.smith_delay = int(smith_delay)

    def _control(self, x, y_ref):
        if self.smith_delay:
            for u in self.u_hist[-self.smith_delay:]:
                x = self.A @ x + self.B.flatten() * u
        x_ss, u_ss = steady_state_target(self.A, self.B, self.C, y_ref)
        u = saturate(u_ss - float((self.K @ (x - x_ss)).item()))
        self.u_hist.append(u)
        if len(self.u_hist) > 64:
            self.u_hist.pop(0)
        return u


class LQGAdaptiveR(_LQGBase):
    """Kalman filter that estimates its own measurement covariance online.

    window controls the forgetting factor on E[innov^2]. The estimate is only
    updated on steps where a sample actually arrived, so dropouts do not drag
    it toward zero.
    """

    def __init__(self, model, qw=1e-4, rv0=1e-4, window=50, smith_delay=0,
                 label=None):
        super().__init__(model, smith_delay=smith_delay)
        self.Qw = qw * np.eye(self.n)
        self.rv0 = rv0
        self.lam = 1.0 - 1.0 / float(window)
        self.name = label or f"LQG adaptive(R,w={window})"
        self.reset()

    def reset(self):
        self.xhat = np.zeros(self.n)
        self.P = np.eye(self.n)
        self.rv = self.rv0
        self.s2 = self.rv0          # running E[innov^2]
        self.seen = 0
        self.u_hist = []

    def act(self, y, received, y_ref):
        C = self.C
        if received:
            innov = y - float((C @ self.xhat).item())
            self.s2 = self.lam * self.s2 + (1.0 - self.lam) * innov ** 2
            self.seen += 1
            # S = C P C' + Rv  =>  Rv = E[innov^2] - C P C'
            cpc = float((C @ self.P @ C.T).item())
            if self.seen > 5:
                self.rv = max(self.s2 - cpc, RV_FLOOR)
            S = cpc + self.rv
            Kf = (self.P @ C.T / S).flatten()
            self.xhat = self.xhat + Kf * innov
            self.P = _sym((np.eye(self.n) - np.outer(Kf, C)) @ self.P)
        u = self._control(self.xhat.copy(), y_ref)
        self.xhat = self.A @ self.xhat + self.B.flatten() * u
        self.P = _sym(self.A @ self.P @ self.A.T + self.Qw)
        np.clip(self.P, -P_CEIL, P_CEIL, out=self.P)
        return u


class LQGIMM(_LQGBase):
    """Interacting multiple model over a bank of measurement covariances.

    bank is the list of Rv the modes assume. stay is the Markov probability of
    remaining in the current mode; the remainder is spread uniformly. With a
    mean dwell of 50 steps the switch probability is about 0.02, so stay=0.95
    is deliberately a little pessimistic rather than fitted to the generator.
    """

    def __init__(self, model, qw=1e-4, bank=(1e-6, 1e-4, 1e-2, 5e-1),
                 stay=0.95, smith_delay=0, label=None):
        super().__init__(model, smith_delay=smith_delay)
        self.Qw = qw * np.eye(self.n)
        self.bank = tuple(float(b) for b in bank)
        self.m = len(self.bank)
        off = (1.0 - stay) / (self.m - 1)
        self.Pi = np.full((self.m, self.m), off)
        np.fill_diagonal(self.Pi, stay)
        self.name = label or f"LQG IMM({self.m})"
        self.reset()

    def reset(self):
        self.x = [np.zeros(self.n) for _ in range(self.m)]
        self.Pc = [np.eye(self.n) for _ in range(self.m)]
        self.w = np.full(self.m, 1.0 / self.m)
        self.u_hist = []

    def _mix(self):
        """IMM mixing: each mode starts from a weighted blend of all modes."""
        cbar = self.Pi.T @ self.w                      # predicted mode prob
        cbar = np.maximum(cbar, 1e-12)
        mu = (self.Pi * self.w[:, None]) / cbar[None, :]   # mu[i,j]
        xm, Pm = [], []
        for j in range(self.m):
            xj = sum(mu[i, j] * self.x[i] for i in range(self.m))
            Pj = np.zeros((self.n, self.n))
            for i in range(self.m):
                d = self.x[i] - xj
                Pj = Pj + mu[i, j] * (self.Pc[i] + np.outer(d, d))
            xm.append(xj)
            Pm.append(_sym(Pj))
        return xm, Pm, cbar

    def act(self, y, received, y_ref):
        C = self.C
        xm, Pm, cbar = self._mix()
        if received:
            like = np.zeros(self.m)
            for j in range(self.m):
                innov = y - float((C @ xm[j]).item())
                S = float((C @ Pm[j] @ C.T).item()) + self.bank[j]
                S = max(S, 1e-12)
                like[j] = np.exp(-0.5 * innov ** 2 / S) / np.sqrt(2 * np.pi * S)
                Kf = (Pm[j] @ C.T / S).flatten()
                self.x[j] = xm[j] + Kf * innov
                self.Pc[j] = _sym((np.eye(self.n) - np.outer(Kf, C)) @ Pm[j])
            w = cbar * like
            self.w = w / w.sum() if w.sum() > 1e-300 else cbar
        else:
            # nothing arrived: modes coast, weights follow the prior only
            self.x, self.Pc, self.w = xm, Pm, cbar

        xc = sum(self.w[j] * self.x[j] for j in range(self.m))
        u = self._control(xc.copy(), y_ref)
        for j in range(self.m):
            self.x[j] = self.A @ self.x[j] + self.B.flatten() * u
            self.Pc[j] = _sym(self.A @ self.Pc[j] @ self.A.T + self.Qw)
            np.clip(self.Pc[j], -P_CEIL, P_CEIL, out=self.Pc[j])
        return u


def build_adaptive_baselines(model, preset):
    """The two adaptive filters, sharing the tuned qw and Smith setting."""
    t = TUNED.get(preset, DEFAULT_TUNING)
    return [
        LQGAdaptiveR(model, qw=t["qw"], rv0=t["rv"], window=50,
                     smith_delay=t["smith"]),
        LQGIMM(model, qw=t["qw"], smith_delay=t["smith"]),
    ]


if __name__ == "__main__":
    import json
    import os
    import numpy as np
    from sysid import identify
    from evaluate import run_episode
    from strong_baselines import build_strong_baselines

    SEEDS = range(20)
    PRESETS = ["clean", "loss_high", "drift_low", "drift_med", "drift_high",
               "delay_high", "severe", "regime_mixed", "regime_hard"]
    model = identify(verbose=False)
    rows = {}
    print(f"{'preset':<14}{'tuned best':>12}{'adaptive(R)':>13}{'IMM(4)':>10}"
          f"   {'winner':<26}")
    print("-" * 78)
    for p in PRESETS:
        scores = {}
        for c in build_strong_baselines(model, p) + build_adaptive_baselines(model, p):
            c.reset()
            scores[c.name] = float(np.mean(
                [run_episode(c, p, s)[0]["ise"] for s in SEEDS]))
        fixed = {k: v for k, v in scores.items() if "adaptive" not in k
                 and "IMM" not in k}
        best_fixed = min(fixed, key=fixed.get)
        ad = [k for k in scores if "adaptive" in k][0]
        imm = [k for k in scores if "IMM" in k][0]
        win = min(scores, key=scores.get)
        rows[p] = scores
        print(f"{p:<14}{fixed[best_fixed]:>12.3f}{scores[ad]:>13.3f}"
              f"{scores[imm]:>10.3f}   {win:<26}")
    out = os.path.join(os.path.dirname(__file__), "..", "results",
                       "adaptive_baselines.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print("\nwrote", out)
