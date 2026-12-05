"""Baseline controllers, designed on the IDENTIFIED model only.

Order matters here. If a learned controller cannot beat a properly tuned LQG
with delay compensation, that is the result and it should be reported.
"""
import numpy as np
from scipy.linalg import solve_discrete_are

from plant import V_MAX, saturate


def lqr_gain(A, B, Q, R):
    P = solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(B.T @ P @ B + R, B.T @ P @ A)


def kalman_gain(A, C, Qw, Rv):
    P = solve_discrete_are(A.T, C.T, Qw, Rv)
    return P @ C.T @ np.linalg.inv(C @ P @ C.T + Rv)


def steady_state_target(A, B, C, y_ref):
    """Solve for (x_ss, u_ss) giving y_ss = y_ref, for setpoint tracking."""
    n = A.shape[0]
    M = np.block([[A - np.eye(n), B], [C, np.zeros((1, 1))]])
    rhs = np.concatenate([np.zeros(n), [y_ref]])
    sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    return sol[:n], float(sol[n])


class PID:
    """Position PID on the raw (imputed) measurement. No model used."""

    name = "PID"

    def __init__(self, model, kp=40.0, ki=6.0, kd=3.0, dt=0.01):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_err = None
        self.last_y = 0.0

    def act(self, y, received, y_ref):
        if not received:
            y = self.last_y          # last-observation carry-forward
        self.last_y = y
        err = y_ref - y
        self.integral = np.clip(self.integral + err * self.dt, -50, 50)
        deriv = 0.0 if self.prev_err is None else (err - self.prev_err) / self.dt
        self.prev_err = err
        return saturate(self.kp * err + self.ki * self.integral + self.kd * deriv)


class LQRFullState:
    """Upper bound: LQR with perfect state access. Immune to the channel."""

    name = "LQR (full state)"

    def __init__(self, model, q=5e3, r=1e-2):
        A, B, C = model["A"], model["B"], model["C"]
        self.A, self.B, self.C = A, B, C
        Q = q * (C.T @ C) + 1e-4 * np.eye(A.shape[0])
        self.K = lqr_gain(A, B, Q, np.array([[r]]))
        self.reset()

    def reset(self):
        self.x = np.zeros(self.A.shape[0])

    def act_full(self, x_model, y_ref):
        x_ss, u_ss = steady_state_target(self.A, self.B, self.C, y_ref)
        u = u_ss - float((self.K @ (x_model - x_ss)).item())
        return saturate(u)


class LQG:
    """LQR plus Kalman filter. Skips the update step when nothing arrives."""

    name = "LQG"

    def __init__(self, model, q=5e3, r=1e-2, qw=1e-4, rv=1e-4, smith_delay=0):
        A, B, C = model["A"], model["B"], model["C"]
        self.A, self.B, self.C = A, B, C
        n = A.shape[0]
        Q = q * (C.T @ C) + 1e-4 * np.eye(n)
        self.K = lqr_gain(A, B, Q, np.array([[r]]))
        self.L = kalman_gain(A, C, qw * np.eye(n), np.array([[rv]]))
        self.smith_delay = int(smith_delay)
        if self.smith_delay:
            self.name = f"LQG + Smith({self.smith_delay})"
        self.reset()

    def reset(self):
        self.xhat = np.zeros(self.A.shape[0])
        self.u_hist = []

    def _smith_correct(self, xhat):
        """Roll the estimate forward through the known past inputs."""
        x = xhat.copy()
        for u in self.u_hist[-self.smith_delay:]:
            x = self.A @ x + self.B.flatten() * u
        return x

    def act(self, y, received, y_ref):
        if received:
            innov = y - float((self.C @ self.xhat).item())
            self.xhat = self.xhat + self.L.flatten() * innov
        x_used = self._smith_correct(self.xhat) if self.smith_delay else self.xhat
        x_ss, u_ss = steady_state_target(self.A, self.B, self.C, y_ref)
        u = saturate(u_ss - float((self.K @ (x_used - x_ss)).item()))
        self.xhat = self.A @ self.xhat + self.B.flatten() * u   # predict
        self.u_hist.append(u)
        if len(self.u_hist) > 64:
            self.u_hist.pop(0)
        return u


def build_baselines(model, dt=0.01):
    return [
        PID(model, dt=dt),
        LQG(model),
        LQG(model, smith_delay=5),
    ]
