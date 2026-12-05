"""System identification.

Excite the true plant, fit a discrete ARX model by least squares, and put it
in observable canonical state-space form. Controllers are designed on THIS
model only. The mismatch against the true plant is part of the experiment.
"""
import numpy as np

from plant import DCMotor, DT, encode


def prbs(n, amplitude=6.0, hold=8, rng=None):
    rng = rng or np.random.default_rng(0)
    levels = rng.choice([-amplitude, amplitude], size=int(np.ceil(n / hold)))
    return np.repeat(levels, hold)[:n]


def collect_identification_data(n=4000, seed=0):
    """Multi-level PRBS plus steps, so both fast and slow modes are excited."""
    rng = np.random.default_rng(seed)
    u = np.concatenate([
        prbs(n // 2, amplitude=6.0, hold=8, rng=rng),
        prbs(n // 4, amplitude=3.0, hold=25, rng=rng),
        np.repeat([4.0, -4.0, 8.0, -2.0], (n - n // 2 - n // 4) // 4),
    ])
    motor = DCMotor()
    y = np.zeros(len(u))
    for k, v in enumerate(u):
        motor.step(v)
        y[k] = encode(motor.position)
    return u, y


def fit_arx(u, y, na=3, nb=3):
    """y[k] = -sum a_i y[k-i] + sum b_j u[k-j]."""
    n0 = max(na, nb)
    rows, targets = [], []
    for k in range(n0, len(y)):
        row = [-y[k - i] for i in range(1, na + 1)] + [u[k - j] for j in range(1, nb + 1)]
        rows.append(row)
        targets.append(y[k])
    Phi = np.array(rows)
    Y = np.array(targets)
    theta, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    a = theta[:na]
    b = theta[na:]
    resid = Y - Phi @ theta
    fit = 100.0 * (1.0 - np.linalg.norm(resid) / np.linalg.norm(Y - Y.mean()))
    return a, b, fit


def arx_to_ss(a, b):
    """Observable canonical form. Returns A, B, C (y = C x)."""
    n = len(a)
    A = np.zeros((n, n))
    A[:, 0] = -a
    A[:-1, 1:] = np.eye(n - 1)
    B = np.array(b, dtype=float).reshape(n, 1)
    C = np.zeros((1, n))
    C[0, 0] = 1.0
    return A, B, C


def identify(seed=0, verbose=True):
    u, y = collect_identification_data(seed=seed)
    a, b, fit = fit_arx(u, y)
    A, B, C = arx_to_ss(a, b)
    if verbose:
        poles = np.linalg.eigvals(A)
        print(f"ARX fit on identification data: {fit:.2f}%")
        print("identified discrete poles:", np.round(poles, 4))
    return dict(A=A, B=B, C=C, a=a, b=b, fit=fit, dt=DT)


if __name__ == "__main__":
    model = identify()
    print("A =\n", np.round(model["A"], 5))
    print("B =\n", np.round(model["B"], 6))
