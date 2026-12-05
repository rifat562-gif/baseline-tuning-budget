"""System identification for the two-mass spring.

Same contract as sysid.py: excite the true plant, fit a discrete ARX model by
least squares, return it in observable canonical form. Controllers only ever
see this model, and the mismatch against the true plant is part of the
experiment.

Three differences from the servo, all deliberate:

  na = 6, not 3. The plant is fourth order, so four is the structural minimum,
  but a controller built on the fourth-order fit wanders badly: ISE 1.66,
  against 0.40 for the exactly discretised plant. Six brings that to 0.33.

  Be clear about WHY six is better, because the obvious explanation is wrong.
  It is not that six recovers the plant's second mode. It does not. The true
  plant has two slow oscillatory pairs, at 2.25 and 5.12 rad/s. The
  sixth-order fit finds one physical pair at 2.17 rad/s and approximates
  everything else with fast real poles plus one pair at 204 rad/s, which
  decays in 0.04 s and is an artifact of the extra order, not a mode. So the
  extra order buys a better overall approximation, not the missing mode. The
  identified model remains structurally wrong about this plant, and that
  mismatch is part of the experiment rather than a defect to be removed.

  The order was NOT chosen by a fit criterion, because none of them stop
  here. Residual variance, AIC, BIC and validation residual on independent
  data all improve monotonically to na = 10, the largest order tried: the
  residual is dominated by encoder quantisation and the plant's
  nonlinearities, not by unmodelled linear dynamics, so the criteria are
  measuring how well the extra poles absorb noise. Order is therefore fixed
  structurally and stated, rather than selected.

  The excitation has to reach the resonance. The servo's PRBS held each level
  for 8 samples, which excites up to roughly 6 Hz but puts most of its energy
  low. Here the hold times are shortened, a chirp is added so there is energy
  at and above the resonance, and sustained levels are added so the static
  gain is not pure extrapolation.

  The static gain is measured, not fitted. See measure_static_gain.

    python sysid2.py
"""
import numpy as np

from plant2 import TwoMassSpring, DT, encode


def prbs(n, amplitude=6.0, hold=4, rng=None):
    rng = rng or np.random.default_rng(0)
    levels = rng.choice([-amplitude, amplitude], size=int(np.ceil(n / hold)))
    return np.repeat(levels, hold)[:n]


def chirp(n, f0=0.2, f1=8.0, amplitude=5.0, dt=DT):
    """Linear sweep, so the resonance is certainly excited."""
    t = np.arange(n) * dt
    T = max(t[-1], 1e-9)
    phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / T * t ** 2)
    return amplitude * np.sin(phase)


def steps(n, levels=(4.0, -2.0, 6.0, -5.0)):
    """Sustained non-zero-mean levels.

    A zero-mean excitation carries no information about the static gain, and
    for a plant with two near-unit discrete poles the gain the fit extrapolates
    can be badly wrong while the fit looks excellent. The first version of this
    file used only PRBS and a chirp: fit 99.93%, identified DC gain 0.016 m/N
    against a true 0.200. A controller built on that model asked for 64 N to
    hold a 1 unit step, railed its 12 N actuator and never tracked anything.
    These held levels are what pin the gain down.

    Each level has to be held past the plant's own settling time or the fit
    still extrapolates. The slow mode is 2.25 rad/s at damping 0.29, so
    settling takes about 5 / (0.29 x 2.25) = 7.7 s, which is 770 samples. Four
    levels of 1000 samples clear that; six levels of 250 did not, and left the
    gain 1.8x low.
    """
    per = max(1, n // len(levels))
    return np.repeat(np.array(levels, dtype=float), per)[:n]


def collect_identification_data(n=12000, seed=0):
    rng = np.random.default_rng(seed)
    n1 = n // 4          # broadband
    n2 = n // 6          # sweeps the resonance
    n3 = 4000            # static gain: four levels held past settling
    u = np.concatenate([
        prbs(n1, amplitude=6.0, hold=4, rng=rng),
        chirp(n2, f0=0.2, f1=8.0, amplitude=5.0),
        steps(n3),
        prbs(n - n1 - n2 - n3, amplitude=3.0, hold=12, rng=rng),
    ])
    plant = TwoMassSpring()
    y = np.zeros(len(u))
    for k, f in enumerate(u):
        plant.step(f)
        y[k] = encode(plant.position)
    return u, y


NA = 6   # see the note on order in the module docstring


def fit_arx(u, y, na=NA, nb=NA):
    """y[k] = -sum a_i y[k-i] + sum b_j u[k-j]."""
    n0 = max(na, nb)
    rows, targets = [], []
    for k in range(n0, len(y)):
        row = ([-y[k - i] for i in range(1, na + 1)]
               + [u[k - j] for j in range(1, nb + 1)])
        rows.append(row)
        targets.append(y[k])
    Phi, Y = np.array(rows), np.array(targets)
    theta, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    a, b = theta[:na], theta[na:]
    pred = Phi @ theta
    fit = 100.0 * (1.0 - np.linalg.norm(Y - pred) / np.linalg.norm(Y - Y.mean()))
    return a, b, fit


def arx_to_ss(a, b):
    """Observable canonical form, matching sysid.arx_to_ss for any order."""
    n = len(a)
    A = np.zeros((n, n))
    A[:, 0] = -a
    A[:-1, 1:] = np.eye(n - 1)
    B = np.array(b, dtype=float).reshape(n, 1)
    C = np.zeros((1, n))
    C[0, 0] = 1.0
    return A, B, C


def measure_static_gain(force=5.0, settle=4000):
    """Hold a known force until the plant stops moving. One extra experiment.

    The ARX fit cannot pin this down. Both of this plant's discrete poles sit
    between 0.993 and 0.998, and the static gain of an ARX model is
    sum(b) / (1 + sum(a)), whose denominator is then a small difference of
    numbers near 1. The map from coefficients to static gain is ill
    conditioned, so residuals far too small to see in the fit move the gain by
    factors. Measured on this plant: encoder quantisation alone drives the
    identified gain from 3.63x the truth down to 0.69x, and the fit changes
    only from 99.9995% to 99.9395%. No fit quality, no model order and no
    choice of excitation fixes that, because the information is not in the fit
    criterion to begin with.

    So the static gain is measured instead of extrapolated, which is what a
    designer with the hardware in front of them would do: command a constant
    force, wait, read the encoder. It is the same kind of open-loop experiment
    as the excitation above and costs one extra run.
    """
    plant = TwoMassSpring()
    for _ in range(settle):
        plant.step(force)
    return encode(plant.position) / force


def identify(seed=0, verbose=True, match_static_gain=True):
    u, y = collect_identification_data(seed=seed)
    a, b, fit = fit_arx(u, y)
    A, B, C = arx_to_ss(a, b)

    g_model = raw_gain = float(
        (C @ np.linalg.solve(np.eye(len(a)) - A, B)).ravel()[0])
    g_meas = measure_static_gain()
    if match_static_gain and abs(g_model) > 1e-12:
        B = B * (g_meas / g_model)
        g_model = g_meas

    if verbose:
        print(f"static gain: ARX implies {raw_gain:.4f}, measured "
              f"{g_meas:.4f} m/N, B rescaled by {g_meas/raw_gain:.2f}")
        poles = np.linalg.eigvals(A)
        print(f"ARX fit on identification data: {fit:.2f}%")
        print("identified discrete poles:", np.round(poles, 4))
        print(f"largest pole magnitude {np.abs(poles).max():.4f}")
        # Sorted by magnitude, because the fast-decaying pairs an
        # over-parameterised fit adds are artifacts and reporting one of those
        # as "the resonance" is worse than reporting nothing. The true modes
        # are the slowest ones, at 2.25 and 5.12 rad/s.
        osc = sorted((p for p in poles if p.imag > 1e-9),
                     key=lambda p: -abs(p))
        if osc:
            for p in osc:
                w = abs(np.angle(p)) / DT
                tau = -DT / np.log(max(abs(p), 1e-12))
                print(f"  oscillatory pair at {w:>6.2f} rad/s "
                      f"({w/(2*np.pi):>5.2f} Hz), decay time {tau:>6.2f} s"
                      + ("   <- physical" if abs(p) > 0.95 else
                         "   (fast artifact of the extra order)"))
        else:
            print("WARNING: no oscillatory pole pair. The excitation did not "
                  "reach the resonance, or the order is too low.")
    return dict(A=A, B=B, C=C, a=a, b=b, fit=fit, dt=DT,
                static_gain=g_model, static_gain_arx=raw_gain,
                static_gain_measured=g_meas)


if __name__ == "__main__":
    model = identify()
    print("\nA =\n", np.round(model["A"], 5))
    print("B =\n", np.round(model["B"], 6))
