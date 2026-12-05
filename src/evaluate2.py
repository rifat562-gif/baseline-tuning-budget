"""Plant-agnostic episode runner.

evaluate.run_episode hardcodes DCMotor. Adding a second plant by copying that
file would leave two drifting copies of the metrics, which is how the two
versions of a result stop agreeing. Instead this takes the plant as a
parameter and reuses evaluate.metrics unchanged, so both plants are scored by
exactly the same code.

A plant only has to provide: reset(), step(u) -> (state, saturated), a
.position property, and an encode() for its own sensor quantisation.

    from evaluate2 import make_runner
    run = make_runner("servo")      # or "twomass"
    m, y, u = run(controller, "drift_high", seed=0)

Verified against evaluate.run_episode: for the servo the two give identical
results, so nothing already published changes.

Which metrics compare across plants. ISE, settling time, overshoot and steady
state error are all expressed against the same unit setpoint on both plants,
so they do compare. control_effort is sum(u^2) dt, which is volts squared on
the servo and newtons squared on the two-mass spring. Those numbers must never
be compared or pooled across plants; within one plant they are fine.
"""
import numpy as np

from evaluate import metrics, EPISODE_STEPS, STEP_REFERENCE
from noise2 import Channel

PLANTS = {}


def _register(name, plant_cls, encode_fn, sysid_fn, dt, u_max):
    PLANTS[name] = dict(plant=plant_cls, encode=encode_fn,
                        identify=sysid_fn, dt=dt, u_max=u_max)


def _load():
    if PLANTS:
        return
    from plant import DCMotor, encode as enc1, DT as dt1, V_MAX
    from sysid import identify as id1
    _register("servo", DCMotor, enc1, id1, dt1, V_MAX)
    from plant2 import TwoMassSpring, encode as enc2, DT as dt2, F_MAX
    from sysid2 import identify as id2
    _register("twomass", TwoMassSpring, enc2, id2, dt2, F_MAX)


def make_runner(plant_name):
    """Return a run_episode bound to one plant."""
    _load()
    spec = PLANTS[plant_name]
    PlantCls, encode, dt = spec["plant"], spec["encode"], spec["dt"]

    def run_episode(controller, preset, seed,
                    steps=EPISODE_STEPS, y_ref=STEP_REFERENCE):
        plant = PlantCls()
        channel = Channel(preset, seed=seed)
        controller.reset()
        ys, us, sats = [], [], []
        for _ in range(steps):
            y_true = encode(plant.position)
            y_meas, received = channel.transmit(y_true)
            u = controller.act(y_meas, received, y_ref)
            _, saturated = plant.step(u)
            ys.append(y_true)
            us.append(u)
            sats.append(saturated)
        return metrics(ys, us, y_ref, sats, dt=dt), np.array(ys), np.array(us)

    return run_episode


def identify_for(plant_name, **kw):
    _load()
    return PLANTS[plant_name]["identify"](**kw)


if __name__ == "__main__":
    # 1. the servo path must reproduce evaluate.run_episode exactly
    from evaluate import run_episode as original
    from strong_baselines import LQGTuned
    from sysid import identify as id1

    m1 = id1(verbose=False)
    run = make_runner("servo")
    same = True
    for preset in ("clean", "drift_high", "severe"):
        for s in (0, 3):
            a = original(LQGTuned(m1, qw=1e-6, rv=1e-4, smith_delay=5), preset, s)[0]
            b = run(LQGTuned(m1, qw=1e-6, rv=1e-4, smith_delay=5), preset, s)[0]
            if any(abs(a[k] - b[k]) > 1e-12 for k in a):
                same = False
                print(f"  MISMATCH {preset} seed {s}")
    print("servo path identical to evaluate.run_episode:", same)

    # 2. does a controller designed on the identified model control plant 2?
    from sysid2 import identify as id2
    m2 = id2(verbose=False)
    run2 = make_runner("twomass")
    print(f"\n{'preset':<12}{'qw':>8}{'rv':>8}{'ISE':>9}{'final y':>9}{'rail%':>7}")
    best = None
    for qw in (1e-4, 1e-2, 1.0):
        for rv in (1e-6, 1e-4, 1e-2):
            try:
                c = LQGTuned(m2, qw=qw, rv=rv, smith_delay=5)
                mm, y, u = run2(c, "clean", 0)
            except Exception as e:
                print(f"{'clean':<12}{qw:>8g}{rv:>8g}   failed: {type(e).__name__}")
                continue
            rail = 100 * np.mean(np.abs(u) > 11.999)
            print(f"{'clean':<12}{qw:>8g}{rv:>8g}{mm['ise']:>9.3f}"
                  f"{y[-1]:>9.3f}{rail:>7.1f}")
            if best is None or mm["ise"] < best[0]:
                best = (mm["ise"], qw, rv)
    if best:
        print(f"\nbest of this coarse sweep: ISE {best[0]:.3f} at "
              f"qw={best[1]:g}, rv={best[2]:g}")
        print("the plant is controllable from the identified model"
              if best[0] < 2.0 else
              "WARNING: nothing tracks. The model or the scaling is wrong.")
