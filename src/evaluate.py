"""Control metrics and the baseline experiment matrix.

Metrics are the ones a control reviewer reads first. Reward curves, if you
add them for the RL controller, belong in an appendix.
"""
import itertools
import json
import numpy as np

from plant import DCMotor, DT, encode, V_MAX
from noise2 import Channel, PRESETS
from controllers import build_baselines
from sysid import identify

EPISODE_STEPS = 400          # 4 seconds at 100 Hz
STEP_REFERENCE = 1.0         # rad


def metrics(y, u, y_ref, saturations, dt=DT, u_limit=V_MAX):
    """Control metrics for one episode.

    `saturations` is the plant's own flag, raised when the command it
    receives exceeds the actuator limit. For every controller in this study
    that flag is always False, because each one calls saturate() before
    returning u, so the plant only ever sees a command already inside the
    limit. Counting saturation from it gives zero on every run of every
    configuration, which is wrong: the input really does sit on the rail for
    most of a typical episode.

    saturation_steps therefore counts steps where the applied input is at
    the limit. The plant's flag is still accepted and returned separately as
    command_over_limit, so a controller that does not clip itself can still
    be told apart from one that does. Both plants use a limit of 12, volts
    on the servo and newtons on the two-mass system, which is the default.

    No result in the accompanying paper changed when this was corrected:
    saturation was recorded but never scored on.
    """
    y = np.asarray(y)
    err = y_ref - y
    band = 0.02 * abs(y_ref)
    outside = np.where(np.abs(err) > band)[0]
    settling = (outside[-1] + 1) * dt if len(outside) else 0.0
    overshoot = max(0.0, (y.max() - y_ref) / abs(y_ref) * 100.0)
    tail = slice(int(0.8 * len(y)), None)
    return dict(
        settling_time=float(settling),
        overshoot_pct=float(overshoot),
        steady_state_error=float(np.mean(np.abs(err[tail]))),
        ise=float(np.sum(err ** 2) * dt),
        control_effort=float(np.sum(np.asarray(u) ** 2) * dt),
        saturation_steps=int(np.sum(np.abs(np.asarray(u)) >= u_limit - 1e-9)),
        command_over_limit=int(np.sum(saturations)),
    )


def run_episode(controller, preset, seed, steps=EPISODE_STEPS, y_ref=STEP_REFERENCE):
    motor = DCMotor()
    channel = Channel(preset, seed=seed)
    controller.reset()
    ys, us, sats = [], [], []
    for _ in range(steps):
        y_true = encode(motor.position)
        y_meas, received = channel.transmit(y_true)
        u = controller.act(y_meas, received, y_ref)
        _, saturated = motor.step(u)
        ys.append(y_true)
        us.append(u)
        sats.append(saturated)
    return metrics(ys, us, y_ref, sats), np.array(ys), np.array(us)


def run_matrix(seeds=10, presets=None, verbose=True):
    model = identify(verbose=False)
    presets = presets or list(PRESETS)
    rows = []
    for preset, seed in itertools.product(presets, range(seeds)):
        for ctrl in build_baselines(model):
            m, _, _ = run_episode(ctrl, preset, seed)
            rows.append(dict(controller=ctrl.name, preset=preset, seed=seed, **m))
    if verbose:
        summarize(rows)
    return rows


def summarize(rows, metric="ise"):
    names = sorted({r["controller"] for r in rows})
    presets = list(dict.fromkeys(r["preset"] for r in rows))
    head = f"{'preset':<12}" + "".join(f"{n:>18}" for n in names)
    print(head)
    print("-" * len(head))
    for p in presets:
        line = f"{p:<12}"
        for n in names:
            vals = [r[metric] for r in rows if r["preset"] == p and r["controller"] == n]
            line += f"{np.mean(vals):>12.3f} +-{np.std(vals):>4.2f}"
        print(line)


if __name__ == "__main__":
    rows = run_matrix(seeds=5)
    with open("../results/baselines.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("\nsaved ../results/baselines.json")
