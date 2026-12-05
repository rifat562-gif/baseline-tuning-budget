"""Second plant: two-mass spring, position control of the far mass.

The DC servo in plant.py is essentially a well-damped integrator with
friction. If the budget findings only hold there, they are a property of that
plant rather than of the comparison. This one is chosen to be structurally
different in the ways that matter for state estimation:

  - two oscillatory mode pairs in the TRUE plant, at 2.25 and 5.12 rad/s,
    where the servo's identified model has three real poles. The fit does not
    recover both of them; see the note on order in sysid2.py
  - the measured mass is NOT the driven mass, so position is separated from
    the input by a flexible coupling and the plant is harder to observe
  - finite DC gain instead of the servo's near-integrator, so a static error
    does not integrate itself away

Kept deliberately parallel to plant.py: the same nonlinearities (Coulomb
friction, input saturation, amplifier deadband, encoder quantisation), the
same 100 Hz control rate with RK4 substeps, the same interface. Nothing
downstream has to know which plant it is driving.

Mass 1 is anchored to the frame by a soft spring and driven by the actuator.
Mass 2 hangs off it through a flexible coupling and carries the measured
encoder. So the plant is a stable two-mode oscillator rather than the servo's
integrator, which is the structural difference being tested.

On the damping. The first version of this plant had C_DAMP = 0.08, which gave
a genuinely lightly damped resonance and was uncontrollable here. The reason
is worth recording, because it constrains the experiment. This project's LQR
weights are fixed at q = 5e3, r = 1e-2 for every condition, and the budget
study searches only the filter. Under those weights the unconstrained optimal
input peaks near 600 units on BOTH plants, so the controller family rails
against its actuator limit by design. The servo tolerates that because it is
nearly an integrator: railing accelerates it toward the setpoint. A
near-undamped resonance instead turns the railing into a sustained limit cycle
(ISE 15.5, output ringing between -3.5 and +3.9, saturated 100% of the time).
The values below are the most oscillatory ones that this fixed LQR can hold
inside 12 N: continuous damping ratios 0.29 and 0.76, all four poles complex,
closed-loop ISE 0.41 with no steady ripple. Loosening them is not available
without changing q and r, and changing q and r would invalidate comparison
with the servo results already published.

State: [x1, v1, x2, v2]

  x1, v1   driven mass position and velocity
  x2, v2   measured mass position and velocity (the controlled output)

    python plant2.py          # step response and an open-loop sanity check
"""
import numpy as np

# True parameters (hidden from every controller)
M1 = 0.5         # driven mass, kg
M2 = 0.3         # measured mass, kg
K_GROUND = 5.0   # spring anchoring mass 1 to the frame, N/m
K_SPRING = 4.0   # coupling stiffness between the masses, N/m
C_DAMP = 1.2     # coupling damping, N s/m
B1 = 0.20        # viscous friction on mass 1, N s/m
B2 = 0.50        # viscous friction on mass 2, N s/m
F_COUL = 0.06    # Coulomb friction, N

F_MAX = 12.0     # input saturation, newtons
F_DEADZONE = 0.4  # actuator deadband, newtons
ENCODER_CPM = 2000  # counts per metre on the measured mass
DT = 0.01        # controller sample time, s (100 Hz)
SUBSTEPS = 10


def saturate(u, limit=F_MAX):
    return float(np.clip(u, -limit, limit))


def apply_deadzone(f, dz=F_DEADZONE):
    if abs(f) <= dz:
        return 0.0
    return f - np.sign(f) * dz


def encode(x, cpm=ENCODER_CPM):
    """Quantise position the way a linear encoder would."""
    step = 1.0 / cpm
    return float(np.round(x / step) * step)


def _deriv(s, f, p=None):
    m1, m2, kg, ks, cd, b1, b2, fc = p or (M1, M2, K_GROUND, K_SPRING,
                                           C_DAMP, B1, B2, F_COUL)
    x1, v1, x2, v2 = s
    f_spring = ks * (x1 - x2) + cd * (v1 - v2)
    fric1 = b1 * v1 + fc * np.tanh(50.0 * v1)
    fric2 = b2 * v2 + fc * np.tanh(50.0 * v2)
    a1 = (f - f_spring - fric1 - kg * x1) / m1
    a2 = (f_spring - fric2) / m2
    return np.array([v1, a1, v2, a2])


class TwoMassSpring:
    """Continuous plant integrated with RK4 between control samples.

    The physical parameters are constructor arguments defaulting to the
    module constants, so the parameter study that chose them can be rerun
    without editing this file. Nothing downstream passes them; every
    experiment uses TwoMassSpring() and therefore the defaults.
    """

    def __init__(self, x0=None, dt=DT, substeps=SUBSTEPS, m1=M1, m2=M2,
                 k_ground=K_GROUND, k_spring=K_SPRING, c_damp=C_DAMP,
                 b1=B1, b2=B2, f_coul=F_COUL):
        self.dt = dt
        self.substeps = substeps
        self.p = (m1, m2, k_ground, k_spring, c_damp, b1, b2, f_coul)
        self.reset(x0)

    def reset(self, x0=None):
        self.x = np.zeros(4) if x0 is None else np.array(x0, dtype=float)
        return self.x.copy()

    def step(self, f):
        """Apply force for one control period. Returns (state, saturated)."""
        f_cmd = float(f)
        f_applied = apply_deadzone(saturate(f_cmd))
        saturated = abs(f_cmd) > F_MAX + 1e-9
        h = self.dt / self.substeps
        s = self.x
        p = self.p
        for _ in range(self.substeps):
            k1 = _deriv(s, f_applied, p)
            k2 = _deriv(s + 0.5 * h * k1, f_applied, p)
            k3 = _deriv(s + 0.5 * h * k2, f_applied, p)
            k4 = _deriv(s + h * k3, f_applied, p)
            s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.x = s
        return self.x.copy(), saturated

    @property
    def position(self):
        """The CONTROLLED output: position of the far mass."""
        return float(self.x[2])


if __name__ == "__main__":
    import math
    A = M1 * M2
    B = -((K_GROUND + K_SPRING) * M2 + K_SPRING * M1)
    Cc = (K_GROUND + K_SPRING) * K_SPRING - K_SPRING ** 2
    disc = math.sqrt(B * B - 4 * A * Cc)
    slow = math.sqrt((-B - disc) / (2 * A))
    fast = math.sqrt((-B + disc) / (2 * A))
    print(f"modes: {slow:.2f} rad/s ({slow/(2*math.pi):.2f} Hz) and "
          f"{fast:.2f} rad/s ({fast/(2*math.pi):.2f} Hz)")
    print(f"steady force to hold a 1 unit step: {K_GROUND:.1f} N "
          f"of a {F_MAX:.0f} N budget")
    print(f"control rate {1/DT:.0f} Hz, {2*math.pi/fast/DT:.0f} samples "
          f"per fast oscillation\n")

    p = TwoMassSpring()
    print(f"{'t (s)':>7}{'x1':>10}{'x2':>10}{'encoded x2':>13}")
    for k in range(400):
        p.step(4.0)
        if k % 40 == 39:
            print(f"{(k+1)*DT:>7.2f}{p.x[0]:>10.4f}{p.x[2]:>10.4f}"
                  f"{encode(p.position):>13.4f}")
    print("\nopen loop the far mass overshoots to about 0.98 under a 4 N step "
          "and rings down to 0.71, so both modes are visible in the output. "
          "The servo's response is monotone.")
