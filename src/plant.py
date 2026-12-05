"""True plant: DC motor, position control.

Deliberately NOT a clean second-order system. It has Coulomb friction and
input saturation, so the linear model identified in sysid.py is a genuine
approximation. No controller is allowed to see these parameters.
"""
import numpy as np

# True parameters (hidden from every controller)
J = 0.01        # rotor inertia, kg m^2
B_VISC = 0.10   # viscous friction, N m s
TAU_C = 0.030   # Coulomb friction, N m
KT = 0.10       # torque constant, N m / A
KE = 0.10       # back-emf constant, V s / rad
R = 1.0         # armature resistance, ohm
L = 0.5         # armature inductance, H

V_MAX = 12.0    # input saturation, volts
V_DEADZONE = 0.4  # amplifier deadband, volts
ENCODER_CPR = 2000  # counts per revolution (measurement quantization)
DT = 0.01       # controller sample time, s (100 Hz)
SUBSTEPS = 10   # integration substeps per control step


def saturate(u, limit=V_MAX):
    return float(np.clip(u, -limit, limit))


def apply_deadzone(v, dz=V_DEADZONE):
    """Amplifier deadband: small commands produce no torque."""
    if abs(v) <= dz:
        return 0.0
    return v - np.sign(v) * dz


def encode(theta, cpr=ENCODER_CPR):
    """Quantize position the way an incremental encoder would."""
    step = 2.0 * np.pi / cpr
    return float(np.round(theta / step) * step)


def _deriv(x, v):
    theta, omega, i = x
    friction = B_VISC * omega + TAU_C * np.tanh(50.0 * omega)
    dtheta = omega
    domega = (KT * i - friction) / J
    di = (v - R * i - KE * omega) / L
    return np.array([dtheta, domega, di])


class DCMotor:
    """Continuous plant integrated with RK4 between control samples."""

    def __init__(self, x0=None, dt=DT, substeps=SUBSTEPS):
        self.dt = dt
        self.substeps = substeps
        self.reset(x0)

    def reset(self, x0=None):
        self.x = np.zeros(3) if x0 is None else np.array(x0, dtype=float)
        return self.x.copy()

    def step(self, v):
        """Apply voltage for one control period. Returns (state, saturated)."""
        v_cmd = float(v)
        v_applied = apply_deadzone(saturate(v_cmd))
        saturated = abs(v_cmd) > V_MAX + 1e-9
        h = self.dt / self.substeps
        x = self.x
        for _ in range(self.substeps):
            k1 = _deriv(x, v_applied)
            k2 = _deriv(x + 0.5 * h * k1, v_applied)
            k3 = _deriv(x + 0.5 * h * k2, v_applied)
            k4 = _deriv(x + h * k3, v_applied)
            x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.x = x
        return self.x.copy(), saturated

    @property
    def position(self):
        return float(self.x[0])
