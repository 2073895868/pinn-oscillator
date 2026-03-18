import numpy as np


def damped_harmonic_oscillator_rhs(t, y, damping=0.0):
    """
    y = [x, v]
    x' = v
    v' = -2*damping*v - x
    """
    x, v = y
    return np.array([v, -2.0 * damping * v - x], dtype=np.float64)


def harmonic_oscillator_rhs(t, y):
    """
    Backward-compatible RHS for the undamped case.
    """
    return damped_harmonic_oscillator_rhs(t, y, damping=0.0)


def rk4_step(f, t, y, dt):
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def solve_rk4(f, y0, t):
    """
    Args:
        f: RHS function f(t, y)
        y0: initial state, shape (2,)
        t: time grid, shape (N,)

    Returns:
        y: shape (N, 2)
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.zeros((len(t), len(y0)), dtype=np.float64)
    y[0] = y0

    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        y[i + 1] = rk4_step(f, t[i], y[i], dt)

    return y
