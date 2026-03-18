import numpy as np


def exact_solution(
    t: np.ndarray,
    damping: float = 0.0,
    x0: float = 1.0,
    v0: float = 0.0,
):
    """
    Exact solution for underdamped harmonic oscillator:
        x''(t) + 2*damping*x'(t) + x(t) = 0

    This closed form is valid for 0 <= damping < 1.
    """
    if not (0.0 <= damping < 1.0):
        raise ValueError("exact_solution supports underdamped case only: 0 <= damping < 1.")

    t = np.asarray(t, dtype=np.float64)
    omega_d = np.sqrt(1.0 - damping**2)
    a = x0
    b = (v0 + damping * x0) / omega_d

    exp_term = np.exp(-damping * t)
    cos_term = np.cos(omega_d * t)
    sin_term = np.sin(omega_d * t)

    x = exp_term * (a * cos_term + b * sin_term)
    v = exp_term * (
        -damping * (a * cos_term + b * sin_term)
        + (-a * omega_d * sin_term + b * omega_d * cos_term)
    )
    return x, v


def make_dataset(
    t0: float = 0.0,
    t1: float = 20.0,
    n_points: int = 200,
    damping: float = 0.0,
    x0: float = 1.0,
    v0: float = 0.0,
):
    """
    Returns:
        t: shape (n_points,)
        y: shape (n_points, 2), where y[:,0]=x, y[:,1]=v
    """
    t = np.linspace(t0, t1, n_points, dtype=np.float32)
    x, v = exact_solution(t, damping=damping, x0=x0, v0=v0)
    y = np.stack([x, v], axis=1).astype(np.float32)
    return t, y
