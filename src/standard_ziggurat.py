"""Standard equal-mass ziggurat table construction for any monotone decreasing density."""

import numpy as np
from scipy.optimize import brentq


def compute_ziggurat_table(density, n=256):
    """Compute the equal-mass x-table for the ziggurat method.

    Parameters
    ----------
    density : dict
        Density specification with keys 'f', 'f_inv', 'tail', 'f_at_0'.
    n : int
        Number of strip boundaries (n-1 strips).

    Returns
    -------
    x : ndarray, shape (n,)
        Strip boundaries x[0] > x[1] > ... > x[n-1] = 0.
    A : float
        Common strip area.
    """
    f = density['f']
    f_inv = density['f_inv']
    tail_fn = density['tail']
    f_at_0 = density['f_at_0']

    def build_table(x0):
        A = x0 * f(x0) + tail_fn(x0)
        x = np.zeros(n)
        x[0] = x0
        for i in range(n - 1):
            next_f = f(x[i]) + A / x[i]
            if next_f >= f_at_0:
                x[i + 1] = 0.0
                return x, A, i + 1
            x[i + 1] = f_inv(next_f)
        return x, A, n

    def residual(x0):
        x, A, last = build_table(x0)
        if last < n - 1:
            return -x0
        # Use f_at_0 - next_f as the residual: avoids calling f_inv
        # (which may be undefined for next_f > f_at_0) and gives a
        # clean sign change for brentq.
        # At the correct x0: next_f = f_at_0, residual = 0.
        # x0 too small (overshot): next_f > f_at_0, residual < 0.
        # x0 too large (undershot): next_f < f_at_0, residual > 0.
        next_f = f(x[n - 2]) + A / x[n - 2]
        return f_at_0 - next_f

    x0_solution = brentq(residual, 1e-10, 20.0, xtol=1e-14, rtol=1e-14)

    A = x0_solution * f(x0_solution) + tail_fn(x0_solution)
    x = np.zeros(n)
    x[0] = x0_solution
    for i in range(n - 2):
        x[i + 1] = f_inv(f(x[i]) + A / x[i])
    x[n - 1] = 0.0  # exact by construction

    return x, A


def verify_areas(density, x, A, tol=1e-10):
    """Verify that all layer areas equal A within tolerance."""
    f = density['f']
    tail_fn = density['tail']
    n = len(x)

    area0 = x[0] * f(x[0]) + tail_fn(x[0])
    if abs(area0 - A) > tol:
        print(f"Layer 0 area mismatch: {area0} vs {A}")
        return False

    all_ok = True
    for i in range(n - 1):
        area_i = x[i] * (f(x[i + 1]) - f(x[i]))
        diff = abs(area_i - A)
        if diff > tol:
            print(f"  Layer {i}: area = {area_i:.15e}, diff = {diff:.2e} FAIL")
            all_ok = False

    if all_ok:
        print(f"[{density['name']}] All {n} layer areas match A = {A:.15e} within tol {tol}.")
    return all_ok
