"""Target density definitions for the ziggurat algorithm.

Each density is a dict with keys:
    name    : str, human-readable label
    f       : callable, PDF (monotone decreasing on [0, inf))
    f_inv   : callable, inverse of f
    tail    : callable, tail probability P(X >= x)
    cdf     : callable, CDF F(x)
    f_at_0  : float, f(0) — needed for table construction termination
"""

import numpy as np
from scipy.special import erfc

# --- Exponential(1) ---
EXPONENTIAL = {
    'name': 'Exponential(1)',
    'f': lambda x: np.exp(-x),
    'f_inv': lambda y: -np.log(y),
    'tail': lambda x: np.exp(-x),
    'cdf': lambda x: 1.0 - np.exp(-x),
    'f_at_0': 1.0,
}

# --- Half-Normal (standard: sqrt(2/pi) * exp(-x^2/2) for x >= 0) ---
_HN_CONST = np.sqrt(2.0 / np.pi)

HALF_NORMAL = {
    'name': 'Half-Normal',
    'f': lambda x: _HN_CONST * np.exp(-0.5 * x**2),
    'f_inv': lambda y: np.sqrt(-2.0 * np.log(y / _HN_CONST)),
    'tail': lambda x: erfc(x / np.sqrt(2.0)),
    'cdf': lambda x: 1.0 - erfc(x / np.sqrt(2.0)),
    'f_at_0': _HN_CONST,
}

# Registry for easy iteration
ALL_DENSITIES = [EXPONENTIAL, HALF_NORMAL]
