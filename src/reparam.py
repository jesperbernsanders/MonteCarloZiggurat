"""Softmax reparameterization and overhang loss function.

Implements the paper's core contribution: strip boundaries are parameterized
via unconstrained psi in R^n, mapped through softmax to gaps delta_i that
sum to x0, then accumulated to recover ordered boundaries x_i.

The loss L = sum of overhang areas = expected PDF evals per accepted sample.
"""

import numpy as np
from scipy.special import logsumexp


def psi_to_x(psi, x0):
    """Map unconstrained psi in R^n to ordered strip boundaries.

    Parameters
    ----------
    psi : ndarray, shape (n,)
        Unconstrained parameters.
    x0 : float
        Fixed rightmost boundary.

    Returns
    -------
    x : ndarray, shape (n+1,)
        Strip boundaries x[0]=x0 > x[1] > ... > x[n]=0.
    """
    n = len(psi)
    log_norm = logsumexp(psi)
    delta = x0 * np.exp(psi - log_norm)

    x = np.empty(n + 1)
    x[0] = x0
    cum = 0.0
    for i in range(n):
        cum += delta[i]
        x[i + 1] = x0 - cum
    x[n] = 0.0
    return x


def x_to_psi(x):
    """Convert ordered boundaries to centered log-gap psi parameters.

    Parameters
    ----------
    x : ndarray, shape (n+1,)
        Strip boundaries x[0] > x[1] > ... > x[n]=0.

    Returns
    -------
    psi : ndarray, shape (n,)
        Centered unconstrained parameters.
    """
    gaps = x[:-1] - x[1:]
    gaps = np.clip(gaps, 1e-30, None)
    psi = np.log(gaps)
    psi -= psi.mean()
    return psi


def overhang_loss(f, x):
    """Compute the total overhang area (paper's loss L).

    L = sum_{i=1}^{n} (x[i-1] - x[i]) * (f(x[i]) - f(x[i-1]))

    Parameters
    ----------
    f : callable
        Density function.
    x : ndarray, shape (n+1,)
        Strip boundaries.

    Returns
    -------
    L : float
        Total overhang area = expected PDF evals per accepted sample.
    """
    n = len(x) - 1
    L = 0.0
    for i in range(1, n + 1):
        width = x[i - 1] - x[i]
        height = f(x[i]) - f(x[i - 1])
        L += width * height
    return L


def make_cmaes_objective(f, x0, n_strips):
    """Return the objective function for CMA-ES optimization.

    Parameters
    ----------
    f : callable
        Density function.
    x0 : float
        Fixed rightmost boundary.
    n_strips : int
        Number of strips (gaps).

    Returns
    -------
    objective : callable
        Maps psi (ndarray of length n_strips) to scalar loss L.
    """

    def objective(psi):
        psi = np.asarray(psi)
        x = psi_to_x(psi, x0)
        return overhang_loss(f, x)

    return objective
