"""CMA-ES optimization of strip boundaries for any monotone decreasing density."""

import numpy as np

from standard_ziggurat import compute_ziggurat_table
from reparam import psi_to_x, x_to_psi, overhang_loss, make_cmaes_objective


def optimize_ziggurat(density, n=256, sigma0=0.5, maxiter=10000, tolx=1e-12,
                      verbose=False):
    """Optimize strip boundaries to minimize overhang area via CMA-ES.

    Parameters
    ----------
    density : dict
        Density specification with keys 'f', 'f_inv', 'tail', 'name', etc.
    n : int
        Number of strip boundaries (n-1 strips).
    sigma0 : float
        Initial step size for CMA-ES.
    maxiter : int
        Maximum CMA-ES iterations.
    tolx : float
        Termination tolerance on parameter changes.
    verbose : bool
        If True, print CMA-ES progress.

    Returns
    -------
    x_opt : ndarray, shape (n,)
        Optimized strip boundaries.
    loss_opt : float
        Optimized overhang loss.
    x_eq : ndarray, shape (n,)
        Standard equal-mass boundaries.
    loss_eq : float
        Equal-mass overhang loss.
    x0 : float
        The fixed rightmost boundary.
    """
    import cma

    f = density['f']

    x_eq, A = compute_ziggurat_table(density, n)
    x0 = x_eq[0]
    n_strips = n - 1

    psi0 = x_to_psi(x_eq)
    loss_eq = overhang_loss(f, x_eq)

    objective = make_cmaes_objective(f, x0, n_strips)

    opts = {
        'maxiter': maxiter,
        'tolx': tolx,
        'tolfun': 1e-15,
        'verbose': -9 if not verbose else 1,
        'seed': 42,
    }

    es = cma.CMAEvolutionStrategy(psi0, sigma0, opts)
    es.optimize(objective)

    psi_opt = es.result.xbest
    loss_opt = es.result.fbest
    x_opt = psi_to_x(psi_opt, x0)

    return x_opt, loss_opt, x_eq, loss_eq, x0
