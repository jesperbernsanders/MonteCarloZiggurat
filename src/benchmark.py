"""Benchmark: compare equal-mass vs optimized ziggurat across densities and n values."""

import numpy as np
from optimize import optimize_ziggurat
from sampler import sample_ziggurat, analytical_pdf_evals


def benchmark_single(density, n, n_samples=500_000, seed=42, verbose_cma=False):
    """Run full benchmark for a single density and n.

    Returns
    -------
    results : dict
        All metrics.
    """
    x_opt, loss_opt, x_eq, loss_eq, x0 = optimize_ziggurat(
        density, n=n, verbose=verbose_cma
    )

    L_eq = analytical_pdf_evals(density, x_eq)
    L_opt = analytical_pdf_evals(density, x_opt)

    rng_eq = np.random.default_rng(seed)
    rng_opt = np.random.default_rng(seed)

    _, stats_eq = sample_ziggurat(density, x_eq, n_samples, rng=rng_eq)
    _, stats_opt = sample_ziggurat(density, x_opt, n_samples, rng=rng_opt)

    improvement_analytical = (L_eq - L_opt) / L_eq * 100
    improvement_empirical = (
        (stats_eq['pdf_evals_per_sample'] - stats_opt['pdf_evals_per_sample'])
        / stats_eq['pdf_evals_per_sample'] * 100
    )

    return {
        'density': density['name'],
        'n': n,
        'x0': x0,
        'L_eq_analytical': L_eq,
        'L_opt_analytical': L_opt,
        'L_eq_empirical': stats_eq['pdf_evals_per_sample'],
        'L_opt_empirical': stats_opt['pdf_evals_per_sample'],
        'improvement_analytical_pct': improvement_analytical,
        'improvement_empirical_pct': improvement_empirical,
        'n_pdf_evals_eq': stats_eq['n_pdf_evals'],
        'n_pdf_evals_opt': stats_opt['n_pdf_evals'],
    }


def run_benchmark(densities, ns=None, n_samples=500_000, seed=42):
    """Run benchmarks across densities and n values.

    Parameters
    ----------
    densities : list of dict
        Density specifications.
    ns : list of int, optional
        Values of n to test. Default: [8, 16, 32, 64, 128, 256].
    n_samples : int
        Samples per configuration.
    seed : int
        RNG seed.

    Returns
    -------
    results : list of dict
        One dict per (density, n) pair.
    """
    if ns is None:
        ns = [8, 16, 32, 64, 128, 256]

    results = []
    for density in densities:
        print(f"\n{'#'*70}")
        print(f"  DENSITY: {density['name']}")
        print(f"{'#'*70}")

        for n in ns:
            print(f"\n  n = {n}")
            print(f"  {'-'*40}")

            res = benchmark_single(density, n, n_samples=n_samples, seed=seed)
            results.append(res)

            print(f"    x0 = {res['x0']:.6f}")
            print(f"    Analytical loss (equal-mass):  {res['L_eq_analytical']:.8f}")
            print(f"    Analytical loss (optimized):   {res['L_opt_analytical']:.8f}")
            print(f"    Empirical evals/sample (eq):   {res['L_eq_empirical']:.6f}")
            print(f"    Empirical evals/sample (opt):  {res['L_opt_empirical']:.6f}")
            print(f"    Improvement (analytical):      {res['improvement_analytical_pct']:.4f}%")
            print(f"    Improvement (empirical):       {res['improvement_empirical_pct']:.4f}%")

    return results
