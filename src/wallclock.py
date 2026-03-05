"""Wall-clock comparison: standard vs generalized ziggurat.

The standard equal-mass ziggurat selects layers via uniform random integer
(O(1)), while the generalized ziggurat uses weighted selection via binary
search on cumulative areas (O(log n)). This script measures whether the
reduction in PDF evaluations from optimization outweighs the overhead of
weighted layer selection in practice.

Tail sampling is excluded from both, since x0 is fixed and the tail
contributes identically to both methods.
"""

import time
import csv
import numpy as np
from density import ALL_DENSITIES
from standard_ziggurat import compute_ziggurat_table
from optimize import optimize_ziggurat


def _sample_equal_mass(f, x_table, fx_table, n_strips, x0, bottom_area,
                       p_tail, total_env, n_samples, rng):
    """Standard ziggurat: uniform layer selection (no weights)."""
    thresh_tail = p_tail / total_env
    thresh_bottom = thresh_tail + bottom_area / total_env
    p_strips = 1.0 - thresh_bottom  # total probability of landing in a strip

    accepted = []
    n_pdf_evals = 0

    while len(accepted) < n_samples:
        u = rng.uniform()

        if u < thresh_tail:
            continue

        if u < thresh_bottom:
            accepted.append(rng.uniform(0.0, x0))
            continue

        # Equal-mass: all strips have the same area, so uniform integer select
        layer = rng.integers(0, n_strips)
        x_samp = rng.uniform(0.0, x_table[layer])

        if x_samp < x_table[layer + 1]:
            accepted.append(x_samp)
            continue

        n_pdf_evals += 1
        y_samp = rng.uniform(fx_table[layer], fx_table[layer + 1])
        if y_samp < f(x_samp):
            accepted.append(x_samp)

    return n_pdf_evals


def _sample_optimized(f, x_table, fx_table, n_strips, x0, bottom_area,
                      p_tail, strip_areas, total_env, n_samples, rng):
    """Generalized ziggurat: weighted layer selection via searchsorted."""
    thresh_tail = p_tail / total_env
    thresh_bottom = thresh_tail + bottom_area / total_env
    strip_cumsum = np.cumsum(strip_areas / total_env) + thresh_bottom

    accepted = []
    n_pdf_evals = 0

    while len(accepted) < n_samples:
        u = rng.uniform()

        if u < thresh_tail:
            continue

        if u < thresh_bottom:
            accepted.append(rng.uniform(0.0, x0))
            continue

        # Weighted selection via binary search
        layer = np.searchsorted(strip_cumsum, u)
        if layer >= n_strips:
            layer = n_strips - 1

        x_samp = rng.uniform(0.0, x_table[layer])

        if x_samp < x_table[layer + 1]:
            accepted.append(x_samp)
            continue

        n_pdf_evals += 1
        y_samp = rng.uniform(fx_table[layer], fx_table[layer + 1])
        if y_samp < f(x_samp):
            accepted.append(x_samp)

    return n_pdf_evals


def wallclock_benchmark(density, n, n_samples=200_000, n_runs=5, seed=42):
    """Time both samplers and return results.

    Parameters
    ----------
    density : dict
        Density specification.
    n : int
        Number of strip boundaries.
    n_samples : int
        Accepted samples per run.
    n_runs : int
        Number of timing runs (reports median).
    seed : int
        Base RNG seed.

    Returns
    -------
    result : dict
        Timing and PDF eval stats.
    """
    f = density['f']

    # Build tables
    x_opt, _, x_eq, _, x0 = optimize_ziggurat(density, n=n)
    fx_eq = f(x_eq)
    fx_opt = f(x_opt)
    n_strips = len(x_eq) - 1

    # Envelope components for equal-mass
    bottom_eq = x0 * fx_eq[0]
    p_tail = density['tail'](x0)
    strip_areas_eq = np.array([
        x_eq[i] * (fx_eq[i + 1] - fx_eq[i]) for i in range(n_strips)
    ])
    total_env_eq = bottom_eq + p_tail + strip_areas_eq.sum()

    # Envelope components for optimized
    n_strips_opt = len(x_opt) - 1
    bottom_opt = x0 * fx_opt[0]
    strip_areas_opt = np.array([
        x_opt[i] * (fx_opt[i + 1] - fx_opt[i]) for i in range(n_strips_opt)
    ])
    total_env_opt = bottom_opt + p_tail + strip_areas_opt.sum()

    # Timing runs
    times_eq = []
    times_opt = []
    evals_eq_total = 0
    evals_opt_total = 0

    for run in range(n_runs):
        rng_eq = np.random.default_rng(seed + run)
        rng_opt = np.random.default_rng(seed + run)

        t0 = time.perf_counter()
        evals_eq = _sample_equal_mass(
            f, x_eq, fx_eq, n_strips, x0, bottom_eq,
            p_tail, total_env_eq, n_samples, rng_eq
        )
        times_eq.append(time.perf_counter() - t0)
        evals_eq_total += evals_eq

        t0 = time.perf_counter()
        evals_opt = _sample_optimized(
            f, x_opt, fx_opt, n_strips_opt, x0, bottom_opt,
            p_tail, strip_areas_opt, total_env_opt, n_samples, rng_opt
        )
        times_opt.append(time.perf_counter() - t0)
        evals_opt_total += evals_opt

    return {
        'density': density['name'],
        'n': n,
        'time_eq_median_s': np.median(times_eq),
        'time_opt_median_s': np.median(times_opt),
        'speedup_pct': (np.median(times_eq) - np.median(times_opt))
                       / np.median(times_eq) * 100,
        'pdf_evals_per_sample_eq': evals_eq_total / (n_runs * n_samples),
        'pdf_evals_per_sample_opt': evals_opt_total / (n_runs * n_samples),
        'pdf_eval_reduction_pct': (evals_eq_total - evals_opt_total)
                                  / evals_eq_total * 100,
        'n_samples': n_samples,
        'n_runs': n_runs,
    }


def run_wallclock(densities=None, ns=None, n_samples=200_000, n_runs=5):
    """Run wall-clock benchmarks across densities and n values."""
    if densities is None:
        densities = ALL_DENSITIES
    if ns is None:
        ns = [8, 16, 32, 64, 128, 256]

    results = []
    for density in densities:
        print(f"\n{'#'*60}")
        print(f"  {density['name']}")
        print(f"{'#'*60}")

        for n in ns:
            print(f"\n  n = {n} ... ", end='', flush=True)
            res = wallclock_benchmark(density, n, n_samples=n_samples,
                                      n_runs=n_runs)
            results.append(res)
            print(f"eq={res['time_eq_median_s']:.3f}s  "
                  f"opt={res['time_opt_median_s']:.3f}s  "
                  f"speedup={res['speedup_pct']:+.2f}%  "
                  f"(PDF eval reduction: {res['pdf_eval_reduction_pct']:.1f}%)")

    return results


def save_wallclock_csv(results, path='results/wallclock_results.csv'):
    """Save wall-clock results to CSV."""
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {path}")


def print_summary(results):
    """Print a summary table."""
    densities_seen = []
    for r in results:
        if r['density'] not in densities_seen:
            densities_seen.append(r['density'])

    for dname in densities_seen:
        subset = [r for r in results if r['density'] == dname]
        print(f"\n{'='*75}")
        print(f"  {dname} — Wall-Clock Comparison")
        print(f"{'='*75}")
        print(f"{'n':>5} | {'t_eq (s)':>10} | {'t_opt (s)':>10} | "
              f"{'Speedup':>10} | {'PDF eval':>10}")
        print(f"{'-'*5}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}")
        for r in subset:
            print(f"{r['n']:>5} | {r['time_eq_median_s']:>10.4f} | "
                  f"{r['time_opt_median_s']:>10.4f} | "
                  f"{r['speedup_pct']:>+9.2f}% | "
                  f"{r['pdf_eval_reduction_pct']:>+9.1f}%")


if __name__ == '__main__':
    results = run_wallclock(n_samples=200_000, n_runs=5)
    save_wallclock_csv(results)
    print_summary(results)

