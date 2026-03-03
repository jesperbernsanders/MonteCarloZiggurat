"""KS test validation of the Non-Uniform Ziggurat sampler.

Since tail samples are skipped, the sampler produces draws from the
truncated density f(x) / F(x0) on [0, x0]. We compare against this
truncated CDF using scipy's KS test.

Usage:
    python ks_test.py
"""

import numpy as np
from scipy.stats import kstest
from density import EXPONENTIAL, HALF_NORMAL, ALL_DENSITIES
from optimize import optimize_ziggurat
from sampler import sample_ziggurat


def make_truncated_cdf(density, x0):
    """Return the CDF of f truncated to [0, x0].

    F_trunc(x) = F(x) / F(x0)  for x in [0, x0].
    """
    cdf = density['cdf']
    F_x0 = cdf(x0)

    def truncated_cdf(x):
        return np.clip(cdf(x) / F_x0, 0.0, 1.0)

    return truncated_cdf


def run_ks_tests(n=32, n_samples=200_000, seed=42):
    """Run KS tests for both densities, both table types."""
    results = []

    for density in ALL_DENSITIES:
        x_opt, _, x_eq, _, x0 = optimize_ziggurat(density, n=n)
        trunc_cdf = make_truncated_cdf(density, x0)

        for label, x_table in [('Equal-Mass', x_eq), ('Non-Uniform', x_opt)]:
            rng = np.random.default_rng(seed)
            samples, _ = sample_ziggurat(density, x_table, n_samples,
                                         rng=rng, count_evals=False)

            stat, pval = kstest(samples, trunc_cdf)

            results.append({
                'density': density['name'],
                'method': label,
                'n': n,
                'n_samples': n_samples,
                'ks_stat': stat,
                'p_value': pval,
                'pass': pval > 0.01,
            })

            status = 'PASS' if pval > 0.01 else 'FAIL'
            print(f"  {density['name']:>16s} | {label:>12s} | "
                  f"KS = {stat:.6f} | p = {pval:.4f} | {status}")

    return results


def main():
    print("=" * 70)
    print("  KS Test: Sampler Validation")
    print("  H0: samples follow the truncated density on [0, x0]")
    print("=" * 70)
    print()
    print(f"  {'Density':>16s} | {'Method':>12s} | {'KS stat':>12s} | "
          f"{'p-value':>8s} | Result")
    print(f"  {'-'*16}-+-{'-'*12}-+-{'-'*12}-+-{'-'*8}-+-{'-'*6}")

    results = run_ks_tests(n=32, n_samples=200_000)

    all_pass = all(r['pass'] for r in results)
    print()
    if all_pass:
        print("All tests passed (p > 0.01).")
    else:
        print("WARNING: Some tests failed!")


if __name__ == '__main__':
    main()
