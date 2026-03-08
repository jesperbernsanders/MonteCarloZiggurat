"""Run all experiments: optimize, benchmark, plot, and save results.

Usage:
    python run_experiments.py
"""

import csv
import numpy as np
from density import ALL_DENSITIES
from optimize import optimize_ziggurat
from sampler import sample_ziggurat
from benchmark import run_benchmark
from plotting import (plot_ziggurat_comparison, plot_loss_vs_n,
                      plot_sample_validation, plot_strip_areas)


def save_results_csv(results, path='results.csv'):
    """Save benchmark results to CSV."""
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"  Results saved to {path}")


def main():
    ns = [8, 16, 32, 64, 128, 256]
    n_samples = 200_000
    n_plot = 6  # n used for ziggurat comparison plots

    # --- 1. Run benchmarks across all densities ---
    print("=" * 70)
    print("RUNNING BENCHMARKS")
    print("=" * 70)
    results = run_benchmark(ALL_DENSITIES, ns=ns, n_samples=n_samples)

    # --- 2. Save results to CSV ---
    print("\nSaving results...")
    save_results_csv(results, path='results/results.csv')

    # --- 3. Generate plots per density ---
    print("\nGenerating plots...")
    for density in ALL_DENSITIES:
        tag = density['name'].lower().replace('(', '').replace(')', '').replace(' ', '_')

        x_opt, _, x_eq, _, x0 = optimize_ziggurat(density, n=n_plot)

        plot_ziggurat_comparison(
            density, x_eq, x_opt,
            save_path=f'results/figures/ziggurat_comparison_{tag}.png'
        )
        print(f"  Saved results/figures/ziggurat_comparison_{tag}.png")

        # Strip area comparison at n=16 (readable bar chart)
        x_opt_16, _, x_eq_16, _, _ = optimize_ziggurat(density, n=16)
        plot_strip_areas(
            density, x_eq_16, x_opt_16,
            save_path=f'results/figures/strip_areas_{tag}.png'
        )
        print(f"  Saved results/figures/strip_areas_{tag}.png")

        rng_eq = np.random.default_rng(42)
        rng_opt = np.random.default_rng(42)
        samples_eq, _ = sample_ziggurat(density, x_eq, n_samples, rng=rng_eq,
                                         count_evals=False)
        samples_opt, _ = sample_ziggurat(density, x_opt, n_samples, rng=rng_opt,
                                          count_evals=False)
        plot_sample_validation(
            density, samples_eq, samples_opt,
            save_path=f'results/figures/sample_validation_{tag}.png'
        )
        print(f"  Saved results/figures/sample_validation_{tag}.png")

    # Plot: combined loss-vs-n for all densities
    plot_loss_vs_n(results, save_path='results/figures/loss_vs_n.png')
    print("  Saved results/figures/loss_vs_n.png")

    # --- 4. Print summary ---
    for density in ALL_DENSITIES:
        subset = [r for r in results if r['density'] == density['name']]
        print(f"\n{'='*70}")
        print(f"  {density['name']}")
        print(f"{'='*70}")
        print(f"{'n':>5} | {'L_eq (anal.)':>14} | {'L_opt (anal.)':>14} | "
              f"{'L_eq (emp.)':>14} | {'L_opt (emp.)':>14} | {'Improv. %':>10}")
        print(f"{'-'*5}-+-{'-'*14}-+-{'-'*14}-+-{'-'*14}-+-{'-'*14}-+-{'-'*10}")
        for r in subset:
            print(f"{r['n']:>5} | {r['L_eq_analytical']:>14.8f} | "
                  f"{r['L_opt_analytical']:>14.8f} | "
                  f"{r['L_eq_empirical']:>14.6f} | "
                  f"{r['L_opt_empirical']:>14.6f} | "
                  f"{r['improvement_analytical_pct']:>9.4f}%")

    print("\n\nOutputs:")
    print("  - results/results.csv")
    for density in ALL_DENSITIES:
        tag = density['name'].lower().replace('(', '').replace(')', '').replace(' ', '_')
        print(f"  - results/figures/ziggurat_comparison_{tag}.png")
        print(f"  - results/figures/strip_areas_{tag}.png")
        print(f"  - results/figures/sample_validation_{tag}.png")
    print("  - results/figures/loss_vs_n.png")
    print("\nDone!")


if __name__ == "__main__":
    main()
