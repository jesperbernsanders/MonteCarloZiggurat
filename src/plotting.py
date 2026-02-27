"""Visualization for ziggurat comparisons across densities."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def plot_ziggurat_comparison(density, x_eq, x_opt, save_path=None):
    """Plot equal-mass and optimized ziggurats side by side."""
    f = density['f']
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    x0 = max(x_eq[0], x_opt[0])

    for ax, x_table, title, color in [
        (axes[0], x_eq, 'Equal-Mass', 'steelblue'),
        (axes[1], x_opt, 'Non-Uniform', 'darkorange'),
    ]:
        x_right = x0 * 1.3
        xs = np.linspace(0, x_right, 1000)
        ax.plot(xs, f(xs), 'k-', linewidth=2, label='f(x)')

        m = len(x_table)

        # Tail region: fill under curve for x > x0
        xs_tail = np.linspace(x_table[0], x_right, 200)
        ax.fill_between(xs_tail, f(xs_tail), 0, color='green', alpha=0.15,
                        label='Tail')

        # Base rectangle: [0, x0] x [0, f(x0)]
        base_rect = patches.Rectangle(
            (0, 0), x_table[0], f(x_table[0]),
            linewidth=0.5, edgecolor=color, facecolor=color, alpha=0.25
        )
        ax.add_patch(base_rect)

        # Upper strips
        for i in range(m - 1):
            width = x_table[i]
            y_bottom = f(x_table[i])
            y_top = f(x_table[i + 1])
            rect = patches.Rectangle(
                (0, y_bottom), width, y_top - y_bottom,
                linewidth=0.5, edgecolor=color, facecolor=color, alpha=0.25
            )
            ax.add_patch(rect)

            # Overhang highlight
            oh_x = x_table[i + 1]
            oh_w = x_table[i] - x_table[i + 1]
            oh_rect = patches.Rectangle(
                (oh_x, y_bottom), oh_w, y_top - y_bottom,
                linewidth=0.3, edgecolor='red', facecolor='red', alpha=0.15
            )
            ax.add_patch(oh_rect)

        # Mark strip boundaries on x-axis
        tick_positions = []
        tick_labels = []
        for i in range(m):
            xi = x_table[i]
            ax.axvline(xi, color='dimgray', linewidth=0.6, linestyle='--',
                       alpha=0.6)
            tick_positions.append(xi)
            tick_labels.append(f'$x_{{{i}}}$')

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, fontsize=10, color='black')
        ax.tick_params(axis='x', length=5, width=1.2, color='dimgray')

        ax.set_xlabel('', fontsize=12)
        ax.set_ylabel('f(x)', fontsize=12)
        ax.set_title(f'{title} — {density["name"]}', fontsize=13)
        ax.set_xlim(0, x_right)
        ax.set_ylim(0, f(0.0) * 1.05)
        ax.legend(fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_loss_vs_n(results, save_path=None):
    """Plot analytical overhang loss vs n for each density."""
    densities_seen = []
    for r in results:
        if r['density'] not in densities_seen:
            densities_seen.append(r['density'])

    n_densities = len(densities_seen)
    fig, axes = plt.subplots(n_densities, 2, figsize=(13, 5 * n_densities))
    if n_densities == 1:
        axes = [axes]

    for row, dname in enumerate(densities_seen):
        subset = [r for r in results if r['density'] == dname]
        ns = [r['n'] for r in subset]
        L_eq = [r['L_eq_analytical'] for r in subset]
        L_opt = [r['L_opt_analytical'] for r in subset]
        improvement = [r['improvement_analytical_pct'] for r in subset]

        ax1, ax2 = axes[row]

        ax1.semilogy(ns, L_eq, 'o-', label='Equal-mass', color='steelblue', markersize=7)
        ax1.semilogy(ns, L_opt, 's-', label='Optimized', color='darkorange', markersize=7)
        ax1.set_xlabel('n', fontsize=12)
        ax1.set_ylabel('Overhang loss L', fontsize=12)
        ax1.set_title(f'{dname} — Overhang Loss vs n', fontsize=13)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)

        ax2.bar(range(len(ns)), improvement, tick_label=[str(n) for n in ns],
                color='seagreen', alpha=0.7)
        ax2.set_xlabel('n', fontsize=12)
        ax2.set_ylabel('Improvement (%)', fontsize=12)
        ax2.set_title(f'{dname} — Improvement', fontsize=13)
        ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_strip_areas(density, x_eq, x_opt, save_path=None):
    """Bar chart comparing per-strip rectangle areas: equal-mass vs optimized.

    Equal-mass will be a flat line; the optimized solution redistributes area
    away from upper strips (high overhang ratio) toward lower strips.
    """
    f = density['f']

    def get_areas(x_table):
        fx = f(x_table)
        m = len(x_table)
        return np.array([
            x_table[i] * (fx[i + 1] - fx[i]) for i in range(m - 1)
        ])

    areas_eq = get_areas(x_eq)
    areas_opt = get_areas(x_opt)
    n_strips = len(areas_eq)
    indices = np.arange(n_strips)
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(indices - width / 2, areas_eq, width, label='Equal-Mass',
           color='steelblue', alpha=0.7)
    ax.bar(indices + width / 2, areas_opt, width, label='Non-Uniform',
           color='darkorange', alpha=0.7)

    ax.set_xlabel('Strip index (0 = bottom, higher = closer to peak)', fontsize=12)
    ax.set_ylabel('Rectangle area', fontsize=12)
    ax.set_title(f'Per-Strip Rectangle Areas — {density["name"]}', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # Only show every few ticks if many strips
    if n_strips > 20:
        tick_step = max(n_strips // 10, 1)
        ax.set_xticks(indices[::tick_step])
    else:
        ax.set_xticks(indices)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_sample_validation(density, samples_eq, samples_opt, save_path=None):
    """Histogram + theoretical overlay to validate both samplers."""
    f = density['f']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x_max = max(np.percentile(samples_eq, 99.5), np.percentile(samples_opt, 99.5))
    xs = np.linspace(0, x_max, 500)

    for ax, samples, title, color in [
        (axes[0], samples_eq, 'Equal-Mass', 'steelblue'),
        (axes[1], samples_opt, 'Optimized', 'darkorange'),
    ]:
        ax.hist(samples, bins=100, density=True, alpha=0.5, color=color,
                label='Samples')
        ax.plot(xs, f(xs), 'k-', linewidth=2, label='PDF')
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'{title} — {density["name"]}', fontsize=13)
        ax.legend(fontsize=10)
        ax.set_xlim(0, x_max)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)