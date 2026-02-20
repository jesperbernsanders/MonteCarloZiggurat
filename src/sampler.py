"""Ziggurat sampler with explicit PDF evaluation counting.

Supports any monotone decreasing density. Tail region is skipped (not counted)
to keep the empirical measurement consistent with the analytical loss, which
excludes the tail by fixing x0.
"""

import numpy as np


def sample_ziggurat(density, x_table, n_samples, rng=None, count_evals=True):
    """Sample from the strips of a ziggurat (tail excluded).

    When the tail region is selected, we simply skip that iteration.
    This means the returned samples only come from the strip region [0, x0],
    which is exactly what the analytical loss L measures.

    Parameters
    ----------
    density : dict
        Density specification with key 'f'.
    x_table : ndarray, shape (m,)
        Strip boundaries x[0] > x[1] > ... > x[m-1] = 0.
    n_samples : int
        Number of accepted samples to generate.
    rng : numpy.random.Generator, optional
        Random number generator.
    count_evals : bool
        If True, count and return PDF evaluations.

    Returns
    -------
    samples : ndarray, shape (n_samples,)
        Accepted samples.
    stats : dict
        'n_accepted', 'n_loops', 'n_pdf_evals', 'pdf_evals_per_sample'.
    """
    if rng is None:
        rng = np.random.default_rng()

    f = density['f']
    m = len(x_table)
    n_strips = m - 1
    x0 = x_table[0]
    fx_table = f(x_table)

    # Bottom rectangle: [0, x0] x [0, f(x0)], always accepts
    bottom_area = x0 * fx_table[0]

    # Tail area (used only for probability calculation, samples are skipped)
    tail_fn = density['tail']
    p_tail = tail_fn(x0)

    # Upper strip areas
    strip_areas = np.array([
        x_table[i] * (fx_table[i + 1] - fx_table[i])
        for i in range(n_strips)
    ])

    total_env = bottom_area + p_tail + strip_areas.sum()

    # Cumulative thresholds: tail | bottom | strip_0 | strip_1 | ...
    thresh_tail = p_tail / total_env
    thresh_bottom = thresh_tail + bottom_area / total_env
    strip_cumsum = np.cumsum(strip_areas / total_env) + thresh_bottom

    accepted = []
    n_loops = 0
    n_pdf_evals = 0

    while len(accepted) < n_samples:
        n_loops += 1
        u = rng.uniform()

        if u < thresh_tail:
            # Tail region: skip (do not count as sample or PDF eval)
            continue

        if u < thresh_bottom:
            # Bottom rect: always accept, no PDF eval
            accepted.append(rng.uniform(0.0, x0))
            continue

        # Select strip
        layer = np.searchsorted(strip_cumsum, u)
        if layer >= n_strips:
            layer = n_strips - 1

        x_samp = rng.uniform(0.0, x_table[layer])

        if x_samp < x_table[layer + 1]:
            accepted.append(x_samp)
            continue

        # Overhang: PDF eval required
        if count_evals:
            n_pdf_evals += 1

        y_samp = rng.uniform(fx_table[layer], fx_table[layer + 1])
        if y_samp < f(x_samp):
            accepted.append(x_samp)

    samples = np.array(accepted[:n_samples])

    stats = {
        'n_accepted': n_samples,
        'n_loops': n_loops,
    }
    if count_evals:
        stats['n_pdf_evals'] = n_pdf_evals
        stats['pdf_evals_per_sample'] = n_pdf_evals / n_samples

    return samples, stats


def analytical_pdf_evals(density, x_table):
    """Compute the expected PDF evaluations per accepted sample (analytical)."""
    f = density['f']
    m = len(x_table)
    L = 0.0
    for i in range(1, m):
        width = x_table[i - 1] - x_table[i]
        height = f(x_table[i]) - f(x_table[i - 1])
        L += width * height
    A_under = density['cdf'](x_table[0])
    return L / A_under
