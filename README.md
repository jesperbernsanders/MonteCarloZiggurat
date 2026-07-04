# Non-Uniform Ziggurat

An empirical investigation into whether the Ziggurat algorithm's standard equal-mass strip
construction is actually optimal — and a demonstration that it isn't.

**[Read the full report (PDF)](report/Report_ziggurat.pdf)**

## Idea

The [Ziggurat algorithm](https://doi.org/10.18637/jss.v005.i08) (Marsaglia & Tsang, 2000)
samples from monotone decreasing densities by covering the curve with horizontal strips of
**equal area**, which makes layer selection an O(1) operation (a single uniform random
integer). That convenience is taken for granted in the literature — but nothing says
equal-area strips minimize the actual sampling cost.

This project treats the strip boundaries as free parameters instead, and optimizes them
with CMA-ES to directly minimize the expected number of density evaluations per accepted
sample (the *overhang area*, which has a closed-form expression once the outer boundary
`x0` is fixed). The resulting **Non-Uniform Ziggurat** needs fewer density evaluations, at
the cost of *weighted* layer selection instead of a uniform integer. That weighting is the
only algorithmic difference — and it need not be slow: the benchmark here uses O(log n)
binary search, but exact O(1) weighted selection is available via Walker's alias method
(the strip areas are fixed at setup, so the alias table is built once).

## Results

Compared against the standard ziggurat on Exponential(1) and Half-Normal densities, for
`n ∈ {8, 16, 32, 64, 128, 256}` strips:

- **8–40% fewer PDF evaluations** per accepted sample (grows with `n`), confirmed both
  analytically (closed-form overhang loss) and empirically (200,000-sample runs).
- **1–5% faster wall-clock time** in pure Python, even with the O(log n) binary-search
  layer selection used in the benchmark — the PDF evaluation savings dominate.
- Distributional correctness confirmed via one-sample Kolmogorov–Smirnov tests against the
  truncated target CDF (all configurations pass at α = 0.01).

| ![Overhang loss vs strip count](results/figures/loss_vs_n.png) | ![Ziggurat comparison](results/figures/ziggurat_comparison_exponential1.png) |
|---|---|

See the report for full tables, the strip-area redistribution plots, and a discussion of
further speedups.

## Repository structure

```
src/
  density.py             # Target densities: Exponential(1), Half-Normal
  standard_ziggurat.py   # Equal-mass strip table construction
  reparam.py             # Softmax reparameterization + overhang loss (the core objective)
  optimize.py            # CMA-ES optimization of strip boundaries
  sampler.py             # Ziggurat sampler with PDF-evaluation counting
  benchmark.py           # Equal-mass vs optimized comparison across densities/n
  plotting.py            # All result figures
  wallclock.py           # Wall-clock timing comparison
  ks_test.py             # Kolmogorov-Smirnov correctness check
  run_experiments.py     # Runs the full pipeline end-to-end
  generate_tables.py     # Renders results CSVs to LaTeX tables
results/
  figures/               # Generated plots (PNG)
  tables/                # Generated LaTeX tables (TEX)
  results.csv            # PDF-evaluation benchmark data
  wallclock_results.csv  # Wall-clock timing data
report/
  Report_ziggurat.pdf    # Full writeup
```

## Running it

Run from the repository root:

```bash
pip install -r requirements.txt
python src/run_experiments.py   # optimize, benchmark, plot, and save results for all densities/n
python src/ks_test.py           # correctness check
python src/wallclock.py         # wall-clock timing comparison
python src/generate_tables.py   # rebuild the LaTeX tables from the result CSVs
```

## Note on process

Built as part of the *Monte Carlo methods* coursework in the Technical Mathematics program
at Linnaeus University. The core research idea, math derivations, and experimental design
are my own; the implementation was written with Claude Code under explicit, formula-level
instructions and manually verified — see the report's process log for the full disclosure.

## Author

Jesper Bern Sanders
