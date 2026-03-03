# CDC 2026 Paper: Stochastic MPC for LEOP Ground Contact Planning

**Authors:** Carlo Schreiber, Duncan Eddy, Mykel J. Kochenderfer  
**Venue:** IEEE Conference on Decision and Control (CDC), December 2026, Honolulu, HI  
**Deadline:** March 31, 2026 (CDC-only); March 17 for L-CSS+CDC joint submission

## Structure

```
paper/
├── main.tex              # Full 6-page IEEE two-column paper
├── references.bib        # BibTeX bibliography (27 entries)
├── run_comparison.py     # Unified experiment runner (fixes parameter bug)
├── generate_figures.py   # Publication-quality figure generator
├── figures/              # Generated PDF figures for LaTeX
│   ├── fig_bar.pdf       # Figure 1: Final acquired satellites
│   ├── fig_progress.pdf  # Figure 2: Acquisition progress over time
│   ├── fig_sensitivity.pdf # Figure 3: Sensitivity analysis
│   └── fig_cvar.pdf      # Figure 4: CVaR ablation
└── results/              # Monte Carlo results (JSON, after running experiments)
```

## Important: Parameter Fix

A parameter inconsistency was discovered in the individual scheduler scripts:
- `00_greedy_baseline.py` and `01_bpm_assignment.py` used `base_failure=0.03`, `growth_rate=0.01` in their `main()` functions
- `02_mpc_deterministic.py` and `03_mpc_stochastic.py` used `base_failure=0.05`, `growth_rate=0.03`

The paper standardizes all planners on `P(fail) = min(0.05 + 0.03/hr × t, 0.80)`.  
Use `run_comparison.py` to run experiments with consistent parameters.

## Reproducing Results

```bash
# Preview figures with synthetic data (no dependencies required)
python paper/generate_figures.py --synthetic

# Run full experiments (requires brahe + Gurobi)
python paper/run_comparison.py --access-json scenarios/outputs/access_windows_ksat16_active.json

# Generate figures from real results
python paper/generate_figures.py
```

## Compiling the Paper

```bash
cd paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```
