# TFOpt — Transcription Factor Optimization

TFOpt was originally developed by **Philomina Lillie Normann** and subsequently extended and refined by **Abhinav Mishra**, with improvements to computational performance, code consistency, and software architecture.

TFOpt independently estimates transcription-factor contributions to time-resolved mRNA expression. It shares KinOpt's repository architecture and developer workflow while retaining TF-specific signals, parameters and diagnostics.

## Model

For gene $i$, with valid regulators $J_i$:

$$\hat R_i(t)=\max\left(0,\sum_{j\in J_i}\alpha_{ij}\left[\beta_{0j}P_j(t)+\sum_k\beta_{kj}S_{jk}(t)\right]\right).$$

Alpha weights lie in [0,1] and sum to one over valid regulators. Each TF's beta weights sum to one under configured bounds; negative beta weights are allowed. Padded regulator slots are fixed to zero. Losses 0–6 are MSE, MAE, soft L1, Cauchy, arctan, elastic net and Tikhonov. Fitting and reporting share nonnegative clipping.

## Quick start

Install [Pixi](https://pixi.sh), then from the checkout:

```bash
pixi install -e dev
pixi run -e dev check-import
pixi run -e dev test
TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local
TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-fitanalysis
pixi run -e docs docs-build
```

For production, supply a TOML configuration: `python -m tfopt.local --conf /path/to/config.toml`. `python -m tfopt tfopt --mode local --conf ...` provides a CLI shortcut. TOML paths resolve relative to the selected configuration file. `TFOPT_CONFIG` also selects it. Default config points to user-supplied `data/` inputs; it does not silently substitute toy data.

## Inputs and outputs

- `input1`: TF signals, columns `GeneID`, `Psite`, then numeric time series. The empty-Psite row is the TF's protein series and S_/T_/Y_ rows are its phosphosites. A TF without a protein row falls back to its input3 mRNA (logged); a TF with neither is excluded. Columns are matched to the RNA times by actual time (`ms_time_points`). See docs/Documentation/tfopt/tf_series.md. See the input tutorial before preparing biological data.
- `input3`: mRNA, `GeneID` and numeric time columns.
- `input4`: `Source` TF and `Target` gene edges.

Outputs include `tfopt_results.xlsx` (Alpha Values, Beta Values, Observed, Estimated, Residuals, Optimization Results), multistart CSV/NPZ, fit plots, TF effect plots, fit-analysis figures, LaTeX tables/figures and `report.html`. Diagnostics separate data loss, regularization, constraint penalty and actual SSE. MAPE excludes observations whose absolute value is <=1e-8, returning NaN if none remain.

## Solvers and compatibility

Default `scipy-slsqp` (as KinOpt) runs SciPy SLSQP with the exact equality constraints (Σα = 1 per target over real edges, Σβ = 1 per TF) and bounds, with the objective gradient from JAX and the exact Jacobian of the linear constraints; finite differences are not used. The JAXopt methods remain available and are approximate for the production problem: at a projected-gradient iterate on the shipped inputs the Hessian restricted to the feasible directions has eigenvalues from 1.8e-6 to 1.16 (condition number about 6.5e5, one slightly negative eigenvalue), and projected-gradient, accelerated projected-gradient and L-BFGS-B did not converge at tol 1e-7, while scipy-slsqp converged with KKT verified (diagnostics_t6/T6_SOLVER_REPORT.md). JAXopt `lbfgsb` uses a feasible box parameterization. `projected-gradient` projects each bounded affine-sum group and supports signed beta values. `non-negative` explicitly restricts beta to nonnegative values. `unconstrained` uses LBFGS and reports any resulting infeasibility. Bare `SLSQP`/`trust-constr` names are rejected (the SciPy driver is named `scipy-slsqp`); no silent substitutions. There are no active evolutionary backends.

MAE and elastic-net L1 are nonsmooth and remain exact. Use ProjectedGradient, or explicitly opt into quasi-Newton limitations with `allow_nonsmooth=true`. The production default is loss 5 with scipy-slsqp; the toy config uses smooth MSE with LBFGSB. Nonnegative clipping can itself be nonsmooth at zero. Success requires a finite objective, solver convergence and independently measured feasibility.

## Documentation and provenance

Read [architecture](docs/Documentation/architecture.md), [migration comparison](docs/Documentation/migration.md), [configuration](docs/Documentation/configuration.md) and the [ten tutorials](notebooks/README.md). Documentation is configured for https://bibymaths.github.io/TFOpt; this is not a claim of an existing deployment.

The upstream scientific implementation and comments retain Philomina Lillie Normann's authorship and Abhinav Mishra's subsequent work. Standalone licensing must be confirmed before redistribution; see [provenance](docs/Documentation/migration.md). No KinOpt DOI or license is asserted for TFOpt.

## Dashboard and scientific analysis

Use `pixi run -e viz tfopt-dashboard` to inspect fitted workbooks, TF protein/phosphosite components, target dominance, signed regulatory loads, fixed-parameter TF-removal sensitivity and directed TF–mRNA networks. This interface is read-only and does not refit the model. Raw signals are optional for workbook inspection, but missing required signals are reported rather than replaced with zeros.

Scientific CLI tasks: `tfopt-network-readout`, `tfopt-network-viz`, `tfopt-curve-similarity` and `tfopt-diagrams`. See [analysis methodology](docs/Documentation/analysis.md), [dashboard usage](app/README.md) and [script commands](scripts/README.md). Graphviz/gravis/Streamlit are optional viz dependencies; the optimizer remains unchanged.
