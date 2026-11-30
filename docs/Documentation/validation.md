# Implementation validation

Validated in the managed Linux x86-64 environment. macOS dependency resolutions are in pixi.lock; macOS execution has not been tested.

| Command / check | Observed result |
| --- | --- |
| `pixi install -e dev` and frozen reinstall | Passed |
| `pixi run -e dev check-import` | 30 modules imported without parent checkouts |
| `pixi run -e dev test` | Initial 17-test suite passed |
| `pixi run -e dev test-cov` | Final expanded suite: 22 passed, no skipped tests |
| `pixi run -e docs docs-build` | Passed, no documentation issues reported |
| `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local` | Passed CSV-to-report pipeline; known alpha/beta recovered, MSE about 2.1e-15, constraint violation 0, projected-gradient infinity norm 1.56e-8 |
| `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-fitanalysis` | Passed all retained diagnostic plot methods |
| `pixi run -e dev python notebooks/execute.py` | All ten tutorials executed in separate kernels |
| `pixi run changelog` | Passed local Git history rendering without GitHub API |
| Docker build with temporary trusted proxy CA, then toy pipeline | Passed |
| `git diff --check` | Passed |

## Coverage and numerical evidence

In-process coverage is 46% overall: objective/prediction core 100%, optimizer runner 95%, feasibility geometry 95%. The separate-process end-to-end tests and notebook runs exercise plotting/export/main modules but their execution is not included in this coverage percentage. This is not a claim of complete branch coverage.

The regression fixture `tests/fixtures/legacy_oracle.json` was captured by executing the original TFOpt Numba objective before validating JAX. All seven losses and positive predictions match within 1e-12 relative tolerance. Tests check finite-difference gradients, float64, JIT, negative-prediction clipping, padded-alpha exclusion, signed betas, a no-site TF, fixed-zero coefficients, infeasible bounds, solver convergence/failure, deterministic multistart and rank ordering. The known toy includes beta `[1.2, -0.2]` and variable regulator/site counts.

The only warning in the final pytest run is JAXopt's upstream maintenance deprecation warning. JAXopt remains the explicitly requested backend. Retained plotting methods emit upstream Matplotlib/Seaborn compatibility warnings; they completed successfully.

## Remaining boundaries

- No production biological dataset or macOS runtime was tested.
- Local convergence does not prove global optimality or unique parameter identifiability. MAE/L1 and clipping remain nonsmooth.
- No PyPI publishing task or distributable-wheel claim is included while standalone licensing is unresolved. The upstream PhosKinTime license does not establish a standalone TFOpt license automatically.
- The configured GitHub Pages URL could not be checked because network policy denies that host. A manual Pages workflow is supplied, but no deployment was performed.
- Both CODEOWNERS accounts exist; repository collaborator permissions could not be checked through the blocked GitHub API. `@Normann-BPh` displayed the profile name “Minna”; a maintainer must confirm identity and write access before relying on review assignment.
- Cloud install/start instructions are saved as a draft. Saving does not publish the prepared environment or prove restoration in a new task.

## PR review follow-up

The ranking and collapsed-stick convergence regressions were reproduced before the fixes. The updated suite passes **26 tests**, including polishing selection, feasible-fit ranking despite roundoff-sized violations, recovery from a collapsed alpha stick, and truthful failure reporting when refinement exhausts its iteration budget. `pixi run -e dev test-cov`, `pixi run -e dev check-import`, `pixi run -e docs docs-build`, the native toy pipeline and `git diff --check` passed after these fixes. The updated in-process total coverage is 49%.

LBFGSB now checks original-parameter projected stationarity before success and explicitly records any ProjectedGradient refinement. The toy pipeline retains MSE approximately 2.1e-15, zero constraint violation and projected-gradient infinity norm approximately 1.56e-8.

## Dashboard and scientific-script follow-up

The organizational reference for the read-only dashboard and all four scientific interfaces is KinOpt commit `78fb06edc2040b8a1716d3917962279c30c7b9c6`. Reference-to-interface mapping and deliberate scientific differences are documented in the app/scripts READMEs and [analysis methodology](analysis.md).

Executed validations:

| Command / check | Result |
| --- | --- |
| `pixi run -e dev check-import` | Passed; new fit-analysis modules import without optional visualization packages |
| `pixi run -e dev test` | 53 passed |
| `pixi run -e dev test-cov` | 53 passed; 58% total in-process coverage |
| `pixi run -e docs docs-build` | Passed, no documentation issues |
| `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local` | Passed; original numerical pipeline and reports retained |
| `pixi run -e full tfopt-network-readout --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis` | Passed; nine analysis CSV tables |
| `pixi run -e full tfopt-curve-similarity --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis` | Passed; five aligned complete curves, row rankings and summary CSV |
| `pixi run -e full tfopt-network-viz --readout-dir notebooks/outputs/analysis --out-dir notebooks/outputs/analysis --formats png svg pdf` | Passed; ten figure families in three formats |
| `pixi run -e full tfopt-diagrams --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis` | Passed; two nonempty PNG diagrams with configured bounds and variable site counts |
| `pixi run -e full python -m tests.dashboard_smoke` | Passed; startup, data loading, five tabs, optional alpha redistribution, empty graphs, missing signals, file-hash read-only checks |
| Headless `pixi run -e viz tfopt-dashboard --server.headless=true --server.address=127.0.0.1 --server.port=8507 --browser.gatherUsageStats=false` | Passed; health endpoint returned 200/ok and application HTML served; test server stopped afterward |
| `pixi install --locked -e viz` | Passed against regenerated lockfile |
| Runtime AST and root/contributor audits | Passed; no obsolete runtime imports/roots or obsolete contributor given-name references in maintained files |
| Optimization-code comparison | AST unchanged except module attribution text |
| Generated output checks | Eleven CSVs, thirty publication figures and two diagrams are nonempty and ignored by Git |
| `git diff --check` | Passed |

The optional viz feature adds Streamlit, gravis, pydot, Graphviz and a setuptools compatibility constraint. JAX, JAXlib, JAXopt, NumPy, SciPy and Pandas lockfile versions remain unchanged. The existing docs environment required a clean locked reinstall after the dependency update; the subsequent docs build passed.

Remaining limits: optional gravis uses deprecated pkg_resources and therefore requires setuptools below 81. Upstream plotting/JAXopt deprecation warnings remain. Browser-free tests exercise application computation and rendering calls, not browser-side JavaScript interaction. Production biological datasets and macOS execution were not newly validated. No new optimization backend or refitting behavior was introduced; missing required raw signals remain explicitly unavailable.

## KKT diagnostics (issue #13)

`tfopt.optimality.kkt_diagnostics` (same names and report as KinOpt 0.11) checks a fit against the KKT conditions of
`min f(x)` subject to Σα = 1 per target (real edges), Σβ = 1 per TF and the bounds. The multipliers λ (equalities) and
μ_l, μ_u ≥ 0 (active bounds) are estimated by least squares on the stationarity equation `∇f + Aᵀλ − μ_l + μ_u = 0`.
TFOpt's equality groups are disjoint, so this splits into one exact one-dimensional problem per group. The report gives
four residuals, each with a tolerance and a pass/fail verdict:

* stationarity, relative to max(1, ‖∇f‖∞), tolerance 1e-5;
* primal feasibility, 1e-10;
* dual feasibility, 1e-10;
* complementary slackness, 1e-8.

They are written for every start (`kkt_*` columns of `multistart_summary.csv`), for the selected fit
(`diagnostics.json`), and in the workbook (sheets "KKT Diagnostics" and "KKT Multipliers").
