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
