# Scientific validation

Run `pixi install -e dev`, `pixi run -e dev check-import`, `pixi run -e dev test` and `pixi run -e dev test-cov`. Then run `pixi run -e docs docs-build` and `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local`.

Regression tests compare all seven losses against captured original Numba results from TFOpt baseline 6510062, with variable site counts, padded regulators and signed beta values. Other tests check JIT/grad float64, finite-difference gradients, clipping consistency, bounds and group sums, infeasibility rejection, solver convergence/failure, deterministic multistart, ranking, input schemas, exports and independent imports.

Notebooks execute in fresh kernels against deterministic data. Outputs stay under notebooks/outputs/. Tests must never treat zero tests, skipped tests or nonconverged fits as validation success.

See the [executed validation report](validation.md) for results, coverage scope and remaining limits.
