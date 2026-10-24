# TFOpt

TFOpt is independent. TFOpt and KinOpt are architectural twins with distinct scientific formulations. Preserve the TF protein/phosphosite model, alpha/beta meanings, input schemas and reporting contracts; do not rewrite them as kinase models.

## Development

Use Pixi, Python 3.12 and float64. JAX/JAXopt is the only optimization backend. Enable float64 before arrays are created. Evolutionary algorithms and SciPy optimization backends are unsupported. Scientific behavior changes require regression tests. Preserve public function signatures and CLI flow. Cross-package imports from KinOpt/PhosKinTime or sibling repositories are prohibited unless explicitly justified.

Code lives in tfopt/local, tfopt/fitanalysis, tfopt/optimality, processing, config and config_loader.py. Supplementary read-only interfaces live in app/ and scripts/ and share TFOpt-owned fit-analysis helpers; they must not alter the optimizer or production files. Documentation and notebooks follow KinOpt's structure, with TF-specific content. Keep existing numerical provenance and authorship comments. Use the existing isolated checkout; no worktrees unless requested.

Run `pixi run -e dev check-import`, `pixi run -e dev test`, `pixi run -e dev test-cov`, `pixi run -e docs docs-build`, and `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local`. Keep generated output in ignored directories. Do not change the production configuration from notebooks. Do not claim convergence or feasibility without measuring both.

TFOpt was originally developed by **Minna Normann** and subsequently extended and refined by **Abhinav Mishra**, with improvements to computational performance, code consistency, and software architecture.
