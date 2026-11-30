# Repository comparison and migration

References inspected: KinOpt `78fb06edc2040b8a1716d3917962279c30c7b9c6`, PhosKinTime `6b8dab729e585c97499aa2527d48a4486be1ca1a`, TFOpt baseline `6510062cb68fb85ff48452ae6440fe2db4075ad3`.

| KinOpt reference | Previous TFOpt | TFOpt target | Action | Implication |
| --- | --- | --- | --- | --- |
| kinopt/local/ | local/ | tfopt/local/ | Move/adapt | Preserve public numerical and runner interfaces |
| kinopt/evol/ | evol/ | None | Remove | Local optimization only; history retains original source |
| kinopt/fitanalysis/helpers/ | fitanalysis/helper.py | tfopt/fitanalysis/helpers/ | Move | Preserve TF-specific diagnostics |
| kinopt/optimality/ | None | tfopt/optimality/ | Create | TF alpha/beta feasibility and projected stationarity |
| config/, config_loader.py | External imports | Same root paths | Create | Independent TOML configuration |
| processing/ | Embedded I/O | processing/ | Adapt | TF-target edges, not kinase mapping |
| docs/, mkdocs.yml | READMEs | Same categories, tfopt section | Create | Modern Zensical, KaTeX, Mermaid |
| notebooks/00–09 | None | notebooks/00–09 | Create | TF examples and original CSV schemas |
| pixi.toml, pixi.lock | None | Same | Create | CPU Python 3.12, JAXopt, no evolutionary dependencies |
| .github/ | CODEOWNERS | .github/ | Preserve/extend | Both contributors own repository |

The integrated TFOpt numerical, constraint, filtering, exporter and analysis sources match the extracted baseline. Its entry point and constants have additional `--conf`/output options, but no standalone parent implementation. No newer scientific formulas were ported. Integrated config comments reverse input1/input3; executable loaders establish input1=TF signals, input3=mRNA, input4=Source TF / Target gene.

## Public contracts

Preserved: objective_, objective_wrapper, compute_predictions; run_optimizer, run_optimizer_multistart, MultiStartConfig, generate_multistart_x0; get_optimization_parameters, postprocess_results; CSV loaders, fixed arrays, Excel and plotting functions. Optional keyword arguments add method/configuration, regulator masks and reproducibility without changing positional ordering.

The prediction is clipped at zero in both objective and report (correcting the old reporting mismatch). Alpha is gene-major, padded with -1 regulators; beta is TF-major with protein first, then its actual sites. Loss codes 0–6 retain MSE/MAE/soft L1/Cauchy/arctan/elastic-net/Tikhonov formulas, mean normalization and 1e-6 regularization coefficients. Invalid alpha slots are fixed to zero. Beta may be negative. Changed by T6/T6c (see [TF base series](tfopt/tf_series.md)): the TF base series is the input1 protein row (empty Psite) or, without one, the TF's mRNA, and input1 series are taken at the RNA times by actual time. The former rules (the first accepted S_/T_/Y_ row as protein proxy, the last-columns pairing) remain available as `tf_protein_source = "legacy_first_site"` and `ms_alignment = "legacy_position"` for control runs. No automatic min-max normalization is added.

Since DECISIONS_T6 the default is `scipy-slsqp` (SciPy SLSQP driver, exact constraints, analytic JAX gradients, as KinOpt); bare `SLSQP`/`trust-constr` names raise an explicit unsupported-method error. JAXopt LBFGSB uses an exact feasible box parameterization; ProjectedGradient uses bounded affine group projections; LBFGS is explicitly unconstrained and still reports feasibility. MAE and elastic-net remain nonsmooth; quasi-Newton methods require explicit opt-in for these losses.

## Provenance and rights

The TFOpt checkout has no license file. The integrated PhosKinTime source has a BSD-3-Clause notice (2025 Abhinav Mishra). No blanket TFOpt license or DOI is inferred from KinOpt. Confirm standalone redistribution rights before publishing. Citation lists both contributors without borrowing another package's DOI or version.

## Operational notes

Pixi uses explicit standard conda/PyPI name mappings with replacement mode so installation does not require the separate mapping metadata service. The lockfile still retains package checksums and TLS verification. Zensical remains a PyPI dependency as in KinOpt.

The documentation deployment URL could not be verified from this environment because its network policy denies that host. CODEOWNERS usernames were checked earlier; collaborator permissions could not be inspected through the blocked GitHub API.
