# TFOpt scientific analysis scripts

These interfaces adapt the scientific workflow of [KinOpt scripts at the pinned reference](https://github.com/bibymaths/KinOpt/tree/78fb06edc2040b8a1716d3917962279c30c7b9c6/scripts), using shared TFOpt-owned helpers. Run Pixi tasks from the checkout; each task uses the repository root. Every script also supports `python -m scripts.<module> --help`.

```bash
TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local
pixi run tfopt-network-readout --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis
pixi run tfopt-curve-similarity --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis
pixi run tfopt-network-viz --readout-dir notebooks/outputs/analysis --out-dir notebooks/outputs/analysis --formats png svg pdf
pixi run -e viz tfopt-diagrams --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis
```

## Interfaces and reference mapping

| TFOpt interface | KinOpt reference | Adaptation |
| --- | --- | --- |
| curve_similarity.py | curve_similarity.py | mRNA ID alignment, irregular RNA times, owned Fréchet implementation, complete-row policy, no undefined final variable |
| tfopt_network_readout.py | kinopt_network_readout.py | TF protein and PSite terms, signed beta, final prediction clipping, explicit missingness |
| tfopt_network_viz.py | kinopt_network_viz.py | TF load/breadth, bound pressure, dominance, sensitivity, signed effects and generic directed TF–mRNA diagrams; no EGFR assumptions |
| make_tfopt_diagram.py | TF-specific functions within make_kinopt_diagram.py | Adapted TF component and constraint layouts, variable site counts, active config bounds and clipping |

The common options are `--conf`, `--workbook`, and `--out-dir`. Readout/viz also accept `--input1`, `--input3`, `--early`, `--late`, `--bound-tol`, and explicit `--renormalize-alpha`. Missing path arguments resolve from the selected TOML when files exist. The output directory defaults to ignored `results_scripts/tfopt/`. Explicit paths are relative to the command's working directory; configured paths resolve against their TOML.

## Outputs

Readout writes:

- tfopt_regulatory_effect_summary.csv
- tfopt_protein_phosphosite_components.csv
- tfopt_target_dominant_regulators.csv
- tfopt_regulatory_load.csv
- tfopt_knockout_effects.csv
- tfopt_edge_contributions.csv
- tfopt_beta_bound_pressure.csv
- tfopt_alpha_summary.csv
- tfopt_fit_quality.csv

Curve similarity writes frechet_tfopt.csv and frechet_tfopt_summary.csv. Incomplete rows receive missingness flags, NaN distances and no rank; no imputation is performed. Time is normalized to [0,1] by default while retaining irregular spacing; `--raw-time` uses actual minutes. Values are not amplitude-normalized. Distances are scale-dependent additional diagnostics, not fitting objectives or causal measurements.

Static visualization writes ten figure families in configurable png/svg/pdf formats: load rankings, breadth/load, beta pressure, target dominance, target sensitivity, knockout distribution, positive/negative contributions, fit magnitude, and contribution/removal directed networks. `--dpi` and `--top-n` control output quality and breadth.

Diagrams write tfopt_diagram.png and tfopt_constraints.png by default. Use `--format svg` or `pdf`, `--dpi`, and `--psites 0,2` (illustrative site counts, not a new model). Bounds come from `--conf`. Graphviz and pydot are optional viz dependencies; a missing renderer gives an installation hint. Only the two TF-specific functions and needed rendering support were adapted; kinase/global diagrams are excluded.

See [analysis methodology](../docs/Documentation/analysis.md) for signal selection, signs, time units and fixed-parameter removal semantics.
