# TFOpt Streamlit dashboard

Read-only TF protein/phosphosite and regulatory-network analysis, following [KinOpt's dashboard](https://github.com/bibymaths/KinOpt/blob/78fb06edc2040b8a1716d3917962279c30c7b9c6/app/kinopt.py). TFOpt targets are mRNAs, not target phosphosites.

```bash
pixi install -e viz
pixi run -e viz tfopt-dashboard
```

Upload a fitted workbook and optionally raw CSV inputs, or enable **Use configured result paths**. To inspect the deterministic example first run:

```bash
TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local
TFOPT_CONFIG=notebooks/data/toy.toml pixi run -e viz tfopt-dashboard
```

The five sections are Overview, Tables, Visualizations, Drilldown and Networks. They provide parameter/component summaries, TF loads, target dominance, early/middle/late comparisons, fit/residual plots, signed effects, fixed-parameter TF removal, per-TF/per-mRNA trajectories, filtered gravis networks, CSV downloads and high-resolution PNG/SVG/JPEG/WebP Plotly export. Network HTML is downloadable. Plot/node controls and filters affect display only; calculations retain the full fitted network.

## Required workbook schema

| Sheet | Columns |
| --- | --- |
| Alpha Values | mRNA, TF, Value |
| Beta Values | TF, PSite, Value |
| Observed | mRNA, x1 … xN |
| Estimated | mRNA, x1 … xN |
| Optimization Results | Metric, Value |

A blank Beta PSite identifies the protein coefficient. Duplicate identities and invalid parameter tables are rejected. Observed/Estimated align by mRNA identifiers and time labels, including reordered rows; missing rows/values remain unavailable. No target Psite is required.

## Interpretation and limits

Read the [methodology](../docs/Documentation/analysis.md). Raw input1 is optional for browsing fit/parameter tables but is needed for reliable component reconstruction. Missing required signals produce explicit notices and NaN analysis values, never silent zero trajectories. Optional full input3 supplies the original mRNA fallback. Reconstruction disagreement with Estimated is reported; complete input coverage alone does not establish that uploaded signals belong to the fit.

Removal holds fitted coefficients fixed without refitting. Alpha redistribution is off by default and is explicitly selectable. Predictions are clipped after summing signed contributions, including after removal. Sensitivity is computational and is not experimental evidence of causality.

The dashboard does not run optimization or write configuration/result files. Downloads are constructed in memory. Streamlit and gravis live in the optional viz environment; gravis currently needs setuptools below 81 for its pkg_resources import.

Browser-free validation: `pixi run -e full python -m tests.dashboard_smoke` after generating the toy fit. A separate headless server health check validates startup; no browser is required.
