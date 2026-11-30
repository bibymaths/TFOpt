# Dashboard and scientific analysis

The dashboard and scripts are supplementary read-only analysis interfaces. They do not fit parameters, introduce an optimizer or alter TFOpt's parameter-estimation pipeline. Their organizational reference is KinOpt commit `78fb06edc2040b8a1716d3917962279c30c7b9c6`. Shared calculations live under `tfopt/fitanalysis/`: workbook parsing, regulatory analysis, Fréchet diagnostics, networks and static figures.

## Signals and reconstruction

A TF's effective signal is its protein trajectory times protein beta plus each phosphosite trajectory times its signed site beta. A target contribution is alpha times that effective signal. The target prediction is the nonnegative clip of the sum of these signed contributions. Neither individual TF effects nor individual contributions are clipped. A negative site term need not make the whole TF suppressing.

The exporter schemas are `Alpha Values: mRNA | TF | Value`, `Beta Values: TF | PSite | Value`, and `Observed/Estimated: mRNA | x1 … xN`. `Optimization Results` contains `Metric | Value`. Blank PSite means protein; targets never require a Psite. Rows align by mRNA identifier, not spreadsheet position.

Raw input1 signals follow the workbook's Beta `Source` column (see [TF base series](tfopt/tf_series.md)). `protein` is the TF's empty-Psite input1 row, `mrna` its input3 row, `first_site` its first S_/T_/Y_ row (legacy control), and site rows use their own input1 row. input1 series are taken at the RNA times by actual time from `ms_time_points`, with PCHIP where the MS grid lacks an RNA time. No normalization is added. Workbooks without a `Source` column (written before T6) are read with the legacy loader rules: the first accepted S_/T_/Y_ row as protein proxy, the five-column drop, and positional alignment. Optional full input3 supplies TF mRNA fallback. Otherwise a matching workbook Observed mRNA may supply that fallback, explicitly labelled. Without input1, source selection is unknown and no fallback is assumed.

A missing, too-short or non-finite required signal makes that TF incomplete; affected target reconstructions, knockout effects and total load are NaN. Known partial components are shown separately. Only a zero coefficient permits a zero term without its raw vector. Complete coverage is distinct from agreement with the workbook estimate: reconstruction mismatch is reported separately. Fit tables and workbook estimates remain available without raw signals.

## Time, load and dominance

Ordinal x1…xN columns use the configured RNA time grid, defaulting to 4, 8, 15, 30, 60, 120, 240, 480 and 960 minutes. Shorter exports use its first N points. Literal numeric headers are validated and sorted as actual times. Unknown headers, nonconsecutive ordinal columns, insufficient configuration or non-increasing/non-finite times are rejected. Raw input1 is aligned positionally, matching the executable loader.

Unlike KinOpt's normalized-time load summary, TFOpt's AUCs use actual minutes. Signed AUC preserves activation/suppression; absolute contribution AUC measures load without cancellation. TF load sums absolute edge AUC across targets, and breadth counts positive-alpha targets. Bound pressure checks each configured lower and upper beta bound independently, including asymmetric bounds.

Dominance is the regulator's share of integrated absolute target contributions. Early/middle/late windows use adjustable, non-overlapping sample indices; windows with insufficient samples are empty. A single-sample window uses absolute sample magnitude for dominance; physical AUC over one sample is zero. Window AUCs integrate only within each window, so they need not sum to the full-series AUC across intervening boundary intervals. All-zero signals have no dominant TF, rather than an arbitrary first regulator.

## Fixed-parameter regulator removal

Removal sets one fitted TF contribution to zero and recomputes the final nonnegative clip. Parameters are held fixed; this is not a refit. Alpha renormalization is off by default. When explicitly enabled it redistributes remaining alpha mass, with all-zero output for a single-regulator target after removal.

Delta AUC is baseline clipped AUC minus removal clipped AUC. Positive values mean removal reduces predicted expression; negative values mean removal increases it. Delta peak compares the maxima of those clipped predictions; peak effect is their largest absolute pointwise difference. These are computational sensitivity measures, not experimental evidence of causality. No EGFR-specific or kinase-control DAG is used.

## Interfaces and exports

Start with `pixi run -e viz tfopt-dashboard`. The optional viz feature supplies Streamlit, gravis, pydot and Graphviz, without adding them to the core optimizer environment. The full environment combines development, docs and viz for interface smoke tests. The dashboard has Overview, Tables, Visualizations, Drilldown and Networks sections with Plotly high-resolution exports, gravis HTML and CSV downloads. Network filters and graph-removal previews affect display only; they do not discard fitted edges from reconstruction.

Static figures use Matplotlib and NetworkX; configurable formats include PNG, SVG and PDF. Generic TF diagrams are adapted from the TF-specific functions already present in the reference diagram script and use active configuration bounds. Renderer absence is reported explicitly.

Fréchet distance is a separate curve-similarity diagnostic: an owned iterative discrete Euclidean implementation compares time/value paths after mRNA ID alignment. Default time normalization preserves irregular sampling while reducing the dominance of minute units; `--raw-time` disables it. Incomplete rows are flagged with no distance/rank. Missing data is never imputed. The score is amplitude- and time-scale-dependent, and does not replace the optimizer objective or standard fit metrics.

See [executable commands](scripts.md), [dashboard inputs](https://github.com/bibymaths/TFOpt/blob/main/app/README.md) and [script outputs](https://github.com/bibymaths/TFOpt/blob/main/scripts/README.md).

## Root and contributor audit

The standalone branch already contained no root-level local/, evol/, fitanalysis/, common/, global/, networkmodel/, protwise/ or root package marker. No active root files were deleted or recreated. Necessary config, processing, tfopt, tests, docs, notebook and Pixi components remain. Historical source comparisons remain in migration documentation; runtime import tests reject obsolete parent dependencies.

Maintained contributor metadata, acknowledgments and source headers now use **Philomina Lillie Normann** alongside **Abhinav Mishra**. The account @Normann-BPh, immutable reference SHAs and Git history remain unchanged.
