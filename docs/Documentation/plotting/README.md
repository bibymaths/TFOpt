# Plotting and exports

The existing TFOpt fit plots, TF regulatory effects, alpha distributions, beta bar plots, absolute residual heatmaps, goodness of fit, KLD, PCA, boxplots, CDFs and time-wise residuals remain available. PNG and Plotly HTML exports use a headless backend. `pixi run tfopt-fitanalysis` regenerates analysis from the configured workbook.

The pipeline retains tfopt_results.xlsx, multistart_summary.csv, multistart_params.npz and multistart_fun_vs_rank_runtime.png at their public output paths. Per-gene files are grouped into gene folders. report.html aggregates plots/tables; tfopt_model_latex.tex contains workbook tables and figure references. No TeX compiler is required.
