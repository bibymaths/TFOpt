# TFOpt educational notebooks

Use `pixi install -e dev`. Open a notebook with the dev Python kernel. `pixi run -e docs docs-tutorials` executes every notebook (in a temporary copy of the repository) and renders them as the documentation's Tutorials; `pixi run -e dev python notebooks/execute.py` executes them in place. Each notebook initializes only this checkout and selects notebooks/data/toy.toml before importing loaders. There are no sibling repository paths.

- `00_overview.ipynb`: Overview.
- `01_toy_dataset_format.ipynb`: Toy dataset format.
- `02_load_and_validate_data.ipynb`: Load and validate data.
- `03_preprocessing_and_mapping.ipynb`: Preprocessing and mapping.
- `04_parameter_layout_alpha_beta.ipynb`: Parameter layout: alpha and beta.
- `05_local_objective_and_prediction.ipynb`: Local objective and prediction.
- `06_local_optimization_run.ipynb`: Local optimization run.
- `07_fit_metrics_and_diagnostics.ipynb`: Fit metrics and diagnostics.
- `08_kkt_and_feasibility_analysis.ipynb`: KKT and feasibility analysis.
- `09_end_to_end_reproducible_pipeline.ipynb`: End-to-end reproducible pipeline.
- `10_library_api_and_run_bundle.ipynb`: Library API and run bundle (`tfopt.api`, the synthetic example project, `tfopt bundle --check`).

Data regeneration: `pixi run -e dev python notebooks/data/generate.py`. The known solution has signed beta values and variable sites/regulator counts. This is a synthetic validation example, not a biological benchmark. Generated notebook executions, plots and pipeline outputs stay under notebooks/outputs/; source notebooks have no stored outputs.
