# Configuration reference

Use `--conf path.toml` or `TFOPT_CONFIG=path.toml`. All relative data/output paths resolve against that TOML file's parent. `[paths]` controls data_dir, results_dir, logs_dir and ode_data_dir. `[tfopt]` contains input1/input3/input4, out_file, time_points, lower_bound, upper_bound and loss_type. `[tfopt.modes.local]` overrides base fields and supplies method, n_starts, seed, maxiter, tol and feasibility_tol.

Production defaults retain loss 5 and beta bounds `[-4,4]`. Use ProjectedGradient for nonsmooth losses. `allow_nonsmooth=true` explicitly opts into quasi-Newton limitations. n_jobs/backend/prefer are compatibility fields: JAX multistart runs sequentially with one reused solver, avoiding CPU process oversubscription.

The complete [toy configuration](https://github.com/bibymaths/TFOpt/blob/main/notebooks/data/toy.toml) uses MSE/LBFGSB and beta bounds `[-2,2]`. Run `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local`. No production inputs are bundled.

`time_points` are the RNA times of input3's columns. `ms_time_points` are the MS times of input1's columns, and their count must equal input1's column count. input1 series are taken at the RNA times by actual time (`ms_alignment = "by_time"`): a value is copied where the MS grid has the time and PCHIP-interpolated over the MS grid otherwise. `"legacy_position"` keeps the shipped pairing of the last columns (RNA 15 min with MS 16 min) and logs a warning. `tf_protein_source` selects the TF base series: `protein_then_mrna` (default), `mrna`, or `legacy_first_site` (control only). See [TF base series](tfopt/tf_series.md). No normalization is applied by default.
