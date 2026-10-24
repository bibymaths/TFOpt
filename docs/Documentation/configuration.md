# Configuration reference

Use `--conf path.toml` or `TFOPT_CONFIG=path.toml`. All relative data/output paths resolve against that TOML file's parent. `[paths]` controls data_dir, results_dir, logs_dir and ode_data_dir. `[tfopt]` contains input1/input3/input4, out_file, time_points, lower_bound, upper_bound and loss_type. `[tfopt.modes.local]` overrides base fields and supplies method, n_starts, seed, maxiter, tol and feasibility_tol.

Production defaults retain loss 5 and beta bounds `[-4,4]`. Use ProjectedGradient for nonsmooth losses. `allow_nonsmooth=true` explicitly opts into quasi-Newton limitations. n_jobs/backend/prefer are compatibility fields: JAX multistart runs sequentially with one reused solver, avoiding CPU process oversubscription.

The complete [toy configuration](https://github.com/bibymaths/TFOpt/blob/main/notebooks/data/toy.toml) uses MSE/LBFGSB and beta bounds `[-2,2]`. Run `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local`. No production inputs are bundled.

Time columns are aligned positionally after the legacy TF five-column prefix drop when at least 14 columns exist. Truncation uses the shared series length; column labels do not imply automatic interpolation. No normalization is applied by default.
