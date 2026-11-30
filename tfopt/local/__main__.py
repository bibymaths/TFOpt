import shutil

from config_loader import load
import json
import numpy as np
from tfopt.local.config import constants
from tfopt.local.config.constants import parse_args
from tfopt.local.config.logconf import LazyLogger
from tfopt.local.utils.iodata import organize_output_files, create_report
from tfopt.local.exporter.plotout import plot_estimated_vs_observed, plot_multistart_summary_runtime_overlay
from tfopt.local.exporter.sheetutils import save_results_to_excel, export_multistart_results, export_to_ode_data_dir, \
    save_multistart_solutions_npz
from tfopt.local.objfn.minfn import compute_predictions
from tfopt.local.opt.optrun import run_optimizer, run_optimizer_multistart, MultiStartConfig, _get_constraint_violation
from tfopt.local.optcon.filter import load_and_filter_data, prepare_data
from tfopt.local.utils.params import get_optimization_parameters, postprocess_results
from tfopt.fitanalysis.helper import Plotter
from tfopt.local.exporter import latexit

logger = LazyLogger()


def main():
    """
    Main function to run the mRNA-TF optimization problem using gradient based optimizer.
    """
    # STEP 0: Parse command line arguments (--help exits before any folder is created).
    cli = parse_args(return_all=True)
    # Settings are read from the configuration on use, not at import (KinOpt 0.11 parity).
    OUT_DIR, OUT_FILE, ODE_DATA_DIR = constants.OUT_DIR, constants.OUT_FILE, constants.ODE_DATA_DIR
    START_SEED, COPY_TO_ODE_DATA_DIR = constants.START_SEED, constants.COPY_TO_ODE_DATA_DIR
    lb, ub, loss_type, transform = cli["lower_bound"], cli["upper_bound"], cli["loss_type"], cli["prediction_transform"]
    from tfopt.local.config.constants import ensure_output_dirs
    ensure_output_dirs()  # folders are created when a run starts, not on import
    logger.info("[Local Optimization] mRNA-TF Optimization Problem Started")

    # STEP 1: Load and filter the data.
    gene_ids, expr_matrix, expr_time_cols, tf_ids, tf_protein, tf_psite_data, tf_psite_labels, tf_time_cols, reg_map, \
        tf_sources = load_and_filter_data(with_sources=True)

    # logger.info(f"Names of mRNAs: {gene_ids}")
    # logger.info(f"Names of TFs: {tf_ids}")
    # logger.info(f"Names of TFProtein: {tf_protein}")
    # logger.info(f"Names of TFPsiteData: {tf_psite_data}")
    # logger.info(f"Names of TFPsiteLabels: {tf_psite_labels}")
    # logger.info(f"Names of TFTimeCols: {tf_time_cols}")
    # logger.info(f"Names of RegMap: {reg_map}")

    # summarize_stats()

    # STEP 2: Prepare data and build fixed arrays.
    fixed_arrays, T_use = prepare_data(gene_ids, expr_matrix, tf_ids, tf_protein, tf_psite_data,
                                       tf_psite_labels, tf_time_cols, reg_map)
    expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, n_psite_max, psite_labels_arr, num_psites = fixed_arrays

    # n_genes = expression_matrix.shape[0]
    # n_TF = tf_protein_matrix.shape[0]

    # logger.info(f"Number of messenger RNAs: {n_genes}")
    # logger.info(f"Number of Transcription Factors: {n_TF}")

    # STEP 3: Set up optimization parameters.
    x0, n_alpha, beta_start_indices, bounds, no_psite_tf, n_genes, n_TF, num_psites, lin_cons, T_use = \
        get_optimization_parameters(expression_matrix, tf_protein_matrix, n_reg, T_use,
                                    psite_labels_arr, num_psites, lb, ub, regulators=regulators, seed=START_SEED)

    # STEP 4: Run the optimization.
    settings = load("local", "tfopt")
    from tfopt.local.opt.optrun import multistart_config
    cfg = multistart_config(settings, prediction_transform=transform)
    logger.info(f"[Multistart] method={cfg.method} n_starts={cfg.n_starts} jitter={cfg.jitter_frac} seed={cfg.seed} "
                f"start_seed={START_SEED} n_jobs={cfg.n_jobs} threads_per_worker={cfg.threads_per_worker}")

    result, all_results = run_optimizer_multistart(
        x0, bounds, lin_cons,
        expression_matrix, regulators, tf_protein_matrix, psite_tensor,
        n_reg, T_use, n_genes, beta_start_indices, num_psites, loss_type,
        run_optimizer_func=run_optimizer,
        cfg=cfg,
        polish=True,
    )

    logger.info(f"[Multistart] best fun={result.fun} success={getattr(result, 'success', None)} "
                f"cv={_get_constraint_violation(result)} start_id={getattr(result, 'start_id', None)}")

    # Save multistart results to CSV.
    export_multistart_results(all_results).to_csv(OUT_DIR / "multistart_summary.csv", index=False)

    # Save multistart solutions to NPZ.
    save_multistart_solutions_npz(
        all_results,
        OUT_DIR / "multistart_params.npz",
    )

    # Save waterfall plot.
    plot_multistart_summary_runtime_overlay(
        OUT_DIR / "multistart_summary.csv",
        out_path=OUT_DIR / "multistart_fun_vs_rank_runtime.png",
        figsize=(8, 8),
    )

    logger.info("--- Best Solution ---")
    logger.info(f"Objective Value (F): {result.fun}")

    # STEP 5: Post-process results and output.
    final_x, final_alpha, final_beta = postprocess_results(result, n_alpha, n_genes, n_reg, beta_start_indices,
                                                           num_psites, reg_map, gene_ids, tf_ids, psite_labels_arr)

    # KKT diagnostics of the selected fit (I5, #13): multipliers and four residuals with verdicts.
    from tfopt.local.objfn.minfn import objective_ as _objective
    from tfopt.local.optcon.feasibility import ParameterGeometry as _Geometry
    from tfopt.optimality.kkt_diagnostics import kkt_report, summary_columns
    kkt_bounds = [(max(lo, 0.), hi) for lo, hi in bounds] if result.method == "non-negative" else bounds
    kkt_geometry = _Geometry(kkt_bounds, regulators, beta_start_indices, num_psites, n_genes, n_reg, lin_cons)
    param_labels = [f"alpha {gene} {tf_ids[regulators[i, j]] if regulators[i, j] >= 0 else 'padding'}"
                    for i, gene in enumerate(gene_ids) for j in range(n_reg)]
    param_labels += [f"beta {tf} {label}" for k, tf in enumerate(tf_ids)
                     for label in ["TF", *psite_labels_arr[k][:num_psites[k]]]]
    eq_labels = [f"sum alpha {gene}" for gene in gene_ids] + [f"sum beta {tf}" for tf in tf_ids]
    kkt = kkt_report(final_x, lambda x: _objective(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor,
                                                   n_reg, T_use, n_genes, beta_start_indices, num_psites, loss_type,
                                                   prediction_transform=transform),
                     kkt_geometry, eq_labels=eq_labels, param_labels=param_labels)
    logger.info(f"KKT diagnostics: passed={kkt.passed}; " +
                ", ".join(f"{r.condition} {r.residual:.2e}" for r in kkt.conditions.itertuples()))

    # Compute predictions and plot results.
    predictions = np.asarray(compute_predictions(final_x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                                      beta_start_indices, num_psites, transform))
    plot_estimated_vs_observed(predictions, expression_matrix, gene_ids, expr_time_cols, regulators,
                               tf_protein_matrix, tf_ids, num_targets=n_genes)

    # Save results to Excel.
    save_results_to_excel(gene_ids, tf_ids, final_alpha, final_beta, psite_labels_arr, expression_matrix,
                          predictions, result.fun, reg_map, tf_sources=tf_sources, prediction_transform=transform,
                          kkt_report=kkt)

    # Generate plots.
    plotter = Plotter(OUT_FILE, OUT_DIR)
    plotter.plot_alpha_distribution()
    plotter.plot_beta_barplots()
    plotter.plot_heatmap_abs_residuals()
    plotter.plot_goodness_of_fit()
    plotter.plot_kld()
    plotter.plot_pca()
    plotter.plot_boxplot_alpha()
    plotter.plot_boxplot_beta()
    plotter.plot_cdf_alpha()
    plotter.plot_cdf_beta()
    plotter.plot_time_wise_residuals()

    from tfopt.fitanalysis.metrics import fit_metrics
    metrics = fit_metrics(expression_matrix, predictions)
    from tfopt.local.objfn.minfn import objective_
    data_loss = float(objective_(final_x, expression_matrix, regulators, tf_protein_matrix, psite_tensor,
                                n_reg, T_use, n_genes, beta_start_indices, num_psites,
                                loss_type if loss_type < 5 else 0, prediction_transform=transform))
    diagnostics = {"data_fitting_loss": data_loss, "regularization_loss": result.fun-data_loss,
                   "constraint_penalty": 0., "total_penalized_objective": result.penalized_fun,
                   "start_seed": START_SEED, "prediction_transform": transform, "n_starts": cfg.n_starts,
                   "jitter_frac": cfg.jitter_frac, "seed": cfg.seed, "n_jobs": cfg.n_jobs,
                   "threads_per_worker": cfg.threads_per_worker, "success": result.success, "accepted": getattr(result, "accepted", None),
                   "message": result.message,
                   "constraint_violation": result.constr_violation, "method": result.method, **metrics}
    from tfopt.local.optcon.feasibility import ParameterGeometry
    from tfopt.optimality.KKT import diagnostics as optimality_diagnostics
    diagnostic_bounds = [(max(lo, 0.), hi) for lo, hi in bounds] if result.method == "non-negative" else bounds
    geometry = ParameterGeometry(diagnostic_bounds, regulators, beta_start_indices, num_psites, n_genes, n_reg, lin_cons)
    diagnostics.update(optimality_diagnostics(final_x, lambda x: objective_(x, expression_matrix, regulators,
        tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes, beta_start_indices, num_psites, loss_type,
        prediction_transform=transform), geometry))
    diagnostics.update(final_error=result.final_error, runtime_s=result.runtime_s, nit=result.nit,
                       **summary_columns(kkt))
    (OUT_DIR / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    # Copy the workbook to ODE_DATA_DIR only when explicitly asked for, never over an existing file.
    export_to_ode_data_dir(OUT_FILE, ODE_DATA_DIR, enabled=COPY_TO_ODE_DATA_DIR)


    # Organize output files and create a report.
    # Keep canonical workbook and multistart files at their public paths.
    # Per-gene images and tables are grouped for report discovery.
    for gene in gene_ids:
        gene_dir = OUT_DIR / str(gene)
        gene_dir.mkdir(exist_ok=True)
        for path in OUT_DIR.glob(f"{gene}_*"):
            if path.is_file():
                shutil.move(str(path), str(gene_dir/path.name))
    latexit.main(OUT_DIR)
    create_report(OUT_DIR)

    logger.info(f'[Local] Report & Results {str(OUT_DIR)}')

    # Click to open the report in a web browser.
    for fpath in [OUT_DIR / 'report.html']:
        logger.info(str(fpath))
    if not result.success:
        raise RuntimeError(result.message)
    return result


if __name__ == "__main__":
    main()
