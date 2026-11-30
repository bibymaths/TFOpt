from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def save_results_to_excel(
        gene_ids, tf_ids,
        final_alpha, final_beta, psite_labels_arr,
        expression_matrix, predictions,
        objective_value,
        reg_map,
        filename=None,
        tf_sources=None,
        prediction_transform="clip",
        kkt_report=None,
        method=None,
        prediction_check=None,
):
    """
    Save the optimization results to an Excel file.

    Args:
        gene_ids (list): List of gene identifiers.
        tf_ids (list): List of TF identifiers.
        final_alpha (np.ndarray): Final alpha values.
        final_beta (np.ndarray): Final beta values.
        psite_labels_arr (list): List of phosphorylation site labels.
        expression_matrix (np.ndarray): Observed expression levels.
        predictions (np.ndarray): Predicted expression levels.
        objective_value (float): Objective value from optimization.
        reg_map (dict): Mapping of genes to regulators.
        filename (str): Path to the output Excel file.
        tf_sources (dict, optional): TF -> series behind its TF-level beta ("protein" | "mrna" | "first_site").
            When given, the Beta sheet gets a "Source" column: that value on the TF-level row, "site" on site rows.
        prediction_check (DataFrame, optional): ``tfopt.local.utils.params.prediction_check``'s table; when given,
            it is the sheet "Prediction Check" and Optimization Results gains "Targets with a negative prediction".
    """
    # --- Alpha Values ---
    alpha_rows = []
    n_genes, n_reg = final_alpha.shape
    for i in range(n_genes):
        gene = gene_ids[i]
        actual_tfs = [tf for tf in reg_map[gene] if tf in tf_ids]
        for j, tf_name in enumerate(actual_tfs):
            alpha_rows.append([gene, tf_name, final_alpha[i, j]])
    df_alpha = pd.DataFrame(alpha_rows, columns=["mRNA", "TF", "Value"])

    # --- Beta Values ---
    beta_rows = []
    for i, tf in enumerate(tf_ids):
        beta_vec = final_beta[i]
        tf_level = [] if tf_sources is None else [tf_sources[tf]]
        beta_rows.append([tf, "", beta_vec[0], *tf_level])  # TF-level beta (base series X_i)
        for j in range(1, len(beta_vec)):
            beta_rows.append([tf, psite_labels_arr[i][j - 1], beta_vec[j], *([] if tf_sources is None else ["site"])])
    df_beta = pd.DataFrame(beta_rows, columns=["TF", "PSite", "Value", *([] if tf_sources is None else ["Source"])])

    # --- Residuals ---
    residuals = expression_matrix - predictions
    df_residuals = pd.DataFrame(residuals, columns=[f"x{j + 1}" for j in range(residuals.shape[1])])
    df_residuals.insert(0, "mRNA", gene_ids)

    # --- Observed ---
    df_observed = pd.DataFrame(expression_matrix, columns=[f"x{j + 1}" for j in range(expression_matrix.shape[1])])
    df_observed.insert(0, "mRNA", gene_ids)

    # --- Estimated ---
    df_estimated = pd.DataFrame(predictions, columns=[f"x{j + 1}" for j in range(predictions.shape[1])])
    df_estimated.insert(0, "mRNA", gene_ids)

    # --- Optimization Results ---
    from tfopt.fitanalysis.metrics import fit_metrics
    metrics = {"Objective Value": float(objective_value), **fit_metrics(expression_matrix, predictions),
               "Prediction transform": prediction_transform,  # I2: transform used in the objective and Estimated
               **({} if method is None else {"Method": method}),  # as KinOpt 0.11's Summary rows
               **({} if prediction_check is None else
                  {"Targets with a negative prediction": int(prediction_check["negative"].sum())})}
    df_metrics = pd.DataFrame(metrics.items(), columns=["Metric", "Value"])
    if filename is None:  # the configured workbook (read on use, not at import)
        from tfopt.local.config import constants
        filename = constants.OUT_FILE
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
        df_alpha.to_excel(writer, sheet_name="Alpha Values", index=False)
        df_beta.to_excel(writer, sheet_name="Beta Values", index=False)
        df_residuals.to_excel(writer, sheet_name="Residuals", index=False)
        df_observed.to_excel(writer, sheet_name="Observed", index=False)
        df_estimated.to_excel(writer, sheet_name="Estimated", index=False)
        df_metrics.to_excel(writer, sheet_name="Optimization Results", index=False)
        if kkt_report is not None:  # I5 (#13): KKT conditions with verdicts, and the multipliers
            kkt_report.conditions.to_excel(writer, sheet_name="KKT Diagnostics", index=False)
            kkt_report.multipliers.to_excel(writer, sheet_name="KKT Multipliers", index=False)
        if prediction_check is not None:
            prediction_check.to_excel(writer, sheet_name="Prediction Check", index=False)


def export_to_ode_data_dir(out_file, ode_data_dir, enabled=False):
    """Copy the results workbook into ode_data_dir only when explicitly enabled, never over an existing file.

    ode_data_dir may hold the input data of a downstream model (e.g. PhosKinTime's data/tfopt_results.xlsx), so the
    copy is opt-in (``copy_to_ode_data_dir``) and an existing file there is left untouched. Returns the new path, or
    None when nothing was copied.
    """
    import logging
    import shutil
    log = logging.getLogger("tfopt.export")
    if not enabled:
        log.info("Results workbook not copied to %s (copy_to_ode_data_dir = false)", ode_data_dir)
        return None
    target = Path(ode_data_dir) / Path(out_file).name
    if target.exists():
        log.warning("Not copying the results workbook: %s exists and is never overwritten", target)
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_file, target)
    log.info("Results workbook copied to %s", target)
    return target


def export_multistart_results(results):
    """
    Export multiple multistart optimization results to an Excel file.

    Args:
        results (list): List of optimization results, each containing attributes like 'start_id', 'fun', 'success', etc.

    Returns:
        None
    """
    rows = []
    for r in results:
        rows.append({
            "start_id": getattr(r, "start_id", None),
            "fun": float(getattr(r, "fun", np.nan)),
            "success": bool(getattr(r, "success", False)),
            "constraint_violation": float(
                getattr(r, "constr_violation", np.nan)
            ) if hasattr(r, "constr_violation") else np.nan,
            "nit": getattr(r, "nit", None),
            "runtime_s": getattr(r, "runtime_s", np.nan),
            "final_error": getattr(r, "final_error", np.nan),
            "feasible": getattr(r, "feasible", False),
            "accepted": getattr(r, "accepted", False),
            **{k: getattr(r, k, np.nan) for k in ("kkt_passed", "kkt_stationarity", "kkt_primal_feasibility",
                                                   "kkt_dual_feasibility", "kkt_complementary_slackness")},
            "seed": getattr(r, "seed", None),
        })
    return pd.DataFrame(rows)

def save_multistart_solutions_npz(all_results, out_path):
    """
    Saves multistart optimization solutions to a compressed .npz file format.

    This function aggregates optimization results into a structured format and
    saves them in a compressed NumPy .npz file. It processes the solutions,
    extracting relevant attributes such as optimization variables, function values,
    success status, and starting IDs, before saving them for later use.

    Args:
        all_results: list
            A list of optimization result objects. Each result object must have
            the attributes `x` (optimization solution vector) and `fun`
            (objective function value). Optionally, it can have `success`
            (indicating whether the optimization succeeded, defaults to False if
            not present) and `start_id` (identifier of the starting point,
            defaults to -1 if not present).
        out_path: str or Path
            The file path where the compressed .npz file will be saved. The path
            will be converted into a pathlib Path object if it is not already one.
    """
    out_path = Path(out_path)

    X = np.vstack([np.asarray(r.x, dtype=float) for r in all_results])
    fun = np.asarray([float(r.fun) for r in all_results], dtype=float)
    success = np.asarray(
        [bool(getattr(r, "success", False)) for r in all_results],
        dtype=bool,
    )
    start_id = np.asarray(
        [int(getattr(r, "start_id", -1)) for r in all_results],
        dtype=int,
    )

    np.savez_compressed(
        out_path,
        X=X,
        fun=fun,
        success=success,
        start_id=start_id,
    )