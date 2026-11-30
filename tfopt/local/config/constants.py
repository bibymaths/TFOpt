from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from config_loader import load


# ---- Config load ----
_CFG = load("local", "tfopt")
_PATHS = _CFG.get("_paths", {}) or {}
PROJECT_ROOT = Path(_CFG["_root"])


# ---- Directories ----
DATA_DIR = PROJECT_ROOT / _PATHS.get("data_dir", "data")
OUT_DIR = PROJECT_ROOT / _PATHS.get("results_dir", "results")
LOG_DIR = PROJECT_ROOT / _PATHS.get("logs_dir", "results/logs")
ODE_DATA_DIR = PROJECT_ROOT / _PATHS.get("ode_data_dir", "data/ode")



def ensure_output_dirs():
    """Create the results and log folders. Called when a run starts, never on import (I3; as KinOpt 0bffd08).

    The data folder is only read, and the ODE folder is created only when the workbook copy is requested
    (``export_to_ode_data_dir``).
    """
    from tfopt.local.config import constants  # module attributes, so tests and callers may redirect them
    for d in (constants.OUT_DIR, constants.LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---- Inputs / outputs ----
INPUT1 = DATA_DIR / _CFG.get("input1", "input1.csv")
INPUT3 = DATA_DIR / _CFG.get("input3", "input3.csv")
INPUT4 = DATA_DIR / _CFG.get("input4", "input4.csv")

OUT_FILE = OUT_DIR / _CFG.get("out_file", "tfopt_results.xlsx")


# ---- Time points ----
TIME_POINTS = np.asarray(
    _CFG.get("time_points", [4, 8, 15, 30, 60, 120, 240, 480, 960]),
    dtype=float,
)
# MS grid of input1's columns (T6c): input1 series are taken at TIME_POINTS by actual time, never by position.
MS_TIME_POINTS = np.asarray(
    _CFG.get("ms_time_points", [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]),
    dtype=float,
)
# Copy the results workbook into ode_data_dir (never over an existing file); off unless explicitly asked for
COPY_TO_ODE_DATA_DIR = bool(_CFG.get("copy_to_ode_data_dir", False))
# Seed of the starting values (alpha, beta) drawn before the multistart (DECISIONS_T6 4)
START_SEED = int(_CFG.get("start_seed", 0))
# T6: base series X_i of each TF ("protein_then_mrna" | "mrna" | "legacy_first_site") and MS->RNA alignment
# ("by_time" | "legacy_position"). See processing/tfseries.py.
# Transform of the summed prediction, in the objective and in Estimated (I2, issue #10; KinOpt 0.11 names)
PREDICTION_TRANSFORM = str(_CFG.get("prediction_transform", "clip"))
TF_PROTEIN_SOURCE = str(_CFG.get("tf_protein_source", "protein_then_mrna"))
MS_ALIGNMENT = str(_CFG.get("ms_alignment", "by_time"))


def parse_args(return_all=False):
    """
    tfopt.local CLI: bounds, loss and prediction transform.
    Defaults come from config.toml. Returns (lower_bound, upper_bound, loss_type); with ``return_all`` a dict that
    also holds ``prediction_transform``.
    """
    parser = argparse.ArgumentParser(
        description="TFOpt - JAXopt local mRNA-TF Optimization Problem."
    )
    parser.add_argument("--conf", help="Standalone TOML configuration path")
    parser.add_argument("--lower_bound", type=float, default=float(_CFG.get("lower_bound", -4.0)))
    parser.add_argument("--upper_bound", type=float, default=float(_CFG.get("upper_bound", 4.0)))
    parser.add_argument(
        "--loss_type",
        type=int,
        choices=[0, 1, 2, 3, 4, 5, 6],
        default=int(_CFG.get("loss_type", 5)),
        help="0:MSE 1:MAE 2:softl1 3:cauchy 4:arctan 5:elastic-net 6:tikhonov",
    )
    parser.add_argument(
        "--prediction_transform",
        default=PREDICTION_TRANSFORM,
        help="Transform of the summed prediction in the objective and in Estimated: clip (default) | none | softplus",
    )

    args = parser.parse_args()
    if args.prediction_transform not in ("clip", "none", "softplus"):
        parser.error(f"prediction_transform {args.prediction_transform!r} is not supported; choose clip, none or softplus")
    if return_all:
        return {"lower_bound": args.lower_bound, "upper_bound": args.upper_bound, "loss_type": args.loss_type,
                "prediction_transform": args.prediction_transform}
    return args.lower_bound, args.upper_bound, args.loss_type
