"""Settings of a tfopt.local run, read from the configuration on first use (never at import).

Every name below (``OUT_DIR``, ``INPUT1``, ``TIME_POINTS``, ...) is computed from ``config_loader.load("local",
"tfopt")`` the first time it is accessed (PEP 562 module ``__getattr__``), so importing TFOpt needs no config.toml
(as KinOpt 0.11). Library code takes explicit paths (``tfopt.api``); these names serve the ``tfopt-local`` command
and its defaults. ``reload()`` forgets the cached values (for a new ``--conf``).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from config_loader import load




_VALUES = None
_NAMES = ('PROJECT_ROOT', 'DATA_DIR', 'OUT_DIR', 'LOG_DIR', 'ODE_DATA_DIR', 'INPUT1', 'INPUT3', 'INPUT4', 'OUT_FILE',
          'TIME_POINTS', 'MS_TIME_POINTS', 'COPY_TO_ODE_DATA_DIR', 'START_SEED', 'PREDICTION_TRANSFORM',
          'TF_PROTEIN_SOURCE', 'MS_ALIGNMENT', '_CFG', '_PATHS')


def _required(cfg, key):
    if key not in cfg:
        raise ValueError(f"the configuration ({cfg.get('_root')}) must set [tfopt] {key}; TFOpt has no built-in "
                         "time grid")
    return cfg[key]


def _compute():
    cfg = load("local", "tfopt")
    paths = cfg.get("_paths", {}) or {}
    root = Path(cfg["_root"])
    data, out = root / paths.get("data_dir", "data"), root / paths.get("results_dir", "results")
    return {
        '_CFG': cfg, '_PATHS': paths, 'PROJECT_ROOT': root, 'DATA_DIR': data, 'OUT_DIR': out,
        'LOG_DIR': root / paths.get("logs_dir", "results/logs"),
        'ODE_DATA_DIR': root / paths.get("ode_data_dir", "data/ode"),
        'INPUT1': data / cfg.get("input1", "input1.csv"),
        'INPUT3': data / cfg.get("input3", "input3.csv"),
        'INPUT4': data / cfg.get("input4", "input4.csv"),
        'OUT_FILE': out / cfg.get("out_file", "tfopt_results.xlsx"),
        # RNA grid (input3 columns, fit times) and MS grid of input1's columns (T6c: matched by actual time).
        'TIME_POINTS': np.asarray(_required(cfg, "time_points"), dtype=float),
        'MS_TIME_POINTS': np.asarray(_required(cfg, "ms_time_points"), dtype=float),
        # Copy the results workbook into ode_data_dir (never over an existing file); off unless asked for.
        'COPY_TO_ODE_DATA_DIR': bool(cfg.get("copy_to_ode_data_dir", False)),
        # Seed of the starting values (alpha, beta) drawn before the multistart (DECISIONS_T6 4).
        'START_SEED': int(cfg.get("start_seed", 0)),
        # Transform of the summed prediction, in the objective and in Estimated (I2, issue #10; KinOpt names).
        'PREDICTION_TRANSFORM': str(cfg.get("prediction_transform", "clip")),
        # T6: base series X_i of each TF and the MS -> RNA alignment (processing/tfseries.py).
        'TF_PROTEIN_SOURCE': str(cfg.get("tf_protein_source", "protein_then_mrna")),
        'MS_ALIGNMENT': str(cfg.get("ms_alignment", "by_time")),
    }


def __getattr__(name):
    global _VALUES
    if name in _NAMES:
        if _VALUES is None:
            _VALUES = _compute()
        return _VALUES[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def reload():
    """Forget the cached settings; the next access reads the configuration again."""
    global _VALUES
    _VALUES = None
    for name in _NAMES:
        globals().pop(name, None)


def ensure_output_dirs():
    """Create the results and log folders. Called when a run starts, never on import (I3; as KinOpt 0bffd08).

    The data folder is only read, and the ODE folder is created only when the workbook copy is requested
    (``export_to_ode_data_dir``).
    """
    from tfopt.local.config import constants  # module attributes, so tests and callers may redirect them
    for d in (constants.OUT_DIR, constants.LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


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
    cfg = __getattr__("_CFG")
    parser.add_argument("--lower_bound", type=float, default=float(cfg.get("lower_bound", -4.0)))
    parser.add_argument("--upper_bound", type=float, default=float(cfg.get("upper_bound", 4.0)))
    parser.add_argument(
        "--loss_type",
        type=int,
        choices=[0, 1, 2, 3, 4, 5, 6],
        default=int(cfg.get("loss_type", 5)),
        help="0:MSE 1:MAE 2:softl1 3:cauchy 4:arctan 5:elastic-net 6:tikhonov",
    )
    parser.add_argument(
        "--prediction_transform",
        default=__getattr__("PREDICTION_TRANSFORM"),
        help="Transform of the summed prediction in the objective and in Estimated: clip (default) | none | softplus",
    )

    args = parser.parse_args()
    if args.prediction_transform not in ("clip", "none", "softplus"):
        parser.error(f"prediction_transform {args.prediction_transform!r} is not supported; choose clip, none or softplus")
    if return_all:
        return {"lower_bound": args.lower_bound, "upper_bound": args.upper_bound, "loss_type": args.loss_type,
                "prediction_transform": args.prediction_transform}
    return args.lower_bound, args.upper_bound, args.loss_type
