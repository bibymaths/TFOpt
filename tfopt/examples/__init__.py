"""A small synthetic example project, shipped with TFOpt, for trying the command line, the library and the GUI.

``write_example(folder)`` (or ``tfopt example <folder>``) writes ``data/input1.csv`` (TF protein and phosphosite
series on the 14-point MS grid), ``data/input3.csv`` (mRNA series on the 9-point RNA grid) and ``data/input4.csv``
(TF → target edges), with a ``config.toml`` using few starts, so a full run takes seconds. It shows every case of
TFOpt's model: a TF with a protein row and sites (TFA), with a protein row only (TFB), with sites but no protein row
(TFC: its mRNA is used, logged), and a TF with no series (TFD: excluded with its edge, logged). The targets G1–G4 are
computed from known α and β by the model itself, so a run can recover them. Values are generated from a fixed
seed; they illustrate the file formats, not biology. No data file is shipped.
"""
from __future__ import annotations

from pathlib import Path

_CONFIG = """# TFOpt example project (written by `tfopt example`). Every setting not given here has its default.
[paths]
data_dir    = "data"
results_dir = "results"

[tfopt]
input1   = "input1.csv"
input3   = "input3.csv"
input4   = "input4.csv"
out_file = "tfopt_results.xlsx"
time_points    = [4, 8, 15, 30, 60, 120, 240, 480, 960]
ms_time_points = [0.0, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0]
tf_protein_source = "protein_then_mrna"
ms_alignment = "by_time"
start_seed = 0
prediction_transform = "clip"
lower_bound = -4.0
upper_bound = 4.0
loss_type = 0

[tfopt.modes.local]
method = "scipy-slsqp"
n_starts = {n_starts}
jitter_scale = 0.10
seed = 123
maxiter = 20000
tol = 1e-10
n_jobs = 1
"""



def example_grids():
    """(ms_time_points, time_points) of the example project: read from its config.toml text (one source)."""
    import tomllib
    tf = tomllib.loads(_CONFIG.format(n_starts=1))['tfopt']
    return [float(t) for t in tf['ms_time_points']], [float(t) for t in tf['time_points']]

#: input1 rows (GeneID, Psite); Psite None is a protein row. TFD has no row and no mRNA.
_INPUT1_ROWS = [("TFA", None), ("TFA", "S_10"), ("TFA", "T_20"), ("TFB", None), ("TFC", "S_5"), ("TFC", "Y_7")]
#: True β per TF: TF-level term first (protein row, or mRNA for TFC), then its sites in input1 order.
TRUE_BETA = {"TFA": [0.6, 0.5, -0.1], "TFB": [1.0], "TFC": [0.7, 0.2, 0.1]}
#: True α per target (TFs in input4 order; TFD's edge is excluded, so G4's α are over TFA, TFB).
TRUE_ALPHA = {"G1": {"TFA": 1.0}, "G2": {"TFA": 0.3, "TFB": 0.7}, "G3": {"TFB": 0.4, "TFC": 0.6},
              "G4": {"TFA": 0.5, "TFB": 0.5}}
_EDGES = [("TFA", "G1"), ("TFA", "G2"), ("TFB", "G2"), ("TFB", "G3"), ("TFC", "G3"), ("TFA", "G4"), ("TFB", "G4"),
          ("TFD", "G4")]
_SEED = 7


def example_tables():
    """Generate the example's input tables (input1, input3, input4) from a fixed seed.

    Returns:
        tuple[DataFrame, DataFrame, DataFrame]: input1 (uniform in [0.5, 2] on the MS grid), input3 (the targets
        G1–G4 from TRUE_ALPHA/TRUE_BETA at the RNA times, plus TFC's mRNA) and input4.
    """
    import numpy as np
    import pandas as pd
    from tfopt.processing.tfseries import align_to_rna
    rng = np.random.default_rng(_SEED)
    MS_TIME_POINTS, RNA_TIME_POINTS = example_grids()
    ms_cols = [f"x{i}" for i in range(1, len(MS_TIME_POINTS) + 1)]
    rna_cols = [f"x{i}" for i in range(1, len(RNA_TIME_POINTS) + 1)]
    values = {(g, p): rng.uniform(0.5, 2.0, size=len(ms_cols)) for g, p in _INPUT1_ROWS}
    input1 = pd.DataFrame([{"GeneID": g, "Psite": p, **dict(zip(ms_cols, values[(g, p)]))} for g, p in _INPUT1_ROWS])
    at = {k: align_to_rna(v, MS_TIME_POINTS, RNA_TIME_POINTS) for k, v in values.items()}
    mrna_tfc = rng.uniform(0.5, 2.0, size=len(rna_cols))
    base = {"TFA": at[("TFA", None)], "TFB": at[("TFB", None)], "TFC": mrna_tfc}
    sites = {"TFA": [at[("TFA", "S_10")], at[("TFA", "T_20")]], "TFB": [], "TFC": [at[("TFC", "S_5")],
                                                                                    at[("TFC", "Y_7")]]}
    activity = {tf: TRUE_BETA[tf][0] * base[tf] + sum(b * s for b, s in zip(TRUE_BETA[tf][1:], sites[tf]))
                for tf in TRUE_BETA}
    rows = [{"GeneID": g, **dict(zip(rna_cols, np.maximum(sum(a * activity[tf] for tf, a in al.items()), 0.0)))}
            for g, al in TRUE_ALPHA.items()]
    rows.append({"GeneID": "TFC", **dict(zip(rna_cols, mrna_tfc))})
    input3 = pd.DataFrame(rows)
    input4 = pd.DataFrame(_EDGES, columns=["Source", "Target"])
    return input1, input3, input4


def example_inputs(folder) -> dict:
    """Write input1.csv, input3.csv and input4.csv into ``folder``; returns their paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, table in zip(("input1", "input3", "input4"), example_tables()):
        paths[name] = folder / f"{name}.csv"
        table.to_csv(paths[name], index=False)
    return paths


def write_example(folder, n_starts=4) -> Path:
    """Write the example project (``config.toml`` and ``data/``) into ``folder``; returns the config path.

    Raises:
        FileExistsError: ``folder/config.toml`` exists (nothing is overwritten).
    """
    folder = Path(folder)
    config = folder / "config.toml"
    if config.exists():
        raise FileExistsError(f"{config} exists; choose an empty folder")
    example_inputs(folder / "data")
    config.write_text(_CONFIG.format(n_starts=int(n_starts)))
    return config
