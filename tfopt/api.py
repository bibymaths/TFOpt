"""TFOpt as a library: load a configuration, check the inputs, run the fit, read the results (as kinopt.api).

The command line (``tfopt run``, ``tfopt-local``) and the GUI (``tfopt-app``) call these same functions::

    from tfopt import api
    config = api.load_config("config.toml", n_starts=8)        # or api.RunConfig(input1=..., input3=..., ...)
    report = api.validate_inputs(config.input1, config.input3, config.input4)
    result = api.run(config)                                    # writes config.results_dir
    results = api.read_results(config.results_dir)

Nothing is read from config.toml at import, and ``run`` takes every path and setting from the ``RunConfig``.
TFOpt's model (DECISIONS_T6): target mRNA (input3) = Σ_TF α · (β0·X_TF + Σ_s β_s·S_TF,s), with X_TF the TF's input1
protein row (else its input3 mRNA), S_TF,s its own input1 sites, the TF→target edges from input4.
"""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import tomllib  # Python >= 3.12 (requires-python)

TF_PROTEIN_SOURCES = ('protein_then_mrna', 'mrna', 'legacy_first_site')
MS_ALIGNMENTS = ('by_time', 'legacy_position')
LOSS_TYPES = {0: 'MSE', 1: 'MAE', 2: 'soft L1', 3: 'Cauchy', 4: 'arctan', 5: 'elastic net', 6: 'Tikhonov'}

_PATH_FIELDS = ('input1', 'input3', 'input4', 'results_dir', 'copy_to_ode_data_dir')


@dataclass
class RunConfig:
    """Every setting of a TFOpt run. Defaults are those of the shipped config.toml.

    Attributes:
        input1 (Path): TF protein and phosphosite series (``GeneID, Psite, x1..``; empty Psite = protein row).
        input3 (Path): mRNA series (``GeneID, x1..``): the targets, and the mRNA fallback of a TF.
        input4 (Path): Regulation edges (``Source`` TF, ``Target`` mRNA).
        results_dir (Path): Output folder of the run.
        method (str): ``scipy-slsqp`` (exact constraints) or a JAXopt method (approximate for ill-conditioned fits).
        n_starts (int): Number of multistart starts.
        jitter_scale (float): Jitter of the starting values, as a fraction of each bound's span.
        start_seed (int): Seed of the starting values (α, β) drawn before the multistart.
        seed (int): First seed of the multistart; start i uses ``seed + i``.
        p_random (float): Probability that a start is drawn uniformly within the bounds instead of jittered.
        loss_type (int): 0 MSE, 1 MAE, 2 soft L1, 3 Cauchy, 4 arctan, 5 elastic net, 6 Tikhonov.
        lower_bound (float): Lower bound of β.
        upper_bound (float): Upper bound of β.
        prediction_transform (str): ``clip`` (default), ``none`` or ``softplus``; applied in the objective and in
            Estimated.
        tf_protein_source (str): ``protein_then_mrna`` (default), ``mrna`` or ``legacy_first_site`` (control only).
        ms_alignment (str): ``by_time`` (default) or ``legacy_position`` (control only).
        time_points (list[float]): RNA grid (input3 columns), minutes. Required: TFOpt has no built-in grid.
        ms_time_points (list[float]): MS grid (input1 columns), minutes. Required.
        out_file (str): Name of the results workbook.
        maxiter (int): Solver iteration cap.
        tol (float): Solver tolerance (SLSQP ftol).
        n_jobs (int): Parallel workers of the multistart (-1: all cores; 1: sequential in this process).
        threads_per_worker (int): XLA/OpenMP/BLAS threads of each worker.
        allow_nonsmooth (bool): Allow the quasi-Newton JAXopt methods on the nonsmooth losses 1 and 5.
        feasibility_tol (float): Constraint residual up to which a fit counts as feasible (success).
        acceptance_tol (float): Constraint residual up to which a start is accepted (with success and KKT).
        plots (bool): Draw the per-target, multistart and fit-analysis plots.
        fit_analysis (bool): Write the fit-analysis figures (``tfopt.fitanalysis``).
        report (bool): Group per-target files into folders and write ``report.html`` and the LaTeX tables.
        copy_to_ode_data_dir (Path | None): Also copy the workbook into this folder (never over an existing file).
        bundle (bool): Write the run bundle ``<results_dir>/<results_dir name>.tfopt.zip`` (see ``tfopt.bundle``).
    """

    input1: Path
    input3: Path
    input4: Path
    results_dir: Path
    time_points: list
    ms_time_points: list
    method: str = 'scipy-slsqp'
    n_starts: int = 64
    jitter_scale: float = 0.10
    start_seed: int = 0
    seed: int = 123
    p_random: float = 0.3
    loss_type: int = 5
    lower_bound: float = -4.0
    upper_bound: float = 4.0
    prediction_transform: str = 'clip'
    tf_protein_source: str = 'protein_then_mrna'
    ms_alignment: str = 'by_time'
    out_file: str = 'tfopt_results.xlsx'
    maxiter: int = 20000
    tol: float = 1e-10
    n_jobs: int = -1
    threads_per_worker: int = 1
    allow_nonsmooth: bool = False
    feasibility_tol: float = 1e-8
    acceptance_tol: float = 1e-10
    plots: bool = True
    fit_analysis: bool = True
    report: bool = True
    copy_to_ode_data_dir: Path | None = None
    bundle: bool = True

    def __post_init__(self):
        from tfopt.local.objfn.minfn import PREDICTION_TRANSFORMS
        from tfopt.local.opt.optrun import METHODS
        for name in _PATH_FIELDS:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, Path(value))
        if self.method not in METHODS:
            raise ValueError(f"method {self.method!r} is not supported; choose from {', '.join(METHODS)}")
        if self.prediction_transform not in PREDICTION_TRANSFORMS:
            raise ValueError(f"prediction_transform {self.prediction_transform!r} is not supported; choose from "
                             f"{', '.join(PREDICTION_TRANSFORMS)}")
        if self.tf_protein_source not in TF_PROTEIN_SOURCES:
            raise ValueError(f"tf_protein_source {self.tf_protein_source!r} is not supported; choose from "
                             f"{', '.join(TF_PROTEIN_SOURCES)}")
        if self.ms_alignment not in MS_ALIGNMENTS:
            raise ValueError(f"ms_alignment {self.ms_alignment!r} is not supported; choose from {', '.join(MS_ALIGNMENTS)}")
        if int(self.loss_type) not in LOSS_TYPES:
            raise ValueError(f"loss_type {self.loss_type!r} is not supported; choose from 0..6")
        if int(self.n_starts) < 1:
            raise ValueError('n_starts must be at least 1')
        if not float(self.lower_bound) <= float(self.upper_bound):
            raise ValueError('lower_bound must not exceed upper_bound')
        self.loss_type = int(self.loss_type)
        self.n_starts = int(self.n_starts)
        self.time_points = [float(t) for t in self.time_points]
        self.ms_time_points = [float(t) for t in self.ms_time_points]

    @property
    def workbook(self) -> Path:
        """Path of the results workbook."""
        return self.results_dir / self.out_file

    def to_dict(self) -> dict:
        """Return the configuration as JSON-serializable values (paths as strings)."""
        out = dataclasses.asdict(self)
        for name in _PATH_FIELDS:
            out[name] = None if out[name] is None else str(out[name])
        return out

    def replace(self, **overrides) -> 'RunConfig':
        """Return a copy with some settings changed (unknown names raise TypeError)."""
        return dataclasses.replace(self, **overrides)


#: Values a config.toml gets for keys it does not set: the settings in effect before those keys existed (the
#: tfopt-local defaults), as KinOpt keeps 10/0.20 for absent n_starts/jitter_scale. The shipped config.toml sets
#: every key to the RunConfig defaults.
LEGACY_DEFAULTS = {'method': 'lbfgsb', 'n_starts': 4, 'jitter_scale': 0.05, 'seed': 0, 'maxiter': 1000, 'tol': 1e-7,
                   'n_jobs': 1}


def load_config(path=None, **overrides) -> RunConfig:
    """Read a RunConfig from a config.toml (``[paths]``, ``[tfopt]`` and ``[tfopt.modes.local]``).

    Relative paths in ``[paths]`` are resolved against the folder of the config file. Keys the file does not set
    get `LEGACY_DEFAULTS` (the earlier tfopt-local behaviour), then the `RunConfig` defaults. ``jitter_frac`` is
    accepted for ``jitter_scale``.

    Args:
        path (str | Path | None): The config.toml. If None, the one ``config_loader`` finds (``--conf``,
            ``TFOPT_CONFIG``, else the clone's config.toml).
        **overrides: Settings to change, by `RunConfig` field name.

    Returns:
        RunConfig: The resolved configuration.

    Raises:
        TypeError: An override is not a `RunConfig` field.
        ValueError: A setting has an unsupported value, or both jitter_scale and jitter_frac are set.
    """
    if path is None:
        import config_loader
        path = config_loader.config_path()
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text())
    root = path.parent
    paths = raw.get('paths', {}) or {}
    tf = dict(raw.get('tfopt', {}) or {})
    tf.update((tf.pop('modes', {}) or {}).get('local', {}) or {})
    if 'jitter_frac' in tf:
        if 'jitter_scale' in tf and tf['jitter_scale'] != tf['jitter_frac']:
            raise ValueError('Set either jitter_scale or jitter_frac, not both')
        tf['jitter_scale'] = tf.pop('jitter_frac')
    data_dir = root / paths.get('data_dir', 'data')
    values = {
        'input1': data_dir / tf.get('input1', 'input1.csv'),
        'input3': data_dir / tf.get('input3', 'input3.csv'),
        'input4': data_dir / tf.get('input4', 'input4.csv'),
        'results_dir': root / paths.get('results_dir', 'results'),
    }
    simple = {f.name for f in dataclasses.fields(RunConfig)} - set(values) - {'copy_to_ode_data_dir'}
    for key in simple:
        if key in tf:
            values[key] = tf[key]
    if tf.get('copy_to_ode_data_dir'):
        values['copy_to_ode_data_dir'] = root / paths.get('ode_data_dir', 'data/ode')
    missing = [k for k in ('time_points', 'ms_time_points') if k not in values and k not in overrides]
    if missing:
        raise ValueError(f"{path}: [tfopt] must set {' and '.join(missing)} (the RNA and MS time grids in minutes); "
                         'TFOpt has no built-in time grid')
    for key, value in LEGACY_DEFAULTS.items():
        values.setdefault(key, value)
    unknown = set(overrides) - {f.name for f in dataclasses.fields(RunConfig)}
    if unknown:
        raise TypeError(f"Unknown settings: {', '.join(sorted(unknown))}")
    values.update(overrides)
    return RunConfig(**values)


# ----------------------------------------------------------------------------------------------- validation

@dataclass
class ValidationReport:
    """Result of `validate_inputs`.

    Attributes:
        checks (DataFrame): One row per check: 'check', 'status' (``ok``, ``warning``, ``error``), 'count',
            'detail'.
        coverage (dict): Counts: targets, targets_used, tfs, tfs_protein, tfs_mrna, tfs_first_site, tfs_excluded,
            edges, edges_used, input1_rows, input3_rows, input4_rows.
        skipped (DataFrame): Edges and targets a run would drop (``Source``, ``Target``, ``reason``).
    """

    checks: pd.DataFrame
    coverage: dict
    skipped: pd.DataFrame

    @property
    def errors(self) -> pd.DataFrame:
        """The checks with status ``error``."""
        return self.checks[self.checks['status'] == 'error']

    @property
    def ok(self) -> bool:
        """True if no check failed with an error."""
        return self.errors.empty


def validate_inputs(input1, input3, input4, *, ms_time_points, time_points,
                    tf_protein_source='protein_then_mrna', ms_alignment='by_time') -> ValidationReport:
    """Check input1, input3 and input4 before a run: columns, values, duplicates, coverage and what a run drops.

    The checks mirror what ``tfopt.local`` requires: numeric, finite time series with as many columns as the
    configured grids; unique (GeneID, Psite) rows in input1; TF and target identifiers in input4. A TF without a
    base series (no input1 protein row and no input3 mRNA) is dropped with its edges (warning); a target without
    an input3 row, or without a regulator with a series, is dropped (warning).

    Args:
        input1, input3, input4 (str | Path | DataFrame): The inputs.
        ms_time_points, time_points (list[float]): MS and RNA grids from the configuration (required).
        tf_protein_source, ms_alignment (str): As the run settings.

    Returns:
        ValidationReport: Checks, coverage and what a run would skip.
    """
    rows = []

    def add(check, status, count=0, detail=''):
        rows.append({'check': check, 'status': status, 'count': int(count), 'detail': detail})

    def read(x, name):
        if isinstance(x, pd.DataFrame):
            return x.copy()
        try:
            return pd.read_csv(x)
        except Exception as exc:  # unreadable file
            add(f'{name} readable', 'error', 1, str(exc))
            return None

    ms, rna = list(ms_time_points), list(time_points)
    d1, d3, d4 = read(input1, 'input1'), read(input3, 'input3'), read(input4, 'input4')
    coverage = {'input1_rows': 0, 'input3_rows': 0, 'input4_rows': 0, 'targets': 0, 'targets_used': 0, 'tfs': 0,
                'tfs_protein': 0, 'tfs_mrna': 0, 'tfs_first_site': 0, 'tfs_excluded': 0, 'edges': 0, 'edges_used': 0}
    skipped = pd.DataFrame(columns=['Source', 'Target', 'reason'])
    if d1 is None or d3 is None or d4 is None:
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)

    miss = [f'input1: {c}' for c in ('GeneID', 'Psite') if c not in d1.columns]
    miss += ['input3: GeneID'] if 'GeneID' not in d3.columns else []
    miss += [f'input4: {c}' for c in ('Source', 'Target') if c not in d4.columns]
    if miss:
        add('missing columns', 'error', len(miss), '; '.join(miss))
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)
    add('missing columns', 'ok')
    cols1 = [c for c in d1.columns if c not in ('GeneID', 'Psite')]
    cols3 = [c for c in d3.columns if c != 'GeneID']
    grid_errors = []
    if len(cols1) != len(ms):
        grid_errors.append(f'input1 has {len(cols1)} time columns, the MS grid has {len(ms)}')
    if len(cols3) != len(rna):
        grid_errors.append(f'input3 has {len(cols3)} time columns, the RNA grid has {len(rna)}')
    add('time grids', 'error' if grid_errors else 'ok', len(grid_errors), '; '.join(grid_errors))
    if grid_errors:
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)

    coverage.update(input1_rows=len(d1), input3_rows=len(d3), input4_rows=len(d4))
    for name, frame, cols, ids in (('input1', d1, cols1, ['GeneID', 'Psite']), ('input3', d3, cols3, ['GeneID'])):
        values = frame[cols].apply(pd.to_numeric, errors='coerce')
        bad = ~np.isfinite(values.to_numpy(dtype=float)).all(axis=1)
        label = frame[ids].astype(str).agg(' '.join, axis=1)
        add(f'{name} time series values', 'error' if bad.any() else 'ok', bad.sum(),
            f"rows with missing or non-numeric values: {', '.join(label[bad].head(10))}" if bad.any() else '')
    d1['Psite'] = d1['Psite'].fillna('').astype(str).str.strip()
    dup1 = d1.duplicated(['GeneID', 'Psite'], keep=False)
    add('duplicated input1 row', 'error' if dup1.any() else 'ok', dup1.sum(),
        ', '.join((d1.loc[dup1, 'GeneID'] + ' ' + d1.loc[dup1, 'Psite']).drop_duplicates().head(10)))
    odd = ~(d1['Psite'].eq('') | d1['Psite'].str.match(r'^[STY]_'))
    add('input1 Psite neither empty nor S_/T_/Y_', 'warning' if odd.any() else 'ok', odd.sum(),
        'rows ignored: ' + ', '.join((d1.loc[odd, 'GeneID'] + ' ' + d1.loc[odd, 'Psite']).head(10)) if odd.any() else '')
    dup3 = d3['GeneID'].duplicated(keep=False)
    add('duplicated input3 row', 'warning' if dup3.any() else 'ok', dup3.sum(),
        'the first row of each GeneID is used' if dup3.any() else '')
    empty_ids = d4[['Source', 'Target']].isna().any(axis=1) | d4[['Source', 'Target']].astype(str).apply(
        lambda s: s.str.strip().eq('')).any(axis=1)
    add('input4 missing identifiers', 'error' if empty_ids.any() else 'ok', empty_ids.sum())
    if any(r['status'] == 'error' for r in rows):
        return ValidationReport(pd.DataFrame(rows), coverage, skipped)

    from tfopt.processing.map import regulation_map
    from tfopt.processing.tfseries import build_tf_series
    series = build_tf_series(d1, d3.drop_duplicates('GeneID'), source=tf_protein_source, ms_time_points=ms,
                             rna_time_points=rna, alignment=ms_alignment)
    reg = regulation_map(d4)
    targets_rna = set(d3['GeneID'].astype(str).str.strip())
    edges = [(tf, gene) for gene, tfs in reg.items() for tf in tfs]
    drop = []
    for tf, gene in edges:
        if gene not in targets_rna:
            drop.append((tf, gene, 'target has no input3 row'))
        elif tf not in series.sources:
            drop.append((tf, gene, f"TF has {series.excluded.get(tf, 'no input1 or input3 series')}"))
    dropped_edges = {(tf, g) for tf, g, _ in drop}
    used_edges = [(tf, g) for tf, g in edges if (tf, g) not in dropped_edges]
    targets = sorted({g for _, g in edges})
    targets_used = sorted({g for _, g in used_edges})
    for g in sorted(set(targets) - set(targets_used)):
        if g in targets_rna:
            drop.append(('', g, 'target has no regulator with a series'))
    used_tfs = sorted({tf for tf, _ in used_edges})
    kinds = [series.sources[tf] for tf in used_tfs]
    coverage.update(targets=len(targets), targets_used=len(targets_used), tfs=len({tf for tf, _ in edges}),
                    tfs_protein=kinds.count('protein'), tfs_mrna=kinds.count('mrna'),
                    tfs_first_site=kinds.count('first_site'),
                    tfs_excluded=len({tf for tf, _ in edges} - set(used_tfs)), edges=len(edges),
                    edges_used=len(used_edges))
    n_tf_drop = sum(1 for _, _, r in drop if r.startswith('TF '))
    add('TF without series', 'warning' if n_tf_drop else 'ok', coverage['tfs_excluded'],
        f'{n_tf_drop} edges dropped' if n_tf_drop else '')
    n_target_drop = sum(1 for _, _, r in drop if r.startswith('target'))
    add('target dropped', 'warning' if n_target_drop else 'ok', n_target_drop,
        ', '.join(sorted({g for _, g, r in drop if r.startswith('target')})[:10]))
    add('targets to fit', 'error' if not targets_used else 'ok', len(targets_used),
        '' if targets_used else 'no target has a regulator with a series')
    add('coverage', 'ok', coverage['targets_used'],
        f"{coverage['targets_used']} targets, {len(used_tfs)} TFs ({coverage['tfs_protein']} protein, "
        f"{coverage['tfs_mrna']} mRNA, {coverage['tfs_first_site']} first site), {coverage['edges_used']} of "
        f"{coverage['edges']} edges")
    skipped = pd.DataFrame(drop, columns=['Source', 'Target', 'reason'])
    return ValidationReport(pd.DataFrame(rows), coverage, skipped)


# ------------------------------------------------------------------------------------------------------ run

@dataclass
class RunResult:
    """Result of `run`.

    Attributes:
        config (RunConfig): The configuration used.
        results_dir (Path): Output folder.
        workbook (Path): Results workbook.
        best_objective (float): Objective of the selected fit.
        selected_start (int): Start id of the selected fit.
        success (bool): The selected fit converged and is feasible.
        accepted (bool): Success, constraint residual <= 1e-10 and the KKT verdict.
        multistart (DataFrame): One row per start (multistart_summary.csv).
        kkt: KKT diagnostics of the selected fit (``tfopt.optimality.kkt_diagnostics.KKTReport``).
        diagnostics (dict): The contents of diagnostics.json.
        bundle (Path | None): The run bundle (zip), if written.
    """

    config: RunConfig
    results_dir: Path
    workbook: Path
    best_objective: float
    selected_start: int
    success: bool
    accepted: bool
    multistart: pd.DataFrame
    kkt: object
    diagnostics: dict
    bundle: Path | None = None


def _git_info():
    """Commit, branch and dirty flag of the code, if it runs from a git clone (else None values)."""
    import subprocess
    root = Path(__file__).resolve().parent.parent
    try:
        def git(*a):
            return subprocess.run(['git', *a], cwd=root, capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
        if git('rev-parse', '--show-toplevel') != str(root):
            raise RuntimeError
        return {'commit': git('rev-parse', 'HEAD'), 'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
                'dirty': bool(git('status', '--porcelain', '--untracked-files=no'))}
    except Exception:
        return {'commit': None, 'branch': None, 'dirty': None}


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(config: RunConfig, progress=None, quiet=False) -> RunResult:
    """Run the fit with a RunConfig and write the results to ``config.results_dir``.

    Writes the same outputs as ``tfopt-local``: the workbook (Alpha Values, Beta Values with Source, Residuals,
    Observed, Estimated, Optimization Results, KKT Diagnostics, KKT Multipliers), multistart_summary.csv,
    multistart_params.npz, diagnostics.json and, if enabled, the plots, fit-analysis figures, LaTeX tables and
    report.html; plus ``run_config.json`` (resolved configuration, seeds, versions, git commit, input sha256s,
    selected start, KKT verdict) and the log in ``<results_dir>/logs``.

    Args:
        config (RunConfig): The run settings.
        progress (callable | None): Called as ``progress(done, total, result)`` each time a start finishes.
        quiet (bool): Show only warnings and errors on the console; the log file is complete either way.

    Returns:
        RunResult: Summary of the run (also when the selected fit is not accepted; check ``accepted``).
    """
    import logging
    from tfopt import __version__
    from tfopt.local.config.logconf import setup_logger
    from tfopt.local.exporter.plotout import plot_estimated_vs_observed, plot_multistart_summary_runtime_overlay
    from tfopt.local.exporter.sheetutils import (export_multistart_results, export_to_ode_data_dir,
                                                 save_multistart_solutions_npz, save_results_to_excel)
    from tfopt.local.objfn.minfn import compute_predictions, objective_
    from tfopt.local.opt.optrun import multistart_config, run_optimizer, run_optimizer_multistart, \
        _get_constraint_violation
    from tfopt.local.optcon.feasibility import ParameterGeometry
    from tfopt.local.optcon.filter import load_and_filter_data, prepare_data
    from tfopt.local.utils.iodata import create_report
    from tfopt.local.utils.params import get_optimization_parameters, postprocess_results
    from tfopt.optimality.KKT import diagnostics as optimality_diagnostics
    from tfopt.optimality.kkt_diagnostics import kkt_report, summary_columns
    from tfopt.fitanalysis.metrics import fit_metrics

    c = config
    out_dir = Path(c.results_dir)
    log_dir = out_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(log_dir=log_dir)
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            handler.setLevel(logging.WARNING if quiet else logging.INFO)
    logger.info('[Local Optimization] mRNA-TF Optimization Problem Started')
    workbook = out_dir / c.out_file
    transform, loss_type = c.prediction_transform, c.loss_type

    (gene_ids, expr_matrix, expr_time_cols, tf_ids, tf_protein, tf_psite_data, tf_psite_labels, tf_time_cols,
     reg_map, tf_sources) = load_and_filter_data(
        input1=c.input1, input3=c.input3, input4=c.input4, source=c.tf_protein_source, alignment=c.ms_alignment,
        ms_time_points=c.ms_time_points, rna_time_points=c.time_points, with_sources=True)
    fixed_arrays, T_use = prepare_data(gene_ids, expr_matrix, tf_ids, tf_protein, tf_psite_data, tf_psite_labels,
                                       tf_time_cols, reg_map)
    (expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, _, psite_labels_arr,
     num_psites) = fixed_arrays
    x0, n_alpha, beta_start_indices, bounds, _, n_genes, _, num_psites, lin_cons, T_use = \
        get_optimization_parameters(expression_matrix, tf_protein_matrix, n_reg, T_use, psite_labels_arr,
                                    num_psites, c.lower_bound, c.upper_bound, regulators=regulators,
                                    seed=c.start_seed)
    cfg = multistart_config({'method': c.method, 'n_starts': c.n_starts, 'jitter_frac': c.jitter_scale,
                             'seed': c.seed, 'p_random': c.p_random, 'maxiter': c.maxiter, 'tol': c.tol,
                             'n_jobs': c.n_jobs, 'threads_per_worker': c.threads_per_worker,
                             'allow_nonsmooth': c.allow_nonsmooth, 'feasibility_tol': c.feasibility_tol,
                             'acceptance_tol': c.acceptance_tol},
                            prediction_transform=transform)
    logger.info(f'[Multistart] method={cfg.method} n_starts={cfg.n_starts} jitter={cfg.jitter_frac} '
                f'seed={cfg.seed} start_seed={c.start_seed} n_jobs={cfg.n_jobs} '
                f'threads_per_worker={cfg.threads_per_worker}')
    result, all_results = run_optimizer_multistart(
        x0, bounds, lin_cons, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use,
        n_genes, beta_start_indices, num_psites, loss_type, run_optimizer_func=run_optimizer, cfg=cfg, polish=True,
        progress=progress)
    logger.info(f"[Multistart] best fun={result.fun} success={result.success} "
                f"cv={_get_constraint_violation(result)} start_id={getattr(result, 'start_id', None)}")
    summary = export_multistart_results(all_results)
    summary.to_csv(out_dir / 'multistart_summary.csv', index=False)
    save_multistart_solutions_npz(all_results, out_dir / 'multistart_params.npz')
    if c.plots:
        plot_multistart_summary_runtime_overlay(out_dir / 'multistart_summary.csv',
                                                out_path=out_dir / 'multistart_fun_vs_rank_runtime.png',
                                                figsize=(8, 8))

    final_x, final_alpha, final_beta = postprocess_results(result, n_alpha, n_genes, n_reg, beta_start_indices,
                                                           num_psites, reg_map, gene_ids, tf_ids, psite_labels_arr)

    def objective(x, loss=loss_type):
        return objective_(x, expression_matrix, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                          beta_start_indices, num_psites, loss, prediction_transform=transform)

    geom_bounds = [(max(lo, 0.), hi) for lo, hi in bounds] if result.method == 'non-negative' else bounds
    geometry = ParameterGeometry(geom_bounds, regulators, beta_start_indices, num_psites, n_genes, n_reg, lin_cons)
    param_labels = [f"alpha {gene} {tf_ids[regulators[i, j]] if regulators[i, j] >= 0 else 'padding'}"
                    for i, gene in enumerate(gene_ids) for j in range(n_reg)]
    param_labels += [f'beta {tf} {label}' for k, tf in enumerate(tf_ids)
                     for label in ['TF', *psite_labels_arr[k][:num_psites[k]]]]
    eq_labels = [f'sum alpha {gene}' for gene in gene_ids] + [f'sum beta {tf}' for tf in tf_ids]
    kkt = kkt_report(final_x, objective, geometry, eq_labels=eq_labels, param_labels=param_labels)
    logger.info('KKT diagnostics: ' + '; '.join(f"{r.condition} {r.residual:.3g} ({'pass' if r.passed else 'fail'})"
                                                for r in kkt.conditions.itertuples()))

    predictions = np.asarray(compute_predictions(final_x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use,
                                                 n_genes, beta_start_indices, num_psites, transform))
    from tfopt.local.utils.params import prediction_check
    raw = np.asarray(compute_predictions(final_x, regulators, tf_protein_matrix, psite_tensor, n_reg, T_use, n_genes,
                                         beta_start_indices, num_psites, 'none'))  # before the transform
    pred_check = prediction_check(list(gene_ids), raw, logger=logger)
    negative = {'targets': int(pred_check['negative'].sum()), 'time_points': int(pred_check['negative_points'].sum())}
    if c.plots:
        plot_estimated_vs_observed(predictions, expression_matrix, gene_ids, c.time_points, regulators,
                                   tf_protein_matrix, tf_ids, num_targets=n_genes, save_path=out_dir)
    save_results_to_excel(gene_ids, tf_ids, final_alpha, final_beta, psite_labels_arr, expression_matrix,
                          predictions, result.fun, reg_map, filename=workbook, tf_sources=tf_sources,
                          prediction_transform=transform, kkt_report=kkt, method=result.method,
                          prediction_check=pred_check)
    if c.fit_analysis and c.plots:
        from tfopt.fitanalysis.helper import Plotter
        plotter = Plotter(workbook, out_dir)
        for name in ('plot_alpha_distribution', 'plot_beta_barplots', 'plot_heatmap_abs_residuals',
                     'plot_goodness_of_fit', 'plot_kld', 'plot_pca', 'plot_boxplot_alpha', 'plot_boxplot_beta',
                     'plot_cdf_alpha', 'plot_cdf_beta', 'plot_time_wise_residuals'):
            getattr(plotter, name)()

    metrics = fit_metrics(expression_matrix, predictions)
    data_loss = float(objective(final_x, loss_type if loss_type < 5 else 0))
    diagnostics = {'data_fitting_loss': data_loss, 'regularization_loss': result.fun - data_loss,
                   'constraint_penalty': 0., 'total_penalized_objective': result.penalized_fun,
                   'start_seed': c.start_seed, 'prediction_transform': transform, 'n_starts': cfg.n_starts,
                   'jitter_frac': cfg.jitter_frac, 'seed': cfg.seed, 'n_jobs': cfg.n_jobs,
                   'threads_per_worker': cfg.threads_per_worker, 'success': result.success,
                   'accepted': getattr(result, 'accepted', None), 'message': result.message,
                   'constraint_violation': result.constr_violation, 'method': result.method, **metrics}
    diagnostics.update(optimality_diagnostics(final_x, objective, geometry))
    diagnostics.update(final_error=result.final_error, runtime_s=result.runtime_s, nit=result.nit,
                       negative_prediction_targets=negative['targets'], **summary_columns(kkt))
    (out_dir / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    if c.copy_to_ode_data_dir is not None:
        export_to_ode_data_dir(workbook, c.copy_to_ode_data_dir, enabled=True)

    selected = int(getattr(result, 'start_id', -1))
    provenance = {
        'tfopt_version': __version__,
        'git': _git_info(),
        'created_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'python': platform.python_version(),
        'config': c.to_dict(),
        'seeds': {'start_seed': c.start_seed, 'multistart': [int(cfg.seed + i) for i in range(cfg.n_starts)]},
        'selected_start': selected,
        'selected': {'objective': float(result.fun), 'success': bool(result.success),
                     'accepted': bool(getattr(result, 'accepted', False)), 'method': result.method},
        'inputs': [{'name': n, 'path': str(p), 'sha256': _sha256(p), 'bytes': Path(p).stat().st_size}
                   for n, p in (('input1', c.input1), ('input3', c.input3), ('input4', c.input4))],
        'tf_sources': {k: sum(v == k for v in tf_sources.values()) for k in ('protein', 'mrna', 'first_site')},
        'negative_predictions': negative,
        'kkt': {'source': kkt.source, 'passed': kkt.passed, 'conditions': kkt.conditions.to_dict(orient='records')},
    }
    (out_dir / 'run_config.json').write_text(json.dumps(provenance, indent=2, default=str))

    if c.report:
        for gene in gene_ids:
            gene_dir = out_dir / str(gene)
            for path in out_dir.glob(f'{gene}_*'):
                if path.is_file():
                    gene_dir.mkdir(exist_ok=True)
                    shutil.move(str(path), str(gene_dir / path.name))
        from tfopt.local.exporter import latexit
        latexit.main(out_dir)
        create_report(out_dir)
    bundle_path = None
    if c.bundle:
        from tfopt.bundle import make_bundle
        folder = out_dir / f'{out_dir.name}.tfopt'
        bundle_path = make_bundle(out_dir, out_dir=folder, zip=True)
        shutil.rmtree(folder)
        logger.info(f'Run bundle: {bundle_path}')
    logger.info(f'[Local] Report & Results {out_dir}')
    return RunResult(config=c, results_dir=out_dir, workbook=workbook, best_objective=float(result.fun),
                     selected_start=selected, success=bool(result.success),
                     accepted=bool(getattr(result, 'accepted', False)), multistart=summary, kkt=kkt,
                     diagnostics=diagnostics, bundle=bundle_path)


# ----------------------------------------------------------------------------------------------- results

@dataclass
class Results:
    """A results folder read back by `read_results`.

    Attributes:
        results_dir (Path): The folder.
        workbook (Path): The results workbook.
        sheets (dict[str, DataFrame]): Every sheet of the workbook.
        multistart (DataFrame): The multistart summary (one row per start).
        run_config (dict | None): ``run_config.json`` if present.
        diagnostics (dict | None): ``diagnostics.json`` if present.
        best_objective (float): The smallest objective over the starts.
    """

    results_dir: Path
    workbook: Path
    sheets: dict
    multistart: pd.DataFrame
    run_config: dict | None
    diagnostics: dict | None
    best_objective: float


def _find(results_dir: Path, name: str) -> Path:
    for candidate in (results_dir / name, results_dir / 'General' / name):
        if candidate.exists():
            return candidate
    hits = sorted(results_dir.rglob(name))
    if not hits:
        raise FileNotFoundError(f'{name} not found in {results_dir}')
    return hits[0]


def read_results(results_dir, out_file='tfopt_results.xlsx') -> Results:
    """Read a results folder written by `run` (or by ``tfopt-local``).

    Args:
        results_dir (str | Path): The results folder.
        out_file (str): Name of the workbook.

    Returns:
        Results: Workbook sheets, multistart summary and provenance.
    """
    results_dir = Path(results_dir)
    workbook = _find(results_dir, out_file)
    sheets = pd.read_excel(workbook, sheet_name=None)
    multistart = pd.read_csv(_find(results_dir, 'multistart_summary.csv'))
    rc, dj = results_dir / 'run_config.json', results_dir / 'diagnostics.json'
    return Results(results_dir, workbook, sheets, multistart,
                   json.loads(rc.read_text()) if rc.exists() else None,
                   json.loads(dj.read_text()) if dj.exists() else None,
                   float(multistart['fun'].min()))
