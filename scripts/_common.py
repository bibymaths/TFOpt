"""Shared read-only CLI configuration for scientific interfaces."""
import argparse
from pathlib import Path
from tfopt.fitanalysis.workbook import analysis_config, load_workbook
from tfopt.fitanalysis.regulatory import analyze


def parser(description, signals=False):
    result = argparse.ArgumentParser(description=description)
    result.add_argument('--conf', type=Path, help='TFOpt TOML; paths resolve relative to this file')
    result.add_argument('--workbook', type=Path, help='Fitted TFOpt XLSX (default: configured results workbook)')
    result.add_argument('--out-dir', type=Path, default=Path('results_scripts/tfopt'))
    if signals:
        result.add_argument('--input1', type=Path, help='Raw TF signals; defaults to configured input1 if present')
        result.add_argument('--input3', type=Path, help='Optional full mRNA input for the legacy fallback')
        result.add_argument('--renormalize-alpha', action='store_true', help='Redistribute remaining alpha mass after removal; no refitting')
        result.add_argument('--early', type=int, default=3)
        result.add_argument('--late', type=int, default=3)
        result.add_argument('--bound-tol', type=float, default=1e-6)
    return result


def paths(args):
    cfg = analysis_config(args.conf)
    root, settings = cfg['_root'], cfg['_paths']
    workbook = args.workbook or root / settings.get('results_dir', 'results') / cfg.get('out_file', 'tfopt_results.xlsx')
    return cfg, workbook


def read_analysis(args):
    cfg, path = paths(args)
    data = cfg['_root'] / cfg['_paths'].get('data_dir', 'data')
    input1 = args.input1
    if input1 is None:
        candidate = data / cfg.get('input1', 'input1.csv')
        input1 = candidate if candidate.is_file() else None
    input3 = args.input3
    if input3 is None:
        candidate = data / cfg.get('input3', 'input3.csv')
        input3 = candidate if candidate.is_file() else None
    workbook = load_workbook(path, cfg.get('time_points'))
    return analyze(workbook, input1, input3, lower_bound=cfg.get('lower_bound', -4.),
                   upper_bound=cfg.get('upper_bound', 4.), bound_tol=args.bound_tol,
                   n_early=args.early, n_late=args.late, renormalize=args.renormalize_alpha,
                   ms_time_points=cfg.get('ms_time_points'), ms_alignment=cfg.get('ms_alignment', 'by_time'))
