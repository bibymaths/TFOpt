"""The ``tfopt`` command: subcommands for running, checking and post-processing TFOpt (as the ``kinopt`` command).

``tfopt run`` fits the model (the same as ``tfopt-local``), ``tfopt validate`` checks the inputs. Every subcommand
calls the library functions of ``tfopt.api`` (and the other ``tfopt`` modules); see ``tfopt <subcommand> --help``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_RUN_OPTIONS = {
    # option: (RunConfig field, type)
    '--input1': ('input1', Path), '--input3': ('input3', Path), '--input4': ('input4', Path),
    '--results-dir': ('results_dir', Path), '--method': ('method', str), '--n-starts': ('n_starts', int),
    '--jitter-scale': ('jitter_scale', float), '--start-seed': ('start_seed', int), '--seed': ('seed', int),
    '--loss-type': ('loss_type', int), '--lower-bound': ('lower_bound', float),
    '--upper-bound': ('upper_bound', float), '--prediction-transform': ('prediction_transform', str),
    '--tf-protein-source': ('tf_protein_source', str), '--ms-alignment': ('ms_alignment', str),
    '--n-jobs': ('n_jobs', int),
}


def _add_config(p):
    p.add_argument('--config', type=Path, default=None,
                   help='config.toml to read (default: TFOPT_CONFIG, else the config.toml of the clone)')


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the ``tfopt`` command."""
    from tfopt import __version__
    from tfopt.api import MS_ALIGNMENTS, TF_PROTEIN_SOURCES
    from tfopt.local.opt.optrun import METHODS
    parser = argparse.ArgumentParser(prog='tfopt', description=__doc__.splitlines()[0])
    parser.add_argument('--version', action='version', version=f'tfopt {__version__}')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('run', help='fit the model (settings from config.toml, overridable here)')
    _add_config(p)
    choices = {'--method': list(METHODS), '--prediction-transform': ['clip', 'none', 'softplus'],
               '--loss-type': list(range(7)), '--tf-protein-source': list(TF_PROTEIN_SOURCES),
               '--ms-alignment': list(MS_ALIGNMENTS)}
    for opt, (field, typ) in _RUN_OPTIONS.items():
        p.add_argument(opt, type=typ, default=None, choices=choices.get(opt),
                       help=f'overrides `{field}` of config.toml')
    p.add_argument('--no-plots', action='store_true', help='skip the plots and fit-analysis figures')
    p.add_argument('--no-fit-analysis', action='store_true', help='skip the fit-analysis figures')
    p.add_argument('--no-report', action='store_true', help='skip grouping the outputs, LaTeX tables and report.html')
    p.add_argument('--no-bundle', action='store_true', help='skip the run bundle (<results>/<name>.tfopt.zip)')

    p = sub.add_parser('bundle', help='write a run bundle from a results folder, or check one (--check)')
    p.add_argument('path', type=Path, help='results folder (or, with --check, a bundle folder or .zip)')
    p.add_argument('--check', action='store_true', help='validate a bundle against the contract and its hashes')
    p.add_argument('--out', type=Path, default=None, help='bundle folder to write (default <results>.tfopt)')
    p.add_argument('--zip', action='store_true', help='also write <bundle>.zip')
    p.add_argument('--max-input-mb', type=float, default=50.0,
                   help='inputs larger than this are referenced by sha256, not copied (default 50)')

    p = sub.add_parser('validate', help='check input1, input3 and input4 before a run')
    _add_config(p)
    for name in ('--input1', '--input3', '--input4'):
        p.add_argument(name, type=Path, default=None)

    p = sub.add_parser('example', help='write the synthetic example project (config.toml and three CSV files)')
    p.add_argument('folder', type=Path)
    p.add_argument('--n-starts', type=int, default=4)

    p = sub.add_parser('app', help='start the guided GUI (the same as tfopt-app)')
    p.add_argument('app_args', nargs=argparse.REMAINDER, help='options of tfopt-app')

    def readout_options(p):
        p.add_argument('results_dir', type=Path)
        p.add_argument('--input1', type=Path, default=None, help='input1 (default: the path recorded by the run)')
        p.add_argument('--input3', type=Path, default=None, help='input3 (default: the path recorded by the run)')
        p.add_argument('--early', type=int, default=3, help='number of early time points (default 3)')
        p.add_argument('--late', type=int, default=3, help='number of late time points (default 3)')
        p.add_argument('--bound-tol', type=float, default=1e-6, help='tolerance of the at-bound flags (default 1e-6)')
        p.add_argument('--renormalize-alpha', action='store_true',
                       help='redistribute the remaining alpha mass after a TF removal (no refitting)')

    p = sub.add_parser('readout', help='regulatory readout of a results folder: every analysis table as CSV')
    readout_options(p)
    p.add_argument('--out', type=Path, default=None, help='output folder (default <results_dir>/readout)')

    p = sub.add_parser('figures', help='readout figures (TF load, dominance, knockouts, signed edges, fit)')
    readout_options(p)
    p.add_argument('--readout-dir', type=Path, default=None,
                   help='read the tables of `tfopt readout` from this folder instead of recomputing them')
    p.add_argument('--out', type=Path, default=None, help='output folder (default <results_dir>/figures)')
    p.add_argument('--formats', nargs='+', default=['png', 'svg'], choices=['png', 'svg', 'pdf'])
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--top-n', type=int, default=25)

    p = sub.add_parser('network', help='interactive TF -> mRNA network as a self-contained HTML (needs gravis)')
    readout_options(p)
    p.add_argument('--out', type=Path, default=None, help='HTML to write (default <results_dir>/tfopt_network.html)')
    p.add_argument('--mode', choices=['contribution', 'alpha', 'knockout'], default='contribution')
    p.add_argument('--min-alpha', type=float, default=0.0)
    p.add_argument('--edge-labels', action='store_true')

    p = sub.add_parser('similarity', help='Fréchet distance between observed and estimated series per target')
    p.add_argument('results_dir', type=Path)
    p.add_argument('--out', type=Path, default=None, help='CSV to write (default <results_dir>/curve_similarity.csv;'
                                                          ' the summary goes next to it, *_summary.csv)')
    p.add_argument('--raw-time', action='store_true', help='use minutes instead of time normalized to [0, 1]')

    p = sub.add_parser('diagram', help='model diagrams: TF contributions and constraints (needs Graphviz and pydot)')
    _add_config(p)
    p.add_argument('--out', type=Path, default=Path('.'), help='output folder (default: the working directory)')
    p.add_argument('--psites', default='0,2', help='comma-separated illustrative site counts, one per TF')
    p.add_argument('--format', default='png', choices=['png', 'svg', 'pdf'])
    p.add_argument('--dpi', type=int, default=300)
    return parser


def _example(args) -> int:
    from tfopt.examples import write_example
    cfg = write_example(args.folder, n_starts=args.n_starts)
    print(f'example project in {args.folder}: run it with `tfopt run --config {cfg}`')
    return 0


def _app(args) -> int:
    from tfopt.app.__main__ import main as app_main
    return app_main(args.app_args)


def _tables(args):
    from tfopt.analysis import network_readout
    tables = network_readout(args.results_dir, input1=args.input1, input3=args.input3, bound_tol=args.bound_tol,
                             n_early=args.early, n_late=args.late, renormalize=args.renormalize_alpha)
    for warning in tables['warnings']['warning']:
        print(f'warning: {warning}')
    return tables


def _readout(args) -> int:
    out = args.out or args.results_dir / 'readout'
    out.mkdir(parents=True, exist_ok=True)
    for name, table in _tables(args).items():
        table.to_csv(out / f'{name}.csv', index=False)
    print(f'readout tables in {out}')
    return 0


def _figures(args) -> int:
    import pandas as pd
    from tfopt.fitanalysis.figures import make_figures
    if args.readout_dir is not None:
        names = ['regulatory_load', 'target_dominant_regulators', 'knockout_effects', 'edge_contributions',
                 'fit_quality']
        tables = {n: pd.read_csv(args.readout_dir / f'{n}.csv') for n in names}
    else:
        tables = _tables(args)
    out = args.out or args.results_dir / 'figures'
    files = make_figures(tables, out, args.formats, args.dpi, args.top_n)
    print(f'{len(files)} figures in {out}')
    return 0


def _network(args) -> int:
    from tfopt.fitanalysis.networks import build_network, render_gravis
    tables = _tables(args)
    graph = build_network(tables['edge_contributions'], tables['knockout_effects'], mode=args.mode,
                          min_alpha=args.min_alpha)
    try:
        page = render_gravis(graph, edge_labels=args.edge_labels)
    except ImportError:
        print('error: the interactive network needs gravis (pixi run -e viz tfopt network ...)', file=sys.stderr)
        return 1
    out = args.out or args.results_dir / 'tfopt_network.html'
    out.write_text(page, encoding='utf-8')
    print(f'network in {out}')
    return 0


def _similarity(args) -> int:
    from tfopt.analysis import curve_similarity, load_run
    run = load_run(args.results_dir)
    out = args.out or args.results_dir / 'curve_similarity.csv'
    rows = curve_similarity(run.observed, run.estimated, run.time_points, normalize_time=not args.raw_time)
    rows.to_csv(out, index=False)
    rows.attrs['summary'].to_csv(out.with_name(out.stem + '_summary.csv'), index=False)
    print(f'curve similarity in {out}')
    return 0


def _diagram(args) -> int:
    from tfopt import api
    from tfopt.analysis.diagrams import make_tfopt_constraints_graph_dot, make_tfopt_diagram_dot
    config = api.load_config(args.config)
    counts = [int(n) for n in args.psites.split(',')]
    options = dict(tf_psites=counts, n_tfs=len(counts), lower_bound=config.lower_bound,
                   upper_bound=config.upper_bound, dpi=args.dpi)
    for function, name in [(make_tfopt_diagram_dot, 'tfopt_diagram'),
                           (make_tfopt_constraints_graph_dot, 'tfopt_constraints')]:
        try:
            function(str(args.out / f'{name}.{args.format}'), fmt=args.format, **options)
        except RuntimeError as exc:  # Graphviz or pydot missing (optional viz extras)
            print(f'error: {exc}', file=sys.stderr)
            return 1
    print(f'diagrams in {args.out}')
    return 0


def _run(args) -> int:
    from tfopt import api
    overrides = {field: getattr(args, opt.lstrip('-').replace('-', '_')) for opt, (field, _) in _RUN_OPTIONS.items()}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    overrides.update(plots=not args.no_plots, fit_analysis=not args.no_fit_analysis, report=not args.no_report,
                     bundle=not args.no_bundle)
    config = api.load_config(args.config, **overrides)
    result = api.run(config)
    print(f'best objective {result.best_objective:.10g} (start {result.selected_start}; '
          f"{'accepted' if result.accepted else 'NOT accepted'}); results in {result.results_dir}")
    if result.bundle is not None:
        print(f'run bundle: {result.bundle}')
    return 0 if result.success else 1


def _bundle(args) -> int:
    from tfopt.bundle import check_bundle, make_bundle
    if args.check:
        report = check_bundle(args.path)
        for w in report.warnings:
            print(f'warning: {w}')
        for e in report.errors:
            print(f'error: {e}')
        print(f"{args.path}: {'ok' if report.ok else 'INVALID'} ({len(report.errors)} errors)")
        return 0 if report.ok else 1
    out = make_bundle(args.path, out_dir=args.out, zip=args.zip, max_input_bytes=int(args.max_input_mb * 2 ** 20))
    print(f'run bundle: {out}')
    return 0


def _validate(args) -> int:
    from tfopt import api
    config = api.load_config(args.config)  # the time grids and series settings come from the configuration
    inputs = [args.input1 or config.input1, args.input3 or config.input3, args.input4 or config.input4]
    report = api.validate_inputs(*inputs, ms_time_points=config.ms_time_points, time_points=config.time_points,
                                 tf_protein_source=config.tf_protein_source, ms_alignment=config.ms_alignment)
    for row in report.checks.itertuples():
        print(f'[{row.status:7s}] {row.check}' + (f' ({row.count})' if row.count else '')
              + (f': {row.detail}' if row.detail else ''))
    return 0 if report.ok else 1


def main(argv=None) -> int:
    """Entry point of the ``tfopt`` command; returns the exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['app']:  # pass every option through to tfopt-app (argparse REMAINDER drops leading options)
        from tfopt.app.__main__ import main as app_main
        return app_main(argv[1:])
    args = build_parser().parse_args(argv)
    return {'run': _run, 'validate': _validate, 'bundle': _bundle, 'readout': _readout, 'figures': _figures,
            'network': _network, 'similarity': _similarity, 'diagram': _diagram, 'example': _example,
            'app': _app}[args.command](args)


def console_main() -> None:
    """Console script ``tfopt``: `main` with a clean exit (``tfopt._exit.run_and_exit``)."""
    from tfopt._exit import run_and_exit
    run_and_exit(main)

if __name__ == '__main__':
    console_main()
