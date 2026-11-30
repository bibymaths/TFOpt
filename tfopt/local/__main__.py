"""tfopt-local: run the TF fit from a config.toml (``python -m tfopt.local`` / ``tfopt-local``).

Runs through ``tfopt.api.run`` (as kinopt-local in KinOpt 0.11). The options keep their underscore names;
``--config PATH`` (or ``--conf PATH``) selects the configuration, else ``TFOPT_CONFIG`` or the clone's config.toml.
``--help`` works without a config.toml; a run without one stops with a clear error.

Originally developed by Philomina Lillie Normann; extended and refined by Abhinav Mishra.
"""
import argparse
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(prog='tfopt-local', description='TFOpt - local mRNA-TF optimization problem.')
    parser.add_argument('--config', '--conf', dest='config', type=Path,
                        help='config.toml (default: TFOPT_CONFIG, else the config.toml of the clone)')
    parser.add_argument('--lower_bound', type=float, help='Lower bound of beta (default: config)')
    parser.add_argument('--upper_bound', type=float, help='Upper bound of beta (default: config)')
    parser.add_argument('--loss_type', type=int, choices=[0, 1, 2, 3, 4, 5, 6],
                        help='0:MSE 1:MAE 2:softl1 3:cauchy 4:arctan 5:elastic-net 6:tikhonov (default: config)')
    parser.add_argument('--prediction_transform', choices=['clip', 'none', 'softplus'],
                        help='Transform of the summed prediction in the objective and in Estimated (default: config)')
    parser.add_argument('--method', choices=['scipy-slsqp', 'lbfgsb', 'projected-gradient', 'non-negative',
                                             'unconstrained'],
                        help='Solver (default: config); scipy-slsqp keeps the constraints exactly')
    parser.add_argument('--copy_to_ode_data_dir', action='store_true',
                        help='Also copy the workbook into [paths].ode_data_dir (never over an existing file)')
    return parser


def main(argv=None):
    """Run the mRNA-TF optimization; raises RuntimeError if the selected fit did not succeed."""
    parser = build_parser()
    args = parser.parse_args(argv)
    from tfopt import api
    import config_loader
    path = args.config.expanduser().resolve() if args.config else config_loader.config_path()
    if not Path(path).is_file():
        parser.error(f'no configuration found at {path}; pass --config PATH (or set TFOPT_CONFIG)')
    overrides = {k: v for k, v in (('lower_bound', args.lower_bound), ('upper_bound', args.upper_bound),
                                   ('loss_type', args.loss_type),
                                   ('prediction_transform', args.prediction_transform),
                                   ('method', args.method)) if v is not None}
    if args.copy_to_ode_data_dir:
        import tomllib
        paths = tomllib.loads(Path(path).read_text()).get('paths', {}) or {}
        overrides['copy_to_ode_data_dir'] = Path(path).resolve().parent / paths.get('ode_data_dir', 'data/ode')
    config = api.load_config(path, **overrides)
    result = api.run(config)
    if not result.success:
        raise RuntimeError(result.diagnostics.get('message', 'the selected fit did not succeed'))
    return result


def console_main() -> None:
    """Console script ``tfopt-local``: `main` with a clean exit (``tfopt._exit.run_and_exit``); a fit that did not
    succeed exits with status 1."""
    from tfopt._exit import run_and_exit
    run_and_exit(main)

if __name__ == '__main__':
    console_main()
