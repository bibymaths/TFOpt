"""TFOpt adaptation of KinOpt network figures at reference commit 78fb06e."""
from pathlib import Path
from tfopt.fitanalysis.figures import read_tables, make_figures
from ._common import parser, read_analysis


def main(argv=None):
    cli = parser('TFOpt publication-quality readout figures and directed networks', signals=True)
    cli.add_argument('--readout-dir', type=Path, help='Read tables from tfopt-network-readout instead of recomputing')
    cli.add_argument('--formats', nargs='+', default=['png','svg'], choices=['png','svg','pdf'])
    cli.add_argument('--dpi', type=int, default=300)
    cli.add_argument('--top-n', type=int, default=25)
    args = cli.parse_args(argv)
    if args.readout_dir is None:
        result = read_analysis(args)
        tables = result.tables
        for warning in result.warnings:
            print('WARNING:',warning)
    else:
        tables = read_tables(args.readout_dir)
    files = make_figures(tables, args.out_dir, args.formats, args.dpi, args.top_n)
    print('Wrote',len(files),'figures to',args.out_dir)
    return files


if __name__ == '__main__':
    main()
