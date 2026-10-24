"""TFOpt adaptation of KinOpt curve_similarity.py at reference commit 78fb06e."""
import pandas as pd
from tfopt.fitanalysis.curves import curve_similarity
from ._common import parser, paths


def main(argv=None):
    cli = parser('Row-aligned TFOpt discrete Fréchet curve similarity; incomplete rows are flagged, not imputed')
    cli.add_argument('--raw-time', action='store_true', help='Use actual minutes instead of time normalized to [0,1]')
    args = cli.parse_args(argv)
    cfg, path = paths(args)
    sheets = pd.read_excel(path, sheet_name=['Observed', 'Estimated'])
    rows, summary = curve_similarity(sheets['Observed'], sheets['Estimated'], cfg.get('time_points'), not args.raw_time)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out_dir/'frechet_tfopt.csv', index=False)
    summary.to_csv(args.out_dir/'frechet_tfopt_summary.csv', index=False)
    print(summary.to_string(index=False))
    return rows


if __name__ == '__main__':
    main()
