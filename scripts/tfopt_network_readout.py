"""TFOpt adaptation of KinOpt network readout at reference commit 78fb06e."""
from ._common import parser, read_analysis


def main(argv=None):
    args = parser('TFOpt signed regulatory contributions and fixed-parameter TF removal', signals=True).parse_args(argv)
    result = read_analysis(args)
    result.write(args.out_dir)
    for warning in result.warnings:
        print('WARNING:', warning)
    print(result.tables['regulatory_load'].to_string(index=False))
    print('Tables written to', args.out_dir)
    return result


if __name__ == '__main__':
    main()
