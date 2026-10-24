# Scripts

From the repository root:

```bash
pixi run tfopt-local --conf notebooks/data/toy.toml
pixi run tfopt-fitanalysis
pixi run -e dev check-import
pixi run -e dev test
pixi run -e dev test-cov
pixi run -e docs docs-serve
pixi run -e docs docs-build
pixi run changelog
```

Supply the same configuration for analysis as optimization. Changelog generation is local Git history only and does not need GitHub API access. Review generated changelog changes before committing.

## Dashboard and scientific interfaces

```bash
pixi install -e viz
pixi run -e viz tfopt-dashboard
pixi run tfopt-network-readout --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis
pixi run tfopt-curve-similarity --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis
pixi run tfopt-network-viz --readout-dir notebooks/outputs/analysis --out-dir notebooks/outputs/analysis --formats png svg pdf
pixi run -e viz tfopt-diagrams --conf notebooks/data/toy.toml --out-dir notebooks/outputs/analysis
```

Generate the toy fit first with `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local`. Supply `--workbook` and raw `--input1`/`--input3` for other fitted datasets. No analysis command refits the model. Outputs default to ignored results_scripts/tfopt/; dashboard downloads are in memory.

See [analysis methodology](analysis.md) for workbook schemas, raw signal conventions, RNA times, missingness, fixed-parameter removal, dominance/load units, Fréchet interpretation and diagram rendering. Optional visualization smoke test: `pixi run -e full python -m tests.dashboard_smoke`.
