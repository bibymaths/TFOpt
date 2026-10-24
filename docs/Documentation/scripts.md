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
