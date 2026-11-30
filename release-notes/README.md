# Release notes

One file per version, named after its tag (`v0.2.0.md`). The release workflow
(`.github/workflows/publish.yml`) refuses to publish a tag without its file, or with a file that still contains
`TODO`, and uses the file as the text of the GitHub release.

Write what a user of TFOpt needs to know: highlights, anything that changes results or behaviour, upgrade steps and
known limitations. The commit-level history is in [`docs/CHANGELOG.md`](../docs/CHANGELOG.md).

## Preparing a release

1. Set the version in `pixi.toml` (`[workspace] version`), `pyproject.toml` (`[project] version`),
   `CITATION.cff` (`version`) and `.zenodo.json` (`version`).
2. Write `release-notes/vX.Y.Z.md`.
3. Label the unreleased commits in the changelog: `pixi run changelog-release vX.Y.Z`.
4. Check: `pixi run check-release vX.Y.Z`, `pixi run -e dev test` and `pixi run -e publish build-package`
   (then remove `dist/`); commit.
5. Tag and push the tag (`git tag vX.Y.Z && git push origin vX.Y.Z`). The workflow checks, tests, builds the docs
   and the package, creates the GitHub release (Zenodo archives it and mints the DOI), and publishes the package
   to PyPI from the `pypi` environment (trusted publishing). A version can be uploaded to PyPI only once.
