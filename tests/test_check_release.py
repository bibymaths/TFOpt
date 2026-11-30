"""tools/check_release.py: a release tag is refused unless every version record agrees."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_release", ROOT / "tools" / "check_release.py")
check_release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_release)


def _repo(tmp_path, version="1.2.0", notes="Highlights.\n", changelog_version=None):
    (tmp_path / "pixi.toml").write_text(f'[workspace]\nname = "tfopt"\nversion = "{version}"\n')
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "tfopt"\nversion = "{version}"\n')
    (tmp_path / "CITATION.cff").write_text(f'cff-version: 1.2.0\ntitle: "TFOpt"\nversion: "{version}"\n')
    (tmp_path / ".zenodo.json").write_text(json.dumps({"title": "TFOpt", "version": version}))
    (tmp_path / "release-notes").mkdir()
    (tmp_path / "release-notes" / f"v{version}.md").write_text(notes)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "CHANGELOG.md").write_text(f"# Changelog\n\n## {changelog_version or version} - 2026-12-01\n")
    return tmp_path


def test_consistent_release_passes(tmp_path):
    assert check_release.check(_repo(tmp_path), "v1.2.0") == []


def test_version_mismatches_are_reported(tmp_path):
    root = _repo(tmp_path)
    (root / ".zenodo.json").write_text(json.dumps({"version": "1.1.0"}))
    problems = check_release.check(root, "v1.2.0")
    assert any(".zenodo.json" in p for p in problems)
    assert check_release.check(root, "v1.3.0")  # tag differs from every file


def test_pyproject_version_must_match(tmp_path):
    root = _repo(tmp_path)
    (root / "pyproject.toml").write_text('[project]\nname = "tfopt"\nversion = "1.1.9"\n')
    assert any("pyproject.toml" in p for p in check_release.check(root, "v1.2.0"))


def test_missing_or_unfinished_notes_and_changelog_are_reported(tmp_path):
    root = _repo(tmp_path, notes="TODO: write\n", changelog_version="1.1.0")
    problems = check_release.check(root, "v1.2.0")
    assert any("TODO" in p for p in problems)
    assert any("CHANGELOG" in p for p in problems)
    (root / "release-notes" / "v1.2.0.md").unlink()
    assert any("release-notes/v1.2.0.md" in p for p in check_release.check(root, "v1.2.0"))


def test_bad_tag_is_reported(tmp_path):
    assert any("vX.Y.Z" in p for p in check_release.check(_repo(tmp_path), "1.2.0"))



def test_repository_is_consistent_with_its_own_version():
    version = check_release.read_versions(ROOT)["pixi.toml"]
    assert check_release.check(ROOT, f"v{version}") == []
