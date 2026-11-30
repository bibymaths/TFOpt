#!/usr/bin/env python3
"""Check that a release tag can be published: the tag, pixi.toml, pyproject.toml, CITATION.cff and .zenodo.json
name the same version, release-notes/<tag>.md exists without TODO, and docs/CHANGELOG.md has a section for the version.

Used by the release workflow (.github/workflows/publish.yml) and before tagging:
    pixi run check-release v0.2.0        # or: python tools/check_release.py --current
"""
import json
import re
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent


def read_versions(root: Path) -> dict:
    """Version recorded in each file (None if missing)."""
    versions = {}
    pixi = root / "pixi.toml"
    versions["pixi.toml"] = tomllib.loads(pixi.read_text()).get("workspace", {}).get("version") if pixi.exists() else None
    pyproject = root / "pyproject.toml"
    versions["pyproject.toml"] = (tomllib.loads(pyproject.read_text()).get("project", {}).get("version")
                                  if pyproject.exists() else None)
    cff = root / "CITATION.cff"
    m = re.search(r'^version:\s*"?([^"\n]+?)"?\s*$', cff.read_text(), re.M) if cff.exists() else None
    versions["CITATION.cff"] = m.group(1) if m else None
    zen = root / ".zenodo.json"
    versions[".zenodo.json"] = json.loads(zen.read_text()).get("version") if zen.exists() else None
    return versions


def check(root: Path, tag: str) -> list:
    """Problems that block publishing `tag` (empty list: ready)."""
    problems = []
    if not re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?", tag):
        problems.append(f'"{tag}" is not a vX.Y.Z tag')
    version = tag[1:] if tag.startswith("v") else tag
    for name, found in read_versions(root).items():
        if found != version:
            problems.append(f"{name} says {found}, the tag says {version}")
    notes = root / "release-notes" / f"{tag}.md"
    if not notes.exists():
        problems.append(f"release-notes/{tag}.md is missing")
    elif re.search(r"\bTODO\b", notes.read_text()):
        problems.append(f"release-notes/{tag}.md still has TODO")
    changelog = root / "docs" / "CHANGELOG.md"
    if not changelog.exists() or not re.search(rf"^## \[?{re.escape(version)}\]? ", changelog.read_text(), re.M):
        problems.append(f"docs/CHANGELOG.md has no section for {version} (pixi run changelog-release {tag})")
    return problems


def main(argv):
    if len(argv) != 1:
        print(__doc__)
        return 2
    tag = f"v{read_versions(ROOT)['pixi.toml']}" if argv[0] == "--current" else argv[0]
    problems = check(ROOT, tag)
    if problems:
        print(f"release {tag} is not ready:\n  - " + "\n  - ".join(problems), file=sys.stderr)
        return 1
    print(f"release {tag}: versions, changelog and release notes agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
