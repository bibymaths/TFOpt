"""Every tutorial notebook is a docs page (rendered by tools/build_tutorials.py when the docs are built)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_notebook_is_in_the_docs_nav():
    nav = (ROOT / "zensical.toml").read_text()
    notebooks = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))
    assert [nb.name[:2] for nb in notebooks] == [f"{i:02d}" for i in range(11)]
    for nb in notebooks:
        assert f'"tutorials/{nb.stem}.md"' in nav, nb.name
    assert '"tutorials/index.md"' in nav


def test_notebooks_are_stored_without_outputs():
    for path in sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb")):
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                assert not cell.get("outputs") and cell.get("execution_count") is None, path.name


def test_docs_build_renders_the_tutorials_first():
    tasks = (ROOT / "pixi.toml").read_text()
    build = re.search(r'^docs-build = "(.*)"$', tasks, re.M).group(1)
    assert build.index("tools/build_tutorials.py") < build.index("zensical build")


def test_generated_tutorials_are_not_tracked():
    assert "/docs/tutorials/" in (ROOT / ".gitignore").read_text().splitlines()
