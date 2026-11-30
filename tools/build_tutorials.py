#!/usr/bin/env python3
"""Execute the tutorial notebooks and render them as documentation pages (run by ``pixi run -e docs docs-build``).

Every ``notebooks/NN_*.ipynb`` is executed in a temporary copy of the repository (so the working tree and
``notebooks/outputs/`` are not changed) and written to ``docs/tutorials/NN_*.md`` with its outputs and figures, next
to the executed notebook for download. A notebook that raises stops the build. ``docs/tutorials/`` is generated:
it is not tracked.

Usage:
    pixi run -e docs python tools/build_tutorials.py [--timeout SECONDS]
"""
import argparse
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
OUT = ROOT / "docs" / "tutorials"
# The notebooks find the repository root by its pixi.toml and select notebooks/data/toy.toml themselves.
COPY = ["config.toml", "config_loader.py", "tfopt", "processing", "config", "notebooks", "pyproject.toml",
        "pixi.toml"]


def notebooks() -> list:
    """The tutorial notebooks, in order."""
    return sorted(p for p in NOTEBOOKS.glob("[0-9][0-9]_*.ipynb"))


def _title(nb) -> str:
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            m = re.search(r"^#\s+(.+)$", cell.source, re.M)
            if m:
                return m.group(1).strip()
    return "Tutorial"


def main(argv=None) -> int:
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import MarkdownExporter

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--timeout", type=int, default=900, help="seconds per cell")
    args = p.parse_args(argv)

    os.environ["JAX_PLATFORMS"] = "cpu"  # the kernels inherit it: no GPU probing message in the pages
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.pop("TFOPT_CONFIG", None)  # each notebook selects its own configuration
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    index = ["# Tutorials", "",
             "Jupyter notebooks on a small synthetic dataset (`notebooks/data/`, with its configuration "
             "`notebooks/data/toy.toml`) and on the synthetic example project of `tfopt example`, executed when this "
             "site is built. Each page links its notebook; in a clone, open them with the Python kernel of the "
             "`dev` environment, or run them all with `pixi run -e docs docs-tutorials`.", ""]
    with tempfile.TemporaryDirectory(prefix="tfopt-tutorials-") as tmp:
        tmp = Path(tmp)
        for name in COPY:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, tmp / name, ignore=shutil.ignore_patterns("__pycache__", "outputs",
                                                                               ".ipynb_checkpoints"))
            else:
                shutil.copy2(src, tmp / name)
        os.environ["PYTHONPATH"] = str(tmp)  # the copied repository, for notebooks that import tfopt directly
        exporter = MarkdownExporter()
        for path in notebooks():
            nb = nbformat.read(path, as_version=4)
            print(f"executing {path.name}", flush=True)
            NotebookClient(nb, timeout=args.timeout, kernel_name="python3",
                           resources={"metadata": {"path": str(tmp / "notebooks")}}).execute()
            text = nbformat.writes(nb).replace(str(tmp), "<repository>")
            (OUT / path.name).write_text(text)  # the executed notebook, for download
            _fence_text_outputs(nb)
            body, resources = exporter.from_notebook_node(nb, resources={"output_files_dir": f"{path.stem}_files"})
            body = body.replace(str(tmp), "<repository>")
            for fname, data in resources.get("outputs", {}).items():
                (OUT / fname).parent.mkdir(parents=True, exist_ok=True)
                (OUT / fname).write_bytes(data)
            link = (f"[Download the notebook]({path.name}) (executed for this page) · "
                    f"[source](https://github.com/bibymaths/TFOpt/blob/main/notebooks/{path.name})\n\n")
            (OUT / f"{path.stem}.md").write_text(_insert_after_title(body, link))
            index.append(f"- [{_title(nb)}]({path.stem}.md)")
    (OUT / "index.md").write_text("\n".join(index) + "\n")
    print(f"{len(notebooks())} tutorials in {OUT}")
    return 0


def _fence_text_outputs(nb) -> None:
    """Render plain-text outputs (streams, and results with only text/plain) as fenced ``text`` blocks.

    nbconvert writes them as indented blocks, where a line starting with ``[`` can be read as a link reference.
    Outputs with HTML or images (tables, figures) are left as they are.
    """
    import nbformat
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        new = []
        for out in cell.get("outputs", []):
            if out.output_type == "stream":
                text = out.text
            elif out.output_type in ("execute_result", "display_data") and set(out.data) == {"text/plain"}:
                text = out.data["text/plain"]
            else:
                new.append(out)
                continue
            if not text.strip():  # a stray newline would render as an empty block
                continue
            fence = "````" if "```" in text else "```"
            new.append(nbformat.v4.new_output("display_data",
                                              data={"text/markdown": f"{fence}text\n{text.rstrip()}\n{fence}"}))
        cell.outputs = new


def _insert_after_title(body: str, text: str) -> str:
    m = re.search(r"^#\s+.+\n", body, re.M)
    return body[:m.end()] + "\n" + text + body[m.end():] if m else text + body


if __name__ == "__main__":
    sys.exit(main())
