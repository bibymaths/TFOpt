# Third-party material

TFOpt itself is licensed under BSD-3-Clause ([`LICENSE`](https://github.com/bibymaths/TFOpt/blob/main/LICENSE)), for the code, the documentation and the brand
marks. This file lists material from others that is part of, or used by, this repository.

## Material included in TFOpt

### phoskintime-vis design tokens (GUI stylesheet)

`tfopt/app/static/app.css` (the GUI `tfopt-app`) contains design tokens and base styles copied from phoskintime-vis
(`src/app.css`), by way of KinOpt's `kinopt-app`. They are used under the BSD 3-Clause License:

```
BSD 3-Clause License

Copyright (c) 2026, BioVisForge


Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

The brand marks in `docs/assets/brand/` are original work of this project. `tools/build_brand.py` draws their
letters as strokes; no font outlines are used.

## Runtime dependencies (`pip install tfopt`)

These are installed as dependencies; TFOpt does not distribute them. Versions are those validated in `pixi.lock`.

| Package | Version | License | Used for |
|---|---|---|---|
| NumPy | 2.5.4 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | arrays |
| pandas | 2.3.3 | BSD-3-Clause | tables, CSV and Excel I/O |
| SciPy | 1.18.1 | BSD-3-Clause | SLSQP driver (`scipy-slsqp`), PCHIP interpolation |
| scikit-learn | 1.9.1 | BSD-3-Clause | fit metrics |
| JAX, jaxlib | 0.4.38 | Apache-2.0 | objective and analytic gradients (float64) |
| JAXopt | 0.8.4 | Apache-2.0 | JAXopt methods (projected gradient, L-BFGS-B) |
| Matplotlib | 3.9.1 | Matplotlib License (PSF-based) | figures |
| seaborn | 0.13.2 | BSD-3-Clause | figures |
| Plotly | 7.1.0 | MIT | interactive per-target plots |
| openpyxl | 3.1.5 | MIT | reading workbooks |
| XlsxWriter | 3.2.9 | BSD-2-Clause | writing workbooks |
| NetworkX | 3.7 | BSD-3-Clause | regulatory networks |
| PyArrow | 19.0.1 | Apache-2.0 | Parquet tables of the run bundle |
| Jinja2 | 3.1.6 | BSD-3-Clause | LaTeX tables (pandas `to_latex`) |

## Optional extras (Pixi `viz` environment)

| Package | License | Used for |
|---|---|---|
| gravis | Apache-2.0 | `tfopt network` (interactive network HTML) |
| pydot | MIT | `tfopt diagram` |
| Graphviz | EPL-1.0 | `tfopt diagram` (renderer) |

## Documentation and development tools (not distributed)

Zensical, mkdocstrings and mkdocstrings-python, pymdown-extensions, nbconvert, nbclient, ipykernel, pytest and
pytest-cov, git-cliff, build, twine and Pixi are used to build, test and release TFOpt. Each keeps its own licence.
The documentation site loads KaTeX (MIT) and Mermaid (MIT) from a CDN.

Users are responsible for complying with the licences of all transitive dependencies (see `pixi.lock`).
