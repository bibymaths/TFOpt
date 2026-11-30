"""DECISIONS_T6 4: generated folders (results, caches, built docs) are ignored by git."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which('git') is None or not (ROOT / '.git').exists(), reason='needs a git checkout')
@pytest.mark.parametrize('path', ['results/x.xlsx', 'results_t6_fixed/x.xlsx', 'notebooks/outputs/toy/x.png',
                                  'site/index.html', '.cache/zensical/x', '.pytest_cache/x', 'tfopt/__pycache__/x.pyc',
                                  '.coverage', 'htmlcov/index.html', '.mypy_cache/x', '.ruff_cache/x', '.pixi/x'])
def test_generated_paths_are_ignored(path):
    assert subprocess.run(['git', 'check-ignore', '-q', path], cwd=ROOT).returncode == 0, path
