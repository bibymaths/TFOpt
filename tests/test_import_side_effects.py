"""Importing TFOpt creates no file or folder (proposed issue I3; as KinOpt 0bffd08)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_importing_every_module_creates_nothing(tmp_path):
    cfg = tmp_path / 'cfg' / 'run.toml'
    cfg.parent.mkdir()
    cfg.write_text((ROOT / 'notebooks/data/toy.toml').read_text()
                   .replace('data_dir = "."', f'data_dir = "{ROOT / "notebooks/data"}"'))
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob('*'))
    env = {**os.environ, 'TFOPT_CONFIG': str(cfg), 'MPLBACKEND': 'Agg'}
    run = subprocess.run([sys.executable, '-c', 'import os; cwd=os.getcwd(); from tests.check_imports import main; '
                          'main(); assert os.getcwd()==cwd'], cwd=ROOT, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob('*'))
    assert after == before, set(after) - set(before)


def test_main_creates_output_and_log_folders(tmp_path, monkeypatch):
    from tfopt.local.config import constants
    out, logs = tmp_path / 'r', tmp_path / 'r' / 'logs'
    monkeypatch.setattr(constants, 'OUT_DIR', out)
    monkeypatch.setattr(constants, 'LOG_DIR', logs)
    constants.ensure_output_dirs()
    assert out.is_dir() and logs.is_dir()


def test_no_configuration_is_read_at_import(tmp_path):
    """KinOpt 0.11 parity: importing every module needs no config.toml; settings are read on first use only."""
    missing = tmp_path / 'nowhere' / 'config.toml'
    env = {**os.environ, 'TFOPT_CONFIG': str(missing), 'MPLBACKEND': 'Agg'}
    code = ('from tests.check_imports import main; main()\n'
            'import tfopt.local.config.constants as c\n'
            'try:\n    c.OUT_DIR\nexcept FileNotFoundError:\n    print("lazy ok")\n')
    run = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    assert 'lazy ok' in run.stdout
