"""Independent TOML configuration with KinOpt-style section/mode merging."""
import os
import sys
import tomllib
from pathlib import Path

def _project_root():
    return Path(__file__).resolve().parent

def _deep_merge(base, override):
    result = dict(base)
    for key, value in override.items():
        result[key] = _deep_merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result

def config_path():
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == '--conf' and i + 1 < len(args):
            return Path(args[i+1]).expanduser().resolve()
        if arg.startswith('--conf='):
            return Path(arg.split('=',1)[1]).expanduser().resolve()
    return Path(os.environ.get('TFOPT_CONFIG', _project_root() / 'config.toml')).resolve()

def load(mode='local', section='tfopt'):
    path = config_path()
    with path.open('rb') as handle:
        raw = tomllib.load(handle)
    base = raw.get(section, {})
    cfg = _deep_merge(base, base.get('modes', {}).get(mode, {}))
    cfg['_paths'] = raw.get('paths', {})
    cfg['_root'] = str(path.parent)
    return cfg

def ensure_dirs():
    cfg = load()
    for value in cfg['_paths'].values():
        (Path(cfg['_root']) / value).mkdir(parents=True, exist_ok=True)
