"""tfopt.api, the tfopt command and the example project (KinOpt 0.11 parity)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def example(tmp_path_factory):
    from tfopt.examples import write_example
    folder = tmp_path_factory.mktemp('example')
    return write_example(folder, n_starts=2)


def test_load_config_defaults_and_overrides(example, tmp_path):
    from tfopt import api
    c = api.load_config(example, n_starts=3)
    assert c.input1 == example.parent / 'data/input1.csv' and c.results_dir == example.parent / 'results'
    assert c.method == 'scipy-slsqp' and c.n_starts == 3 and c.n_jobs == 1 and c.tol == 1e-10
    with pytest.raises(TypeError):
        api.load_config(example, bogus=1)
    with pytest.raises(ValueError):
        api.load_config(example, method='SLSQP')
    # keys absent from a config keep the earlier tfopt-local defaults; jitter_frac is accepted
    grids = 'time_points = [1, 2, 3]\nms_time_points = [0, 1, 2, 3]\n'
    nogrid = tmp_path / 'nogrid.toml'
    nogrid.write_text('[tfopt]\nn_starts = 2\n')
    with pytest.raises(ValueError, match='no built-in time grid'):       # grids come only from the configuration
        api.load_config(nogrid)
    bare = tmp_path / 'bare.toml'
    bare.write_text('[paths]\ndata_dir = "d"\n[tfopt]\njitter_frac = 0.3\n' + grids)
    b = api.load_config(bare)
    assert (b.method, b.n_starts, b.jitter_scale, b.tol, b.n_jobs) == ('lbfgsb', 4, 0.3, 1e-7, 1)
    both = tmp_path / 'both.toml'
    both.write_text('[tfopt]\njitter_frac = 0.3\njitter_scale = 0.1\n' + grids)
    with pytest.raises(ValueError):
        api.load_config(both)
    shipped = api.load_config(ROOT / 'config.toml')
    assert (shipped.method, shipped.n_starts, shipped.jitter_scale, shipped.tol) == ('scipy-slsqp', 64, 0.10, 1e-10)


def test_validate_inputs(example):
    from tfopt import api
    c = api.load_config(example)
    grids = dict(ms_time_points=c.ms_time_points, time_points=c.time_points)
    rep = api.validate_inputs(c.input1, c.input3, c.input4, **grids)
    assert rep.ok, rep.checks
    cov = rep.coverage
    assert (cov['targets'], cov['targets_used'], cov['tfs'], cov['tfs_protein'], cov['tfs_mrna'],
            cov['tfs_excluded'], cov['edges'], cov['edges_used']) == (4, 4, 4, 2, 1, 1, 8, 7)
    assert rep.skipped.to_dict('records') == [{'Source': 'TFD', 'Target': 'G4',
                                               'reason': 'TF has no input1 or input3 series'}]
    i1 = pd.read_csv(c.input1)
    assert not api.validate_inputs(i1.drop(columns='x14'), c.input3, c.input4, **grids).ok          # MS grid mismatch
    assert not api.validate_inputs(pd.concat([i1, i1.iloc[:1]]), c.input3, c.input4, **grids).ok    # duplicated row
    bad = i1.copy(); bad.loc[0, 'x3'] = np.nan
    assert not api.validate_inputs(bad, c.input3, c.input4, **grids).ok                              # missing value
    assert not api.validate_inputs(c.input1, c.input3, pd.DataFrame({'Source': ['TFA']}), **grids).ok
    assert not api.validate_inputs(c.input1, Path('/nonexistent.csv'), c.input4, **grids).ok


def test_run_recovers_the_example_and_records_provenance(example, tmp_path):
    from tfopt import api
    from tfopt.examples import TRUE_ALPHA, TRUE_BETA
    c = api.load_config(example, results_dir=tmp_path / 'r', plots=False, fit_analysis=False, report=False,
                        bundle=False)
    seen = []
    result = api.run(c, progress=lambda done, total, r: seen.append((done, total)), quiet=True)
    assert result.success and result.accepted and result.kkt.passed
    assert seen == [(1, 2), (2, 2)]
    res = api.read_results(c.results_dir)
    alpha = res.sheets['Alpha Values']
    for gene, al in TRUE_ALPHA.items():
        for tf, value in al.items():
            assert abs(alpha[(alpha.mRNA == gene) & (alpha.TF == tf)].Value.iloc[0] - value) < 1e-4, (gene, tf)
    beta = res.sheets['Beta Values']
    for tf, values in TRUE_BETA.items():
        np.testing.assert_allclose(beta[beta.TF == tf].Value.to_numpy(), values, atol=1e-4)
    source = beta[beta.PSite.isna()].set_index('TF').Source.to_dict()
    assert source == {'TFA': 'protein', 'TFB': 'protein', 'TFC': 'mrna'}
    metrics = res.sheets['Optimization Results'].set_index('Metric').Value
    assert metrics['Method'] == 'scipy-slsqp' and metrics['Prediction transform'] == 'clip'
    rc = res.run_config
    assert rc['config']['n_starts'] == 2 and rc['seeds']['multistart'] == [123, 124] and rc['kkt']['passed']
    assert {i['name'] for i in rc['inputs']} == {'input1', 'input3', 'input4'} and len(rc['inputs'][0]['sha256']) == 64
    assert rc['tf_sources'] == {'protein': 2, 'mrna': 1, 'first_site': 0}
    assert (c.results_dir / 'logs').is_dir() and any((c.results_dir / 'logs').iterdir())
    assert res.diagnostics['accepted'] and res.best_objective == pytest.approx(result.best_objective, abs=1e-15)


def _tfopt(*args, cwd=ROOT, env=None):
    return subprocess.run([sys.executable, '-m', 'tfopt', *map(str, args)], cwd=cwd, capture_output=True, text=True,
                          env={**os.environ, 'MPLBACKEND': 'Agg', **(env or {})})


def test_command_line_end_to_end(tmp_path):
    from tfopt import __version__
    v = _tfopt('--version')
    assert v.returncode == 0 and v.stdout.strip() == f'tfopt {__version__}'
    ex = _tfopt('example', tmp_path / 'ex', '--n-starts', '2')
    assert ex.returncode == 0, ex.stderr
    cfg = tmp_path / 'ex/config.toml'
    assert _tfopt('example', tmp_path / 'ex').returncode != 0                     # never overwrites
    val = _tfopt('validate', '--config', cfg)
    assert val.returncode == 0 and '[ok     ] coverage' in val.stdout and 'TF without series' in val.stdout
    run = _tfopt('run', '--config', cfg, '--no-plots', '--no-report', '--no-bundle', '--n-jobs', '1')
    assert run.returncode == 0, run.stderr[-3000:]
    assert 'accepted' in run.stdout
    out = tmp_path / 'ex/results'
    assert _tfopt('readout', out).returncode == 0 and (out / 'readout/regulatory_load.csv').exists()
    sim = _tfopt('similarity', out)
    assert sim.returncode == 0 and len(pd.read_csv(out / 'curve_similarity.csv')) == 4


def test_tfopt_local_help_without_config_and_clear_error(tmp_path):
    env = {'TFOPT_CONFIG': str(tmp_path / 'missing.toml')}
    h = subprocess.run([sys.executable, '-m', 'tfopt.local', '--help'], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, **env})
    assert h.returncode == 0 and all(o in h.stdout for o in ('--config', '--prediction_transform', '--method',
                                                             '--copy_to_ode_data_dir', '--lower_bound', '--loss_type'))
    r = subprocess.run([sys.executable, '-m', 'tfopt.local'], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, **env})
    assert r.returncode == 2 and 'no configuration found' in r.stderr


def test_no_built_in_time_grid():
    """Owner decision: every time grid comes from the configuration; the package defines none."""
    import re
    pattern = re.compile(r'\b(4\.?0?, ?8\.?0?, ?15|0\.0, ?0\.5, ?0\.75|8, ?16, ?30, ?60)')
    for path in (ROOT / 'tfopt').rglob('*.py'):
        if path.parent.name == 'examples':      # the example project writes its own config.toml with its grids
            continue
        assert not pattern.search(path.read_text()), path
    from tfopt.processing.tfseries import build_tf_series
    with pytest.raises(ValueError, match='no built-in time grid'):
        build_tf_series(pd.DataFrame(columns=['GeneID', 'Psite']), pd.DataFrame(columns=['GeneID']))


def test_absorbed_script_commands(tmp_path):
    """The former scripts/ are tfopt subcommands: readout (with its options), figures, network, similarity
    (--raw-time and the summary) and diagram."""
    assert _tfopt('example', tmp_path / 'ex', '--n-starts', '2').returncode == 0
    cfg = tmp_path / 'ex/config.toml'
    assert _tfopt('run', '--config', cfg, '--no-plots', '--no-report', '--no-bundle').returncode == 0
    out = tmp_path / 'ex/results'
    r = _tfopt('readout', out, '--early', '2', '--late', '2', '--bound-tol', '1e-4', '--renormalize-alpha')
    assert r.returncode == 0, r.stderr[-2000:]
    f = _tfopt('figures', out, '--formats', 'png', '--dpi', '80', '--top-n', '3')
    assert f.returncode == 0, f.stderr[-2000:]
    assert len(list((out / 'figures').glob('tfopt_*.png'))) >= 5
    f2 = _tfopt('figures', out, '--readout-dir', out / 'readout', '--formats', 'svg', '--out', tmp_path / 'fig2')
    assert f2.returncode == 0 and list((tmp_path / 'fig2').glob('*.svg'))
    s = _tfopt('similarity', out, '--raw-time')
    assert s.returncode == 0 and (out / 'curve_similarity_summary.csv').exists()
    try:
        import gravis  # noqa: F401
        n = _tfopt('network', out)
        assert n.returncode == 0 and (out / 'tfopt_network.html').read_text().startswith('<')
    except ImportError:
        n = _tfopt('network', out)
        assert n.returncode == 1 and 'needs gravis' in n.stderr
    import shutil
    d = _tfopt('diagram', '--config', cfg, '--out', tmp_path / 'diag', '--format', 'svg')
    import importlib.util
    if shutil.which('dot') and importlib.util.find_spec('pydot'):
        assert d.returncode == 0 and (tmp_path / 'diag/tfopt_diagram.svg').exists()
    else:   # optional viz extras missing: a clear error, no traceback
        assert d.returncode == 1 and ('Graphviz' in d.stderr or 'pydot' in d.stderr) and 'Traceback' not in d.stderr


def test_run_needs_no_discoverable_config(tmp_path):
    """An installed package has no clone config.toml: with every setting given (RunConfig / --config), nothing may
    fall back to the configured defaults (found by the clean-install smoke test)."""
    env = {'TFOPT_CONFIG': str(tmp_path / 'missing' / 'config.toml'), 'PYTHONPATH': str(ROOT)}
    assert _tfopt('example', tmp_path / 'ex', '--n-starts', '2', env=env).returncode == 0
    run = _tfopt('run', '--config', tmp_path / 'ex/config.toml', '--no-plots', env=env, cwd=tmp_path)
    assert run.returncode == 0, run.stderr[-3000:]
    check = _tfopt('bundle', '--check', tmp_path / 'ex/results/results.tfopt.zip', env=env, cwd=tmp_path)
    assert check.returncode == 0 and ': ok' in check.stdout, check.stdout + check.stderr
    code = ('from tfopt import api; c = api.load_config(r"%s", n_starts=1, plots=False, report=False, bundle=False,'
            ' results_dir=r"%s"); r = api.run(c, quiet=True); print("ok", r.success)'
            % (tmp_path / 'ex/config.toml', tmp_path / 'lib'))
    lib = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(ROOT), 'MPLBACKEND': 'Agg', **env})
    assert lib.returncode == 0 and 'ok True' in lib.stdout, lib.stderr[-3000:]
