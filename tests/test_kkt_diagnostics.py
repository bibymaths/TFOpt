"""I5 (issue #13): KKT diagnostics with multipliers, as KinOpt 0.11 tfopt.optimality.kkt_diagnostics."""
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from tfopt.local.optcon.feasibility import ParameterGeometry


def _qp_geometry(n_groups=6, size=5, seed=0):
    regs = np.zeros((n_groups, size), dtype=int)
    counts = np.full(n_groups, size - 1)
    starts = np.arange(n_groups) * size
    bounds = [(0., 1.)] * (n_groups * size) + [(-2., 2.)] * (n_groups * size)
    return ParameterGeometry(bounds, regs, starts, counts, n_groups, size)


def test_known_optimum_passes_with_multipliers():
    from tfopt.optimality.kkt_diagnostics import DEFAULT_TOLERANCES, constraint_matrix, kkt_diagnostics
    g = _qp_geometry()
    c = np.random.default_rng(1).normal(scale=2.0, size=len(g.lower))
    x = np.asarray(g.project(jnp.asarray(c)))              # argmin ½||x - c||² over the feasible set
    grad = x - c
    A, b = constraint_matrix(g.groups, len(x))
    rep = kkt_diagnostics(grad, x, A, b, g.lower, g.upper)
    assert rep.passed, rep.conditions
    assert list(rep.conditions.condition) == list(DEFAULT_TOLERANCES)
    m = rep.multipliers
    assert set(m.kind) == {'equality', 'lower', 'upper'} and (m[m.kind != 'equality'].value >= 0).all()
    assert rep.details['active_lower'] > 0 and rep.details['active_upper'] > 0
    # λ of a group equals −g_i of its free members
    free = (x > g.lower + 1e-9) & (x < g.upper - 1e-9)
    idx, _ = g.groups[0]
    lam0 = m[(m.kind == 'equality') & (m['index'] == 0)].value.iloc[0]
    np.testing.assert_allclose(lam0, -grad[idx][free[idx]], atol=1e-12)


def test_non_optimal_and_infeasible_points_fail():
    from tfopt.optimality.kkt_diagnostics import constraint_matrix, kkt_diagnostics
    g = _qp_geometry()
    c = np.random.default_rng(1).normal(scale=2.0, size=len(g.lower))
    A, b = constraint_matrix(g.groups, len(c))
    x = np.asarray(g.decode(np.random.default_rng(3).uniform(0, 1, g.dimension)))  # feasible, not optimal
    rep = kkt_diagnostics(x - c, x, A, b, g.lower, g.upper)
    verdict = rep.conditions.set_index('condition').passed
    assert not rep.passed and not verdict['stationarity'] and verdict['primal feasibility']
    assert verdict['dual feasibility']                     # estimated bound multipliers are >= 0 by construction
    bad = x.copy(); bad[0] += 0.1                         # breaks Σα = 1 of group 0
    rep = kkt_diagnostics(bad - c, bad, A, b, g.lower, g.upper)
    assert not rep.conditions.set_index('condition').passed['primal feasibility']


def test_overlapping_constraints_are_rejected():
    from tfopt.optimality.kkt_diagnostics import kkt_diagnostics
    A = np.array([[1., 1., 0.], [0., 1., 1.]])
    with pytest.raises(ValueError, match='disjoint'):
        kkt_diagnostics(np.zeros(3), np.full(3, .5), A, np.ones(2), np.zeros(3), np.ones(3))


def test_report_for_a_fit_and_outputs(problem, tmp_path):
    from tfopt.optimality.kkt_diagnostics import kkt_report
    from tfopt.local.opt.optrun import run_optimizer_multistart, MultiStartConfig
    from tfopt.local.exporter.sheetutils import export_multistart_results
    p = problem
    best, rows = run_optimizer_multistart(p['x0'], p['bounds'], p['cons'], *p['args'],
                                          cfg=MultiStartConfig(n_starts=2, seed=3))
    assert best.success and best.kkt_passed                 # the toy fit is exact: a KKT point
    summary = export_multistart_results(rows)
    for column in ('kkt_passed', 'kkt_stationarity', 'kkt_primal_feasibility', 'kkt_dual_feasibility',
                   'kkt_complementary_slackness'):
        assert column in summary.columns
    rep = kkt_report(best.x, lambda x: 0.5 * jnp.sum((x - 1.0) ** 2), p['geometry'])
    assert not rep.passed                                   # not a KKT point of an unrelated objective


def test_workbook_has_kkt_sheets(workbook_file):
    sheets = pd.read_excel(workbook_file[0], sheet_name=None)
    assert {'KKT Diagnostics', 'KKT Multipliers'} <= set(sheets)
    cond = sheets['KKT Diagnostics']
    assert list(cond.columns[:4]) == ['condition', 'residual', 'tolerance', 'passed'] and len(cond) == 4
