import numpy as np
import pytest
from types import SimpleNamespace
from tfopt.local.opt.optrun import run_optimizer,run_optimizer_multistart,MultiStartConfig,_result_sort_key

@pytest.mark.parametrize('method',['lbfgsb','projected-gradient'])
def test_fit(problem,method):
    p=problem
    res=run_optimizer(p['x0'],p['bounds'],p['cons'],*p['args'],method=method,maxiter=1500,tol=1e-7)
    assert res.success,res
    assert res.fun<1e-10 and res.constr_violation<1e-8
    for key in ['x','fun','success','status','message','nit','final_error','feasible','runtime_s','method','penalized_fun']:
        assert hasattr(res,key)
    assert res.runtime_s>=0


def test_methods_and_failure_reporting(problem):
    p=problem
    with pytest.raises(ValueError,match='Unsupported'):
        run_optimizer(p['x0'],p['bounds'],p['cons'],*p['args'],method='SLSQP')
    args=list(p['args']);args[-1]=5
    with pytest.raises(ValueError,match='nonsmooth'):
        run_optimizer(p['x0'],p['bounds'],p['cons'],*args)
    res=run_optimizer(p['x0'],p['bounds'],p['cons'],*p['args'],maxiter=1,tol=1e-14)
    assert not res.success and res.status!=0
    # Unconstrained LBFGS reports actual infeasibility instead of assuming success.
    res=run_optimizer(p['x0'],p['bounds'],p['cons'],*p['args'],method='unconstrained',maxiter=20)
    assert res.feasible == (res.constr_violation<=1e-8)


def test_multistart_and_ranking(problem):
    p=problem;cfg=MultiStartConfig(n_starts=2,seed=2)
    a,rows=run_optimizer_multistart(p['x0'],p['bounds'],p['cons'],*p['args'],cfg=cfg)
    b,rows2=run_optimizer_multistart(p['x0'],p['bounds'],p['cons'],*p['args'],cfg=cfg)
    np.testing.assert_allclose(a.x,b.x,atol=1e-12)
    assert a.success and len(rows)==2
    cases=[SimpleNamespace(feasible=f,success=s,constr_violation=v,fun=loss,runtime_s=0) for f,s,v,loss in [(False,False,1,0),(True,False,0,0),(True,True,0,1)]]
    assert sorted(cases,key=_result_sort_key)==list(reversed(cases))


def test_feasible_successes_rank_by_loss_before_roundoff():
    worse = SimpleNamespace(feasible=True, success=True, constr_violation=0., fun=1., runtime_s=0.)
    better = SimpleNamespace(feasible=True, success=True, constr_violation=1e-16, fun=.01, runtime_s=1.)
    assert min((worse, better), key=_result_sort_key) is better
    # Infeasible fits still rank by actual violation before objective.
    smaller_violation = SimpleNamespace(feasible=False, success=False, constr_violation=.01, fun=1., runtime_s=1.)
    lower_loss = SimpleNamespace(feasible=False, success=False, constr_violation=.1, fun=0., runtime_s=0.)
    assert min((smaller_violation, lower_loss), key=_result_sort_key) is smaller_violation


def test_polishing_preserves_better_feasible_fit(problem):
    p = problem
    results = iter([
        SimpleNamespace(x=p['x0'], feasible=True, success=True, constr_violation=0., fun=1., runtime_s=0.),
        SimpleNamespace(x=p['x0'], feasible=True, success=True, constr_violation=1e-16, fun=.01, runtime_s=1.),
    ])
    best, starts = run_optimizer_multistart(
        p['x0'], p['bounds'], p['cons'], *p['args'],
        run_optimizer_func=lambda *args: next(results), cfg=MultiStartConfig(n_starts=1), polish=True,
    )
    assert best.fun == .01
    assert starts[0].fun == 1.


@pytest.mark.parametrize('maxiter', [1, 1000])
def test_lbfgsb_recovers_from_collapsed_alpha_stick(maxiter):
    from tfopt.local.objfn.minfn import objective_wrapper
    from tfopt.local.optcon.feasibility import ParameterGeometry
    from tfopt.optimality.KKT import diagnostics
    # The encoded box gradient is zero at [1, 0, 0], despite a feasible descent
    # toward the third TF. This must not be accepted as original-space convergence.
    protein = np.repeat([[1.], [0.], [1.1]], 3, axis=1)
    args = (np.full((1, 3), 1.1), np.array([[0, 1, 2]]), protein,
            np.zeros((3, 0, 3)), 3, 3, 1, np.arange(3), np.zeros(3, dtype=int), 0)
    bounds = [(0., 1.)] * 3 + [(-2., 2.)] * 3
    x0 = np.array([1., 0., 0., 1., 1., 1.])
    result = run_optimizer(x0, bounds, [], *args, tol=1e-7, maxiter=maxiter)
    geometry = ParameterGeometry(bounds, args[1], args[7], args[8], 1, 3)
    check = diagnostics(result.x, lambda x: objective_wrapper(x, *args), geometry)
    assert result.refinement_method == 'projected-gradient'
    assert result.refinement_nit > 0
    assert result.projected_gradient_inf == pytest.approx(check['projected_gradient_inf'])
    if maxiter == 1:
        assert not check['stationary'] and not result.success
        assert result.status != 0 and result.final_error > 1e-7
        assert 'did not establish convergence' in result.message
    else:
        assert check['stationary'], result
        assert result.success and result.fun < 1e-10, result
        assert result.projected_gradient_inf <= 1e-7
        assert 'after projected-gradient refinement' in result.message


def test_multistart_accepts_only_success_within_1e10():
    """DECISIONS_T6 4: feasible starts rank by objective; only success=True with residual <= 1e-10 is accepted."""
    from tfopt.local.opt.optrun import _result_sort_key
    unsuccessful = SimpleNamespace(feasible=True, success=False, constr_violation=0., fun=0.001, runtime_s=0.)
    loose = SimpleNamespace(feasible=True, success=True, constr_violation=5e-9, fun=0.01, runtime_s=0.)
    accepted = SimpleNamespace(feasible=True, success=True, constr_violation=1e-12, fun=0.5, runtime_s=0.)
    accepted_better = SimpleNamespace(feasible=True, success=True, constr_violation=1e-11, fun=0.2, runtime_s=9.)
    order = sorted([unsuccessful, loose, accepted, accepted_better], key=_result_sort_key)
    assert order[:2] == [accepted_better, accepted]
    assert MultiStartConfig().acceptance_tol == 1e-10


def test_multistart_marks_accepted_starts(problem):
    p = problem
    best, rows = run_optimizer_multistart(p['x0'], p['bounds'], p['cons'], *p['args'],
                                          cfg=MultiStartConfig(n_starts=2, seed=3))
    assert all(hasattr(r, 'accepted') for r in rows) and best.accepted
    from tfopt.local.exporter.sheetutils import export_multistart_results
    assert 'accepted' in export_multistart_results(rows).columns


def _tfopt_warnings(run):
    import logging
    records = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = records.append
    logger = logging.getLogger('tfopt')
    logger.addHandler(handler)
    try:
        out = run()
    finally:
        logger.removeHandler(handler)
    return out, [r.getMessage() for r in records]


def test_warning_when_no_start_is_accepted(problem):
    """As KinOpt 0.11.0's select_start: if no start passes the acceptance rule, a warning says so and the earlier
    ranking (feasible, successful, objective) selects the start; an accepted start gives no warning."""
    p = problem
    (best, rows), messages = _tfopt_warnings(lambda: run_optimizer_multistart(
        p['x0'], p['bounds'], p['cons'], *p['args'], cfg=MultiStartConfig(n_starts=2, seed=3, maxiter=1, tol=1e-14)))
    assert not any(r.accepted for r in rows) and not best.accepted
    assert any('No start passed the acceptance rule' in m for m in messages), messages
    (best, rows), messages = _tfopt_warnings(lambda: run_optimizer_multistart(
        p['x0'], p['bounds'], p['cons'], *p['args'], cfg=MultiStartConfig(n_starts=2, seed=3)))
    assert best.accepted and not any('No start passed' in m for m in messages)
