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
