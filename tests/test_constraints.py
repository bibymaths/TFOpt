import numpy as np
import jax.numpy as jnp
import pytest
from tfopt.local.optcon.feasibility import ParameterGeometry
from tfopt.local.opt.optrun import generate_multistart_x0

def test_geometry(problem):
    g=problem['geometry'];rng=np.random.default_rng(1)
    for _ in range(8):
        z=rng.uniform(0,1,g.dimension);x=np.asarray(g.decode(z))
        assert g.violation(x)<1e-12
        np.testing.assert_allclose(g.decode(g.encode(x)),x,atol=1e-12)
        projected=np.asarray(g.project(jnp.asarray(rng.normal(size=x.shape))))
        assert g.violation(projected)<1e-12
    ng,nr=problem['args'][6],problem['args'][4]
    assert np.all(problem['x0'][:ng*nr].reshape(ng,nr)[problem['args'][1]<0]==0)
    assert problem['x0'][ng*nr]==1 # TF with no sites


def test_signed_beta_and_infeasible():
    g=ParameterGeometry([(0,1),(-2,2),(-2,2)],[[0]],[0],[1],1,1)
    x=np.asarray(g.project(jnp.array([1.,1.2,-.2])))
    np.testing.assert_allclose(x,[1,1.2,-.2],atol=1e-12)
    for bounds,regs,counts in [([(0,1),(0,.5)],[[0]],[0]), ([(0,1),(-2,2)],[[-1]],[0])]:
        with pytest.raises(ValueError):ParameterGeometry(bounds,regs,[0],counts,1,1)


def test_multistart_initialization(problem):
    kw=dict(n_starts=4,seed=7,geometry=problem['geometry'])
    a=generate_multistart_x0(problem['x0'],problem['bounds'],**kw)
    b=generate_multistart_x0(problem['x0'],problem['bounds'],**kw)
    np.testing.assert_allclose(a,b);np.testing.assert_allclose(a[0],problem['x0'])
    assert all(problem['geometry'].violation(x)<1e-12 for x in a)


def test_fixed_zero_beta():
    from tfopt.local.optcon.construct import build_linear_constraints
    cons=build_linear_constraints(1,1,1,1,[0],[1],[True],[[0]])
    geometry=ParameterGeometry([(0,1),(-2,2),(-2,2)],[[0]],[0],[1],1,1,cons)
    np.testing.assert_allclose(geometry.decode(np.empty(0)),[1,1,0])


def test_nonnegative_method(problem):
    from tfopt.local.opt.optrun import run_optimizer
    p=problem
    res=run_optimizer(p['x0'],p['bounds'],p['cons'],*p['args'],method='non-negative',maxiter=500)
    assert np.min(res.x)>=-1e-12 and res.feasible
