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


def _many_groups(n_groups=60, size=4):
    """Synthetic geometry with many alpha and beta groups (like the shipped problem's 165)."""
    regs = np.zeros((n_groups, size), dtype=int)
    counts = np.full(n_groups, size - 1)
    starts = np.arange(n_groups) * size
    bounds = [(0., 1.)] * (n_groups * size) + [(-4., 4.)] * (n_groups * size)
    return ParameterGeometry(bounds, regs, starts, counts, n_groups, size)


def test_compiled_projection_is_bit_identical_to_eager():
    """I1: the projection is compiled once; results equal the eager code bit for bit."""
    g = _many_groups()
    rng = np.random.default_rng(5)
    for scale in (0.1, 1., 10.):
        x = jnp.asarray(rng.normal(scale=scale, size=len(g.lower)))
        np.testing.assert_array_equal(np.asarray(g.project(x)), np.asarray(g._project_impl(x)))


def test_projection_compiles_once_per_geometry():
    """I1: 64 starting points used to recompile every group's loop on every call (745 s on the shipped problem)."""
    import jax
    g = _many_groups()
    xs = [jnp.full(len(g.lower), float(k)) for k in range(5)]
    g.project(xs[0])
    with jax.log_compiles(True):
        import logging
        records = []
        handler = logging.Handler(); handler.emit = records.append
        log = logging.getLogger('jax'); log.addHandler(handler)
        try:
            for x in xs:
                g.project(x)
        finally:
            log.removeHandler(handler)
    assert not [r for r in records if 'Compiling' in r.getMessage()], len(records)
