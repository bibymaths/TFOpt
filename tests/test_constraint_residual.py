"""DECISIONS_T6 2: Σα = 1 per target and Σβ = 1 per TF are exact after optimisation (residual ≤ 1e-10).

The constraints are enforced by construction, not by a penalty: ProjectedGradient projects every iterate onto the
bounded affine groups (optcon/feasibility.py ParameterGeometry.project), LBFGSB optimises the box coordinates of an
exact stick parameterisation (ParameterGeometry.decode); the objective has no constraint term (objfn/minfn.py).
"""
import numpy as np
import pytest

from tfopt.local.opt.optrun import run_optimizer, run_optimizer_multistart, MultiStartConfig


def _group_residuals(x, problem):
    args = problem['args']
    regs, n_reg, n_genes, starts, counts = args[1], args[4], args[6], args[7], args[8]
    alpha = np.asarray(x[:n_genes * n_reg]).reshape(n_genes, n_reg)
    alpha_res = [abs(alpha[i, regs[i] >= 0].sum() - 1.0) for i in range(n_genes)]
    padded = np.abs(alpha[regs < 0]).max(initial=0.0)
    beta = np.asarray(x[n_genes * n_reg:])
    beta_res = [abs(beta[s:s + 1 + c].sum() - 1.0) for s, c in zip(starts, counts)]
    return max(alpha_res), max(beta_res), padded


@pytest.mark.parametrize('method,loss,extra', [('projected-gradient', 5, {}), ('projected-gradient', 0, {}),
                                               ('lbfgsb', 0, {}), ('lbfgsb', 5, {'allow_nonsmooth': True})])
def test_constraint_residual_after_optimisation(problem, method, loss, extra):
    p = problem
    args = list(p['args'])
    args[-1] = loss
    for seed in (0, 1, 2):
        x0 = p['geometry'].project(np.random.default_rng(seed).normal(size=len(p['x0'])))
        with np.errstate(all='ignore'):
            res = run_optimizer(np.asarray(x0), p['bounds'], p['cons'], *args, method=method, maxiter=300, **extra)
        a, b, padded = _group_residuals(res.x, p)
        assert a <= 1e-10 and b <= 1e-10 and padded == 0.0, (method, loss, a, b, padded)
        assert res.constr_violation <= 1e-10 and res.constraint_penalty == 0.0


def test_multistart_best_residual(problem):
    p = problem
    args = list(p['args'])
    args[-1] = 5
    best, rows = run_optimizer_multistart(p['x0'], p['bounds'], p['cons'], *args,
                                          cfg=MultiStartConfig(n_starts=4, seed=11, jitter_frac=0.10,
                                                               method='projected-gradient', maxiter=300))
    for r in [best, *rows]:
        a, b, _ = _group_residuals(r.x, p)
        assert max(a, b) <= 1e-10
