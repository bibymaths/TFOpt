"""SciPy SLSQP driver with exact constraints and analytic JAX gradients ("scipy-slsqp"; as KinOpt).

Approved in DECISIONS_T6 (seventh block, item 1; AGENTS.md): JAX evaluates the objective and its gradient; SciPy
SLSQP is the optimisation driver for exact constraints. Finite-difference gradients are not allowed. The objective
gradient comes from ``jax.value_and_grad`` (jitted), and the equality constraints are linear (Σα = 1 per target over
its real edges, Σβ = 1 per TF), so their Jacobian is the constant matrix ``A``.

Only the coefficients that belong to a constraint group are optimised. Padded α slots and other fixed coordinates
keep the geometry's fixed values. The bounds are the geometry's effective bounds. This is the only TFOpt module that
imports ``scipy.optimize`` (architecture test).
"""
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

#: Iteration cap, as KinOpt's SLSQP_MAXITER.
SLSQP_MAXITER = 20000


def group_variables(geometry):
    """Indices of the coefficients in constraint groups, and ``(A, b)`` of the groups over those indices."""
    var = np.unique(np.concatenate([np.asarray(i, dtype=int) for i, _ in geometry.groups]))
    pos = {int(v): k for k, v in enumerate(var)}
    A = np.zeros((len(geometry.groups), len(var)))
    b = np.zeros(len(geometry.groups))
    for r, (indices, target) in enumerate(geometry.groups):
        A[r, [pos[int(i)] for i in indices]] = 1.0
        b[r] = float(target)
    return var, A, b


def run_scipy_slsqp(fun, geometry, x0, tol=1e-10, maxiter=SLSQP_MAXITER):
    """Minimise ``fun`` (a JAX function of the full parameter vector) with SLSQP under TFOpt's exact constraints.

    Args:
        fun (callable): JAX-traceable objective of the full parameter vector.
        geometry (ParameterGeometry): Groups, fixed values and effective bounds.
        x0 (array): Starting point (full vector); only the grouped coordinates are used.
        tol (float): SLSQP ``ftol``.
        maxiter (int): SLSQP iteration cap.

    Returns:
        dict: ``x`` (full vector), ``success``, ``status``, ``message``, ``nit``, ``nfev``, ``njev``.
    """
    var, A, b = group_variables(geometry)
    base = jnp.asarray(geometry.fixed)
    var_j = jnp.asarray(var)

    def full(z):
        return base.at[var_j].set(z)

    value_and_grad = jax.jit(jax.value_and_grad(lambda z: fun(full(z))))

    def fun_and_jac(z):
        value, grad = value_and_grad(jnp.asarray(z, dtype=jnp.float64))
        return float(value), np.asarray(grad, dtype=np.float64)

    res = minimize(fun_and_jac, np.asarray(x0, dtype=np.float64)[var], jac=True, method='SLSQP',
                   bounds=list(zip(geometry.lower[var], geometry.upper[var])),
                   constraints=[{'type': 'eq', 'fun': lambda z: A @ z - b, 'jac': lambda z: A}],
                   options={'ftol': float(tol), 'maxiter': int(maxiter)})
    x = np.asarray(full(jnp.asarray(res.x, dtype=jnp.float64)))
    return {'x': x, 'success': bool(res.success), 'status': int(res.status), 'message': str(res.message),
            'nit': int(res.nit), 'nfev': int(getattr(res, 'nfev', 0)), 'njev': int(getattr(res, 'njev', 0))}
