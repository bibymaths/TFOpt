"""KKT diagnostics for TFOpt's constrained fit: Lagrange multipliers and the four KKT residuals (issue #13, I5).

Same names, report and tolerances as KinOpt 0.11 (``kinopt.optimality.kkt_diagnostics``). TFOpt solves ``min f(x)``
subject to linear equalities ``A x = b`` (Σα = 1 per target over its real edges, Σβ = 1 per TF) and bounds
``l <= x <= u``. At a KKT point there are multipliers λ (free sign) and μ_l, μ_u >= 0 with

- stationarity: ``∇f(x) + Aᵀλ - μ_l + μ_u = 0``;
- primal feasibility: ``A x = b`` and ``l <= x <= u``;
- dual feasibility: ``μ_l >= 0`` and ``μ_u >= 0``;
- complementary slackness: ``μ_l · (x - l) = 0`` and ``μ_u · (u - x) = 0``.

λ and μ are estimated by least squares on the stationarity equation, with μ >= 0 on the active bounds only, as in
KinOpt. KinOpt solves that with ``scipy.optimize.lsq_linear``. TFOpt's equality rows are disjoint (every parameter
belongs to at most one group), so the problem separates into one convex, piecewise-quadratic problem in λ per group,
solved here exactly by bisection on its monotone derivative. No ``scipy.optimize`` is used (TFOpt's architecture
test). Each residual is compared with a tolerance and gets a pass/fail verdict.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: Default tolerances (as KinOpt 0.11). Stationarity is relative to max(1, ||∇f||_inf).
DEFAULT_TOLERANCES = {
    "stationarity": 1e-5,
    "primal feasibility": 1e-10,
    "dual feasibility": 1e-10,
    "complementary slackness": 1e-8,
}


@dataclass
class KKTReport:
    """Result of `kkt_diagnostics`.

    Attributes:
        conditions (DataFrame): One row per condition: 'condition', 'residual', 'tolerance', 'passed'.
        multipliers (DataFrame): One row per multiplier: 'kind' ('equality', 'lower', 'upper'), 'index' (row of
            ``A`` or parameter index), 'label', 'value'.
        source (str): 'solver' if λ came from the solver, 'estimated' otherwise.
        passed (bool): True if every condition passed.
        details (dict): Further numbers: gradient norm, active-bound counts, active-set tolerance.
    """

    conditions: pd.DataFrame
    multipliers: pd.DataFrame
    source: str
    passed: bool
    details: dict = field(default_factory=dict)


def constraint_matrix(groups, n_params):
    """Build ``A`` and ``b`` from TFOpt's sum constraints, ``[(indices, target), ...]`` (``ParameterGeometry.groups``).

    Returns:
        tuple: ``(A, b)`` with ``A`` of shape (m, n_params).
    """
    A = np.zeros((len(groups), n_params))
    b = np.zeros(len(groups))
    for i, (indices, target) in enumerate(groups):
        A[i, np.asarray(indices, dtype=int)] = 1.0
        b[i] = float(target)
    return A, b


def _group_lambda(g, lower_only, upper_only, free, iters=200):
    """λ minimising Σ_free (g+λ)² + Σ_lower min(0, g+λ)² + Σ_upper max(0, g+λ)² (convex, monotone derivative)."""
    def slope(lam):
        r = g + lam
        return np.sum(r[free]) + np.sum(np.minimum(r[lower_only], 0.)) + np.sum(np.maximum(r[upper_only], 0.))
    if g.size == 0:
        return 0.0
    lo, hi = float(np.min(-g)) - 1.0, float(np.max(-g)) + 1.0
    if not free.any() and slope(lo) == 0 and slope(hi) == 0:
        return 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if slope(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 4 * np.finfo(float).eps * max(1.0, abs(mid)):
            break
    # Prefer the midpoint of the set of zero slope (a flat minimum when no member is free).
    return 0.5 * (lo + hi)


def kkt_diagnostics(grad, x, A, b, lower, upper, solver_multipliers=None, tolerances=None, active_tol=1e-10,
                    eq_labels=None, param_labels=None):
    """Compute KKT multipliers and residuals at a point (same signature and report as KinOpt 0.11).

    Args:
        grad (array): Gradient of the objective at ``x``, shape (n,).
        x (array): Point to check, shape (n,).
        A (array): Equality constraint matrix, shape (m, n); its rows must be disjoint (TFOpt's groups).
        b (array): Equality right-hand side, shape (m,).
        lower, upper (array): Bounds, shape (n,). For fixed parameters ``lower == upper``.
        solver_multipliers (array | None): Equality multipliers from a solver (convention ∇f = Σ m_i ∇h_i + bound
            terms, as SciPy SLSQP). TFOpt's JAXopt solvers report none, so λ is estimated.
        tolerances (dict | None): Overrides of `DEFAULT_TOLERANCES`.
        active_tol (float): A bound is active when ``x - l <= active_tol`` (or ``u - x <= active_tol``).
        eq_labels, param_labels (list[str] | None): Labels of the constraints and parameters.

    Returns:
        KKTReport: Conditions with verdicts, multipliers and details.

    Raises:
        ValueError: The equality rows overlap (a parameter in more than one group).
    """
    tol = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    g = np.asarray(grad, dtype=float)
    x = np.asarray(x, dtype=float)
    A = np.atleast_2d(np.asarray(A, dtype=float))
    b = np.asarray(b, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    m, n = A.shape
    member = A != 0
    if np.any(member.sum(axis=0) > 1):
        raise ValueError('kkt_diagnostics needs disjoint equality groups (each parameter in at most one row)')
    if np.any(A[member] != 1.0):
        raise ValueError('kkt_diagnostics expects sum constraints (coefficients 1)')

    at_l = x - lower <= active_tol
    at_u = upper - x <= active_tol
    both = at_l & at_u                                   # fixed parameters: either multiplier absorbs the gradient
    lower_only, upper_only = at_l & ~both, at_u & ~both
    free = ~at_l & ~at_u

    if solver_multipliers is not None:
        source = 'solver'
        lam = -np.asarray(solver_multipliers, dtype=float).reshape(m)
    else:
        source = 'estimated'
        lam = np.array([_group_lambda(g[row], lower_only[row], upper_only[row], free[row]) for row in member])
    shift = A.T @ lam                                    # λ of each parameter's group (0 outside any group)
    r = g + shift
    mu_l = np.where(lower_only, np.maximum(r, 0.), 0.) + np.where(both, np.maximum(r, 0.), 0.)
    mu_u = np.where(upper_only, np.maximum(-r, 0.), 0.) + np.where(both, np.maximum(-r, 0.), 0.)

    gnorm = float(np.max(np.abs(g))) if g.size else 0.0
    stat = float(np.max(np.abs(g + A.T @ lam - mu_l + mu_u), initial=0.0)) / max(1.0, gnorm)
    primal = float(max(np.max(np.abs(A @ x - b), initial=0.0), np.max(lower - x, initial=0.0),
                       np.max(x - upper, initial=0.0), 0.0))
    dual = float(max(-np.min(mu_l, initial=0.0), -np.min(mu_u, initial=0.0), 0.0))
    comp = float(max(np.max(np.abs(mu_l * (x - lower)), initial=0.0),
                     np.max(np.abs(mu_u * (upper - x)), initial=0.0)))
    rows = [('stationarity', stat), ('primal feasibility', primal), ('dual feasibility', dual),
            ('complementary slackness', comp)]
    conditions = pd.DataFrame([{'condition': c, 'residual': v, 'tolerance': tol[c], 'passed': bool(v <= tol[c])}
                               for c, v in rows])
    eq_labels = list(eq_labels) if eq_labels is not None else [f'constraint {i}' for i in range(m)]
    param_labels = list(param_labels) if param_labels is not None else [f'x{i}' for i in range(n)]
    act_l, act_u = np.flatnonzero(at_l), np.flatnonzero(at_u)
    mult = [{'kind': 'equality', 'index': i, 'label': eq_labels[i], 'value': float(lam[i])} for i in range(m)]
    mult += [{'kind': 'lower', 'index': int(i), 'label': param_labels[i], 'value': float(mu_l[i])} for i in act_l]
    mult += [{'kind': 'upper', 'index': int(i), 'label': param_labels[i], 'value': float(mu_u[i])} for i in act_u]
    multipliers = pd.DataFrame(mult, columns=['kind', 'index', 'label', 'value'])
    details = {'gradient_inf_norm': gnorm, 'active_lower': int(act_l.size), 'active_upper': int(act_u.size),
               'active_tol': active_tol}
    return KKTReport(conditions, multipliers, source, bool(conditions['passed'].all()), details)


def kkt_report(x, objective, geometry, tolerances=None, eq_labels=None, param_labels=None):
    """KKT diagnostics of ``objective`` at ``x`` for a ``ParameterGeometry`` (its groups and effective bounds)."""
    import jax
    import jax.numpy as jnp
    grad = np.asarray(jax.grad(objective)(jnp.asarray(x, dtype=jnp.float64)))
    A, b = constraint_matrix(geometry.groups, len(geometry.lower))
    return kkt_diagnostics(grad, x, A, b, geometry.lower, geometry.upper, tolerances=tolerances,
                           eq_labels=eq_labels, param_labels=param_labels)


def summary_columns(report):
    """Per-start summary fields: kkt_passed and one residual per condition."""
    res = report.conditions.set_index('condition').residual
    return {'kkt_passed': report.passed, 'kkt_stationarity': float(res['stationarity']),
            'kkt_primal_feasibility': float(res['primal feasibility']),
            'kkt_dual_feasibility': float(res['dual feasibility']),
            'kkt_complementary_slackness': float(res['complementary slackness'])}
