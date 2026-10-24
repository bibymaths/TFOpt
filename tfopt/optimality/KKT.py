"""TF-specific feasibility and first-order projected stationarity diagnostics."""
import jax
import jax.numpy as jnp
import numpy as np

def diagnostics(x, objective, geometry, tolerance=1e-7):
    x=jnp.asarray(x,dtype=jnp.float64)
    gradient=jax.grad(objective)(x)
    residual=x-geometry.project(x-gradient)
    stationarity=float(jnp.max(jnp.abs(residual)))
    violation=geometry.violation(x)
    return {'constraint_violation':violation, 'projected_gradient_inf':stationarity,
            'feasible':violation<=tolerance, 'stationary':stationarity<=tolerance,
            'finite_gradient':bool(np.isfinite(gradient).all())}
