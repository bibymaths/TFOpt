# Transcription-factor optimization

The predictor is the nonnegative clip of the sum of alpha times (protein beta times protein signal plus site betas times site signals). Both objective and export use the same implementation.

Alpha groups contain valid regulators only, are bounded in `[0,1]` and sum to one. Beta groups include protein plus actual sites, can be negative within configured bounds and sum to one. Fixed-zero coefficients remain fixed. Preflight rejects infeasible bounds. LBFGSB optimizes box variables through sequential bounded allocation; ProjectedGradient uses a bounded affine-sum projection. Both enforce exact group constraints. LBFGS is explicitly unconstrained and still checks feasibility.

This is a local nonconvex problem. Feasible convergence is not proof of a unique or global optimum. Sequential parameterization may have degenerate coordinates at active bounds. Projected stationarity diagnostics provide an independent first-order assessment, not a full second-order optimality certificate.

MAE, L1 and zero clipping are nonsmooth. They are not silently smoothed. Quasi-Newton methods on MAE/L1 require explicit opt-in; ProjectedGradient provides projected subgradient behavior without a global convergence guarantee for this nonconvex problem.

SLSQP/trust-constr aliases raise errors. No evolutionary task or backend exists.
