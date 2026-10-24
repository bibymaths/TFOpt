# Metrics and losses

Loss selectors preserve the original mean across genes and times: 0 squared error; 1 absolute error; 2 `2*(sqrt(1+r²)-1)`; 3 `log(1+r²)`; 4 `atan(r²)`; 5 MSE plus `1e-6*sum(abs(beta))+1e-6*dot(beta,beta)`; 6 MSE plus `1e-6*dot(beta,beta)`.

SSE is the unnormalized sum of squared residuals; MSE is its mean; RMSE is its square root. MAE and R² are reported separately. MAPE excludes absolute observed values <=1e-8; an all-zero observation array gives NaN. Fit losses, regularization, constraint penalty (zero for exact feasible solvers) and total penalized objective are separate fields in diagnostics.json. `result.fun` is never labelled SSE.
