"""Fit statistics, distinct from normalized and regularized optimizer losses."""
import numpy as np
from sklearn.metrics import r2_score

def fit_metrics(observed,predicted):
    observed,predicted=np.asarray(observed),np.asarray(predicted)
    residual=observed-predicted
    nonzero=np.abs(observed)>1e-8
    return {'SSE':float(np.sum(residual**2)), 'MSE':float(np.mean(residual**2)),
            'RMSE':float(np.sqrt(np.mean(residual**2))), 'MAE':float(np.mean(np.abs(residual))),
            'MAPE':float(np.mean(np.abs(residual[nonzero]/observed[nonzero]))*100) if nonzero.any() else float('nan'),
            'R^2':float(r2_score(observed.ravel(),predicted.ravel()))}
