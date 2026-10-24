"""Discrete Fréchet diagnostics, independent of fitting objectives."""
import numpy as np
import pandas as pd
from .workbook import aligned_series


def discrete_frechet(first, second):
    """Euclidean discrete Fréchet distance with O(len(second)) working memory."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1] or not len(first) or not len(second):
        raise ValueError('Fréchet curves must be nonempty matrices with matching coordinate dimensions')
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError('Fréchet coordinates must be finite')
    previous = np.full(len(second), np.inf)
    for i, point in enumerate(first):
        current = np.full(len(second), np.inf)
        for j, other in enumerate(second):
            distance = np.linalg.norm(point-other)
            if i == 0 and j == 0:
                current[j] = distance
            else:
                predecessor = min(previous[j], previous[j-1] if j else np.inf,
                                  current[j-1] if j else np.inf)
                current[j] = max(distance, predecessor)
        previous = current
    return float(previous[-1])


def curve_similarity(observed, estimated, time_points=None, normalize_time=True):
    """Align by mRNA; flag incomplete rows without imputation or finite ranks.

    Time coordinates are normalized to [0,1] by default, preserving irregular
    spacing. Amplitudes are unchanged. Raw minutes can be requested explicitly.
    """
    obs, est, times = aligned_series(observed, estimated, time_points)
    obs_ids = set(observed['mRNA'].astype(str).str.strip())
    est_ids = set(estimated['mRNA'].astype(str).str.strip())
    x = (times-times[0])/(times[-1]-times[0]) if normalize_time and len(times)>1 else times-times[0] if normalize_time else times
    rows = []
    for gene in obs.index:
        y_obs, y_est = obs.loc[gene].to_numpy(), est.loc[gene].to_numpy()
        valid = np.isfinite(y_obs).all() and np.isfinite(y_est).all()
        rows.append({'mRNA': gene, 'missing_observed': gene not in obs_ids, 'missing_estimated': gene not in est_ids,
                     'has_missing_values': not valid, 'valid': valid,
                     'frechet': discrete_frechet(np.column_stack([x, y_obs]), np.column_stack([x, y_est])) if valid else np.nan})
    result = pd.DataFrame(rows)
    result['frechet_rank'] = result['frechet'].rank(method='min', na_option='keep').astype('Int64')
    finite = result.loc[result['valid'], 'frechet']
    summary = pd.DataFrame({'Metric': ['rows', 'computed', 'flagged', 'median', 'p90', 'maximum', 'time_normalized'],
                            'Value': [len(result), len(finite), int((~result['valid']).sum()), finite.median(),
                                      finite.quantile(.9), finite.max(), bool(normalize_time)]})
    return result.sort_values('frechet_rank', na_position='last'), summary
