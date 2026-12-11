"""Fraction-of-minimum imputation and pooled-QC random forest drift correction."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

log = logging.getLogger(__name__)

THRESHOLD = 1e-3  # default of imputation.threshold


def half_min_impute(
    peak_areas: pd.DataFrame, threshold: float = THRESHOLD, fraction: float = 0.5
) -> pd.DataFrame:
    """Replace NaN and areas <= threshold with ``fraction`` x the feature's smallest area above it.

    ``peak_areas`` is features x samples.
    """
    values = peak_areas.to_numpy(dtype=float)
    present = values > threshold
    empty = ~present.any(axis=1)
    if empty.any():
        names = list(peak_areas.index[empty])
        raise ValueError(f"{len(names)} features have no peak area above {threshold}: {names[:10]}")
    mins = np.where(present, values, np.inf).min(axis=1)
    imputed = np.where(present, values, (mins * fraction)[:, None])
    log.info("%.4f of values imputed", (~present).sum() / present.size)
    return pd.DataFrame(imputed, index=peak_areas.index, columns=peak_areas.columns)


def rf_correct(
    log_areas: np.ndarray,
    covariates: np.ndarray,
    qc_idx: list[int],
    random_state: int | None = None,
    n_jobs: int = 1,
    **forest_options,
) -> np.ndarray:
    """Random-forest drift correction trained on pooled QC injections.

    log_areas: samples x features, log2 scale.
    covariates: samples x k (batch number, within-batch injection order).
    The forest predicts each feature's deviation from its pooled-QC mean from
    the covariates. Subtract the prediction from every sample. All features
    share the tree splits, so filtering one can change corrections for others.
    """
    if len(qc_idx) == 0:
        raise ValueError("No pooled QC injections found; cannot fit the correction model")
    reg = RandomForestRegressor(n_jobs=n_jobs, random_state=random_state, **forest_options)
    X = np.asarray(covariates[qc_idx])
    y = log_areas[qc_idx] - np.mean(log_areas[qc_idx], axis=0)
    reg.fit(X, y)
    pred = reg.predict(covariates)
    if pred.ndim == 1:  # single feature
        pred = pred[:, None]
    return log_areas - pred
