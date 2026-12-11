"""Processing steps shared by all assays, chained by ``run_assay``:

1. ``match_samples``: add expected pooled QCs to the metadata, match files, merge batches.
2. ``drop_excluded_features``: apply the exclusion list, if set.
3. ``sample_matrix``: matched, non-blank injections with batch and injection order.
4. ``check_pooled_qcs`` and ``drop_rarely_detected``: QC counts per batch, QC detection filter.
5. ``correct_and_review``: imputation, log2 random-forest drift correction, PCA and CV review.
6. ``write_matrix``: the corrected matrix.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots, qc
from .config import AssaySettings, Config, TopContributors
from .correction import THRESHOLD, half_min_impute, rf_correct
from .matching import (
    AssayMethod,
    MatchResult,
    add_qc_records,
    batch_info,
    batches_in,
    match_and_merge,
    read_metadata,
    select_samples,
    write_config_copy,
)

log = logging.getLogger(__name__)


def match_samples(settings: AssaySettings, method: AssayMethod) -> MatchResult:
    """Read metadata, add the expected pooled QC injections, match files and merge all batches."""
    metadata = read_metadata(settings.metadata)
    batches = batches_in(metadata)
    metadata = add_qc_records(metadata, batches, settings.n_qc)
    log.info("%s: %d batches, %d expected injections", method.name, len(batches), len(metadata))
    if settings.batch_join is not None:
        method = replace(method, batch_join=settings.batch_join)
    return match_and_merge(metadata, batches, settings.data_dir, method)


def drop_excluded_features(peak_areas: pd.DataFrame, exclusion_list: str | None) -> pd.DataFrame:
    """Remove the features named in the 'Compound name' column of the exclusion list."""
    if not exclusion_list:
        return peak_areas
    excluded = pd.read_csv(exclusion_list)["Compound name"].values
    return peak_areas[~peak_areas.index.isin(excluded)]


def sample_matrix(
    match: MatchResult, method: AssayMethod, out: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matched samples as features x samples plus batch / injection order; writes the matching records."""
    out.mkdir(parents=True, exist_ok=True)
    match.metadata.to_csv(out / "metadata_matched.csv", index=False)
    missing = match.metadata[~match.metadata["found_match"]]
    missing.to_csv(out / "missing_samples.csv", index=False)
    if len(missing):
        log.warning(
            "%s: %d metadata records have no matching file (see missing_samples.csv)",
            method.name,
            len(missing),
        )
    raw, samples = select_samples(match)
    match.feature_info.to_csv(out / "feature_info.csv")
    raw.to_csv(out / "peak_areas_raw.csv")
    bi = batch_info(match, samples, method.batch_sort)
    bi.to_csv(out / "batch_info.csv")
    log.info("%s: %d features x %d samples", method.name, raw.shape[0], raw.shape[1])
    return raw, bi


def check_pooled_qcs(bi: pd.DataFrame, n_qc, label: str) -> None:
    """Fail if a batch has no matched pooled QC; warn if it has fewer than expected."""
    counts = bi.groupby("batch_label")["is_pooled_qc"].sum()
    empty = [b for b, n in counts.items() if n == 0]
    if empty:
        raise ValueError(f"{label}: no pooled QC injection matched in batches {empty}")
    for batch, n in counts.items():
        if n < n_qc(batch):
            log.warning("%s: %s has %d of %d expected pooled QCs", label, batch, n, n_qc(batch))


def drop_rarely_detected(
    raw: pd.DataFrame,
    bi: pd.DataFrame,
    min_rate: float,
    out: Path,
    label: str,
    threshold: float = THRESHOLD,
) -> pd.DataFrame:
    """Remove features detected (area > threshold) in fewer than ``min_rate`` of the pooled QCs."""
    qcs = bi.index[bi["is_pooled_qc"]]
    rate = (raw[qcs] > threshold).mean(axis=1)
    dropped = rate[rate < min_rate]
    dropped.rename("qc_detection_rate").to_csv(out / "features_dropped_low_detection.csv")
    if len(dropped):
        log.info(
            "%s: %d features detected in < %.0f%% of pooled QCs dropped (see %s)",
            label,
            len(dropped),
            100 * min_rate,
            "features_dropped_low_detection.csv",
        )
    return raw[rate >= min_rate]


def correct_and_review(
    raw: pd.DataFrame,
    bi: pd.DataFrame,
    cfg: Config,
    top: TopContributors,
    out: Path,
    label: str,
    index_name: str | None = None,
) -> pd.DataFrame:
    """Fit drift on pooled QCs in log2 space and correct every injection.

    Impute across batches before taking logs. The pre-correction CV therefore
    includes imputed areas. Use peak_areas_raw.csv to check original detections.

    Returns the corrected matrix (features x samples, samples in batch / injection order).
    """
    fig_dir = out / "figures"
    dpi = cfg.qc.figure_dpi

    imputed = half_min_impute(raw, **asdict(cfg.imputation))
    # The forest uses positional arrays. Align samples with the covariates before transposing.
    order = list(bi.index.values)
    imputed = imputed[order]
    log_mat = np.log2(imputed.to_numpy()).T  # samples x features

    qc_idx = [i for i, is_qc in enumerate(bi["is_pooled_qc"]) if is_qc]
    sample_idx = [i for i in range(len(order)) if i not in qc_idx]
    covariates = bi[["batch_number", "batch_order"]].to_numpy()
    batch_numbers = bi["batch_number"].values

    plots.pca_panel(
        log_mat,
        order,
        batch_numbers,
        cfg.qc.sites,
        fig_dir,
        "pca_before",
        "Before correction",
        dpi,
        by_site=False,
    )
    if cfg.qc.feature_plots:
        plots.feature_drift_plots(
            log_mat,
            range(len(order)),
            batch_numbers,
            imputed.index,
            qc_idx,
            sample_idx,
            fig_dir / "feature_drift_before",
        )

    corrected_log = rf_correct(
        log_mat, covariates, qc_idx, cfg.random_state, cfg.n_jobs, **asdict(cfg.random_forest)
    )

    scores, model = plots.pca_panel(
        corrected_log,
        order,
        batch_numbers,
        cfg.qc.sites,
        fig_dir,
        "pca_after",
        "After correction",
        dpi,
    )
    qc.pca_scores_table(scores, order, batch_numbers, cfg.qc.sites).to_csv(out / "pca_scores.csv")
    loadings = qc.feature_loadings(model, imputed.index)
    loadings.to_csv(out / "pca_feature_loadings.csv")
    if cfg.qc.feature_plots:
        plots.feature_drift_plots(
            corrected_log,
            range(len(order)),
            batch_numbers,
            imputed.index,
            qc_idx,
            sample_idx,
            fig_dir / "feature_drift_after",
        )

    corrected = pd.DataFrame(
        np.power(2, corrected_log).T, index=imputed.index.values, columns=order
    )
    corrected.index.name = index_name

    if top.enabled:
        drop = qc.top_contributors(loadings, top.pc1, top.pc2)
        log.info("%s: PCA without top contributors %s", label, drop)
        keep = ~corrected.index.isin(drop)
        plots.pca_panel(
            np.log2(corrected[keep].to_numpy()).T,
            order,
            batch_numbers,
            cfg.qc.sites,
            fig_dir,
            "pca_after_without_top",
            "After correction, top contributors removed",
            dpi,
        )

    cv_before = qc.external_pool_cv(imputed)
    cv_after = qc.external_pool_cv(corrected)
    cv_before.to_csv(out / "external_pool_cv_before.csv")
    cv_after.to_csv(out / "external_pool_cv_after.csv")
    summary = qc.cv_summary(cv_before, cv_after)
    summary.to_csv(out / "external_pool_cv_summary.csv")
    log.info("%s: external pool CV\n%s", label, summary.round(2).to_string())
    return corrected


def write_matrix(matrix: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(path)
    log.info("wrote %s", path)
    return path


def run_assay(cfg: Config, settings: AssaySettings, method: AssayMethod, out: Path) -> Path:
    """All steps for one assay; returns the path of the corrected matrix."""
    write_config_copy(cfg.raw, out)
    match = match_samples(settings, method)
    match.peak_areas = drop_excluded_features(match.peak_areas, settings.exclude_features)
    raw, batches = sample_matrix(match, method, out)
    check_pooled_qcs(batches, settings.n_qc, method.name)
    raw = drop_rarely_detected(
        raw, batches, settings.min_qc_detection, out, method.name, cfg.imputation.threshold
    )
    corrected = correct_and_review(
        raw, batches, cfg, settings.drop_top_contributors, out, method.name, method.final_index_name
    )
    return write_matrix(corrected, out / method.final_output)
