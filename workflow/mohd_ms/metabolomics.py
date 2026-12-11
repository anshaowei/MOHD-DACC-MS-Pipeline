"""Correct each ionization mode separately, then combine the polar matrices.

By default, retain features shared across batches. The combined matrix
uses positive-mode sample columns and labels each feature by mode.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots, qc
from .config import Config, require
from .matching import (
    AssayMethod,
    names_from_batch_and_tube,
    read_metadata,
    write_config_copy,
)
from .processing import run_assay, write_matrix

__all__ = ["METHODS", "MODES", "combine_modes", "run", "run_mode"]

log = logging.getLogger(__name__)

FINAL_OUTPUT = "formatted_peak_areas_pos_neg_merged_imputed_normalized.csv"
ASSAY_LABELS = {
    "pos": "polar_pos",
    "neg": "polar_neg",
}  # values of the 'assay' column in the shared matrix


MODES = ("pos", "neg")


def _method(mode: str, prefix: str) -> AssayMethod:
    return AssayMethod(
        name=f"metabolomics_{mode}",
        peak_area_file=f"{prefix}_peak_areas.csv",
        acq_time_file=f"{prefix}_aq_time_report.csv",
        name_column=0,
        n_info_columns=3,  # Precursor Mz, Retention Time, Molecule List Name
        # Preserve the polar workflow's minute precision when selecting repeat runs.
        acq_time_precision="minute",
        match_exclude_keywords=("terative",),
        batch_join="inner",
        batch_sort="number",
        sample_names=names_from_batch_and_tube,
        final_output=f"merged_peak_areas_polar_{mode}_imputed_normalized.csv",
        final_index_name=None,
    )


METHODS = {"pos": _method("pos", "pP"), "neg": _method("neg", "nP")}


def output_dir(cfg: Config, step: str) -> Path:
    """Output folder of 'pos', 'neg' or 'combined'."""
    return cfg.output_dir / "metabolomics" / step


def corrected_matrix_path(cfg: Config, mode: str) -> Path:
    return output_dir(cfg, mode) / METHODS[mode].final_output


def run_mode(cfg: Config, mode: str) -> Path:
    """Process all batches of one ionization mode; returns the path of the corrected matrix."""
    settings = require(cfg.metabolomics, "metabolomics").mode(mode)
    return run_assay(cfg, settings, METHODS[mode], output_dir(cfg, mode))


def stack_modes(pos: pd.DataFrame, neg: pd.DataFrame) -> pd.DataFrame:
    """Positive rows, then negative rows, with the positive mode's sample columns."""
    pos = pos.copy()
    neg = neg.copy()
    pos["assay"] = ASSAY_LABELS["pos"]
    neg["assay"] = ASSAY_LABELS["neg"]
    only_pos = [col for col in pos.columns if col not in neg.columns]
    if only_pos:
        raise ValueError(
            f"Samples present in the positive mode but not in the negative mode: {only_pos[:10]}"
        )
    merged = pd.concat((pos, neg[pos.columns.values]), axis=0, ignore_index=True)
    return merged.set_index(merged.columns[0])


def review(merged: pd.DataFrame, cfg: Config, out: Path) -> pd.Series:
    """PCA and correlation diagnostics. Returns the internal standard mask over the rows."""
    settings = cfg.metabolomics.combine
    fig_dir = out / "figures"
    dpi = cfg.qc.figure_dpi
    sites = cfg.qc.sites

    # research samples = metadata records; the metadata only selects which samples are plotted
    md = read_metadata(settings.metadata)
    names = names_from_batch_and_tube(md)
    batch_of = dict(zip(names, md["Batch #"]))
    research = [n for n in names if n in merged.columns]
    if len(research) < len(names):
        log.warning(
            "combined: %d metadata samples not in the data, left out of the PCA",
            len(names) - len(research),
        )
    research_batches = [batch_of[n] for n in research]
    numeric = merged.drop(columns="assay")
    is_mask = numeric.index.astype(str).str.contains(
        settings.internal_standard_pattern, regex=False
    )

    scores, model = qc.pca(np.log2(numeric[research].to_numpy().T))
    plots.plot_pca(
        scores,
        model,
        fig_dir / "pca_research_samples.png",
        "After correction (polar pos & neg)",
        batches=research_batches,
        dpi=dpi,
    )
    qc.pca_scores_table(scores, research, research_batches, sites).to_csv(out / "pca_scores.csv")
    loadings = qc.feature_loadings(model, numeric.index)
    loadings.to_csv(out / "pca_feature_loadings.csv")
    top = settings.drop_top_contributors
    if top.enabled:
        drop = qc.top_contributors(loadings, top.pc1, top.pc2)
        log.info("combined: PCA without top contributors %s", drop)
        sub = numeric[~numeric.index.isin(drop)]
        s2, m2 = qc.pca(np.log2(sub[research].to_numpy().T))
        plots.plot_pca(
            s2,
            m2,
            fig_dir / "pca_research_samples_without_top.png",
            "After correction, top contributors removed",
            batches=research_batches,
            dpi=dpi,
        )

    # This diagnostic selects columns by name. Forest training uses the metadata flag.
    qc_cols = [col for col in numeric.columns if "QC" in col]
    if qc_cols:
        s3, m3 = qc.pca(np.log2(numeric[qc_cols].to_numpy().T))
        qc_batches = [int(col.split("_")[0].replace("Batch", "")) for col in qc_cols]
        plots.plot_pca(
            s3,
            m3,
            fig_dir / "pca_pooled_qc.png",
            "Pooled QC injections",
            batches=qc_batches,
            dpi=dpi,
        )

    if is_mask.sum() >= 2:
        s4, m4 = qc.pca(np.log2(numeric.loc[is_mask, research].to_numpy().T))
        plots.plot_pca(
            s4,
            m4,
            fig_dir / "pca_internal_standards.png",
            "Internal standards",
            batches=research_batches,
            dpi=dpi,
        )
        qc.pca_scores_table(s4, research, research_batches, sites).to_csv(
            out / "pca_scores_internal_standards.csv"
        )

    mat, feature_names = qc.feature_correlation(numeric.loc[~is_mask, research])
    qc.high_correlation_pairs(
        mat, feature_names, settings.correlation_threshold, merged["assay"]
    ).to_csv(out / "high_correlation_pairs.csv", index=False)
    plots.correlation_clustermap(mat, feature_names, fig_dir / "feature_correlation_clustermap.png")
    return is_mask


def format_shared(merged: pd.DataFrame, is_mask) -> pd.DataFrame:
    """Remove standards and format sample names for the shared matrix.

    Keep the assay column because a compound can occur in both modes.
    """
    formatted = merged.drop(index=merged.index[is_mask])
    formatted.index.name = "Compound"
    formatted = formatted.sort_index()
    formatted.columns = formatted.columns.str.replace("Batch", "B")
    return formatted


def combine_modes(cfg: Config) -> Path:
    """Write the shared polar matrix from the corrected positive and negative matrices."""
    require(cfg.metabolomics, "metabolomics")
    out = output_dir(cfg, "combined")
    write_config_copy(cfg.raw, out)
    pos = pd.read_csv(corrected_matrix_path(cfg, "pos"))
    neg = pd.read_csv(corrected_matrix_path(cfg, "neg"))
    merged = stack_modes(pos, neg)
    is_mask = review(merged, cfg, out)
    formatted = format_shared(merged, is_mask)
    log.info("combined: %d features x %d samples", formatted.shape[0], formatted.shape[1] - 1)
    return write_matrix(formatted, out / FINAL_OUTPUT)


def run(cfg: Config, steps=("pos", "neg", "combine")) -> dict[str, Path]:
    """Run the requested steps in order; 'combine' needs both modes' corrected matrices."""
    paths = {}
    for step in steps:
        paths[step] = combine_modes(cfg) if step == "combine" else run_mode(cfg, step)
    return paths
