"""Quality-control statistics: sample classes, PCA, loadings, external pool CVs, feature correlation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def sample_type(name: str) -> str:
    """QC / External / NIST by substring of the sample name, otherwise 'sample'."""
    for t in ("NIST", "External", "QC"):
        if t in name:
            return t
    return "sample"


def sample_site(name: str, sites: list[str]) -> str:
    if sample_type(name) != "sample":
        return "reference"
    for s in sites:
        if s in name:
            return s
    return "other"


def pca(mat: np.ndarray):
    """Two-component PCA of a samples x features matrix -> (scores, fitted PCA)."""
    model = PCA(n_components=2)
    scores = model.fit(mat).transform(mat)
    return scores, model


def pca_scores_table(scores, samples, batch_numbers, sites) -> pd.DataFrame:
    df = pd.DataFrame(scores, index=pd.Index(samples, name="sample"), columns=["PC1", "PC2"])
    df["batch"] = list(batch_numbers)
    df["type"] = [sample_type(s) for s in samples]
    df["site"] = [sample_site(s, sites) for s in samples]
    return df.sort_values(by="PC1", ascending=False)


def feature_loadings(model, features) -> pd.DataFrame:
    df = pd.DataFrame(
        model.components_.T, index=pd.Index(features, name="feature"), columns=["PC1", "PC2"]
    )
    df["abs_PC1"] = df["PC1"].abs()
    df["abs_PC2"] = df["PC2"].abs()
    return df.sort_values(by="abs_PC1", ascending=False)


def top_contributors(loadings: pd.DataFrame, n_pc1: int, n_pc2: int) -> list[str]:
    return list(loadings["abs_PC1"].sort_values(ascending=False).head(n_pc1).index.values) + list(
        loadings["abs_PC2"].sort_values(ascending=False).head(n_pc2).index.values
    )


def external_pool_cv(peak_areas: pd.DataFrame) -> pd.DataFrame:
    """External pool columns plus a CV (%) column, computed per feature on the linear scale."""
    ext = peak_areas[[c for c in peak_areas.columns if "External" in c]].copy()
    ext["CV"] = ext.apply(lambda r: r.std() / r.mean() * 100, axis=1)
    return ext


def cv_summary(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "mean_CV": [before["CV"].mean(), after["CV"].mean()],
            "median_CV": [before["CV"].median(), after["CV"].median()],
            "n_external_pools": [before.shape[1] - 1, after.shape[1] - 1],
        },
        index=pd.Index(["before_correction", "after_correction"], name="stage"),
    )


def feature_correlation(areas: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Feature-feature Pearson correlation of log2 areas across samples (areas: features x samples)."""
    log_areas = np.log2(areas.T)
    return np.corrcoef(log_areas.values.T), list(log_areas.columns.values)


def high_correlation_pairs(
    mat: np.ndarray, names: list[str], threshold: float, group: pd.Series
) -> pd.DataFrame:
    """Feature pairs correlated above ``threshold``, with the group (e.g. ionization mode) of each."""

    def first(key):
        v = group.loc[key]
        return v.iloc[0] if isinstance(v, pd.Series) else v

    pairs = [
        {
            "feature_1": names[x],
            "feature_2": names[y],
            "correlation": mat[x, y],
            "assay_1": first(names[x]),
            "assay_2": first(names[y]),
        }
        for x in range(mat.shape[0])
        for y in range(x)
        if mat[x, y] > threshold
    ]
    return pd.DataFrame(
        pairs, columns=["feature_1", "feature_2", "correlation", "assay_1", "assay_2"]
    )
