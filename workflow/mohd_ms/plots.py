"""QC figures: PCA plots, per-feature drift plots, feature correlation clustermap."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from .qc import pca, sample_site, sample_type

TYPE_COLORS = {"sample": "grey", "QC": "green", "External": "blue", "NIST": "orange"}
SITE_COLORS = ["yellow", "orange", "red", "violet", "blue", "green"]


def _axes_labels(ax, model):
    var = np.round(100 * model.explained_variance_ratio_, 2)
    ax.set_xlabel(f"PC1 ({var[0]}%)")
    ax.set_ylabel(f"PC2 ({var[1]}%)")


def plot_pca(
    scores, model, path: Path, title: str, *, batches=None, colors=None, legend=None, dpi=300
):
    """Scatter of PC1 vs PC2, coloured by batch number (colour bar) or by given colours (legend)."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    if batches is not None:
        sc = ax.scatter(scores[:, 0], scores[:, 1], c=batches, s=3, alpha=0.5)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Batch")
        cbar.locator = ticker.MaxNLocator(integer=True)
        cbar.update_ticks()
    else:
        ax.scatter(scores[:, 0], scores[:, 1], c=colors, s=3, alpha=0.5)
        if legend:
            for label, color in legend.items():
                ax.scatter([], [], c=color, s=12, label=label)
            ax.legend(fontsize=6, frameon=False, loc="best")
    _axes_labels(ax, model)
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def pca_panel(
    log_mat: np.ndarray,
    samples: list[str],
    batch_numbers,
    sites: list[str],
    fig_dir: Path,
    prefix: str,
    title: str,
    dpi: int,
    by_site: bool = True,
):
    """PCA coloured by batch, by sample type and (optionally) by study site. Returns (scores, model)."""
    scores, model = pca(log_mat)
    plot_pca(
        scores, model, fig_dir / f"{prefix}_by_batch.png", title, batches=batch_numbers, dpi=dpi
    )
    types = [sample_type(s) for s in samples]
    plot_pca(
        scores,
        model,
        fig_dir / f"{prefix}_by_type.png",
        f"{title} by type",
        colors=[TYPE_COLORS[t] for t in types],
        legend=TYPE_COLORS,
        dpi=dpi,
    )
    if by_site:
        site_color = dict(zip(sites, SITE_COLORS))
        site_color.update({"reference": "grey", "other": "lightgrey"})
        site_of = [sample_site(s, sites) for s in samples]
        plot_pca(
            scores,
            model,
            fig_dir / f"{prefix}_by_site.png",
            f"{title} by site",
            colors=[site_color[s] for s in site_of],
            legend=site_color,
            dpi=dpi,
        )
    return scores, model


def feature_drift_plots(
    log_mat, run_order, batch_numbers, features, qc_idx, sample_idx, out_dir: Path, dpi=150
):
    """One small figure per feature: QC injections vs research samples along run order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    run_order, batch_numbers = np.asarray(run_order), np.asarray(batch_numbers)
    for j, name in enumerate(features):
        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 1))
        axes[0].set_title("QC samples")
        axes[1].set_title("research samples")
        axes[0].scatter(run_order[qc_idx], log_mat[qc_idx, j], c=batch_numbers[qc_idx], s=1)
        axes[1].scatter(
            run_order[sample_idx], log_mat[sample_idx, j], c=batch_numbers[sample_idx], s=1
        )
        for ax in axes:
            ax.set_yticks([])
        fig.tight_layout()
        safe = "".join(ch if ch.isalnum() or ch in "-_.()" else "_" for ch in str(name))
        fig.savefig(out_dir / f"{safe}.png", dpi=dpi)
        plt.close(fig)


def correlation_clustermap(mat: np.ndarray, names: list[str], path: Path, dpi: int = 300) -> None:
    import seaborn as sb

    path.parent.mkdir(parents=True, exist_ok=True)
    grid = sb.clustermap(mat, xticklabels=names, yticklabels=False)
    grid.ax_heatmap.set_xticklabels(grid.ax_heatmap.get_xmajorticklabels(), fontsize=2)
    grid.savefig(path, dpi=dpi)
    plt.close(grid.figure)
