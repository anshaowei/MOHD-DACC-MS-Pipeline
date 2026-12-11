"""Load and validate config/config.yml.

Relative paths are resolved from ``workdir``; a relative ``workdir`` is resolved
from the directory where the command runs. For changes to Skyline report
layouts, see the assay definitions in lipidomics.py and metabolomics.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TopContributors:
    """Number of strongest PC1 / PC2 loadings to leave out of a diagnostic PCA (0 = no such plot)."""

    pc1: int = 0
    pc2: int = 0

    @property
    def enabled(self) -> bool:
        return self.pc1 > 0 or self.pc2 > 0


@dataclass
class QCSettings:
    figure_dpi: int = 300
    sites: list[str] = field(default_factory=lambda: ["CCH", "CKD", "EXP", "LEO", "MOM", "UIC"])
    feature_plots: bool = False


@dataclass
class Imputation:
    threshold: float = 0.001
    fraction: float = 0.5

    def __post_init__(self):
        for key in ("threshold", "fraction"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"imputation.{key} must be a finite number")
        if self.threshold < 0 or not 0 < self.fraction <= 1:
            raise ValueError("Require imputation.threshold >= 0 and 0 < imputation.fraction <= 1")


@dataclass
class RandomForest:
    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 1
    min_samples_split: int = 2
    max_features: float | int | str | None = 1.0

    def __post_init__(self):
        for key in ("n_estimators", "max_depth", "min_samples_leaf", "min_samples_split"):
            value = getattr(self, key)
            if key == "max_depth" and value is None:
                continue
            minimum = 2 if key == "min_samples_split" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"random_forest.{key} must be an integer >= {minimum}")
        v = self.max_features
        if not (v in (None, "sqrt", "log2") or (type(v) is int and v >= 1)
                or (type(v) is float and 0 < v <= 1)):
            raise ValueError("random_forest.max_features must be a count, fraction, sqrt, log2 or null")


@dataclass
class AssaySettings:
    """Inputs of one assay run (lipidomics, or one polar ionization mode)."""

    data_dir: str
    metadata: str
    qc_per_batch: dict[str, int] = field(default_factory=lambda: {"default": 7})
    drop_top_contributors: TopContributors = field(default_factory=TopContributors)
    exclude_features: str | None = None
    batch_join: str | None = None  # None: the assay default in AssayMethod
    min_qc_detection: float = 0.0  # features detected in fewer pooled QCs are dropped

    def n_qc(self, batch: str) -> int:
        """Expected pooled QC injections in ``batch``."""
        return int(self.qc_per_batch.get(batch, self.qc_per_batch.get("default", 7)))


@dataclass
class CombineSettings:
    """Combination of the corrected polar positive and negative matrices."""

    metadata: str
    internal_standard_pattern: str = "U13"
    drop_top_contributors: TopContributors = field(default_factory=TopContributors)
    correlation_threshold: float = 0.95


@dataclass
class MetabolomicsSettings:
    pos: AssaySettings
    neg: AssaySettings
    combine: CombineSettings

    def mode(self, mode: str) -> AssaySettings:
        if mode not in ("pos", "neg"):
            raise KeyError(f"Unknown ionization mode '{mode}'; use 'pos' or 'neg'")
        return getattr(self, mode)


@dataclass
class Config:
    workdir: Path
    run_name: str
    output_dir: Path
    random_state: int | None
    n_jobs: int
    qc: QCSettings
    lipidomics: AssaySettings | None
    metabolomics: MetabolomicsSettings | None
    imputation: Imputation = field(default_factory=Imputation)
    random_forest: RandomForest = field(default_factory=RandomForest)
    source: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def _check_keys(where: str, d: dict, allowed: set[str]) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")


def _top(d: dict | None) -> TopContributors:
    d = d or {}
    _check_keys("drop_top_contributors", d, {"pc1", "pc2"})
    return TopContributors(pc1=int(d.get("pc1", 0)), pc2=int(d.get("pc2", 0)))


def _resolve(workdir: Path, path: str | None) -> str | None:
    """``path`` as given if absolute, otherwise relative to ``workdir``."""
    if not path:
        return path
    p = Path(str(path)).expanduser()
    return str(p if p.is_absolute() else workdir / p)


def _assay(where: str, d: dict, workdir: Path, inherited: dict | None = None) -> AssaySettings:
    d = {**(inherited or {}), **(d or {})}
    _check_keys(where, d, set(AssaySettings.__dataclass_fields__))
    for key in ("data_dir", "metadata"):
        if not d.get(key):
            raise ValueError(f"{where}.{key} is required")
    for key in ("data_dir", "metadata", "exclude_features"):
        d[key] = _resolve(workdir, d.get(key))
    d["drop_top_contributors"] = _top(d.get("drop_top_contributors"))
    if "batch_join" in d and d["batch_join"] not in ("inner", "outer"):
        raise ValueError(f"{where}.batch_join must be inner or outer")
    return AssaySettings(**d)


def _metabolomics(d: dict, workdir: Path) -> MetabolomicsSettings:
    d = dict(d)
    _check_keys("metabolomics", d, {"data_dir", "metadata", "batch_join", "pos", "neg", "combine"})
    shared = {k: d[k] for k in ("data_dir", "metadata", "batch_join") if k in d}
    comb = dict(d.get("combine") or {})
    _check_keys("metabolomics.combine", comb, set(CombineSettings.__dataclass_fields__))
    comb.setdefault("metadata", shared.get("metadata"))
    comb["metadata"] = _resolve(workdir, comb["metadata"])
    comb["drop_top_contributors"] = _top(comb.get("drop_top_contributors"))
    return MetabolomicsSettings(
        pos=_assay("metabolomics.pos", d.get("pos"), workdir, shared),
        neg=_assay("metabolomics.neg", d.get("neg"), workdir, shared),
        combine=CombineSettings(**comb),
    )


def from_dict(raw: dict, source: Path | None = None) -> Config:
    _check_keys(
        "config",
        raw,
        {
            "workdir",
            "run_name",
            "output_dir",
            "random_state",
            "n_jobs",
            "imputation",
            "random_forest",
            "qc",
            "lipidomics",
            "metabolomics",
        },
    )
    workdir = Path(str(raw.get("workdir") or ".")).expanduser().resolve()
    run_name = str(raw["run_name"])
    output_dir = Path(
        _resolve(
            workdir, str(raw.get("output_dir", "results/{run_name}")).format(run_name=run_name)
        )
    )
    return Config(
        workdir=workdir,
        run_name=run_name,
        output_dir=output_dir,
        random_state=raw.get("random_state"),
        n_jobs=int(raw.get("n_jobs", 1)),
        imputation=Imputation(**raw.get("imputation", {})),
        random_forest=RandomForest(**raw.get("random_forest", {})),
        qc=QCSettings(**(raw.get("qc") or {})),
        lipidomics=_assay("lipidomics", raw["lipidomics"], workdir)
        if raw.get("lipidomics")
        else None,
        metabolomics=_metabolomics(raw["metabolomics"], workdir)
        if raw.get("metabolomics")
        else None,
        source=source,
        raw=raw,
    )


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return from_dict(raw, source=path)


def require(section: Any, name: str):
    """Return a config section or fail with a clear message when it is absent."""
    if section is None:
        raise ValueError(f"The configuration has no '{name}' section")
    return section
