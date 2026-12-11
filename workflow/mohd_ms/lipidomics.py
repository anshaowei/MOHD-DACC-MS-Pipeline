"""Lipidomics workflow.

The default outer join retains lipids reported in only some batches. Missing
batches receive imputed areas for retained lipids. Check the raw matrix for
coverage before interpreting the corrected values.
"""

from __future__ import annotations

from pathlib import Path

from .config import Config, require
from .matching import AssayMethod, names_from_files
from .processing import run_assay

__all__ = ["METHOD", "run"]

METHOD = AssayMethod(
    name="lipidomics",
    peak_area_file="MOHD_Lipids_peak_areas.csv",
    acq_time_file="aq_time_report.csv",
    name_column=1,  # column 0 is the lipid class ("Molecule List Name")
    n_info_columns=1,
    acq_time_precision="second",
    match_exclude_keywords=("terative", "stop", "STOP", "eV"),
    batch_join="outer",
    batch_sort="label",  # B1, B10, B11, B12, B2
    sample_names=names_from_files,
    final_output="merged_peak_areas_lipids_imputed_normalized.csv",
    final_index_name="Molecule Name",
)


def output_dir(cfg: Config) -> Path:
    return cfg.output_dir / "lipidomics"


def run(cfg: Config) -> Path:
    """Process all lipid batches; returns the path of the corrected matrix."""
    return run_assay(cfg, require(cfg.lipidomics, "lipidomics"), METHOD, output_dir(cfg))
