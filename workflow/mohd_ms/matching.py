"""Read Skyline exports, define assay conventions, match injections and merge batches."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

SampleNamer = Callable[[pd.DataFrame], list[str]]


log = logging.getLogger(__name__)

_NEVER = datetime(1, 1, 1, 1, 1)


def names_from_files(metadata: pd.DataFrame) -> list[str]:
    """Sample name = matched acquisition file name."""
    return list(metadata["file_name"].values)


def names_from_batch_and_tube(metadata: pd.DataFrame) -> list[str]:
    """Sample name = 'Batch{Batch #}_{Tube ID}'."""
    return [
        "Batch" + str(b) + "_" + str(t) for b, t in zip(metadata["Batch #"], metadata["Tube ID"])
    ]


@dataclass(frozen=True)
class AssayMethod:
    name: str
    peak_area_file: str  # Skyline peak area report in each batch folder
    acq_time_file: str  # Skyline acquisition time report in each batch folder
    name_column: int  # column holding the feature name (0-based)
    n_info_columns: int  # descriptive columns after the name column, before the areas
    acq_time_precision: str  # "second" or "minute": resolution used to pick the latest file
    match_exclude_keywords: tuple[str, ...]  # files containing any of these are never matched
    batch_join: str  # "inner": features in every batch; "outer": union. Config may override.
    batch_sort: str  # "label": B1, B10, B11, B2 ...; "number": by Batch #
    sample_names: SampleNamer
    final_output: str  # file name of the corrected matrix
    final_index_name: str | None = None

    def __post_init__(self):
        choices = {
            "acq_time_precision": ("second", "minute"),
            "batch_join": ("inner", "outer"),
            "batch_sort": ("label", "number"),
        }
        for key, allowed in choices.items():
            if getattr(self, key) not in allowed:
                raise ValueError(
                    f"{self.name}: {key} must be one of {allowed}, got {getattr(self, key)!r}"
                )


def read_metadata(path: str | Path) -> pd.DataFrame:
    """Sample metadata; needs at least Batch, Batch #, Tube ID, Shipment."""
    # As text: numeric IDs with a blank cell would otherwise be read as floats (123.0)
    md = pd.read_csv(path, dtype={"Tube ID": str})
    missing = {"Batch", "Batch #", "Tube ID", "Shipment"} - set(md.columns)
    if missing:
        raise ValueError(f"{path}: metadata is missing columns {sorted(missing)}")
    return md


def read_peak_areas(path: str | Path, name_column: int, n_info_columns: int):
    """Skyline peak area report -> (feature info, peak areas).

    The feature name column becomes the index; the first ``n_info_columns``
    remaining columns are descriptive, everything after them is "<file> Area".
    """
    df = pd.read_csv(path, index_col=name_column)
    info = df[df.columns.values[:n_info_columns]]
    areas = df[df.columns.values[n_info_columns:]]
    return info, areas


def parse_minute(value: str) -> datetime:
    """Parse M/D/YYYY h:mm[:ss] AM/PM, discarding seconds."""
    date, clock = value.split()[0], value.split()[1]
    month, day, year = (int(x) for x in date.split("/")[:3])
    hour, minute = int(clock.split(":")[0]), int(clock.split(":")[1])
    if "PM" in value and hour != 12:
        hour += 12
    elif "AM" in value and hour == 12:
        hour -= 12
    return datetime(year, month, day, hour, minute)


def _parse_time(value: str, precision: str) -> datetime:
    if precision == "minute":
        return parse_minute(value)
    return pd.to_datetime(value).to_pydatetime()


class AcqTimes(dict):
    """{"<file>.d": acquisition datetime}; files listed more than once are kept aside in ``duplicated``."""

    def __init__(self, times: dict, duplicated: set[str], source: str):
        super().__init__(times)
        self.duplicated = duplicated
        self.source = source


def read_acq_times(path: str | Path, precision: str = "second") -> AcqTimes:
    """Acquisition time report -> {"<file>.d": acquisition datetime}.

    A file listed twice only matters if that file is matched to a sample; the
    lookup then fails (see matching.acq_time).
    """
    df = pd.read_csv(path, index_col=0)
    dup = set(df.index[df.index.duplicated()])
    times = {
        name: _parse_time(v, precision)
        for name, v in df["Acquired Time"].items()
        if name not in dup
    }
    return AcqTimes(times, dup, str(path))


def write_config_copy(raw: dict, out: Path) -> None:
    """Save the configuration used for a run next to its outputs."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config_used.yml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(raw, fh, allow_unicode=True, sort_keys=False)


def batches_in(metadata: pd.DataFrame) -> list[str]:
    """Batch labels sorted as strings (B1, B10, B11, B12, B2, ...)."""
    return sorted(set(metadata["Batch"].values))


def add_qc_records(
    metadata: pd.DataFrame, batches: list[str], n_qc: Callable[[str], int]
) -> pd.DataFrame:
    """Append the expected pooled QC injections (QC_01 ... QC_0n) for every batch.

    Marks them in ``is_pooled_qc``: only these records train the drift correction.
    """
    metadata = metadata.assign(is_pooled_qc=False)
    rows = []
    for batch in batches:
        sub = metadata[metadata["Batch"] == batch]
        for qc in range(1, n_qc(batch) + 1):
            rows.append(
                {
                    "Batch": batch,
                    "Batch #": sub["Batch #"].values[0],
                    "Tube ID": "QC_0" + str(qc),
                    "Shipment": sub["Shipment"].values[0],
                    "is_pooled_qc": True,
                }
            )
    return pd.concat((metadata, pd.DataFrame(rows)), axis=0, ignore_index=True)


def batch_folders(data_dir: str | Path, batches: list[str]) -> dict[str, str]:
    """Each batch's export folder must be named exactly like the batch (B1, B10, ...)."""
    present = set(os.listdir(data_dir))
    missing = [b for b in batches if b not in present]
    if missing:
        raise FileNotFoundError(f"{data_dir}: no folder for batches {missing}")
    return {b: b for b in batches}


@dataclass
class MatchResult:
    metadata: pd.DataFrame  # one row per expected injection, with match columns
    peak_areas: pd.DataFrame  # features x "<file> Area" columns, all batches
    feature_info: pd.DataFrame  # descriptive columns, from the last batch only


def match_and_merge(
    metadata: pd.DataFrame, batches: list[str], data_dir: str | Path, method: AssayMethod
) -> MatchResult:
    """Read every batch export and pick, per metadata row, the most recent matching file.

    A file matches a row when it contains the row's Tube ID and none of
    ``method.match_exclude_keywords``. Features are combined across batches with
    an inner join (only features present in every batch) or an outer join.
    """
    metadata = metadata.reset_index(drop=True)
    folders = batch_folders(data_dir, batches)
    n = len(metadata)
    files = [""] * n
    times = [_NEVER] * n
    found = [False] * n
    merged = pd.DataFrame()
    info = pd.DataFrame()

    for batch in batches:
        folder = Path(data_dir) / folders[batch]
        info_b, areas = read_peak_areas(
            folder / method.peak_area_file, method.name_column, method.n_info_columns
        )
        if method.batch_join == "inner" and len(merged) > 0:
            keep = set(areas.index)
            # Preserve feature order. Reordering targets can change the fitted forest.
            common = [f for f in merged.index if f in keep]
            if not common:
                raise ValueError(f"{batch}: no features shared across batches for inner join")
            dropped = len(merged) + len(areas) - 2 * len(common)
            if dropped:
                log.info("%s: %d features not shared with earlier batches dropped", batch, dropped)
            areas, info_b, merged = areas.loc[common], info_b.loc[common], merged.loc[common]
        info = info_b

        acq = read_acq_times(folder / method.acq_time_file, method.acq_time_precision)
        names = [c.replace(" Area", "") for c in areas.columns.values]
        for idx, row in metadata[metadata["Batch"] == batch].iterrows():
            tube = str(row["Tube ID"])
            matches = [
                f
                for f in names
                if tube in f and not any(k in f for k in method.match_exclude_keywords)
            ]
            if not matches:
                continue
            # Stable sorting breaks timestamp ties in Skyline column order.
            matches.sort(key=lambda f: acq_time(acq, f, folder), reverse=True)
            t = acq_time(acq, matches[0], folder)
            if t > times[idx]:
                times[idx], files[idx], found[idx] = t, matches[0], True

        merged = pd.concat((merged, areas), axis=1, ignore_index=False)

    metadata = metadata.copy()
    metadata["file_name"] = files
    metadata["acq_time"] = times
    metadata["found_match"] = found
    metadata["sample_name"] = method.sample_names(metadata)
    return MatchResult(metadata=metadata, peak_areas=merged, feature_info=info)


def acq_time(acq, name: str, folder: Path) -> datetime:
    """Acquisition time of file ``name``; fails if the report lists it twice or not at all."""
    key = name + ".d"
    if key in getattr(acq, "duplicated", ()):
        raise ValueError(
            f"{folder}: '{key}' is listed more than once in the acquisition time report; "
            "remove the duplicate rows"
        )
    try:
        return acq[key]
    except KeyError:
        raise KeyError(f"{folder}: '{key}' is not in the acquisition time report") from None


def select_samples(match: MatchResult):
    """Keep matched, non-blank files and rename columns to sample names.

    Returns (peak areas: features x samples, ordered sample names).
    """
    md = match.metadata
    kept_files = [f for f in md["file_name"].values if "Blank" not in f and f != ""]
    shared = md[md["file_name"].isin([f for f in set(kept_files) if kept_files.count(f) > 1])]
    if len(shared):
        # Each selected acquisition must identify a single metadata record.
        raise ValueError(
            "one acquisition file matched to several metadata records (a Tube ID contained in "
            "another?):\n" + shared[["Batch", "Tube ID", "file_name"]].to_string(index=False)
        )
    areas = match.peak_areas[[f + " Area" for f in kept_files]]
    areas = areas.rename(mapper={c: c.replace(" Area", "") for c in areas.columns.values}, axis=1)
    to_name = {f: s for f, s in zip(md["file_name"], md["sample_name"])}
    areas = areas.rename(mapper=to_name, axis=1)
    return areas, [to_name[f] for f in kept_files]


def batch_info(match: MatchResult, sample_names: list[str], batch_sort: str) -> pd.DataFrame:
    """Per-sample batch, global injection order and within-batch injection order.

    Rows are ordered by batch, then injection order. Batches are ordered by
    label or number to preserve each assay's reporting order. Correction uses
    the numeric batch and the position among retained injections in that batch.
    """
    md = match.metadata.sort_values(by="acq_time", ascending=True)
    cols = ["sample_name", "Batch", "Batch #", "Shipment", "acq_time", "file_name", "is_pooled_qc"]
    bi = md[cols]
    bi = bi.rename(
        columns={"Batch": "batch_label", "Batch #": "batch_number", "Shipment": "shipment"}
    )
    bi = bi.set_index("sample_name")
    bi["injection_order"] = list(range(1, len(bi) + 1))
    bi["batch_order"] = list(range(1, len(bi) + 1))
    bi = bi.loc[sample_names, :]
    for b in list(set(bi["batch_number"])):
        sub = bi[bi["batch_number"] == b].sort_values(by="injection_order", ascending=True)
        for name, i in zip(sub.index.values, range(1, len(sub) + 1)):
            bi.at[name, "batch_order"] = i
    sort_key = "batch_label" if batch_sort == "label" else "batch_number"
    return bi.sort_values(by=[sort_key, "injection_order"], ascending=True)
