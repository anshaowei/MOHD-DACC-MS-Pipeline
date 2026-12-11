# Metabolomics and Lipidomics Mass Spectrometry Pipeline

## Overview

Here we present a Python pipeline for LC–MS metabolomics and lipidomics data processing. Starting from Skyline exports of each analytical batch, it matches acquisitions to sample metadata, merges batches, imputes missing peak areas, corrects batch and injection-order drift using pooled quality control (QC) injections, and reports quality diagnostics. It produces two shared matrices: one for lipids, and one for polar metabolites that combines the positive and negative ionization modes.

## Example Usage

### Prerequisites

This pipeline expects one folder per analytical batch, named after the batch label (`B1`, `B2`, ...), containing the Skyline exports listed below. Peak integration in Skyline, and retention time indexing for lipids, happen upstream of this pipeline and follow the laboratory procedure. Keep acquisition filenames unchanged, because files are matched to metadata by name.

| Assay | Skyline report | Exported file |
|---|---|---|
| Polar, positive mode | MOHD_peak_area_report | `pP_peak_areas.csv` |
| | aq_time_report | `pP_aq_time_report.csv` |
| Polar, negative mode | MOHD_peak_area_report | `nP_peak_areas.csv` |
| | aq_time_report | `nP_aq_time_report.csv` |
| Lipidomics | MOHD_Lipids_peak_areas | `MOHD_Lipids_peak_areas.csv` |
| | aq_time_report | `aq_time_report.csv` |

Keep the Skyline column order. The reader identifies features and annotations by position.

- Lipid reports start with the molecule list and molecule name.
- Polar reports start with the molecule name, precursor m/z, retention time and molecule list.
- The remaining columns contain peak areas. For example, `B1_CCH001 Area` corresponds to `B1_CCH001.d` in the first column of the acquisition time report. Include one row per acquisition and an `Acquired Time` column.

Example layout for two batches (each batch folder contains the reports above):

```
jobs/B1-2/
├── metadata/
│   ├── lipids.csv
│   └── polar.csv
├── lipidomics/integration/
│   ├── B1/
│   └── B2/
└── metabolomics/integration/
    ├── B1/
    └── B2/
```

### Dependencies

This pipeline requires the following dependencies:

- [`conda` (preferably `mamba`)](https://github.com/conda-forge/miniforge)

To start, first setup the runtime environment and install the package from the root of this repository:

```bash
mamba env create --name=mohd-ms --file=environments/mohd-ms.yaml
mamba activate mohd-ms
pip install -e .
```

### Input Metadata

Supply a CSV for each assay with at least these four columns. Use one row per sample in a batch. For example:

```csv
Batch,Batch #,Tube ID,Shipment
B1,1,CCH001,1
B1,1,CCH002,1
B2,2,LEO001,2
```

`Batch` must match the folder name. `Batch #` is the numeric batch identifier used for correction. Keep `Tube ID` exactly as it appears in acquisition filenames, including leading zeros. Check for IDs contained in other IDs. Include external pools in the metadata if they should appear in the results. `Shipment` is carried through for tracking.

The metadata determines which batches are processed. Omit pooled QC injections. The pipeline adds pooled QCs from `qc_per_batch` using `QC_0` followed by the injection number (`QC_01`, …, `QC_09`, `QC_010`).

### Example Configfile

For a complete example, see [config/config.yml](config/config.yml). From this file you'll want to pay attention to the following sections:

```yaml
workdir: "."
run_name: B1-12
output_dir: results/{run_name}
random_state: 42
n_jobs: 10
```

- `workdir`: The working directory for the pipeline. All relative paths in the config are resolved from here. A relative `workdir` is resolved from the directory where you run the command.
- `run_name`: Name of the analysis, typically the batch range it covers.
- `output_dir`: Where outputs are written. `{run_name}` is replaced by the run name. Use a distinct output directory for each release.
- `random_state`: Random seed for the random forest. Fix it for reproducible results.
- `n_jobs`: Number of CPU cores used by the random forest.

```yaml
lipidomics:
  batch_join: outer
  data_dir: jobs/B1-12/lipidomics/integration
  metadata: jobs/B1-12/metadata/MOHD_L_B1-12_metadata.csv
  exclude_features: config/Lipids_to_exclude.csv
  qc_per_batch: {default: 7, B8: 8}
  drop_top_contributors: {pc1: 0, pc2: 0}
```

- `lipidomics.batch_join`: `outer` keeps every lipid and leaves it missing in batches where it is absent; `inner` keeps only lipids reported in every batch.
- `lipidomics.data_dir`: Folder containing one subfolder per batch with the lipid exports (see [Prerequisites](#prerequisites)).
- `lipidomics.metadata`: Path to the sample metadata CSV (see [Input Metadata](#input-metadata)).
- `lipidomics.exclude_features`: (Optional) CSV listing lipids to remove under a `Compound name` column. Review the supplied [Lipids_to_exclude.csv](config/Lipids_to_exclude.csv) for each run.
- `lipidomics.qc_per_batch`: Number of pooled QC injections in each batch, taken from the acquisition schedule. `default` applies to batches not listed, so `{default: 7, B8: 8}` adds eight pooled QCs in B8 and seven elsewhere.
- `lipidomics.drop_top_contributors`: Number of features with the largest absolute PC1 and PC2 loadings to leave out of a supplementary PCA plot. These features stay in the shared matrix. `0` skips the plot.

```yaml
metabolomics:
  batch_join: inner
  data_dir: jobs/B1-12/metabolomics/integration
  metadata: jobs/B1-12/metadata/MOHD_B1-18_metadata.csv
  pos:
    qc_per_batch: {default: 7}
    drop_top_contributors: {pc1: 2, pc2: 2}
  neg:
    qc_per_batch: {default: 7, B12: 8}
    drop_top_contributors: {pc1: 2, pc2: 2}
  combine:
    metadata: jobs/B1-12/metadata/MOHD_B1-12_metadata.csv
    internal_standard_pattern: U13
    drop_top_contributors: {pc1: 2, pc2: 3}
    correlation_threshold: 0.95
```

- `metabolomics.batch_join` / `metabolomics.data_dir` / `metabolomics.metadata`: As for lipidomics, shared by both ionization modes. Override any of them under `pos` or `neg` if needed.
- `metabolomics.pos` / `metabolomics.neg`: Per-mode `qc_per_batch` and `drop_top_contributors`, as for lipidomics.
- `metabolomics.combine.metadata`: Selects the research samples used for the PCA and feature correlations of the combined matrix. It does not filter the shared matrix. Defaults to `metabolomics.metadata`.
- `metabolomics.combine.internal_standard_pattern`: Literal text identifying internal standards, which are reviewed by PCA and then removed from the shared matrix. Default is `U13`.
- `metabolomics.combine.drop_top_contributors`: As for lipidomics, for the combined matrix.
- `metabolomics.combine.correlation_threshold`: Feature pairs correlated above this value are listed in `high_correlation_pairs.csv` for review. Default is `0.95`.

```yaml
qc:
  figure_dpi: 300
  sites: [CCH, CKD, EXP, LEO, MOM, UIC]
  feature_plots: false
```

- `qc.figure_dpi`: Resolution of the QC figures.
- `qc.sites`: Study site codes, found in sample names, used to colour PCA plots by site.
- `qc.feature_plots`: Draw one drift plot per feature before and after correction. Slow with many features.

### Analysis Parameters

Optional settings that apply to all assays. The values shown are the defaults. Keep them consistent across releases and record any changes.

```yaml
imputation:
  threshold: 0.001
  fraction: 0.5

random_forest:
  n_estimators: 100
  max_depth: null
  min_samples_leaf: 1
  min_samples_split: 2
  max_features: 1.0
```

- `imputation.threshold`: Peak area at or below which a value counts as not detected (≥ 0). Used by imputation and by `min_qc_detection`.
- `imputation.fraction`: Missing and undetected values of a feature are set to this fraction (0 < x ≤ 1) of its smallest detected area.
- `random_forest`: Passed to scikit-learn's `RandomForestRegressor`. `max_depth: null` means unlimited depth. For `max_features`, `1.0` means all predictors but `1` means one predictor.
- `min_qc_detection`: (Optional, default `0`) Set under `lipidomics`, `metabolomics.pos` or `metabolomics.neg`. Features with an area above `imputation.threshold` in fewer than this fraction of the matched pooled QCs are dropped before imputation and listed in `features_dropped_low_detection.csv`. The default keeps all features; `0.5` requires detection in at least half of the matched pooled QCs.

Changing the feature set, through `batch_join`, `exclude_features` or `min_qc_detection`, can also change corrected values for retained features because the forest fits all features together.

### Running the Pipeline

Run from the repository root. The default configuration is `config/config.yml`.

```bash
mohd-ms all
```

To run individual workflows or use another configuration:

```bash
mohd-ms lipidomics
mohd-ms metabolomics
mohd-ms -c config/my_run.yml all
```

Use `mohd-ms metabolomics --steps pos neg` to review both modes before running `mohd-ms metabolomics --steps combine`. Combination reads the corrected matrices already in the output directory. Check that both belong to the same run.

> [!NOTE]
> To add a batch, add its Skyline exports, update the metadata and QC counts, and choose a new `run_name`. Include all previous batches and rerun correction. The forest is refitted on the full set of pooled QCs, so values for previously released samples can change. Keep the previous inputs, configuration and outputs for comparison.

### Pipeline Steps

1. **Match acquisitions.** Within each batch, match Tube IDs by substring and select the latest eligible acquisition. Ties use the first matching peak area column.
2. **Merge batches.** Join by feature name, apply any exclusion list, retain matched injections whose filenames do not contain `Blank` and determine injection order within each batch.
3. **Check pooled QCs.** A batch with no matched pooled QC stops the run. Fewer than expected triggers a warning. Apply the optional detection filter.
4. **Impute areas.** Replace missing and undetected values across batches. A retained feature with no area above the threshold stops the run.
5. **Correct drift.** Fit a random forest to pooled QC deviations from each feature's mean log₂ area in those QCs. Predict drift from batch number and within-batch injection order, subtract it from every injection and return to linear areas.
6. **Review quality.** Generate PCA plots and compare external pool coefficients of variation (CVs) before and after correction.
7. **Combine polar modes.** Keep the positive-mode sample columns. Missing negative-mode counterparts stop the run. Negative-only samples are omitted. Label each row by assay and remove internal standards from the shared matrix.

The following conventions apply to the supplied configuration. Check QC counts against your own batches.

| Setting | Lipidomics | Polar metabolomics |
|---|---|---|
| Pooled QCs per batch | 7 except 8 in B8 | 7 except 8 in negative-mode B12 |
| Files never matched | names containing `terative`, `stop`, `STOP`, `eV` | names containing `terative` |
| Default batch merge | all lipids, missing where absent | metabolites present in every batch |
| Batch order | batch label as text (B1, B10, B11, B12, B2) | batch number |
| Acquisition time | to the second | to the minute |
| Sample names | acquisition filenames | `Batch{Batch #}_{Tube ID}` |

### Outputs

The pipeline produces results organized under the `results/<run_name>/` directory:

| Directory | Key Outputs |
|---|---|
| `lipidomics/` | `merged_peak_areas_lipids_imputed_normalized.csv` (shared lipid matrix) |
| `metabolomics/pos/`, `metabolomics/neg/` | `merged_peak_areas_polar_{pos,neg}_imputed_normalized.csv` (corrected matrix of each mode, read by the combination step) |
| `metabolomics/combined/` | `formatted_peak_areas_pos_neg_merged_imputed_normalized.csv` (shared polar matrix), `high_correlation_pairs.csv`, `pca_scores.csv`, `pca_feature_loadings.csv`, `figures/`, `config_used.yml` |
| `lipidomics/`, `metabolomics/pos/`, `metabolomics/neg/` | Matching and injection order: `metadata_matched.csv`, `missing_samples.csv`, `batch_info.csv`. Features before imputation: `peak_areas_raw.csv`, `feature_info.csv`, `features_dropped_low_detection.csv`. Correction review: `pca_scores.csv`, `pca_feature_loadings.csv`, `external_pool_cv_*.csv`, `figures/`. Settings: `config_used.yml` |
| `logs/` | One log file per workflow step |

The shared matrices contain corrected linear peak areas, with features in rows and injections in columns. Matched pooled QCs and external pools remain in the matrices. In the shared polar matrix, use `Compound` and `assay` together to distinguish names occurring in both modes. Sample names are shortened from `Batch1_CCH001` to `B1_CCH001`.

### Checking a Run

- Inspect `metadata_matched.csv` for ambiguous Tube IDs and unexpected acquisitions. Check `missing_samples.csv` against the expected samples and pooled QCs for each batch.
- Check the features in `peak_areas_raw.csv` and `features_dropped_low_detection.csv`.
- Compare sample columns across polar modes before combining them. Account for any negative-only samples omitted from the shared matrix.
- Review PCA and compare external pool CVs before and after correction. CVs use columns containing `External` and are reported as percentages. Use the raw matrix to distinguish measured areas from imputed values.

### Workflow Scripts

Start with [cli.py](workflow/mohd_ms/cli.py) for command routing and [processing.py](workflow/mohd_ms/processing.py) for the shared analysis steps.

| To review or change | Module in [workflow/mohd_ms/](workflow/mohd_ms/) |
|---|---|
| Configuration defaults and path resolution | `config.py` |
| Skyline report layouts and assay conventions | `lipidomics.py`, `metabolomics.py` |
| File matching, batch merging and injection order | `matching.py` |
| Imputation and drift correction | `correction.py` |
| Polar mode combination | `metabolomics.py` |
| Quality statistics and figures | `qc.py`, `plots.py` |

## References

> Adams, K. J., Pratt, B., Bose, N., Dubois, L. G., St. John-Williams, L., Perrott, K. M., Ky, K., Kapahi, P., Sharma, V., MacCoss, M. J., Moseley, M. A., Colton, C. A., MacLean, B. X., Schilling, B., Thompson, J. W., & the Alzheimer's Disease Metabolomics Consortium. _Skyline for Small Molecules: A Unifying Software Package for Quantitative Metabolomics_. Journal of Proteome Research, 19(4), 1447–1458, **2020**. https://doi.org/10.1021/acs.jproteome.9b00640.

> Breiman, L. _Random Forests_. Machine Learning, 45, 5–32, **2001**. https://doi.org/10.1023/A:1010933404324.

> Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. _Scikit-learn: Machine Learning in Python_. Journal of Machine Learning Research, 12, 2825–2830, **2011**. https://jmlr.org/papers/v12/pedregosa11a.html.

## Questions

If you have any questions or would like to provide constructive feedback, please open an issue or reach out to the MOHD DACC.
