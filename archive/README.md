# archive/

Exploratory scripts from November 2026 that are no longer part of the pipeline.
They are kept for reference only and are not run by `run_all.py`.

| Script | What it did | Superseded by |
|---|---|---|
| `check_mean_map.py` | Coverage check of the MODIS-Aqua temporal-mean map and fraction of pixels above each percentile. | Valid-pixel mask in `src/preprocessing/ingestion.py` (`APPLY_VALID_MASK`, `MIN_OBS_FRACTION`). |
| `patch_clustering_analysis.py` | P85 patches of the raw long-term mean, K-means on their time series, STL and trends. | Seasonal-cycle clustering, `notebooks/08`–`09`, `11`–`15`. |
| `09_cluster_trends_RAW.py` | Cluster trends using all valid pixels (no percentile threshold). | `notebooks/09_cluster_trends.py`. |

These scripts predate the valid-pixel mask, the equal-area bin-grid areas and the
fixed climatological threshold (B0), so their numbers are not comparable with the
current results. To run one, use the repository root as the working directory
(e.g. `PYTHONPATH=. python archive/check_mean_map.py`): they import `src/` and write to
`results/` and `figures/` with relative paths.

Their old outputs (CSV, PNG, logs) are in `archive/outputs/`, which is ignored by git.
Some of them (`comprehensive_trend_summary.*`, `mean_map_raw_*`, `patches_from_raw_data.*`)
were produced by scripts that no longer exist.
