# CHL_Analysis_EBUS — MODIS-Aqua Chlorophyll-a Pipeline (Canary EBUS)

Reproducible analysis pipeline for satellite-derived chlorophyll-a (Chl-a)
concentration in the **Canary Eastern Boundary Upwelling System** (Canary
EBUS), based on **MODIS-Aqua** L3b 8-day binned data.

The pipeline ingests the merged binned data, applies a **P85 chlorophyll
active-domain mask** derived from the ConfigRegion `CaCLME` bounding box,
computes a sequence of interannual metrics (annual peaks, multi-threshold
patch areas, seasonal cycles), trend-tests every series with non-parametric
statistics (Theil–Sen + Mann–Kendall), and renders a complete figure set
ready for a manuscript. An optional **ESA OC-CCI v6.0** validation step
runs the same diagnostics on the merged multi-sensor product for
comparison.

Cropped MODIS-Aqua 8-day datasets and P85 masks are also provided for the
other three ConfigRegion EBUS domains (California, Peru–Humboldt, Benguela)
so that the same analysis can be extended to a multi-EBUS comparison.

---

## What the pipeline does

| Step | Notebook | Inputs | Outputs | What it does |
|------|----------|--------|---------|--------------|
| 0 | `00_data_cleaning.py` | merged `.nc` | `*_clean.nc` | Clips Chl-a to a physically realistic range (sets outliers to NaN). |
| 1 | `01_data_ingestion.py` | merged `.nc` | `01_mean_map.png`, `01_spatial_mean_ts.png` | Loads the dataset, applies the P85 active-domain mask, plots the multi-year mean Chl-a map and spatial-mean time series. |
| 2 | `02_annual_peaks.py` | masked `.nc` | `results/annual_peaks.csv`, `02_annual_peaks.png` | Per-year 99th-percentile peak + Theil–Sen + Mann–Kendall on peak intensity; circular DOY test on peak timing. |
| 3 | `03_threshold_area.py` | masked `.nc` | `results/threshold_area_metrics.csv`, patch-overlay PNGs | Per-year patch metrics above P85–P99 using the **pooled percentile** definition, with bootstrap 95% CIs. |
| 4 | `04_seasonal.py` | masked `.nc` | `results/seasonal_per_year.csv`, `results/seasonal_trend.csv`, climatology + trend PNGs | 8-day / monthly climatology, per-year seasonal amplitude and peak-DOY, trend-tested. |
| 5 | `05_trends.py` | threshold CSV | `results/trend_significance.csv`, `05_*.png` | Full Theil–Sen + Mann–Kendall table for every metric × threshold, with rendered table image and CI bands on the time series. |
| 6 | `06_figures.py` | all above | `Fig1_…`–`Fig5_*.png` | Final manuscript-ready figure set. |
| 7 (opt.) | `07_validate_esa_cci.py` | ESA-CCI monthly `.nc` | `results/esa_cci_*.csv`, `figures/modis_vs_esa_cci_*.png` | Re-runs peaks, patch metrics and trends on ESA-CCI v6.0 for product inter-comparison. |

`run_all.py` runs steps 1–6 in order. Set `RUN_ESA_CCI=1` to include step 7.

---

## Statistical methodology

### Threshold definition: pooled P85 percentile

To distinguish high-chlorophyll upwelling features from background conditions, the pipeline uses the **pooled P85 percentile** definition for all threshold-area metrics (P85, P90, P95, P99). For each year, we compute the annual mean chlorophyll-a concentration within the P85 active-domain mask, then pool all valid pixel values and take the 85th percentile as the threshold for that year. This definition was selected over alternatives (relative-to-annual-peak and per-pixel climatology) because it minimizes both threshold variability (CV = 0.105) and area variability (CV = 0.005). See `benchmark/results/SUMMARY.md` for the full benchmark comparison.

All threshold-area metrics (area, mean chlorophyll within patches, number of patches, largest patch area) are computed using these pooled percentiles. Bootstrap resampling (200 iterations with replacement) provides 95% confidence intervals for each annual metric. The same definition is applied consistently to both MODIS-Aqua and ESA-CCI v6.0 products.

### Trend tests

All trend tests live in `src/statistics/significance.py`. Every
function accepts an optional `x` argument (the time coordinate in years,
e.g. `df.year.astype(float)`). The original time coordinate is
`datetime64[ns]` at 8-day cadence; we aggregate to annual values
(`np.unique(chl.time.dt.year)`) and pass those years as `x` so the
slopes are reported in "units of y per year" and the per-decade values
are simply `× 10`.

* **`theil_sen_with_ci(y, x=None)`** — Theil–Sen slope with 95% confidence
  interval. Returns both per-year (`slope`) and per-decade
  (`slope_per_decade`, `slope_lo_per_decade`, `slope_hi_per_decade`)
  versions. The intercept is rebased to the first x value
  (`intercept_at_x0`) for interpretability. `slope_pct_per_decade` is
  `100 × (slope_per_decade / median(y))`.
* **`mann_kendall(y, x=None)`** — Two-sided Mann–Kendall test (Hamed &
  Rao 1998 variance correction is applied automatically when ties are
  present). Returns τ, z, p, a trend label, and the per-year /
  per-decade Theil–Sen slope (re-computed with `x` so the units are
  correct).
* **`circular_doy_trend(peak_doy, x=None)`** — For circular variables
  like day-of-year. Converts DOY to an angle, fits Theil–Sen
  independently on cos θ and sin θ, and reports the mean direction
  (`mean_doy`), drift magnitude in `degrees/decade` and `DOY/decade`,
  and a Rayleigh p-value.
* **`bootstrap_patch_metrics(chl_2d, area_2d, percentile, n_boot=200)`**
  — Pixel-level bootstrap (with replacement) of the per-year patch
  metrics. Returns 95% CIs on the threshold, area, mean Chl, etc.
* **`p_value_to_stars(p)`** — `***` p<0.001, `**` p<0.01, `*` p<0.05,
  `n.s.` otherwise.

Convenience: `src/statistics/trends.py` keeps the legacy
`theil_sen_trend` API as a thin wrapper and exposes
`trend_summary_table(df, year_col, value_cols)` for building wide
significance tables (per-decade `slope` as the headline column).

---

## Repository layout

```
paper3/
├── README.md
├── requirements.txt
├── run_all.py
├── merge_modis_aqua_full_grid.py
├── .gitignore
├── data_local/                # symlink to the merged MODIS NetCDF
├── notebooks/                 # 00–06, run in order
├── src/
│   ├── utils/                 # config, helpers
│   ├── preprocessing/         # ingestion, transforms, thresholds
│   ├── statistics/            # peaks, trends, SIGNIFICANCE
│   └── visualization/         # style, maps
├── tests/                     # test_significance.py (11 unit tests)
├── results/                   # generated CSVs (gitignored)
└── figures/                   # generated PNGs (gitignored)
```

---

## Inputs

The pipeline expects a single NetCDF file at the path defined in
`src/utils/config.py` (`MODISA_FILE`). The spatial domain combines the
ConfigRegion `CaCLME` bounding box with a P85 chlorophyll active-domain
mask:

| Variable | Default value |
|----------|---------------|
| `MODISA_FILE` | `MODIS_AQUA_CHL_8D_timeseries_canary_ebus.nc` |
| `MODISA_FILES["ClCLME"]` | `MODIS_AQUA_CHL_8D_timeseries_california_ebus.nc` |
| `MODISA_FILES["CaCLME"]` | `MODIS_AQUA_CHL_8D_timeseries_canary_ebus.nc` |
| `MODISA_FILES["HuCLME"]` | `MODIS_AQUA_CHL_8D_timeseries_peru_humboldt_ebus.nc` |
| `MODISA_FILES["BeCLME"]` | `MODIS_AQUA_CHL_8D_timeseries_benguela_ebus.nc` |
| `CANARY_BBOX` | `lon ∈ [−25, −5]°, lat ∈ [10, 45]°` (ConfigRegion CaCLME) |
| `THRESHOLD_METHOD` | `"pooled"` (pool all valid pixels per year) |
| `THRESHOLD_PCTS` | `[85, 90, 95, 99]` |
| `P85_MASK_FILE` | `benchmark/results/p85_mask_canary_grid.nc` |
| `P85_MASK_FILES["ClCLME"]` | `benchmark/results/p85_mask_california_grid.nc` |
| `P85_MASK_FILES["CaCLME"]` | `benchmark/results/p85_mask_canary_grid.nc` |
| `P85_MASK_FILES["HuCLME"]` | `benchmark/results/p85_mask_peru_humboldt_grid.nc` |
| `P85_MASK_FILES["BeCLME"]` | `benchmark/results/p85_mask_benguela_grid.nc` |
| `CHL_CLIP_MAX` | `80.0` mg m⁻³ |

The file should expose `lat`, `lon`, `chlor_a` (or `chl` after
renaming) and a `time` dimension at 8-day cadence.

The raw data is built from the NASA OBPG L3b binned files by
`merge_modis_aqua_full_grid.py` and then cropped to each EBUS bbox with
`build_ebus_modis_files.py`. The P85 masks are produced by
`build_ebus_p85_masks.py` and applied automatically by
`load_chlorophyll_dataset()`.

The data directory can be overridden with the `PAPER3_DATA_DIR`
environment variable (useful when running the same code on a server):

```bash
export PAPER3_DATA_DIR=/path/to/CHLa
```

By default `config.py` uses `/Users/GGMig/paper3/data_local/` when it
exists, otherwise it falls back to `/data/mgg/Satelite/CHLa/MODIS_AQUA`.

---

## How to run

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. (optional) point at your data
export PAPER3_DATA_DIR=/Users/GGMig/paper3/data_local

# 3. Run the full pipeline
python run_all.py
```

To skip the slow bootstrap step (saves ~5 minutes), set
`N_BOOT=0` (or any small number):

```bash
N_BOOT=50 python run_all.py
```

To include the ESA-CCI v6.0 validation step:

```bash
RUN_ESA_CCI=1 python run_all.py
```

To run a single step:

```bash
python notebooks/02_annual_peaks.py
python notebooks/03_threshold_area.py
python notebooks/07_validate_esa_cci.py
# ...
```

### Tests

```bash
python tests/test_significance.py
```

Expected: `16/16 tests passed`. (The test runner has no `pytest`
dependency.)

---

## Outputs (regenerated each run)

### CSV tables (`results/`, gitignored)

| File | What it contains |
|------|------------------|
| `annual_peaks.csv` | `year, chl_peak, time_of_peak, peak_doy` |
| `threshold_area_metrics.csv` | Per-year metrics × 4 thresholds, with `_lo` / `_hi` 95% bootstrap CI columns |
| `seasonal_per_year.csv` | Per-year seasonal amplitude and peak DOY |
| `seasonal_trend.csv` | One-row trend summary for amplitude and peak DOY |
| `trend_significance.csv` | Theil–Sen slope, CI, MK τ/p, stars for every metric × threshold |
| `esa_cci_*.csv` | Same metrics computed on ESA-CCI v6.0 (when `RUN_ESA_CCI=1`) |

### Figures (`figures/`, gitignored)

```
01_mean_map.png            03_threshold_timeseries.png
01_spatial_mean_ts.png     03_threshold_metrics_ts.png
02_annual_peaks.png        03_patch_overlay_2003.png
04_climatology.png         03_patch_overlay_2010.png
04_monthly_climatology.png 03_patch_overlay_2020.png
04_seasonal_trend.png
05_trends_p85.png          05_significance_table.png
05_trends_p90.png          05_trend_bar.png
05_trends_p95.png
05_trends_p99.png
Fig1_mean_map.png          Fig4_trend_bar.png
Fig2_patch_2003.png        Fig5_significance_table.png
Fig2_patch_2010.png
Fig2_patch_2020.png
Fig3_metrics_timeseries.png
```

The `Fig*` files are the manuscript-ready set; the `0X_*` files are the
working versions produced by each notebook step.

---

## Headline findings (Canary EBUS, 2002–2025, MODIS-Aqua L3b 8-day)

Domain: ConfigRegion `CaCLME` bounding box (`lon ∈ [−25, −5]°, lat ∈ [10, 45]°`)
intersected with the P85 chlorophyll active-domain mask. Thresholds use
the **pooled percentile** definition. All trend values are reported
**per decade**. Re-run `python run_all.py` to refresh.

* **Annual P99 peak intensity** has a non-significant positive trend
  (+1.73 mg m⁻³/decade, MK p=0.503).
* **Per-year peak day-of-year** drifts by ~9.3 DOY/decade but the
  Rayleigh test is non-significant (no preferred season in the drift
  direction).
* **Per-year seasonal amplitude** is essentially flat
  (+0.43 mg m⁻³/decade, MK p=0.097, n.s.).
* **At the P99 threshold**, the *largest patch* has shrunk significantly
  over 2002–2025 (−903 km²/decade, MK p=0.008, **).
* **At the P99 threshold**, the *number of patches* has increased
  significantly (+17.2 patches/decade, MK p=0.005, **), consistent with
  the largest-patch contraction: the high-Chl area is fragmenting rather
  than shifting in magnitude.
* **At the P95 threshold**, the *largest patch* has also shrunk
  significantly (−3191 km²/decade, MK p=0.006, **).
* All other metric × threshold combinations are not significant
  (p > 0.05) over the 24-year record.

### ESA-CCI v6.0 validation (monthly, 2002–2025)

Run with `RUN_ESA_CCI=1 python run_all.py`. ESA-CCI shows a
significant **decreasing trend in P99 peak intensity**
(−1.45 mg m⁻³/decade, MK p=0.003, **), in contrast to the non-significant
MODIS-Aqua trend. Area metrics are only weakly correlated between
products (r ≈ 0.08–0.39), with ESA-CCI reporting systematically larger
high-Chl areas. See `figures/modis_vs_esa_cci_p99_timeseries.png` and
`results/esa_cci_trends.csv`.

---

## License

Research code; please add a license before public distribution.
