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

## Repository layout

| Path | Contents |
|---|---|
| `run_all.py`, `run_all_percentile_trends.py` | Pipeline entry points (see *Running it* below). |
| `notebooks/` | Numbered analysis steps (plain `.py` scripts, run from the repository root). |
| `src/` | Library code: `preprocessing/`, `statistics/`, `models/`, `visualization/`, `utils/config.py` (paths and parameters). |
| `tests/` | `pytest` unit tests for `src/`. |
| `scripts/data_prep/` | One-off builders of the input files: `merge_modis_aqua_full_grid.py` (global MODIS-Aqua L3b 8-day series), `build_ebus_modis_files.py` (cropped files for the four EBUS), `build_ebus_p85_masks.py` (P85 active-domain masks); `download_modis_aqua_sst.sh` + `build_canary_modis_sst.py` (MODIS-Aqua L3m 8-day 4 km SST on the Chl bin grid; needs an Earthdata login); `download_erddap_modis_sst.py` + `build_canary_modis_sst_erddap.py` (the same daytime 8-day 4 km SST from the NOAA CoastWatch ERDDAP, no login; old processing to 2018, R2019.0 from 2019); `download_iem_asos_wind.py` (METAR wind at the airports closest to the notebook-17 core patches, Iowa Environmental Mesonet). |
| `benchmark/` | Threshold-definition and MODIS vs ESA-CCI benchmark (own README). |
| `paper3/` | Robustness check with clusters fixed at a reference percentile. |
| `presentaciones/` | `build.js` builds the results deck (`.pptx`, not versioned) from `figures/`; `collect_new_results.py` + `build_new_results_deck.js` build `new_results/nuevos_resultados_nucleos_sst_viento.pptx` (notebooks 17–19: cores, OISST, Chl × SST, airport wind). |
| `archive/` | Retired exploratory scripts, kept for reference (own README). |
| `results/`, `figures/` | Pipeline outputs. CSV, `.npz`, `.nc` and PNG files are regenerable and ignored by git. |

---

## What the pipeline does

| Step | Script | Inputs | Outputs | What it does |
|------|--------|--------|---------|--------------|
| 1 | `notebooks/01_data_ingestion.py` | MODIS `.nc` | `01_mean_map.png`, `01_spatial_mean_ts.png` | Loads the dataset (valid-pixel mask), applies the P85 active-domain mask, plots the multi-year mean Chl-a map and spatial-mean time series. |
| 2 | `notebooks/02_annual_peaks.py` | full-field `.nc` (no mask) | `results/annual_peaks.csv`, `02_annual_peaks.png` | Per-year 99th-percentile peak + Theil–Sen + Mann–Kendall on peak intensity; circular DOY test on peak timing. |
| 3 | `notebooks/03_threshold_area.py` | full-field `.nc` (no mask) | `results/threshold_area_metrics.csv`, patch-overlay PNGs | Per-year patch metrics above P85–P99 using a **fixed climatological threshold (B0)**, with bootstrap 95% CIs; pooled-percentile (B1) shape metrics as extra columns. |
| 4 | `notebooks/04_seasonal.py` | masked `.nc` | `results/seasonal_per_year.csv`, `results/seasonal_trend.csv`, climatology + trend PNGs | 8-day / monthly climatology, per-year seasonal amplitude and peak-DOY, trend-tested. |
| 5 | `notebooks/05_trends.py` | threshold CSV | `results/trend_significance.csv`, `figures/P{p}/05_trends_p{p}.png` | Full Theil–Sen + Mann–Kendall table for every metric × threshold, with BH-FDR, rendered table image and CI bands on the time series. |
| 6 | `notebooks/06_figures.py` | all above | `Fig1_…`–`Fig5_*.png` | Final manuscript-ready figure set. |
| 7 (opt.) | `notebooks/07_validate_esa_cci.py` | ESA-CCI monthly `.nc` | `results/esa_cci_*.csv`, `figures/comparison/` | Re-runs peaks, B0 patch metrics and trends on ESA-CCI v6.0 (full field) for product inter-comparison. |
| 8 | `notebooks/08_seasonal_clustering.py` | full-field `.nc` (no mask) | `results/08_cluster_labels_P{p}.npz`, `figures/P{p}/08_*` | For each percentile in `CLUSTER_PERCENTILES` (P85–P99): selects pixels whose long-term mean ≥ Pxx of the full field, builds 45-period 8-day seasonal cycles and clusters them (HDBSCAN-PCA: 3 PCs, leaf, 500/100; K-means k = 3). **Single source of the clusters.** |
| 9 | `notebooks/09_cluster_trends.py` (`CHL_PERCENTILE=<p>`) | 08 labels + `.nc` | `results/09_cluster_{metrics,trends}_{hdbscan,kmeans}_P{p}.csv`, `figures/P{p}/09_*` | Per cluster: monthly mean series → per complete year (2003–2024) **background** (mean of the 3 lowest months), **peak** (annual max) and **seasonal amplitude** (peak − background) → Theil–Sen + Mann–Kendall + BH-FDR within the percentile. STL decomposition plotted as a diagnostic. |
| 10 | `notebooks/10_pixel_trends.py` | MODIS (+ ESA-CCI) `.nc` | `results/10_pixel_trends_{tag}.nc`, `results/10_pixel_trends_regions.csv`, `results/10_pixel_trends_product_comparison.csv`, `figures/pixel_trends/` | Per-pixel (native and 0.25° cells) background / peak / seasonal amplitude / annual mean per complete year (≥ 10 valid months), Theil–Sen + Mann–Kendall per pixel (≥ 15 years), **BH-FDR over each map** (stippling q < 0.05; q < 0.10 also reported, Wilks 2016). Summaries by latitude band inside the upwelling domain (long-term mean ≥ P85) and MODIS vs ESA-CCI agreement on 0.25° cells. |
| opt. | `notebooks/11_seasonal_clustering_gmm.py` | `.nc` | `results/11_gmm_*`, `figures/P{p}/11_*` | Exploratory alternative to step 8: log10 cycles fitted with 3 annual harmonics (fills empty periods), PCA of the z-scored shape, optionally + seasonal amplitude (log10 peak/trough), Gaussian mixture with k from the BIC elbow; every pixel labelled with a posterior probability; stability and agreement with step 8. Noise group for core extraction: ambiguous (posterior < 0.8), atypical (log-density < 5th percentile) or spatially isolated (< 50 % same-label neighbours); HDBSCAN on the same features and core fraction around the main upwelling capes for comparison. |
| opt. | `notebooks/12_ward_som_regions.py` | `.nc` (+ 08/11 labels) | `results/12_*`, `figures/P{p}/12_*` | Exploratory: spatially constrained Ward (neighbour graph in lat/lon·cos(lat); regions of connected pixels; tree cut at k = 2–6; extra k = 4 figure with maps and cycles) and a 4×5 batch SOM (nodes grouped into 3 with Ward), on the raw log10 seasonal cycle and on the shape+amplitude features; compared with steps 8 and 11. |
| opt. | `notebooks/13_core_trends.py` | `.nc` + 11 labels | `results/13_core_{metrics,trends}_P{p}.csv`, `figures/P{p}/13_core_trends_P{p}.png` | Trends of the GMM upwelling cores (P95, noise excluded): background / peak / amplitude / annual mean per complete year 2003–2024, Theil–Sen + MK, BH-FDR over 3 regions × 3 metrics; ESA-CCI on the same regions (nearest MODIS pixel); sensitivity with all pixels and with the noise pixels. |
| opt. | `notebooks/14_modis_drift_check.py` | MODIS + ESA-CCI `.nc`, 11 labels | `results/14_*.csv`, `figures/comparison/14_*.png` | Where MODIS and ESA-CCI diverge: ESA/MODIS ratio on matched 0.25° cell-months by Chl class and core region (trend, Pettitt change point, 2021 MODIS processing-version step), valid-retrieval fraction per year, product trends on matched samples, per-cell map of the ratio trend. |
| opt. | `notebooks/15_method_trend_comparison.py` | `.nc` + 08/11/12 labels | `results/15_method_{regions,trends}_P{p}.csv`, `figures/P{p}/15_method_trends_P{p}.png` | Same regional-trend procedure (MODIS, 2003–2024) for every regionalisation (K-means, HDBSCAN-PCA, GMM all/core/shape, spatial Ward, SOM); Ward at k = 3 and k = 4; regions matched by regime (north permanent / Cape Blanc early summer / south winter / spring / autumn) from latitude and peak month; run per percentile with `METHOD_PERCENTILE`; BH-FDR within each method. |
| opt. | `notebooks/16_region_timeseries.py` | `.nc` + 08/11/12 labels | `figures/P{p}/16_timeseries_{source}_k{k}_P{p}.png`, `results/16_{metrics,trends}_*.csv` | Monthly regional series with annual background / peak / mean and Theil–Sen trends for one regionalisation (`REGION_SOURCE` incl. `hdbscan`, `REGION_K`, `REGION_PCT`, `REGION_FOCUS`, `REGION_NOISE`); noise pixels as a grey extra region outside the FDR family; also writes `results/16_regions_*.csv`; same numbers as step 15. |
| opt. | `notebooks/17_upwelling_cores.py` | `.nc` + 11 labels + NOAA OISST v2.1 monthly (global `sst.mon.mean_1981-2025.nc`, cut to 40°W–0°, 0–55°N so the 5° offshore band always exists) | `results/17_cores_P{p}.npz`, `results/17_cores_{summary,metrics,trends,sst}_P{p}.csv`, `results/17_cores_chlsst_{classes,metrics,trends}_P{p}.csv`, `figures/P{p}/17_cores_*.png` | Prototype (P95): upwelling cores inside each GMM regime from per-pixel persistence, recurrence in coast-connected high-Chl patches, season length and intensity; A = GMM k = 2 per regime, B = Getis–Ord Gi* hotspots of recurrence (BH-FDR); core vs rest trends; SST check of the cores (OISST upwelling index offshore − coast, Chl–SST monthly anomaly correlation); Chl × SST classes (high Chl = next fixed percentile, cold = UI$_{SST}$ above its offshore noise level) and their trends. |
| opt. | `notebooks/18_wind_upwelling_index.py` | 17 outputs + IEM METAR wind (`download_iem_asos_wind.py`) | `results/18_wind_{stations,obs_practice,ui_daily,ui_monthly,ui_annual,ui_trends,chl_links}.csv`, `figures/P{p}/18_wind_*.png` | Coastal upwelling index (offshore Ekman transport from airport wind, SI units: UI in m² s⁻¹, speed in m s⁻¹; station positions from OurAirports; raw daily mean of all reports, projected on the coast; alongshore axis of the simplified mainland coast, ±15° sensitivity) at the airports next to the core patches and at Laâyoune, Tan-Tan, Fuerteventura and Essaouira (`--extra`, no Chl link): seasonal cycle, annual values, trends (2003–2024 and full record), correlation with the Chl of each core patch (BH-FDR over the pairs); yearly observing-practice diagnostics (reports/day, calm + VRB, mean speed, 5-kt rounding). `RUN_WIND=1` (with `RUN_GMM=1`). |
| opt. | `notebooks/22_wind_products_vs_airports.py` | 18 outputs + ERA5 / CCMP v3.1 10 m wind (`download_era5_wind.py`, `download_ccmp_wind.py`) | `results/22_wind_products_{points,daily,agreement,homogeneity,trends,windows}.csv`, `figures/22_wind_products_*.png` | Airport upwelling index vs the same index from ERA5 and CCMP at the nearest ocean cell and 40 km offshore: daily / monthly agreement, level ratio, homogeneity of the airport series (Pettitt on airport − ERA5), relative trends of airport and products, and product trends over fixed windows (ERA5 1940–2025 … 2003–2024, CCMP 1997–2025 and 2003–2024). `RUN_WIND=1`. |
| opt. | `notebooks/19_core_detection_comparison.py` | 11 labels + 17 outputs at P90/P95/P97.5 | `results/19_core_detection_P95.csv`, `results/19_core_stability.csv` | Compares four core detections (GMM core of 11/13, A, B, P97.5 threshold) on patch coherence, distance to the coast, OISST cold-water AUC, Chl AUC and stability across percentiles. |
| opt. | `notebooks/20_chlsst_4km.py` | 17 outputs, 11 labels, `MODIS_AQUA_SST_8D_ERDDAP_canary_ebus.nc` | `results/20_chlsst4km_{classes,metrics,trends,vs_oisst,version_check,discrimination}_P{pct}.csv`, `figures/P{pct}/20_chlsst4km_P{pct}.png` | Chl × SST classes of notebook 17 rebuilt with the 4 km MODIS-Aqua SST on the Chl pixels (UI_SST from 8-day composites); checks against OISST and against the 2019 processing change. |
| opt. | `notebooks/21_alpha_ui.py` | 17 and 20 outputs, 10 pixel trends, OISST monthly (`CanUS_sst.mon.mean_1981-2025.nc`, `sst.mon.mean_1981-2025.nc`), `MODIS_AQUA_SST_8D_ERDDAP_canary_ebus.nc` | `results/21_alpha_ui_{profile,regimes,classes,vs_chl_trends,products}*.csv`, `figures/21_alpha_ui_profile.png`, `figures/P{pct}/21_alpha_ui_maps_P{pct}.png` | Angular Upwelling Intensification Index α_UI (Gutiérrez-Guerra et al., 2024; `src/statistics/alpha_ui.py`, port of the MATLAB code) with the paper's fixed OC1 and with a same-latitude offshore band: coastal profile 1982–2025 and 2003–2024, OISST and 4 km maps, regime values and relation to the Chl trends. |
| opt. | `paper3/cluster_trends_all_percentiles.py` | `.nc` | `paper3/results/`, `paper3/figures/` | Robustness check: clusters fixed at a reference percentile and reused for all higher percentiles. |

**Running it.** `python run_all.py` (from the repository root) runs steps 1–6, then 8 and 9 (9 once per percentile) and 10. Options:

| Variable | Effect |
|---|---|
| `RUN_SEASONAL_CLUSTER=0` | skip steps 8–9 |
| `RUN_PIXEL_TRENDS=0` | skip step 10 |
| `RUN_ESA_CCI=1` | add step 7 and the ESA-CCI maps of step 10 (needs the ESA-CCI file) |
| `RUN_PAPER3=1` | add the paper3 robustness check (after 8) |
| `RUN_SPATIAL_CLUSTER=1` | legacy per-year spatial clustering (`notebooks/07_cluster_analysis.py`) |
| `RUN_GMM=1` | exploratory regionalisation: GMM + cores (11), spatial Ward + SOM (12), core trends (13) |

A single percentile of step 9 can be re-run with `CHL_PERCENTILE=97.5 python notebooks/09_cluster_trends.py`, or all of them with `python run_all_percentile_trends.py`. `notebooks/00_data_cleaning.py` is a stand-alone utility (writes a clipped `*_clean.nc` that the pipeline does not read).

**Record length.** The MODIS-Aqua file spans 2002-07-08 → 2025-11-21 (Aqua science data start in July 2002; the record ends at download time), so 2002 and 2025 are partial years. Step 9 uses complete years only; the annual metrics of steps 2–7 still include them (to be changed).

---

## Statistical methodology

### Threshold definition: fixed climatological threshold (B0)

To distinguish high-chlorophyll upwelling features from background conditions, the pipeline uses a **fixed climatological threshold (B0)** for all threshold-area metrics (P85, P90, P95, P97.5, P99): for each percentile, **one** threshold for the whole record is computed as the Pxx of the long-term mean Chl-a over the **full valid field** (`src.preprocessing.thresholds.fixed_climatological_thresholds`) and applied to every annual-mean map, so area, intensity and fragmentation are all free to change between years. The pooled per-year percentile (B1) selects ~(100 − p) % of the valid pixels every year by construction, so its area cannot change; it is kept only for shape metrics (`n_patches_b1_p*`, `largest_patch_b1_p*`). Percentiles are deliberately **not** computed inside the P85 active-domain mask (a percentile inside it would select, e.g. for P90, the top 10 % of the top 15 %); the same full-field rule applies to the seasonal-cycle clustering (notebooks 07–09, `paper3/`). See `benchmark/03_benchmark_threshold_definitions.py` and `benchmark/results/SUMMARY.md`.

**Valid pixels and areas.** `load_chlorophyll_dataset` applies a valid-pixel mask (`APPLY_VALID_MASK`, `MIN_OBS_FRACTION = 0.25` in `src/utils/config.py`): pixels must be connected to the open ocean and observed in ≥ 25 % of time steps (drops coastal/estuarine pixels with few, high-biased retrievals and isolated inland water). The MODIS file is a NASA L3 **equal-area bin grid** (1-D `lat`, 2-D `lon`, NaN padding), so cell areas come from `src.preprocessing.masks.compute_pixel_area_2d` (constant ≈ 21.4 km² per bin), not from `cos(lat)·dlat²`.

Bootstrap resampling (200 iterations with replacement, fixed threshold) provides 95% confidence intervals for each annual metric. The same definition is applied to MODIS-Aqua and ESA-CCI v6.0 (both on the full field).

---

## Headline findings (Canary EBUS, 2002–2025, MODIS-Aqua L3b 8-day)

Domain: ConfigRegion `CaCLME` bounding box (`lon ∈ [−25, −5]°, lat ∈ [10, 45]°`).
Step 04 uses the P85 chlorophyll active-domain mask; the P99 peak of
step 02 and the patch thresholds of step 03 use percentiles **over the
full field** (see above). All trend values are reported **per decade**. Re-run
`python run_all.py` to refresh.

> **Note (2026-11-26):** the findings below predate the valid-pixel mask, the
> bin-grid areas and the switch to B0, and will be regenerated once incomplete
> years (2002: Jul–Dec only; 2025: Jan–Nov) are excluded. Current B0 result
> (MODIS, 2002–2025): no area or intensity trend; number of patches at P85
> +22 %/decade (p = 0.002), +17 %/decade on complete years 2003–2024
> (see `benchmark/diagnostics/`).

* **Annual P99 peak intensity** (full-field P99 per 8-day composite,
  annual maximum; mean 16.8 mg m⁻³) has a non-significant positive trend
  (+0.98 mg m⁻³/decade, +5.9 %/decade, MK p=0.602).
* **Per-year peak day-of-year** is widely scattered through the year
  (DOY 21–357; circular mean DOY 66) and drifts by ~12.8 DOY/decade, but
  the Rayleigh test is non-significant (p≈1): there is no coherent peak
  season nor a meaningful drift.
* **Per-year seasonal amplitude** is essentially flat
  (+0.43 mg m⁻³/decade, MK p=0.097, n.s.).
Patch metrics (step 03, full-field percentiles, regenerated 2026-11-25):

* **At the P85 threshold**, the *largest patch* has shrunk
  (−11 966 km²/decade, −2.0 %/decade, MK p=0.005, **) while the
  *number of patches* has increased (+23.8 patches/decade, MK p=0.024, *):
  the high-Chl area is fragmenting rather than changing in total extent.
* **At the P99 threshold**, the *largest patch* has shrunk
  (−3 356 km²/decade, −21 %/decade, MK p=0.006, **).
* All other metric × threshold combinations are not significant
  (p > 0.05) over the 24-year record.
* After Benjamini–Hochberg FDR across the 20 metric × threshold tests,
  the two largest-patch trends reach q = 0.059 (marginal) and
  nothing is significant at q < 0.05.
* Total area above each threshold is ~constant by construction (a
  percentile always selects the same fraction of the field), so area
  trends are not informative.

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
