#!/usr/bin/env python3
"""Run the full analysis pipeline end-to-end, in order.

Core (always):
  01 data ingestion -> 02 annual peaks -> 03 threshold-area (B0) -> 04 seasonal
  -> 05 trends -> 06 manuscript figures
Seasonal-cycle clusters (default on; RUN_SEASONAL_CLUSTER=0 to skip):
  08 clustering for every CLUSTER_PERCENTILES value (single run)
  -> 09 cluster trends, once per percentile (CHL_PERCENTILE=<p>)
Per-pixel trend maps (default on; RUN_PIXEL_TRENDS=0 to skip):
  10 MODIS native + 0.25°; with RUN_ESA_CCI=1 also ESA-CCI (2003–2024, 1998–2024)
Optional:
  RUN_ESA_CCI=1         07 ESA-CCI v6.0 validation (needs the ESA-CCI file)
  RUN_PAPER3=1          paper3 fixed-cluster robustness check (after 08)
  RUN_SPATIAL_CLUSTER=1 legacy per-year spatial clustering (07_cluster_analysis)
  RUN_GMM=1             11 exploratory GMM clustering (+ noise/core) and
                        12 spatial Ward + SOM regions, 13 trends of the P95 cores,
                        15 trends compared across clustering methods,
                        16 regional time series (Ward cycle k = 4, P95),
                        17 upwelling cores inside the P95 regimes (prototype,
                        with the NOAA OISST check and Chl × SST classes;
                        also at P90 and P97.5), 19 comparison of the core
                        detections (GMM core, A, B, P97.5 threshold)
  RUN_WIND=1            18 airport upwelling wind index vs the core patches (after
                        17; needs the IEM METAR files of
                        scripts/data_prep/download_iem_asos_wind.py) and 22 airport
                        index vs ERA5 / CCMP v3.1 (needs download_era5_wind.py and
                        download_ccmp_wind.py output)
  RUN_SST4KM=1          20 Chl × SST classes with the 4 km MODIS-Aqua SST (after 17;
                        needs scripts/data_prep/build_canary_modis_sst_erddap.py output)
                        and 21 alpha_UI upwelling-intensification index (OISST + 4 km)
                        (+ RUN_ESA_CCI=1: 14 MODIS vs ESA-CCI drift diagnostics)

00_data_cleaning.py is a stand-alone utility (writes *_clean.nc, not used by
the pipeline) and is not run here.

Usage: python run_all.py   (from the repository root; any env var above)
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.utils.config import CLUSTER_PERCENTILES  # noqa: E402


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


# (label, script relative to ROOT, extra environment)
STEPS = [(nb, f"notebooks/{nb}", {}) for nb in [
    "01_data_ingestion.py",
    "02_annual_peaks.py",
    "03_threshold_area.py",
    "04_seasonal.py",
    "05_trends.py",
    "06_figures.py",
]]
if _flag("RUN_ESA_CCI"):
    STEPS.append(("07_validate_esa_cci.py", "notebooks/07_validate_esa_cci.py", {}))
if _flag("RUN_SPATIAL_CLUSTER"):
    STEPS.append(("07_cluster_analysis.py", "notebooks/07_cluster_analysis.py", {}))
if _flag("RUN_SEASONAL_CLUSTER", "1"):
    STEPS.append(("08_seasonal_clustering.py", "notebooks/08_seasonal_clustering.py", {}))
    for p in CLUSTER_PERCENTILES:
        STEPS.append((f"09_cluster_trends.py [P{p}]", "notebooks/09_cluster_trends.py",
                      {"CHL_PERCENTILE": str(p)}))
    if _flag("RUN_PAPER3"):
        STEPS.append(("paper3/cluster_trends_all_percentiles.py",
                      "paper3/cluster_trends_all_percentiles.py", {}))
if _flag("RUN_GMM"):
    STEPS.append(("11_seasonal_clustering_gmm.py", "notebooks/11_seasonal_clustering_gmm.py", {}))
    STEPS.append(("12_ward_som_regions.py", "notebooks/12_ward_som_regions.py", {}))
    STEPS.append(("13_core_trends.py", "notebooks/13_core_trends.py", {}))
    STEPS.append(("15_method_trend_comparison.py", "notebooks/15_method_trend_comparison.py", {}))
    STEPS.append(("16_region_timeseries.py", "notebooks/16_region_timeseries.py", {}))
    STEPS.append(("17_upwelling_cores.py", "notebooks/17_upwelling_cores.py", {}))
    for p in ("90", "97.5"):
        STEPS.append((f"17_upwelling_cores.py [P{p}]", "notebooks/17_upwelling_cores.py", {"CORE_PCT": p}))
    STEPS.append(("19_core_detection_comparison.py", "notebooks/19_core_detection_comparison.py", {}))
    if _flag("RUN_SST4KM"):
        for p in ("95", "90", "97.5"):
            STEPS.append((f"20_chlsst_4km.py [P{p}]", "notebooks/20_chlsst_4km.py", {"CORE_PCT": p}))
        for p in ("95", "90", "97.5"):
            STEPS.append((f"21_alpha_ui.py [P{p}]", "notebooks/21_alpha_ui.py", {"CORE_PCT": p}))
    if _flag("RUN_WIND"):
        STEPS.append(("18_wind_upwelling_index.py", "notebooks/18_wind_upwelling_index.py", {}))
        STEPS.append(("22_wind_products_vs_airports.py", "notebooks/22_wind_products_vs_airports.py", {}))
    if _flag("RUN_ESA_CCI"):
        STEPS.append(("14_modis_drift_check.py", "notebooks/14_modis_drift_check.py", {}))
if _flag("RUN_PIXEL_TRENDS", "1"):
    _pix = "modis,modis_025" + (",esa,esa_long,esa_025,esa_long_025" if _flag("RUN_ESA_CCI") else "")
    STEPS.append(("10_pixel_trends.py", "notebooks/10_pixel_trends.py",
                  {"PIXEL_TREND_DATASETS": _pix}))

print("Pipeline steps:")
for i, (label, _, _) in enumerate(STEPS, 1):
    print(f"  {i:2d}. {label}")

start = time.time()
for label, script, extra_env in STEPS:
    t0 = time.time()
    print(f"\n{'=' * 60}\nRunning {label}...\n{'=' * 60}")
    result = subprocess.run(
        [sys.executable, str(ROOT / script)],
        capture_output=True, text=True, cwd=ROOT, env={**os.environ, **extra_env},
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"ERROR in {label}:\n{result.stderr}")
        sys.exit(1)
    print(f"Finished in {time.time() - t0:.1f}s")

print(f"\n{'=' * 60}")
print(f"Pipeline complete in {time.time() - start:.1f}s")
print(f"Results: {ROOT / 'results'}")
print(f"Figures: {ROOT / 'figures'}")
