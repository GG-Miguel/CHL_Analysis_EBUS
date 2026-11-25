#!/usr/bin/env python
"""
04_run_8day_monthly.py

Run the core area-based metrics on MODIS-Aqua at two temporal
resolutions:

1. Native 8-day aggregation (the existing pipeline).
2. Monthly aggregation built from the 8-day data (monthly mean of valid
   8-day values).

For each resolution the script computes:
    * annual P99 peak intensity
    * per-year patch metrics at P85/P90/P95/P99 (pooled percentile)
    * Theil–Sen + Mann–Kendall trends

The comparison tells us whether the headline findings are sensitive to
moving from 8-day to monthly means.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from benchmark_utils import (
    FIGURES_DIR,
    MODIS_FILE,
    RESULTS_DIR,
    compute_annual_metrics,
    load_modis_canary,
    monthly_mean_from_8day,
    ensure_dirs,
)
from src.statistics.peaks import annual_peak_metrics
from src.statistics.trends import trend_summary_table

MONTHLY_MODIS_FILE = RESULTS_DIR / "MODIS_AQUA_CHL_monthly_canary_ebus.nc"


def plot_metric_comparison(df_8d: pd.DataFrame, df_mon: pd.DataFrame, metric: str,
                           savepath: Path, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.plot(df_8d["year"], df_8d[metric], "o-", label="8-day", ms=3)
    ax.plot(df_mon["year"], df_mon[metric], "s-", label="Monthly", ms=3)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Year")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_modis_resolution(da: xr.DataArray, lat: np.ndarray, lon: np.ndarray,
                         mask: np.ndarray | None, label: str) -> pd.DataFrame:
    print(f"\n--- {label} ---")
    if mask is not None:
        da = da.where(mask)

    print("  annual peak intensity")
    df_peak = annual_peak_metrics(da)
    df_peak.to_csv(RESULTS_DIR / f"modis_{label}_annual_peaks.csv", index=False)

    print("  patch metrics P85/P90/P95/P99")
    df = compute_annual_metrics(da, lat, lon, mask=None, thresholds=[85, 90, 95, 99],
                                definition="pooled")
    out_csv = RESULTS_DIR / f"modis_{label}_patch_metrics.csv"
    df.to_csv(out_csv, index=False)

    metrics = [f"{m}_{p}" for m in ["area_km2", "n_patches", "largest_patch_area", "mean_chl"]
               for p in [85, 90, 95, 99]]
    df_trends = trend_summary_table(df, "year", metrics)
    df_trends.to_csv(RESULTS_DIR / f"modis_{label}_trends.csv", index=False)
    print(f"  saved {out_csv}")
    return df


def main() -> None:
    ensure_dirs()
    t0 = time.time()

    ds = load_modis_canary(MODIS_FILE, chunks={"time": -1, "row": -1, "col": -1})
    chl = ds["chl"]
    lat = ds.lat.values
    lon = ds.lon.values

    mask_file = RESULTS_DIR / "p85_mask_modis_grid.nc"
    if mask_file.exists():
        with xr.open_dataset(mask_file) as mds:
            mask = mds["mask"].values.astype(bool)
    else:
        mask = None
        print(f"Warning: {mask_file} not found; running without P85 mask.")

    # 8-day metrics
    df_8d = run_modis_resolution(chl, lat, lon, mask, "8day")

    # Build and save monthly aggregation
    print("\nBuilding monthly MODIS-Aqua aggregation ...")
    chl_monthly = monthly_mean_from_8day(chl)
    ds_monthly = xr.Dataset({
        "chl": chl_monthly,
    }, attrs={
        "title": "MODIS-Aqua monthly mean chlorophyll-a, Canary EBUS (CaCLME)",
        "source": str(MODIS_FILE),
        "aggregation": "monthly mean of valid 8-day values",
        "region": "CaCLME",
    })
    encoding = {"chl": {"zlib": True, "complevel": 4}}
    ds_monthly.to_netcdf(MONTHLY_MODIS_FILE, encoding=encoding)
    print(f"Saved {MONTHLY_MODIS_FILE}")

    # Monthly metrics
    df_mon = run_modis_resolution(chl_monthly, lat, lon, mask, "monthly")

    # Side-by-side time-series plots for each threshold/metric
    print("\nPlotting 8-day vs monthly comparisons ...")
    metrics = [
        ("area_km2", "Area above threshold (km²)"),
        ("n_patches", "No. of patches"),
        ("largest_patch_area", "Largest patch area (km²)"),
        ("mean_chl", "Mean Chl-a in patch (mg m⁻³)"),
    ]
    for p in [85, 90, 95, 99]:
        for base, ylab in metrics:
            col = f"{base}_{p}"
            plot_metric_comparison(
                df_8d, df_mon, col,
                FIGURES_DIR / f"modis_8day_vs_monthly_{base}_p{p}.png",
                ylab,
            )

    # A compact 4-panel figure for P85
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True)
    axes = axes.ravel()
    for ax, (base, ylab) in zip(axes, metrics):
        col = f"{base}_85"
        ax.plot(df_8d["year"], df_8d[col], "o-", label="8-day", ms=3)
        ax.plot(df_mon["year"], df_mon[col], "s-", label="Monthly", ms=3)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=7)
        ax.grid(alpha=0.3)
    axes[-2].set_xlabel("Year")
    axes[-1].set_xlabel("Year")
    fig.suptitle("MODIS-Aqua 8-day vs monthly — P85 patch metrics", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "modis_8day_vs_monthly_P85_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
