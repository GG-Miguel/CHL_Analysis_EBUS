#!/usr/bin/env python
"""
05_compare_modis_esa.py

Compare MODIS-Aqua and ESA-CCI v6.0 monthly chlorophyll-a over their
common period in the Canary EBUS.

* MODIS-Aqua monthly is the monthly aggregation built in
  04_run_8day_monthly.py.
* ESA-CCI monthly is the cropped product built in 01_build_esa_canary.py.

Both are masked with the P85 active spatial domain (regridded to each
product's native grid) and analysed with the same core metrics:
    * annual P99 peak intensity
    * per-year patch metrics at P85/P90/P95/P99 (pooled percentile)
    * Theil–Sen trends (per decade) and Mann–Kendall significance

Outputs include per-product CSVs, a comparison table, and overlay figures.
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
from scipy import stats

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from benchmark_utils import (
    FIGURES_DIR,
    RESULTS_DIR,
    compare_series,
    compute_annual_metrics,
    load_esa_canary,
    ensure_dirs,
)
from src.statistics.peaks import annual_peak_metrics
from src.statistics.trends import trend_summary_table

MODIS_MONTHLY_FILE = RESULTS_DIR / "MODIS_AQUA_CHL_monthly_canary_ebus.nc"
ESA_FILE = RESULTS_DIR / "ESA_CCI_CHL_monthly_canary_ebus.nc"


def load_product_monthly(nc_path: Path, mask_path: Path, name: str):
    print(f"Loading {name}: {nc_path}")
    ds = xr.open_dataset(nc_path, decode_times=True)
    if "chl" not in ds.data_vars and "chlor_a" in ds.data_vars:
        ds = ds.rename({"chlor_a": "chl"})
    chl = ds["chl"]
    lat = ds.lat.values
    lon = ds.lon.values

    if mask_path.exists():
        with xr.open_dataset(mask_path) as mds:
            mask = mds["mask"].values.astype(bool)
        print(f"  mask active pixels: {int(mask.sum())}")
        chl = chl.where(mask)
    else:
        print(f"  Warning: mask {mask_path} not found; using full domain.")
        mask = None

    return chl, lat, lon, mask


def run_product(chl: xr.DataArray, lat: np.ndarray, lon: np.ndarray,
                name: str) -> pd.DataFrame:
    print(f"\n--- Running metrics for {name} ---")
    df_peak = annual_peak_metrics(chl)
    df_peak.to_csv(RESULTS_DIR / f"{name}_monthly_annual_peaks.csv", index=False)

    df = compute_annual_metrics(chl, lat, lon, mask=None, thresholds=[85, 90, 95, 99],
                                definition="pooled")
    df.to_csv(RESULTS_DIR / f"{name}_monthly_patch_metrics.csv", index=False)

    metrics = [f"{m}_{p}" for m in ["area_km2", "n_patches", "largest_patch_area", "mean_chl"]
               for p in [85, 90, 95, 99]]
    df_trends = trend_summary_table(df, "year", metrics)
    df_trends.to_csv(RESULTS_DIR / f"{name}_monthly_trends.csv", index=False)

    print(f"  Years: {df.year.min()}–{df.year.max()}")
    print(f"  Saved patch metrics and trends for {name}")
    return df


def plot_overlay(df_mod: pd.DataFrame, df_esa: pd.DataFrame, metric: str,
                 ylabel: str, savepath: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.plot(df_mod["year"], df_mod[metric], "o-", label="MODIS-Aqua", ms=3)
    ax.plot(df_esa["year"], df_esa[metric], "s-", label="ESA-CCI", ms=3)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Year")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(x: pd.Series, y: pd.Series, name: str, savepath: Path) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    ax.scatter(valid["x"], valid["y"], edgecolor="k", facecolor="steelblue", s=40, alpha=0.7)
    # 1:1 line
    lim = [valid.min().min(), valid.max().max()]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("MODIS-Aqua")
    ax.set_ylabel("ESA-CCI")
    ax.set_title(name)
    ax.grid(alpha=0.3)
    # Pearson r in corner
    if len(valid) > 2:
        r, _ = stats.pearsonr(valid["x"], valid["y"])
        ax.text(0.05, 0.95, f"r = {r:.2f}\nn = {len(valid)}", transform=ax.transAxes,
                va="top", ha="left", fontsize=8, bbox=dict(boxstyle="round", facecolor="w", alpha=0.7))
    plt.tight_layout()
    plt.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    t0 = time.time()

    chl_mod, lat_mod, lon_mod, _ = load_product_monthly(
        MODIS_MONTHLY_FILE,
        RESULTS_DIR / "p85_mask_modis_grid.nc",
        "modis",
    )
    chl_esa, lat_esa, lon_esa, _ = load_product_monthly(
        ESA_FILE,
        RESULTS_DIR / "p85_mask_esa_grid.nc",
        "esa",
    )

    df_mod = run_product(chl_mod, lat_mod, lon_mod, "modis")
    df_esa = run_product(chl_esa, lat_esa, lon_esa, "esa")

    # Restrict to common years
    common_years = sorted(set(df_mod["year"]) & set(df_esa["year"]))
    df_mod_c = df_mod[df_mod["year"].isin(common_years)].set_index("year")
    df_esa_c = df_esa[df_esa["year"].isin(common_years)].set_index("year")
    print(f"\nCommon period: {min(common_years)}–{max(common_years)} ({len(common_years)} years)")

    # Comparison table
    metric_cols = [f"{m}_{p}" for m in ["area_km2", "n_patches", "largest_patch_area", "mean_chl"]
                   for p in [85, 90, 95, 99]]
    comparison_rows = []
    for col in metric_cols:
        comp = compare_series(df_mod_c[col], df_esa_c[col], name=col)
        comparison_rows.append(comp)

    # Peak intensity comparison
    df_peak_mod = pd.read_csv(RESULTS_DIR / "modis_monthly_annual_peaks.csv").set_index("year")
    df_peak_esa = pd.read_csv(RESULTS_DIR / "esa_monthly_annual_peaks.csv").set_index("year")
    common_peak = sorted(set(df_peak_mod.index) & set(df_peak_esa.index))
    comp_peak = compare_series(df_peak_mod.loc[common_peak, "chl_peak"],
                               df_peak_esa.loc[common_peak, "chl_peak"], name="chl_peak")
    comparison_rows.append(comp_peak)

    df_comp = pd.DataFrame(comparison_rows)
    df_comp.to_csv(RESULTS_DIR / "modis_vs_esa_comparison.csv", index=False)
    print("\n=== MODIS-Aqua vs ESA-CCI comparison ===")
    print(df_comp.to_string(index=False))

    # Figures
    print("\nPlotting comparisons ...")
    labels = {
        "area_km2": "Area above threshold (km²)",
        "n_patches": "No. of patches",
        "largest_patch_area": "Largest patch area (km²)",
        "mean_chl": "Mean Chl-a in patch (mg m⁻³)",
    }
    for p in [85, 90, 95, 99]:
        for base, ylab in labels.items():
            col = f"{base}_{p}"
            plot_overlay(df_mod_c.reset_index(), df_esa_c.reset_index(), col, ylab,
                         FIGURES_DIR / f"modis_vs_esa_{base}_p{p}.png")
            plot_scatter(df_mod_c[col], df_esa_c[col], f"{col} (MODIS vs ESA)",
                         FIGURES_DIR / f"modis_vs_esa_scatter_{base}_p{p}.png")

    # Peak intensity overlay + scatter
    df_peak_mod_c = df_peak_mod.loc[common_peak].reset_index()
    df_peak_esa_c = df_peak_esa.loc[common_peak].reset_index()
    plot_overlay(df_peak_mod_c, df_peak_esa_c, "chl_peak", "Annual P99 peak Chl-a (mg m⁻³)",
                 FIGURES_DIR / "modis_vs_esa_peak_intensity.png")
    plot_scatter(df_peak_mod_c.set_index("year")["chl_peak"],
                 df_peak_esa_c.set_index("year")["chl_peak"],
                 "Annual P99 peak Chl-a", FIGURES_DIR / "modis_vs_esa_scatter_peak.png")

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
