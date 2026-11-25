#!/usr/bin/env python
"""
03_benchmark_threshold_definitions.py

Benchmark two conceptual definitions of the "85 % threshold" on the
MODIS-Aqua 8-day Canary record:

A) Relative-to-annual-peak:
       threshold(y) = 0.85 * max(annual_mean_chl(y))

B) Percentile-based:
       B1) pooled over the domain:  threshold(y) = P85(annual_mean_chl(y))
       B2) per-pixel climatology:   threshold(x,y) = P85(chl(x,y,t) over t)

The script reports the inter-annual stability (CV, SD, range) of the
threshold value and of the derived patch-area time series, so that the
manuscript can choose the more reproducible definition.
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
    ensure_dirs,
)
from src.statistics.peaks import annual_peak_metrics


def stability_metrics(df: pd.DataFrame, value_col: str, name: str) -> dict:
    vals = df[value_col].dropna()
    return {
        "definition": name,
        "metric": value_col,
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "cv": float(vals.std() / vals.mean()) if vals.mean() != 0 else np.nan,
        "min": float(vals.min()),
        "max": float(vals.max()),
        "range": float(vals.max() - vals.min()),
        "n": int(vals.size),
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()

    ds = load_modis_canary(MODIS_FILE, chunks={"time": -1, "row": -1, "col": -1})
    chl = ds["chl"]
    lat = ds.lat.values
    lon = ds.lon.values

    # Load P85 mask from 02_define_spatial_domain.py
    mask_file = RESULTS_DIR / "p85_mask_modis_grid.nc"
    if mask_file.exists():
        with xr.open_dataset(mask_file) as mds:
            mask = mds["mask"].values.astype(bool)
            p85_global = float(mds["p85_threshold"].values)
    else:
        print(f"Mask file {mask_file} not found; using full CaCLME bbox.")
        mask = None
        p85_global = np.nan

    print("Definition A: relative to annual peak")
    df_A = compute_annual_metrics(chl, lat, lon, mask=mask, thresholds=[85],
                                  definition="relative_peak")
    df_A.to_csv(RESULTS_DIR / "threshold_definition_A.csv", index=False)

    print("Definition B1: pooled percentile")
    df_B1 = compute_annual_metrics(chl, lat, lon, mask=mask, thresholds=[85],
                                   definition="pooled")
    df_B1.to_csv(RESULTS_DIR / "threshold_definition_B_pooled.csv", index=False)

    print("Definition B2: per-pixel climatological percentile")
    df_B2 = compute_annual_metrics(chl, lat, lon, mask=mask, thresholds=[85],
                                   definition="pixel_climatology")
    df_B2.to_csv(RESULTS_DIR / "threshold_definition_B_pixel.csv", index=False)

    # Annual peak intensity (common to all)
    chl_masked = chl.where(mask) if mask is not None else chl
    df_peak = annual_peak_metrics(chl_masked)
    df_peak.to_csv(RESULTS_DIR / "threshold_definition_peak_intensity.csv", index=False)

    # Stability summary
    rows = []
    for df, label in [(df_A, "A_relative_peak"), (df_B1, "B1_pooled"), (df_B2, "B2_pixel_clim")]:
        rows.append(stability_metrics(df, "threshold_85", label + "_threshold"))
        rows.append(stability_metrics(df, "area_km2_85", label + "_area"))
    stab = pd.DataFrame(rows)
    stab.to_csv(RESULTS_DIR / "threshold_definition_stability.csv", index=False)
    print("\n=== Stability summary ===")
    print(stab.to_string(index=False))

    # Figure: threshold and area time series for A vs B1 vs B2
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
    axes[0].plot(df_A["year"], df_A["threshold_85"], "o-", label="A: 0.85×annual peak", ms=3)
    axes[0].plot(df_B1["year"], df_B1["threshold_85"], "s-", label="B1: P85 pooled", ms=3)
    axes[0].plot(df_B2["year"], df_B2["threshold_85"], "^-", label="B2: P85 per-pixel clim.", ms=3)
    axes[0].set_ylabel("Threshold (mg m⁻³)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("85 % threshold definitions")
    axes[0].grid(alpha=0.3)

    axes[1].plot(df_A["year"], df_A["area_km2_85"], "o-", label="A", ms=3)
    axes[1].plot(df_B1["year"], df_B1["area_km2_85"], "s-", label="B1", ms=3)
    axes[1].plot(df_B2["year"], df_B2["area_km2_85"], "^-", label="B2", ms=3)
    axes[1].set_ylabel("Area above threshold (km²)")
    axes[1].set_xlabel("Year")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "threshold_definitions_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {FIGURES_DIR / 'threshold_definitions_comparison.png'}")

    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
