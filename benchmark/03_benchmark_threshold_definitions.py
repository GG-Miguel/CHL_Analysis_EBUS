#!/usr/bin/env python
"""
03_benchmark_threshold_definitions.py

Benchmark conceptual definitions of the "85 % threshold" on the
MODIS-Aqua 8-day Canary record:

B0) Fixed climatological threshold:
       threshold = P85(long-term mean chl), one value for the whole record;
       the area above it is free to change from year to year.

A) Relative-to-annual-peak:
       threshold(y) = 0.85 * max(annual_mean_chl(y))

B) Percentile-based:
       B1) pooled over the domain:  threshold(y) = P85(annual_mean_chl(y))
       B2) per-pixel climatology:   threshold(x,y) = P85(chl(x,y,t) over t)

The script reports the inter-annual stability (CV, SD, range) of the
threshold value and of the derived patch-area time series, plus Theil–Sen /
Mann–Kendall trends of the patch metrics.  Note that B1 selects ~15 % of the
domain every year by construction, so its area CV is low by design and its
area trend is ~0; B0 is the definition that can detect expansion/contraction.

Domain (env BENCHMARK_DOMAIN):
    "mask" (default) — P85 active-domain mask from 02_define_spatial_domain.py
    "full"           — all valid pixels of the CaCLME field (as notebook 03)
Outputs for "full" carry the suffix ``_full``.
"""
from __future__ import annotations

import os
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
from src.statistics.significance import theil_sen_with_ci, mann_kendall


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

    domain = os.environ.get("BENCHMARK_DOMAIN", "mask")
    suffix = "" if domain == "mask" else f"_{domain}"

    # The domain is set explicitly below, so do not apply the config P85 mask on load
    # (the valid-pixel mask is still applied by load_chlorophyll_dataset).
    ds = load_modis_canary(MODIS_FILE, chunks={"time": -1, "row": -1, "col": -1},
                           apply_mask=False)
    chl = ds["chl"]
    lat = ds.lat.values
    lon = ds.lon.values

    if domain == "mask":
        mask_file = RESULTS_DIR / "p85_mask_modis_grid.nc"
        if mask_file.exists():
            with xr.open_dataset(mask_file) as mds:
                mask = mds["mask"].values.astype(bool)
        else:
            print(f"Mask file {mask_file} not found; using full CaCLME bbox.")
            mask = None
    elif domain == "full":
        mask = None
    else:
        raise ValueError(f"Unknown BENCHMARK_DOMAIN={domain!r}")
    print(f"Domain: {domain}")

    definitions = [
        ("B0_fixed_clim", "B0: fixed P85 of long-term mean", "fixed_climatology", "threshold_definition_B0_fixed"),
        ("A_relative_peak", "A: 0.85×annual peak", "relative_peak", "threshold_definition_A"),
        ("B1_pooled", "B1: P85 pooled per year", "pooled", "threshold_definition_B_pooled"),
        ("B2_pixel_clim", "B2: P85 per-pixel clim.", "pixel_climatology", "threshold_definition_B_pixel"),
    ]
    dfs = {}
    for label, _, definition, fname in definitions:
        print(f"Definition {label}")
        df = compute_annual_metrics(chl, lat, lon, mask=mask, thresholds=[85],
                                    definition=definition)
        df.to_csv(RESULTS_DIR / f"{fname}{suffix}.csv", index=False)
        dfs[label] = df

    # Annual peak intensity (common to all)
    chl_masked = chl.where(mask) if mask is not None else chl
    df_peak = annual_peak_metrics(chl_masked)
    df_peak.to_csv(RESULTS_DIR / f"threshold_definition_peak_intensity{suffix}.csv", index=False)

    # Stability summary
    rows = []
    for label, *_ in definitions:
        rows.append(stability_metrics(dfs[label], "threshold_85", label + "_threshold"))
        rows.append(stability_metrics(dfs[label], "area_km2_85", label + "_area"))
    stab = pd.DataFrame(rows)
    stab.to_csv(RESULTS_DIR / f"threshold_definition_stability{suffix}.csv", index=False)
    print("\n=== Stability summary ===")
    print(stab.to_string(index=False))

    # Trends of the patch metrics (what each definition can detect)
    trows = []
    for label, *_ in definitions:
        df = dfs[label].sort_values("year")
        for metric in ["threshold_85", "area_km2_85", "mean_chl_85",
                       "n_patches_85", "largest_patch_area_85"]:
            if metric not in df or not np.nanmax(np.abs(df[metric].values)) > 0:
                continue
            y = df[metric].values.astype(float)
            x = df["year"].values.astype(float)
            ok = np.isfinite(y)
            if ok.sum() < 4:
                continue
            ts = theil_sen_with_ci(y[ok], x=x[ok])
            mk = mann_kendall(y[ok], x=x[ok])
            trows.append({
                "definition": label, "metric": metric, "n": int(ok.sum()),
                "mean": float(np.mean(y[ok])),
                "slope_per_decade": ts["slope_per_decade"],
                "slope_pct_per_decade": ts["slope_pct_per_decade"],
                "mk_p": mk["p_value"],
            })
    trends = pd.DataFrame(trows)
    trends.to_csv(RESULTS_DIR / f"threshold_definition_trends{suffix}.csv", index=False)
    print("\n=== Trends (per decade) ===")
    print(trends.to_string(index=False))

    # Figure: threshold and area time series
    markers = {"B0_fixed_clim": "D-", "A_relative_peak": "o-", "B1_pooled": "s-", "B2_pixel_clim": "^-"}
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True)
    for label, legend, *_ in definitions:
        df = dfs[label]
        axes[0].plot(df["year"], df["threshold_85"], markers[label], label=legend, ms=3)
        axes[1].plot(df["year"], df["area_km2_85"], markers[label], label=label.split("_")[0], ms=3)
    axes[0].set_ylabel("Threshold (mg m⁻³)")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_title(f"85 % threshold definitions (domain: {domain})")
    axes[0].grid(alpha=0.3)
    axes[1].set_ylabel("Area above threshold (km²)")
    axes[1].set_xlabel("Year")
    axes[1].legend(frameon=False, fontsize=7)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out = FIGURES_DIR / f"threshold_definitions_comparison{suffix}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out}")

    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
