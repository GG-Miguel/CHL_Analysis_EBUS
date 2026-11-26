"""
# 07 — ESA-CCI v6.0 Validation Run

Runs the same core diagnostics used for MODIS-Aqua on the monthly
ESA-CCI v6.0 merged product, applies the P85 active-domain mask, and
produces a side-by-side comparison with the MODIS-Aqua results.

Controlled by environment variable ``RUN_ESA_CCI=1`` in ``run_all.py``.
"""

import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from src.visualization.style import set_nature_style
set_nature_style()
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage import measure

from src.utils.config import (
    R_EARTH_KM,
    ESA_CCI_FILE,
    ESA_CCI_PRODUCT_NAME,
    ESA_CCI_DIR,
    P85_MASK_ESA_FILE,
    THRESHOLD_PCTS,
)
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.preprocessing.masks import compute_pixel_area_2d
from src.preprocessing.thresholds import fixed_climatological_thresholds
from src.statistics.peaks import annual_peak_metrics
from src.statistics.significance import (
    mann_kendall,
    theil_sen_with_ci,
    circular_doy_trend,
    p_value_to_stars,
    bootstrap_patch_metrics,
)

FILEPATH = ESA_CCI_DIR / ESA_CCI_FILE
OUT_PREFIX = "esa_cci"

# ---------------------------------------------------------------------------
# Load data on the FULL valid field (no P85 mask), same domain as notebook 03
# ---------------------------------------------------------------------------
ds = load_chlorophyll_dataset(FILEPATH, apply_mask=False)
chl = ds["chl"]
lat = ds.lat.values
lon = ds.lon.values
lat_2d = lat[:, np.newaxis] * np.ones_like(lon)

print(f"ESA-CCI loaded: {chl.shape}")
print(f"Time range: {chl.time.values[0]} to {chl.time.values[-1]}")

# ---------------------------------------------------------------------------
# Annual peaks
# ---------------------------------------------------------------------------
df_peaks = annual_peak_metrics(chl)
df_peaks["time_of_peak"] = pd.to_datetime(df_peaks["time_of_peak"])
df_peaks["peak_doy"] = df_peaks["time_of_peak"].dt.dayofyear

years_arr = df_peaks["year"].astype(float).values
ts_peak = theil_sen_with_ci(df_peaks["chl_peak"], x=years_arr)
mk_peak = mann_kendall(df_peaks["chl_peak"], x=years_arr)
circ_peak = circular_doy_trend(df_peaks["peak_doy"], x=years_arr)

print("\n=== ESA-CCI chl_peak trend (per decade) ===")
print(f"  Theil–Sen slope: {ts_peak['slope_per_decade']:.4f} mg/m³/decade")
print(f"  Mann–Kendall: τ={mk_peak['tau']:.3f}, p={mk_peak['p_value']:.4g} ({p_value_to_stars(mk_peak['p_value'])})")

df_peaks.to_csv(f"results/{OUT_PREFIX}_annual_peaks.csv", index=False)
print(f"Saved: results/{OUT_PREFIX}_annual_peaks.csv")

# ---------------------------------------------------------------------------
# Multi-threshold patch metrics (pooled percentile per year)
# ---------------------------------------------------------------------------
# Cell areas from the actual per-row lon spacing (MODIS is an equal-area bin grid)
pixel_area = compute_pixel_area_2d(lat, lon)

years = np.unique(chl.time.dt.year.values)
# B0: fixed thresholds from the ESA-CCI long-term mean (same definition as notebook 03)
FIXED_THR = fixed_climatological_thresholds(chl, THRESHOLD_PCTS)
print("ESA-CCI fixed (B0) thresholds:", {p: round(t, 3) for p, t in FIXED_THR.items()})
records = []
THRESHOLD_COLORS = {85: "#e8c848", 90: "#c8a830", 95: "#e88a2a", 97.5: "#e85a2a", 99: "#d62728"}

for y in years:
    yearly = chl.sel(time=str(y))
    vals = yearly.values
    if np.all(np.isnan(vals)):
        continue
    chl_ann = np.nanmean(vals, axis=0)
    ann_valid = chl_ann[~np.isnan(chl_ann)]
    if len(ann_valid) == 0:
        continue

    row = {"year": y}
    for p in THRESHOLD_PCTS:
        t = FIXED_THR[p]
        mask = (chl_ann >= t) & (~np.isnan(chl_ann))
        area = float(np.nansum(pixel_area * mask))

        if area == 0:
            row[f"threshold_p{p}"] = t
            row[f"area_km2_p{p}"] = 0
            row[f"mean_chl_p{p}"] = np.nan
            row[f"n_patches_p{p}"] = 0
            row[f"largest_patch_p{p}"] = 0
            for k in ("lo", "hi"):
                row[f"area_km2_p{p}_{k}"] = 0
                row[f"mean_chl_p{p}_{k}"] = np.nan
                row[f"threshold_p{p}_{k}"] = t
            continue

        mean_chl = float(np.nanmean(chl_ann[mask]))
        labeled, n_labels = measure.label(mask.astype(int), connectivity=1, return_num=True)
        patch_areas = [float(np.nansum(pixel_area[labeled == i])) for i in range(1, n_labels + 1)]
        largest = max(patch_areas) if patch_areas else 0

        row[f"threshold_p{p}"] = t
        row[f"area_km2_p{p}"] = area
        row[f"mean_chl_p{p}"] = mean_chl
        row[f"n_patches_p{p}"] = n_labels
        row[f"largest_patch_p{p}"] = largest

        boot = bootstrap_patch_metrics(chl_ann, pixel_area, percentile=p, n_boot=200, seed=0, threshold=t)
        row[f"threshold_p{p}_lo"] = boot["threshold"]["lo"]
        row[f"threshold_p{p}_hi"] = boot["threshold"]["hi"]
        row[f"area_km2_p{p}_lo"] = boot["area_km2"]["lo"]
        row[f"area_km2_p{p}_hi"] = boot["area_km2"]["hi"]
        row[f"mean_chl_p{p}_lo"] = boot["mean_chl"]["lo"]
        row[f"mean_chl_p{p}_hi"] = boot["mean_chl"]["hi"]

    records.append(row)

df_patch = pd.DataFrame(records)
df_patch.to_csv(f"results/{OUT_PREFIX}_patch_metrics.csv", index=False)
print(f"Saved: results/{OUT_PREFIX}_patch_metrics.csv")

# ---------------------------------------------------------------------------
# Seasonal cycle (monthly)
# ---------------------------------------------------------------------------
chl_monthly = chl.resample(time="M").mean(skipna=True)
monthly_clim = chl_monthly.groupby("time.month").mean("time", skipna=True)
spatial_monthly_clim = monthly_clim.mean(dim=["lat", "lon"], skipna=True)
amplitude = float(spatial_monthly_clim.max().values - spatial_monthly_clim.min().values)

year_rows = []
for y in years:
    ycl = chl.sel(time=str(y))
    clim = ycl.resample(time="M").mean(skipna=True).groupby("time.month").mean("time", skipna=True)
    smean = clim.mean(dim=["lat", "lon"], skipna=True)
    amp = float(smean.max().values - smean.min().values)
    p_doy = int((int(smean.month.values[np.nanargmax(smean.values)]) - 1) * 30.5 + 15)
    year_rows.append({"year": int(y), "amplitude_mgm3": amp, "peak_doy": p_doy})
df_seas = pd.DataFrame(year_rows)

years_arr = df_seas["year"].astype(float).values
ts_amp = theil_sen_with_ci(df_seas["amplitude_mgm3"], x=years_arr)
mk_amp = mann_kendall(df_seas["amplitude_mgm3"], x=years_arr)
circ_seas = circular_doy_trend(df_seas["peak_doy"], x=years_arr)

df_seas.to_csv(f"results/{OUT_PREFIX}_seasonal_per_year.csv", index=False)
pd.DataFrame([{
    "metric": "seasonal_amplitude_mgm3",
    "slope": ts_amp["slope_per_decade"],
    "slope_per_year": ts_amp["slope"],
    "intercept": ts_amp["intercept_at_x0"],
    "slope_lo": ts_amp["slope_lo_per_decade"],
    "slope_hi": ts_amp["slope_hi_per_decade"],
    "slope_pct_per_decade": ts_amp["slope_pct_per_decade"],
    "mk_tau": mk_amp["tau"],
    "mk_p": mk_amp["p_value"],
    "mk_trend": mk_amp["trend"],
    "stars": p_value_to_stars(mk_amp["p_value"]),
    "n": ts_amp["n"],
}, {
    "metric": "per_year_peak_doy",
    "slope": circ_seas["drift_doy_per_decade"],
    "slope_per_year": circ_seas["drift_doy_per_year"],
    "intercept": np.nan,
    "slope_lo": np.nan,
    "slope_hi": np.nan,
    "slope_pct_per_decade": np.nan,
    "mk_tau": np.nan,
    "mk_p": circ_seas["rayleigh_p"],
    "mk_trend": "circular (Rayleigh)",
    "stars": p_value_to_stars(circ_seas["rayleigh_p"]),
    "n": circ_seas["n"],
}]).to_csv(f"results/{OUT_PREFIX}_seasonal_trend.csv", index=False)
print(f"Saved: results/{OUT_PREFIX}_seasonal_per_year.csv")
print(f"Saved: results/{OUT_PREFIX}_seasonal_trend.csv")

# ---------------------------------------------------------------------------
# Trends table for patch metrics
# ---------------------------------------------------------------------------
METRICS_BASE = ["area_km2", "mean_chl", "n_patches", "largest_patch"]
rows = []
for m in METRICS_BASE:
    for p in THRESHOLD_PCTS:
        col = f"{m}_p{p}"
        if col not in df_patch.columns:
            continue
        y = df_patch["year"].astype(float).values
        ts = theil_sen_with_ci(df_patch[col], x=y)
        mk = mann_kendall(df_patch[col], x=y)
        rows.append({
            "metric": col,
            "slope": ts["slope_per_decade"],
            "slope_per_year": ts["slope"],
            "intercept": ts["intercept_at_x0"],
            "slope_lo": ts["slope_lo_per_decade"],
            "slope_hi": ts["slope_hi_per_decade"],
            "slope_pct_per_decade": ts["slope_pct_per_decade"],
            "mk_tau": mk["tau"],
            "mk_p": mk["p_value"],
            "mk_trend": mk["trend"],
            "stars": p_value_to_stars(mk["p_value"]),
            "n": ts["n"],
        })
df_trends = pd.DataFrame(rows)
df_trends.to_csv(f"results/{OUT_PREFIX}_trends.csv", index=False)
print(f"Saved: results/{OUT_PREFIX}_trends.csv")

# ---------------------------------------------------------------------------
# Comparison figure: MODIS-Aqua vs ESA-CCI key metrics
# ---------------------------------------------------------------------------
df_modis = pd.read_csv("results/threshold_area_metrics.csv")

fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.5), sharex=True)
axes = axes.flatten()

plot_specs = [
    ("chl_peak", "results/annual_peaks.csv", "esa_cci_annual_peaks.csv", "Annual P99 peak Chl-a (mg m⁻³)"),
    ("area_km2_p99", "results/threshold_area_metrics.csv", "esa_cci_patch_metrics.csv", "P99 area (km²)"),
    ("n_patches_p99", "results/threshold_area_metrics.csv", "esa_cci_patch_metrics.csv", "P99 patch count"),
    ("largest_patch_p99", "results/threshold_area_metrics.csv", "esa_cci_patch_metrics.csv", "P99 largest patch (km²)"),
]

for ax, (col, modis_file, esa_file, ylabel) in zip(axes, plot_specs):
    dm = pd.read_csv(modis_file)
    de = pd.read_csv(f"results/{esa_file}")
    common_years = np.intersect1d(dm["year"].values, de["year"].values)
    dm = dm[dm["year"].isin(common_years)].sort_values("year")
    de = de[de["year"].isin(common_years)].sort_values("year")

    ax.plot(dm["year"], dm[col], "o-", linewidth=0.5, color="#3b6992",
            markerfacecolor="white", markeredgewidth=0.4, markeredgecolor="#3b6992",
            markersize=3, label="MODIS-Aqua 8-day")
    ax.plot(de["year"], de[col], "s-", linewidth=0.5, color="#d55e00",
            markerfacecolor="white", markeredgewidth=0.4, markeredgecolor="#d55e00",
            markersize=3, label="ESA-CCI v6.0 monthly")
    ax.set_ylabel(ylabel, fontsize=6)
    ax.tick_params(labelsize=5)
    ax.legend(frameon=False, fontsize=5, loc="upper left")

axes[-2].set_xlabel("Year", fontsize=6)
axes[-1].set_xlabel("Year", fontsize=6)
fig.suptitle("MODIS-Aqua vs ESA-CCI v6.0 — P99 metrics", fontsize=7)
plt.tight_layout()
plt.savefig("figures/comparison/modis_vs_esa_cci_p99_timeseries.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: figures/comparison/modis_vs_esa_cci_p99_timeseries.png")

print("Step 7 (ESA-CCI validation) complete.")
