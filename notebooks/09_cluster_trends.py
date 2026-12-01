"""
# 09 — Per-Cluster Background/Peak Trend Analysis (Temporal Detrending)

Clusters are loaded from notebook 08 (results/08_cluster_labels_P{pct}.npz);
run 08 first. Select the threshold with CHL_PERCENTILE (default 97.5).
Trend p-values are FDR-corrected (Benjamini-Hochberg) within each percentile.

For each seasonal-cycle cluster, build the cluster-mean monthly series and
compute per complete year (all 12 months present):
- Background: mean of the 3 lowest monthly values (off-season baseline)
- Peak: annual maximum of the monthly series
- Seasonal amplitude: peak - background (peak-to-baseline range)
- Annual mean (reported, not trend-tested)

The earlier definition (annual mean of the STL deseasonalised series,
trend + residual) is NOT a baseline: the STL seasonal component averages to ~0
over a year, so it equals the annual mean Chl. STL is still computed and
plotted to show the trend / seasonal / residual structure.

Compute trends on the background to assess whether baseline productivity
is changing independent of the seasonal upwelling signal.

This approach is scientifically more meaningful than the spatial threshold
method because it directly separates temporal signals rather than conflating
spatial heterogeneity with temporal variability.
"""

import os
import time
import warnings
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
from statsmodels.tsa.seasonal import STL

from src.utils.config import DATA_DIR, MODISA_FILE, R_EARTH_KM
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.preprocessing.masks import compute_pixel_area_2d
from src.statistics.background import annual_baseline_metrics
from src.statistics.significance import theil_sen_with_ci, mann_kendall, p_value_to_stars, fdr_bh
from src.visualization.cluster_plots import (
    plot_cluster_trend_map,
    CLUSTER_COLORS,
)

FILEPATH = DATA_DIR / MODISA_FILE
# Percentiles must be computed over the FULL field (all valid pixels in the
# CaCLME bbox), not over the P85 active-domain mask: with the mask applied,
# "P90" would be the top 10% of the top 15% (= top 1.5% of the field).
# Every pixel >= full-field P85 already lies inside the mask, so nothing is lost.
ds = load_chlorophyll_dataset(FILEPATH, apply_mask=False)
chl = ds["chl"]
lat = ds.lat.values
lon = ds.lon.values
lat_2d = lat[:, np.newaxis] * np.ones_like(lon)

# Override with the CHL_PERCENTILE environment variable, e.g. CHL_PERCENTILE=90
_pct = float(os.environ.get("CHL_PERCENTILE", 97.5))
PERCENTILE = int(_pct) if _pct.is_integer() else _pct
Path(f"figures/P{PERCENTILE}").mkdir(parents=True, exist_ok=True)
LABELS_PATH = Path(f"results/08_cluster_labels_P{PERCENTILE}.npz")

# Background = mean of the BACKGROUND_N_LOW lowest monthly values of each year;
# only years with MIN_MONTHS_PER_YEAR valid months are used (drops the partial
# years 2002 and 2025, which miss part of the seasonal cycle)
BACKGROUND_N_LOW = 3
MIN_MONTHS_PER_YEAR = 12

# Cell areas from the actual per-row lon spacing (MODIS is an equal-area bin grid)
pixel_area = compute_pixel_area_2d(lat, lon)

years = np.unique(chl.time.dt.year.values)

print(f"Data shape: {chl.shape}")
print(f"Percentile: P{PERCENTILE}")
print(f"Years: {years[0]}–{years[-1]}")

# ---------------------------------------------------------------------------
# Load the seasonal-cycle clusters computed by notebook 08 (single source of
# truth for clustering; maps and mean-cycle figures live in figures/P{pct}/08_*)
# ---------------------------------------------------------------------------
if not LABELS_PATH.exists():
    raise FileNotFoundError(
        f"{LABELS_PATH} not found: run notebooks/08_seasonal_clustering.py first"
    )
print(f"\n--- Loading clusters from {LABELS_PATH} ---")
_labels = np.load(LABELS_PATH)
hdbscan_labels = _labels["hdbscan_labels"]
kmeans_labels = _labels["kmeans_labels"]
lat_sel = _labels["lat_sel"]
lon_sel = _labels["lon_sel"]
ys_idx = _labels["ys_idx"]
xs_idx = _labels["xs_idx"]
periods = _labels["periods"]

# The stored pixel indices must address this dataset's grid
# (lat is 1-D per row; lon may be 1-D or 2-D (row, col) as in the MODIS file)
lon_2d = lon if lon.ndim == 2 else np.broadcast_to(lon, lat_2d.shape)
if ys_idx.max() >= lat_2d.shape[0] or xs_idx.max() >= lat_2d.shape[1] or not (
    np.allclose(lat_2d[ys_idx, xs_idx], lat_sel) and np.allclose(lon_2d[ys_idx, xs_idx], lon_sel)
):
    raise ValueError(f"{LABELS_PATH} does not match the grid of {FILEPATH.name}")

n_hdbscan = len(np.unique(hdbscan_labels[hdbscan_labels >= 0]))
n_noise = np.sum(hdbscan_labels < 0)
print(f"Pixels: {len(lat_sel)}")
print(f"HDBSCAN-PCA clusters: {n_hdbscan}, noise: {n_noise} ({100*n_noise/len(lat_sel):.1f}%)")
print(f"K-means clusters: {len(np.unique(kmeans_labels[kmeans_labels >= 0]))}")


def compute_cluster_temporal_background(
    chl_da, cluster_labels, lat_sel, lon_sel, ys_idx, xs_idx, periods,
):
    """
    For each cluster, construct the mean monthly time series, compute the
    annual baseline metrics (see annual_baseline_metrics) and apply STL
    decomposition for the diagnostic figure.
    
    Returns:
        metrics_df: DataFrame with annual background (mean of the
            BACKGROUND_N_LOW lowest months), seasonal amplitude (peak - background),
            peak and annual mean, complete years only
        decomposition_results: dict with STL components for each cluster
    """
    unique_clusters = np.unique(cluster_labels)
    unique_clusters = unique_clusters[unique_clusters >= 0]
    
    # Time dimension
    n_time = chl_da.sizes["time"]
    time_coords = chl_da.time.values
    
    metrics_records = []
    decomposition_results = {}
    
    for cl in unique_clusters:
        mask_cl = cluster_labels == cl
        cl_ys = ys_idx[mask_cl]
        cl_xs = xs_idx[mask_cl]
        n_pixels = len(cl_ys)
        
        if n_pixels == 0:
            print(f"  Cluster {cl}: no pixels, skipping")
            continue
        
        print(f"  Cluster {cl}: {n_pixels} pixels")
        
        # Construct cluster time series (spatial mean of all cluster pixels)
        # Extract all pixels for this cluster across all time
        cl_chl = chl_da.values[:, cl_ys, cl_xs]  # shape: (n_time, n_pixels)
        
        # Compute spatial mean at each time step (handling NaNs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cluster_ts = np.nanmean(cl_chl, axis=1)  # shape: (n_time,)
        
        # Check data quality
        n_valid = np.sum(~np.isnan(cluster_ts))
        if n_valid < n_time * 0.5:
            print(f"    Warning: only {n_valid}/{n_time} valid timesteps ({100*n_valid/n_time:.1f}%)")
        
        # Convert to pandas Series with DatetimeIndex for STL
        cluster_series = pd.Series(cluster_ts, index=pd.DatetimeIndex(time_coords))
        
        # Resample to monthly to reduce noise and handle gaps
        # (STL requires regular spacing, and 8-day data has some irregularity)
        cluster_monthly = cluster_series.resample("M").mean()
        
        # Remove NaNs (if any months have no valid data)
        cluster_monthly = cluster_monthly.dropna()
        
        if len(cluster_monthly) < 24:
            print(f"    Warning: only {len(cluster_monthly)} valid months, need at least 24 for STL")
            continue
        
        # Apply STL decomposition
        # period=12 for monthly data (12 months per year)
        try:
            stl = STL(cluster_monthly, period=12, robust=True)
            result = stl.fit()
            
            # Extract components
            trend = result.trend
            seasonal = result.seasonal
            resid = result.resid
            
            # Deseasonalised series (trend + residual); its annual mean equals the
            # annual mean Chl, so it is plotted for reference only
            deseasonal = trend + resid
            
            # Store decomposition results
            decomposition_results[cl] = {
                "time": cluster_monthly.index,
                "original": cluster_monthly.values,
                "trend": trend.values,
                "seasonal": seasonal.values,
                "residual": resid.values,
                "deseasonal": deseasonal.values,
            }
            
            # Annual metrics on complete years (baseline = lowest months)
            ann = annual_baseline_metrics(
                cluster_monthly, n_low=BACKGROUND_N_LOW, min_months=MIN_MONTHS_PER_YEAR
            )
            ann.insert(0, "cluster", int(cl))
            ann["n_pixels"] = n_pixels
            metrics_records.extend(ann.to_dict("records"))
            
        except Exception as e:
            print(f"    STL decomposition failed: {e}")
            continue
    
    metrics_df = pd.DataFrame(metrics_records)
    return metrics_df, decomposition_results


def compute_temporal_trends(metrics_df, method_name, cluster_labels, lat_sel, lon_sel):
    """
    Compute trends on background, seasonal amplitude, and peak metrics.
    """
    unique_clusters = sorted(metrics_df["cluster"].unique())
    trend_records = []
    
    for cl in unique_clusters:
        cl_df = metrics_df[metrics_df["cluster"] == cl].sort_values("year")
        if len(cl_df) < 4:
            print(f"  Cluster {cl}: only {len(cl_df)} years, need at least 4")
            continue
        
        cl_lat = lat_sel[cluster_labels == cl]
        cl_lon = lon_sel[cluster_labels == cl]
        
        # Compute trends on each metric
        for metric in ["background_mean", "seasonal_amplitude", "peak_mean"]:
            y = cl_df[metric].values
            x = cl_df["year"].astype(float).values
            
            # Remove NaNs
            valid = ~np.isnan(y)
            if valid.sum() < 4:
                print(f"    {metric}: only {valid.sum()} valid years")
                continue
            
            y_valid = y[valid]
            x_valid = x[valid]
            
            ts = theil_sen_with_ci(y_valid, x=x_valid)
            mk = mann_kendall(y_valid, x=x_valid)
            
            trend_records.append({
                "method": method_name,
                "cluster": int(cl),
                "metric": metric,
                "n_years": int(len(y_valid)),
                "center_lat": float(np.mean(cl_lat)),
                "center_lon": float(np.mean(cl_lon)),
                "slope_per_decade": ts["slope_per_decade"],
                "slope_lo_per_decade": ts["slope_lo_per_decade"],
                "slope_hi_per_decade": ts["slope_hi_per_decade"],
                "slope_pct_per_decade": ts["slope_pct_per_decade"],
                "intercept": ts["intercept"],
                "intercept_at_x0": ts["intercept_at_x0"],
                "mk_tau": mk["tau"],
                "mk_p": mk["p_value"],
                "mk_trend": mk["trend"],
                "stars": p_value_to_stars(mk["p_value"]),
            })
    
    return pd.DataFrame(trend_records)


# --- Compute temporal background for HDBSCAN ---
print("\n--- Computing temporal background (HDBSCAN-PCA) ---")
t0 = time.time()
if len(np.unique(hdbscan_labels[hdbscan_labels >= 0])) == 0:
    print("HDBSCAN-PCA found 0 clusters. Skipping temporal analysis.")
    hdbscan_metrics = pd.DataFrame()
    hdbscan_decomp = {}
else:
    hdbscan_metrics, hdbscan_decomp = compute_cluster_temporal_background(
        chl, hdbscan_labels, lat_sel, lon_sel, ys_idx, xs_idx, periods
    )
print(f"Done: {time.time() - t0:.1f}s")
print(f"Records: {len(hdbscan_metrics)}")
if len(hdbscan_metrics) > 0:
    hdbscan_metrics.to_csv(f"results/09_cluster_metrics_hdbscan_P{PERCENTILE}.csv", index=False)
    print(f"Saved: results/09_cluster_metrics_hdbscan_P{PERCENTILE}.csv")

# --- Compute temporal background for K-means ---
print("\n--- Computing temporal background (K-means) ---")
t0 = time.time()
kmeans_metrics, kmeans_decomp = compute_cluster_temporal_background(
    chl, kmeans_labels, lat_sel, lon_sel, ys_idx, xs_idx, periods
)
print(f"Done: {time.time() - t0:.1f}s")
print(f"Records: {len(kmeans_metrics)}")
if len(kmeans_metrics) > 0:
    kmeans_metrics.to_csv(f"results/09_cluster_metrics_kmeans_P{PERCENTILE}.csv", index=False)
    print(f"Saved: results/09_cluster_metrics_kmeans_P{PERCENTILE}.csv")

TREND_COLUMNS = ["method", "cluster", "metric", "n_years", "center_lat", "center_lon",
                 "slope_per_decade", "slope_lo_per_decade", "slope_hi_per_decade",
                 "slope_pct_per_decade", "intercept", "intercept_at_x0",
                 "mk_tau", "mk_p", "mk_q", "mk_trend", "stars", "fdr_stars"]

# --- Compute trends (HDBSCAN-PCA and K-means) ---
print("\n--- Trend analysis (HDBSCAN-PCA) ---")
if len(hdbscan_metrics) == 0:
    print("No metrics computed. Skipping trend analysis.")
    hdbscan_trends = pd.DataFrame(columns=TREND_COLUMNS)
else:
    hdbscan_trends = compute_temporal_trends(hdbscan_metrics, "HDBSCAN-PCA", hdbscan_labels, lat_sel, lon_sel)

print("\n--- Trend analysis (K-means) ---")
kmeans_trends = compute_temporal_trends(kmeans_metrics, "K-means", kmeans_labels, lat_sel, lon_sel)
hdbscan_trends = hdbscan_trends.reindex(columns=TREND_COLUMNS)
kmeans_trends = kmeans_trends.reindex(columns=TREND_COLUMNS)

# --- FDR (Benjamini-Hochberg) ---
# Family = every trend test of this percentile (both methods, all clusters,
# all metrics). For a correction across percentiles, pool the
# results/09_cluster_trends_*_P*.csv files and apply fdr_bh to mk_p again.
_all = pd.concat([hdbscan_trends, kmeans_trends], ignore_index=True)
_q = fdr_bh(_all["mk_p"].values) if len(_all) else np.array([])
n_h = len(hdbscan_trends)
for _df, _qq in [(hdbscan_trends, _q[:n_h]), (kmeans_trends, _q[n_h:])]:
    _df["mk_q"] = _qq
    _df["fdr_stars"] = [p_value_to_stars(q) for q in _qq]
print(f"\nFDR (BH) over {len(_all)} tests at P{PERCENTILE}: "
      f"{int(np.sum(_q < 0.05))} with q < 0.05 (vs {int(np.sum(_all['mk_p'] < 0.05))} with p < 0.05)")

for _name, _df in [("hdbscan", hdbscan_trends), ("kmeans", kmeans_trends)]:
    _df.to_csv(f"results/09_cluster_trends_{_name}_P{PERCENTILE}.csv", index=False)
    print(f"Saved: results/09_cluster_trends_{_name}_P{PERCENTILE}.csv")
    if len(_df) > 0:
        print(_df[["cluster", "metric", "slope_per_decade", "mk_p", "mk_q", "fdr_stars"]].to_string(index=False))

# --- Plotting functions ---
def plot_decomposition_components(
    decomp_dict, cluster_id, method_name, percentile, savepath=None
):
    """Plot STL decomposition components for a cluster."""
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 6), sharex=True)
    
    time_idx = decomp_dict["time"]
    
    # Original series
    axes[0].plot(time_idx, decomp_dict["original"], linewidth=0.8, color="#3b6992")
    axes[0].set_ylabel("Original Chl-a", fontsize=6)
    axes[0].set_title(f"{method_name} — Cluster {cluster_id} STL Decomposition (P{percentile})", fontsize=7)
    
    # Trend component
    axes[1].plot(time_idx, decomp_dict["trend"], linewidth=0.8, color="#d55e00")
    axes[1].set_ylabel("Trend", fontsize=6)
    
    # Seasonal component
    axes[2].plot(time_idx, decomp_dict["seasonal"], linewidth=0.8, color="#009e73")
    axes[2].set_ylabel("Seasonal", fontsize=6)
    
    # Deseasonalised series (trend + residual) -- NOT the background baseline
    axes[3].plot(time_idx, decomp_dict["deseasonal"], linewidth=0.8, color="#7f4f9a")
    axes[3].set_ylabel("Trend + resid", fontsize=6)
    axes[3].set_xlabel("Time", fontsize=6)
    
    for ax in axes:
        ax.tick_params(labelsize=5)
    
    plt.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
        print(f"Saved: {savepath}")
    plt.close(fig)


def plot_background_vs_seasonal_trends(
    metrics_df, trends_df, method_name, percentile
):
    """Plot background and seasonal amplitude trends for all clusters."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharex=True)
    
    unique_cls = sorted(metrics_df["cluster"].unique())
    
    # Left panel: Background trend
    for cl in unique_cls:
        cl_data = metrics_df[metrics_df["cluster"] == cl].sort_values("year")
        color = CLUSTER_COLORS[int(cl) % len(CLUSTER_COLORS)]
        axes[0].plot(
            cl_data["year"], cl_data["background_mean"],
            "o-", color=color, markersize=2.5, linewidth=0.5,
            markerfacecolor="white", markeredgewidth=0.4,
            markeredgecolor=color, label=f"C{cl}",
        )
        
        cl_trend = trends_df[(trends_df["cluster"] == cl) & (trends_df["metric"] == "background_mean")]
        if not cl_trend.empty:
            tr = cl_trend.iloc[0]
            trend_line = tr["intercept"] + tr["slope_per_decade"] / 10.0 * cl_data["year"].values
            axes[0].plot(cl_data["year"], trend_line, "--", color=color,
                        linewidth=0.4, alpha=0.6)
    
    axes[0].set_ylabel("Background Chl-a (mg m⁻³)\nmean of 3 lowest months", fontsize=6)
    axes[0].set_xlabel("Year", fontsize=6)
    axes[0].set_title(f"Background Trend (P{percentile})", fontsize=7)
    axes[0].legend(frameon=False, fontsize=5)
    axes[0].tick_params(labelsize=5)
    
    # Right panel: Seasonal amplitude trend
    for cl in unique_cls:
        cl_data = metrics_df[metrics_df["cluster"] == cl].sort_values("year")
        color = CLUSTER_COLORS[int(cl) % len(CLUSTER_COLORS)]
        axes[1].plot(
            cl_data["year"], cl_data["seasonal_amplitude"],
            "o-", color=color, markersize=2.5, linewidth=0.5,
            markerfacecolor="white", markeredgewidth=0.4,
            markeredgecolor=color, label=f"C{cl}",
        )
        
        cl_trend = trends_df[(trends_df["cluster"] == cl) & (trends_df["metric"] == "seasonal_amplitude")]
        if not cl_trend.empty:
            tr = cl_trend.iloc[0]
            trend_line = tr["intercept"] + tr["slope_per_decade"] / 10.0 * cl_data["year"].values
            axes[1].plot(cl_data["year"], trend_line, "--", color=color,
                        linewidth=0.4, alpha=0.6)
    
    axes[1].set_ylabel("Seasonal amplitude (mg m⁻³)\npeak − background", fontsize=6)
    axes[1].set_xlabel("Year", fontsize=6)
    axes[1].set_title(f"Seasonal Amplitude Trend (P{percentile})", fontsize=7)
    axes[1].legend(frameon=False, fontsize=5)
    axes[1].tick_params(labelsize=5)
    
    plt.tight_layout()
    savepath = f"figures/P{percentile}/09_background_vs_seasonal_{method_name}_P{percentile}.png"
    fig.savefig(savepath, dpi=300, bbox_inches="tight")
    print(f"Saved: {savepath}")
    plt.close(fig)


# --- Generate plots ---
print("\n--- Generating decomposition plots ---")

# Plot STL decomposition for each cluster (HDBSCAN)
if len(hdbscan_decomp) > 0:
    for cl, decomp in hdbscan_decomp.items():
        plot_decomposition_components(
            decomp, cl, "HDBSCAN-PCA", PERCENTILE,
            savepath=f"figures/P{PERCENTILE}/09_decomposition_hdbscan_cluster{cl}_P{PERCENTILE}.png"
        )

# Plot STL decomposition for each cluster (K-means)
if len(kmeans_decomp) > 0:
    for cl, decomp in kmeans_decomp.items():
        plot_decomposition_components(
            decomp, cl, "K-means", PERCENTILE,
            savepath=f"figures/P{PERCENTILE}/09_decomposition_kmeans_cluster{cl}_P{PERCENTILE}.png"
        )

# --- Background vs seasonal trends ---
print("\n--- Background vs seasonal trend plots ---")

if len(hdbscan_metrics) > 0 and len(hdbscan_trends) > 0:
    plot_background_vs_seasonal_trends(
        hdbscan_metrics, hdbscan_trends, "hdbscan", PERCENTILE
    )

if len(kmeans_metrics) > 0 and len(kmeans_trends) > 0:
    plot_background_vs_seasonal_trends(
        kmeans_metrics, kmeans_trends, "kmeans", PERCENTILE
    )

# --- Summary ---
print("\n=== SUMMARY ===")
print(f"\nHDBSCAN-PCA (P{PERCENTILE}):")
if len(hdbscan_trends) > 0:
    for _, row in hdbscan_trends.iterrows():
        print(f"  Cluster {int(row['cluster'])} — {row['metric']}: "
              f"{row['slope_per_decade']:.3g}/decade "
              f"(MK p={row['mk_p']:.3f}, {row['stars']}; FDR q={row['mk_q']:.3f}, {row['fdr_stars']})")
else:
    print("  No clusters found")

print(f"\nK-means (P{PERCENTILE}):")
if len(kmeans_trends) > 0:
    for _, row in kmeans_trends.iterrows():
        print(f"  Cluster {int(row['cluster'])} — {row['metric']}: "
              f"{row['slope_per_decade']:.3g}/decade "
              f"(MK p={row['mk_p']:.3f}, {row['stars']}; FDR q={row['mk_q']:.3f}, {row['fdr_stars']})")
else:
    print("  No clusters computed")

print("\nStep 9 complete.")
