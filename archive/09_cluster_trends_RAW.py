"""
Cluster trend analysis using ALL valid pixels from raw data (no threshold)
"""
import sys
import time
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import DATA_DIR, MODISA_FILE, R_EARTH_KM
from src.statistics.significance import theil_sen_with_ci, mann_kendall, p_value_to_stars
from src.models.clustering import (
    compute_seasonal_cycles,
    cluster_seasonal_hdbscan,
    cluster_seasonal_kmeans,
)
from statsmodels.tsa.seasonal import STL

print("=" * 70)
print("CLUSTER ANALYSIS USING RAW DATA (ALL VALID PIXELS)")
print("=" * 70)

# Load raw data WITHOUT mask
print("\n[1/7] Loading raw data...")
ds = xr.open_dataset(DATA_DIR / MODISA_FILE)
chl = ds['chlor_a']
lat = ds.lat.values
lon = ds.lon.values
time = ds.time.values

print(f"  Data shape: {chl.shape}")
print(f"  Time range: {time[0]} to {time[-1]}")

# Calculate temporal mean to identify valid pixels
print("\n[2/7] Identifying valid pixels...")
chl_mean = chl.mean(dim='time', skipna=True)
valid_mask = np.isfinite(chl_mean.values)
n_valid = valid_mask.sum()
n_total = chl_mean.size
print(f"  Valid pixels: {n_valid:,} ({100*n_valid/n_total:.2f}%)")
print(f"  Mean chlorophyll: {np.nanmean(chl_mean.values):.3f} mg/m³")

# Compute seasonal cycles for ALL valid pixels
print("\n[3/7] Computing seasonal cycles for all valid pixels...")
print("  This will take several minutes...")

# Extract coordinates and data for valid pixels only
valid_indices = np.where(valid_mask)
lat_valid = lat[valid_indices[0]]
lon_valid = lon[valid_indices[1]]
chl_valid = chl.values[:, valid_mask]  # Shape: (time, n_valid_pixels)

# Compute seasonal cycles (46 periods per year)
periods = np.arange(1, 47)
seasonal_cycles = []

for period in periods:
    doy_start = (period - 1) * 8 + 1
    doy_end = period * 8
    
    # Get time indices for this period
    doy = pd.DatetimeIndex(time).dayofyear
    period_mask = (doy >= doy_start) & (doy <= doy_end)
    
    # Calculate mean for this period
    period_data = chl_valid[period_mask, :]
    period_mean = np.nanmean(period_data, axis=0)
    seasonal_cycles.append(period_mean)
    
    if period % 10 == 0:
        print(f"    Processed {period}/{len(periods)} periods...")

seasonal_cycles = np.array(seasonal_cycles)  # Shape: (46, n_valid_pixels)
print(f"  Seasonal cycles shape: {seasonal_cycles.shape}")
print(f"  Computed cycles for {n_valid:,} pixels")

# Cluster the pixels
print("\n[4/7] Clustering pixels by seasonal cycles...")

# HDBSCAN clustering
print("  Running HDBSCAN...")
hdbscan_labels, hdbscan_probs = cluster_seasonal_hdbscan(
    seasonal_cycles.T,  # Shape: (n_pixels, n_periods)
    min_cluster_size=200,
    min_samples=50
)

n_hdbscan_clusters = len(np.unique(hdbscan_labels[hdbscan_labels >= 0]))
n_noise = np.sum(hdbscan_labels < 0)
print(f"    HDBSCAN found {n_hdbscan_clusters} clusters")
print(f"    Noise pixels: {n_noise:,} ({100*n_noise/n_valid:.1f}%)")

# K-means clustering
print("  Running K-means (k=3)...")
kmeans_labels = cluster_seasonal_kmeans(
    seasonal_cycles.T,
    k=3
)
n_kmeans_clusters = len(np.unique(kmeans_labels))
print(f"    K-means found {n_kmeans_clusters} clusters")

# Calculate trends for each cluster
print("\n[5/7] Calculating trends for each cluster...")

def calculate_cluster_trends(labels, method_name):
    """Calculate background and seasonal amplitude trends for each cluster."""
    trends = []
    
    unique_clusters = np.unique(labels[labels >= 0])
    
    for cluster_id in unique_clusters:
        cluster_mask = (labels == cluster_id)
        n_pixels = np.sum(cluster_mask)
        
        if n_pixels == 0:
            continue
        
        # Get time series for this cluster (spatial mean)
        cluster_data = chl_valid[:, cluster_mask]  # Shape: (time, n_cluster_pixels)
        cluster_ts = np.nanmean(cluster_data, axis=1)  # Shape: (time,)
        
        # Convert to pandas Series with datetime index
        cluster_series = pd.Series(cluster_ts, index=pd.DatetimeIndex(time))
        
        # Resample to monthly
        cluster_monthly = cluster_series.resample('ME').mean()
        cluster_monthly = cluster_monthly.dropna()
        
        if len(cluster_monthly) < 24:
            print(f"      {method_name} Cluster {cluster_id}: Not enough data for STL decomposition")
            continue
        
        # Apply STL decomposition
        stl = STL(cluster_monthly, period=12, robust=True)
        result = stl.fit()
        
        # Extract components
        background = result.trend + result.resid
        seasonal = result.seasonal
        
        # Calculate annual metrics
        bg_annual = background.groupby(background.index.year).mean()
        seasonal_amplitude = seasonal.groupby(seasonal.index.year).max()
        
        # Calculate trends
        x = bg_annual.index.astype(float).values
        y_bg = bg_annual.values
        y_seasonal = seasonal_amplitude.values
        
        ts_bg = theil_sen_with_ci(y_bg, x=x)
        mk_bg = mann_kendall(y_bg, x=x)
        
        ts_seasonal = theil_sen_with_ci(y_seasonal, x=x)
        mk_seasonal = mann_kendall(y_seasonal, x=x)
        
        trends.append({
            'method': method_name,
            'cluster': int(cluster_id),
            'n_pixels': int(n_pixels),
            'bg_slope': ts_bg['slope_per_decade'],
            'bg_p': mk_bg['p_value'],
            'bg_stars': p_value_to_stars(mk_bg['p_value']),
            'seasonal_slope': ts_seasonal['slope_per_decade'],
            'seasonal_p': mk_seasonal['p_value'],
            'seasonal_stars': p_value_to_stars(mk_seasonal['p_value'])
        })
        
        print(f"      {method_name} Cluster {cluster_id}: {n_pixels:,} pixels")
        print(f"        Background: {ts_bg['slope_per_decade']:.3f} mg/m³/decade (p={mk_bg['p_value']:.3f}, {p_value_to_stars(mk_bg['p_value'])})")
        print(f"        Seasonal: {ts_seasonal['slope_per_decade']:.3f} mg/m³/decade (p={mk_seasonal['p_value']:.3f}, {p_value_to_stars(mk_seasonal['p_value'])})")
    
    return pd.DataFrame(trends)

# Calculate trends for HDBSCAN
print("  Calculating HDBSCAN cluster trends...")
hdbscan_trends = calculate_cluster_trends(hdbscan_labels, "HDBSCAN")

# Calculate trends for K-means
print("  Calculating K-means cluster trends...")
kmeans_trends = calculate_cluster_trends(kmeans_labels, "K-means")

# Save results
print("\n[6/7] Saving results...")
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

hdbscan_trends.to_csv(output_dir / "09_cluster_trends_hdbscan_RAW.csv", index=False)
kmeans_trends.to_csv(output_dir / "09_cluster_trends_kmeans_RAW.csv", index=False)

# Save cluster labels
np.savez(
    output_dir / "08_cluster_labels_RAW.npz",
    hdbscan_labels=hdbscan_labels,
    kmeans_labels=kmeans_labels,
    lat_valid=lat_valid,
    lon_valid=lon_valid,
    valid_indices=valid_indices
)

print(f"  Saved to {output_dir}")

# Print summary
print("\n[7/7] Summary")
print("=" * 70)
print("\nHDBSCAN Clusters:")
if len(hdbscan_trends) > 0:
    print(hdbscan_trends[['cluster', 'n_pixels', 'bg_slope', 'bg_p', 'bg_stars', 
                          'seasonal_slope', 'seasonal_p', 'seasonal_stars']].to_string(index=False))
else:
    print("  No clusters found")

print("\nK-means Clusters:")
if len(kmeans_trends) > 0:
    print(kmeans_trends[['cluster', 'n_pixels', 'bg_slope', 'bg_p', 'bg_stars', 
                         'seasonal_slope', 'seasonal_p', 'seasonal_stars']].to_string(index=False))
else:
    print("  No clusters found")

print("\n" + "=" * 70)
print("Analysis complete!")
print("=" * 70)
