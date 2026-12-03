"""
Patch-based clustering analysis using raw data
"""
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage import measure
from pathlib import Path
from src.utils.config import DATA_DIR, MODISA_FILE, R_EARTH_KM
from src.statistics.significance import theil_sen_with_ci, mann_kendall, p_value_to_stars
from statsmodels.tsa.seasonal import STL
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Load raw data
ds = xr.open_dataset(DATA_DIR / MODISA_FILE)
chl = ds['chlor_a']
lat = ds['lat'].values
lon = ds['lon'].values
time = ds['time'].values

print('=== Step 1: Identify patches from raw data ===')
# Calculate temporal mean for each pixel
chl_mean = chl.mean(dim='time', skipna=True)

# Calculate P85 threshold from all valid pixels
valid_pixels = np.isfinite(chl_mean.values)
valid_values = chl_mean.values[valid_pixels]
p85_threshold = np.percentile(valid_values, 85)

# Identify pixels above P85 threshold
above_p85 = (chl_mean >= p85_threshold) & valid_pixels

# Find connected patches
labeled_patches, n_patches = measure.label(above_p85.values, connectivity=1, return_num=True)
print(f'Number of patches: {n_patches:,}')

# Calculate pixel areas
lat_rad = np.deg2rad(lat)
dlat = np.abs(lat_rad[1] - lat_rad[0])
dlon = dlat
pixel_area = R_EARTH_KM**2 * np.cos(lat_rad)[:, np.newaxis] * dlat * dlon

# Extract time series for each patch
print('\n=== Step 2: Extract time series for each patch ===')
patch_ts_list = []
patch_info = []

for patch_id in range(1, n_patches + 1):
    patch_mask = (labeled_patches == patch_id)
    
    # Calculate spatial mean at each time step
    # Extract values for this patch at each time step
    patch_data = []
    for t in range(len(time)):
        time_slice = chl.isel(time=t).values
        patch_values = time_slice[patch_mask]
        valid_patch_values = patch_values[np.isfinite(patch_values)]
        if len(valid_patch_values) > 0:
            patch_data.append(np.mean(valid_patch_values))
        else:
            patch_data.append(np.nan)
    
    patch_ts = np.array(patch_data)
    
    # Calculate patch properties
    patch_area_km2 = np.sum(pixel_area * patch_mask)
    patch_mean_chl = np.nanmean(chl_mean.values[patch_mask])
    
    # Get center coordinates - need to handle 2D lon array
    rows_with_patch = np.where(patch_mask.any(axis=1))[0]
    cols_with_patch = np.where(patch_mask.any(axis=0))[0]
    
    # For center_lat, average the lat values of rows that have the patch
    patch_center_lat = np.mean(lat[rows_with_patch])
    
    # For center_lon, we need to handle the 2D lon array
    # Average the lon values where the patch exists
    patch_lons = lon[patch_mask]
    patch_center_lon = np.mean(patch_lons)
    
    patch_ts_list.append(patch_ts)
    patch_info.append({
        'patch_id': patch_id,
        'area_km2': patch_area_km2,
        'mean_chl': patch_mean_chl,
        'center_lat': patch_center_lat,
        'center_lon': patch_center_lon,
        'n_pixels': int(patch_mask.sum())
    })

patch_ts_array = np.array(patch_ts_list)  # shape: (n_patches, n_time)
patch_df = pd.DataFrame(patch_info)

print(f'Extracted {len(patch_ts_list)} patch time series')
print(f'Time series shape: {patch_ts_array.shape}')
print(f'Patch area range: {patch_df["area_km2"].min():,.0f} - {patch_df["area_km2"].max():,.0f} km²')

# Save patch information
patch_df.to_csv('results/patch_properties_raw_data.csv', index=False)
print(f'Saved: results/patch_properties_raw_data.csv')

# Save time series
np.save('results/patch_timeseries_raw_data.npy', patch_ts_array)
print(f'Saved: results/patch_timeseries_raw_data.npy')

print('\n=== Step 3: Cluster patches based on seasonal cycles ===')
# For each patch, compute its 46-period seasonal cycle
periods = np.arange(1, 47)
seasonal_cycles = []

for patch_idx in range(n_patches):
    ts = patch_ts_array[patch_idx]
    cycle = []
    for period in periods:
        # Get all time steps in this period
        doy_start = (period - 1) * 8 + 1
        doy_end = period * 8
        doy = pd.DatetimeIndex(time).dayofyear
        period_mask = (doy >= doy_start) & (doy <= doy_end)
        period_data = ts[period_mask]
        period_mean = np.nanmean(period_data)
        cycle.append(period_mean)
    seasonal_cycles.append(cycle)

seasonal_cycles = np.array(seasonal_cycles)  # shape: (n_patches, 46)
print(f'Seasonal cycles shape: {seasonal_cycles.shape}')

# Check NaN distribution
nan_counts = np.isnan(seasonal_cycles).sum(axis=1)
print(f'\nNaN count per patch:')
print(f'  Min: {nan_counts.min()}')
print(f'  Max: {nan_counts.max()}')
print(f'  Mean: {nan_counts.mean():.1f}')

# Filter patches: allow up to 10 NaN values (22% missing)
max_nan_allowed = 10
valid_mask = nan_counts <= max_nan_allowed
n_valid = valid_mask.sum()
print(f'\nPatches with <= {max_nan_allowed} NaN values: {n_valid}/{n_patches} ({100*n_valid/n_patches:.1f}%)')

if n_valid == 0:
    raise ValueError(f"No patches have <= {max_nan_allowed} NaN values in seasonal cycles!")

# Impute NaN values with period means (across all valid patches)
period_means = np.nanmean(seasonal_cycles[valid_mask], axis=0)
overall_mean = np.nanmean(seasonal_cycles[valid_mask])

# Replace any NaN period means with overall mean
period_means = np.where(np.isnan(period_means), overall_mean, period_means)

for i in range(seasonal_cycles.shape[0]):
    for j in range(seasonal_cycles.shape[1]):
        if np.isnan(seasonal_cycles[i, j]):
            seasonal_cycles[i, j] = period_means[j]

# Filter all data arrays
seasonal_cycles = seasonal_cycles[valid_mask]
patch_ts_array = patch_ts_array[valid_mask]
patch_df = patch_df[valid_mask].reset_index(drop=True)

print(f'Filtered to {n_valid} patches for clustering')
print(f'Imputed NaN values with period means')

# Cluster the patches based on their seasonal cycles
print('\nClustering patches...')

# Normalize seasonal cycles
scaler = StandardScaler()
seasonal_cycles_normalized = scaler.fit_transform(seasonal_cycles)

# Try different numbers of clusters
k_range = range(2, 6)
silhouette_scores = []

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(seasonal_cycles_normalized)
    score = silhouette_score(seasonal_cycles_normalized, labels)
    silhouette_scores.append(score)
    print(f'k={k}: silhouette score = {score:.3f}')

# Choose optimal k
optimal_k = k_range[np.argmax(silhouette_scores)]
print(f'\nOptimal k: {optimal_k}')

# Cluster with optimal k
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
patch_labels = kmeans.fit_predict(seasonal_cycles_normalized)

# Add cluster labels to patch dataframe
patch_df['cluster'] = patch_labels

# Save results
patch_df.to_csv('results/patch_clusters_raw_data.csv', index=False)
print(f'Saved: results/patch_clusters_raw_data.csv')

print('\n=== Step 4: Calculate trends for each cluster ===')
years = np.unique(pd.DatetimeIndex(time).year)
n_years = len(years)

cluster_trends = []

for cluster_id in range(optimal_k):
    cluster_mask = (patch_labels == cluster_id)
    cluster_patches = patch_df[cluster_mask]
    
    print(f'\nCluster {cluster_id}: {cluster_mask.sum()} patches')
    print(f'  Total area: {cluster_patches["area_km2"].sum():,.0f} km²')
    print(f'  Mean area per patch: {cluster_patches["area_km2"].mean():,.0f} km²')
    print(f'  Mean chlorophyll: {cluster_patches["mean_chl"].mean():.3f} mg/m³')
    
    # Calculate mean time series for this cluster
    cluster_ts = patch_ts_array[cluster_mask].mean(axis=0)
    
    # Apply STL decomposition
    cluster_series = pd.Series(cluster_ts, index=pd.DatetimeIndex(time))
    cluster_monthly = cluster_series.resample('M').mean().dropna()
    
    if len(cluster_monthly) >= 24:
        stl = STL(cluster_monthly, period=12, robust=True)
        result = stl.fit()
        
        background = result.trend + result.resid
        seasonal = result.seasonal
        
        # Calculate annual metrics
        bg_annual = background.groupby(background.index.year).mean()
        seasonal_amplitude = seasonal.groupby(seasonal.index.year).max()
        
        # Calculate trends
        x = bg_annual.index.astype(float)
        y_bg = bg_annual.values
        
        ts_bg = theil_sen_with_ci(y_bg, x=x)
        mk_bg = mann_kendall(y_bg, x=x)
        
        y_seasonal = seasonal_amplitude.values
        ts_seasonal = theil_sen_with_ci(y_seasonal, x=x)
        mk_seasonal = mann_kendall(y_seasonal, x=x)
        
        print(f'  Background trend: {ts_bg["slope_per_decade"]:.3f} mg/m³/decade (p={mk_bg["p_value"]:.3f})')
        print(f'  Seasonal amplitude trend: {ts_seasonal["slope_per_decade"]:.3f} mg/m³/decade (p={mk_seasonal["p_value"]:.3f})')
        
        cluster_trends.append({
            'cluster': cluster_id,
            'n_patches': int(cluster_mask.sum()),
            'total_area_km2': float(cluster_patches['area_km2'].sum()),
            'mean_area_km2': float(cluster_patches['area_km2'].mean()),
            'mean_chl': float(cluster_patches['mean_chl'].mean()),
            'bg_slope_per_decade': ts_bg['slope_per_decade'],
            'bg_p_value': mk_bg['p_value'],
            'bg_stars': p_value_to_stars(mk_bg['p_value']),
            'seasonal_slope_per_decade': ts_seasonal['slope_per_decade'],
            'seasonal_p_value': mk_seasonal['p_value'],
            'seasonal_stars': p_value_to_stars(mk_seasonal['p_value'])
        })
    else:
        print(f'  Not enough data for trend analysis')

# Save cluster trends
trends_df = pd.DataFrame(cluster_trends)
trends_df.to_csv('results/patch_cluster_trends_raw_data.csv', index=False)
print(f'\nSaved: results/patch_cluster_trends_raw_data.csv')

print('\n=== Summary ===')
print(trends_df.to_string(index=False))

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Panel 1: Patch map colored by cluster
# Create a mapping from patch_id to cluster
patch_to_cluster = {}
for idx, row in patch_df.iterrows():
    patch_to_cluster[row['patch_id']] = row['cluster']

cluster_map = np.zeros_like(labeled_patches, dtype=float)
cluster_map[:] = np.nan
for patch_id in range(1, n_patches + 1):
    patch_mask = (labeled_patches == patch_id)
    if patch_id in patch_to_cluster:
        cluster_id = patch_to_cluster[patch_id]
        cluster_map[patch_mask] = cluster_id

im1 = axes[0, 0].imshow(cluster_map, cmap='tab10', aspect='auto', origin='upper')
plt.colorbar(im1, ax=axes[0, 0], label='Cluster ID')
axes[0, 0].set_title('Patches Colored by Cluster')
axes[0, 0].set_xlabel('Column')
axes[0, 0].set_ylabel('Row')

# Panel 2: Seasonal cycles for each cluster
for cluster_id in range(optimal_k):
    cluster_mask = (patch_labels == cluster_id)
    cluster_cycles = seasonal_cycles[cluster_mask].mean(axis=0)
    axes[0, 1].plot(periods, cluster_cycles, marker='o', label=f'Cluster {cluster_id}', linewidth=2)
axes[0, 1].set_xlabel('Period (8-day)')
axes[0, 1].set_ylabel('Mean Chlorophyll (mg/m³)')
axes[0, 1].set_title('Mean Seasonal Cycle by Cluster')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Panel 3: Cluster statistics
x_pos = np.arange(optimal_k)
width = 0.35
axes[1, 0].bar(x_pos - width/2, trends_df['total_area_km2']/1000, width, label='Total Area', color='steelblue')
axes[1, 0].bar(x_pos + width/2, trends_df['n_patches'], width, label='Number of Patches', color='coral')
axes[1, 0].set_xlabel('Cluster')
axes[1, 0].set_ylabel('Count / Area (×1000 km²)')
axes[1, 0].set_title('Cluster Statistics')
axes[1, 0].set_xticks(x_pos)
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Panel 4: Trends summary
axes[1, 1].bar(x_pos - width/2, trends_df['bg_slope_per_decade'], width, 
               label='Background', color='steelblue', alpha=0.7)
axes[1, 1].bar(x_pos + width/2, trends_df['seasonal_slope_per_decade'], width, 
               label='Seasonal Amplitude', color='coral', alpha=0.7)
axes[1, 1].set_xlabel('Cluster')
axes[1, 1].set_ylabel('Trend (mg/m³/decade)')
axes[1, 1].set_title('Cluster Trends')
axes[1, 1].set_xticks(x_pos)
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axhline(0, color='black', linewidth=0.5)

plt.tight_layout()
plt.savefig('figures/patch_cluster_analysis_raw_data.png', dpi=150, bbox_inches='tight')
print(f'Saved: figures/patch_cluster_analysis_raw_data.png')

print('\n=== Done! ===')
