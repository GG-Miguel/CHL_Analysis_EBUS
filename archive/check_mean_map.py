"""
Check the mean map calculation and data coverage
"""
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from src.utils.config import DATA_DIR, MODISA_FILE

# Load raw data
print("Loading MODIS-Aqua data...")
ds = xr.open_dataset(DATA_DIR / MODISA_FILE)
chl = ds['chlor_a']

print(f"\nRaw data shape: {chl.shape}")
print(f"Time range: {ds.time.values[0]} to {ds.time.values[-1]}")

# Calculate temporal mean (mean over time dimension)
print("\n=== Calculating temporal mean (mean of each pixel over time) ===")
chl_mean = chl.mean(dim='time', skipna=True)

print(f"\nTemporal mean statistics:")
print(f"  Total pixels in grid: {chl_mean.size:,}")
print(f"  Valid pixels (non-NaN): {np.isfinite(chl_mean.values).sum():,} ({100*np.isfinite(chl_mean.values).sum()/chl_mean.size:.2f}%)")
print(f"  NaN pixels: {np.isnan(chl_mean.values).sum():,} ({100*np.isnan(chl_mean.values).sum()/chl_mean.size:.2f}%)")
print(f"  Min: {np.nanmin(chl_mean.values):.3f} mg/m³")
print(f"  Max: {np.nanmax(chl_mean.values):.3f} mg/m³")
print(f"  Overall mean: {np.nanmean(chl_mean.values):.3f} mg/m³")

# Check what percentage of pixels are above each threshold
valid_pixels = chl_mean.values[np.isfinite(chl_mean.values)]
print(f"\n=== Percentile thresholds (from valid pixels only) ===")
for pct in [50, 75, 80, 85, 90, 95, 97.5, 99]:
    threshold = np.percentile(valid_pixels, pct)
    n_above = (valid_pixels >= threshold).sum()
    pct_above = 100 * n_above / len(valid_pixels)
    print(f"  P{pct}: {threshold:.3f} mg/m³ → {n_above:,} pixels ({pct_above:.1f}% of valid)")

# Now calculate the "mean of the raw data for the whole period"
# This should be the same as chl.mean(dim='time', skipna=True)
print("\n=== Verifying the mean calculation ===")
print(f"Mean of chl_mean (valid pixels): {np.nanmean(chl_mean.values):.6f}")

# Alternative: mean of all valid values across all time steps
print("\n=== Alternative: mean of all valid values across entire dataset ===")
all_values = chl.values.flatten()
valid_all = all_values[np.isfinite(all_values)]
print(f"  Total values in dataset: {len(all_values):,}")
print(f"  Valid values: {len(valid_all):,} ({100*len(valid_all)/len(all_values):.2f}%)")
print(f"  Mean of all valid values: {np.mean(valid_all):.6f} mg/m³")

# Check if there's a difference
temporal_mean_of_means = np.nanmean(chl_mean.values)
mean_of_all_values = np.mean(valid_all)
print(f"\nDifference: {abs(temporal_mean_of_means - mean_of_all_values):.6f} mg/m³")
print(f"Relative difference: {100*abs(temporal_mean_of_means - mean_of_all_values)/mean_of_all_values:.3f}%")

# Create a visualization showing where the valid data is
print("\n=== Creating visualization of data coverage ===")
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Panel 1: Temporal mean map
im1 = axes[0, 0].pcolormesh(ds.lon.values, ds.lat.values, np.ma.masked_invalid(chl_mean.values), 
                             cmap='viridis', shading='auto')
plt.colorbar(im1, ax=axes[0, 0], label='Chlorophyll (mg/m³)')
axes[0, 0].set_title('Temporal Mean (mean over time for each pixel)')
axes[0, 0].set_xlabel('Longitude')
axes[0, 0].set_ylabel('Latitude')

# Panel 2: Data coverage (1 where valid, 0 where NaN)
valid_mask = np.isfinite(chl_mean.values).astype(int)
im2 = axes[0, 1].pcolormesh(ds.lon.values, ds.lat.values, valid_mask, 
                             cmap='Greys', shading='auto', vmin=0, vmax=1)
plt.colorbar(im2, ax=axes[0, 1], label='Valid (1) / NaN (0)')
axes[0, 1].set_title('Data Coverage')
axes[0, 1].set_xlabel('Longitude')
axes[0, 1].set_ylabel('Latitude')

# Panel 3: P85 threshold visualization
p85_threshold = np.percentile(valid_pixels, 85)
above_p85 = np.zeros_like(chl_mean.values)
above_p85[:] = np.nan  # Start with NaN
above_p85[np.isfinite(chl_mean.values)] = 0  # Set valid pixels to 0
above_p85[chl_mean.values >= p85_threshold] = 1  # Set pixels above P85 to 1
im3 = axes[1, 0].pcolormesh(ds.lon.values, ds.lat.values, np.ma.masked_invalid(above_p85), 
                             cmap='RdYlGn', shading='auto', vmin=0, vmax=1)
plt.colorbar(im3, ax=axes[1, 0], label='Above P85 (1) / Below (0)')
axes[1, 0].set_title(f'Pixels Above P85 Threshold ({p85_threshold:.3f} mg/m³)')
axes[1, 0].set_xlabel('Longitude')
axes[1, 0].set_ylabel('Latitude')

# Panel 4: Histogram of valid pixel values
axes[1, 1].hist(valid_pixels, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
axes[1, 1].axvline(p85_threshold, color='red', linestyle='--', linewidth=2, label=f'P85 = {p85_threshold:.3f}')
axes[1, 1].set_xlabel('Chlorophyll (mg/m³)')
axes[1, 1].set_ylabel('Number of pixels')
axes[1, 1].set_title('Distribution of Temporal Mean Values')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('figures/check_mean_map_coverage.png', dpi=300, bbox_inches='tight')
print(f"Saved: figures/check_mean_map_coverage.png")

# Now let's check what the "mean of raw data" would be
# The user might be asking for: sum of all values / count of all valid values
print("\n=== Understanding the 'mean of raw data' ===")
print("Method 1: Mean of temporal means (what we currently do)")
print(f"  = mean of {len(valid_pixels):,} pixel means")
print(f"  = {temporal_mean_of_means:.6f} mg/m³")

print("\nMethod 2: Mean of all valid values across all time steps")
print(f"  = mean of {len(valid_all):,} individual measurements")
print(f"  = {mean_of_all_values:.6f} mg/m³")

print("\nNote: These should be similar but might differ slightly because:")
print("  - Method 1: Each pixel contributes equally (regardless of how many time steps it has)")
print("  - Method 2: Pixels with more valid time steps contribute more to the mean")
