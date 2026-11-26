import numpy as np
import xarray as xr
import pandas as pd
from skimage import measure
from src.utils.config import R_EARTH_KM


def pooled_percentile_threshold(chl: xr.DataArray, percentile: float = 85) -> float:
    valid = chl.values[~np.isnan(chl.values)]
    if len(valid) == 0:
        return np.nan
    return float(np.percentile(valid, percentile))


def fixed_climatological_thresholds(chl, percentiles) -> dict:
    """B0 thresholds: percentiles of the long-term mean field (one value per percentile).

    ``chl`` is a (time, y, x) DataArray or array. The same threshold is then
    applied to every annual-mean map, so the area above it can expand or
    contract between years (unlike the pooled per-year percentile, B1, which
    selects ~(100 - p) % of the valid pixels every year by construction).
    """
    import warnings
    vals = chl.values if hasattr(chl, "values") else np.asarray(chl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        clim = np.nanmean(vals, axis=0)
    valid = clim[np.isfinite(clim)]
    if valid.size == 0:
        return {p: np.nan for p in percentiles}
    return {p: float(np.percentile(valid, p)) for p in percentiles}


def compute_pixel_areas(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Cell areas in km² (correct for regular and equal-area bin grids)."""
    from src.preprocessing.masks import compute_pixel_area_2d
    return compute_pixel_area_2d(lat, lon)


def threshold_area_metrics(chl: xr.DataArray, lat: np.ndarray, lon: np.ndarray,
                           percentile: float = 85) -> dict:
    threshold = pooled_percentile_threshold(chl, percentile)
    if np.isnan(threshold):
        return {"threshold": np.nan, "area_km2": 0, "mean_chl": np.nan,
                "integrated_chl": 0, "n_patches": 0, "largest_patch_area": 0,
                "centroid_lat": np.nan, "centroid_lon": np.nan}

    pixel_areas = compute_pixel_areas(lat, lon)
    chl_values = chl.values.squeeze()
    if chl_values.ndim > 2:
        chl_values = np.nanmean(chl_values, axis=0) if chl_values.shape[0] > 1 else chl_values[0]

    mask = (chl_values >= threshold) & (~np.isnan(chl_values))
    area_km2 = float(np.nansum(pixel_areas * mask))
    if area_km2 == 0:
        return {"threshold": threshold, "area_km2": 0, "mean_chl": np.nan,
                "integrated_chl": 0, "n_patches": 0, "largest_patch_area": 0,
                "centroid_lat": np.nan, "centroid_lon": np.nan}

    mean_chl = float(np.nanmean(chl_values[mask]))
    integrated_chl = float(np.nansum(chl_values[mask] * pixel_areas[mask]))

    labeled, n_labels = measure.label(mask.astype(int), connectivity=1, return_num=True)
    n_patches = int(n_labels)
    patch_areas = []
    centroids = []
    for i in range(1, n_labels + 1):
        pmask = labeled == i
        pa = float(np.nansum(pixel_areas[pmask]))
        patch_areas.append(pa)
        ys, xs = np.where(pmask)
        if lat.ndim == 1 and lon.ndim == 2:
            c_lat = float(np.mean(lat[ys]))
            c_lon = float(np.mean(lon[ys, xs]))
        elif lat.ndim == 2 and lon.ndim == 2:
            c_lat = float(np.mean(lat[ys, xs]))
            c_lon = float(np.mean(lon[ys, xs]))
        else:
            c_lat = float(np.mean(lat[ys]))
            c_lon = float(np.mean(lon[xs]))
        centroids.append((c_lat, c_lon))

    patch_areas = np.array(patch_areas)
    largest_idx = int(np.argmax(patch_areas))
    largest_patch_area = float(patch_areas[largest_idx])
    centroid_lat, centroid_lon = centroids[largest_idx]

    return {
        "threshold": threshold,
        "area_km2": area_km2,
        "mean_chl": mean_chl,
        "integrated_chl": integrated_chl,
        "n_patches": n_patches,
        "largest_patch_area": largest_patch_area,
        "centroid_lat": centroid_lat,
        "centroid_lon": centroid_lon,
    }
