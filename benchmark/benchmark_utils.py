"""
Shared helpers for the benchmark suite in benchmark/.

These functions are intentionally self-contained so that the individual
benchmark scripts stay small and readable.  They reuse the existing
``src/`` utilities wherever possible without changing them.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
from skimage import measure

# Make src/ importable when running scripts inside benchmark/
ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.preprocessing.thresholds import (
    compute_pixel_areas,
    pooled_percentile_threshold,
    threshold_area_metrics,
)
from src.statistics.peaks import annual_peak_metrics
from src.statistics.significance import (
    mann_kendall,
    theil_sen_with_ci,
    p_value_to_stars,
)
from src.statistics.trends import trend_summary_table
from src.utils.config import R_EARTH_KM

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BENCHMARK_DIR = ROOT / "benchmark"
RESULTS_DIR = BENCHMARK_DIR / "results"
FIGURES_DIR = BENCHMARK_DIR / "figures"

MODIS_FILE = Path("/data/mgg/Satelite/CHLa/MODIS_AQUA/MODIS_AQUA_CHL_8D_timeseries_canary_ebus.nc")
ESA_DIR = Path("/data/mgg/Satelite/CHLa/clorofila_mensual")

# ConfigRegion CaCLME bounding box
CACLME_BBOX = {"lon_min": -25.0, "lon_max": -5.0, "lat_min": 10.0, "lat_max": 45.0}

THRESHOLD_PCTS = [85, 90, 95, 99]


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_modis_canary(filepath: Path | str = MODIS_FILE, chunks: dict | None = None,
                      apply_mask: bool | None = None) -> xr.Dataset:
    ds = load_chlorophyll_dataset(filepath, clip=True, apply_mask=apply_mask)
    if chunks is not None:
        ds = ds.chunk(chunks)
    return ds


def load_esa_canary(filepath: Path | str) -> xr.Dataset:
    """Load the cropped ESA-CCI Canary NetCDF built by 01_build_esa_canary.py."""
    ds = xr.open_dataset(filepath, decode_times=True)
    if "chlor_a" in ds.data_vars and "chl" not in ds.data_vars:
        ds = ds.rename({"chlor_a": "chl"})
    return ds


# ---------------------------------------------------------------------------
# Masks and spatial domain
# ---------------------------------------------------------------------------
def bbox_mask_modis(lat: np.ndarray, lon: np.ndarray, bbox: dict | None = None) -> np.ndarray:
    """Return a 2-D boolean mask for pixels inside the CaCLME bbox."""
    bbox = bbox or CACLME_BBOX
    if lat.ndim == 1 and lon.ndim == 2:
        lat_2d = lat[:, np.newaxis] * np.ones_like(lon)
    elif lat.ndim == 2:
        lat_2d = lat
    else:
        lat_2d = lat[:, np.newaxis] * np.ones((lat.size, lon.size))
    return (
        (lat_2d >= bbox["lat_min"]) & (lat_2d <= bbox["lat_max"]) &
        (lon >= bbox["lon_min"]) & (lon <= bbox["lon_max"])
    )


def compute_p85_domain_mask(
    chl: xr.DataArray,
    lat: np.ndarray,
    lon: np.ndarray,
    bbox: dict | None = None,
    method: str = "mean",
) -> tuple[np.ndarray, float]:
    """
    Compute a 2-D P85 spatial mask.

    The P85 threshold is computed from all valid values inside ``bbox``.
    A pixel is kept if its temporal statistic (``method``) exceeds that
    threshold and it lies inside the bounding box.

    Parameters
    ----------
    method : {"mean", "any"}
        "mean" keeps pixels whose temporal mean Chl exceeds P85.
        "any"  keeps pixels that exceed P85 in at least one time step.
    """
    bbox = bbox or CACLME_BBOX
    in_box = bbox_mask_modis(lat, lon, bbox)
    in_box_3d = in_box[np.newaxis, ...] if chl.ndim == 3 else in_box

    # All valid values inside the bbox, pooled over space/time
    chl_crop = chl.where(in_box_3d)
    p85 = pooled_percentile_threshold(chl_crop, percentile=85.0)
    if np.isnan(p85):
        raise ValueError("No valid chlorophyll values inside bbox.")

    # Per-pixel temporal statistic
    if method == "mean":
        stat = np.nanmean(chl.values, axis=0)
    elif method == "any":
        stat = np.nanmax(chl.values, axis=0)
    else:
        raise ValueError(f"Unknown method: {method}")

    mask = in_box & (~np.isnan(stat)) & (stat >= p85)
    return mask, p85


def regrid_mask_to_esa(
    modis_mask: np.ndarray,
    modis_lat: np.ndarray,
    modis_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> np.ndarray:
    """
    Nearest-neighbour regrid a MODIS (lat1d, lon2d) mask onto the regular
    ESA-CCI lat/lon grid.  Source points with non-finite coordinates are
    ignored (e.g. NaN longitudes over land in the MODIS binned grid).
    """
    # MODIS source coordinates
    if modis_lat.ndim == 1 and modis_lon.ndim == 2:
        src_lat_2d = modis_lat[:, np.newaxis] * np.ones_like(modis_lon)
    else:
        src_lat_2d = modis_lat
    src_lat_flat = src_lat_2d.ravel()
    src_lon_flat = modis_lon.ravel()
    src_mask_flat = modis_mask.ravel()
    finite = np.isfinite(src_lat_flat) & np.isfinite(src_lon_flat)

    src_points = np.column_stack([src_lat_flat[finite], src_lon_flat[finite]])
    valid_mask = src_mask_flat[finite]

    # Target coordinates
    tgt_lon_2d, tgt_lat_2d = np.meshgrid(target_lon, target_lat)
    tgt_points = np.column_stack([tgt_lat_2d.ravel(), tgt_lon_2d.ravel()])

    tree = cKDTree(src_points)
    _, idx = tree.query(tgt_points, k=1)
    out = valid_mask[idx].reshape(tgt_lat_2d.shape)
    return out


# ---------------------------------------------------------------------------
# Patch metrics
# ---------------------------------------------------------------------------
def compute_patch_metrics(
    chl_2d: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    threshold: float,
) -> dict:
    """
    Area-based patch metrics for a single 2-D chlorophyll field and a
    fixed threshold.  Returns the same keys as
    ``src.preprocessing.thresholds.threshold_area_metrics``.
    """
    if np.isnan(threshold):
        return {
            "threshold": np.nan, "area_km2": 0.0, "mean_chl": np.nan,
            "integrated_chl": 0.0, "n_patches": 0, "largest_patch_area": 0.0,
            "centroid_lat": np.nan, "centroid_lon": np.nan,
        }

    pixel_area = compute_pixel_areas(lat, lon)
    mask = (chl_2d >= threshold) & (~np.isnan(chl_2d))
    area_km2 = float(np.nansum(pixel_area * mask))

    if area_km2 == 0:
        return {
            "threshold": threshold, "area_km2": 0.0, "mean_chl": np.nan,
            "integrated_chl": 0.0, "n_patches": 0, "largest_patch_area": 0.0,
            "centroid_lat": np.nan, "centroid_lon": np.nan,
        }

    mean_chl = float(np.nanmean(chl_2d[mask]))
    integrated_chl = float(np.nansum(chl_2d[mask] * pixel_area[mask]))

    labeled, n_labels = measure.label(mask.astype(int), connectivity=1, return_num=True)
    patch_areas = []
    centroids = []
    for i in range(1, n_labels + 1):
        pmask = labeled == i
        pa = float(np.nansum(pixel_area[pmask]))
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
        "n_patches": int(n_labels),
        "largest_patch_area": largest_patch_area,
        "centroid_lat": centroid_lat,
        "centroid_lon": centroid_lon,
    }


def compute_annual_metrics(
    chl: xr.DataArray,
    lat: np.ndarray,
    lon: np.ndarray,
    mask: np.ndarray | None = None,
    thresholds: Iterable[float] = THRESHOLD_PCTS,
    definition: str = "pooled",
    n_boot: int = 0,
) -> pd.DataFrame:
    """
    Compute per-year patch metrics.

    Parameters
    ----------
    definition : {"fixed_climatology", "pooled", "relative_peak", "pixel_climatology"}
        * fixed_climatology (B0): one threshold for the whole record =
          percentile of the long-term mean field (all years), applied to
          every annual-mean map. The area above it is free to change.
        * pooled (B1): per-year threshold = percentile of annual-mean values
          (selects ~(100-p) % of valid pixels every year by construction).
        * relative_peak: threshold = 0.85 * max(annual_mean).
        * pixel_climatology: per-pixel threshold = percentile over time;
          metrics are computed against that spatially varying threshold.
    """
    if mask is not None:
        chl = chl.where(mask)

    years = np.unique(chl.time.dt.year.values)
    records = []

    # Pre-compute pixel-area for efficiency
    pixel_area = compute_pixel_areas(lat, lon)

    # B0: fixed threshold from the long-term mean field
    if definition == "fixed_climatology":
        clim_mean = np.nanmean(chl.values, axis=0)
        fixed_thr = {p: float(np.nanpercentile(clim_mean, p)) for p in thresholds}

    # For pixel-climatology thresholds
    if definition == "pixel_climatology":
        pct_arr = np.nanpercentile(chl.values, thresholds, axis=0)

    for y in years:
        yearly = chl.sel(time=str(y))
        vals = yearly.values
        if np.all(np.isnan(vals)):
            continue
        chl_ann = np.nanmean(vals, axis=0)
        ann_valid = chl_ann[~np.isnan(chl_ann)]
        if len(ann_valid) == 0:
            continue

        row: dict = {"year": int(y)}

        if definition == "fixed_climatology":
            for p in thresholds:
                m = compute_patch_metrics(chl_ann, lat, lon, fixed_thr[p])
                row[f"threshold_{p}"] = m["threshold"]
                row[f"area_km2_{p}"] = m["area_km2"]
                row[f"mean_chl_{p}"] = m["mean_chl"]
                row[f"n_patches_{p}"] = m["n_patches"]
                row[f"largest_patch_area_{p}"] = m["largest_patch_area"]
                row[f"integrated_chl_{p}"] = m["integrated_chl"]
        elif definition == "relative_peak":
            # Single threshold definition (85 % of annual peak)
            peak = float(np.nanmax(chl_ann))
            t = 0.85 * peak
            m = compute_patch_metrics(chl_ann, lat, lon, t)
            row.update({
                "threshold_85": m["threshold"],
                "area_km2_85": m["area_km2"],
                "mean_chl_85": m["mean_chl"],
                "n_patches_85": m["n_patches"],
                "largest_patch_area_85": m["largest_patch_area"],
                "integrated_chl_85": m["integrated_chl"],
            })
        elif definition == "pixel_climatology":
            for i, p in enumerate(thresholds):
                t = pct_arr[i]
                t_flat = float(np.nanmedian(t)) if np.isnan(t).all() else float(np.nanpercentile(t[~np.isnan(t)], 50.0))
                mask_p = (chl_ann >= t) & (~np.isnan(chl_ann))
                area = float(np.nansum(pixel_area * mask_p))
                row[f"threshold_{p}"] = t_flat
                row[f"area_km2_{p}"] = area
                row[f"mean_chl_{p}"] = float(np.nanmean(chl_ann[mask_p])) if area > 0 else np.nan
                row[f"n_patches_{p}"] = 0
                row[f"largest_patch_area_{p}"] = 0.0
        else:  # pooled — reuse the existing src threshold_area_metrics function
            for p in thresholds:
                m = threshold_area_metrics(
                    xr.DataArray(chl_ann), lat, lon, percentile=p
                )
                row[f"threshold_{p}"] = m["threshold"]
                row[f"area_km2_{p}"] = m["area_km2"]
                row[f"mean_chl_{p}"] = m["mean_chl"]
                row[f"n_patches_{p}"] = m["n_patches"]
                row[f"largest_patch_area_{p}"] = m["largest_patch_area"]
                row[f"integrated_chl_{p}"] = m["integrated_chl"]

        records.append(row)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Monthly aggregation
# ---------------------------------------------------------------------------
def monthly_mean_from_8day(ds: xr.Dataset, var: str = "chl") -> xr.DataArray:
    """Build a monthly mean DataArray from an 8-day cadence dataset."""
    da = ds[var] if isinstance(ds, xr.Dataset) else ds
    # resample to month-start; mean of valid values per month
    monthly = da.resample(time="1MS").mean(dim="time", skipna=True)
    # Keep only months with at least one valid observation
    monthly = monthly.where(monthly.notnull())
    return monthly


# ---------------------------------------------------------------------------
# Product comparison
# ---------------------------------------------------------------------------
def compare_series(x: pd.Series, y: pd.Series, name: str = "") -> dict:
    """Return correlation, bias, RMSE, and per-decade trends for two series."""
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df) < 3:
        return {"n": len(df), "r_pearson": np.nan, "r_spearman": np.nan,
                "bias_y_minus_x": np.nan, "rmse": np.nan,
                "theilsen_x_per_decade": np.nan, "theilsen_y_per_decade": np.nan,
                "mk_x_p": np.nan, "mk_y_p": np.nan}

    r_pearson = float(df["x"].corr(df["y"], method="pearson"))
    r_spearman = float(df["x"].corr(df["y"], method="spearman"))
    bias = float((df["y"] - df["x"]).mean())
    rmse = float(np.sqrt(((df["y"] - df["x"]) ** 2).mean()))

    years = df.index.astype(float).values if df.index.name == "year" else df["x"].index.astype(float).values
    ts_x = theil_sen_with_ci(df["x"], x=years)
    ts_y = theil_sen_with_ci(df["y"], x=years)
    mk_x = mann_kendall(df["x"], x=years)
    mk_y = mann_kendall(df["y"], x=years)

    return {
        "name": name,
        "n": len(df),
        "r_pearson": r_pearson,
        "r_spearman": r_spearman,
        "bias_y_minus_x": bias,
        "rmse": rmse,
        "theilsen_x_per_decade": ts_x["slope_per_decade"],
        "theilsen_y_per_decade": ts_y["slope_per_decade"],
        "mk_x_p": mk_x["p_value"],
        "mk_y_p": mk_y["p_value"],
        "mk_x_stars": p_value_to_stars(mk_x["p_value"]),
        "mk_y_stars": p_value_to_stars(mk_y["p_value"]),
    }
