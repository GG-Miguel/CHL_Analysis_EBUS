import numpy as np
import xarray as xr
from pathlib import Path


def compute_pixel_area_2d(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Area (km²) of every grid cell, valid for regular and equal-area bin grids.

    The longitude spacing is measured per row from ``lon`` instead of being
    assumed equal to the latitude spacing. On the NASA L3 equal-area
    (sinusoidal) bin grid used for MODIS (``lat`` 1-D per row, ``lon`` 2-D
    (row, col), dlon·cos(lat) constant) this gives the same area for every bin;
    on a regular lat/lon grid it reduces to R²·cos(lat)·dlat·dlon.
    Padding cells (NaN longitude) get NaN area.
    """
    from src.utils.config import R_EARTH_KM
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if lat.ndim != 1:
        raise ValueError("lat must be 1-D (one value per row)")
    if lon.ndim == 1:
        lon_2d = np.broadcast_to(lon, (lat.size, lon.size))
    elif lon.ndim == 2 and lon.shape[0] == lat.size:
        lon_2d = lon
    else:
        raise ValueError("lon must be 1-D or 2-D with one row per latitude")

    dlat_deg = float(np.nanmedian(np.abs(np.diff(lat)))) if lat.size > 1 else 0.04166
    with np.errstate(all="ignore"):
        dlon_row = np.nanmedian(np.abs(np.diff(lon_2d, axis=1)), axis=1)
    dlon_row = np.where(np.isfinite(dlon_row), dlon_row, dlat_deg)

    area_row = (R_EARTH_KM**2 * np.cos(np.deg2rad(lat))
                * np.deg2rad(dlat_deg) * np.deg2rad(dlon_row))
    area = np.broadcast_to(area_row[:, np.newaxis], lon_2d.shape).astype(float).copy()
    area[~np.isfinite(lon_2d)] = np.nan
    return area


def compute_pixel_area_weights(lat: np.ndarray, lon: np.ndarray | None = None) -> np.ndarray:
    """Backward-compatible wrapper; pass ``lon`` to get correct bin-grid areas."""
    if lon is None:
        lon = np.arange(2) * (np.abs(np.diff(lat)).mean() if len(lat) > 1 else 0.04166)
        return compute_pixel_area_2d(lat, lon)[:, 0]
    return compute_pixel_area_2d(lat, lon)


def valid_pixel_mask(
    chl_values: np.ndarray,
    min_obs_fraction: float = 0.25,
    ocean_connected: bool = True,
) -> np.ndarray:
    """Pixels usable for analysis: enough observations and connected to the ocean.

    Parameters
    ----------
    chl_values : np.ndarray
        Chlorophyll array (time, y, x).
    min_obs_fraction : float
        Minimum fraction of time steps with a finite value. In the CaCLME
        MODIS-Aqua record the coverage distribution has a sharp break at 25 %:
        pixels below it are coastal/estuarine or inland cells with few,
        high-biased retrievals.
    ocean_connected : bool
        Keep only the largest 8-connected component of pixels with data
        (the open ocean), dropping isolated inland water bodies
        (lakes, reservoirs, rivers).

    Returns
    -------
    np.ndarray
        Boolean (y, x) mask.
    """
    finite = np.isfinite(chl_values)
    n_time = finite.shape[0]
    n_obs = finite.sum(axis=0)
    has_data = n_obs > 0
    mask = n_obs >= min_obs_fraction * n_time

    if ocean_connected and has_data.any():
        from skimage import measure
        labels = measure.label(has_data, connectivity=2)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask &= labels == sizes.argmax()
    return mask


def build_bbox_mask(ds: xr.Dataset, bbox) -> xr.DataArray:
    lon_min, lon_max, lat_min, lat_max = bbox
    mask = (
        (ds.lon >= lon_min)
        & (ds.lon <= lon_max)
        & (ds.lat >= lat_min)
        & (ds.lat <= lat_max)
    )
    return mask


def load_p85_mask(mask_path: str | Path) -> xr.DataArray:
    """Load the P85 chlorophyll active-domain mask produced by the benchmark."""
    mask_path = Path(mask_path)
    if not mask_path.exists():
        raise FileNotFoundError(f"P85 mask not found: {mask_path}")
    ds = xr.open_dataset(mask_path)
    if "mask" not in ds:
        raise ValueError(f"No 'mask' variable in {mask_path}")
    return ds["mask"].astype(bool)


def apply_p85_mask(ds: xr.Dataset, mask_path: str | Path | None = None,
                   mask_da: xr.DataArray | None = None) -> xr.Dataset:
    """Apply the P85 spatial mask to a chlorophyll dataset.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing a ``chl`` variable with (row, col) or (lat, lon) dims.
    mask_path : path-like, optional
        Path to the P85 mask NetCDF.
    mask_da : xr.DataArray, optional
        Pre-loaded mask. If provided, ``mask_path`` is ignored.

    Returns
    -------
    xr.Dataset
        Dataset with the mask applied to ``chl``.
    """
    if mask_da is None:
        mask_da = load_p85_mask(mask_path)

    ds = ds.copy()
    # Align mask to the dataset spatial dimensions
    if "chl" not in ds:
        raise ValueError("Dataset must contain a 'chl' variable")

    chl_dims = ds["chl"].dims
    spatial_dims = [d for d in chl_dims if d in ("row", "col", "lat", "lon")]

    if mask_da.dims == tuple(spatial_dims):
        aligned_mask = mask_da
    else:
        # Reindex / align by coordinates if dimensions differ
        aligned_mask = xr.DataArray(
            mask_da.values,
            dims=mask_da.dims,
            coords={d: mask_da.coords[d] for d in mask_da.dims if d in mask_da.coords},
        )
        aligned_mask = aligned_mask.reindex_like(ds["chl"].isel(time=0), method="nearest")

    ds["chl"] = ds["chl"].where(aligned_mask)
    ds.attrs["p85_mask_applied"] = True
    ds.attrs["p85_mask_file"] = str(mask_path)
    return ds
