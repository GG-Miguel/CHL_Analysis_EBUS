import numpy as np
import xarray as xr
from pathlib import Path


def compute_pixel_area_weights(lat: np.ndarray) -> np.ndarray:
    from src.utils.config import R_EARTH_KM
    lat_rad = np.deg2rad(lat)
    if len(lat) > 1:
        dlat = np.abs(np.diff(lat_rad)).mean()
    else:
        dlat = np.deg2rad(0.04166)
    dlon = dlat
    area = R_EARTH_KM**2 * np.cos(lat_rad) * dlat * dlon
    return area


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
