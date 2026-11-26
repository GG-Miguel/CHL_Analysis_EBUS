from pathlib import Path
import xarray as xr
import numpy as np
from src.utils.config import (
    CHL_VARNAME, LAT_NAME, LON_NAME, CHL_CLIP_MAX,
    APPLY_P85_MASK, P85_MASK_FILE, APPLY_VALID_MASK, MIN_OBS_FRACTION,
)
from src.preprocessing.masks import apply_p85_mask, valid_pixel_mask


def load_chlorophyll_dataset(filepath: str | Path, clip: bool = True,
                             apply_mask: bool | None = None,
                             mask_path: str | Path | None = None,
                             valid_only: bool | None = None,
                             min_obs_fraction: float | None = None) -> xr.Dataset:
    """Load a chlorophyll dataset and apply standard preprocessing.

    Parameters
    ----------
    filepath : path-like
        Path to the NetCDF file.
    clip : bool
        Clip chlorophyll values above ``CHL_CLIP_MAX`` to NaN.
    apply_mask : bool, optional
        Whether to apply the P85 active-domain mask. Defaults to
        ``config.APPLY_P85_MASK``.
    mask_path : path-like, optional
        Override path to the P85 mask. Defaults to ``config.P85_MASK_FILE``.
    valid_only : bool, optional
        Set pixels outside the valid-pixel mask (ocean-connected, at least
        ``min_obs_fraction`` of time steps observed) to NaN for the whole
        record. Defaults to ``config.APPLY_VALID_MASK``. The mask is stored
        as ``ds["valid_mask"]``.
    min_obs_fraction : float, optional
        Defaults to ``config.MIN_OBS_FRACTION``.
    """
    ds = xr.open_dataset(filepath)

    if LAT_NAME in ds.data_vars:
        ds = ds.assign_coords({LAT_NAME: ds[LAT_NAME]})
    if LON_NAME in ds.data_vars:
        ds = ds.assign_coords({LON_NAME: ds[LON_NAME]})

    if CHL_VARNAME in ds.data_vars:
        ds = ds.rename({CHL_VARNAME: "chl"})

    if clip and "chl" in ds.data_vars:
        ds["chl"] = ds["chl"].where(ds["chl"] <= CHL_CLIP_MAX)

    if valid_only is None:
        valid_only = APPLY_VALID_MASK
    if valid_only and "chl" in ds.data_vars:
        frac = MIN_OBS_FRACTION if min_obs_fraction is None else min_obs_fraction
        chl_t = ds["chl"].transpose("time", ...)
        vmask = valid_pixel_mask(chl_t.values, min_obs_fraction=frac)
        spatial_dims = chl_t.dims[1:]
        ds["valid_mask"] = xr.DataArray(vmask, dims=spatial_dims)
        ds["chl"] = ds["chl"].where(ds["valid_mask"])

    if apply_mask is None:
        apply_mask = APPLY_P85_MASK
    if apply_mask:
        mp = mask_path if mask_path is not None else P85_MASK_FILE
        ds = apply_p85_mask(ds, mask_path=mp)

    return ds
