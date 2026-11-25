from pathlib import Path
import xarray as xr
import numpy as np
from src.utils.config import (
    CHL_VARNAME, LAT_NAME, LON_NAME, CHL_CLIP_MAX,
    APPLY_P85_MASK, P85_MASK_FILE,
)
from src.preprocessing.masks import apply_p85_mask


def load_chlorophyll_dataset(filepath: str | Path, clip: bool = True,
                             apply_mask: bool | None = None,
                             mask_path: str | Path | None = None) -> xr.Dataset:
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

    if apply_mask is None:
        apply_mask = APPLY_P85_MASK
    if apply_mask:
        mp = mask_path if mask_path is not None else P85_MASK_FILE
        ds = apply_p85_mask(ds, mask_path=mp)

    return ds
