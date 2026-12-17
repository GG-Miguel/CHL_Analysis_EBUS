#!/usr/bin/env python3
"""
build_ebus_p85_masks.py

For each of the four EBUS cropped MODIS-Aqua files, compute the temporal-mean
chlorophyll, derive the P85 threshold by pooling all valid temporal-mean
values, and save:

  - benchmark/results/p85_mask_{region}_grid.nc
  - benchmark/figures/p85_mask_{region}.png

The NetCDF conventions match the existing Canary mask
(benchmark/results/p85_mask_modis_grid.nc).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# Make src/ imports available (this file lives in scripts/data_prep/)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.config import (
    EBUS_REGIONS,
    DATA_DIR,
    MASK_DIR,
)

FIGURES_DIR = ROOT / "benchmark" / "figures"

_REGION_SLUG = {
    "ClCLME": "california",
    "CaCLME": "canary",
    "HuCLME": "peru_humboldt",
    "BeCLME": "benguela",
}

MODISA_FILES = {
    k: DATA_DIR / f"MODIS_AQUA_CHL_8D_timeseries_{v}_ebus.nc"
    for k, v in _REGION_SLUG.items()
}

MASK_FILES = {
    k: MASK_DIR / f"p85_mask_{v}_grid.nc"
    for k, v in _REGION_SLUG.items()
}

MAP_FILES = {
    k: FIGURES_DIR / f"p85_mask_{v}.png"
    for k, v in _REGION_SLUG.items()
}


def _fill_lon_rows(lon: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs in longitude along each row (for pcolormesh)."""
    lon_f = lon.copy()
    for i in range(lon_f.shape[0]):
        row = lon_f[i]
        nan = np.isnan(row)
        if nan.any():
            valid = np.where(~nan)[0]
            if valid.size:
                lon_f[i, nan] = np.interp(np.where(nan)[0], valid, row[valid])
    return lon_f


def save_mask_netcdf(
    mask: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    p85: float,
    out_path: Path,
    bbox: dict,
    region: str,
) -> None:
    """Save boolean P85 mask following the existing Canary-mask conventions."""
    if lat.ndim == 1 and lon.ndim == 2:
        dims = ["row", "col"]
        coords = {"lat": (["row"], lat), "lon": (["row", "col"], lon)}
    elif lat.ndim == 2 and lon.ndim == 2:
        dims = ["row", "col"]
        coords = {"lat": (["row", "col"], lat), "lon": (["row", "col"], lon)}
    else:
        dims = ["lat", "lon"]
        coords = {"lat": lat, "lon": lon}

    ds = xr.Dataset(
        {
            "mask": xr.DataArray(
                mask.astype(np.uint8),
                dims=dims,
                coords=coords,
                attrs={"long_name": "P85 active spatial domain mask", "units": "1"},
            ),
            "p85_threshold": xr.DataArray(
                np.array(p85),
                attrs={"units": "mg m^-3"},
            ),
        },
        attrs={
            "source_grid": "modis",
            "region": region,
            "bbox": str(bbox),
            "description": (
                "Pixels inside the ConfigRegion bbox whose temporal mean Chl "
                "exceeds the pooled P85 threshold of all valid temporal-mean values."
            ),
        },
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_path)


def plot_mask_map(
    mask: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    chl_mean: np.ndarray,
    p85: float,
    out_path: Path,
    bbox: dict,
) -> None:
    """Produce a quick PNG map of the mean Chl-a field and P85 active mask."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    if lat.ndim == 1 and lon.ndim == 2:
        lat_2d = lat[:, np.newaxis] * np.ones_like(lon)
    elif lat.ndim == 2:
        lat_2d = lat
    else:
        lat_2d, _ = np.meshgrid(lat, lon, indexing="ij")

    lon_f = _fill_lon_rows(lon)

    extent = [
        bbox["lon_min"] - 2,
        bbox["lon_max"] + 2,
        bbox["lat_min"] - 2,
        bbox["lat_max"] + 2,
    ]

    fig, ax = plt.subplots(figsize=(6, 6),
                           subplot_kw={"projection": ccrs.PlateCarree()})
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color="#e0e0e0", zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="#555555", zorder=3)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#aaaaaa", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False

    chl_mean_m = np.ma.masked_where(np.isnan(chl_mean), chl_mean)
    pcm = ax.pcolormesh(
        lon_f, lat_2d, chl_mean_m,
        norm=matplotlib.colors.LogNorm(vmin=0.01, vmax=10),
        cmap="viridis", shading="auto", transform=ccrs.PlateCarree(),
        rasterized=True, alpha=0.7,
    )

    mask_m = np.ma.masked_where(~mask, mask)
    ax.pcolormesh(
        lon_f, lat_2d, mask_m,
        cmap=matplotlib.colors.ListedColormap(["#e8c848"]),
        shading="auto", transform=ccrs.PlateCarree(),
        rasterized=True, alpha=0.5,
    )

    cbar = fig.colorbar(pcm, ax=ax, shrink=0.5, pad=0.04)
    cbar.set_label("Mean Chl-a (mg m⁻³)", fontsize=8)
    ax.set_title(f"P85 active domain (threshold = {p85:.3f} mg m⁻³)", fontsize=10)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_mask_for_region(region: str) -> None:
    """Build and save the P85 mask and map for one EBUS region."""
    bbox = EBUS_REGIONS[region]
    in_file = MODISA_FILES[region]
    mask_file = MASK_FILES[region]
    map_file = MAP_FILES[region]

    print(f"\n[{region}] Loading {in_file} ...")
    if not in_file.exists():
        raise FileNotFoundError(f"Cropped MODIS file not found: {in_file}")

    with xr.open_dataset(in_file) as ds:
        chl = ds["chlor_a"]
        lat = ds.lat.values
        lon = ds.lon.values
        print(f"[{region}] Data shape: {chl.shape}")

        print(f"[{region}] Computing temporal mean ...")
        chl_mean = chl.mean(dim="time", skipna=True).values

    # P85 threshold from all valid temporal-mean values
    valid_mean = chl_mean[~np.isnan(chl_mean)]
    if valid_mean.size == 0:
        raise ValueError(f"[{region}] No valid chlorophyll values found.")
    p85 = float(np.percentile(valid_mean, 85.0))

    # Boolean mask: finite temporal-mean Chl exceeds P85 threshold
    mask = (~np.isnan(chl_mean)) & (chl_mean >= p85)

    print(f"[{region}] P85 threshold = {p85:.4f} mg m^-3")
    print(
        f"[{region}] Active pixels = {int(mask.sum())} / {mask.size} "
        f"({100 * mask.sum() / mask.size:.1f}%)"
    )

    save_mask_netcdf(mask, lat, lon, p85, mask_file, bbox, region)
    print(f"[{region}] Saved mask: {mask_file}")

    plot_mask_map(mask, lat, lon, chl_mean, p85, map_file, bbox)
    print(f"[{region}] Saved map:  {map_file}")


def main() -> None:
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for region in EBUS_REGIONS:
        build_mask_for_region(region)

    print("\nAll regional P85 masks generated.")


if __name__ == "__main__":
    main()
