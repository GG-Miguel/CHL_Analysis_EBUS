#!/usr/bin/env python
"""
02_define_spatial_domain.py

Define the active spatial domain for the Canary EBUS benchmark.

1. Load the MODIS-Aqua 8-day Canary file.
2. Restrict to the ConfigRegion CaCLME bounding box.
3. Compute the P85 chlorophyll threshold from all valid values inside the
   box, pooled over space and time.
4. Keep pixels whose temporal mean chlorophyll exceeds that threshold.
5. Intersect with the CaCLME bounding box (already implicit).
6. Save the binary mask as a NetCDF and as a PNG map.
7. (Optional) Regrid the mask onto the ESA-CCI regular grid for later
   product comparisons.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from benchmark_utils import (
    CACLME_BBOX,
    MODIS_FILE,
    RESULTS_DIR,
    FIGURES_DIR,
    compute_p85_domain_mask,
    load_modis_canary,
    regrid_mask_to_esa,
    ensure_dirs,
)

MASK_FILE = RESULTS_DIR / "p85_mask_modis_grid.nc"
MASK_FILE_ESA = RESULTS_DIR / "p85_mask_esa_grid.nc"
MAP_FILE = FIGURES_DIR / "p85_spatial_domain_map.png"
ESA_CANARY_FILE = RESULTS_DIR / "ESA_CCI_CHL_monthly_canary_ebus.nc"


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


def save_mask_netcdf(mask: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                     p85: float, out_path: Path, source_grid: str = "modis") -> None:
    if lat.ndim == 1 and lon.ndim == 2:
        dims = ["row", "col"]
        coords = {"lat": (["row"], lat), "lon": (["row", "col"], lon)}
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
            "p85_threshold": xr.DataArray(np.array(p85), attrs={"units": "mg m^-3"}),
        },
        attrs={
            "source_grid": source_grid,
            "bbox": str(CACLME_BBOX),
            "description": "Pixels inside CaCLME bbox whose temporal mean Chl exceeds the pooled P85 threshold.",
        },
    )
    ds.to_netcdf(out_path)


def plot_mask_map(mask: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                  chl_mean: np.ndarray, p85: float, out_path: Path) -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    if lat.ndim == 1 and lon.ndim == 2:
        lat_2d = lat[:, np.newaxis] * np.ones_like(lon)
    elif lat.ndim == 2:
        lat_2d = lat
    else:
        lat_2d, lon_2d = np.meshgrid(lat, lon, indexing="ij")

    lon_f = _fill_lon_rows(lon)

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": ccrs.PlateCarree()})
    ax.set_extent([CACLME_BBOX["lon_min"] - 2, CACLME_BBOX["lon_max"] + 2,
                   CACLME_BBOX["lat_min"] - 2, CACLME_BBOX["lat_max"] + 2],
                  crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color="#e0e0e0", zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="#555555", zorder=3)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#aaaaaa", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False

    chl_mean_m = np.ma.masked_where(np.isnan(chl_mean), chl_mean)
    pcm = ax.pcolormesh(lon_f, lat_2d, chl_mean_m,
                        norm=matplotlib.colors.LogNorm(vmin=0.01, vmax=10),
                        cmap="viridis", shading="auto", transform=ccrs.PlateCarree(),
                        rasterized=True, alpha=0.7)

    mask_m = np.ma.masked_where(~mask, mask)
    ax.pcolormesh(lon_f, lat_2d, mask_m, cmap=matplotlib.colors.ListedColormap(["#e8c848"]),
                  shading="auto", transform=ccrs.PlateCarree(), rasterized=True, alpha=0.5)

    cbar = fig.colorbar(pcm, ax=ax, shrink=0.5, pad=0.04)
    cbar.set_label("Mean Chl-a (mg m⁻³)", fontsize=8)
    ax.set_title(f"P85 active domain (threshold = {p85:.3f} mg m⁻³)", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    t0 = time.time()

    print(f"Loading {MODIS_FILE} ...")
    ds = load_modis_canary(MODIS_FILE, chunks={"time": -1, "row": -1, "col": -1})
    chl = ds["chl"]
    lat = ds.lat.values
    lon = ds.lon.values
    print(f"Data shape: {chl.shape}")

    print("Computing P85 mask ...")
    mask, p85 = compute_p85_domain_mask(chl, lat, lon, bbox=CACLME_BBOX, method="mean")
    print(f"P85 threshold = {p85:.4f} mg m^-3")
    print(f"Active pixels = {int(mask.sum())} / {mask.size} ({100 * mask.sum() / mask.size:.1f}%)")

    save_mask_netcdf(mask, lat, lon, p85, MASK_FILE, source_grid="modis")
    print(f"Saved MODIS-grid mask: {MASK_FILE}")

    chl_mean = np.nanmean(chl.values, axis=0)
    plot_mask_map(mask, lat, lon, chl_mean, p85, MAP_FILE)
    print(f"Saved map: {MAP_FILE}")

    if ESA_CANARY_FILE.exists():
        print("Regridding mask to ESA-CCI grid ...")
        with xr.open_dataset(ESA_CANARY_FILE, decode_times=True) as ds_esa:
            esa_lat = ds_esa.lat.values
            esa_lon = ds_esa.lon.values
        mask_esa = regrid_mask_to_esa(mask, lat, lon, esa_lat, esa_lon)
        save_mask_netcdf(mask_esa, esa_lat, esa_lon, p85, MASK_FILE_ESA, source_grid="esa")
        print(f"Saved ESA-grid mask: {MASK_FILE_ESA}")
        print(f"ESA active pixels = {int(mask_esa.sum())} / {mask_esa.size} ({100 * mask_esa.sum() / mask_esa.size:.1f}%)")
    else:
        print(f"ESA Canary file not found at {ESA_CANARY_FILE}; skipping ESA-grid mask.")

    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
