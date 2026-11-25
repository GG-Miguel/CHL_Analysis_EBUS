#!/usr/bin/env python
"""
01_build_esa_canary.py

Build a Canary-cropped monthly ESA-CCI v6.0 chlorophyll-a product.

* Input: 334 global monthly NetCDF files in
  /data/mgg/Satelite/CHLa/clorofila_mensual/
* Output: benchmark/results/ESA_CCI_CHL_monthly_canary_ebus.nc

The script processes one month at a time, crops each global file to the
ConfigRegion CaCLME bounding box (lon [-25, -5], lat [10, 45]), and
appends the cropped slice to an in-memory list.  At the end it writes a
single compact NetCDF (~0.5 GB -> ~500 MB is actually the raw cropped
array; the final file is much smaller because it is spatially limited).
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import xarray as xr

# Allow importing benchmark_utils from the same package
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from benchmark_utils import (
    CACLME_BBOX,
    ESA_DIR,
    RESULTS_DIR,
    ensure_dirs,
)

OUTPUT_FILE = RESULTS_DIR / "ESA_CCI_CHL_monthly_canary_ebus.nc"


def find_monthly_files() -> list[Path]:
    pattern = re.compile(r"ESACCI-OC-L3S-CHLOR_A-MERGED-1M_MONTHLY_4km_GEO_PML_OCx-(\d{6})-fv6\.0\.nc$")
    files = [f for f in ESA_DIR.iterdir() if f.is_file() and pattern.match(f.name)]
    files.sort()
    return files


def build_cropped_esa() -> None:
    ensure_dirs()
    files = find_monthly_files()
    print(f"Found {len(files)} monthly ESA-CCI files.")
    print(f"Bounding box: {CACLME_BBOX}")
    print(f"Output: {OUTPUT_FILE}")

    times = []
    arrays = []
    lat_out = None
    lon_out = None

    t0 = time.time()
    for i, f in enumerate(files, 1):
        with xr.open_dataset(f, decode_times=True) as ds:
            # Crop to CaCLME; ESA lat is descending, so slice from max to min.
            sub = ds["chlor_a"].sel(
                lat=slice(CACLME_BBOX["lat_max"], CACLME_BBOX["lat_min"]),
                lon=slice(CACLME_BBOX["lon_min"], CACLME_BBOX["lon_max"]),
            )
            sub = sub.load()
            if lat_out is None:
                lat_out = sub.lat.values
                lon_out = sub.lon.values
        arrays.append(sub.values)
        times.append(pd.Timestamp(sub.time.values[0]))
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)} processed ({time.time() - t0:.1f}s)")

    data = np.concatenate(arrays, axis=0)  # (time, lat, lon)
    print(f"Cropped array shape: {data.shape}, size: {data.nbytes / 1e6:.1f} MB")

    ds_out = xr.Dataset(
        {
            "chl": xr.DataArray(
                data,
                dims=["time", "lat", "lon"],
                coords={
                    "time": times,
                    "lat": lat_out,
                    "lon": lon_out,
                },
                attrs={
                    "units": "mg m^-3",
                    "long_name": "ESA CCI OC-CCI v6.0 chlorophyll-a",
                },
            )
        },
        attrs={
            "title": "ESA-CCI v6.0 monthly chlorophyll-a, Canary EBUS (CaCLME)",
            "source": str(ESA_DIR),
            "region": "CaCLME",
            "bbox": str(CACLME_BBOX),
        },
    )
    ds_out.to_netcdf(OUTPUT_FILE)
    print(f"Saved {OUTPUT_FILE} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    import pandas as pd  # imported here to keep top-level light
    build_cropped_esa()
