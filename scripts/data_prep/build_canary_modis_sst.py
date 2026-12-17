#!/usr/bin/env python3
"""
build_canary_modis_sst.py

Put the MODIS-Aqua L3m 8-day 4 km SST files (downloaded with
download_modis_aqua_sst.sh) on the equal-area bin grid of the Canary
chlorophyll file, so that SST and Chl share pixels (row, col) and time steps.

Each Chl bin takes the value of the nearest L3m cell (both grids are 1/24°;
the L3m map is made from the same L3b bins). Times: midpoint of
time_coverage_start / time_coverage_end, as in build_ebus_modis_files.py.

Nothing is filtered here: if the files carry a quality flag (qual_sst) it is
written as well and its distribution is printed for the first file, so the
quality choice can be made in the analysis.

Usage
  python scripts/data_prep/build_canary_modis_sst.py --product nsst \
      [--raw-dir /data/mgg/Satelite/SST/MODIS_AQUA] [--max-files N]

Output
  <raw-dir>/MODIS_AQUA_{PRODUCT}_8D_timeseries_canary_ebus.nc
  dims (time, row, col) identical to MODIS_AQUA_CHL_8D_timeseries_canary_ebus.nc
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from glob import glob
from pathlib import Path

import netCDF4 as nc
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import DATA_DIR, MODISA_FILE  # noqa: E402


def parse_time(s: str) -> datetime:
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def nearest_index(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Index of the nearest element of a monotonic 1-D ``axis`` for each value."""
    asc = axis[0] < axis[-1]
    a = axis if asc else axis[::-1]
    i = np.clip(np.searchsorted(a, values), 1, a.size - 1)
    i = np.where(np.abs(values - a[i - 1]) <= np.abs(values - a[i]), i - 1, i)
    return i if asc else a.size - 1 - i


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", choices=["nsst", "sst"], default="nsst")
    ap.add_argument("--raw-dir", default="/data/mgg/Satelite/SST/MODIS_AQUA")
    ap.add_argument("--max-files", type=int, default=None)
    args = ap.parse_args()
    prod = args.product.upper()
    raw = Path(args.raw_dir)
    files = sorted(glob(str(raw / f"AQUA_MODIS.*.L3m.8D.{prod}.sst.4km.nc")))
    if args.max_files:
        files = files[: args.max_files]
    if not files:
        raise SystemExit(f"No AQUA_MODIS.*.L3m.8D.{prod}.sst.4km.nc files in {raw}")

    # target grid = the Chl bin grid
    with nc.Dataset(str(DATA_DIR / MODISA_FILE)) as g:
        lat_c = g["lat"][:].astype(float)
        lon_c = np.ma.filled(g["lon"][:].astype(float), np.nan)
        grid_vars = {v: g[v][:] for v in ("row_max_bins", "row_start_bin", "row_col_start", "row_col_count")}
    nrow, ncol = lon_c.shape
    real = np.isfinite(lon_c)

    with nc.Dataset(files[0]) as f:
        lat_m, lon_m = f["lat"][:].astype(float), f["lon"][:].astype(float)
        has_qual = "qual_sst" in f.variables
        print(f"{Path(files[0]).name}: variables {list(f.variables)}; grid {lat_m.size} x {lon_m.size}")
        if has_qual:
            q = np.ma.compressed(f["qual_sst"][:])
            vals, cnt = np.unique(q, return_counts=True)
            print("qual_sst values in the first file:", dict(zip(vals.tolist(), cnt.tolist())))
    iy = nearest_index(lat_m, lat_c)                                   # per row
    ix = np.full(lon_c.shape, -1, dtype=np.int64)
    ix[real] = nearest_index(lon_m, lon_c[real])
    r0, r1 = iy.min(), iy.max() + 1
    c0, c1 = ix[real].min(), ix[real].max() + 1
    err_lat = np.abs(lat_m[iy] - lat_c).max()
    err_lon = np.abs(lon_m[ix[real]] - lon_c[real]).max()
    print(f"Nearest-cell distance: max {err_lat:.4f}° lat, {err_lon:.4f}° lon (cell 1/24° = 0.0417°)")
    yy = np.broadcast_to((iy - r0)[:, None], lon_c.shape)[real]
    xx = ix[real] - c0

    out_path = raw / f"MODIS_AQUA_{prod}_8D_timeseries_canary_ebus.nc"
    out = nc.Dataset(str(out_path), "w", format="NETCDF4")
    out.createDimension("time", None)
    out.createDimension("row", nrow)
    out.createDimension("col", ncol)
    out.source = f"MODIS-Aqua L3m 8-day 4 km {prod} (R2019.0), nearest cell to the Chl bin grid of {MODISA_FILE}"
    out.history = f"{datetime.now():%Y-%m-%d} scripts/data_prep/build_canary_modis_sst.py"
    vt = out.createVariable("time", "f8", ("time",))
    vt.units, vt.calendar = "days since 1970-01-01 00:00:00", "standard"
    out.createVariable("lat", "f4", ("row",))[:] = lat_c
    out.createVariable("lon", "f4", ("row", "col"), fill_value=np.nan)[:] = lon_c
    for k, v in grid_vars.items():
        out.createVariable(k, "i4", ("row",))[:] = v
    vs = out.createVariable("sst", "f4", ("time", "row", "col"), zlib=True, complevel=4, fill_value=np.nan)
    vs.units = "degC"
    if has_qual:
        vq = out.createVariable("qual_sst", "i1", ("time", "row", "col"), zlib=True, complevel=4, fill_value=-1)

    t0 = time.time()
    for t, fp in enumerate(files):
        with nc.Dataset(fp) as f:
            if f["lat"].shape[0] != lat_m.size or f["lon"].shape[0] != lon_m.size:
                raise SystemExit(f"{fp}: grid differs from the first file")
            tm = parse_time(f.time_coverage_start) + (parse_time(f.time_coverage_end) - parse_time(f.time_coverage_start)) / 2
            vt[t] = nc.date2num(tm.replace(tzinfo=None), vt.units, vt.calendar)
            block = np.ma.filled(f["sst"][r0:r1, c0:c1].astype(np.float32), np.nan)
            arr = np.full((nrow, ncol), np.nan, np.float32)
            arr[real] = block[yy, xx]
            vs[t] = arr
            if has_qual:
                qb = np.ma.filled(f["qual_sst"][r0:r1, c0:c1], -1).astype(np.int8)
                qa = np.full((nrow, ncol), -1, np.int8)
                qa[real] = qb[yy, xx]
                vq[t] = qa
        if (t + 1) % 50 == 0 or t == len(files) - 1:
            out.sync()
            print(f"{t + 1}/{len(files)} ({(time.time() - t0) / (t + 1):.2f} s/file) {Path(fp).name}")
    out.close()
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
