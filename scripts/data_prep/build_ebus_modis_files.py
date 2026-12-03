#!/usr/bin/env python3
"""
build_ebus_modis_files.py

Build cropped MODIS-Aqua L3b 8-day chlorophyll time series for all four
EBUS domains defined in ConfigRegion.

Reads each raw NASA OBPG binned file once and writes the four regional
NetCDF outputs simultaneously.

Output convention (same as merge_modis_aqua_BinListUnsorted_v2.py):
  - Latitude  DECREASING north -> south  (row 0 = northernmost)
  - Longitude INCREASING west -> east    (2-D per row, integerized sinusoidal)
  - Variables: time, lat, lon, chlor_a
  - Grid metadata: row_max_bins, row_start_bin, row_col_start, row_col_count
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import netCDF4 as nc

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RAW_DIR = Path("/data/mgg/Satelite/CHLa/MODIS_AQUA")
OUT_DIR = RAW_DIR

# Region keys follow ConfigRegion (PaperCMIP6/ScriptsMatlab/ConfigRegion.m)
EBUS_BBOX: Dict[str, Dict[str, float]] = {
    "ClCLME": {"lon_min": -130.0, "lon_max": -110.0, "lat_min": 10.0, "lat_max": 45.0},
    "CaCLME": {"lon_min": -25.0,  "lon_max": -5.0,  "lat_min": 10.0, "lat_max": 45.0},
    "HuCLME": {"lon_min": -90.0,  "lon_max": -70.0, "lat_min": -45.0, "lat_max": -10.0},
    "BeCLME": {"lon_min": 0.0,    "lon_max": 20.0,  "lat_min": -45.0, "lat_max": -10.0},
}

_REGION_SLUG = {
    "ClCLME": "california",
    "CaCLME": "canary",
    "HuCLME": "peru_humboldt",
    "BeCLME": "benguela",
}

OUT_FILENAME = {
    k: f"MODIS_AQUA_CHL_8D_timeseries_{v}_ebus.nc"
    for k, v in _REGION_SLUG.items()
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_time(s: str) -> datetime:
    """Parse ISO time string from NetCDF attributes to UTC datetime."""
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def discover_files(raw_dir: Path) -> List[Tuple[Path, str, str]]:
    """Return sorted list of (path, time_coverage_start, time_coverage_end)."""
    files = sorted(glob(str(raw_dir / "AQUA_MODIS.*.nc")))
    records = []
    for f in files:
        with nc.Dataset(f) as ds:
            if getattr(ds, "temporal_range", None) != "8-day":
                continue
            records.append((Path(f), ds.time_coverage_start, ds.time_coverage_end))
    records.sort(key=lambda x: parse_time(x[1]))
    return records


def compute_row_column_selection(
    bbox: Dict[str, float],
    nrows: int,
    start_num: np.ndarray,
    max_bins: np.ndarray,
) -> Dict:
    """
    Compute integerized-sinusoidal row/column selection for a bounding box.

    Returns a dict with all arrays needed to map bins to the regional 2-D grid
    and to create the output NetCDF.
    """
    # NASA ISIN: row 0 is at -90 deg (south), row nrows-1 at +90 deg (north)
    row_lat_south_up = -90.0 + (np.arange(nrows) + 0.5) * 180.0 / nrows

    sel = (row_lat_south_up >= bbox["lat_min"]) & (row_lat_south_up <= bbox["lat_max"])
    ri = np.where(sel)[0]
    if ri.size == 0:
        raise SystemExit(f"No rows inside latitude range for bbox {bbox}")

    r0, r1 = int(ri[0]), int(ri[-1])
    ri = np.arange(r0, r1 + 1)

    rl_sn = row_lat_south_up[ri].copy()
    rsb_sn = start_num[ri].copy()
    rmb_sn = max_bins[ri].copy()
    nrow = len(ri)

    col_start = np.zeros(nrow, dtype=np.int32)
    col_count = np.zeros(nrow, dtype=np.int32)

    for i in range(nrow):
        n = int(rmb_sn[i])
        c0 = int(np.ceil((bbox["lon_min"] + 180.0) * n / 360.0 - 0.5))
        c1 = int(np.floor((bbox["lon_max"] + 180.0) * n / 360.0 - 0.5))
        c0 = max(c0, 0)
        c1 = min(c1, n - 1)
        if c1 < c0:
            col_start[i] = -1
            col_count[i] = 0
        else:
            col_start[i] = c0
            col_count[i] = c1 - c0 + 1

    ncol = int(col_count.max())
    if ncol == 0:
        raise SystemExit(f"Empty longitude selection for bbox {bbox}")

    # 2-D longitude in south->north order
    lon2d = np.full((nrow, ncol), np.nan, dtype=np.float32)
    for i in range(nrow):
        n = int(rmb_sn[i])
        c0 = int(col_start[i])
        nc_i = int(col_count[i])
        if nc_i > 0 and n > 0:
            cols = c0 + np.arange(nc_i)
            lon2d[i, :nc_i] = (360.0 * (cols + 0.5) / n - 180.0).astype(np.float32)

    # Flip to north->south output convention
    return {
        "r0": r0,
        "r1": r1,
        "nrow": nrow,
        "ncol": ncol,
        "rl_ns": rl_sn[::-1].copy(),
        "rsb_ns": rsb_sn[::-1].copy(),
        "rmb_ns": rmb_sn[::-1].copy(),
        "col_start_sn": col_start.copy(),
        "col_count_sn": col_count.copy(),
        "col_start_ns": col_start[::-1].copy(),
        "col_count_ns": col_count[::-1].copy(),
        "lon2d_ns": lon2d[::-1, :].copy(),
    }


def create_output_file(path: Path, region: str, bbox: Dict[str, float],
                       sel: Dict) -> nc.Dataset:
    """Create a regional NetCDF file and return the open Dataset handle."""
    if path.exists():
        path.unlink()

    ds_out = nc.Dataset(str(path), "w", format="NETCDF4")
    ds_out.createDimension("time", None)
    ds_out.createDimension("row", sel["nrow"])
    ds_out.createDimension("col", sel["ncol"])

    ds_out.region = region
    ds_out.bbox_lon_min = bbox["lon_min"]
    ds_out.bbox_lon_max = bbox["lon_max"]
    ds_out.bbox_lat_min = bbox["lat_min"]
    ds_out.bbox_lat_max = bbox["lat_max"]

    v_time = ds_out.createVariable("time", "f8", ("time",))
    v_time.units = "days since 1970-01-01 00:00:00"
    v_time.calendar = "standard"
    v_time.standard_name = "time"

    ds_out.createVariable("row", "i4", ("row",))[:] = np.arange(sel["nrow"])
    ds_out.createVariable("col", "i4", ("col",))[:] = np.arange(sel["ncol"])

    v_lat = ds_out.createVariable("lat", "f4", ("row",))
    v_lat.units = "degrees_north"
    v_lat.standard_name = "latitude"
    v_lat[:] = sel["rl_ns"]

    v_lon = ds_out.createVariable("lon", "f4", ("row", "col"))
    v_lon.units = "degrees_east"
    v_lon.standard_name = "longitude"
    v_lon[:] = sel["lon2d_ns"]

    ds_out.createVariable("row_max_bins", "i4", ("row",))[:] = sel["rmb_ns"]
    ds_out.createVariable("row_start_bin", "i4", ("row",))[:] = sel["rsb_ns"]
    ds_out.createVariable("row_col_start", "i4", ("row",))[:] = sel["col_start_ns"]
    ds_out.createVariable("row_col_count", "i4", ("row",))[:] = sel["col_count_ns"]

    v_chl = ds_out.createVariable(
        "chlor_a", "f4",
        ("time", "row", "col"),
        zlib=True, complevel=4,
        fill_value=np.nan,
    )
    v_chl.units = "mg m^-3"
    v_chl.standard_name = "mass_concentration_of_chlorophyll_a_in_sea_water"

    ds_out.sync()
    return ds_out


def extract_region_2d(
    bn: np.ndarray,
    vals: np.ndarray,
    start_num: np.ndarray,
    sel: Dict,
) -> np.ndarray:
    """
    Map a single file's 1-D binned chlorophyll values into a regional 2-D
    array in north->south output order.
    """
    bin_row = np.searchsorted(start_num, bn, side="right") - 1
    gc = bn - start_num[bin_row]

    r0, r1 = sel["r0"], sel["r1"]
    row_mask = (bin_row >= r0) & (bin_row <= r1)

    br_sn = bin_row[row_mask] - r0
    lc_sn = gc[row_mask] - sel["col_start_sn"][br_sn]
    kc = (lc_sn >= 0) & (lc_sn < sel["col_count_sn"][br_sn])

    data_sn = np.full((sel["nrow"], sel["ncol"]), np.nan, dtype=np.float32)
    data_sn[br_sn[kc], lc_sn[kc]] = vals[row_mask][kc]

    return data_sn[::-1, :].copy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Build cropped MODIS-Aqua 8-day files for the four EBUS domains."
    )
    parser.add_argument(
        "--max-files", type=int, default=None,
        help="Process only the first N files (useful for testing)."
    )
    args = parser.parse_args()

    print("Discovering raw MODIS-Aqua 8-day files ...")
    records = discover_files(RAW_DIR)
    if not records:
        raise SystemExit("No valid 8-day files found")
    if args.max_files is not None:
        records = records[: args.max_files]
    n_records = len(records)
    print(f"Found {n_records} files to process")

    # Grid info from the first file
    first_file = records[0][0]
    print(f"Reading grid metadata from {first_file.name}")
    with nc.Dataset(str(first_file)) as ds:
        g = ds.groups["level-3_binned_data"]
        bi = g.variables["BinIndex"][:]
        start_num = bi["start_num"].astype(np.int64)
        max_bins = bi["max"].astype(np.int64)
        nrows = start_num.shape[0]

    print(f"Global ISIN grid rows: {nrows}")

    # Prepare each regional output
    regions = list(EBUS_BBOX.keys())
    selections: Dict[str, Dict] = {}
    outputs: Dict[str, nc.Dataset] = {}
    out_paths: Dict[str, Path] = {}

    for region in regions:
        bbox = EBUS_BBOX[region]
        sel = compute_row_column_selection(bbox, nrows, start_num, max_bins)
        selections[region] = sel
        out_path = OUT_DIR / OUT_FILENAME[region]
        out_paths[region] = out_path
        outputs[region] = create_output_file(out_path, region, bbox, sel)
        print(
            f"  {region}: {sel['nrow']} rows x {sel['ncol']} cols -> {out_path.name}"
        )

    print("\nProcessing files ...")
    t_start = time.time()

    for t, (fpath, tstart, tend) in enumerate(records):
        t_file0 = time.time()

        with nc.Dataset(str(fpath)) as ds:
            g = ds.groups["level-3_binned_data"]

            bi2 = g.variables["BinIndex"][:]
            if bi2["start_num"].shape[0] != nrows:
                raise SystemExit(
                    f"{fpath}: BinIndex has {bi2['start_num'].shape[0]} rows, "
                    f"expected {nrows}"
                )

            bl = g.variables["BinList"][:]
            ch = g.variables["chlor_a"][:]

            bn = bl["bin_num"].astype(np.int64)
            wg = bl["weights"].astype(np.float32)
            sm = ch["sum"].astype(np.float32)

            vals = np.full_like(sm, np.nan, dtype=np.float32)
            ok = wg > 0
            vals[ok] = sm[ok] / wg[ok]

        # Time midpoint
        t0 = parse_time(tstart)
        t1 = parse_time(tend)
        tm = (t0 + (t1 - t0) / 2).replace(tzinfo=None)
        time_val = nc.date2num(tm, units="days since 1970-01-01 00:00:00",
                               calendar="standard")

        # Extract and write each region
        for region in regions:
            data_ns = extract_region_2d(bn, vals, start_num, selections[region])
            out = outputs[region]
            out["time"][t] = time_val
            out["chlor_a"][t] = data_ns

        # Progress + ETA
        if (t + 1) % 10 == 0 or t == n_records - 1:
            for out in outputs.values():
                out.sync()
            elapsed = time.time() - t_start
            per_file = elapsed / (t + 1)
            remaining = per_file * (n_records - t - 1)
            eta = datetime.now() + timedelta(seconds=remaining)
            print(
                f"{t+1:>5}/{n_records} processed | "
                f"{per_file:.2f}s/file | ETA {eta.strftime('%H:%M:%S')} | "
                f"last: {fpath.name}"
            )

    # Close outputs
    for region in regions:
        outputs[region].close()

    total_s = time.time() - t_start
    print(f"\nDONE in {total_s/60:.1f} minutes")
    for region in regions:
        path = out_paths[region]
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"  {region}: {path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
